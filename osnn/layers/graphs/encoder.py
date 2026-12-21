"""Relational, directed, temporal graph encoder with sparse edge operations (agent + provenance graphs)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..feed_forward import FeedForward
from ..memory_attention import LatentBottleneck
from ..normalization import make_norm
from ..residual import ResidualBranch
from ..transformer_block import BlockConfig, TransformerStack
from .relations import CAUSAL, CLASS_NAMES, CORRELATIONAL, SEQUENTIAL
from .sparse_ops import EdgeBatch, build_edge_batch, segment_softmax
from .temporal import TemporalPairBias, TimeEncoder


class RelationalGraphAttentionLayer(nn.Module):
    """Edge-aware, relation-aware, direction-sensitive attention over sparse edges.

    Incoming messages (src -> dst) and outgoing messages (dst -> src) use separate output projections and
    separate relation biases, so a node knows both what influenced it and what it influenced."""

    def __init__(self, d: int, heads: int, num_relations: int, norm: str, ffn: str, expansion: float,
                 dropout: float, layerscale_init: float | None, residual_scale: float):
        super().__init__()
        if d % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads, self.dh = heads, d // heads
        self.norm1 = make_norm(norm, d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.k_edge, self.v_edge = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.rel_bias = nn.ModuleList(nn.Embedding(num_relations, heads) for _ in range(2))
        for table in self.rel_bias:
            nn.init.zeros_(table.weight)
        self.out_in, self.out_out = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.res1 = ResidualBranch(d, layerscale_init, residual_scale)
        self.norm2 = make_norm(norm, d)
        self.ffn = FeedForward(d, expansion, ffn, dropout)
        self.res2 = ResidualBranch(d, layerscale_init, residual_scale)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edges: EdgeBatch, edge_feats: list[torch.Tensor]) -> torch.Tensor:
        B, N, d = h.shape
        x = self.norm1(h).reshape(B * N, d)
        total = x.new_zeros((B * N, d))
        if edges.count:
            log_evidence = edges.evidence.log().unsqueeze(-1).to(x.dtype)
            for direction in (0, 1):
                s_flat, t_flat = ((edges.src_flat, edges.dst_flat) if direction == 0
                                  else (edges.dst_flat, edges.src_flat))
                q = self.q(x[t_flat]).view(-1, self.heads, self.dh)
                k = (self.k(x[s_flat]) + self.k_edge(edge_feats[direction])).view(-1, self.heads, self.dh)
                v = (self.v(x[s_flat]) + self.v_edge(edge_feats[direction])).view(-1, self.heads, self.dh)
                score = (q * k).sum(-1) / math.sqrt(self.dh) + self.rel_bias[direction](edges.rel) + log_evidence
                alpha = segment_softmax(score, t_flat, B * N)
                message = (alpha.unsqueeze(-1) * v).reshape(-1, d)
                agg = x.new_zeros((B * N, d)).index_add_(0, t_flat, message)
                total = total + (self.out_in if direction == 0 else self.out_out)(agg)
        h = self.res1(h, self.drop(total.view(B, N, d)))
        return self.res2(h, self.drop(self.ffn(self.norm2(h))))


class CausalPathEncoder(nn.Module):
    """k-hop ancestor contexts computed separately per causality class (causal / sequential / correlational).

    Only classes present in the relation vocabulary get parameters. Aggregation is evidence-weighted and
    follows edge direction (src -> dst); timestamps never create or change a causal context."""

    def __init__(self, d: int, hops: int, classes: tuple[int, ...]):
        super().__init__()
        if not classes:
            raise ValueError("at least one path class is required")
        self.hops, self.classes = hops, tuple(classes)
        self.step = nn.ModuleList(nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(hops)) for _ in classes)
        self.fuse = nn.ModuleList(nn.Linear(hops * d, d, bias=False) for _ in classes)
        self.mix = nn.Linear(len(classes) * d, d, bias=False)

    def forward(self, h: torch.Tensor, edges: EdgeBatch, relation_class: torch.Tensor):
        B, N, d = h.shape
        flat = h.reshape(B * N, d)
        cls = relation_class[edges.rel] if edges.count else relation_class.new_zeros((0,))
        contexts = []
        for ci, wanted in enumerate(self.classes):
            sel = cls == wanted
            if not bool(sel.any()):
                contexts.append(h.new_zeros((B * N, d)))
                continue
            s_idx, t_idx = edges.src_flat[sel], edges.dst_flat[sel]
            weight = edges.evidence[sel].to(flat.dtype)
            degree = flat.new_zeros(B * N).index_add_(0, t_idx, weight).clamp_min(1e-6)
            state, per_hop = flat, []
            for hop in range(self.hops):
                agg = flat.new_zeros((B * N, d)).index_add_(0, t_idx, state[s_idx] * weight.unsqueeze(-1))
                state = F.gelu(self.step[ci][hop](agg / degree.unsqueeze(-1)))
                per_hop.append(state)
            contexts.append(self.fuse[ci](torch.cat(per_hop, dim=-1)))
        update = self.mix(torch.cat(contexts, dim=-1)).view(B, N, d)
        named = {CLASS_NAMES[c]: ctx.view(B, N, d) for c, ctx in zip(self.classes, contexts)}
        return h + update, named


class GraphEncoderV5(nn.Module):
    def __init__(self, input_dim: int, d_model: int, heads: int, layers: int, relation_classes: tuple[int, ...],
                 dropout: float = 0.0, norm: str = "rmsnorm", ffn: str = "swiglu", expansion: float = 2.0,
                 causal_hops: int = 2, temporal_layers: int = 1, graph_latents: int = 4,
                 time_scale: float = 1.0, layerscale_init: float | None = 0.1):
        super().__init__()
        self.input_dim, self.num_relations = input_dim, len(relation_classes)
        self.register_buffer("relation_class", torch.tensor(relation_classes, dtype=torch.long), persistent=False)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = make_norm(norm, d_model)
        self.relation_embedding = nn.Embedding(self.num_relations, d_model)
        self.class_embedding = nn.Embedding(4, d_model)
        self.direction_embedding = nn.Embedding(2, d_model)
        self.evidence_proj = nn.Linear(1, d_model, bias=False)
        self.edge_time = TimeEncoder(d_model, time_scale)
        self.node_time = TimeEncoder(d_model, time_scale)
        self.layers = nn.ModuleList(
            RelationalGraphAttentionLayer(d_model, heads, self.num_relations, norm, ffn, expansion, dropout,
                                          layerscale_init, 1.0 / math.sqrt(2.0 * max(1, layers)))
            for _ in range(layers))
        self.hop_mix = nn.Linear(d_model * (layers + 1), d_model, bias=False)  # multi-hop (jumping-knowledge) readout
        path_classes = tuple(c for c in (CAUSAL, SEQUENTIAL, CORRELATIONAL) if c in set(relation_classes))
        self.causal = CausalPathEncoder(d_model, causal_hops, path_classes)
        block = BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm, rope=False,
                            qk_norm=True, dropout=dropout, layerscale_init=layerscale_init).validate()
        self.temporal = (TransformerStack(block, temporal_layers, residual_scale_mode="depth")
                         if temporal_layers > 0 else None)
        self.pair_bias = TemporalPairBias(heads, time_scale=time_scale) if temporal_layers > 0 else None
        self.latents = LatentBottleneck(block, graph_latents)
        self.pool_query = nn.Linear(d_model, 1, bias=False)  # a bias would cancel inside the softmax
        self.graph_mix = nn.Linear(3 * d_model, d_model)
        self.graph_norm = make_norm(norm, d_model)
        self.output_norm = make_norm(norm, d_model)

    def forward(self, features, node_mask, edge_index, edge_types, edge_mask, timestamps=None,
                timestamp_mask=None, edge_evidence=None):
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(f"graph node features must have shape [batch, nodes, {self.input_dim}]")
        B, N, _ = features.shape
        if N == 0 or node_mask.shape != (B, N) or node_mask.dtype != torch.bool:
            raise ValueError("node_mask must be boolean [batch, nodes] with at least one padded node")
        if not torch.isfinite(features).all():
            raise ValueError("graph node features must be finite")
        if timestamps is None:
            timestamps = features.new_zeros((B, N))
            timestamp_mask = torch.zeros((B, N), dtype=torch.bool, device=features.device)
        elif timestamps.shape != (B, N) or not torch.isfinite(timestamps).all():
            raise ValueError("timestamps must be finite [batch, nodes]")
        if timestamp_mask is None:
            timestamp_mask = torch.ones((B, N), dtype=torch.bool, device=features.device)
        timestamp_mask = timestamp_mask & node_mask
        edges = build_edge_batch(edge_index, edge_types, edge_mask, node_mask, self.num_relations, edge_evidence)
        times = timestamps.float()
        big = torch.finfo(torch.float32).max
        first = torch.where(timestamp_mask, times, torch.full_like(times, big)).amin(1, keepdim=True)
        first = torch.where(timestamp_mask.any(1, keepdim=True), first, torch.zeros_like(first))
        h = self.input_norm(self.input_proj(features))
        h = h + self.node_time((times - first), timestamp_mask)
        h = h * node_mask.unsqueeze(-1).to(h.dtype)
        edge_feats = []
        if edges.count:
            t_src, t_dst = times[edges.batch, edges.src], times[edges.batch, edges.dst]
            ok = timestamp_mask[edges.batch, edges.src] & timestamp_mask[edges.batch, edges.dst]
            base = (self.relation_embedding(edges.rel) + self.class_embedding(self.relation_class[edges.rel])
                    + self.evidence_proj(edges.evidence.unsqueeze(-1).to(h.dtype)))
            for direction, sign in ((0, 1.0), (1, -1.0)):
                edge_feats.append(base + self.direction_embedding.weight[direction]
                                  + self.edge_time(sign * (t_dst - t_src), ok))
        else:
            edge_feats = [h.new_zeros((0, h.shape[-1]))] * 2
        states = [h]
        for layer in self.layers:
            h = layer(h, edges, edge_feats) * node_mask.unsqueeze(-1).to(h.dtype)
            states.append(h)
        h = self.hop_mix(torch.cat(states, dim=-1)) * node_mask.unsqueeze(-1).to(h.dtype)
        h, contexts = self.causal(h, edges, self.relation_class)
        h = h * node_mask.unsqueeze(-1).to(h.dtype)
        allowed = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).unsqueeze(1)
        if self.temporal is not None:
            h = self.temporal(h, None, allowed, node_mask, attn_bias=self.pair_bias(times, timestamp_mask))
        latents_out, latents = self.latents(h, node_mask)
        h = self.output_norm(h + latents_out) * node_mask.unsqueeze(-1).to(h.dtype)
        w = node_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
        score = self.pool_query(h).squeeze(-1).float().masked_fill(~node_mask, -1e30)
        attn = (torch.softmax(score, 1) * node_mask).to(h.dtype)
        attn = attn / attn.sum(1, keepdim=True).clamp_min(1e-9)
        pooled = (attn.unsqueeze(-1) * h).sum(1)
        graph_vector = self.graph_norm(self.graph_mix(torch.cat([mean, pooled, latents.mean(1)], dim=-1)))
        return {"nodes": h, "node_mask": node_mask, "graph_vector": graph_vector, "latents": latents,
                "contexts": contexts, "dropped_edges": edges.dropped}
