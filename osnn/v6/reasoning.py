"""V6 global reasoning over chunks: the v5 layer kinds on fused v6 blocks plus
  linear     kernelised linear attention across ALL chunks, O(C F D)
  retrieval  evidence-driven retrieval: each chunk attends to itself and the top-k chunks ranked by a learned relevance (chunk state + risk); log-sigmoid(relevance) biases the logits
  glcomm     global-local residual communication: chunks read the evidence tokens, then the evidence tokens read the updated chunk states
plus ``AdaptiveContextAggregator`` (input-dependent mixture of attention / mean / peak / risk-weighted pooling) and an optional ``CrossDocumentMemory`` consulted only
when explicit memory vectors are supplied. Geometry comes only from absolute chunk offsets (never tensor index), exactly as in v5."""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.masks import build_pattern_mask, valid_pair_mask
from ..layers.memory_attention import LatentBottleneck, MultiScaleChunkAggregator
from ..layers.residual import depth_residual_scale
from ..v5.text import WindowAttentionPool, _block_cfg, chunk_position_features
from .layers import V6Block, V6CrossBlock, make_block_spec, make_norm6


class RetrievalLayer(nn.Module):
    def __init__(self, spec, top_k: int):
        super().__init__()
        self.k = int(top_k)
        self.relevance = nn.Linear(spec.d_model, 1)
        self.risk_scale = nn.Parameter(torch.tensor(0.5))
        self.block = V6Block(spec)

    def forward(self, x, chunk_pos, chunk_valid, risk):
        B, C, _ = x.shape
        rel = self.relevance(x).squeeze(-1) + self.risk_scale * risk.detach()
        top = rel.float().masked_fill(~chunk_valid, float("-inf")).topk(min(self.k, C), dim=-1).indices
        selected = torch.zeros(B, C, dtype=torch.bool, device=x.device).scatter(1, top, True) & chunk_valid
        allowed = (selected.unsqueeze(1) | torch.eye(C, dtype=torch.bool, device=x.device).unsqueeze(0)) & chunk_valid.unsqueeze(1) & chunk_valid.unsqueeze(2)
        bias = F.logsigmoid(rel.float()).unsqueeze(1).unsqueeze(1).expand(B, 1, C, C)
        return self.block(x, chunk_pos, allowed.unsqueeze(1), chunk_valid, bias), selected


class GlobalLocalComm(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.read, self.write = V6CrossBlock(spec), V6CrossBlock(spec, with_ffn=False)

    def forward(self, x, ev, ev_pos, ev_valid, chunk_pos, chunk_valid, unit: float):
        x = self.read(x, ev, allowed=valid_pair_mask(chunk_valid, ev_valid), q_pos=chunk_pos, k_pos=ev_pos.float() / unit, valid_q=chunk_valid)
        ev = self.write(ev, x, allowed=valid_pair_mask(ev_valid, chunk_valid), q_pos=ev_pos.float() / unit, k_pos=chunk_pos, valid_q=ev_valid)
        return x, ev


class AdaptiveContextAggregator(nn.Module):
    AGGS = ("attention", "mean", "peak", "risk")

    def __init__(self, d: int, norm: str, fused: bool):
        super().__init__()
        self.pool = WindowAttentionPool(d, 1, "rmsnorm" if norm == "rmsnorm" else "layernorm")
        self.proj = nn.ModuleList(nn.Linear(d, d) for _ in self.AGGS)
        self.gate = nn.Linear(2 * d, len(self.AGGS))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.out_norm = make_norm6(norm, d, 1e-6, fused)

    def forward(self, x, valid, risk):
        B, C, d = x.shape
        pooled, _ = self.pool(x, valid, C, 0)
        w = valid.unsqueeze(-1).to(x.dtype)
        mean = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
        peak = x.masked_fill(~valid.unsqueeze(-1), float("-inf")).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, torch.zeros_like(peak))
        rw = torch.nan_to_num(torch.softmax(risk.float().masked_fill(~valid, float("-inf")), dim=1), nan=0.0).to(x.dtype)
        feats = [pooled.squeeze(1), mean, peak, (x * rw.unsqueeze(-1)).sum(1)]
        g = torch.softmax(self.gate(torch.cat([mean, peak], dim=-1)).float(), dim=-1).to(x.dtype)
        return self.out_norm(sum(g[:, i:i + 1] * self.proj[i](f) for i, f in enumerate(feats))), g


class CrossDocumentMemory(nn.Module):
    def __init__(self, spec, slots: int):
        super().__init__()
        self.slots = int(slots)
        self.slot_embed = nn.Embedding(slots, spec.d_model)
        nn.init.normal_(self.slot_embed.weight, std=0.02)
        self.block = V6CrossBlock(replace(spec, rope=False))

    def forward(self, x, chunk_valid, memory, memory_mask):
        if memory.shape[1] > self.slots:
            raise ValueError(f"memory has {memory.shape[1]} slots; the model was built for at most {self.slots}")
        mem = memory + self.slot_embed.weight[: memory.shape[1]].to(memory.dtype)
        return self.block(x, mem, allowed=valid_pair_mask(chunk_valid, memory_mask), valid_q=chunk_valid)


class V6GlobalEncoder(nn.Module):
    def __init__(self, cfg, opts):
        super().__init__()
        d = cfg.d_model
        self.opts, self.unit = opts, float(cfg.chunk_tokens)
        self.stride, self.max_context = float(opts.chunk_stride or cfg.chunk_tokens), float(cfg.max_context_tokens)
        self.kinds = opts.resolved_global_layers(cfg.n_global_layers)
        spec = replace(make_block_spec(cfg, opts, opts.global_kv_heads, "global"), residual_scale=depth_residual_scale(opts.residual_scale, len(self.kinds)))
        v5_block = replace(_block_cfg(cfg, opts, opts.global_kv_heads), residual_scale=depth_residual_scale(opts.residual_scale, len(self.kinds))) \
            if "latent" in self.kinds else None
        layers = []
        for kind in self.kinds:
            if kind in ("window", "local_global", "full"):
                layers.append(V6Block(spec))
            elif kind == "linear":
                layers.append(V6Block(replace(spec, attention="linear"), attention="linear"))
            elif kind == "retrieval":
                layers.append(RetrievalLayer(spec, opts.retrieval_top_k))
            elif kind == "evidence":
                layers.append(V6CrossBlock(spec))
            elif kind == "glcomm":
                layers.append(GlobalLocalComm(spec))
            elif kind == "latent":
                layers.append(LatentBottleneck(v5_block, opts.latent_tokens))
            else:
                layers.append(MultiScaleChunkAggregator(d, tuple(opts.chunk_scales)))
        self.layers = nn.ModuleList(layers)
        self.position_proj, self.position_gate = nn.Linear(13, d, bias=False), nn.Parameter(torch.tensor(0.0))
        self.chunk_index = nn.Embedding(opts.max_chunks, d)
        nn.init.normal_(self.chunk_index.weight, std=0.02)
        self.risk, self.risk_to_state = nn.Linear(d, 1), nn.Linear(1, d, bias=False)
        nn.init.normal_(self.risk_to_state.weight, std=0.02)
        self.final_norm = make_norm6(opts.norm, d, 1e-6, opts.fused_kernels)
        self.aggregator = AdaptiveContextAggregator(d, opts.norm, opts.fused_kernels) if opts.adaptive_aggregation else None
        if self.aggregator is None:
            self.doc_pool, self.doc_mix = WindowAttentionPool(d, 1, opts.norm), nn.Linear(3 * d, d)
            self.doc_norm = make_norm6(opts.norm, d, 1e-6, opts.fused_kernels)
        self.memory = CrossDocumentMemory(spec, opts.memory_slots) if opts.cross_document_memory else None
        self.ev_risk = nn.Linear(d, 1) if "glcomm" in self.kinds else None

    def forward(self, summaries, offsets, chunk_valid, ev, ev_pos, ev_valid, memory=None, memory_mask=None):
        B, C, d = summaries.shape
        o = self.opts
        feats, is_first, is_last = chunk_position_features(offsets, chunk_valid, self.max_context, self.unit)
        index = (offsets.float() / self.stride).round().long().clamp(0, o.max_chunks - 1)
        x = summaries + torch.sigmoid(self.position_gate) * self.position_proj(feats.to(summaries.dtype)) + self.chunk_index(index)
        x = x * chunk_valid.unsqueeze(-1).to(x.dtype)
        risk = self.risk(x).squeeze(-1)
        x = x + self.risk_to_state(torch.sigmoid(risk).unsqueeze(-1).to(x.dtype)) * chunk_valid.unsqueeze(-1).to(x.dtype)
        flags, m = is_first | is_last, min(o.global_top_chunks, C)
        if m:
            top = risk.float().masked_fill(~chunk_valid, float("-inf")).topk(m, dim=-1).indices
            flags = flags | torch.zeros_like(flags).scatter(1, top, True)
        flags = flags & chunk_valid
        chunk_pos = offsets.float() / self.unit
        aux = {"retrieved": []}
        for kind, layer in zip(self.kinds, self.layers):
            if kind in ("window", "local_global", "full"):
                pattern = {"window": "sliding", "local_global": "global_local", "full": "full"}[kind]
                x = layer(x, chunk_pos, build_pattern_mask(pattern, chunk_pos, chunk_pos, chunk_valid, chunk_valid, window=o.global_window, global_q=flags, global_k=flags), chunk_valid)
            elif kind == "linear":
                x = layer(x, chunk_pos, None, chunk_valid)
            elif kind == "retrieval":
                x, selected = layer(x, chunk_pos, chunk_valid, risk)
                aux["retrieved"].append(selected)
            elif kind == "evidence":
                x = layer(x, ev, allowed=valid_pair_mask(chunk_valid, ev_valid), q_pos=chunk_pos, k_pos=ev_pos.float() / self.unit, valid_q=chunk_valid)
            elif kind == "glcomm":
                x, ev = layer(x, ev, ev_pos, ev_valid, chunk_pos, chunk_valid, self.unit)
            elif kind == "latent":
                x, _ = layer(x, chunk_valid)
            else:
                x = (x + layer(x, offsets, chunk_valid)) * chunk_valid.unsqueeze(-1).to(x.dtype)
        aux["memory_used"] = False
        if memory is not None:
            if self.memory is None:
                raise ValueError("memory vectors were supplied but cross_document_memory is disabled")
            x = self.memory(x, chunk_valid, memory, memory_mask if memory_mask is not None else torch.ones(memory.shape[:2], dtype=torch.bool, device=x.device))
            aux["memory_used"] = True
        x = self.final_norm(x) * chunk_valid.unsqueeze(-1).to(x.dtype)
        if self.aggregator is not None:
            document, aux["aggregation_weights"] = self.aggregator(x, chunk_valid, risk)
        else:
            pooled, _ = self.doc_pool(x, chunk_valid, C, 0)
            w = chunk_valid.unsqueeze(-1).to(x.dtype)
            mean = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
            peak = x.masked_fill(~chunk_valid.unsqueeze(-1), float("-inf")).amax(1)
            peak = torch.where(chunk_valid.any(1, keepdim=True), peak, torch.zeros_like(peak))
            document = self.doc_norm(self.doc_mix(torch.cat([pooled.squeeze(1), mean, peak], dim=-1)))
        aux["evidence"] = ev
        aux["evidence_risk"] = self.ev_risk(ev).squeeze(-1) if self.ev_risk is not None and ev.shape[1] else None
        return x, document, risk, flags, aux
