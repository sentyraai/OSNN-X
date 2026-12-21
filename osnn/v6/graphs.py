"""V6 graph computation on the v5 sparse edge-list encoder (no dense adjacency).
* ``segment_sparsemax``  per-destination sparsemax over incoming edges (Martins & Astudillo 2016): exact zeros for irrelevant neighbours => adaptive neighbourhood size. O(E log E).
* ``V6RelationalLayer``  v5 layer + optional sparsemax attention + trust-boundary-aware aggregation: latent trust t = sigmoid(w.h); an incoming message is split by
                         e = sigmoid(kappa (t_dst - t_src)) (probability it ESCALATES from lower to higher trust); the two parts use different output projections
                         (zero-initialised escalation branch => starts identical to v5). t has no direct label: shaped by downstream losses only.
* ``GraphEncoderV6``     v5 ``GraphEncoderV5`` with those layers (causal / correlational separation, temporal encoding, multi-hop readout inherited)."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..layers.graphs.encoder import GraphEncoderV5, RelationalGraphAttentionLayer
from ..layers.graphs.sparse_ops import EdgeBatch, segment_softmax


def segment_sparsemax(scores: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Sparsemax of ``scores`` [E, H] within groups of edges sharing ``index`` [E]."""
    E, H = scores.shape
    if E == 0:
        return scores
    z = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32)
    seg = (index.unsqueeze(1) * H + torch.arange(H, device=z.device)).reshape(-1)
    val = z.reshape(-1)
    order = val.argsort(descending=True, stable=True)
    order = order[seg[order].argsort(stable=True)]                      # sorted by segment, then score descending
    s_seg, s_val = seg[order], val[order]
    counts = torch.bincount(s_seg, minlength=num_segments * H)
    starts = counts.cumsum(0) - counts
    rank = torch.arange(s_val.numel(), device=z.device) - starts[s_seg] + 1
    csum = s_val.cumsum(0)
    base = torch.where(starts[s_seg] > 0, csum[(starts[s_seg] - 1).clamp_min(0)], torch.zeros_like(csum))
    support = (1.0 + rank * s_val) > (csum - base)
    k = torch.zeros(num_segments * H, device=z.device, dtype=z.dtype).index_add_(0, s_seg, support.to(z.dtype)).clamp_min(1.0)
    top = csum.numel() - 1
    last = (starts + k.long() - 1).clamp(0, top)
    prev = torch.where(starts > 0, csum[(starts - 1).clamp(0, top)], torch.zeros_like(csum[last]))
    tau = (csum[last] - prev - 1.0) / k
    out = torch.empty_like(val)
    out[order] = (s_val - tau[s_seg]).clamp_min(0.0)
    return out.view(E, H).to(scores.dtype)


class V6RelationalLayer(RelationalGraphAttentionLayer):
    def __init__(self, d, heads, num_relations, norm, ffn, expansion, dropout, layerscale_init, residual_scale, adaptive: bool = True, trust: bool = True):
        super().__init__(d, heads, num_relations, norm, ffn, expansion, dropout, layerscale_init, residual_scale)
        self.adaptive, self.trust = bool(adaptive), bool(trust)
        if trust:
            self.trust_head = nn.Linear(d, 1)
            self.log_kappa = nn.Parameter(torch.tensor(0.0))
            self.out_escalate = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.out_escalate.weight)

    def forward(self, h, edges: EdgeBatch, edge_feats):
        B, N, d = h.shape
        x = self.norm1(h).reshape(B * N, d)
        total = x.new_zeros((B * N, d))
        if edges.count:
            log_evidence = edges.evidence.log().unsqueeze(-1).to(x.dtype)
            t = torch.sigmoid(self.trust_head(x).squeeze(-1).float()) if self.trust else None
            norm_fn = segment_sparsemax if self.adaptive else segment_softmax
            for direction in (0, 1):
                s_flat, t_flat = (edges.src_flat, edges.dst_flat) if direction == 0 else (edges.dst_flat, edges.src_flat)
                q = self.q(x[t_flat]).view(-1, self.heads, self.dh)
                k = (self.k(x[s_flat]) + self.k_edge(edge_feats[direction])).view(-1, self.heads, self.dh)
                v = (self.v(x[s_flat]) + self.v_edge(edge_feats[direction])).view(-1, self.heads, self.dh)
                score = (q * k).sum(-1) / math.sqrt(self.dh) + self.rel_bias[direction](edges.rel) + log_evidence
                message = (norm_fn(score, t_flat, B * N).unsqueeze(-1) * v).reshape(-1, d)
                if self.trust and direction == 0:
                    esc = torch.sigmoid(self.log_kappa.exp() * (t[t_flat] - t[s_flat]) * 4.0).unsqueeze(-1).to(message.dtype)
                    agg_e = x.new_zeros((B * N, d)).index_add_(0, t_flat, message * esc)
                    agg_n = x.new_zeros((B * N, d)).index_add_(0, t_flat, message * (1.0 - esc))
                    total = total + self.out_in(agg_n) + self.out_escalate(agg_e) + self.out_in(agg_e)
                else:
                    total = total + (self.out_in if direction == 0 else self.out_out)(x.new_zeros((B * N, d)).index_add_(0, t_flat, message))
        h = self.res1(h, self.drop(total.view(B, N, d)))
        return self.res2(h, self.drop(self.ffn(self.norm2(h))))


class GraphEncoderV6(GraphEncoderV5):
    def __init__(self, input_dim: int, d_model: int, heads: int, layers: int, relation_classes, adaptive: bool = True, trust: bool = True, **kwargs):
        super().__init__(input_dim, d_model, heads, layers, relation_classes, **kwargs)
        norm, ffn = kwargs.get("norm", "rmsnorm"), kwargs.get("ffn", "swiglu")
        self.layers = nn.ModuleList(
            V6RelationalLayer(d_model, heads, self.num_relations, norm, ffn, kwargs.get("expansion", 2.0), kwargs.get("dropout", 0.0), kwargs.get("layerscale_init", 0.1),
                              1.0 / math.sqrt(2.0 * max(1, layers)), adaptive, trust) for _ in range(layers))
