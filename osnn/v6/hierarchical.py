"""Boundary-aware hierarchical semantic layers (token -> phrase -> sentence -> paragraph -> chunk).

Segments end where a learned boundary detector fires (p_u = sigmoid(w.h_u) > 0.5) or an explicit hint says a unit ends (1 clause, 2 sentence, 3 paragraph /
message), never after a fixed token count; a per-level cap only bounds memory (units beyond it merge into the last segment and are counted in ``overflow``).
Per level: seg(u) = number of boundaries before u (cumulative sum); z_k = sum_u softmax_u(s(h_u)) v(h_u) (scatter attention pooling);
z_k *= exp(L_k - stopgrad(L_k)) with L_k = sum of log pi_u over the model's own decisions (forward value 1, backward a score-function gradient for every unit's boundary logit).
Bottom-up = pooling; top-down = child' = child + g W parent'[seg(child)]. Every segment keeps absolute [start, end) token indices. Cost O(N T d) per level."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..v5.text import WindowAttentionPool
from .layers import make_norm6

NEG = -1e30


def level_caps(tokens: int, levels: int, min_len: int) -> list[int]:
    caps, cur = [], tokens
    for _ in range(levels):
        cur = max(1, math.ceil(cur / min_len))
        caps.append(cur)
    return caps


class BoundaryAwareHierarchy(nn.Module):
    def __init__(self, d: int, chunk_tokens: int, levels: int = 3, min_len: int = 4, norm: str = "rmsnorm", fused: bool = True, target_rate: float = 0.25):
        super().__init__()
        self.levels, self.caps, self.target_rate = levels, level_caps(chunk_tokens, levels, min_len), float(target_rate)
        self.boundary = nn.ModuleList(nn.Linear(d, 1) for _ in range(levels))
        for b in self.boundary:
            nn.init.normal_(b.weight, std=0.02)
            nn.init.constant_(b.bias, math.log(target_rate / (1.0 - target_rate)))
        self.level_embed = nn.Embedding(levels + 1, d)
        nn.init.normal_(self.level_embed.weight, std=0.02)
        self.score_in, self.score_out = nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False)
        self.value = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(levels))
        self.out_norm = nn.ModuleList(make_norm6(norm, d, 1e-6, fused) for _ in range(levels))
        self.topdown = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(levels))
        self.topdown_gate = nn.Parameter(torch.full((levels,), 0.1))
        self.level_tag = nn.Embedding(levels, d)
        nn.init.normal_(self.level_tag.weight, std=0.02)
        self.summary_pool = WindowAttentionPool(d, 1, norm)

    def _segment(self, vecs, valid, forced, last_pos, starts, ends, level: int):
        N, U, d = vecs.shape
        K, dev = self.caps[level], vecs.device
        p = torch.sigmoid(self.boundary[level](vecs).squeeze(-1).float())
        last_valid = valid & (valid.long().cumsum(1) == valid.long().sum(1, keepdim=True))
        end = ((p > 0.5) | forced | last_valid) & valid
        before = end.long().cumsum(1) - end.long()
        seg, overflow = before.clamp_max(K - 1), (before >= K) & valid
        flat = (seg + torch.arange(N, device=dev).unsqueeze(1) * K).reshape(-1)
        s = self.score_out(torch.tanh(self.score_in(vecs) + self.level_embed.weight[level])).squeeze(-1).float().masked_fill(~valid, NEG)
        with torch.no_grad():
            m = s.new_full((N * K,), NEG).scatter_reduce(0, flat, s.reshape(-1), "amax", include_self=True)
        ex = torch.exp(s - m[flat].view(N, U)) * valid.float()
        den = s.new_zeros(N * K).index_add_(0, flat, ex.reshape(-1))
        w = ex / den[flat].view(N, U).clamp_min(1e-9)
        pooled = vecs.new_zeros(N * K, d).index_add_(0, flat, (w.unsqueeze(-1).to(vecs.dtype) * self.value[level](vecs)).reshape(-1, d))
        seg_valid = s.new_zeros(N * K).index_add_(0, flat, valid.float().reshape(-1)).view(N, K) > 0
        decided = valid & ~forced & ~last_valid
        log_pi = torch.where(end, p.clamp_min(1e-6).log(), (1.0 - p).clamp_min(1e-6).log()) * decided.float()
        seg_logpi = s.new_zeros(N * K).index_add_(0, flat, log_pi.reshape(-1)).view(N, K)
        pooled = pooled.view(N, K, d) * torch.exp(seg_logpi - seg_logpi.detach()).unsqueeze(-1).to(vecs.dtype)
        pooled = self.out_norm[level](pooled) * seg_valid.unsqueeze(-1).to(vecs.dtype)
        big = torch.iinfo(torch.long).max // 4

        def reduce(values, init, how):
            return torch.full((N * K,), init, dtype=torch.long, device=dev).scatter_reduce(0, flat, torch.where(valid, values, torch.full_like(values, init)).reshape(-1), how,
                                                                                        include_self=True).view(N, K)
        zero = torch.zeros(N, K, dtype=torch.long, device=dev)
        return {"vecs": pooled, "valid": seg_valid, "seg": seg, "p": p, "overflow": overflow,
                "start": torch.where(seg_valid, reduce(starts, big, "amin"), zero), "end_idx": torch.where(seg_valid, reduce(ends, -big, "amax"), zero),
                "last_pos": torch.where(seg_valid, reduce(last_pos, -1, "amax"), zero)}

    def forward(self, h, valid, token_index, hints=None):
        """h [N,T,d]; valid [N,T]; token_index [N,T] absolute; hints [N,T] int (0 none; l = a level-l unit ends here)."""
        N, T, d = h.shape
        hints = torch.zeros(N, T, dtype=torch.long, device=h.device) if hints is None else hints.long()
        cur, cur_valid = h, valid
        starts, ends = token_index.long(), token_index.long() + 1
        last_pos = torch.arange(T, device=h.device).unsqueeze(0).expand(N, T)
        lv = []
        for level in range(self.levels):
            forced = (hints.gather(1, last_pos.clamp_max(T - 1)) >= (level + 1)) & cur_valid
            r = self._segment(cur, cur_valid, forced, last_pos, starts, ends, level)
            lv.append({**r, "in_valid": cur_valid})
            cur, cur_valid, starts, ends, last_pos = r["vecs"], r["valid"], r["start"], r["end_idx"], r["last_pos"]
        vecs = [r["vecs"] for r in lv]
        for level in range(self.levels - 2, -1, -1):                                  # top-down: parents refine children
            up = vecs[level + 1].gather(1, lv[level + 1]["seg"].unsqueeze(-1).expand(-1, -1, d))
            vecs[level] = (vecs[level] + self.topdown_gate[level + 1] * self.topdown[level + 1](up)) * lv[level]["valid"].unsqueeze(-1).to(h.dtype)
        up = vecs[0].gather(1, lv[0]["seg"].unsqueeze(-1).expand(-1, -1, d))
        h_td = (h + self.topdown_gate[0] * self.topdown[0](up)) * valid.unsqueeze(-1).to(h.dtype)
        tokens = torch.cat([(v + self.level_tag.weight[i].to(v.dtype)) * r["valid"].unsqueeze(-1).to(v.dtype) for i, (v, r) in enumerate(zip(vecs, lv))], dim=1)
        summary, _ = self.summary_pool(tokens, torch.cat([r["valid"] for r in lv], dim=1), tokens.shape[1], 0)
        report = {"segments": [r["valid"].sum(1).float() for r in lv],
                  "boundary_rate": [((r["p"] > 0.5).float() * r["in_valid"]).sum() / r["in_valid"].sum().clamp_min(1) for r in lv],
                  "overflow_units": sum(int(r["overflow"].sum()) for r in lv)}
        return summary.squeeze(1), [(v, r["valid"]) for v, r in zip(vecs, lv)], h_td, lv, report


def boundary_hints_from_segments(segment_ids: torch.Tensor, valid: torch.Tensor, level: int = 3) -> torch.Tensor:
    """A change of ``segment_ids`` (message / source boundary) ends a level-``level`` unit at the token before the change."""
    nxt = torch.cat([segment_ids[:, 1:], segment_ids[:, -1:]], dim=1)
    nxt_valid = torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], dim=1)
    return ((segment_ids != nxt) & valid & nxt_valid).long() * level


def merge_hints(*hints) -> torch.Tensor | None:
    hints = [h for h in hints if h is not None]
    if not hints:
        return None
    out = hints[0].long()
    for h in hints[1:]:
        out = torch.maximum(out, h.long())
    return out
