"""Relative-time encodings with explicit timestamp validity (missing time is never silently zero)."""
from __future__ import annotations

import math

import torch
from torch import nn


class TimeEncoder(nn.Module):
    """Encodes a signed time difference; invalid pairs get a zero difference plus a validity flag."""

    def __init__(self, d_model: int, time_scale: float = 1.0, scales=(1.0, 10.0, 100.0, 1000.0)):
        super().__init__()
        self.time_scale = float(time_scale)
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32), persistent=False)
        self.proj = nn.Linear(2 * len(scales) + 3, d_model)

    def forward(self, delta: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        dt = delta.float().masked_fill(~valid, 0.0) * self.time_scale
        phase = dt.unsqueeze(-1) / self.scales
        sign_log = torch.sign(dt) * torch.log1p(dt.abs()) / 10.0
        feats = torch.cat([phase.sin(), phase.cos(), sign_log.unsqueeze(-1), valid.float().unsqueeze(-1),
                           ((dt < 0) & valid).float().unsqueeze(-1)], dim=-1)
        return self.proj(feats.to(self.proj.weight.dtype))


class TemporalPairBias(nn.Module):
    """Per-head additive bias over log-bucketed signed time difference of node pairs.
    Pairs with an unknown timestamp share one learned 'unknown' bucket. Context only: it never creates edges."""

    def __init__(self, heads: int, buckets: int = 16, time_scale: float = 1.0):
        super().__init__()
        self.buckets, self.time_scale = buckets, float(time_scale)
        self.embedding = nn.Embedding(2 * buckets + 1, heads)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, times: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        dt = (times.float().unsqueeze(1) - times.float().unsqueeze(2)) * self.time_scale  # key - query
        pair_valid = valid.unsqueeze(1) & valid.unsqueeze(2)
        bucket = (torch.log1p(dt.abs()) / math.log(2.0)).long().clamp(0, self.buckets - 1)
        idx = torch.where(dt < 0, bucket + self.buckets, bucket)
        idx = torch.where(pair_valid, idx, torch.full_like(idx, 2 * self.buckets))
        return self.embedding(idx).permute(0, 3, 1, 2)
