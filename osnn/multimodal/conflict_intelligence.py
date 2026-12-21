"""Pairwise cross-modal disagreement head; differences are not automatically malicious."""
from __future__ import annotations

import torch
from torch import nn


class CrossModalConflictHead(nn.Module):
    PAIRS = (("text", "image"), ("text", "audio"), ("text", "video"),
             ("image", "audio"), ("image", "video"), ("audio", "video"))

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pair_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 4), nn.Linear(d_model * 4, d_model),
                          nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
            for _ in self.PAIRS
        ])

    def forward(self, representations: dict[str, torch.Tensor], present: dict[str, torch.Tensor]):
        reference = representations["text"]
        logits, mask = [], []
        for (left, right), head in zip(self.PAIRS, self.pair_heads):
            left_present, right_present = present[left], present[right]
            valid = left_present & right_present
            a, b = representations[left], representations[right]
            pair = torch.cat([a, b, torch.abs(a - b), a * b], dim=-1)
            score = head(pair).squeeze(-1)
            logits.append(score)
            mask.append(valid)
        return torch.stack(logits, dim=-1), torch.stack(mask, dim=-1)
