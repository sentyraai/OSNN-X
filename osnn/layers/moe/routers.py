"""Modality-level routing and learned output aggregation."""
from __future__ import annotations

import math

import torch
from torch import nn

from .sparse import MoEAux, SparseMoE


class ModalityMoE(nn.Module):
    """Routes pooled modality representations [B, M, d] to experts, conditioned on modality identity."""

    def __init__(self, d_model: int, num_modalities: int, num_experts: int, top_k: int = 2, **kw):
        super().__init__()
        self.modality = nn.Embedding(num_modalities, d_model)
        nn.init.normal_(self.modality.weight, std=0.02)
        self.moe = SparseMoE(d_model, num_experts, top_k, name="modality", **kw)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor):
        tagged = tokens + self.modality.weight.unsqueeze(0).to(tokens.dtype)
        update, aux = self.moe(tagged, present)
        return tokens + update, aux


class OutputRouter(nn.Module):
    """Mixes candidate logit sets with input-dependent weights (replaces a fixed fusion constant)."""

    def __init__(self, d_model: int, num_routes: int, prior: list[float] | None = None):
        super().__init__()
        self.gate = nn.Linear(d_model, num_routes)
        nn.init.normal_(self.gate.weight, std=0.01)
        prior = prior or [1.0 / num_routes] * num_routes
        with torch.no_grad():
            self.gate.bias.copy_(torch.log(torch.tensor(prior).clamp_min(1e-6)))

    def forward(self, summary: torch.Tensor, candidates: torch.Tensor):
        weights = torch.softmax(self.gate(summary).float(), dim=-1).to(candidates.dtype)  # [B, R]
        return (weights.unsqueeze(-1) * candidates).sum(1), weights
