"""V6 heads: the v5 ``SecurityHeads`` plus an ordinal (CORAL-style) severity head compatible with the v5 severity cross-entropy, a prototype head and an ensemble head."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..v5.heads import SecurityHeads
from .uncertainty import EnsembleHeads, PrototypeHead


class OrdinalSeverityHead(nn.Module):
    """P(severity > k) = sigmoid(f(x) - b_k) with ordered thresholds; returns class log-probabilities (so the v5 CE applies unchanged) and the scalar score f(x)."""

    def __init__(self, d: int, classes: int, dropout: float):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))
        self.base = nn.Parameter(torch.tensor(-1.0))
        self.gaps = nn.Parameter(torch.zeros(max(classes - 2, 0)))
        self.classes = classes

    def thresholds(self):
        if self.classes < 2:
            return self.base.view(1)[:0]
        return torch.cat([self.base.view(1), self.base + (F.softplus(self.gaps) + 0.1).cumsum(0)])

    def forward(self, x):
        score = self.f(x).squeeze(-1).float()
        cum = torch.sigmoid(score.unsqueeze(-1) - self.thresholds().float())
        ones, zeros = torch.ones_like(cum[:, :1]), torch.zeros_like(cum[:, :1])
        return (torch.cat([ones, cum], -1) - torch.cat([cum, zeros], -1)).clamp_min(1e-6).log(), score


class V6Heads(SecurityHeads):
    def __init__(self, cfg, opts):
        super().__init__(cfg, opts)
        d, enabled = cfg.d_model, set(opts.heads)
        if self.severity is not None and opts.ordinal_severity:
            self.severity = None
            self.severity_ordinal = OrdinalSeverityHead(d, cfg.severity_classes, cfg.dropout)
        else:
            self.severity_ordinal = None
        self.prototype = PrototypeHead(d, cfg.num_labels, opts.prototypes_per_class) if "prototype" in enabled else None
        self.ensemble = EnsembleHeads(d, cfg.num_labels, opts.ensemble_members) if "ensemble" in enabled else None

    def forward(self, x, agent_vec, prov_vec):
        out = super().forward(x, agent_vec, prov_vec)
        if self.severity_ordinal is not None:
            out["severity_logits"], out["severity_score"] = self.severity_ordinal(x)
        if self.prototype is not None:
            out["prototype_logits"], out["prototype_distance"], out["prototype_embedding"] = self.prototype(x)
        if self.ensemble is not None:
            out["ensemble_logits"], out["ensemble_mean_logits"], out["epistemic_uncertainty"] = self.ensemble(x)
        return out
