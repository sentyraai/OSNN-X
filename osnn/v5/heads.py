"""v5 security heads. Every head is a real trainable module; losses are applied only when labels exist."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class HierarchicalLabelHead(nn.Module):
    """P(label) = P(parent group) * P(label | parent): child probability can never exceed its parent's."""

    def __init__(self, d: int, num_labels: int, groups: list[int] | None, dropout: float):
        super().__init__()
        groups = list(groups) if groups is not None else [0] * num_labels
        self.register_buffer("groups", torch.tensor(groups, dtype=torch.long), persistent=False)
        self.num_groups = max(groups) + 1
        self.group_head = nn.Linear(d, self.num_groups)
        self.child = nn.Sequential(nn.Linear(d + self.num_groups, d // 2), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(d // 2, num_labels))

    def forward(self, x: torch.Tensor):
        group = self.group_head(x)
        child = self.child(torch.cat([x, torch.sigmoid(group)], dim=-1))
        log_p = (F.logsigmoid(group.float())[:, self.groups] + F.logsigmoid(child.float()))
        logit = log_p - torch.log1p(-log_p.exp().clamp(max=1.0 - 1e-6))
        return logit.to(x.dtype), group, child


def _mlp(d_in: int, d_hidden: int, d_out: int, norm: bool = True) -> nn.Sequential:
    layers = [nn.LayerNorm(d_in)] if norm else []
    return nn.Sequential(*layers, nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class SecurityHeads(nn.Module):
    def __init__(self, cfg, opts):
        super().__init__()
        d, enabled = cfg.d_model, set(opts.heads)
        self.enabled = enabled
        self.hierarchical = HierarchicalLabelHead(d, cfg.num_labels, opts.label_groups, cfg.dropout) \
            if "hierarchical" in enabled else None
        self.flat = None if self.hierarchical is not None else nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d // 2, cfg.num_labels))
        self.severity = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(d // 2, cfg.severity_classes)) if "severity" in enabled else None
        families = opts.num_attack_families or cfg.num_labels
        self.family = _mlp(d, d // 2, families) if "family" in enabled else None
        self.unknown = _mlp(d, d // 4, 1) if "unknown" in enabled else None
        self.ood = _mlp(d, d // 4, 1) if "open_set" in enabled else None          # open-set uncertainty head
        self.contrastive = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(),
                                         nn.Linear(d // 2, 128)) if "contrastive" in enabled else None
        self.agent_risk = _mlp(2 * d, d // 2, 1) if "agent_risk" in enabled else None
        self.provenance_risk = _mlp(2 * d, d // 2, 1) if "provenance_risk" in enabled else None

    def forward(self, x: torch.Tensor, agent_vec: torch.Tensor, prov_vec: torch.Tensor) -> dict:
        out = {}
        if self.hierarchical is not None:
            out["document_logits"], out["hier_group_logits"], out["hier_child_logits"] = self.hierarchical(x)
        else:
            out["document_logits"] = self.flat(x)
        if self.severity is not None:
            out["severity_logits"] = self.severity(x)
        if self.family is not None:
            out["family_logits"] = self.family(x)
        if self.unknown is not None:
            out["unknown_logits"] = self.unknown(x).squeeze(-1)
        if self.ood is not None:
            out["ood_logits"] = self.ood(x).squeeze(-1)
        else:
            out["ood_logits"] = x.new_zeros(x.shape[0])
        if self.contrastive is not None:
            out["contrastive_embeddings"] = F.normalize(self.contrastive(x), dim=-1)
        if self.agent_risk is not None:
            out["agent_risk_logits"] = self.agent_risk(torch.cat([x, agent_vec], -1)).squeeze(-1)
        if self.provenance_risk is not None:
            out["provenance_risk_logits"] = self.provenance_risk(torch.cat([x, prov_vec], -1)).squeeze(-1)
        return out
