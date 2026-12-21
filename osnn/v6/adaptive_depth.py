"""Adaptive layer computation for the v6 local encoder: exit heads + a safety-gated early exit.

Training: every layer runs (output = ordinary full-depth output); exit heads (label logits, halt logit, per-token risk probe) are trained by
self-distillation (``training.exit_losses``). Inference with ``adaptive=True``: a chunk (row) leaves the stack only if
    halt_prob >= tau_halt AND normalised uncertainty <= u_max AND max token risk <= r_max AND it has a real token AND layers_done >= min_depth;
exited rows are physically removed from the active batch (real compute saving). An exit only shortens the LOCAL encoder: every chunk still passes
through hierarchy, global reasoning, fusion and the heads, so the exit head never emits a verdict and never suppresses evidence.
Cost: exit heads O(N d) per exit point; saved work (L - depth_used)/L of the layer FLOPs per exited row."""
from __future__ import annotations

import math

import torch
from torch import nn

from .layers import V6BlockSpec, V6Stack, make_norm6

LN2 = math.log(2.0)


class ExitHead(nn.Module):
    def __init__(self, d_model: int, num_labels: int, norm: str = "rmsnorm", fused: bool = True):
        super().__init__()
        self.norm = make_norm6(norm, d_model, 1e-6, fused)
        self.logits, self.halt, self.risk = nn.Linear(2 * d_model, num_labels), nn.Linear(2 * d_model, 1), nn.Linear(d_model, 1)
        nn.init.constant_(self.halt.bias, -2.0)           # start conservative: do not exit

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        h = self.norm(x)
        w = valid.unsqueeze(-1).to(h.dtype)
        mean = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
        peak = h.masked_fill(~valid.unsqueeze(-1), float("-inf")).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, torch.zeros_like(peak))
        feats = torch.cat([mean, peak], dim=-1)
        return self.logits(feats), self.halt(feats).squeeze(-1), self.risk(h).squeeze(-1)


def binary_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    """Largest per-label binary entropy in bits, in [0, 1] (1 = maximally unsure about some label)."""
    p = torch.sigmoid(logits.float()).clamp(1e-6, 1 - 1e-6)
    return (-(p * p.log() + (1 - p) * (1 - p).log()) / LN2).amax(dim=-1)


class AdaptiveDepthStack(V6Stack):
    """``V6Stack`` (same ``layers`` / ``final_norm`` names, so v5 local-encoder weights migrate by name) plus exit heads."""

    def __init__(self, spec: V6BlockSpec, num_layers: int, num_labels: int, exit_layers: list[int], min_depth: int, halt_threshold: float,
                 max_uncertainty: float, max_risk: float, **stack_kwargs):
        super().__init__(spec, num_layers, **stack_kwargs)
        self.num_layers = num_layers
        self.exit_layers = sorted({int(n) for n in exit_layers if 1 <= n < num_layers})
        self.min_depth, self.halt_threshold = int(min_depth), float(halt_threshold)
        self.max_uncertainty, self.max_risk = float(max_uncertainty), float(max_risk)
        names = [str(n) for n in self.exit_layers] + [str(num_layers)]
        self.exits = nn.ModuleDict({n: ExitHead(spec.d_model, num_labels, spec.norm, spec.fused) for n in names})

    def exit_allowed(self, logits, halt, risk_logits, valid):
        p_halt, unc = torch.sigmoid(halt.float()), binary_uncertainty(logits)
        risk = torch.sigmoid(risk_logits.float()).masked_fill(~valid, 0.0).amax(dim=1)
        ok = (p_halt >= self.halt_threshold) & (unc <= self.max_uncertainty) & (risk <= self.max_risk) & valid.any(dim=1)
        return ok, {"halt_prob": p_halt, "uncertainty": unc, "max_token_risk": risk}

    def forward(self, x, positions=None, allowed=None, valid=None, attn_bias=None, adaptive: bool = False):
        if valid is None:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if adaptive:
            return self._forward_adaptive(x, positions, allowed, valid, attn_bias)
        collect = {n: None for n in self.exits.keys()}
        for i in range(self.num_layers):
            x = self.run_layer(i, x, positions, allowed, valid, attn_bias)
            if str(i + 1) in self.exits:
                collect[str(i + 1)] = self.exits[str(i + 1)](x, valid)
        out = self.final_norm(x) * valid.unsqueeze(-1).to(x.dtype)
        info = {"depth_used": torch.full((x.shape[0],), self.num_layers, dtype=torch.long, device=x.device), "exit_counts": [int(k) for k in collect],
                "exit_logits": [v[0] for v in collect.values()], "halt_logits": [v[1] for v in collect.values()], "risk_logits": [v[2] for v in collect.values()]}
        return out, info

    @torch.no_grad()
    def _forward_adaptive(self, x, positions, allowed, valid, attn_bias):
        N = x.shape[0]
        out = torch.zeros_like(x)
        depth = torch.full((N,), self.num_layers, dtype=torch.long, device=x.device)
        active = torch.arange(N, device=x.device)
        cur, pos, alw, val, bias = x, positions, allowed, valid, attn_bias
        for i in range(self.num_layers):
            cur = self.layers[i](cur, pos, alw, val, bias)
            done = i + 1
            if done in self.exit_layers and done >= self.min_depth and active.numel():
                ok, _ = self.exit_allowed(*self.exits[str(done)](cur, val), val)
                if bool(ok.any()):
                    idx = ok.nonzero(as_tuple=True)[0]
                    out[active[idx]] = self.final_norm(cur[idx]) * val[idx].unsqueeze(-1).to(cur.dtype)
                    depth[active[idx]] = done
                    keep = (~ok).nonzero(as_tuple=True)[0]
                    active, cur, val = active[keep], cur[keep], val[keep]
                    pos = None if pos is None else pos[keep]
                    alw = None if alw is None else alw[keep]
                    bias = None if bias is None else bias[keep]
                    if active.numel() == 0:
                        break
        if active.numel():
            out[active] = self.final_norm(cur) * val.unsqueeze(-1).to(cur.dtype)
        return out, {"depth_used": depth, "exit_counts": self.exit_layers}


def depth_report(depth: torch.Tensor, num_layers: int, valid_rows: torch.Tensor | None = None) -> dict:
    d = depth.float() if valid_rows is None else depth[valid_rows].float()
    if d.numel() == 0:
        return {"mean_depth": float("nan"), "early_exit_fraction": 0.0, "layer_fraction_saved": 0.0}
    return {"mean_depth": float(d.mean()), "early_exit_fraction": float((d < num_layers).float().mean()), "layer_fraction_saved": float(1.0 - d.mean() / num_layers),
            "histogram": {int(k): int((d == k).sum()) for k in d.unique()}}
