"""Residual-path controls: LayerScale, fixed residual scaling, gated residuals, DropPath."""
from __future__ import annotations

import math

import torch
from torch import nn

from .stochastic_depth import DropPath

GATE_MODES = (None, "channel", "dynamic")


class LayerScale(nn.Module):
    """Learnable per-channel branch scale (CaiT / DINOv2 style)."""

    def __init__(self, dim: int, init: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma.to(x.dtype)


def depth_residual_scale(mode, depth: int) -> float:
    """'none' -> 1; 'depth' -> 1/sqrt(2*depth) (keeps residual-stream variance bounded); float -> itself."""
    if mode in (None, "none"):
        return 1.0
    if mode == "depth":
        return 1.0 / math.sqrt(2.0 * max(1, depth))
    value = float(mode)
    if not 0.0 < value <= 1.0:
        raise ValueError("numeric residual scale must be in (0, 1]")
    return value


class ResidualBranch(nn.Module):
    """y = x + DropPath(gate * scale * LayerScale(branch)).

    gated='channel': learned per-channel sigmoid gate (initialised mostly open).
    gated='dynamic': input-dependent sigmoid gate from [x, branch] (initialised mostly open).
    """

    def __init__(self, dim: int, layerscale_init: float | None = None, scale: float = 1.0,
                 gated: str | None = None, gate_init: float = 2.0, drop_path: float = 0.0):
        super().__init__()
        if gated not in GATE_MODES:
            raise ValueError(f"gated must be one of {GATE_MODES}")
        self.scale = float(scale)
        self.layerscale = LayerScale(dim, layerscale_init) if layerscale_init is not None else None
        self.gated = gated
        if gated == "channel":
            self.gate = nn.Parameter(torch.full((dim,), float(gate_init)))
        elif gated == "dynamic":
            self.gate_proj = nn.Linear(dim * 2, dim)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, float(gate_init))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        if self.layerscale is not None:
            branch = self.layerscale(branch)
        if self.scale != 1.0:
            branch = branch * self.scale
        if self.gated == "channel":
            branch = branch * torch.sigmoid(self.gate).to(branch.dtype)
        elif self.gated == "dynamic":
            branch = branch * torch.sigmoid(self.gate_proj(torch.cat([x, branch], dim=-1)))
        return x + self.drop_path(branch)
