"""Stochastic depth (DropPath) with a depth-linear schedule."""
from __future__ import annotations

import torch
from torch import nn


class DropPath(nn.Module):
    """Drops the whole residual branch per sample during training."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("drop_path probability must be in [0, 1)")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:
        return f"p={self.p}"


def drop_path_rates(num_layers: int, max_rate: float, schedule: str = "linear") -> list[float]:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if not 0.0 <= max_rate < 1.0:
        raise ValueError("max_rate must be in [0, 1)")
    if schedule == "constant":
        return [float(max_rate)] * num_layers
    if schedule != "linear":
        raise ValueError("schedule must be 'linear' or 'constant'")
    if num_layers == 1:
        return [float(max_rate)]
    return [float(max_rate) * i / (num_layers - 1) for i in range(num_layers)]
