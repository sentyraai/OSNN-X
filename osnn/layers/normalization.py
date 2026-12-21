"""Interchangeable normalization layers (LayerNorm / RMSNorm) for v5 blocks."""
from __future__ import annotations

import torch
from torch import nn

NORM_KINDS = ("layernorm", "rmsnorm")


class RMSNorm(nn.Module):
    """Root-mean-square normalization. Statistics are computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(dtype)
        return out if self.weight is None else out * self.weight.to(dtype)

    def extra_repr(self) -> str:
        return f"{self.dim}, eps={self.eps}"


def make_norm(kind: str, dim: int, eps: float = 1e-6) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    if kind == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    raise ValueError(f"unknown norm kind {kind!r}; choose from {NORM_KINDS}")
