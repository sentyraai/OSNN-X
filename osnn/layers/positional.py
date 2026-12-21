"""Position mechanisms: RoPE (float positions), T5-style relative bias, sinusoidal features."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RotaryEmbedding(nn.Module):
    """Rotary embeddings over arbitrary (possibly fractional or very large) positions.

    Angles are computed in float32 from explicit position tensors, so absolute
    document offsets beyond 2^16 stay representable and chunk/document positions
    can be supplied independently of tensor index order.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE head_dim must be a positive even integer")
        if theta <= 1.0:
            raise ValueError("RoPE theta must be > 1")
        inv = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device)
        return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [B, T, D/2] (half-split convention)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class RelativePositionBias(nn.Module):
    """Learned per-head bias over log-bucketed relative distance (bidirectional)."""

    def __init__(self, num_heads: int, num_buckets: int = 32, max_distance: float = 128.0):
        super().__init__()
        if num_buckets < 4 or num_buckets % 2:
            raise ValueError("num_buckets must be an even integer >= 4")
        self.num_buckets = num_buckets
        self.max_distance = float(max_distance)
        self.embedding = nn.Embedding(num_buckets, num_heads)
        nn.init.zeros_(self.embedding.weight)

    def _bucket(self, relative: torch.Tensor) -> torch.Tensor:
        half = self.num_buckets // 2
        sign_bucket = (relative > 0).long() * half
        distance = relative.abs()
        max_exact = half // 2
        exact = distance.clamp_max(max_exact - 1).long()
        scaled = torch.log(distance.clamp_min(1.0) / max_exact) / math.log(self.max_distance / max_exact)
        large = (max_exact + scaled * (half - max_exact)).long().clamp(max_exact, half - 1)
        return sign_bucket + torch.where(distance < max_exact, exact, large)

    def forward(self, q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        relative = k_pos.float().unsqueeze(1) - q_pos.float().unsqueeze(2)  # [B, Tq, Tk]
        return self.embedding(self._bucket(relative)).permute(0, 3, 1, 2)  # [B, H, Tq, Tk]


def sinusoidal_features(positions: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Continuous sinusoidal features of arbitrary-valued positions: [...] -> [..., dim]."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    half = (dim + 1) // 2
    freq = torch.exp(-math.log(max_period) * torch.arange(half, device=positions.device, dtype=torch.float32) / half)
    angles = positions.float().unsqueeze(-1) * freq
    return torch.cat([angles.sin(), angles.cos()], dim=-1)[..., :dim]


def local_positions(valid: torch.Tensor) -> torch.Tensor:
    """Position of each real token counted over real tokens only (padding-side invariant)."""
    return (valid.long().cumsum(dim=-1) - 1).clamp_min(0)
