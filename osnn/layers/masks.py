"""Boolean attention-pattern builders. True = attention allowed. Shapes: [B, 1, Tq, Tk].

Every pattern is defined from explicit position tensors (not tensor index), so patterns stay
correct when chunks are physically reordered or have non-uniform offsets.
"""
from __future__ import annotations

import torch

PATTERNS = ("full", "sliding", "dilated", "global_local", "strided")


def valid_pair_mask(valid_q: torch.Tensor, valid_k: torch.Tensor) -> torch.Tensor:
    return (valid_q.bool().unsqueeze(2) & valid_k.bool().unsqueeze(1)).unsqueeze(1)


def _delta(q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
    return (k_pos.float().unsqueeze(1) - q_pos.float().unsqueeze(2)).abs()


def sliding_window_mask(q_pos, k_pos, window: float) -> torch.Tensor:
    if window < 0:
        raise ValueError("window must be non-negative")
    return (_delta(q_pos, k_pos) <= float(window)).unsqueeze(1)


def dilated_window_mask(q_pos, k_pos, window: int, dilation: int) -> torch.Tensor:
    if window < 0 or dilation < 1:
        raise ValueError("window must be >= 0 and dilation >= 1")
    d = _delta(q_pos, k_pos)
    on_grid = torch.remainder(d.round(), float(dilation)) == 0
    return ((d <= float(window) * dilation) & on_grid).unsqueeze(1)


def global_local_mask(q_pos, k_pos, window: float, global_q: torch.Tensor, global_k: torch.Tensor) -> torch.Tensor:
    local = _delta(q_pos, k_pos) <= float(window)
    return (local | global_k.bool().unsqueeze(1) | global_q.bool().unsqueeze(2)).unsqueeze(1)


def strided_sparse_mask(q_pos, k_pos, window: int, stride: int) -> torch.Tensor:
    """Local window OR keys on a fixed stride grid (Sparse-Transformer style)."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    local = _delta(q_pos, k_pos) <= float(window)
    on_stride = (torch.remainder(k_pos.float().round(), float(stride)) == 0).unsqueeze(1)
    return (local | on_stride).unsqueeze(1)


def build_pattern_mask(pattern: str, q_pos, k_pos, valid_q, valid_k, *, window: float = 128,
                       dilation: int = 2, stride: int = 64, global_q=None, global_k=None) -> torch.Tensor | None:
    """Pattern AND padding mask. Returns None for unpadded full attention."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown attention pattern {pattern!r}; choose from {PATTERNS}")
    pad = valid_pair_mask(valid_q, valid_k)
    if pattern == "full":
        return pad
    if pattern == "sliding":
        allowed = sliding_window_mask(q_pos, k_pos, window)
    elif pattern == "dilated":
        allowed = dilated_window_mask(q_pos, k_pos, int(window), dilation)
    elif pattern == "strided":
        allowed = strided_sparse_mask(q_pos, k_pos, int(window), stride)
    else:
        if global_q is None or global_k is None:
            raise ValueError("global_local pattern needs global_q and global_k flags")
        allowed = global_local_mask(q_pos, k_pos, window, global_q, global_k)
    return allowed & pad
