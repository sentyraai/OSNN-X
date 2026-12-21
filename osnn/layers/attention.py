"""Attention with MHA / GQA / MQA, QK-norm, RoPE, relative bias and explicit masks.

``allowed`` is a boolean mask (True = may attend) of shape [B, 1, Tq, Tk] or [B, Tq, Tk].
Rows with no allowed key never produce NaN: they are treated as unmasked internally and the
output of that query row is zeroed afterwards.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .normalization import RMSNorm
from .positional import RelativePositionBias, RotaryEmbedding, apply_rotary

BACKENDS = ("sdpa", "math", "flash")


def resolve_backend(requested: str, device: torch.device, dtype: torch.dtype, has_mask: bool) -> str:
    """Name of the kernel family that will actually run; used for honest benchmark labelling."""
    if requested == "math":
        return "math"
    if requested == "flash":
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16) and not has_mask:
            return "flash"
        return "sdpa"  # fallback: SDPA dispatches to the best available kernel
    return "sdpa"


class Attention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int | None = None,
                 head_dim: int | None = None, kv_dim: int | None = None, qk_norm: bool = False,
                 rope: bool = False, rope_theta: float = 10000.0, relative_bias: bool = False,
                 rel_buckets: int = 32, rel_max_distance: float = 128.0, dropout: float = 0.0,
                 bias: bool = False, backend: str = "sdpa"):
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        num_kv_heads = num_kv_heads or num_heads
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if head_dim is None:
            if d_model % num_heads:
                raise ValueError("d_model must be divisible by num_heads")
            head_dim = d_model // num_heads
        if not 0.0 <= dropout < 1.0:
            raise ValueError("attention dropout must be in [0, 1)")
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, head_dim
        self.dropout, self.backend = float(dropout), backend
        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(kv_dim or d_model, num_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(kv_dim or d_model, num_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * head_dim, d_model, bias=bias)
        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None
        self.rope = RotaryEmbedding(head_dim, rope_theta) if rope else None
        self.rel_bias = RelativePositionBias(num_heads, rel_buckets, rel_max_distance) if relative_bias else None
        self.last_backend = backend

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None,
                allowed: torch.Tensor | None = None, q_pos: torch.Tensor | None = None,
                k_pos: torch.Tensor | None = None, return_weights: bool = False,
                attn_bias: torch.Tensor | None = None):
        ctx = x if context is None else context
        B, Tq, _ = x.shape
        Tk = ctx.shape[1]
        H, Hkv, D = self.num_heads, self.num_kv_heads, self.head_dim
        q = self.q_proj(x).view(B, Tq, H, D).transpose(1, 2)
        k = self.k_proj(ctx).view(B, Tk, Hkv, D).transpose(1, 2)
        v = self.v_proj(ctx).view(B, Tk, Hkv, D).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        kp = q_pos if k_pos is None else k_pos
        if self.rope is not None or self.rel_bias is not None:
            if q_pos is None or kp is None:
                raise ValueError("RoPE / relative-bias attention requires explicit positions")
        if self.rope is not None:
            cq, sq = self.rope(q_pos)
            ck, sk = self.rope(kp)
            q, k = apply_rotary(q, cq, sq), apply_rotary(k, ck, sk)
        if Hkv != H:
            rep = H // Hkv
            k = k.unsqueeze(2).expand(B, Hkv, rep, Tk, D).reshape(B, H, Tk, D)
            v = v.unsqueeze(2).expand(B, Hkv, rep, Tk, D).reshape(B, H, Tk, D)
        row_any = None
        if allowed is not None:
            if allowed.ndim == 3:
                allowed = allowed.unsqueeze(1)
            row_any = allowed.any(dim=-1, keepdim=True)
            allowed = allowed | ~row_any
        mask = allowed
        bias = self.rel_bias(q_pos, kp) if self.rel_bias is not None else None
        if attn_bias is not None:  # externally supplied additive bias, e.g. temporal pair bias [B, H, Tq, Tk]
            bias = attn_bias if bias is None else bias + attn_bias
        if bias is not None:
            bias = bias.to(q.dtype)
            mask = bias if allowed is None else bias.masked_fill(~allowed, float("-inf"))
        use_math = return_weights or self.backend == "math"
        weights = None
        if use_math:
            self.last_backend = "math"
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(D)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask.float()
            weights = torch.softmax(scores, dim=-1)
            drop = F.dropout(weights, self.dropout, self.training)
            out = torch.matmul(drop.to(v.dtype), v)
        else:
            self.last_backend = resolve_backend(self.backend, x.device, x.dtype, mask is not None)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        out = self.o_proj(out.transpose(1, 2).reshape(B, Tq, H * D))
        if row_any is not None:
            out = out * row_any.squeeze(1).to(out.dtype)
        return (out, weights) if return_weights else out
