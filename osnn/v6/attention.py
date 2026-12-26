"""V6 attention: fused-QKV exact attention (MHA / GQA / MQA, QK-norm, RoPE) and kernelised linear attention.

Exact:   softmax(Q K^T / sqrt(D)) V                          time O(S_q S_k D), memory O(S_q S_k) naive / O(S) tiled (SDPA kernel)
Linear:  phi(Q) (phi(K)^T V) / (phi(Q) (phi(K)^T 1) + eps)   time O((S_q + S_k) F D), state O(F D) per head
Linear attention is NOT an exact replacement: phi = elu + 1 defines a different kernel; FAVOR+ positive random features estimate the softmax kernel
with variance that falls as 1/m (and grows with the input scale). Only factorisable masks (key padding) are supported. Accumulation is float32
(float64 only when the caller already works in float64). Rows with no valid key return zeros on both paths (never NaN)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.attention import BACKENDS, resolve_backend
from ..layers.positional import RelativePositionBias
from .layers import RotaryV6, V6BlockSpec, make_norm6


def _acc(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def elu_feature_map(x: torch.Tensor) -> torch.Tensor:
    """phi(x) = elu(x) + 1 > 0 (Katharopoulos et al. 2020)."""
    return F.elu(x.to(_acc(x))) + 1.0


def make_favor_projection(head_dim: int, features: int, seed: int = 0, orthogonal: bool = True) -> torch.Tensor:
    """Gaussian random projection [features, head_dim]; orthogonal blocks reduce the estimator variance (Choromanski et al. 2021)."""
    g = torch.Generator().manual_seed(seed)
    blocks, remaining = [], features
    while remaining > 0:
        gauss = torch.randn(head_dim, head_dim, generator=g)
        if orthogonal:
            q, _ = torch.linalg.qr(gauss)
            blocks.append(q * torch.randn(head_dim, head_dim, generator=g).norm(dim=1).unsqueeze(1))      # chi-distributed row norms
        else:
            blocks.append(gauss)
        remaining -= head_dim
    return torch.cat(blocks, 0)[:features].contiguous()


def favor_feature_map(x: torch.Tensor, projection: torch.Tensor, is_query: bool, key_valid=None) -> torch.Tensor:
    """phi(x) = exp(w.x' - |x'|^2/2) / sqrt(m), x' = x D^-1/4. A per-query (queries) or global (keys) constant is subtracted from the exponent; it cancels in the ratio."""
    xs = x.to(_acc(x)) * (x.shape[-1] ** -0.25)
    expo = torch.einsum("...sd,fd->...sf", xs, projection.to(xs.dtype)) - 0.5 * xs.pow(2).sum(-1, keepdim=True)
    if is_query:
        expo = expo - expo.amax(dim=-1, keepdim=True)
    else:
        if key_valid is not None:
            expo = expo.masked_fill(~key_valid.bool()[:, None, :, None], float("-inf"))
        expo = expo - expo.amax(dim=(-2, -1), keepdim=True).clamp_min(-1e30)
    return torch.exp(expo) / math.sqrt(projection.shape[0])


def _rotate_features(phi: torch.Tensor, cs) -> torch.Tensor:
    cos, sin = cs
    n = cos.shape[-1] * 2
    if phi.shape[-1] < n:
        return phi
    x1, x2 = phi[..., :n].chunk(2, dim=-1)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, phi[..., n:]], dim=-1)


def _features(q, k, key_valid, feature, projection):
    if feature == "elu":
        pq, pk = elu_feature_map(q), elu_feature_map(k)
    elif feature == "favor":
        pq, pk = favor_feature_map(q, projection, True), favor_feature_map(k, projection, False, key_valid)
    else:
        raise ValueError(f"unknown feature map {feature!r}")
    if key_valid is not None:
        pk = pk * key_valid.bool()[:, None, :, None].to(pk.dtype)
    return pq, pk


def linear_attention(q, k, v, key_valid=None, feature="elu", projection=None, rope=None, q_cs=None, k_cs=None, eps: float = 1e-6):
    """q: [B, H, Sq, D]; k, v: [B, Hkv, Sk, D] (H % Hkv == 0); key_valid: [B, Sk] bool. ``rope`` rotates the NUMERATOR features only (RoFormer style)."""
    B, H, Sq, D = q.shape
    Hkv = k.shape[1]
    pq, pk = _features(q, k, key_valid, feature, projection)
    z = pk.sum(2)                                                          # [B, Hkv, F]
    pk_n, pq_n = (_rotate_features(pk, k_cs), _rotate_features(pq, q_cs)) if rope is not None else (pk, pq)
    kv = torch.einsum("bhsf,bhsd->bhfd", pk_n, v.to(pk_n.dtype))
    rep = H // Hkv
    num = torch.einsum("bhrqf,bhfd->bhrqd", pq_n.view(B, Hkv, rep, Sq, -1), kv)
    den = torch.einsum("bhrqf,bhf->bhrq", pq.view(B, Hkv, rep, Sq, -1), z)
    return (num / (den.unsqueeze(-1) + eps)).reshape(B, H, Sq, D).to(q.dtype)


def linear_attention_reference(q, k, v, key_valid=None, feature="elu", projection=None, rope=None, q_cs=None, k_cs=None, eps: float = 1e-6):
    """O(S^2) evaluation of the SAME formula (explicit kernel matrix), used to validate the factorised operator."""
    rep = q.shape[1] // k.shape[1]
    pq, pk = _features(q, k, key_valid, feature, projection)
    pk_n, pq_n = (_rotate_features(pk, k_cs), _rotate_features(pq, q_cs)) if rope is not None else (pk, pq)
    num_w = torch.einsum("bhqf,bhsf->bhqs", pq_n, pk_n.repeat_interleave(rep, 1))
    den = torch.einsum("bhqf,bhsf->bhq", pq, pk.repeat_interleave(rep, 1))
    return (torch.einsum("bhqs,bhsd->bhqd", num_w, v.to(pk.dtype).repeat_interleave(rep, 1)) / (den.unsqueeze(-1) + eps)).to(q.dtype)


def softmax_attention_reference(q, k, v, key_valid=None):
    """float64 exact softmax attention (ground truth for approximation-error reports)."""
    rep = q.shape[1] // k.shape[1]
    s = torch.einsum("bhqd,bhkd->bhqk", q.double(), k.double().repeat_interleave(rep, 1)) / math.sqrt(q.shape[-1])
    if key_valid is not None:
        s = s.masked_fill(~key_valid.bool()[:, None, None, :], float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", torch.nan_to_num(torch.softmax(s, -1), nan=0.0), v.double().repeat_interleave(rep, 1))


class V6Attention(nn.Module):
    """Self / cross attention. Fused self-attention uses ``qkv_proj``; otherwise ``q_proj`` / ``k_proj`` / ``v_proj`` exactly like v5 ``Attention``."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int | None = None, kv_dim: int | None = None, qk_norm: bool = True,
                 rope: RotaryV6 | None = None, relative_bias: bool = False, dropout: float = 0.0, bias: bool = False, backend: str = "sdpa",
                 kind: str = "exact", fused_qkv: bool = True, norm_fused: bool = True, feature: str = "elu", features: int = 0,
                 linear_rope: bool = True, seed: int = 0, gate: str = "none"):
        super().__init__()
        if backend not in BACKENDS or kind not in ("exact", "linear"):
            raise ValueError(f"backend must be one of {BACKENDS}; kind exact | linear")
        num_kv_heads = num_kv_heads or num_heads
        if d_model % num_heads or num_heads % num_kv_heads:
            raise ValueError("d_model % num_heads and num_heads % num_kv_heads must be 0")
        D = d_model // num_heads
        self.H, self.Hkv, self.D, self.kind, self.backend, self.dropout = num_heads, num_kv_heads, D, kind, backend, float(dropout)
        self.fused = bool(fused_qkv) and kv_dim is None
        if self.fused:
            self.qkv_proj = nn.Linear(d_model, (num_heads + 2 * num_kv_heads) * D, bias=bias)
        else:
            self.q_proj = nn.Linear(d_model, num_heads * D, bias=bias)
            self.k_proj, self.v_proj = (nn.Linear(kv_dim or d_model, num_kv_heads * D, bias=bias) for _ in range(2))
        self.o_proj = nn.Linear(num_heads * D, d_model, bias=bias)
        if gate not in ("none", "head", "element"):
            raise ValueError("attention gate must be none | head | element")
        # Gated attention (Qiu et al., NeurIPS 2025): a query-dependent sigmoid gate per head (or per head channel) on the
        # attention output, which lets a head abstain instead of spreading weight over irrelevant tokens.
        self.gate = None if gate == "none" else nn.Linear(d_model, num_heads * (1 if gate == "head" else D), bias=False)
        self.q_norm = make_norm6("rmsnorm", D, 1e-6, norm_fused) if qk_norm else None
        self.k_norm = make_norm6("rmsnorm", D, 1e-6, norm_fused) if qk_norm else None
        self.rope = rope
        self.rel_bias = RelativePositionBias(num_heads, 32, 128.0) if relative_bias else None
        self.feature, self.linear_rope = feature, bool(linear_rope)
        if kind == "linear" and feature == "favor":
            self.register_buffer("favor_projection", make_favor_projection(D, features or 2 * D, seed))
        self.last_backend = backend

    @classmethod
    def from_spec(cls, spec: V6BlockSpec, kind: str = "exact", kv_dim: int | None = None, seed: int = 0):
        rope = RotaryV6(spec.d_model // spec.num_heads, spec.rope_theta, spec.rope_variant, spec.rope_scale, spec.rope_train_length, spec.rope_fraction) if spec.rope else None
        return cls(spec.d_model, spec.num_heads, spec.num_kv_heads or spec.num_heads, kv_dim, spec.qk_norm, rope, False, spec.attention_dropout, spec.bias,
                   spec.backend, kind, spec.fused, spec.fused, spec.linear_feature_map, spec.linear_features, spec.linear_rope, seed, spec.attention_gate)

    def _gated(self, out, x):                           # out: [B, H, T, D]
        if self.gate is None:
            return out
        return out * torch.sigmoid(self.gate(x)).view(x.shape[0], x.shape[1], self.H, -1).transpose(1, 2).to(out.dtype)

    def _project(self, x, ctx):
        B, Tq, _ = x.shape
        H, Hkv, D = self.H, self.Hkv, self.D
        if self.fused:
            q, k, v = self.qkv_proj(x).split([H * D, Hkv * D, Hkv * D], dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(ctx), self.v_proj(ctx)
        Tk = k.shape[1]
        return q.view(B, Tq, H, D).transpose(1, 2), k.view(B, Tk, Hkv, D).transpose(1, 2), v.view(B, Tk, Hkv, D).transpose(1, 2)

    def forward(self, x, context=None, allowed=None, q_pos=None, k_pos=None, key_valid=None, return_weights=False, attn_bias=None):
        if context is not None and self.fused:
            raise ValueError("cross attention needs a non-fused attention module (kv_dim given)")
        B, Tq, _ = x.shape
        H, Hkv, D = self.H, self.Hkv, self.D
        q, k, v = self._project(x, x if context is None else context)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        kp = q_pos if k_pos is None else k_pos
        if (self.rope is not None or self.rel_bias is not None) and (q_pos is None or kp is None):
            raise ValueError("RoPE / relative-bias attention requires explicit positions")
        cs_q = cs_k = None
        if self.rope is not None:
            cs_q, cs_k = self.rope(q_pos), self.rope(kp)
        if self.kind == "linear":
            if return_weights or attn_bias is not None or self.rel_bias is not None:
                raise ValueError("linear attention has no explicit weights, additive bias or relative bias")
            if key_valid is None and allowed is not None:
                raise ValueError("linear attention accepts a key-padding mask (key_valid), not a pairwise mask")
            self.last_backend = "linear"
            out = linear_attention(q, k, v, key_valid, self.feature, getattr(self, "favor_projection", None),
                                   self.rope if (self.rope is not None and self.linear_rope) else None, cs_q, cs_k)
            out = self.o_proj(self._gated(out, x).transpose(1, 2).reshape(B, Tq, H * D))
            if key_valid is not None:                       # a padded query / row with no valid key outputs zeros
                out = out * (key_valid.any(-1).view(B, 1, 1) if Tq != key_valid.shape[1] else key_valid.unsqueeze(-1)).to(out.dtype)
            return out
        if self.rope is not None:
            q, k = self.rope.apply(q, *cs_q), self.rope.apply(k, *cs_k)
        row_any = None
        if allowed is not None:
            allowed = allowed.unsqueeze(1) if allowed.ndim == 3 else allowed
            row_any = allowed.any(dim=-1, keepdim=True)
            allowed = allowed | ~row_any
        # Compact key-padding mask avoids materialising a quadratic pairwise mask
        # for full attention.  Padded query rows are zeroed by V6Block after the
        # attention/FFN residual, so only keys need masking here.
        if allowed is None and key_valid is not None:
            mask = key_valid.bool()[:, None, None, :]
        else:
            mask = allowed
        bias = self.rel_bias(q_pos, kp) if self.rel_bias is not None else None
        if attn_bias is not None:
            bias = attn_bias if bias is None else bias + attn_bias
        if bias is not None:
            bias = bias.to(q.dtype)
            if allowed is None and key_valid is not None:
                allowed = key_valid.bool()[:, None, None, :] | ~key_valid.any(-1)[:, None, None, None]
            mask = bias if allowed is None else bias.masked_fill(~allowed, float("-inf"))
        weights = None
        if return_weights or self.backend == "math":
            self.last_backend = "math"
            rep = H // Hkv
            kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            scores = torch.matmul(q.float(), kk.float().transpose(-1, -2)) / math.sqrt(D)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask.float()
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(F.dropout(weights, self.dropout, self.training).to(vv.dtype), vv)
        else:
            self.last_backend = resolve_backend(self.backend, x.device, x.dtype, mask is not None)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, enable_gqa=Hkv != H)
        out = self.o_proj(self._gated(out, x).transpose(1, 2).reshape(B, Tq, H * D))
        if row_any is not None:
            out = out * row_any.squeeze(1).to(out.dtype)
        return (out, weights) if return_weights else out
