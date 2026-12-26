"""V6 numerical building blocks: fused RMSNorm, fused GLU feed-forward, RoPE variants, fused-QKV blocks and stacks.
Costs (S = sequence, d = width, h = FFN hidden): RMSNorm O(S d); GLU FFN O(S d h); RoPE O(S D). Statistics and RoPE angles are float32."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..layers.normalization import RMSNorm
from ..layers.residual import ResidualBranch, depth_residual_scale
from ..layers.stochastic_depth import drop_path_rates

_HAS_F_RMS = hasattr(F, "rms_norm")
GLU_ACTIVATIONS = {"swiglu": F.silu, "geglu": F.gelu, "reglu": F.relu, "gated_mlp": torch.sigmoid}
FFN_ALL = ("gelu",) + tuple(GLU_ACTIVATIONS)


class FusedRMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * gamma (single ``weight`` tensor, state-dict compatible with v5 ``RMSNorm``)."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim, self.eps = int(dim), float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # measured: F.rms_norm is faster than the explicit formula for float32 and on CUDA, slower for bf16 / fp16 on CPU (explicit path used there)
        if _HAS_F_RMS and (x.is_cuda or x.dtype == torch.float32):
            return F.rms_norm(x, (self.dim,), None if self.weight is None else self.weight.to(x.dtype), self.eps).to(x.dtype)
        xf = x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)       # float32 statistics (float64 only if the caller works in float64)
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return out if self.weight is None else out * self.weight.to(x.dtype)


def make_norm6(kind: str, dim: int, eps: float = 1e-6, fused: bool = True) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    if kind == "rmsnorm":
        return FusedRMSNorm(dim, eps) if fused else RMSNorm(dim, eps)
    raise ValueError(f"unknown norm {kind!r}")


class GLUFeedForward(nn.Module):
    """Gated FFN (SwiGLU / GEGLU / ReGLU / sigmoid-gated) or plain GELU MLP. ``fused=True``: one ``[d, 2h]`` matmul for gate+up;
    ``fused=False``: ``w_gate`` / ``w_up`` named like v5. ``down_rank>0`` factorises the down projection h -> r -> d."""

    def __init__(self, d_model: int, expansion: float = 4.0, kind: str = "swiglu", dropout: float = 0.0, bias: bool = False,
                 parity: bool = True, multiple_of: int = 8, fused: bool = True, down_rank: int = 0):
        super().__init__()
        if kind not in FFN_ALL:
            raise ValueError(f"unknown ffn kind {kind!r}; choose from {FFN_ALL}")
        if d_model <= 0 or expansion <= 0 or multiple_of <= 0 or down_rank < 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("invalid d_model / expansion / multiple_of / down_rank / dropout")
        self.kind, self.fused, self.down_rank = kind, bool(fused), int(down_rank)
        base = d_model * float(expansion)
        if kind == "gelu":
            hidden = max(1, int(round(base)))
            self.fc_in, self.fc_out = nn.Linear(d_model, hidden, bias=bias), nn.Linear(hidden, d_model, bias=bias)
        else:
            hidden = base * (2.0 / 3.0) if parity else base
            hidden = max(multiple_of, int(math.ceil(hidden / multiple_of)) * multiple_of)
            if self.fused:
                self.w_gateup = nn.Linear(d_model, 2 * hidden, bias=bias)
            else:
                self.w_gate, self.w_up = nn.Linear(d_model, hidden, bias=bias), nn.Linear(d_model, hidden, bias=bias)
            if self.down_rank:
                self.w_down_a = nn.Linear(hidden, self.down_rank, bias=False)
                self.w_down = nn.Linear(self.down_rank, d_model, bias=bias)
            else:
                self.w_down = nn.Linear(hidden, d_model, bias=bias)
        self.hidden = hidden
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "gelu":
            return self.fc_out(self.dropout(F.gelu(self.fc_in(x))))
        gate, up = self.w_gateup(x).chunk(2, dim=-1) if self.fused else (self.w_gate(x), self.w_up(x))
        h = self.dropout(GLU_ACTIVATIONS[self.kind](gate) * up)
        return self.w_down(self.w_down_a(h)) if self.down_rank else self.w_down(h)


# ------------------------------------------------------------------------------------------------- rotary embeddings
def rope_inverse_frequencies(rotary_dim: int, theta: float = 10000.0, variant: str = "standard", scale: float = 1.0, train_length: int = 0,
                             beta_fast: float = 32.0, beta_slow: float = 1.0):
    """(inv_freq [rotary_dim/2], attention_scale). standard: theta^(-2i/d); linear: /scale (position interpolation); ntk: base theta*scale^(d/(d-2));
    yarn: per-dimension blend of interpolation (low frequencies) and extrapolation (high) by the number of rotations over ``train_length``, cos/sin x (0.1 ln s + 1)."""
    if rotary_dim < 2 or rotary_dim % 2:
        raise ValueError("rotary_dim must be an even integer >= 2")
    if theta <= 1.0 or scale < 1.0:
        raise ValueError("theta must be > 1 and scale >= 1")
    idx = torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim
    base = float(theta) ** (-idx)
    attn_scale = 1.0
    if variant == "standard" or scale == 1.0:
        inv = base
    elif variant == "linear":
        inv = base / scale
    elif variant == "ntk":
        inv = (float(theta) * scale ** (rotary_dim / max(rotary_dim - 2, 1))) ** (-idx)
    elif variant == "yarn":
        if train_length <= 0:
            raise ValueError("yarn needs train_length > 0")
        ramp = ((train_length * base / (2.0 * math.pi) - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0)      # 1 = high frequency: keep
        inv = base / scale * (1.0 - ramp) + base * ramp
        attn_scale = 0.1 * math.log(scale) + 1.0
    else:
        raise ValueError(f"unknown RoPE variant {variant!r}")
    return inv.float(), float(attn_scale)


class RotaryV6(nn.Module):
    """Rotary embedding over explicit positions (v5 half-split convention); ``fraction < 1`` rotates only the first channels (partial RoPE)."""

    def __init__(self, head_dim: int, theta: float = 10000.0, variant: str = "standard", scale: float = 1.0, train_length: int = 0, fraction: float = 1.0):
        super().__init__()
        self.head_dim, self.rotary_dim = head_dim, max(0, (int(head_dim * fraction) // 2) * 2)
        if self.rotary_dim < 2:
            raise ValueError("RoPE needs at least two rotated channels")
        inv, self.attn_scale = rope_inverse_frequencies(self.rotary_dim, theta, variant, scale, train_length)
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, positions: torch.Tensor):
        angles = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device)
        return angles.cos() * self.attn_scale, angles.sin() * self.attn_scale

    def apply(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [B, H, T, D]; cos / sin: [B, T, rotary_dim / 2]."""
        r = self.rotary_dim
        rot, rest = (x, None) if r == x.shape[-1] else (x[..., :r], x[..., r:])
        x1, x2 = rot.float().chunk(2, dim=-1)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)
        return out if rest is None else torch.cat([out, rest], dim=-1)


# ------------------------------------------------------------------------------------------------- blocks
@dataclass(frozen=True)
class V6BlockSpec:
    d_model: int
    num_heads: int
    num_kv_heads: int = 0
    ffn_kind: str = "swiglu"
    ffn_expansion: float = 4.0
    ffn_down_rank: int = 0
    norm: str = "rmsnorm"
    norm_eps: float = 1e-6
    fused: bool = True
    rope: bool = True
    rope_theta: float = 10000.0
    rope_variant: str = "standard"
    rope_scale: float = 1.0
    rope_train_length: int = 0
    rope_fraction: float = 1.0
    qk_norm: bool = True
    attention_gate: str = "none"
    dropout: float = 0.0
    attention_dropout: float = 0.0
    layerscale_init: float | None = None
    residual_scale: float = 1.0
    gated_residual: str | None = None
    bias: bool = False
    backend: str = "sdpa"
    attention: str = "exact"           # exact | linear
    linear_feature_map: str = "elu"
    linear_features: int = 0
    linear_rope: bool = True

    def validate(self) -> "V6BlockSpec":
        if self.d_model <= 0 or self.num_heads <= 0 or self.d_model % self.num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        if self.num_heads % (self.num_kv_heads or self.num_heads):
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.ffn_kind not in FFN_ALL:
            raise ValueError(f"unknown ffn kind {self.ffn_kind!r}")
        if self.rope and max(0, (int(self.d_model // self.num_heads * self.rope_fraction) // 2) * 2) < 2:
            raise ValueError("RoPE needs an even head dimension with at least two rotated channels")
        return self


def _res(spec, drop_path):
    return ResidualBranch(spec.d_model, spec.layerscale_init, spec.residual_scale, spec.gated_residual, drop_path=drop_path)


class V6Block(nn.Module):
    def __init__(self, spec: V6BlockSpec, drop_path: float = 0.0, attention: str | None = None):
        super().__init__()
        from .attention import V6Attention
        self.spec = spec.validate()
        self.attention_kind = attention or spec.attention
        self.norm1 = make_norm6(spec.norm, spec.d_model, spec.norm_eps, spec.fused)
        self.attn = V6Attention.from_spec(spec, kind=self.attention_kind)
        self.res1 = _res(spec, drop_path)
        self.norm2 = make_norm6(spec.norm, spec.d_model, spec.norm_eps, spec.fused)
        self.ffn = GLUFeedForward(spec.d_model, spec.ffn_expansion, spec.ffn_kind, spec.dropout, spec.bias, fused=spec.fused, down_rank=spec.ffn_down_rank)
        self.res2 = _res(spec, drop_path)
        self.drop = nn.Dropout(spec.dropout)

    def forward(self, x, positions=None, allowed=None, valid=None, attn_bias=None, return_weights: bool = False):
        h = self.attn(self.norm1(x), allowed=allowed, q_pos=positions, key_valid=valid, attn_bias=attn_bias, return_weights=return_weights)
        weights = None
        if return_weights:
            h, weights = h
        x = self.res1(x, self.drop(h))
        x = self.res2(x, self.drop(self.ffn(self.norm2(x))))
        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)
        return (x, weights) if return_weights else x


class V6CrossBlock(nn.Module):
    """Queries attend to ``context`` (exact attention: cross sets are small); optional FFN."""

    def __init__(self, spec: V6BlockSpec, context_dim: int | None = None, with_ffn: bool = True, drop_path: float = 0.0):
        super().__init__()
        from .attention import V6Attention
        self.spec = spec.validate()
        self.norm_q = make_norm6(spec.norm, spec.d_model, spec.norm_eps, spec.fused)
        self.norm_kv = make_norm6(spec.norm, context_dim or spec.d_model, spec.norm_eps, spec.fused)
        self.attn = V6Attention.from_spec(replace(spec, attention="exact"), kind="exact", kv_dim=context_dim or spec.d_model)
        self.res1 = _res(spec, drop_path)
        self.with_ffn = with_ffn
        if with_ffn:
            self.norm2 = make_norm6(spec.norm, spec.d_model, spec.norm_eps, spec.fused)
            self.ffn = GLUFeedForward(spec.d_model, spec.ffn_expansion, spec.ffn_kind, spec.dropout, spec.bias, fused=spec.fused, down_rank=spec.ffn_down_rank)
            self.res2 = _res(spec, drop_path)
        self.drop = nn.Dropout(spec.dropout)

    def forward(self, x, context, allowed=None, q_pos=None, k_pos=None, valid_q=None):
        x = self.res1(x, self.drop(self.attn(self.norm_q(x), self.norm_kv(context), allowed=allowed, q_pos=q_pos, k_pos=k_pos)))
        if self.with_ffn:
            x = self.res2(x, self.drop(self.ffn(self.norm2(x))))
        return x if valid_q is None else x * valid_q.unsqueeze(-1).to(x.dtype)


def layer_attention_kinds(local_attention: str, n_layers: int, hybrid_exact_every: int) -> list[str]:
    if local_attention in ("exact", "linear"):
        return [local_attention] * n_layers
    return ["exact" if (i + 1) % hybrid_exact_every == 0 else "linear" for i in range(n_layers)]


class V6Stack(nn.Module):
    """Pre-norm stack with per-layer attention kind (hybrid stacks), DropPath, depth-scaled residuals and per-block checkpointing."""

    def __init__(self, spec: V6BlockSpec, num_layers: int, drop_path_max: float = 0.0, residual_scale_mode="depth", final_norm: bool = True,
                 gradient_checkpointing: bool = False, attention_kinds: list | None = None):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        kinds = attention_kinds or [spec.attention] * num_layers
        if len(kinds) != num_layers:
            raise ValueError("attention_kinds must have one entry per layer")
        scaled = replace(spec, residual_scale=spec.residual_scale * depth_residual_scale(residual_scale_mode, num_layers))
        self.layers = nn.ModuleList(V6Block(scaled, r, k) for r, k in zip(drop_path_rates(num_layers, drop_path_max), kinds))
        self.final_norm = make_norm6(spec.norm, spec.d_model, spec.norm_eps, spec.fused) if final_norm else nn.Identity()
        self.gradient_checkpointing = bool(gradient_checkpointing)

    def run_layer(self, index: int, x, positions, allowed, valid, attn_bias=None):
        layer = self.layers[index]
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(layer, x, positions, allowed, valid, attn_bias, use_reentrant=False)
        return layer(x, positions, allowed, valid, attn_bias)

    def forward(self, x, positions=None, allowed=None, valid=None, attn_bias=None):
        for i in range(len(self.layers)):
            x = self.run_layer(i, x, positions, allowed, valid, attn_bias)
        x = self.final_norm(x)
        return x if valid is None else x * valid.unsqueeze(-1).to(x.dtype)

    @torch.no_grad()
    def layer_diagnostics(self, x, positions=None, allowed=None, valid=None) -> list[dict]:
        """Per-layer activation RMS, residual magnitudes, update ratio and (exact layers only) attention entropy."""
        stats = []
        for index, layer in enumerate(self.layers):
            before = x
            if layer.attention_kind == "exact":
                attn_out, weights = layer.attn(layer.norm1(x), allowed=allowed, q_pos=positions, return_weights=True)
            else:
                attn_out, weights = layer.attn(layer.norm1(x), q_pos=positions, key_valid=valid), None
            mid = layer.res1(x, attn_out)
            ffn_out = layer.ffn(layer.norm2(mid))
            x = layer.res2(mid, ffn_out)
            if valid is not None:
                x = x * valid.unsqueeze(-1).to(x.dtype)
            denom = float(valid.sum()) if valid is not None else float(x.shape[0] * x.shape[1])
            q_valid = valid.bool() if valid is not None else torch.ones(x.shape[:2], dtype=torch.bool)
            entropy = float("nan")
            if weights is not None:
                ent = -(weights.clamp_min(1e-12).log() * weights).sum(-1).mean(1)
                n_keys = (allowed.sum(-1).squeeze(1).clamp_min(1) if allowed is not None else torch.full(x.shape[:2], x.shape[1], device=x.device)).float()
                entropy = float((ent / n_keys.log().clamp_min(1e-6))[q_valid].mean()) if q_valid.any() else float("nan")
            stats.append({"layer": index, "kind": layer.attention_kind, "activation_rms": float((x.float().pow(2).sum() / max(denom * x.shape[-1], 1.0)).sqrt()),
                          "attn_residual_rms": float(attn_out.float().pow(2).mean().sqrt()), "ffn_residual_rms": float(ffn_out.float().pow(2).mean().sqrt()),
                          "update_ratio": float((x - before).float().norm() / before.float().norm().clamp_min(1e-9)), "attention_entropy": entropy})
        return stats


def make_block_spec(cfg, opts, kv_heads: int, scope: str = "local") -> V6BlockSpec:
    """v6 block spec from an ``OSNNConfig`` and ``OSNNV6Options`` (scope: 'local' tokens or 'global' chunks)."""
    local = scope == "local"
    return V6BlockSpec(
        attention_gate=opts.attention_gate,
        d_model=cfg.d_model, num_heads=cfg.n_heads, num_kv_heads=kv_heads or cfg.n_heads, ffn_kind=opts.ffn, ffn_expansion=opts.ffn_expansion or float(cfg.ff_multiplier),
        ffn_down_rank=opts.ffn_down_rank, norm=opts.norm, fused=opts.fused_kernels, rope=True, rope_theta=opts.rope_theta,
        rope_variant=opts.rope_variant if local else opts.global_rope_variant, rope_scale=opts.rope_scale if local else opts.global_rope_scale,
        rope_train_length=(opts.rope_train_length or cfg.chunk_tokens) if local else (opts.global_rope_train_length or 8),
        rope_fraction=opts.rope_fraction if local else 1.0, qk_norm=opts.qk_norm, dropout=cfg.dropout, attention_dropout=opts.attention_dropout,
        layerscale_init=opts.layerscale_init, gated_residual=opts.gated_residual, backend=opts.attention_backend, attention="exact",
        linear_feature_map=opts.linear_feature_map, linear_features=opts.linear_features, linear_rope=opts.linear_rope).validate()
