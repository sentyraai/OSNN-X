"""Pre-norm Transformer blocks, stacks (stochastic depth, checkpointing, diagnostics) and cross-attention."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import Attention, BACKENDS
from .feed_forward import FFN_KINDS, FeedForward
from .normalization import NORM_KINDS, make_norm
from .residual import GATE_MODES, ResidualBranch, depth_residual_scale
from .stochastic_depth import drop_path_rates


@dataclass(frozen=True)
class BlockConfig:
    d_model: int
    num_heads: int
    num_kv_heads: int = 0            # 0 -> num_heads (MHA); 1 -> MQA; otherwise GQA
    ffn_kind: str = "swiglu"
    ffn_expansion: float = 4.0
    norm: str = "rmsnorm"
    norm_eps: float = 1e-6
    rope: bool = True
    rope_theta: float = 10000.0
    qk_norm: bool = True
    relative_bias: bool = False
    dropout: float = 0.0
    attention_dropout: float = 0.0
    layerscale_init: float | None = None
    residual_scale: float = 1.0
    gated_residual: str | None = None
    bias: bool = False
    backend: str = "sdpa"

    def validate(self) -> "BlockConfig":
        if self.d_model <= 0 or self.num_heads <= 0 or self.d_model % self.num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        kv = self.num_kv_heads or self.num_heads
        if self.num_heads % kv:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.ffn_kind not in FFN_KINDS or self.norm not in NORM_KINDS:
            raise ValueError("invalid ffn_kind or norm")
        if self.backend not in BACKENDS or self.gated_residual not in GATE_MODES:
            raise ValueError("invalid backend or gated_residual")
        if self.rope and (self.d_model // self.num_heads) % 2:
            raise ValueError("RoPE needs an even head dimension")
        return self


def _attention(cfg: BlockConfig, *, kv_dim: int | None = None, rope: bool | None = None) -> Attention:
    return Attention(cfg.d_model, cfg.num_heads, cfg.num_kv_heads or cfg.num_heads, kv_dim=kv_dim,
                     qk_norm=cfg.qk_norm, rope=cfg.rope if rope is None else rope, rope_theta=cfg.rope_theta,
                     relative_bias=cfg.relative_bias, dropout=cfg.attention_dropout, bias=cfg.bias,
                     backend=cfg.backend)


def _branch(cfg: BlockConfig, drop_path: float) -> ResidualBranch:
    return ResidualBranch(cfg.d_model, cfg.layerscale_init, cfg.residual_scale, cfg.gated_residual,
                          drop_path=drop_path)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: BlockConfig, drop_path: float = 0.0):
        super().__init__()
        self.cfg = cfg.validate()
        self.norm1 = make_norm(cfg.norm, cfg.d_model, cfg.norm_eps)
        self.attn = _attention(cfg)
        self.res1 = _branch(cfg, drop_path)
        self.norm2 = make_norm(cfg.norm, cfg.d_model, cfg.norm_eps)
        self.ffn = FeedForward(cfg.d_model, cfg.ffn_expansion, cfg.ffn_kind, cfg.dropout, cfg.bias)
        self.res2 = _branch(cfg, drop_path)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, positions=None, allowed=None, valid=None, return_weights: bool = False, attn_bias=None):
        attn_out = self.attn(self.norm1(x), allowed=allowed, q_pos=positions, return_weights=return_weights,
                             attn_bias=attn_bias)
        weights = None
        if return_weights:
            attn_out, weights = attn_out
        x = self.res1(x, self.drop(attn_out))
        x = self.res2(x, self.drop(self.ffn(self.norm2(x))))
        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)
        return (x, weights) if return_weights else x


class CrossAttentionBlock(nn.Module):
    """Queries from ``x`` attend to ``context``; optional FFN. Positions are explicit per side."""

    def __init__(self, cfg: BlockConfig, context_dim: int | None = None, with_ffn: bool = True,
                 drop_path: float = 0.0):
        super().__init__()
        self.cfg = cfg.validate()
        self.norm_q = make_norm(cfg.norm, cfg.d_model, cfg.norm_eps)
        self.norm_kv = make_norm(cfg.norm, context_dim or cfg.d_model, cfg.norm_eps)
        self.attn = _attention(cfg, kv_dim=context_dim)
        self.res1 = _branch(cfg, drop_path)
        self.with_ffn = with_ffn
        if with_ffn:
            self.norm2 = make_norm(cfg.norm, cfg.d_model, cfg.norm_eps)
            self.ffn = FeedForward(cfg.d_model, cfg.ffn_expansion, cfg.ffn_kind, cfg.dropout, cfg.bias)
            self.res2 = _branch(cfg, drop_path)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, context, allowed=None, q_pos=None, k_pos=None, valid_q=None):
        h = self.attn(self.norm_q(x), self.norm_kv(context), allowed=allowed, q_pos=q_pos, k_pos=k_pos)
        x = self.res1(x, self.drop(h))
        if self.with_ffn:
            x = self.res2(x, self.drop(self.ffn(self.norm2(x))))
        if valid_q is not None:
            x = x * valid_q.unsqueeze(-1).to(x.dtype)
        return x


class TransformerStack(nn.Module):
    def __init__(self, cfg: BlockConfig, num_layers: int, drop_path_max: float = 0.0,
                 residual_scale_mode="depth", final_norm: bool = True,
                 gradient_checkpointing: bool = False):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        scaled = replace(cfg, residual_scale=cfg.residual_scale * depth_residual_scale(residual_scale_mode, num_layers))
        rates = drop_path_rates(num_layers, drop_path_max)
        self.layers = nn.ModuleList(TransformerBlock(scaled, rate) for rate in rates)
        self.final_norm = make_norm(cfg.norm, cfg.d_model, cfg.norm_eps) if final_norm else nn.Identity()
        self.gradient_checkpointing = bool(gradient_checkpointing)

    def forward(self, x, positions=None, allowed=None, valid=None, attn_bias=None):
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, positions, allowed, valid, False, attn_bias, use_reentrant=False)
            else:
                x = layer(x, positions, allowed, valid, False, attn_bias)
        x = self.final_norm(x)
        return x if valid is None else x * valid.unsqueeze(-1).to(x.dtype)

    @torch.no_grad()
    def layer_diagnostics(self, x, positions=None, allowed=None, valid=None) -> list[dict]:
        """Per-layer activation RMS, residual magnitudes and attention entropy (math path)."""
        stats = []
        for index, layer in enumerate(self.layers):
            before = x
            attn_out, weights = layer.attn(layer.norm1(x), allowed=allowed, q_pos=positions, return_weights=True)
            mid = layer.res1(x, attn_out)
            ffn_out = layer.ffn(layer.norm2(mid))
            x = layer.res2(mid, ffn_out)
            if valid is not None:
                x = x * valid.unsqueeze(-1).to(x.dtype)
            denom = float(valid.sum()) if valid is not None else float(x.shape[0] * x.shape[1])
            q_valid = valid.bool() if valid is not None else torch.ones(x.shape[:2], dtype=torch.bool)
            entropy = -(weights.clamp_min(1e-12).log() * weights).sum(-1).mean(1)  # [B, Tq]
            n_keys = (allowed.sum(-1).squeeze(1).clamp_min(1) if allowed is not None
                      else torch.full(x.shape[:2], x.shape[1], device=x.device)).float()
            norm_entropy = entropy / n_keys.log().clamp_min(1e-6)
            stats.append({
                "layer": index,
                "activation_rms": float((x.float().pow(2).sum() / max(denom * x.shape[-1], 1.0)).sqrt()),
                "attn_residual_rms": float(attn_out.float().pow(2).mean().sqrt()),
                "ffn_residual_rms": float(ffn_out.float().pow(2).mean().sqrt()),
                "update_ratio": float((x - before).float().norm() / before.float().norm().clamp_min(1e-9)),
                "attention_entropy": float(norm_entropy[q_valid].mean()) if q_valid.any() else float("nan"),
            })
        return stats
