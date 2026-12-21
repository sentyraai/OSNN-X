"""Latent-memory (Perceiver-style) bottleneck and offset-sorted multi-scale chunk aggregation."""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from .transformer_block import BlockConfig, CrossAttentionBlock, TransformerStack


class LatentBottleneck(nn.Module):
    """M learnable latents read a long sequence, self-attend, then write context back.

    Contains no positional parameters: any order information must already be present in the
    content (e.g. absolute-offset features), which keeps it invariant to tensor index order.
    """

    def __init__(self, cfg: BlockConfig, num_latents: int, latent_layers: int = 1):
        super().__init__()
        if num_latents <= 0:
            raise ValueError("num_latents must be positive")
        plain = replace(cfg, rope=False, relative_bias=False)
        self.latents = nn.Parameter(torch.randn(num_latents, cfg.d_model) * 0.02)
        self.read_in = CrossAttentionBlock(plain)
        self.process = TransformerStack(plain, latent_layers, residual_scale_mode="depth")
        self.write_out = CrossAttentionBlock(plain)

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        B, M = x.shape[0], self.latents.shape[0]
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)
        allowed = valid.bool().unsqueeze(1).unsqueeze(1).expand(B, 1, M, x.shape[1])
        latents = self.read_in(latents, x, allowed=allowed)
        latents = self.process(latents)
        back = torch.ones((B, 1, x.shape[1], M), dtype=torch.bool, device=x.device)
        return self.write_out(x, latents, allowed=back, valid_q=valid), latents


class MultiScaleChunkAggregator(nn.Module):
    """Aggregates neighbouring chunks at several scales, with neighbourhood defined by absolute offset order."""

    def __init__(self, d_model: int, scales: tuple[int, ...] = (1, 3, 9)):
        super().__init__()
        if not scales or any(s < 1 or s % 2 == 0 for s in scales):
            raise ValueError("scales must be positive odd integers")
        self.scales = tuple(scales)
        self.proj = nn.ModuleList(nn.Linear(d_model, d_model, bias=False) for _ in scales)
        self.mix = nn.Linear(d_model * len(scales), d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        key = offsets.float().masked_fill(~valid.bool(), float("inf"))
        order = key.argsort(dim=1)
        inverse = order.argsort(dim=1)
        gather = order.unsqueeze(-1).expand_as(x)
        xs = x.gather(1, gather)
        vs = valid.bool().gather(1, order).unsqueeze(-1).to(x.dtype)
        parts = []
        for scale, proj in zip(self.scales, self.proj):
            if scale == 1:
                pooled = xs
            else:
                num = F.avg_pool1d((xs * vs).transpose(1, 2), scale, 1, scale // 2).transpose(1, 2)
                den = F.avg_pool1d(vs.transpose(1, 2), scale, 1, scale // 2).transpose(1, 2)
                pooled = num / den.clamp_min(1e-6)
            parts.append(proj(pooled))
        fused = self.norm(self.mix(torch.cat(parts, dim=-1)))
        fused = fused.gather(1, inverse.unsqueeze(-1).expand_as(fused))
        return fused * valid.unsqueeze(-1).to(fused.dtype)
