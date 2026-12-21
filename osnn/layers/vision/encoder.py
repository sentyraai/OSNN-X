"""Spatial vision encoder: patches + 2-D positions, hierarchical ViT stages (patch merging), region
tokens, learnable global tokens, bounded resolution, optional locally-loaded pretrained backbone."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..memory_attention import LatentBottleneck
from ..normalization import make_norm
from ..transformer_block import BlockConfig, CrossAttentionBlock, TransformerStack


def sincos_2d(h: int, w: int, dim: int, device) -> torch.Tensor:
    """Fixed 2-D sin/cos table: first half of channels encode the row, second half the column."""
    if dim % 4:
        raise ValueError("2-D positional dimension must be divisible by 4")
    quarter = dim // 4
    freq = torch.exp(-math.log(10000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / quarter)
    rows = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1) * freq
    cols = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(1) * freq
    row = torch.cat([rows.sin(), rows.cos()], -1).unsqueeze(1).expand(h, w, dim // 2)
    col = torch.cat([cols.sin(), cols.cos()], -1).unsqueeze(0).expand(h, w, dim // 2)
    return torch.cat([row, col], dim=-1).reshape(h * w, dim)


def grid_window_mask(h: int, w: int, radius: int, device) -> torch.Tensor:
    rr = torch.arange(h, device=device).repeat_interleave(w)
    cc = torch.arange(w, device=device).repeat(h)
    near = ((rr[:, None] - rr[None, :]).abs() <= radius) & ((cc[:, None] - cc[None, :]).abs() <= radius)
    return near


class PatchMerge(nn.Module):
    """2x2 patch merging (Swin style) -> coarser grid; validity propagates by any-valid."""

    def __init__(self, d: int, norm: str):
        super().__init__()
        self.proj = nn.Linear(4 * d, d, bias=False)
        self.norm = make_norm(norm, d)

    def forward(self, x, valid, h, w):
        B, _, d = x.shape
        x, valid = x.view(B, h, w, d), valid.view(B, h, w)
        ph, pw = h % 2, w % 2
        if ph or pw:
            x, valid = F.pad(x, (0, 0, 0, pw, 0, ph)), F.pad(valid, (0, pw, 0, ph), value=False)
        h2, w2 = x.shape[1] // 2, x.shape[2] // 2
        parts = [x[:, i::2, j::2] for i in (0, 1) for j in (0, 1)]
        merged = self.norm(self.proj(torch.cat(parts, dim=-1))).reshape(B, h2 * w2, d)
        v = (valid[:, 0::2, 0::2] | valid[:, 0::2, 1::2] | valid[:, 1::2, 0::2] | valid[:, 1::2, 1::2])
        v = v.reshape(B, h2 * w2)
        return merged * v.unsqueeze(-1).to(merged.dtype), v, h2, w2


class VisionEncoderV5(nn.Module):
    def __init__(self, d_model: int, heads: int, stage_layers=(2, 2), patch_size: int = 16, in_channels: int = 3,
                 global_tokens: int = 4, region_grid: int = 4, max_pixels: int = 1_048_576,
                 dense_attention_limit: int = 1024, window_radius: int = 6, norm: str = "rmsnorm",
                 ffn: str = "swiglu", expansion: float = 2.0, dropout: float = 0.0, kv_heads: int = 0,
                 region_scores: bool = True):
        super().__init__()
        if patch_size < 1 or region_grid < 1 or global_tokens < 1:
            raise ValueError("patch_size, region_grid and global_tokens must be positive")
        self.d, self.patch_size, self.region_grid = d_model, patch_size, region_grid
        self.max_pixels, self.dense_limit, self.radius = int(max_pixels), dense_attention_limit, window_radius
        self.in_channels = in_channels
        self.patch = nn.Conv2d(in_channels, d_model, patch_size, patch_size)
        self.patch_norm = make_norm(norm, d_model)
        block = BlockConfig(d_model, heads, num_kv_heads=kv_heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm,
                            rope=False, qk_norm=True, dropout=dropout, layerscale_init=0.1).validate()
        self.stages = nn.ModuleList(TransformerStack(block, n, residual_scale_mode="depth") for n in stage_layers)
        self.merges = nn.ModuleList(PatchMerge(d_model, norm) for _ in stage_layers[1:])
        self.global_tokens = nn.Parameter(torch.randn(global_tokens, d_model) * 0.02)
        self.global_read = CrossAttentionBlock(BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion,
                                                           norm=norm, rope=False, qk_norm=True).validate())
        self.region_proj = nn.Linear(d_model, d_model, bias=False)
        self.region_score = nn.Linear(d_model, 1) if region_scores else None
        self.out_norm = make_norm(norm, d_model)

    def _stage(self, stack, x, valid, h, w):
        n = h * w
        if n <= self.dense_limit:
            allowed = (valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1)
        else:  # bounded memory/compute: 2-D local windows for large grids
            near = grid_window_mask(h, w, self.radius, x.device)
            allowed = ((valid.unsqueeze(2) & valid.unsqueeze(1)) & near.unsqueeze(0)).unsqueeze(1)
        return stack(x + sincos_2d(h, w, self.d, x.device).to(x.dtype).unsqueeze(0), None, allowed, valid)

    def forward(self, images: torch.Tensor, valid_hw: torch.Tensor | None = None) -> dict:
        if images.ndim != 4 or images.shape[1] != self.in_channels:
            raise ValueError(f"images must have shape [batch, {self.in_channels}, height, width]")
        if not torch.isfinite(images).all():
            raise ValueError("images must be finite")
        B, _, H, W = images.shape
        resized = False
        if H * W > self.max_pixels:  # explicit resource limit: shrink (never silently truncate content)
            scale = math.sqrt(self.max_pixels / float(H * W))
            nh, nw = max(self.patch_size, int(H * scale)), max(self.patch_size, int(W * scale))
            images, resized = F.interpolate(images, size=(nh, nw), mode="area"), True
            if valid_hw is not None:
                valid_hw = (valid_hw.float() * scale).long().clamp_min(1)
            H, W = nh, nw
        if valid_hw is None:
            valid_hw = torch.tensor([[H, W]], device=images.device).expand(B, 2)
        p = self.patch_size
        pad_h, pad_w = (-H) % p, (-W) % p
        if pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h))
        feats = self.patch(images)
        h, w = feats.shape[-2:]
        x = self.patch_norm(feats.flatten(2).transpose(1, 2))
        rows = (torch.arange(h, device=x.device) * p).view(1, h, 1)
        cols = (torch.arange(w, device=x.device) * p).view(1, 1, w)
        valid = ((rows < valid_hw[:, 0].view(B, 1, 1)) & (cols < valid_hw[:, 1].view(B, 1, 1))).reshape(B, h * w)
        x = x * valid.unsqueeze(-1).to(x.dtype)
        x = self._stage(self.stages[0], x, valid, h, w)
        fine = (x, valid, h, w)
        for merge, stack in zip(self.merges, self.stages[1:]):
            x, valid, h, w = merge(x, valid, h, w)
            x = self._stage(stack, x, valid, h, w)
        R = self.region_grid
        grid = x.view(B, h, w, -1).permute(0, 3, 1, 2)
        vgrid = valid.view(B, 1, h, w).to(x.dtype)
        num = F.adaptive_avg_pool2d(grid * vgrid, R)
        den = F.adaptive_avg_pool2d(vgrid, R)
        region = (num / den.clamp_min(1e-6)).flatten(2).transpose(1, 2)
        region_valid = (den.flatten(2).transpose(1, 2).squeeze(-1) > 0)
        region = self.region_proj(region) * region_valid.unsqueeze(-1).to(x.dtype)
        glob = self.global_tokens.unsqueeze(0).expand(B, -1, -1)
        allowed = valid.unsqueeze(1).unsqueeze(1).expand(B, 1, glob.shape[1], x.shape[1])
        glob = self.global_read(glob, x, allowed=allowed)
        tokens = self.out_norm(torch.cat([glob, region], dim=1))
        token_valid = torch.cat([torch.ones(B, glob.shape[1], dtype=torch.bool, device=x.device), region_valid], 1)
        tokens = tokens * token_valid.unsqueeze(-1).to(tokens.dtype)
        vector = (tokens * token_valid.unsqueeze(-1)).sum(1) / token_valid.sum(1, keepdim=True).clamp_min(1)
        scores = (self.region_score(tokens[:, glob.shape[1]:]).squeeze(-1) if self.region_score is not None
                  else tokens.new_zeros((B, R * R)))
        return {"tokens": tokens, "valid": token_valid, "vector": vector, "region_scores": scores,
                "region_valid": region_valid, "resized": resized,
            "grid": (h, w), "fine_tokens": fine[0], "fine_valid": fine[1]}


class PretrainedVisionAdapter(nn.Module):
    """Wraps a locally available pretrained visual encoder (pinned revision, no network by default).

    The wrapped module must map pixel_values [B,3,H,W] -> last_hidden_state [B,N,hidden]; N includes the
    optional class token. The adapter projects to d_model and reuses the v5 region/global heads."""

    def __init__(self, d_model: int, heads: int, hidden_size: int, backbone: nn.Module | None = None,
                 name: str | None = None, revision: str | None = None, local_files_only: bool = True,
                 region_grid: int = 4, global_tokens: int = 4, norm: str = "rmsnorm", freeze: bool = True):
        super().__init__()
        if backbone is None:
            if not name or not revision:
                raise ValueError("a pretrained vision backbone needs both a name and a pinned revision")
            from transformers import AutoModel  # optional dependency, imported lazily
            backbone = AutoModel.from_pretrained(name, revision=revision, local_files_only=local_files_only)
        self.backbone = backbone
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.project = nn.Linear(hidden_size, d_model)
        self.region_grid = region_grid
        self.global_tokens = nn.Parameter(torch.randn(global_tokens, d_model) * 0.02)
        self.global_read = CrossAttentionBlock(BlockConfig(d_model, heads, rope=False).validate())
        self.region_score = nn.Linear(d_model, 1)
        self.out_norm = make_norm(norm, d_model)

    def forward(self, images: torch.Tensor, valid_hw=None) -> dict:
        out = self.backbone(pixel_values=images)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        n = hidden.shape[1]
        side = int(math.isqrt(n))
        if side * side != n:                   # drop a leading class token
            hidden = hidden[:, 1:]
            n, side = hidden.shape[1], int(math.isqrt(hidden.shape[1]))
        x = self.project(hidden)
        B = x.shape[0]
        grid = x[:, :side * side].transpose(1, 2).reshape(B, -1, side, side)
        region = F.adaptive_avg_pool2d(grid, self.region_grid).flatten(2).transpose(1, 2)
        glob = self.global_read(self.global_tokens.unsqueeze(0).expand(B, -1, -1), x)
        tokens = self.out_norm(torch.cat([glob, region], dim=1))
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return {"tokens": tokens, "valid": valid, "vector": tokens.mean(1),
                "region_scores": self.region_score(tokens[:, glob.shape[1]:]).squeeze(-1),
                "region_valid": valid[:, glob.shape[1]:], "resized": False, "grid": (side, side),
                "fine_tokens": x, "fine_valid": torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)}
