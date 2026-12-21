"""Spatio-temporal video encoder: per-frame spatial encoder -> timestamped frame tokens -> factorized
space/time attention (RoPE over real timestamps) -> motion embeddings -> scene latents.

Frames are never assumed uniformly spaced or complete: sampling gaps and duration coverage are measured
and passed on as an explicit coverage token."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..memory_attention import LatentBottleneck
from ..normalization import make_norm
from ..positional import sinusoidal_features
from ..transformer_block import BlockConfig, TransformerBlock
from ..vision.encoder import VisionEncoderV5


class VideoEncoderV5(nn.Module):
    def __init__(self, d_model: int, heads: int, spatial_layers: int = 1, temporal_layers: int = 2,
                 patch_size: int = 16, region_grid: int = 2, scene_tokens: int = 4, motion: bool = True,
                 factorized: bool = True, max_frames: int = 64, time_unit: float = 1.0, norm: str = "rmsnorm",
                 ffn: str = "swiglu", expansion: float = 2.0, dropout: float = 0.0, max_pixels: int = 262_144,
                 in_channels: int = 3):
        super().__init__()
        self.d, self.max_frames, self.time_unit = d_model, max_frames, float(time_unit)
        self.motion, self.factorized, self.region_grid = motion, factorized, region_grid
        self.frame_encoder = VisionEncoderV5(d_model, heads, (spatial_layers,), patch_size, in_channels,
                                             global_tokens=1, region_grid=region_grid, max_pixels=max_pixels,
                                             norm=norm, ffn=ffn, expansion=expansion, dropout=dropout,
                                             region_scores=False)
        self.k = 1 + region_grid * region_grid
        self.time_proj = nn.Linear(17, d_model)
        self.motion_proj = nn.Linear(d_model + 3, d_model, bias=False) if motion else None
        spatial_cfg = BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm, rope=False,
                                  qk_norm=True, dropout=dropout, layerscale_init=0.1).validate()
        temporal_cfg = BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm, rope=True,
                                   qk_norm=True, dropout=dropout, layerscale_init=0.1).validate()
        self.spatial = nn.ModuleList(TransformerBlock(spatial_cfg) for _ in range(temporal_layers))
        self.temporal = nn.ModuleList(TransformerBlock(temporal_cfg) for _ in range(temporal_layers))
        self.scene = LatentBottleneck(spatial_cfg, scene_tokens)
        self.coverage_proj = nn.Linear(7, d_model)
        self.frame_score = nn.Linear(d_model, 1)
        self.out_norm = make_norm(norm, d_model)

    def forward(self, frames: torch.Tensor, timestamps: torch.Tensor | None = None,
                frame_mask: torch.Tensor | None = None, duration: torch.Tensor | None = None) -> dict:
        if frames.ndim != 5:
            raise ValueError("raw_video_frames must have shape [batch, frames, channels, height, width]")
        B, F, C, H, W = frames.shape
        if F == 0 or F > self.max_frames:
            raise ValueError(f"video must contain 1..{self.max_frames} frames, got {F}")
        if not torch.isfinite(frames).all():
            raise ValueError("video frames must be finite")
        dev = frames.device
        fmask = torch.ones(B, F, dtype=torch.bool, device=dev) if frame_mask is None else frame_mask.bool()
        time_known = timestamps is not None
        if timestamps is None:
            timestamps = torch.arange(F, device=dev, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        elif timestamps.shape != (B, F) or not torch.isfinite(timestamps).all():
            raise ValueError("video timestamps must be finite [batch, frames]")
        t = timestamps.float()
        enc = self.frame_encoder(frames.reshape(B * F, C, H, W))
        x = enc["tokens"].view(B, F, self.k, self.d)
        tok_valid = enc["valid"].view(B, F, self.k) & fmask.unsqueeze(-1)
        x = x * tok_valid.unsqueeze(-1).to(x.dtype)
        # temporal position encoding from the real source timestamps
        tf = torch.cat([sinusoidal_features(t / self.time_unit, 16),
                        torch.full((B, F, 1), float(time_known), device=dev)], dim=-1)
        x = x + self.time_proj(tf.to(x.dtype)).unsqueeze(2)
        # time-ordered statistics: gaps, coverage (computed on valid frames only)
        big = torch.finfo(torch.float32).max
        order = t.masked_fill(~fmask, big).argsort(dim=1)
        ts = t.gather(1, order)
        vs = fmask.gather(1, order)
        gap = (ts[:, 1:] - ts[:, :-1]).masked_fill(~(vs[:, 1:] & vs[:, :-1]), 0.0)
        n_pairs = (vs[:, 1:] & vs[:, :-1]).sum(1).clamp_min(1).float()
        span = (ts.masked_fill(~vs, -big).amax(1) - ts.masked_fill(~vs, big).amin(1)).clamp_min(0.0)
        span = torch.where(fmask.any(1), span, torch.zeros_like(span))
        mean_gap, max_gap = gap.sum(1) / n_pairs, gap.amax(1) if F > 1 else torch.zeros(B, device=dev)
        has_duration = duration is not None
        ratio = (span / duration.float().clamp_min(1e-6)).clamp(0, 1) if has_duration else torch.zeros(B, device=dev)
        irregular = ((gap - mean_gap.unsqueeze(1)).abs().masked_fill(~(vs[:, 1:] & vs[:, :-1]), 0).sum(1) / n_pairs
                     / mean_gap.clamp_min(1e-6)) if F > 1 else torch.zeros(B, device=dev)
        cov = torch.stack([ratio, torch.full((B,), float(has_duration), device=dev),
                           torch.log1p(max_gap) / 5.0, torch.log1p(mean_gap) / 5.0, irregular.clamp(max=10.0) / 10.0,
                           torch.log1p(fmask.float().sum(1)) / math.log1p(self.max_frames),  # padding-independent
                           torch.full((B,), float(time_known), device=dev)], dim=-1)
        if self.motion_proj is not None:  # motion = change of region tokens between time-adjacent valid frames
            region = x[:, :, 1:]
            inv = order.argsort(dim=1)
            prev_sorted = torch.cat([torch.zeros_like(order[:, :1]), order[:, :-1]], dim=1)
            prev = prev_sorted.gather(1, inv)                                    # index of previous frame in time
            first = (inv == 0) | ~fmask
            prev_valid = fmask.gather(1, prev) & ~first
            delta = (region - region.gather(1, prev.view(B, F, 1, 1).expand_as(region)))
            delta = delta * prev_valid.view(B, F, 1, 1).to(delta.dtype)
            dt = (t - t.gather(1, prev)).masked_fill(~prev_valid, 0.0)
            meta = torch.stack([torch.log1p(dt.abs()) / 5.0, first.float(), prev_valid.float()], dim=-1)
            meta = meta.unsqueeze(2).expand(B, F, region.shape[2], 3).to(delta.dtype)
            motion = self.motion_proj(torch.cat([delta, meta], dim=-1))
            x = torch.cat([x[:, :, :1], x[:, :, 1:] + motion], dim=2)
        x = x * tok_valid.unsqueeze(-1).to(x.dtype)
        pos_t = (t / self.time_unit)
        for spatial, temporal in zip(self.spatial, self.temporal):
            if self.factorized:
                sv = tok_valid.reshape(B * F, self.k)
                allowed = (sv.unsqueeze(2) & sv.unsqueeze(1)).unsqueeze(1)
                x = spatial(x.reshape(B * F, self.k, self.d), None, allowed, sv).view(B, F, self.k, self.d)
                xt = x.permute(0, 2, 1, 3).reshape(B * self.k, F, self.d)
                tv = tok_valid.permute(0, 2, 1).reshape(B * self.k, F)
                pos = pos_t.unsqueeze(1).expand(B, self.k, F).reshape(B * self.k, F)
                allowed = (tv.unsqueeze(2) & tv.unsqueeze(1)).unsqueeze(1)
                x = temporal(xt, pos, allowed, tv).view(B, self.k, F, self.d).permute(0, 2, 1, 3)
            else:  # joint space-time attention over all F*K tokens, time-aware RoPE
                flat = x.reshape(B, F * self.k, self.d)
                v = tok_valid.reshape(B, F * self.k)
                pos = pos_t.unsqueeze(2).expand(B, F, self.k).reshape(B, F * self.k)
                allowed = (v.unsqueeze(2) & v.unsqueeze(1)).unsqueeze(1)
                x = temporal(flat, pos, allowed, v).view(B, F, self.k, self.d)
        flat, v = x.reshape(B, F * self.k, self.d), tok_valid.reshape(B, F * self.k)
        scene_out, scene = self.scene(flat, v)
        # frame-level vectors carry the scene context written back by the latent bottleneck
        frame_vec = (x + scene_out.view(B, F, self.k, self.d))[:, :, 0]
        coverage_token = self.coverage_proj(cov.to(scene.dtype)).unsqueeze(1)
        tokens = torch.cat([self.out_norm(scene), frame_vec * fmask.unsqueeze(-1).to(frame_vec.dtype),
                            coverage_token], dim=1)
        valid = torch.cat([torch.ones(B, scene.shape[1], dtype=torch.bool, device=dev), fmask,
                           torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        vector = (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return {"tokens": tokens, "valid": valid, "vector": vector, "frame_vectors": frame_vec,
                "frame_scores": self.frame_score(frame_vec).squeeze(-1), "frame_mask": fmask,
                "coverage": cov, "timestamps": t, "time_known": time_known}
