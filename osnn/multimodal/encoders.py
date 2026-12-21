"""Neural encoders for raw image, waveform audio and frame-sampled video inputs.

These modules initialize from scratch. They are trainable encoders, not claims of
pretrained visual or acoustic understanding. Resource limits are enforced through
explicit maximum sizes before allocating patch/token sequences.
"""
from __future__ import annotations

import torch
from torch import nn


class VisionEncoder(nn.Module):
    def __init__(self, d_model: int, patch_size: int = 16, max_patches: int = 1024):
        super().__init__()
        if min(d_model, patch_size, max_patches) <= 0:
            raise ValueError("vision encoder dimensions must be positive")
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.patchify = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))

    def forward(self, images: torch.Tensor):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch, 3, height, width]")
        if images.shape[-2] < self.patch_size or images.shape[-1] < self.patch_size:
            raise ValueError("image dimensions must be at least patch_size")
        if not torch.isfinite(images).all():
            raise ValueError("image tensor must be finite")
        patches = self.patchify(images).flatten(2).transpose(1, 2)
        if patches.shape[1] > self.max_patches:
            raise ValueError(f"image patch count exceeds max_patches={self.max_patches}")
        tokens = self.norm(patches)
        return tokens, self.pool(tokens.mean(dim=1))


class AudioEncoder(nn.Module):
    def __init__(self, d_model: int, max_samples: int = 2_000_000):
        super().__init__()
        self.max_samples = max_samples
        self.frontend = nn.Sequential(
            nn.Conv1d(1, d_model // 2, kernel_size=15, stride=5, padding=7),
            nn.GELU(), nn.Conv1d(d_model // 2, d_model, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))

    def forward(self, waveform: torch.Tensor):
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError("audio must have shape [batch, samples] or [batch, 1, samples]")
        if waveform.shape[-1] == 0 or waveform.shape[-1] > self.max_samples:
            raise ValueError(f"audio samples must be in [1, {self.max_samples}]")
        if not torch.isfinite(waveform).all():
            raise ValueError("audio waveform must be finite")
        tokens = self.norm(self.frontend(waveform).transpose(1, 2))
        return tokens, self.pool(tokens.mean(dim=1))


class VideoEncoder(nn.Module):
    def __init__(self, d_model: int, vision_patch_size: int = 16,
                 max_frames: int = 128, max_patches_per_frame: int = 256,
                 temporal_layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % heads:
            raise ValueError("video d_model must be divisible by heads")
        self.max_frames = max_frames
        self.vision = VisionEncoder(d_model, vision_patch_size, max_patches_per_frame)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, temporal_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, frames: torch.Tensor):
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("video frames must have shape [batch, frames, 3, height, width]")
        batch, count = frames.shape[:2]
        if count == 0 or count > self.max_frames:
            raise ValueError(f"video frame count must be in [1, {self.max_frames}]")
        flat = frames.reshape(batch * count, *frames.shape[2:])
        _, pooled = self.vision(flat)
        temporal = self.norm(self.temporal(pooled.reshape(batch, count, -1)))
        return temporal, temporal.mean(dim=1)
