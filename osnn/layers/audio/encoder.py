"""Audio: log-mel frontend, multi-scale conv subsampling, Conformer blocks with temporal RoPE,
bounded segmentation with coverage/uncertainty reporting, optional pretrained speech adapter."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..attention import Attention
from ..feed_forward import FeedForward
from ..normalization import make_norm
from ..residual import ResidualBranch
from ..transformer_block import BlockConfig, CrossAttentionBlock


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> torch.Tensor:
    with torch.device("cpu"):   # data-dependent construction: must stay real even under a meta-device build
        return _mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> torch.Tensor:
    def hz_to_mel(f): return 2595.0 * math.log10(1.0 + f / 700.0)
    def mel_to_hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz = torch.tensor([mel_to_hz(float(m)) for m in mels])
    bins = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (mid - lo).clamp_min(1e-6)
        down = (hi - bins) / (hi - mid).clamp_min(1e-6)
        fb[i] = torch.minimum(up, down).clamp_min(0.0)
    return fb / fb.sum(-1, keepdim=True).clamp_min(1e-6)


class LogMelFrontend(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_fft: int = 400, hop: int = 160, n_mels: int = 64):
        super().__init__()
        self.sample_rate, self.n_fft, self.hop, self.n_mels = sample_rate, n_fft, hop, n_mels
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("fbank", mel_filterbank(sample_rate, n_fft, n_mels, 20.0, sample_rate / 2 - 400.0),
                             persistent=False)

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor):
        spec = torch.stft(wav.float(), self.n_fft, self.hop, window=self.window, center=True,
                          return_complex=True).abs().pow(2)                      # [B, F, T]
        mel = torch.log(torch.matmul(self.fbank, spec) + 1e-6).transpose(1, 2)   # [B, T, n_mels]
        frames = (lengths.long() // self.hop + 1).clamp(1, mel.shape[1])
        valid = torch.arange(mel.shape[1], device=wav.device).unsqueeze(0) < frames.unsqueeze(1)
        w = valid.unsqueeze(-1).float()
        mean = (mel * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
        var = (((mel - mean) * w) ** 2).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
        return ((mel - mean) / torch.sqrt(var + 1e-5)) * w, valid                 # per-utterance normalisation


class ConvSubsample(nn.Module):
    """Parallel kernels (multi-scale) at stride 2, merged, then a second stride-2 stage: 4x fewer frames."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 16, kernels=(3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList(nn.Conv1d(n_mels, channels, k, stride=2, padding=k // 2) for k in kernels)
        self.merge = nn.Conv1d(channels * len(kernels), d_model, 3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor, valid: torch.Tensor):
        x = mel.transpose(1, 2)
        t = min(b(x).shape[-1] for b in self.branches)
        x = torch.cat([F.gelu(b(x))[..., :t] for b in self.branches], dim=1)
        x = self.norm(self.merge(x).transpose(1, 2))
        frames = x.shape[1]
        v = F.max_pool1d(valid.float().unsqueeze(1), 4, 4, ceil_mode=True).squeeze(1)[:, :frames] > 0
        if v.shape[1] < frames:
            v = F.pad(v, (0, frames - v.shape[1]), value=False)
        return x * v.unsqueeze(-1).to(x.dtype), v


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, kernel: int = 15, norm: str = "rmsnorm", ffn: str = "swiglu",
                 expansion: float = 2.0, dropout: float = 0.0, rope_theta: float = 10000.0):
        super().__init__()
        self.ff1_norm, self.ff1 = make_norm(norm, d), FeedForward(d, expansion, ffn, dropout)
        self.attn_norm = make_norm(norm, d)
        self.attn = Attention(d, heads, qk_norm=True, rope=True, rope_theta=rope_theta, dropout=0.0)
        self.conv_norm = make_norm(norm, d)
        self.pw_in, self.dw = nn.Conv1d(d, 2 * d, 1), nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.dw_norm, self.pw_out = nn.LayerNorm(d), nn.Conv1d(d, d, 1)
        self.ff2_norm, self.ff2 = make_norm(norm, d), FeedForward(d, expansion, ffn, dropout)
        self.final_norm = make_norm(norm, d)
        self.res = nn.ModuleList(ResidualBranch(d, 0.1, 0.5 if i in (0, 3) else 1.0) for i in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, positions, valid):
        m = valid.unsqueeze(-1).to(x.dtype)
        x = self.res[0](x, self.drop(self.ff1(self.ff1_norm(x))))                         # half-step FFN
        allowed = (valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1)
        x = self.res[1](x, self.drop(self.attn(self.attn_norm(x), allowed=allowed, q_pos=positions)))
        c = self.pw_in(self.conv_norm(x * m).transpose(1, 2))
        c = F.glu(c, dim=1) * m.transpose(1, 2)                                             # no padded leakage
        c = self.pw_out(F.silu(self.dw_norm(self.dw(c).transpose(1, 2)).transpose(1, 2)))
        x = self.res[2](x, self.drop(c.transpose(1, 2)))
        x = self.res[3](x, self.drop(self.ff2(self.ff2_norm(x))))                         # half-step FFN
        return self.final_norm(x) * m


class AudioEncoderV5(nn.Module):
    STATUS = {"complete": 0, "truncated": 1, "missing": 2}

    def __init__(self, d_model: int, heads: int, layers: int = 4, sample_rate: int = 16000, n_mels: int = 64,
                 conv_kernel: int = 15, segment_seconds: float = 30.0, max_segments: int = 8,
                 tokens_per_segment: int = 8, norm: str = "rmsnorm", ffn: str = "swiglu", expansion: float = 2.0,
                 dropout: float = 0.0, max_samples: int | None = None):
        super().__init__()
        self.sample_rate = sample_rate
        self.segment_samples = max(sample_rate // 10, int(segment_seconds * sample_rate))
        self.max_segments, self.tokens_per_segment = max_segments, tokens_per_segment
        self.max_samples = max_samples or self.segment_samples * max_segments
        self.frontend = LogMelFrontend(sample_rate, n_mels=n_mels)
        self.subsample = ConvSubsample(n_mels, d_model)
        self.blocks = nn.ModuleList(ConformerBlock(d_model, heads, conv_kernel, norm, ffn, expansion, dropout)
                                    for _ in range(layers))
        self.pool_query = nn.Linear(d_model, 1)
        self.slot_queries = nn.Parameter(torch.randn(tokens_per_segment, d_model) * 0.02)
        self.slot_read = CrossAttentionBlock(BlockConfig(d_model, heads, rope=False, ffn_expansion=expansion).validate())
        block = BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm, rope=True,
                            qk_norm=True, dropout=dropout, layerscale_init=0.1).validate()
        from ..transformer_block import TransformerBlock
        self.segment_block = TransformerBlock(block)
        self.status = nn.Embedding(3, d_model)
        nn.init.normal_(self.status.weight, std=0.02)
        self.coverage_proj = nn.Linear(1, d_model, bias=False)
        self.frame_score = nn.Linear(d_model, 1)
        self.out_norm = make_norm(norm, d_model)

    def _encode_segment(self, wav, lengths):
        mel, mvalid = self.frontend(wav, lengths)
        x, valid = self.subsample(mel, mvalid)
        pos = (valid.long().cumsum(-1) - 1).clamp_min(0)
        for block in self.blocks:
            x = block(x, pos, valid)
        return x, valid

    def forward(self, audio: torch.Tensor, lengths: torch.Tensor | None = None,
                source_lengths: torch.Tensor | None = None) -> dict:
        if audio.ndim != 2 or not torch.isfinite(audio).all():
            raise ValueError("raw_audio must be a finite [batch, samples] tensor")
        B, S = audio.shape
        if S > self.max_samples * 4:
            raise ValueError(f"raw_audio has {S} samples; hard limit is {self.max_samples * 4}")
        lengths = torch.full((B,), S, device=audio.device) if lengths is None else lengths.long().clamp(0, S)
        usable = lengths.clamp(max=self.max_samples)          # bounded work per recording
        # source_lengths = true recording length when the loader already truncated (never hide missing audio)
        total = lengths if source_lengths is None else torch.maximum(source_lengths.long(), lengths)
        coverage = (usable.float() / total.clamp_min(1).float())
        status = torch.where(lengths == 0, torch.full_like(lengths, 2),
                             torch.where(usable < total, torch.ones_like(lengths), torch.zeros_like(lengths)))
        n_seg = max(1, min(self.max_segments, math.ceil(min(S, self.max_samples) / self.segment_samples)))
        seg_tokens, seg_valid, seg_vec, frames_out = [], [], [], []
        for s in range(n_seg):
            lo, hi = s * self.segment_samples, min((s + 1) * self.segment_samples, S, self.max_samples)
            wav = audio[:, lo:hi]
            if wav.shape[1] < 400:
                wav = F.pad(wav, (0, 400 - wav.shape[1]))
            seg_len = (usable - lo).clamp(0, hi - lo)
            frames, fvalid = self._encode_segment(wav, seg_len)
            present = seg_len > 0
            frames = frames * present.view(B, 1, 1).to(frames.dtype)
            fvalid = fvalid & present.unsqueeze(1)
            slots = self.slot_queries.unsqueeze(0).expand(B, -1, -1)
            allowed = fvalid.unsqueeze(1).unsqueeze(1).expand(B, 1, slots.shape[1], frames.shape[1])
            slots = self.slot_read(slots, frames, allowed=allowed)
            w = fvalid.unsqueeze(-1).to(frames.dtype)
            attn = torch.softmax(self.pool_query(frames).squeeze(-1).float().masked_fill(~fvalid, -1e30), 1)
            vec = (attn.unsqueeze(-1).to(frames.dtype) * frames).sum(1) * present.unsqueeze(-1).to(frames.dtype)
            seg_tokens.append(slots * present.view(B, 1, 1).to(slots.dtype))
            seg_valid.append(present.unsqueeze(1).expand(B, slots.shape[1]))
            seg_vec.append(vec)
            frames_out.append((frames, fvalid))
        tokens = torch.cat(seg_tokens, dim=1)                                    # [B, S*K, d]
        valid = torch.cat(seg_valid, dim=1)
        # segment-level temporal reasoning: RoPE over absolute segment-start seconds
        start = torch.arange(n_seg, device=audio.device).repeat_interleave(self.tokens_per_segment).float()
        start = (start * self.segment_samples / self.sample_rate).unsqueeze(0).expand(B, -1) / 10.0
        allowed = (valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1)
        tokens = self.segment_block(tokens, start, allowed, valid)
        stat = self.status(status).unsqueeze(1) + self.coverage_proj(coverage.view(B, 1, 1).to(tokens.dtype))
        tokens = torch.cat([self.out_norm(tokens) * valid.unsqueeze(-1).to(tokens.dtype), stat], dim=1)
        valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=audio.device)], 1)
        count = valid.sum(1, keepdim=True).clamp_min(1)
        return {"tokens": tokens, "valid": valid, "vector": (tokens * valid.unsqueeze(-1)).sum(1) / count,
                "segment_vectors": torch.stack(seg_vec, 1), "coverage": coverage, "status": status,
                "segment_scores": self.frame_score(torch.stack(seg_vec, 1)).squeeze(-1),
                "frames": frames_out}


class PretrainedSpeechAdapter(nn.Module):
    """Wraps a locally available speech encoder (wav2vec2/Whisper-style): raw waveform -> hidden states."""

    def __init__(self, d_model: int, hidden_size: int, backbone: nn.Module, tokens: int = 16, freeze: bool = True):
        super().__init__()
        self.backbone = backbone
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.project = nn.Linear(hidden_size, d_model)
        self.tokens = tokens

    def forward(self, audio, lengths=None) -> dict:
        out = self.backbone(audio)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        x = self.project(hidden)
        pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), self.tokens).transpose(1, 2)
        valid = torch.ones(pooled.shape[:2], dtype=torch.bool, device=pooled.device)
        return {"tokens": pooled, "valid": valid, "vector": pooled.mean(1),
                "coverage": torch.ones(audio.shape[0], device=audio.device),
                "status": torch.zeros(audio.shape[0], dtype=torch.long, device=audio.device)}
