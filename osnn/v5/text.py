"""v5 text path: chunking, metadata-gated embeddings, deep local encoder, multi-scale levels,
evidence selection and the long-context global encoder (absolute-offset positions)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..layers import (BlockConfig, CrossAttentionBlock, LatentBottleneck, MultiScaleChunkAggregator,
                      TransformerBlock, TransformerStack, build_pattern_mask, local_positions, make_norm,
                      sinusoidal_features)
from ..layers.masks import valid_pair_mask

META_KEYS = ("token_type", "segment", "source", "language", "trust", "provenance")
NEG = -1e30


# ------------------------------------------------------------------------------ chunking
@dataclass
class ChunkedInput:
    ids: torch.Tensor          # [B, C, T] long
    valid: torch.Tensor        # [B, C, T] bool
    offsets: torch.Tensor      # [B, C] long: absolute token offset of the chunk's first slot
    chunk_valid: torch.Tensor  # [B, C] bool
    token_index: torch.Tensor  # [B, C, T] long: absolute token position of every slot
    meta: dict                 # name -> [B, C, T] long


def _slice_chunks(t: torch.Tensor, size: int, stride: int, n_chunks: int, pad_value=0) -> torch.Tensor:
    total = (n_chunks - 1) * stride + size
    if t.shape[1] < total:
        t = F.pad(t, (0, total - t.shape[1]), value=pad_value)
    return t.view(t.shape[0], n_chunks, size) if stride == size else t.unfold(1, size, stride)


def make_chunks(token_ids, attention_mask, chunk_tokens: int, chunk_stride: int = 0, meta: dict | None = None,
                position_offset: torch.Tensor | None = None, chunk_offsets: torch.Tensor | None = None,
                pad_id: int = 0) -> ChunkedInput:
    """Flat [B, S] input is split into (optionally overlapping) chunks; pre-chunked [B, C, T]
    input keeps caller-supplied boundaries (variable chunk lengths expressed through the mask)."""
    stride = chunk_stride or chunk_tokens
    meta = {k: v for k, v in (meta or {}).items() if v is not None}
    B = token_ids.shape[0]
    if token_ids.ndim == 3:
        C, T = token_ids.shape[1:]
        if T > chunk_tokens:
            raise ValueError(f"pre-chunked input has {T} slots per chunk, above chunk_tokens={chunk_tokens}")
        ids = token_ids.long()
        valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != ids.shape:
            raise ValueError("attention_mask must match pre-chunked token_ids")
        chunked_meta = {}
        for k, v in meta.items():
            if v.shape != ids.shape:
                raise ValueError(f"{k} ids must match pre-chunked token_ids")
            chunked_meta[k] = v.long()
        if chunk_offsets is None:
            chunk_offsets = torch.arange(C, device=ids.device).unsqueeze(0).expand(B, -1) * stride
        elif chunk_offsets.shape != (B, C):
            raise ValueError("chunk_offsets must have shape [batch, chunks]")
        offsets = chunk_offsets.long()
    else:
        if chunk_offsets is not None:
            raise ValueError("chunk_offsets are only meaningful for pre-chunked [batch, chunks, tokens] input")
        S = token_ids.shape[1]
        n_chunks = 1 if S <= chunk_tokens else math.ceil((S - chunk_tokens) / stride) + 1
        valid_flat = torch.ones_like(token_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        # A batch that fits in one chunk is padded to the next multiple of 32 only: short inputs would otherwise spend most of
        # the encoder's time on padding.
        T = chunk_tokens if n_chunks > 1 else min(chunk_tokens, max(32, (S + 31) // 32 * 32))
        ids = _slice_chunks(token_ids.long(), T, stride, n_chunks, pad_id)
        valid = _slice_chunks(valid_flat, T, stride, n_chunks, False)
        chunked_meta = {}
        for k, v in meta.items():
            if v.shape != token_ids.shape:
                raise ValueError(f"{k} ids must match token_ids")
            chunked_meta[k] = _slice_chunks(v.long(), T, stride, n_chunks)
        offsets = (torch.arange(n_chunks, device=ids.device) * stride).unsqueeze(0).expand(B, -1)
    if position_offset is not None:
        offsets = offsets + position_offset.long().view(B, 1)
    token_index = offsets.unsqueeze(-1) + torch.arange(T, device=ids.device).view(1, 1, T)
    return ChunkedInput(ids, valid, offsets, valid.any(-1), token_index, chunked_meta)


# ------------------------------------------------------------------------------ embeddings
class V5Embeddings(nn.Module):
    """Token identity + gated metadata (type/segment/source/language/trust/instruction provenance)
    + gated global-position features. Metadata is added through a learned, initially small gate so it
    cannot overwhelm semantic content."""

    def __init__(self, cfg, opts):
        super().__init__()
        d = cfg.d_model
        self.canonical = opts.text_input_mode == "pretrained_canonical"
        self.token = None if self.canonical else nn.Embedding(cfg.vocab_size, d)
        sizes = dict(token_type=opts.num_token_types, segment=opts.num_segments, source=opts.num_sources,
                     language=opts.num_languages, trust=opts.num_trust_levels,
                     provenance=opts.num_provenance_kinds)
        self.sizes = sizes
        self.meta = nn.ModuleDict({k: nn.Embedding(n, d) for k, n in sizes.items()})
        for emb in self.meta.values():
            nn.init.normal_(emb.weight, std=0.02)
        self.meta_gate = nn.Linear(d, 1)
        nn.init.constant_(self.meta_gate.bias, -2.0)
        self.position_proj = nn.Linear(16, d, bias=False)
        self.position_gate = nn.Parameter(torch.tensor(-2.0))
        self.max_context = float(cfg.max_context_tokens)
        self.out_norm = make_norm(opts.norm, d)

    def forward(self, ids, valid, token_index, meta: dict, semantic: torch.Tensor | None = None):
        if self.canonical:
            if semantic is None:
                raise ValueError("pretrained_canonical text input requires backbone token states")
            x = semantic
        else:
            x = self.token(ids)
        total = None
        for key, values in meta.items():
            if key not in self.meta:
                raise ValueError(f"unknown metadata stream {key!r}; expected one of {META_KEYS}")
            if values.numel() and (int(values.min()) < 0 or int(values.max()) >= self.sizes[key]):
                raise ValueError(f"{key} ids must be in [0, {self.sizes[key] - 1}]")
            piece = self.meta[key](values)
            total = piece if total is None else total + piece
        if total is not None:
            x = x + torch.sigmoid(self.meta_gate(x)) * total
        feats = sinusoidal_features(token_index, 16, max_period=self.max_context)
        x = x + torch.sigmoid(self.position_gate) * self.position_proj(feats.to(x.dtype))
        return self.out_norm(x) * valid.unsqueeze(-1).to(x.dtype)


# ------------------------------------------------------------------------------ local encoder
def _block_cfg(cfg, opts, kv_heads: int) -> BlockConfig:
    return BlockConfig(
        d_model=cfg.d_model, num_heads=cfg.n_heads, num_kv_heads=kv_heads, ffn_kind=opts.ffn,
        ffn_expansion=opts.ffn_expansion or float(cfg.ff_multiplier), norm=opts.norm, rope=True,
        rope_theta=opts.rope_theta, qk_norm=opts.qk_norm, relative_bias=opts.relative_bias,
        dropout=cfg.dropout, attention_dropout=opts.attention_dropout, layerscale_init=opts.layerscale_init,
        gated_residual=opts.gated_residual, backend=opts.attention_backend).validate()


class DeepLocalEncoder(nn.Module):
    def __init__(self, cfg, opts):
        super().__init__()
        self.opts = opts
        self.stack = TransformerStack(_block_cfg(cfg, opts, opts.local_kv_heads), cfg.n_local_layers,
                                      drop_path_max=opts.drop_path, residual_scale_mode=opts.residual_scale,
                                      gradient_checkpointing=cfg.gradient_checkpointing)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        pos = local_positions(valid)  # counts real tokens only -> padding-side invariant
        pattern = self.opts.local_pattern
        allowed = build_pattern_mask(pattern, pos, pos, valid, valid, window=self.opts.local_window,
                                     dilation=self.opts.local_dilation, stride=max(1, self.opts.local_window // 2))
        return self.stack(x, pos, allowed, valid)


# ------------------------------------------------------------------------------ hierarchy
class WindowAttentionPool(nn.Module):
    """Shared learned aggregation over fixed windows; a level embedding conditions the scorer."""

    def __init__(self, d: int, num_levels: int, norm_kind: str = "rmsnorm"):
        super().__init__()
        self.level = nn.Embedding(num_levels, d)
        nn.init.normal_(self.level.weight, std=0.02)
        self.score_in = nn.Linear(d, d, bias=False)
        self.score_out = nn.Linear(d, 1, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.norm = make_norm(norm_kind, d)

    def forward(self, h, valid, window: int, level: int):
        N, L, d = h.shape
        pad = (-L) % window
        if pad:
            h, valid = F.pad(h, (0, 0, 0, pad)), F.pad(valid, (0, pad), value=False)
        G = (L + pad) // window
        hw, vw = h.view(N, G, window, d), valid.view(N, G, window)
        e = self.level.weight[level]
        s = self.score_out(torch.tanh(self.score_in(hw) + e)).squeeze(-1).float().masked_fill(~vw, NEG)
        a = torch.softmax(s, dim=-1) * vw
        a = (a / a.sum(-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)
        pooled = (a.unsqueeze(-1) * self.value(hw)).sum(2)
        any_valid = vw.any(-1)
        return self.norm(pooled) * any_valid.unsqueeze(-1).to(pooled.dtype), any_valid


class HierarchicalLevels(nn.Module):
    """token -> phrase -> sentence -> paragraph -> chunk with shared pooling and top-down context.
    Levels are fixed token windows unless boundary-aware pooling is supplied upstream; they are
    learned aggregation proxies for linguistic units, not parsers."""

    def __init__(self, d: int, windows: list[int], norm_kind: str):
        super().__init__()
        self.ratios = [windows[0]] + [b // a for a, b in zip(windows, windows[1:])]
        self.pool = WindowAttentionPool(d, len(windows) + 1, norm_kind)
        self.topdown = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in windows[:-1])
        self.topdown_gate = nn.Parameter(torch.full((max(1, len(windows) - 1),), 0.1))
        self.level_tag = nn.Embedding(len(windows), d)
        nn.init.normal_(self.level_tag.weight, std=0.02)

    def forward(self, h, valid):
        levels, cur, cv = [], h, valid
        for i, ratio in enumerate(self.ratios):
            cur, cv = self.pool(cur, cv, ratio, i)
            levels.append((cur, cv))
        for i in range(len(levels) - 2, -1, -1):
            parent, _ = levels[i + 1]
            child, child_valid = levels[i]
            up = parent.repeat_interleave(self.ratios[i + 1], dim=1)[:, :child.shape[1]]
            child = (child + self.topdown_gate[i] * self.topdown[i](up)) * child_valid.unsqueeze(-1).to(child.dtype)
            levels[i] = (child, child_valid)
        # chunk summary reads every level (cross-level communication), tagged by level
        tokens = torch.cat([(lv + self.level_tag.weight[i].to(lv.dtype)) * vv.unsqueeze(-1).to(lv.dtype)
                            for i, (lv, vv) in enumerate(levels)], dim=1)
        token_valid = torch.cat([vv for _, vv in levels], dim=1)
        summary, _ = self.pool(tokens, token_valid, tokens.shape[1], len(self.ratios))
        return summary.squeeze(1), levels


class EvidenceSelector(nn.Module):
    def __init__(self, d: int, k: int):
        super().__init__()
        self.k = k
        self.score = nn.Linear(d, 1)

    def forward(self, h, valid, token_index):
        scores = self.score(h).squeeze(-1)
        k = min(self.k, h.shape[1])
        if k == 0:
            empty = h.new_zeros((h.shape[0], 0, h.shape[-1]))
            return empty, token_index[:, :0], valid[:, :0], scores
        masked = scores.float().masked_fill(~valid, float("-inf"))
        top_s, top_i = masked.topk(k, dim=-1)
        ev_valid = torch.isfinite(top_s)
        ev = h.gather(1, top_i.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        ev = ev * torch.sigmoid(torch.where(ev_valid, top_s, top_s.new_zeros(()))).unsqueeze(-1).to(ev.dtype)
        return ev * ev_valid.unsqueeze(-1).to(ev.dtype), token_index.gather(1, top_i), ev_valid, scores


# ------------------------------------------------------------------------------ global encoder
def chunk_position_features(offsets, chunk_valid, max_context: float, unit: float):
    off = offsets.float()
    big = torch.finfo(torch.float32).max
    first = off.masked_fill(~chunk_valid, big).amin(1, keepdim=True)
    last = off.masked_fill(~chunk_valid, -big).amax(1, keepdim=True)
    is_first, is_last = (off == first) & chunk_valid, (off == last) & chunk_valid
    rel = ((off - first) / (last - first + unit).clamp_min(1.0)).clamp(0, 1)
    feats = torch.stack([off / max_context, torch.log1p(off) / math.log1p(max_context), rel,
                         is_first.float(), is_last.float()], dim=-1)
    return torch.cat([feats, sinusoidal_features(off / unit, 8)], dim=-1), is_first, is_last


class GlobalEncoder(nn.Module):
    """Cross-chunk reasoning. Geometry comes only from absolute chunk offsets, never from tensor
    index, so physically reordering chunks (offsets travelling with them) leaves outputs unchanged
    while genuinely moving a chunk to another offset changes them."""

    def __init__(self, cfg, opts):
        super().__init__()
        d = cfg.d_model
        self.opts = opts
        self.unit = float(cfg.chunk_tokens)
        self.stride = float(opts.chunk_stride or cfg.chunk_tokens)
        self.max_context = float(cfg.max_context_tokens)
        self.kinds = opts.resolved_global_layers(cfg.n_global_layers)
        block = _block_cfg(cfg, opts, opts.global_kv_heads)
        from dataclasses import replace
        from ..layers.residual import depth_residual_scale
        block = replace(block, residual_scale=depth_residual_scale(opts.residual_scale, len(self.kinds)))
        layers = []
        for kind in self.kinds:
            if kind in ("window", "local_global", "full"):
                layers.append(TransformerBlock(block))
            elif kind == "evidence":
                layers.append(CrossAttentionBlock(block))
            elif kind == "latent":
                layers.append(LatentBottleneck(block, opts.latent_tokens))
            else:
                layers.append(MultiScaleChunkAggregator(d, tuple(opts.chunk_scales)))
        self.layers = nn.ModuleList(layers)
        self.position_proj = nn.Linear(13, d, bias=False)
        self.position_gate = nn.Parameter(torch.tensor(0.0))
        self.chunk_index = nn.Embedding(opts.max_chunks, d)
        nn.init.normal_(self.chunk_index.weight, std=0.02)
        self.risk = nn.Linear(d, 1)
        self.risk_to_state = nn.Linear(1, d, bias=False)
        nn.init.normal_(self.risk_to_state.weight, std=0.02)
        self.final_norm = make_norm(opts.norm, d)
        self.doc_pool = WindowAttentionPool(d, 1, opts.norm)
        self.doc_mix = nn.Linear(3 * d, d)
        self.doc_norm = make_norm(opts.norm, d)

    def forward(self, summaries, offsets, chunk_valid, ev, ev_pos, ev_valid):
        B, C, d = summaries.shape
        feats, is_first, is_last = chunk_position_features(offsets, chunk_valid, self.max_context, self.unit)
        index = (offsets.float() / self.stride).round().long().clamp(0, self.opts.max_chunks - 1)
        x = summaries + torch.sigmoid(self.position_gate) * self.position_proj(feats.to(summaries.dtype)) \
            + self.chunk_index(index)
        x = x * chunk_valid.unsqueeze(-1).to(x.dtype)
        risk = self.risk(x).squeeze(-1)
        x = x + self.risk_to_state(torch.sigmoid(risk).unsqueeze(-1).to(x.dtype)) * chunk_valid.unsqueeze(-1).to(x.dtype)
        m = min(self.opts.global_top_chunks, C)
        flags = is_first | is_last
        if m:
            top = risk.float().masked_fill(~chunk_valid, float("-inf")).topk(m, dim=-1).indices
            flags = flags | torch.zeros_like(flags).scatter(1, top, True)
        flags = flags & chunk_valid
        chunk_pos = offsets.float() / self.unit
        for kind, layer in zip(self.kinds, self.layers):
            if kind in ("window", "local_global", "full"):
                pattern = {"window": "sliding", "local_global": "global_local", "full": "full"}[kind]
                allowed = build_pattern_mask(pattern, chunk_pos, chunk_pos, chunk_valid, chunk_valid,
                                             window=self.opts.global_window, global_q=flags, global_k=flags)
                x = layer(x, chunk_pos, allowed, chunk_valid)
            elif kind == "evidence":
                allowed = valid_pair_mask(chunk_valid, ev_valid)
                x = layer(x, ev, allowed=allowed, q_pos=chunk_pos, k_pos=ev_pos.float() / self.unit,
                          valid_q=chunk_valid)
            elif kind == "latent":
                x, _ = layer(x, chunk_valid)
            else:
                x = (x + layer(x, offsets, chunk_valid)) * chunk_valid.unsqueeze(-1).to(x.dtype)
        x = self.final_norm(x) * chunk_valid.unsqueeze(-1).to(x.dtype)
        pooled, _ = self.doc_pool(x, chunk_valid, C, 0)
        w = chunk_valid.unsqueeze(-1).to(x.dtype)
        mean = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
        peak = x.masked_fill(~chunk_valid.unsqueeze(-1), float("-inf")).amax(1)
        peak = torch.where(chunk_valid.any(1, keepdim=True), peak, torch.zeros_like(peak))
        document = self.doc_norm(self.doc_mix(torch.cat([pooled.squeeze(1), mean, peak], dim=-1)))
        return x, document, risk, flags
