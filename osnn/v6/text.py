"""V6 text-side modules: embeddings with an obfuscation-flag stream and the adaptive local encoder."""
from __future__ import annotations

import torch
from torch import nn

from ..layers.masks import build_pattern_mask
from ..layers.positional import local_positions
from ..v5.text import V5Embeddings, sinusoidal_features
from .adaptive_depth import AdaptiveDepthStack
from .layers import V6Stack, layer_attention_kinds, make_block_spec


class V6Embeddings(V5Embeddings):
    """v5 embeddings plus a bag of obfuscation flags per token (``flags`` bitmask, ``flag_bits`` bits) entering through its own gate. ``flag_bits == 0`` = v5."""

    def __init__(self, cfg, opts):
        super().__init__(cfg, opts)
        self.flag_bits = int(opts.flag_bits)
        if self.flag_bits:
            self.flag_proj = nn.Linear(self.flag_bits, cfg.d_model, bias=False)
            nn.init.normal_(self.flag_proj.weight, std=0.02)
            self.flag_gate = nn.Parameter(torch.tensor(-1.0))
            self.register_buffer("bit_index", torch.arange(self.flag_bits), persistent=False)

    def forward(self, ids, valid, token_index, meta: dict, semantic=None, flags: torch.Tensor | None = None):
        meta = dict(meta)
        flags = meta.pop("flags", flags)
        if self.canonical:
            if semantic is None:
                raise ValueError("pretrained_canonical text input requires backbone token states")
            x = semantic
        else:
            x = self.token(ids)
        total = None
        for key, values in meta.items():
            if key not in self.meta:
                raise ValueError(f"unknown metadata stream {key!r}")
            if values.numel() and (int(values.min()) < 0 or int(values.max()) >= self.sizes[key]):
                raise ValueError(f"{key} ids must be in [0, {self.sizes[key] - 1}]")
            piece = self.meta[key](values)
            total = piece if total is None else total + piece
        if total is not None:
            x = x + torch.sigmoid(self.meta_gate(x)) * total
        if flags is not None:
            if not self.flag_bits:
                raise ValueError("flags were provided but flag_bits == 0")
            if flags.numel() and (int(flags.min()) < 0 or int(flags.max()) >= 2 ** self.flag_bits):
                raise ValueError(f"flags must be bitmasks in [0, {2 ** self.flag_bits - 1}]")
            x = x + torch.sigmoid(self.flag_gate) * self.flag_proj(((flags.unsqueeze(-1) >> self.bit_index) & 1).to(x.dtype))
        x = x + torch.sigmoid(self.position_gate) * self.position_proj(sinusoidal_features(token_index, 16, max_period=self.max_context).to(x.dtype))
        return self.out_norm(x) * valid.unsqueeze(-1).to(x.dtype)


class V6LocalEncoder(nn.Module):
    """Deep local transformer. ``stack`` keeps the v5 parameter layout (``layers.N.*`` / ``final_norm``) so v5 weights migrate by name."""

    def __init__(self, cfg, opts, num_labels: int):
        super().__init__()
        self.opts, self.n_layers = opts, cfg.n_local_layers
        spec = make_block_spec(cfg, opts, opts.local_kv_heads, "local")
        kinds = layer_attention_kinds(opts.local_attention, cfg.n_local_layers, opts.hybrid_exact_every)
        # Full attention needs only a key-padding mask.  Building a dense [B,1,S,S]
        # mask for the common full-pattern case wastes O(B*S^2) memory and forces
        # SDPA to carry a much larger mask through every layer.  V6Attention can
        # consume the compact [B,S] key-valid mask directly.
        self.needs_pairwise_mask = opts.local_pattern != "full" and any(k == "exact" for k in kinds)
        kw = dict(drop_path_max=opts.drop_path, residual_scale_mode=opts.residual_scale, gradient_checkpointing=cfg.gradient_checkpointing, attention_kinds=kinds)
        if opts.adaptive_depth:
            exits = list(opts.exit_layers) if opts.exit_layers else list(range(opts.exit_every, cfg.n_local_layers, opts.exit_every))
            self.stack = AdaptiveDepthStack(spec, cfg.n_local_layers, num_labels, exits, opts.min_depth, opts.exit_halt_threshold, opts.exit_max_uncertainty,
                                            opts.exit_max_risk, **kw)
        else:
            self.stack = V6Stack(spec, cfg.n_local_layers, **kw)
        self.adaptive = bool(opts.adaptive_depth)
        self.trim_padding = True            # inference only: run short chunk rows at their own length (same outputs, less work)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, adaptive: bool = False):
        pos = local_positions(valid)
        allowed = None
        if self.needs_pairwise_mask:
            allowed = build_pattern_mask(self.opts.local_pattern, pos, pos, valid, valid, window=self.opts.local_window, dilation=self.opts.local_dilation,
                                         stride=max(1, self.opts.local_window // 2))
        T = x.shape[1]
        # Training keeps the rectangular path so dropout / drop-path consume the generator exactly as before.
        if self.trim_padding and not self.training and T > 32:
            end = (valid * torch.arange(1, T + 1, device=valid.device)).amax(dim=1)          # one past the last real token of each row
            need = ((end.clamp_min(1) + 31) // 32 * 32).clamp_max(T)
            short = need < T
            if bool(short.any()):
                return self._run_split(x, pos, allowed, valid, adaptive, short, int(need[short].max()))
        return self._run(x, pos, allowed, valid, adaptive)

    def _run(self, x, pos, allowed, valid, adaptive):
        if self.adaptive:
            return self.stack(x, pos, allowed, valid, adaptive=adaptive)
        return self.stack(x, pos, allowed, valid), {"depth_used": torch.full((x.shape[0],), self.n_layers, dtype=torch.long, device=x.device)}

    def _run_split(self, x, pos, allowed, valid, adaptive, short, short_len):
        """Two groups: rows that end early (trimmed to ``short_len``) and rows that use the full width. Rows never attend to each
        other, so each group equals its slice of the rectangular run; padded positions are filled with what that run produces."""
        T = x.shape[1]
        parts = []
        for rows, width in ((short.nonzero(as_tuple=True)[0], short_len), ((~short).nonzero(as_tuple=True)[0], T)):
            if rows.numel():
                alw = None if allowed is None else allowed.index_select(0, rows)[..., :width, :width]
                parts.append((rows, width, self._run(x[rows, :width], pos[rows, :width], alw, valid[rows, :width], adaptive)))
        order = torch.cat([rows for rows, _, _ in parts]).argsort()

        def join(values):
            return torch.cat(values).index_select(0, order)

        def widen(t, width, fill):
            return t if width == T else torch.cat([t, fill.expand(t.shape[0], T - width, *t.shape[2:]).to(t.dtype)], dim=1)

        out = join([widen(o, w, o.new_zeros(())) for _, w, (o, _) in parts])
        info = {"depth_used": join([i["depth_used"] for _, _, (_, i) in parts])}
        first = parts[0][2][1]
        if "exit_counts" in first:
            info["exit_counts"] = first["exit_counts"]
        if "exit_logits" in first:
            info["exit_logits"] = [join([i["exit_logits"][k] for _, _, (_, i) in parts]) for k in range(len(first["exit_logits"]))]
            info["halt_logits"] = [join([i["halt_logits"][k] for _, _, (_, i) in parts]) for k in range(len(first["halt_logits"]))]
            risk = []
            for k, head in enumerate(self.stack.exits.values()):
                pad = head.risk(head.norm(x.new_zeros(1, 1, x.shape[-1]))).squeeze(-1)      # risk of an all-zero (padding) state
                risk.append(join([widen(i["risk_logits"][k], w, pad) for _, w, (_, i) in parts]))
            info["risk_logits"] = risk
        return out, info
