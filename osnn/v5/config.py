"""OSNN-X v5 options. Stored under ``OSNNConfig.v5`` (a plain dict) so v1-v4 configs and
state-dict layouts are untouched; validated only when ``architecture_version == 5``."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

TEXT_INPUT_MODES = ("learned", "pretrained_canonical")
GLOBAL_LAYER_KINDS = ("window", "local_global", "full", "evidence", "latent", "hier")
LOCAL_PATTERNS = ("full", "sliding", "dilated", "strided")
MOE_LEVELS = ("task", "modality", "chunk", "specialist", "output")
FUSION_MODES = ("concat_gate", "cross_attention", "perceiver")
AGENT_MODES = ("directed_only", "directed_main_legacy_aux", "residual_cross_branch")
MODALITY_BRANCHES = ("image", "audio", "video", "agent", "provenance", "extraction")
HEAD_NAMES = ("hierarchical", "severity", "family", "unknown", "localization", "evidence", "conflict",
              "agent_risk", "provenance_risk", "open_set", "contrastive")


def _lst(*values):
    return field(default_factory=lambda: list(values))


@dataclass
class OSNNV5Options:
    # ---- text path -------------------------------------------------------------------
    text_input_mode: str = "learned"      # pretrained_canonical => pretrained tokenizer ids are THE input ids
    chunk_stride: int = 0                 # 0 -> chunk_tokens (no overlap); < chunk_tokens -> overlapping chunks
    local_kv_heads: int = 0               # 0 -> MHA, 1 -> MQA, otherwise GQA
    local_pattern: str = "full"
    local_window: int = 128
    local_dilation: int = 2
    norm: str = "rmsnorm"
    ffn: str = "swiglu"
    ffn_expansion: float = 0.0            # 0 -> OSNNConfig.ff_multiplier
    rope_theta: float = 10000.0
    qk_norm: bool = True
    relative_bias: bool = False
    layerscale_init: float | None = 0.1
    residual_scale: str = "depth"
    gated_residual: str | None = None
    drop_path: float = 0.0
    attention_dropout: float = 0.0
    attention_backend: str = "sdpa"
    # ---- embeddings / metadata -------------------------------------------------------
    num_token_types: int = 16
    num_segments: int = 16
    num_sources: int = 32
    num_languages: int = 64
    num_trust_levels: int = 4
    num_provenance_kinds: int = 8
    # ---- hierarchy -------------------------------------------------------------------
    scale_windows: list = _lst(8, 32, 128)  # phrase / sentence / paragraph proxies (token windows)
    evidence_tokens: int = 4
    # ---- global long-context ---------------------------------------------------------
    global_layers: list | None = None     # per-layer kinds; None -> cycle through DEFAULT_GLOBAL
    global_kv_heads: int = 0
    global_window: float = 3.0            # chunk units
    global_top_chunks: int = 2
    latent_tokens: int = 16
    chunk_scales: list = _lst(1, 3, 9)
    max_chunks: int = 2048
    global_position_mode: str = "offset"     # "none" = ablation only: the model is blind to document position
    # ---- modality branches (text is always on; others can be switched off per profile) -------
    modalities: list = _lst(*MODALITY_BRANCHES)
    vision_stage_layers: list = _lst(2, 2)
    vision_global_tokens: int = 4
    vision_region_grid: int = 4
    vision_dense_limit: int = 1024
    vision_backbone_name: str = ""           # optional pretrained visual encoder (local files, pinned revision)
    vision_backbone_revision: str = ""
    vision_backbone_hidden: int = 0
    audio_layers: int = 4
    audio_n_mels: int = 64
    audio_sample_rate: int = 16000
    audio_conv_kernel: int = 15
    audio_segment_seconds: float = 30.0
    audio_max_segments: int = 8
    audio_tokens_per_segment: int = 8
    video_spatial_layers: int = 1
    video_temporal_layers: int = 2
    video_region_grid: int = 2
    video_scene_tokens: int = 4
    video_motion: bool = True
    video_factorized: bool = True
    video_time_unit: float = 1.0
    # ---- graphs ---------------------------------------------------------------------------------
    graph_causal_hops: int = 2
    graph_temporal_layers: int = 1
    graph_latents: int = 4
    agent_mode: str = "directed_main_legacy_aux"
    # ---- fusion / MoE / heads ---------------------------------------------------------------------
    fusion_layers: int = 2
    fusion_latents: int = 16
    modality_dropout: float = 0.1
    moe_levels: list = _lst(*MOE_LEVELS)
    moe_capacity_factor: float = 1.25
    moe_expansion: float = 1.0
    heads: list = _lst(*HEAD_NAMES)
    label_groups: list | None = None         # parent group id per label (None -> single "any attack" parent)
    num_attack_families: int = 0             # 0 -> num_labels

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict | None) -> "OSNNV5Options":
        value = dict(value or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"unknown v5 option(s): {', '.join(unknown)}")
        return cls(**value)

    def resolved_global_layers(self, count: int) -> list[str]:
        if self.global_layers is not None:
            return list(self.global_layers)
        return [DEFAULT_GLOBAL[i % len(DEFAULT_GLOBAL)] for i in range(count)]

    def validate(self, cfg) -> "OSNNV5Options":
        if self.text_input_mode not in TEXT_INPUT_MODES:
            raise ValueError(f"text_input_mode must be one of {TEXT_INPUT_MODES}")
        if self.local_pattern not in LOCAL_PATTERNS:
            raise ValueError(f"local_pattern must be one of {LOCAL_PATTERNS}")
        if self.chunk_stride < 0 or self.chunk_stride > cfg.chunk_tokens:
            raise ValueError("chunk_stride must be in [0, chunk_tokens]")
        kv = self.local_kv_heads or cfg.n_heads
        if cfg.n_heads % kv:
            raise ValueError("n_heads must be divisible by local_kv_heads")
        if (cfg.d_model // cfg.n_heads) % 2:
            raise ValueError("v5 uses RoPE: head_dim must be even")
        if self.global_kv_heads and cfg.n_heads % self.global_kv_heads:
            raise ValueError("n_heads must be divisible by global_kv_heads")
        if self.ffn_expansion < 0 or not 0.0 <= self.drop_path < 1.0 or not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("invalid ffn_expansion / drop_path / attention_dropout")
        if self.residual_scale not in ("none", "depth"):
            try:
                if not 0.0 < float(self.residual_scale) <= 1.0:
                    raise ValueError
            except ValueError:
                raise ValueError("residual_scale must be 'none', 'depth' or a float in (0, 1]") from None
        windows = list(self.scale_windows)
        if not windows or any((not isinstance(w, int)) or w < 2 for w in windows):
            raise ValueError("scale_windows must be integers >= 2")
        if any(b % a for a, b in zip(windows, windows[1:])):
            raise ValueError("each scale window must be a multiple of the previous one (hierarchical pooling)")
        if windows[-1] > cfg.chunk_tokens:
            raise ValueError("largest scale window cannot exceed chunk_tokens")
        if not 0 <= self.evidence_tokens <= cfg.chunk_tokens:
            raise ValueError("evidence_tokens must be in [0, chunk_tokens]")
        layers = self.resolved_global_layers(cfg.n_global_layers)
        if len(layers) != cfg.n_global_layers or any(k not in GLOBAL_LAYER_KINDS for k in layers):
            raise ValueError(f"global_layers must list {cfg.n_global_layers} kinds from {GLOBAL_LAYER_KINDS}")
        if "evidence" in layers and self.evidence_tokens == 0:
            raise ValueError("an 'evidence' global layer needs evidence_tokens > 0")
        if self.global_window < 0 or self.global_top_chunks < 0 or self.latent_tokens <= 0 or self.max_chunks <= 0:
            raise ValueError("invalid global-encoder sizes")
        if any((not isinstance(s, int)) or s < 1 or s % 2 == 0 for s in self.chunk_scales):
            raise ValueError("chunk_scales must be positive odd integers")
        for name in ("num_token_types", "num_segments", "num_sources", "num_languages",
                     "num_trust_levels", "num_provenance_kinds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.global_position_mode not in ("offset", "none"):
            raise ValueError("global_position_mode must be 'offset' or 'none'")
        if self.global_position_mode == "none" and "hier" in layers:
            raise ValueError("a 'hier' global layer orders chunks by offset and cannot run with global_position_mode='none'")
        if any(m not in MODALITY_BRANCHES for m in self.modalities):
            raise ValueError(f"modalities must be a subset of {MODALITY_BRANCHES}")
        if any(m not in MOE_LEVELS for m in self.moe_levels) or any(h not in HEAD_NAMES for h in self.heads):
            raise ValueError("unknown moe level or head name")
        if self.agent_mode not in AGENT_MODES:
            raise ValueError(f"agent_mode must be one of {AGENT_MODES}")
        if cfg.d_model % 4:
            raise ValueError("v5 requires d_model divisible by 4 (2-D positional encoding)")
        if (not self.vision_stage_layers or any((not isinstance(n, int)) or n < 1 for n in self.vision_stage_layers)
                or min(self.vision_global_tokens, self.vision_region_grid, self.audio_layers, self.audio_n_mels,
                       self.audio_max_segments, self.audio_tokens_per_segment, self.video_region_grid,
                       self.video_scene_tokens, self.fusion_layers, self.fusion_latents, self.graph_latents) < 1
                or min(self.video_spatial_layers, self.video_temporal_layers, self.graph_causal_hops,
                       self.graph_temporal_layers) < 0):
            raise ValueError("invalid modality / graph / fusion sizes")
        if not 0.0 <= self.modality_dropout < 1.0 or self.moe_capacity_factor <= 0 or self.moe_expansion <= 0:
            raise ValueError("invalid modality_dropout / moe_capacity_factor / moe_expansion")
        if self.label_groups is not None and (len(self.label_groups) != cfg.num_labels
                                              or any((not isinstance(g, int)) or g < 0 for g in self.label_groups)):
            raise ValueError("label_groups needs one non-negative integer per label")
        if self.num_attack_families < 0:
            raise ValueError("num_attack_families must be >= 0")
        if bool(self.vision_backbone_name) != bool(self.vision_backbone_revision):
            raise ValueError("a pretrained vision backbone needs both a name and a pinned revision")
        if self.vision_backbone_name and self.vision_backbone_hidden <= 0:
            raise ValueError("vision_backbone_hidden must be positive when a vision backbone is configured")
        if self.text_input_mode == "learned" and cfg.pretrained_backbone_name:
            raise ValueError("v5 never mixes two tokenizations: use text_input_mode='pretrained_canonical' "
                             "with a pretrained backbone, or clear pretrained_backbone_name")
        if self.text_input_mode == "pretrained_canonical":
            if not cfg.pretrained_backbone_name:
                raise ValueError("pretrained_canonical text input needs pretrained_backbone_name")
            if cfg.chunk_tokens > cfg.pretrained_backbone_max_length:
                raise ValueError("chunk_tokens cannot exceed pretrained_backbone_max_length (backbone sees one chunk)")
        return self


DEFAULT_GLOBAL = ("local_global", "evidence", "latent", "full")
