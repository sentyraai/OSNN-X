"""Edge / base / large / research profiles. The values are *starting candidates*, not validated optima: sizes are
reported only from constructed models (see OSNN_X_V5_BENCHMARK_REPORT.md), never from target parameter counts."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import OSNNConfig, osnn_x_v4_config

_ALL_HEADS = ["hierarchical", "severity", "family", "unknown", "localization", "evidence", "conflict", "agent_risk",
              "provenance_risk", "open_set", "contrastive"]

PROFILES = {
    "edge": dict(
        base=dict(d_model=256, n_heads=8, n_local_layers=6, n_global_layers=2, chunk_tokens=256,
                  max_context_tokens=8192, behavior_layers=1, num_experts=4, expert_top_k=2,
                  hierarchical_specialists_per_task=2, ff_multiplier=4, max_image_patches=1024),
        v5=dict(local_kv_heads=2, global_kv_heads=2, evidence_tokens=2, scale_windows=[8, 32, 128], latent_tokens=8,
                global_layers=["local_global", "evidence"], modalities=["image", "audio", "agent", "provenance", "extraction"],
                vision_stage_layers=[2], vision_global_tokens=2, vision_region_grid=3, audio_layers=2, audio_max_segments=4,
                audio_tokens_per_segment=4, fusion_layers=1, fusion_latents=8, graph_latents=2, graph_causal_hops=1,
                moe_levels=["chunk", "task", "specialist"], heads=[h for h in _ALL_HEADS if h not in ("family", "provenance_risk")],
                agent_mode="directed_only", modality_dropout=0.1)),
    "base": dict(
        base=dict(d_model=512, n_heads=8, n_local_layers=12, n_global_layers=3, chunk_tokens=512,
                  max_context_tokens=32768, behavior_layers=2, num_experts=8, expert_top_k=2,
                  hierarchical_specialists_per_task=4, ff_multiplier=4, max_image_patches=4096),
        v5=dict(local_kv_heads=4, global_kv_heads=4, evidence_tokens=4, latent_tokens=16,
                global_layers=["local_global", "evidence", "latent"], vision_stage_layers=[3, 3], audio_layers=4,
                video_spatial_layers=1, video_temporal_layers=2, fusion_layers=2, fusion_latents=16, heads=list(_ALL_HEADS))),
    "large": dict(
        base=dict(d_model=768, n_heads=12, n_local_layers=16, n_global_layers=4, chunk_tokens=512,
                  max_context_tokens=65536, behavior_layers=3, num_experts=8, expert_top_k=2,
                  hierarchical_specialists_per_task=4, ff_multiplier=4, max_image_patches=4096),
        v5=dict(local_kv_heads=4, global_kv_heads=4, evidence_tokens=4, latent_tokens=32, vision_stage_layers=[4, 4],
                audio_layers=6, video_spatial_layers=2, video_temporal_layers=3, fusion_layers=3, fusion_latents=32,
                heads=list(_ALL_HEADS))),
    "research": dict(
        base=dict(d_model=1024, n_heads=16, n_local_layers=24, n_global_layers=6, chunk_tokens=512,
                  max_context_tokens=131072, behavior_layers=3, num_experts=16, expert_top_k=2,
                  hierarchical_specialists_per_task=6, ff_multiplier=4, max_image_patches=4096, gradient_checkpointing=True),
        v5=dict(local_kv_heads=4, global_kv_heads=4, evidence_tokens=8, latent_tokens=64, max_chunks=4096,
                global_layers=["local_global", "evidence", "latent", "hier", "full", "evidence"],
                vision_stage_layers=[4, 6], audio_layers=8, video_spatial_layers=2, video_temporal_layers=4,
                fusion_layers=4, fusion_latents=64, graph_causal_hops=3, graph_temporal_layers=2, heads=list(_ALL_HEADS))),
}


def v5_profile_config(name: str, *, multilingual: bool = False, **overrides) -> OSNNConfig:
    """Build and validate a v5 config. ``overrides`` may set OSNNConfig fields and, under key ``v5``, option fields.
    multilingual=True switches to the pretrained multilingual tokenizer/backbone as the canonical text input."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    spec = PROFILES[name]
    # inherit label space, loss weights and open-set settings from the v4 preset so datasets/calibration stay shared
    fields = osnn_x_v4_config("base").to_dict()
    fields.update(pretrained_backbone_name="", pretrained_backbone_hidden_size=768, pretrained_tokenizer_identity=None,
                  v5=None, architecture_version=5)
    fields.update(spec["base"])
    v5 = dict(spec["v5"])
    v5.update(overrides.pop("v5", {}))
    fields.update(overrides)
    if multilingual:
        fields.update(vocab_size=250002, chunk_tokens=min(fields["chunk_tokens"], 512),
                      pretrained_backbone_name="intfloat/multilingual-e5-base", pretrained_backbone_hidden_size=768,
                      pretrained_backbone_pad_token_id=1, pretrained_backbone_local_files_only=True)
        v5["text_input_mode"] = "pretrained_canonical"
    else:
        fields.setdefault("vocab_size", 32000)
    fields["label_names"] = tuple(fields["label_names"])
    fields["v5"] = v5
    return OSNNConfig.from_dict(fields).validate()


def write_profile_files(directory) -> list[Path]:
    out = []
    for name in PROFILES:
        path = Path(directory) / f"osnn-x-v5-{name}.json"
        path.write_text(json.dumps(v5_profile_config(name).to_dict(), indent=2, sort_keys=True) + "\n")
        out.append(path)
    return out
