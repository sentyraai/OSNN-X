"""V6 Edge / Base / Large / Research profiles. Values are STARTING CANDIDATES (never validated optima); parameter counts in the reports come from constructed models.
The research profile is never applied to edge hardware: each profile is a separate, self-contained set of options."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ..config import OSNNConfig, osnn_x_v4_config
from ..v5.profiles import PROFILES as V5_PROFILES

_V6_HEADS = ["hierarchical", "severity", "family", "unknown", "localization", "evidence", "conflict", "agent_risk", "provenance_risk", "open_set", "contrastive", "prototype", "ensemble"]
_LEVELS = ["chunk", "specialist", "output"]
PROFILES = {
    "edge": dict(base=dict(n_local_layers=8, n_global_layers=4, num_experts=4),
                 v6=dict(global_layers=["local_global", "linear", "retrieval", "evidence"], adaptive_depth=True, exit_every=4, min_depth=4, experts_per_group=1, group_top_k=2,
                         ensemble_members=2, prototypes_per_class=1, svdd_centers=2, memory_slots=8, moe_levels=_LEVELS, heads=[h for h in _V6_HEADS if h not in ("family", "provenance_risk")])),
    "base": dict(base=dict(n_local_layers=12, n_global_layers=6, num_experts=8),
                 v6=dict(global_layers=["local_global", "linear", "retrieval", "evidence", "glcomm", "latent"], adaptive_depth=True, exit_every=4, min_depth=4, experts_per_group=2,
                         group_top_k=2, ensemble_members=4, prototypes_per_class=2, svdd_centers=4, memory_slots=16, moe_levels=_LEVELS, heads=list(_V6_HEADS))),
    "large": dict(base=dict(n_local_layers=20, n_global_layers=8, num_experts=8),
                  v6=dict(global_layers=["local_global", "linear", "retrieval", "evidence", "glcomm", "latent", "hier", "full"], adaptive_depth=True, exit_every=5, min_depth=5,
                          experts_per_group=2, group_top_k=3, ensemble_members=4, prototypes_per_class=2, svdd_centers=4, memory_slots=32, moe_levels=_LEVELS, heads=list(_V6_HEADS))),
    "research": dict(base=dict(n_local_layers=32, n_global_layers=10, num_experts=16, gradient_checkpointing=True),
                     v6=dict(global_layers=["local_global", "linear", "retrieval", "evidence", "glcomm", "latent", "hier", "full", "evidence", "glcomm"], adaptive_depth=True,
                             exit_every=8, min_depth=8, experts_per_group=3, group_top_k=3, ensemble_members=6, prototypes_per_class=3, svdd_centers=8, memory_slots=64,
                             local_attention="hybrid", hybrid_exact_every=4, moe_levels=_LEVELS, heads=list(_V6_HEADS))),
}


def v6_profile_config(name: str, *, multilingual: bool = False, **overrides) -> OSNNConfig:
    """Build and validate a v6 config. ``overrides`` may set OSNNConfig fields and, under key ``v6``, option fields."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    v5_spec = V5_PROFILES[name]                                   # width / modalities / encoders are shared with v5 on purpose
    fields = osnn_x_v4_config("base").to_dict()
    fields.update(pretrained_backbone_name="", pretrained_backbone_hidden_size=768, pretrained_tokenizer_identity=None, v5=None, v6=None, architecture_version=6)
    fields.update(v5_spec["base"])
    fields.update(PROFILES[name]["base"])
    v6 = {**v5_spec["v5"], **PROFILES[name]["v6"], **overrides.pop("v6", {})}
    fields.update(overrides)
    if multilingual:
        fields.update(vocab_size=250002, chunk_tokens=min(fields["chunk_tokens"], 512), pretrained_backbone_name="intfloat/multilingual-e5-base", pretrained_backbone_hidden_size=768,
                      pretrained_backbone_pad_token_id=1, pretrained_backbone_local_files_only=True)
        v6["text_input_mode"] = "pretrained_canonical"
    else:
        fields.setdefault("vocab_size", 32000)
    fields["label_names"] = tuple(fields["label_names"])
    fields["v6"] = v6
    return OSNNConfig.from_dict(fields).validate()


def parameter_count_report(names=None, **overrides) -> dict:
    """Exact parameter counts from models constructed on the meta device (no memory), plus per-component totals."""
    from ..factory import build_model
    out = {}
    for name in names or PROFILES:
        cfg = v6_profile_config(name, **overrides)
        with torch.device("meta"):
            model = build_model(cfg)
        groups: dict[str, int] = {}
        for pname, p in model.named_parameters():
            groups[pname.split(".")[0]] = groups.get(pname.split(".")[0], 0) + p.numel()
        out[name] = {"total": sum(groups.values()), "by_component": dict(sorted(groups.items(), key=lambda kv: -kv[1])), "d_model": cfg.d_model,
                     "local_layers": cfg.n_local_layers, "global_layers": cfg.n_global_layers}
    return out


def write_profile_files(directory) -> list[Path]:
    out = []
    for name in PROFILES:
        path = Path(directory) / f"osnn-x-v6-{name}.json"
        path.write_text(json.dumps(v6_profile_config(name).to_dict(), indent=2, sort_keys=True) + "\n")
        out.append(path)
    return out
