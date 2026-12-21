"""Explicit v5 -> v6 weight migration. Nothing is migrated silently:
  identical  key and shape match                    -> copied
  fused_qkv  v5 q_proj / k_proj / v_proj            -> concatenated into v6 ``qkv_proj`` (exact)
  fused_glu  v5 w_gate / w_up                       -> concatenated into v6 ``w_gateup`` (exact)
  fresh      no v5 counterpart                      -> keeps the v6 initialisation (exit heads, hierarchy, interaction, ...)
  mismatch   key exists but shape differs           -> NEVER copied; refused unless ``allow_shape_mismatch=True`` (then fresh)
  dropped    v5 keys with no v6 home                -> reported
``equivalence_options`` selects, for every component, the implementation that is mathematically the v5 one, so the migrated model reproduces v5 outputs (tests/test_v6_migration.py)."""
from __future__ import annotations

import copy

import torch

from ..config import OSNNConfig
from ..v5.config import OSNNV5Options


def equivalence_options(v5: dict | None) -> dict:
    base = OSNNV5Options.from_dict(v5).to_dict()
    base.update(dict(fused_kernels=True, hierarchy="fixed", fusion_interaction="v5", moe_impl="v5", adaptive_aggregation=False, ordinal_severity=False,
                     graph_adaptive_neighborhood=False, graph_trust_boundary=False, flag_bits=0, adaptive_depth=False, local_attention="exact",
                     rope_variant="standard", global_rope_variant="standard"))
    return base


def v6_config_from_v5(cfg: OSNNConfig, v6_options: dict | None = None) -> OSNNConfig:
    """Config of a v6 model with the same tensor dimensions as ``cfg`` (a v5 config). Default options = equivalence mode."""
    if cfg.architecture_version != 5:
        raise ValueError("expected a v5 config")
    data = copy.deepcopy(cfg.to_dict())
    data["architecture_version"], data["v5"] = 6, None
    data["v6"] = {**equivalence_options(cfg.v5), **(v6_options or {})}
    return OSNNConfig.from_dict(data).validate()


def migrate_v5_state_dict(v5_state: dict, v6_model: torch.nn.Module, allow_shape_mismatch: bool = False):
    target = v6_model.state_dict()
    new, used = {}, set()
    report = {"identical": [], "fused_qkv": [], "fused_glu": [], "fresh": [], "mismatch": [], "dropped": []}
    for key, tensor in target.items():
        if key in v5_state:
            src = v5_state[key]
            if tuple(src.shape) == tuple(tensor.shape):
                new[key] = src.detach().clone()
                used.add(key)
                report["identical"].append(key)
            else:
                report["mismatch"].append((key, tuple(src.shape), tuple(tensor.shape)))
                new[key] = tensor.detach().clone()
            continue
        done = False
        for fused, parts, tag in (("qkv_proj.", ("q_proj.", "k_proj.", "v_proj."), "fused_qkv"), ("w_gateup.", ("w_gate.", "w_up."), "fused_glu")):
            if fused in key:
                head, suffix = key.rsplit(fused, 1)
                names = [f"{head}{p}{suffix}" for p in parts]
                if all(n in v5_state for n in names):
                    joined = torch.cat([v5_state[n].detach() for n in names], 0)
                    if tuple(joined.shape) == tuple(tensor.shape):
                        new[key] = joined.clone()
                        used.update(names)
                        report[tag].append(key)
                        done = True
                    else:
                        report["mismatch"].append((key, tuple(joined.shape), tuple(tensor.shape)))
                        new[key] = tensor.detach().clone()
                        done = True
                break
        if not done:
            new[key] = tensor.detach().clone()
            report["fresh"].append(key)
    report["dropped"] = [k for k in v5_state if k not in used]
    if report["mismatch"] and not allow_shape_mismatch:
        raise ValueError(f"{len(report['mismatch'])} tensor(s) have the same name but a different shape (first: {report['mismatch'][0]}); "
                         "pass allow_shape_mismatch=True to initialise them fresh")
    report["counts"] = {k: len(v) for k, v in report.items() if isinstance(v, list)}
    return new, report


def load_v5_into_v6(v6_model: torch.nn.Module, v5_state: dict, allow_shape_mismatch: bool = False) -> dict:
    state, report = migrate_v5_state_dict(v5_state, v6_model, allow_shape_mismatch)
    v6_model.load_state_dict(state, strict=True)
    return report


def migrate_bundle(v5_bundle: dict, v6_options: dict | None = None, allow_shape_mismatch: bool = False) -> tuple[dict, dict]:
    """v5 checkpoint bundle -> v6 bundle (same schema) plus the migration report. Equivalence options by default."""
    from ..factory import build_model
    cfg6 = v6_config_from_v5(OSNNConfig.from_dict(v5_bundle["config"]), v6_options)
    model = build_model(cfg6)
    report = load_v5_into_v6(model, v5_bundle["state_dict"], allow_shape_mismatch)
    bundle = {k: v for k, v in v5_bundle.items() if k not in ("config", "state_dict", "metadata")}
    bundle.update(config=cfg6.to_dict(), state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                  metadata={**v5_bundle.get("metadata", {}), "architecture_version": 6, "migrated_from": 5, "migration_counts": report["counts"],
                            "parameter_count": model.parameter_count()})
    return bundle, report
