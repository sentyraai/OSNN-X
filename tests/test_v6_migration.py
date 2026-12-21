"""Explicit v5 -> v6 migration: exact equivalence of the re-implemented layers, refusal of silent mismatches, bundle round trip."""
import copy

import pytest
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.v6.migration import equivalence_options, load_v5_into_v6, migrate_bundle, migrate_v5_state_dict, v6_config_from_v5
from v5_helpers import full_inputs, tiny_config as tiny_v5

ALL_HEADS = ["hierarchical", "severity", "family", "unknown", "localization", "evidence", "conflict", "agent_risk", "provenance_risk", "open_set", "contrastive"]


def _pair(kinds, seed=0):
    torch.manual_seed(seed)
    cfg5 = tiny_v5(global_layers=kinds, moe_levels=["chunk", "specialist", "output"], heads=ALL_HEADS)
    m5, m6 = build_model(cfg5).eval(), build_model(v6_config_from_v5(cfg5)).eval()
    return cfg5, m5, m6, load_v5_into_v6(m6, m5.state_dict())


@pytest.mark.parametrize("kinds", [["local_global", "evidence", "latent", "hier"], ["window", "full", "evidence", "latent"]])
def test_migrated_v6_reproduces_v5_outputs_component_for_component(kinds):
    _, m5, m6, report = _pair(kinds)
    inp = full_inputs(B=2, text_len=150)
    with torch.no_grad():
        o5, o6 = m5(**inp), m6(**inp)
    compared = 0
    for key, v5 in o5.items():
        if torch.is_tensor(v5) and v5.dtype.is_floating_point and key in o6 and torch.is_tensor(o6[key]) and o6[key].shape == v5.shape:
            assert torch.allclose(v5, o6[key], atol=5e-5), (key, float((v5 - o6[key]).abs().max()))
            compared += 1
    assert compared >= 35 and report["counts"]["mismatch"] == 0 and report["counts"]["fused_qkv"] >= 2 and report["counts"]["fused_glu"] >= 2


def test_new_v6_components_are_reported_fresh_and_nothing_v5_is_dropped():
    report = _pair(["local_global", "evidence", "latent", "hier"])[3]
    assert report["dropped"] == []
    assert {k.split(".")[0] for k in report["fresh"]} <= {"svdd6", "mahal6", "shift", "combiner", "verdict_thresholds", "global_encoder", "local_encoder", "conflict", "embeddings", "heads"}
    assert not any(k.startswith(("vision.", "audio.", "video.", "agent_graph.", "prov_graph.", "fusion.")) for k in report["fresh"])


def test_shape_mismatch_is_refused_unless_explicitly_allowed():
    _, m5, m6, _ = _pair(["local_global", "evidence", "latent", "hier"])
    state = dict(m5.state_dict())
    key = next(k for k, v in state.items() if k.startswith("chunk_classifier") and v.ndim == 2)
    state[key] = torch.zeros(state[key].shape[0] + 1, state[key].shape[1])
    with pytest.raises(ValueError, match="different shape"):
        migrate_v5_state_dict(state, m6)
    new, report = migrate_v5_state_dict(state, m6, allow_shape_mismatch=True)
    assert report["mismatch"] and torch.equal(new[key], m6.state_dict()[key])


def test_bundle_conversion_round_trips_strictly():
    cfg5, m5, _, _ = _pair(["local_global", "evidence", "latent", "hier"])
    bundle6, _ = migrate_bundle({"schema_version": 1, "config": cfg5.to_dict(), "state_dict": {k: v.clone() for k, v in m5.state_dict().items()}, "metadata": {"architecture_version": 5},
                                 "label_names": list(cfg5.label_names)})
    assert bundle6["config"]["architecture_version"] == 6 and bundle6["metadata"]["migrated_from"] == 5
    clone = build_model(OSNNConfig.from_dict(copy.deepcopy(bundle6["config"]))).eval()
    clone.load_state_dict(bundle6["state_dict"], strict=True)
    inp = full_inputs(B=2, text_len=150)
    with torch.no_grad():
        assert torch.allclose(m5(**inp)["logits"], clone(**inp)["logits"], atol=5e-5)


def test_equivalence_options_select_v5_implementations_only():
    opts = equivalence_options(None)
    assert opts["hierarchy"] == "fixed" and opts["moe_impl"] == "v5" and opts["fusion_interaction"] == "v5" and opts["flag_bits"] == 0
    with pytest.raises(ValueError, match="expected a v5 config"):
        v6_config_from_v5(OSNNConfig.from_dict({**tiny_v5().to_dict(), "architecture_version": 4, "v5": None}))
