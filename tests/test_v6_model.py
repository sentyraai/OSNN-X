"""End-to-end v6 model: contract, validation, invariances, strict loading, verdict rules, refusal to ignore inputs, profiles."""
import copy
import json
from pathlib import Path

import pytest
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.v6.fusion import V6_PAIRS
from osnn.v6.uncertainty import AMBIGUOUS, INSUFFICIENT, SIGNALS, VERDICTS
from v6_helpers import full_inputs, tiny_config, tiny_model


def test_bare_architecture_6_is_still_rejected_and_v6_requires_explicit_options():
    with pytest.raises(ValueError, match="1, 2, 3, 4, or 5"):
        OSNNConfig(architecture_version=6, vocab_size=300, d_model=32, n_heads=4).validate()
    with pytest.raises(ValueError, match="only valid with architecture_version=6"):
        OSNNConfig(architecture_version=5, v5={}, v6={}, vocab_size=300, d_model=32, n_heads=4).validate()
    cfg = tiny_config()
    assert OSNNConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("bad", [dict(rope_variant="xx"), dict(local_attention="linear", local_pattern="sliding"), dict(min_depth=99, adaptive_depth=True), dict(hierarchy="bogus"),
                                 dict(ffn="reglu", global_layers=["local_global", "latent", "full", "full"]), dict(global_layers=["local_global", "bogus", "full", "full"]),
                                 dict(flag_bits=99), dict(exit_layers=[0])])
def test_invalid_v6_options_are_rejected(bad):
    with pytest.raises(ValueError):
        tiny_config(**bad)


def test_full_multimodal_forward_contract_and_numerical_sanity():
    out = tiny_model().eval()(**full_inputs())
    assert out["logits"].shape == (2, 3) and out["conflict_logits"].shape == (2, len(V6_PAIRS)) and out["conflict_outcome_logits"].shape[-1] == 6 and out["verdict_state"].shape == (2,)
    for key, value in out.items():
        if torch.is_tensor(value) and value.dtype.is_floating_point:
            assert torch.isfinite(value).all(), key
    assert out["verdict_calibrated"] is False and int(out["verdict_state"].max()) <= len(VERDICTS) - 1 and out["local_depth_used"].shape == out["chunk_mask"].shape


def test_every_trainable_parameter_receives_gradient_when_all_inputs_and_outputs_are_used():
    m = tiny_model().train()
    inp = full_inputs()
    B, S = inp["token_ids"].shape
    inp.update(flag_ids=torch.randint(1, 256, (B, S)), token_type_ids=torch.randint(0, 4, (B, S)), source_ids=torch.randint(0, 3, (B, S)), language_ids=torch.randint(0, 3, (B, S)),
               trust_ids=torch.randint(0, 3, (B, S)), provenance_ids=torch.randint(0, 3, (B, S)), segment_ids=(torch.arange(S) // 40).expand(B, S).contiguous(),
               boundary_hints=(torch.rand(B, S) < 0.1).long() * 2)
    out = m(**inp)
    loss = sum(v.sum() for v in out.values() if torch.is_tensor(v) and v.requires_grad and v.dtype.is_floating_point)
    (loss + sum(l.sum() for key in ("local_exit_logits", "local_halt_logits", "local_risk_logits") for l in out[key])).backward()
    by_design = ("experts.", ".shared.", "trust_head", "log_kappa", "fusion.missing", "causal.step")      # gated at initialisation by zero-initialised scales / unused stand-ins
    dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0) and not any(t in n for t in by_design)]
    assert dead == [], dead


def test_padding_invariance_and_absolute_offsets():
    m = tiny_model().eval()
    torch.manual_seed(1)
    ids = torch.randint(10, 400, (1, 150))
    padded, mask = torch.cat([ids, torch.zeros(1, 40, dtype=torch.long)], 1), torch.cat([torch.ones(1, 150), torch.zeros(1, 40)], 1).long()
    assert torch.allclose(m(ids)["logits"], m(padded, mask)["logits"], atol=1e-4)
    a, b = m(ids, position_offset=torch.tensor([0]))["logits"], m(ids, position_offset=torch.tensor([100_000]))["logits"]
    assert not torch.allclose(a, b, atol=1e-6) and torch.isfinite(b).all() and torch.equal(a, m(ids, position_offset=torch.tensor([0]))["logits"])


def test_state_dict_round_trip_is_strict_and_rebuilds_identical_outputs():
    m = tiny_model(seed=3).eval()
    clone = build_model(OSNNConfig.from_dict(copy.deepcopy(m.config.to_dict()))).eval()
    clone.load_state_dict(m.state_dict(), strict=True)
    inp = full_inputs()
    assert torch.allclose(m(**inp)["logits"], clone(**inp)["logits"], atol=1e-6)
    broken = dict(m.state_dict())
    broken.pop(next(iter(broken)))
    with pytest.raises(RuntimeError):
        clone.load_state_dict(broken, strict=True)


def test_refuses_to_silently_ignore_evidence_or_mixed_tokenizations():
    m = tiny_model(modalities=["image"], flag_bits=0, cross_document_memory=False)
    ids = torch.randint(10, 400, (1, 40))
    for kwargs, match in ((dict(flag_ids=torch.zeros(1, 40, dtype=torch.long)), "flag_ids"), (dict(memory_vectors=torch.zeros(1, 2, 32)), "memory_vectors"),
                          (dict(raw_audio=torch.zeros(1, 1600)), "audio"), (dict(pretrained_input_ids=ids), "never mixes"), (dict(required_modalities=["telepathy"]), "unknown required modality")):
        with pytest.raises(ValueError, match=match):
            m(ids, **kwargs)


def test_missing_required_modality_gives_insufficient_evidence_never_a_clean_verdict():
    m = tiny_model().eval()
    ids = torch.randint(10, 400, (2, 60))
    out = m(ids, required_modalities=["text", "image"])
    assert (out["verdict_state"] == INSUFFICIENT).all() and not out["evidence_complete"].any() and (out["evidence_incomplete_reasons"] & 2).all()
    ok = m(ids)
    assert ok["evidence_complete"].all() and (ok["verdict_state"] == AMBIGUOUS).all()          # uncalibrated policy: conservative, never benign
    empty = m(torch.randint(10, 400, (1, 20)), torch.zeros(1, 20, dtype=torch.long))
    assert int(empty["verdict_state"]) == INSUFFICIENT and int(empty["evidence_incomplete_reasons"]) & 1


def test_adaptive_depth_is_off_by_default_at_inference_and_opt_in_per_call():
    m = tiny_model().eval()
    ids = torch.randint(10, 400, (2, 100))
    assert (m(ids)["local_depth_used"] == m.config.n_local_layers).all()
    for e in m.local_encoder.stack.exits.values():
        torch.nn.init.constant_(e.halt.bias, 12.0)
    assert (m(ids, adaptive_depth=True)["local_depth_used"] <= m.config.n_local_layers).all()


def test_memory_vectors_are_used_only_when_supplied():
    m = tiny_model(cross_document_memory=True).eval()
    ids = torch.randint(10, 400, (1, 60))
    base, with_mem = m(ids), m(ids, memory_vectors=torch.randn(1, 3, 32))
    assert base["memory_used"] is False and with_mem["memory_used"] is True and not torch.allclose(base["logits"], with_mem["logits"], atol=1e-7)


def test_routing_report_and_parameter_count():
    m = tiny_model().train()
    m(torch.randint(10, 400, (2, 80)))
    assert m.routing_report()["moe"] and m.routing_report()["adaptive_depth"]["layers"] == 4 and m.parameter_count() == sum(p.numel() for p in m.parameters())


def test_attack_signal_excludes_the_benign_label_column():
    m = tiny_model().eval()
    out = m(torch.randint(10, 400, (2, 60)))
    col = SIGNALS.index("clf_attack")
    assert torch.allclose(out["detection_signals"][:, col], torch.logsumexp(out["logits"][:, 1:].float(), -1), atol=1e-5)
    out2 = tiny_model(benign_label_index=2).eval()(torch.randint(10, 400, (2, 60)))
    assert torch.allclose(out2["detection_signals"][:, col], torch.logsumexp(out2["logits"][:, [0, 1]].float(), -1), atol=1e-5)


def test_profile_files_round_trip_and_every_local_depth_candidate_constructs():
    from osnn.v6.profiles import PROFILES, v6_profile_config
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in PROFILES:
        assert OSNNConfig.from_dict(json.loads((root / f"osnn-x-v6-{name}.json").read_text())).to_dict() == v6_profile_config(name).to_dict()
    assert [v6_profile_config(n).n_local_layers for n in PROFILES] == [8, 12, 20, 32] and [v6_profile_config(n).n_global_layers for n in PROFILES] == [4, 6, 8, 10]
    for depth in (12, 16, 20, 24, 32):
        m = tiny_model(n_local=depth, adaptive_depth=True, exit_every=8, min_depth=8).eval()
        assert len(m.local_encoder.stack.layers) == depth and torch.isfinite(m(torch.randint(10, 400, (1, 70)))["logits"]).all()


def test_reglu_text_stack_builds_with_reused_v5_encoders_on_swiglu():
    m = tiny_model(ffn="reglu").eval()
    assert m.local_encoder.stack.layers[0].ffn.kind == "reglu" and torch.isfinite(m(**full_inputs())["logits"]).all()
