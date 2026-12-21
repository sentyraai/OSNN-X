"""v5 full-model integration: forward/backward through every branch, conflict->decision, missing modalities."""
import pytest
import torch

from tests.v5_helpers import full_inputs, tiny_config, tiny_model


def _all_output_loss(out):
    total = 0.0
    for key, value in out.items():
        if torch.is_tensor(value) and value.is_floating_point() and value.requires_grad:
            total = total + value.float().square().mean()
    return total


def test_full_multimodal_forward_backward_reaches_every_parameter():
    model = tiny_model().train()
    inputs = full_inputs()
    out = model(**inputs)
    assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v) and v.is_floating_point())
    metadata = {k: torch.randint(0, 2, inputs["token_ids"].shape) for k in
                ("token_type_ids", "segment_ids", "source_ids", "language_ids", "trust_ids", "provenance_ids")}
    out = model(**inputs, **metadata)
    # second pass with absent modalities so the learned 'missing' stand-ins are exercised too
    partial = {k: v for k, v in inputs.items() if k in ("token_ids", "attention_mask", "raw_images", "agent_events",
                                                        "event_mask", "modality_features")}
    out2 = model(**partial, image_present=torch.tensor([True, False]))
    total = _all_output_loss(out) + _all_output_loss(out2) + out["expert_balance_loss"] + out["router_z_loss"]
    total.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or p.grad.abs().sum() == 0]
    # second-hop path weights only learn where a 2-hop path of that edge class exists in the batch
    dead = [n for n in dead if not (".causal.step." in n and n.endswith(".1.weight"))]
    # task/specialist MoE is conditionally sparse: with two samples at most 2 x top_k of the 5 task groups run
    dead = [n for n in dead if not n.startswith("doc_moe.")]
    assert not dead, dead
    # ... and with enough tokens every task group and specialist is trained
    wide = torch.randn(64, 1, 32)
    moe_out, aux = model.doc_moe(wide)
    (moe_out.sum() + aux.balance_loss + aux.z_loss).backward()
    idle = [n for n, p in model.doc_moe.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not idle, idle


def test_conflict_supervision_reaches_the_decision_and_review_pathways():
    model = tiny_model().eval()
    inputs = full_inputs(1)
    with torch.no_grad():
        base = model(**inputs)
        # force the conflict head to emit 'hidden instruction conflict' everywhere and check the decision moves
        model.conflict.outcome.bias.zero_()
        model.conflict.outcome.bias[4] = 8.0
        model.conflict.binary.bias.fill_(8.0)
        model.conflict.inject_gate.fill_(4.0)
        forced = model(**inputs)
    assert not torch.allclose(base["logits"], forced["logits"], atol=1e-5)
    assert not torch.allclose(base["document_embedding"], forced["document_embedding"], atol=1e-5)
    assert not torch.allclose(base["review_logits"], forced["review_logits"], atol=1e-5)
    # gradient path: a conflict-outcome loss and a classification loss both train the conflict module
    model.train()
    out = model(**inputs)
    out["logits"].sum().backward(retain_graph=True)
    assert model.conflict.inject.weight.grad.abs().sum() > 0
    model.zero_grad()
    out["conflict_outcome_logits"][out["conflict_mask"]].sum().backward()
    assert model.conflict.outcome.weight.grad.abs().sum() > 0
    assert out["conflict_outcome_logits"].shape[-1] == 5 and out["conflict_mask"].shape[-1] == 9


def test_conflict_supervision_changes_the_downstream_model_when_trained():
    """Tiny closed-loop check: train only on conflict-outcome labels, then verify the classifier moves."""
    model = tiny_model(modalities=["image", "extraction"]).train()
    inputs = {k: v for k, v in full_inputs(2).items() if k in
              ("token_ids", "attention_mask", "raw_images", "modality_features")}
    target = torch.tensor([[3] * 9, [0] * 9])
    before = model(**inputs)["logits"].detach()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(25):
        opt.zero_grad()
        out = model(**inputs)
        mask = out["conflict_mask"]
        loss = torch.nn.functional.cross_entropy(out["conflict_outcome_logits"][mask], target[mask])
        loss.backward()
        opt.step()
    after = model(**inputs)["logits"].detach()
    assert loss.item() < 1.4 and not torch.allclose(before, after, atol=1e-4)


def test_missing_modalities_are_explicit_and_never_nan():
    model = tiny_model().eval()
    inputs = full_inputs(2)
    text_only = {"token_ids": inputs["token_ids"], "attention_mask": inputs["attention_mask"]}
    with torch.no_grad():
        full = model(**inputs)
        bare = model(**text_only)
        partial = model(**{**text_only, "raw_images": inputs["raw_images"],
                           "image_present": torch.tensor([True, False])})
    for out in (full, bare, partial):
        assert torch.isfinite(out["logits"]).all()
    assert not any(bool(v.any()) for k, v in bare["modality_present"].items() if k != "text")
    assert bool(partial["modality_present"]["image"][0]) and not bool(partial["modality_present"]["image"][1])
    assert not torch.allclose(full["logits"], bare["logits"], atol=1e-5)    # modalities change the decision
    assert not bare["conflict_mask"].any()                                  # nothing to compare -> no conflicts


def test_modality_dropout_keeps_at_least_one_modality_and_is_train_only():
    model = tiny_model(modality_dropout=0.99).train()
    inputs = full_inputs(8)
    out = model(**inputs)
    present = torch.stack([v for v in out["modality_present"].values()], 0)
    assert present.any(0).all()                    # never drops everything
    assert int(present.sum()) < int(8 * 7)         # but does drop most modalities at p=0.99
    model.eval()
    out = model(**inputs)
    assert all(bool(v.all()) for k, v in out["modality_present"].items() if k in ("image", "audio", "video"))


def test_v5_rejects_a_second_tokenisation_and_bad_inputs():
    model = tiny_model().eval()
    ids = torch.randint(1, 500, (1, 50))
    with pytest.raises(ValueError, match="never mixes two tokenizations"):
        model(ids, pretrained_input_ids=ids)
    with pytest.raises(ValueError, match="agent_events"):
        model(ids, agent_events=torch.randn(1, 4, 7))
    with pytest.raises(ValueError, match="modality_features"):
        model(ids, modality_features=torch.randn(1, 2, 7))
    with pytest.raises(ValueError, match="images"):
        model(ids, raw_images=torch.randn(1, 1, 16, 16))


def test_agent_unification_modes_and_routing_report():
    inputs = full_inputs(2)
    outs = {}
    for mode in ("directed_only", "directed_main_legacy_aux", "residual_cross_branch"):
        model = tiny_model(agent_mode=mode).eval()
        with torch.no_grad():
            outs[mode] = model(**inputs)
        assert torch.isfinite(outs[mode]["logits"]).all()
        assert hasattr(model, "legacy_agent") == (mode != "directed_only")
    model = tiny_model().train()
    for _ in range(3):
        model(**inputs)
    report = model.routing_report()["moe"]
    assert {r["name"] for r in report} == {"chunk", "modality", "task_specialist"}
    assert all(r["steps"] == 3 for r in report)


def test_profiles_can_disable_components_without_breaking_the_model():
    lean = tiny_model(modalities=["agent"], moe_levels=["chunk"], heads=["hierarchical", "severity"],
                      agent_mode="directed_only").eval()
    out = lean(**{k: v for k, v in full_inputs(2).items() if k in
                  ("token_ids", "attention_mask", "agent_events", "event_mask", "agent_edge_index",
                   "agent_edge_types", "agent_edge_mask", "agent_timestamps", "agent_timestamp_mask")})
    assert torch.isfinite(out["logits"]).all() and "family_logits" not in out and lean.doc_moe is None
    full = tiny_model()
    assert lean.parameter_count() < full.parameter_count()
