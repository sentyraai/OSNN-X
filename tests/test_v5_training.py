"""v5 training support: optimizer groups, schedule, EMA, label-gated losses, diagnostics."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import _combined_loss  # noqa: E402  (the v4 loss is reused, not copied)

from osnn.v5.training import (LRConfig, LossWeights, ParameterEMA, TrainingDiagnostics, build_param_groups,
                              classify_parameter, compute_v5_loss, evidence_targets, set_backbone_trainable,
                              warmup_cosine)
from tests.v5_helpers import full_inputs, tiny_config, tiny_model


def test_param_groups_cover_every_parameter_once_with_separate_rates():
    model = tiny_model()
    groups, report = build_param_groups(model, LRConfig(base_lr=1e-3, layer_decay=0.8))
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    kinds = {g["group"] for g in groups}
    assert {"text", "modality", "graph", "router", "expert", "head"} <= kinds
    lr_of = lambda kind: {round(g["lr"], 12) for g in groups if g["group"] == kind}
    assert lr_of("router") == {5e-4} and lr_of("expert") == {1e-3}
    text_lrs = sorted({g["lr"] for g in groups if g["group"] == "text"})
    assert len(text_lrs) > 1 and text_lrs[0] < text_lrs[-1]                       # layer-wise decay is active
    first = [g for g in groups if any(p is model.local_encoder.stack.layers[0].attn.q_proj.weight for p in g["params"])][0]
    last = [g for g in groups if any(p is model.local_encoder.stack.layers[-1].attn.q_proj.weight for p in g["params"])][0]
    assert first["lr"] < last["lr"]
    assert all(g["weight_decay"] == 0.0 for g in groups if g["group"] == "router")
    assert classify_parameter("doc_moe.experts.0.1.w_up.weight") == "expert"
    assert classify_parameter("chunk_moe.router.weight") == "router"
    assert classify_parameter("pretrained_backbone.encoder.x") == "backbone"
    torch.optim.AdamW(groups)                                                   # accepted by the optimizer


def test_schedule_ema_and_gradual_unfreezing():
    lrs = [warmup_cosine(s, 10, 100) for s in range(100)]
    assert lrs[0] < lrs[9] <= 1.0 and lrs[-1] < 0.1 and all(a >= b - 1e-9 for a, b in zip(lrs[10:], lrs[11:]))
    model = tiny_model()
    ema = ParameterEMA(model, 0.5)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    name = next(iter(before))
    assert not torch.allclose(ema.shadow[name], before[name]) and not torch.allclose(ema.shadow[name], before[name] + 1)
    ema.swap_in(model)
    assert torch.allclose(dict(model.named_parameters())[name], ema.shadow[name])
    ema.swap_out(model)
    assert torch.allclose(dict(model.named_parameters())[name], before[name] + 1)

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(4))
            self.projection = torch.nn.Linear(4, 4)
    holder = type("M", (), {})()
    holder.pretrained_backbone = Backbone()
    trainable = lambda last: set_backbone_trainable(holder, last)
    assert trainable(0) == 20 and trainable(2) == 2 * 20 + 20 and trainable(4) == 4 * 20 + 20


def _fake_batch(B, L):
    return {"labels": torch.zeros(B, L), "family_labels": torch.tensor([0, -1][:B]), "unknown_labels": torch.tensor([1.0, -1.0][:B]),
            "review_labels": torch.tensor([-1.0, 0.0][:B]), "agent_risk_labels": torch.tensor([1.0, 0.0][:B]),
            "provenance_risk_labels": torch.tensor([0.0, 1.0][:B]),
            "conflict_outcomes": torch.tensor([[3] * 9, [-1] * 9][:B]),
            "evidence_spans": torch.tensor([[[5, 20]], [[0, 0]]][:B]), "evidence_span_labels": torch.tensor([[[1.0, 0, 0]], [[0.0, 0, 0]]][:B]),
            "evidence_span_mask": torch.tensor([[True], [False]][:B]), "has_evidence_annotation": torch.tensor([True, False][:B]),
            "region_evidence_targets": torch.tensor([[0.0, 1.0, 0, 0], [0.0, 0, 0, 0]][:B]),
            "region_evidence_known": torch.tensor([True, False][:B])}


def test_v5_losses_are_label_gated_and_reach_the_heads_they_supervise():
    model = tiny_model().train()
    cfg = model.config
    inputs = full_inputs(2)
    out = model(**inputs)
    batch = _fake_batch(2, 3)
    targets = torch.tensor([[1.0, 0, 0], [0.0, 1.0, 0]])
    batch["labels"] = targets
    criterion = torch.nn.BCEWithLogitsLoss()
    groups = model.heads.hierarchical.groups
    total, comps = compute_v5_loss(out, targets, batch, cfg, _combined_loss, criterion, LossWeights(), groups,
                                   list(model.opts.scale_windows))
    for name in ("hier_group_loss", "family_loss", "unknown_loss", "review_loss", "agent_risk_loss", "provenance_risk_loss",
                 "conflict_outcome_loss", "chunk_localization_loss", "token_evidence_loss", "level_supervision_loss",
                 "region_evidence_loss", "router_z_loss", "label_loss"):
        assert name in comps and torch.isfinite(comps[name]), name
    total.backward()
    for n in ("heads.family.3.weight", "heads.unknown.3.weight", "conflict.outcome.weight", "chunk_classifier.weight",
              "evidence.score.weight", "level_heads.0.weight", "vision.region_score.weight", "heads.agent_risk.3.weight"):
        p = dict(model.named_parameters())[n]
        assert p.grad is not None and p.grad.abs().sum() > 0, n
    # without labels the optional terms disappear (nothing is invented)
    out2 = model(**inputs)
    bare = {"labels": targets}
    _, comps2 = compute_v5_loss(out2, targets, bare, cfg, _combined_loss, criterion, LossWeights(), groups, list(model.opts.scale_windows))
    assert not ({"family_loss", "unknown_loss", "conflict_outcome_loss", "chunk_localization_loss"} & set(comps2))


def test_evidence_targets_follow_absolute_positions_for_overlapping_chunks():
    model = tiny_model(chunk_stride=32, evidence_tokens=2).eval()
    ids = torch.randint(1, 500, (1, 130))
    out = model(ids)
    batch = {"evidence_spans": torch.tensor([[[70, 80]]]), "evidence_span_labels": torch.tensor([[[0.0, 1.0, 0.0]]]),
             "evidence_span_mask": torch.tensor([[True]]), "has_evidence_annotation": torch.tensor([True])}
    out["_scale_windows"] = list(model.opts.scale_windows)
    t = evidence_targets(batch, out)
    starts = out["chunk_offsets"][0].tolist()
    expected = [1.0 if (s < 80 and s + 64 > 70) else 0.0 for s in starts]
    assert t["chunk"][0, :, 1].tolist() == expected and t["chunk"][..., 0].sum() == 0
    covered = (out["token_index"] >= 70) & (out["token_index"] < 80) & out["token_valid"]
    assert torch.equal(t["token"].bool(), covered)


def test_diagnostics_detect_dead_vanishing_exploding_and_collapsed_components():
    model = tiny_model().train()
    diag = TrainingDiagnostics()
    diag.snapshot(model)
    out = model(**full_inputs(2))
    (out["logits"].sum() + out["expert_balance_loss"]).backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(-1e-3 * p.grad)
    report = diag.after_step(model)
    assert report["modules"]["local_encoder.stack.layers.0"]["grad_norm"] > 0
    assert report["modules"]["local_encoder.stack.layers.0"]["update_norm"] > 0
    assert "level_heads" in " ".join(report["flags"]["dead"]) or report["flags"]["dead"]   # heads absent from this loss
    assert report["flags"]["frozen_unintended"] == []
    model.local_encoder.stack.layers[1].attn.q_proj.weight.requires_grad = False
    assert any("layers.1.attn.q_proj" in n for n in diag.after_step(model)["flags"]["frozen_unintended"])
    # explicit corruption is flagged
    model.zero_grad()
    out = model(**full_inputs(2))
    out["logits"].sum().backward()
    model.local_encoder.stack.layers[0].ffn.w_up.weight.grad.mul_(1e9)
    assert any("local_encoder.stack.layers.0" in n for n in diag.after_step(model)["flags"]["exploding"])
    layer = diag.layer_report(model, full_inputs(2)["token_ids"])
    assert len(layer["layers"]) == 2 and all(math.isfinite(s["attention_entropy"]) for s in layer["layers"])
    assert {r["name"] for r in layer["routing"]} <= {"chunk", "modality", "task_specialist"}
    assert "expert_collapse" in layer["flags"]
