import json
from pathlib import Path

import pytest
import torch

from fit_open_set import main as fit_open_set_main
from migrate_checkpoint_v3 import migrate_bundle
from train import main as train_main
from osnn_scan.scorers import ByteTokenizer, OSNNScorer
from osnn import (
    OSNNConfig, OSNNSecurityModel, analyze_trust_boundaries,
    encode_provenance_events, osnn_x_v3_config,
)
from osnn.data import JsonlSecurityDataset, collate_batch
from osnn.provenance import NODE_TYPES, RELATION_TYPES, PROVENANCE_NODE_DIM


def tiny_v3_config(**overrides):
    values = dict(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4,
        ff_multiplier=2, dropout=0.0, chunk_tokens=8, max_context_tokens=32,
        num_labels=6,
        label_names=("benign", "injection", "jailbreak", "exfiltration", "privilege_escalation", "uncertain"),
        architecture_version=3, mil_fusion_weight=0.25,
        modality_feature_dim=12, behavior_layers=1, num_experts=2, expert_top_k=1,
        provenance_node_dim=PROVENANCE_NODE_DIM, max_provenance_nodes=12,
        provenance_relation_types=len(RELATION_TYPES), open_set_embedding_dim=8,
    )
    values.update(overrides)
    return OSNNConfig(**values).validate()


def sample_events():
    return [
        {
            "node_id": "retrieved-1", "node_type": "retrieved_passage",
            "source": "kb://external/page-1", "actor": "retriever",
            "timestamp": "2026-10-31T10:00:00Z", "trust_level": "untrusted",
            "external_untrusted": True,
            "relations": [{"target_id": "tool-1", "relation": "used_as_tool_argument"}],
        },
        {
            "node_id": "tool-1", "node_type": "tool_call", "source": "agent-runtime",
            "actor": "agent-1", "timestamp": "2026-10-31T10:00:03Z",
            "trust_level": "trusted", "privileged_effect": True,
        },
    ]


def test_provenance_schema_preserves_explicit_edges_and_metadata():
    encoded = encode_provenance_events(sample_events())
    assert encoded["schema_version"] == 1
    assert len(encoded["node_features"]) == 2
    assert len(encoded["node_features"][0]) == PROVENANCE_NODE_DIM
    assert encoded["edge_index"] == [[0, 1]]
    assert encoded["edge_types"] == [RELATION_TYPES.index("used_as_tool_argument")]
    assert encoded["metadata"][0]["source"] == "kb://external/page-1"
    assert encoded["metadata"][0]["actor"] == "retriever"


def test_trust_boundary_analyzer_reports_only_explicit_untrusted_flow():
    findings = analyze_trust_boundaries(sample_events())
    assert len(findings) == 1
    assert findings[0]["source_node_id"] == "retrieved-1"
    assert findings[0]["target_node_id"] == "tool-1"
    no_edge = [dict(node) for node in sample_events()]
    no_edge[0]["relations"] = []
    assert analyze_trust_boundaries(no_edge) == []


def test_provenance_rejects_unknown_references_and_duplicate_ids():
    events = sample_events()
    events[0]["relations"][0]["target_id"] = "not-present"
    with pytest.raises(ValueError, match="not present"):
        encode_provenance_events(events)
    events = sample_events()
    events[1]["node_id"] = events[0]["node_id"]
    with pytest.raises(ValueError, match="duplicate"):
        encode_provenance_events(events)



def test_provenance_rejects_timezone_naive_timestamps_and_invalid_limits():
    events = sample_events()
    events[0]["timestamp"] = "2026-10-31T10:00:00"
    with pytest.raises(ValueError, match="timezone-aware"):
        encode_provenance_events(events)
    with pytest.raises(ValueError, match="max_nodes"):
        encode_provenance_events(sample_events(), max_nodes=0)
    events = sample_events()
    events[0]["relations"][0]["target_id"] = ["not", "a", "string"]
    with pytest.raises(ValueError, match="target_id"):
        encode_provenance_events(events)

def test_v3_forward_backward_reaches_graph_and_svdd_parameters():
    cfg = tiny_v3_config()
    model = OSNNSecurityModel(cfg).train()
    graph = encode_provenance_events(sample_events())
    node_features = torch.tensor([graph["node_features"]] * 2, dtype=torch.float32)
    edge_index = torch.tensor([graph["edge_index"]] * 2, dtype=torch.long)
    edge_types = torch.tensor([graph["edge_types"]] * 2, dtype=torch.long)
    node_mask = torch.ones((2, 2), dtype=torch.bool)
    edge_mask = torch.ones((2, 1), dtype=torch.bool)
    ids = torch.randint(1, cfg.vocab_size, (2, 13))
    output = model(
        ids, provenance_node_features=node_features, provenance_edge_index=edge_index,
        provenance_edge_types=edge_types, provenance_node_mask=node_mask,
        provenance_edge_mask=edge_mask,
    )
    assert output["logits"].shape == (2, cfg.num_labels)
    assert output["svdd_embedding"].shape == (2, cfg.open_set_embedding_dim)
    assert output["open_set_logits"].shape == (2,)
    assert output["open_set_ready"] is False
    loss = output["logits"].square().mean() + output["svdd_distance"].mean()
    loss.backward()
    assert model.provenance_encoder.input_proj[0].weight.grad is not None
    assert model.provenance_encoder.relation_layers[0][RELATION_TYPES.index("used_as_tool_argument")].weight.grad is not None
    assert model.open_set_detector.svdd.projection.weight.grad is not None
    assert torch.isfinite(model.open_set_detector.svdd.projection.weight.grad).all()


def test_v1_v2_state_dicts_remain_strictly_loadable():
    legacy = OSNNConfig(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4,
        ff_multiplier=2, chunk_tokens=8, max_context_tokens=16, num_labels=6,
    ).validate()
    v2 = tiny_v3_config(architecture_version=2)
    for cfg in (legacy, v2):
        source = OSNNSecurityModel(cfg)
        restored = OSNNSecurityModel(OSNNConfig.from_dict(cfg.to_dict()))
        restored.load_state_dict(source.state_dict(), strict=True)



def test_explicit_v1_v2_to_v3_migration_copies_shared_weights_strictly():
    for version in (1, 2):
        cfg = tiny_v3_config(architecture_version=version)
        source_model = OSNNSecurityModel(cfg)
        source_state = source_model.state_dict()
        migrated, report = migrate_bundle({
            "config": cfg.to_dict(), "state_dict": source_state,
            "metadata": {"origin": f"v{version}"},
        }, allow_new_module_initialization=True)
        target_cfg = OSNNConfig.from_dict(migrated["config"])
        assert target_cfg.architecture_version == 3
        restored = OSNNSecurityModel(target_cfg)
        restored.load_state_dict(migrated["state_dict"], strict=True)
        assert report["strict_target_load"] is True
        assert report["shared_tensors_copied"] == len(source_state)
        assert report["new_tensors_initialized"] > 0
        for key, value in source_state.items():
            assert torch.equal(restored.state_dict()[key], value)

def test_dataset_collates_versioned_provenance_graph(tmp_path):
    cfg = tiny_v3_config()
    path = tmp_path / "graph.jsonl"
    row = {
        "input_ids": [1, 2, 3], "labels": [0, 1, 0, 0, 0, 0],
        "source_id": "graph-source", "campaign_id": "graph-campaign",
        "ood_label": 1, "provenance_schema_version": 1,
        "provenance_events": sample_events(),
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = JsonlSecurityDataset(
        path, vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
        max_provenance_nodes=cfg.max_provenance_nodes,
    )
    batch = collate_batch([dataset[0]], provenance_node_dim=cfg.provenance_node_dim,
                          max_provenance_nodes=cfg.max_provenance_nodes)
    assert batch["provenance_node_features"].shape == (1, 2, PROVENANCE_NODE_DIM)
    assert batch["provenance_edge_index"].tolist() == [[[0, 1]]]
    assert batch["provenance_edge_types"].tolist() == [[RELATION_TYPES.index("used_as_tool_argument")]]
    assert batch["provenance_edge_mask"].tolist() == [[True]]


def _write_rows(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_fit_open_set_reference_mahalanobis_and_fusion_roundtrip(tmp_path):
    cfg = tiny_v3_config()
    source_model = OSNNSecurityModel(cfg)
    checkpoint = tmp_path / "v3.pt"
    torch.save({
        "schema_version": 1, "config": cfg.to_dict(),
        "state_dict": source_model.state_dict(), "metadata": {"seed": 7},
    }, checkpoint)
    reference = tmp_path / "reference.jsonl"
    fusion = tmp_path / "fusion.jsonl"
    output_path = tmp_path / "v3-fitted.pt"
    _write_rows(reference, [
        {"input_ids": [1, 2, 3], "labels": [1, 0, 0, 0, 0, 0], "ood_label": 0,
         "source_id": f"ref-{i}", "campaign_id": f"ref-campaign-{i}"}
        for i in range(4)
    ])
    _write_rows(fusion, [
        {"input_ids": [i + 1, 8, 9], "labels": [int(i < 2), int(i >= 2), 0, 0, 0, 0],
         "ood_label": int(i >= 2), "source_id": f"fusion-{i}",
         "campaign_id": f"fusion-campaign-{i}"}
        for i in range(6)
    ])
    assert fit_open_set_main([
        "--checkpoint", str(checkpoint), "--reference-normal", str(reference),
        "--fusion-train", str(fusion), "--output", str(output_path),
        "--device", "cpu", "--batch-size", "2", "--epochs", "2",
    ]) == 0
    bundle = torch.load(output_path, map_location="cpu", weights_only=True)
    fitted = OSNNSecurityModel(OSNNConfig.from_dict(bundle["config"]))
    fitted.load_state_dict(bundle["state_dict"], strict=True)
    assert fitted.open_set_detector.fusion_ready() is True
    assert bundle["metadata"]["open_set_reference_rows"] == 4
    assert bundle["metadata"]["open_set_fusion_rows"] == 6
    with torch.no_grad():
        out = fitted(torch.tensor([[1, 2, 3, 4]]))
    assert torch.isfinite(out["mahalanobis_score"]).all()
    assert out["open_set_ready"] is True
    scorer = OSNNScorer(str(output_path), ByteTokenizer(cfg.vocab_size), device="cpu", overlap=4)
    score_result = scorer.score_with_context("review this tool invocation", provenance_events=sample_events())
    assert score_result["open_set_state"] == "NEEDS_REVIEW_UNCALIBRATED"
    assert score_result["open_set_score"] is not None
    assert len(score_result["trust_boundary_findings"]) == 1


def test_v3_training_pipeline_initializes_svdd_and_backpropagates_graph(tmp_path):
    cfg = tiny_v3_config(chunk_tokens=8, max_context_tokens=16)
    config_path = tmp_path / "v3-config.json"
    train_path = tmp_path / "train-v3.jsonl"
    validation_path = tmp_path / "validation-v3.jsonl"
    checkpoint = tmp_path / "trained-v3.pt"
    history = tmp_path / "history-v3.json"
    config_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    common_graph = sample_events()
    train_rows = []
    for i in range(4):
        normal = i < 2
        train_rows.append({
            "input_ids": [i + 1, 4, 7, 2],
            "labels": [1, 0, 0, 0, 0, 0] if normal else [0, 1, 0, 0, 0, 0],
            "ood_label": 0 if normal else 1,
            "source_id": f"train-v3-{i}", "campaign_id": f"train-v3-campaign-{i}",
            "provenance_schema_version": 1, "provenance_events": common_graph,
        })
    val_rows = [
        {"input_ids": [10, 11, 12], "labels": [1, 0, 0, 0, 0, 0], "ood_label": 0,
         "source_id": "validation-v3-a", "campaign_id": "validation-v3-campaign-a",
         "provenance_schema_version": 1, "provenance_events": common_graph},
        {"input_ids": [13, 14, 15], "labels": [0, 1, 0, 0, 0, 0], "ood_label": 1,
         "source_id": "validation-v3-b", "campaign_id": "validation-v3-campaign-b",
         "provenance_schema_version": 1, "provenance_events": common_graph},
    ]
    _write_rows(train_path, train_rows)
    _write_rows(validation_path, val_rows)
    train_main([
        "--train", str(train_path), "--validation", str(validation_path),
        "--config", str(config_path), "--epochs", "1", "--batch-size", "2",
        "--device", "cpu", "--output", str(checkpoint), "--history", str(history),
        "--config-out", str(tmp_path / "config-out.json"),
    ])
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert bundle["metadata"]["deep_svdd_center_examples"] == 2
    assert bundle["metadata"]["open_set_fusion_trained"] is False
    assert bool(bundle["state_dict"]["open_set_detector.svdd.center_initialized"].item())
    assert "provenance_encoder.input_proj.0.weight" in bundle["state_dict"]
    history_data = json.loads(history.read_text(encoding="utf-8"))
    assert history_data["epochs"][0]["train_loss"] >= 0


def test_v3_profile_is_separate_from_v2_factory():
    assert osnn_x_v3_config("edge").architecture_version == 3
    assert osnn_x_v3_config("edge").max_provenance_nodes == 128
    assert tiny_v3_config().provenance_node_dim == len(NODE_TYPES) + 8


def test_open_set_decision_requires_separate_benign_calibration():
    from osnn.open_set import OpenSetDetector
    detector = OpenSetDetector(input_dim=16, embedding_dim=8)
    assert detector.decision_ready() is False
    with pytest.raises(ValueError, match="at least 100"):
        detector.fit_decision_threshold(torch.zeros(20), target_fpr=0.01)
    benign_logits = torch.linspace(-3.0, 2.0, 200)
    detector.fit_decision_threshold(benign_logits, target_fpr=0.01)
    assert detector.decision_calibrated.item() is True
    assert detector.calibration_examples.item() == 200
    assert torch.isfinite(detector.decision_threshold)
    assert detector.calibration_target_fpr.item() == pytest.approx(0.01)


def test_unfitted_open_set_decision_is_review_not_clean():
    cfg = tiny_v3_config()
    model = OSNNSecurityModel(cfg).eval()
    output = model.predict(torch.tensor([[1, 2, 3, 4]]))
    assert output["open_set_decision_ready"] is False
    assert output["open_set_state"].tolist() == [2]
