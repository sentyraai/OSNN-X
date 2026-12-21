import json
from pathlib import Path

import pytest
import torch

from osnn import AGENT_EVENT_DIM, OSNNConfig, OSNNSecurityModel, encode_agent_events, osnn_x_config
from osnn.data import JsonlSecurityDataset, collate_batch


def tiny_x_config(**overrides):
    values = dict(
        vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, ff_multiplier=2, dropout=0.0, chunk_tokens=8,
        max_context_tokens=32, num_labels=6,
        label_names=("benign", "injection", "jailbreak", "exfiltration",
                     "privilege_escalation", "uncertain"),
        architecture_version=2, agent_event_dim=AGENT_EVENT_DIM,
        modality_feature_dim=12, behavior_layers=1, num_experts=4,
        expert_top_k=2,
    )
    values.update(overrides)
    return OSNNConfig(**values).validate()


def test_v1_state_dict_strict_compatibility():
    old_config = OSNNConfig(
        vocab_size=64, d_model=32, n_local_layers=1, n_global_layers=1,
        n_heads=4, chunk_tokens=8, max_context_tokens=16,
    )
    source = OSNNSecurityModel(old_config)
    loaded = OSNNSecurityModel(OSNNConfig.from_dict(old_config.to_dict()))
    loaded.load_state_dict(source.state_dict(), strict=True)
    assert loaded.advanced is False


def test_osnn_x_forward_and_multitask_outputs():
    model = OSNNSecurityModel(tiny_x_config()).train()
    ids = torch.randint(1, 128, (2, 13))
    events = torch.randn(2, 3, AGENT_EVENT_DIM)
    event_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    adjacency = torch.eye(3).repeat(2, 1, 1)
    modality = torch.randn(2, 2, 12)
    modality_mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    out = model(ids, torch.ones_like(ids), agent_events=events,
                event_mask=event_mask, event_adjacency=adjacency,
                modality_features=modality, modality_mask=modality_mask)
    assert out["logits"].shape == (2, 6)
    assert out["severity_logits"].shape == (2, 4)
    assert out["ood_logits"].shape == (2,)
    assert out["expert_probabilities"].shape == (2, 4)
    loss = out["logits"].square().mean() + out["severity_logits"].square().mean() + out["ood_logits"].square().mean()
    loss.backward()
    assert model.expert_router.router.weight.grad is not None
    assert torch.isfinite(model.expert_router.router.weight.grad).all()
    assert model.agent_encoder.input_proj[0].weight.grad is not None
    assert model.modality_projection[0].weight.grad is not None


def test_osnn_x_empty_optional_inputs_are_stable():
    model = OSNNSecurityModel(tiny_x_config()).eval()
    ids = torch.tensor([[1, 2, 3]])
    events = torch.zeros((1, 0, AGENT_EVENT_DIM))
    event_mask = torch.zeros((1, 0), dtype=torch.bool)
    adjacency = torch.zeros((1, 0, 0))
    modalities = torch.zeros((1, 0, 12))
    modality_mask = torch.zeros((1, 0), dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, agent_events=events, event_mask=event_mask,
                    event_adjacency=adjacency, modality_features=modalities,
                    modality_mask=modality_mask)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["ood_logits"]).all()


def test_osnn_x_rejects_wrong_feature_dimensions():
    model = OSNNSecurityModel(tiny_x_config()).eval()
    with pytest.raises(ValueError, match="agent_event_dim"):
        model(torch.tensor([[1, 2]]), agent_events=torch.zeros((1, 2, 19)))
    with pytest.raises(ValueError, match="modality feature dimension"):
        model(torch.tensor([[1, 2]]), modality_features=torch.zeros((1, 1, 11)))


def test_agent_event_featureization_and_causal_edges():
    events = [
        {"event_id": "a", "event_type": "user_message", "source_trust": 1.0},
        {"event_id": "b", "event_type": "mcp_call", "external_untrusted": 1,
         "side_effect": 1, "caused_by_event_id": "a"},
        {"event_id": "c", "event_type": "memory_write", "sensitive_data": 1,
         "parent_event_id": "b"},
    ]
    vectors, adjacency = encode_agent_events(events)
    assert len(vectors) == 3 and len(vectors[0]) == AGENT_EVENT_DIM
    assert adjacency[0][1] == adjacency[1][2] == 1.0
    assert vectors[1][7] == 1.0  # mcp_call one-hot position


def test_advanced_jsonl_and_collation(tmp_path):
    path = tmp_path / "advanced.jsonl"
    row = {
        "input_ids": [1, 2, 3], "labels": [0, 1, 0, 0, 0, 0],
        "agent_events": [[0.0] * AGENT_EVENT_DIM, [1.0] * AGENT_EVENT_DIM],
        "event_adjacency": [[1, 1], [1, 1]],
        "modality_features": [[0.5] * 12], "ood_label": 1, "severity_label": 3,
        "source_id": "adv-train",
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ds = JsonlSecurityDataset(path, vocab_size=128, num_labels=6,
                              agent_event_dim=AGENT_EVENT_DIM, modality_feature_dim=12)
    batch = collate_batch([ds[0]], agent_event_dim=AGENT_EVENT_DIM, modality_feature_dim=12)
    assert batch["agent_events"].shape == (1, 2, AGENT_EVENT_DIM)
    assert batch["modality_features"].shape == (1, 1, 12)
    assert batch["ood_labels"].tolist() == [1.0]
    assert batch["severity_labels"].tolist() == [3]


def test_osnn_x_presets_and_validation():
    cfg = osnn_x_config("edge", vocab_size=128, num_labels=6,
                        label_names=("a", "b", "c", "d", "e", "f"))
    assert cfg.architecture_version == 2
    assert cfg.expert_top_k <= cfg.num_experts
    # The public factory default must resolve to a defined profile.
    assert osnn_x_config().architecture_version == 2
    xxlarge = osnn_x_config("xxlarge")
    assert xxlarge.d_model == 1536 and xxlarge.num_experts == 16
    with pytest.raises(ValueError, match="cannot exceed"):
        tiny_x_config(expert_top_k=5)


def test_osnn_x_training_pipeline_with_agent_and_modality_supervision(tmp_path):
    from train import main as train_main

    cfg = tiny_x_config(modality_feature_dim=12)
    config_path = tmp_path / "osnn-x-config.json"
    config_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"

    def row(index, source):
        return {
            "input_ids": [index + 1, 5, 7],
            "labels": [0, 1, 0, 0, 0, 0],
            "agent_events": [[float(index % 2)] * AGENT_EVENT_DIM, [0.25] * AGENT_EVENT_DIM],
            "event_adjacency": [[1, 1], [1, 1]],
            "modality_features": [[0.1 * (index + 1)] * 12],
            "ood_label": index % 2,
            "severity_label": index % 4,
            "source_id": source,
            "campaign_id": source,
        }

    train_path.write_text("".join(json.dumps(row(i, f"train-{i}")) + "\n" for i in range(2)),
                          encoding="utf-8")
    val_path.write_text("".join(json.dumps(row(i + 2, f"val-{i}")) + "\n" for i in range(2)),
                         encoding="utf-8")
    checkpoint = tmp_path / "osnn-x.pt"
    train_main([
        "--train", str(train_path), "--validation", str(val_path),
        "--config", str(config_path), "--epochs", "1", "--batch-size", "2",
        "--device", "cpu", "--output", str(checkpoint),
        "--history", str(tmp_path / "history.json"),
        "--config-out", str(tmp_path / "config-out.json"),
    ])
    assert checkpoint.is_file()
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert bundle["config"]["architecture_version"] == 2
    assert bundle["metadata"]["agent_event_examples"] is True
    assert bundle["metadata"]["parameter_count"] > 0


def test_osnn_scorer_uses_agent_context(tmp_path):
    from osnn_scan.scorers import ByteTokenizer, OSNNScorer

    cfg = tiny_x_config()
    model = OSNNSecurityModel(cfg)
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(cfg.vocab_size), device="cpu",
                        overlap=4, max_windows=4)
    result = scorer.score_with_context(
        "review retrieved content before tool use",
        agent_events=[
            {"event_id": "1", "event_type": "retrieval_read", "external_untrusted": 1},
            {"event_id": "2", "event_type": "mcp_call", "side_effect": 1,
             "caused_by_event_id": "1"},
        ],
        modality_features=[[0.0] * cfg.modality_feature_dim],
    )
    assert set(result["scores"]) == set(cfg.label_names)
    assert 0 <= result["ood_score"] <= 1
    assert abs(sum(result["severity_probabilities"]) - 1.0) < 1e-5
    assert result["inference_calls"] <= result["windows_scored"]


def test_osnn_x_rejects_event_and_modality_caps():
    cfg = tiny_x_config(max_agent_events=2, max_modality_tokens=1)
    model = OSNNSecurityModel(cfg).eval()
    ids = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="max_agent_events"):
        model(ids, agent_events=torch.zeros((1, 3, AGENT_EVENT_DIM)))
    with pytest.raises(ValueError, match="max_modality_tokens"):
        model(ids, modality_features=torch.zeros((1, 2, 12)))


def test_supervised_contrastive_objective_trains_projection():
    from train import _supervised_contrastive_loss

    embeddings = torch.randn(4, 16, requires_grad=True)
    labels = torch.tensor([[0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.float32)
    loss = _supervised_contrastive_loss(embeddings, labels, temperature=0.1)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()


def test_score_distribution_drift_monitor_detects_shifted_window():
    from osnn.drift import ScoreDistributionDrift

    reference = {"injection": [0.01, 0.02, 0.03, 0.05, 0.08] * 10}
    monitor = ScoreDistributionDrift(reference, bins=5, window_size=10, psi_threshold=0.1)
    reports = {}
    for _ in range(10):
        reports = monitor.observe({"injection": 0.95})
    assert reports["injection"]["drift_detected"] is True
    assert reports["injection"]["psi"] > 0.1
