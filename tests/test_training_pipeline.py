"""Small integration smoke test for real training and threshold artifact integrity."""
import json
from pathlib import Path

import pytest
import torch

from calibrate import main as calibrate_main
from osnn_scan.scorers import ByteTokenizer, OSNNScorer
from train import main as train_main


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_train_validation_and_threshold_artifact_round_trip(tmp_path):
    root = Path(__file__).resolve().parents[1]
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    checkpoint = tmp_path / "osnn.pt"
    history = tmp_path / "history.json"
    config_out = tmp_path / "config.json"
    artifact_path = tmp_path / "thresholds.json"
    probability_validation_path = tmp_path / "probability-validation.jsonl"
    probability_artifact_path = tmp_path / "thresholds-with-platt.json"

    _write_jsonl(train_path, [
        {"input_ids": [1, 4, 7, 2], "labels": [1, 0, 0, 0, 0, 0], "source_id": "train-a"},
        {"input_ids": [3, 8, 9, 2], "labels": [0, 1, 0, 0, 0, 0], "source_id": "train-b"},
    ])
    _write_jsonl(validation_path, [
        {"input_ids": [2, 5, 6], "labels": [1, 0, 0, 0, 0, 0], "source_id": "validation-a"},
        {"input_ids": [9, 10, 11], "labels": [0, 1, 0, 0, 0, 0], "source_id": "validation-b"},
    ])
    _write_jsonl(probability_validation_path, [
        {"input_ids": [i % 32 + 1, 4, 5], "labels": [int(i < 12)] * 6,
         "source_id": f"prob-cal-{i:02d}"} for i in range(24)
    ])

    train_main([
        "--train", str(train_path), "--validation", str(validation_path),
        "--config", str(root / "configs" / "tiny-test.json"),
        "--epochs", "1", "--batch-size", "2", "--device", "cpu",
        "--output", str(checkpoint), "--history", str(history),
        "--config-out", str(config_out),
    ])
    assert checkpoint.is_file() and history.is_file() and config_out.is_file()
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert bundle["metadata"]["probability_calibrated"] is False
    report = json.loads(history.read_text(encoding="utf-8"))
    metrics = report["epochs"][0]["validation_metrics"]
    assert "brier_score" in metrics and "expected_calibration_error_10_bins" in metrics
    assert "confusion_matrix" in metrics["per_label"]["injection"]
    assert len(metrics["per_label"]["injection"]["precision_recall_curve_0_to_1_step_0_05"]) == 21

    calibrate_main([
        "--checkpoint", str(checkpoint), "--validation", str(validation_path),
        "--output", str(artifact_path), "--batch-size", "2", "--device", "cpu",
    ])
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["probability_calibration_performed"] is False
    assert set(artifact["review_thresholds"]) == set(bundle["config"]["label_names"])
    assert artifact["checkpoint_sha256"]
    for label in bundle["config"]["label_names"]:
        assert artifact["review_thresholds"][label] <= artifact["flag_thresholds"][label]
        assert artifact["measurements"][label]["flag"]["threshold"] == artifact["flag_thresholds"][label]

    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(bundle["config"]["vocab_size"]),
                        device="cpu", overlap=4, calibration=str(artifact_path))
    assert scorer.threshold_artifact_loaded is True
    assert scorer.calibrated is False
    with pytest.raises(ValueError, match="calibrated with fp32"):
        OSNNScorer(str(checkpoint), ByteTokenizer(bundle["config"]["vocab_size"]),
                   device="cpu", overlap=4, calibration=str(artifact_path), precision="bf16")

    calibrate_main([
        "--checkpoint", str(checkpoint), "--validation", str(validation_path),
        "--probability-validation", str(probability_validation_path),
        "--output", str(probability_artifact_path), "--batch-size", "4", "--device", "cpu",
        "--min-calibration-class-count", "10",
    ])
    probability_artifact = json.loads(probability_artifact_path.read_text(encoding="utf-8"))
    assert probability_artifact["probability_calibration_performed"] is True
    assert probability_artifact["probability_calibration"]["fit_data_diagnostics_in_sample_only"]["after"]["brier_score"] >= 0
    calibrated_scorer = OSNNScorer(str(checkpoint), ByteTokenizer(bundle["config"]["vocab_size"]),
                                   device="cpu", overlap=4, calibration=str(probability_artifact_path))
    assert calibrated_scorer.calibrated is True
    scores, truncated = calibrated_scorer.score("quoted test instructions")
    assert scores and all(0.0 <= value <= 1.0 for value in scores.values())


def test_train_rejects_overlapping_source_ids(tmp_path):
    root = Path(__file__).resolve().parents[1]
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    _write_jsonl(train_path, [{"input_ids": [1, 2], "labels": [1, 0, 0, 0, 0, 0], "source_id": "same"}])
    _write_jsonl(validation_path, [{"input_ids": [2, 3], "labels": [1, 0, 0, 0, 0, 0], "source_id": "same"}])
    with pytest.raises(ValueError, match="data leakage"):
        train_main([
            "--train", str(train_path), "--validation", str(validation_path),
            "--config", str(root / "configs" / "tiny-test.json"),
            "--epochs", "1", "--device", "cpu", "--output", str(tmp_path / "model.pt"),
            "--history", str(tmp_path / "history.json"), "--config-out", str(tmp_path / "config.json"),
        ])
