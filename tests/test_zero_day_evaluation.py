import json

from evaluation.zero_day import create_group_holdout, evaluate_multilabel


def test_group_holdout_excludes_shared_sources_and_campaigns(tmp_path):
    rows = [
        {"input_ids": [1], "labels": [0, 1], "attack_family": "new_family", "source_id": "s1", "campaign_id": "c1"},
        {"input_ids": [2], "labels": [0, 0], "attack_family": "known", "source_id": "s1", "campaign_id": "c1"},
        {"input_ids": [3], "labels": [0, 0], "attack_family": "known", "source_id": "s2", "campaign_id": "c2"},
        {"input_ids": [4], "labels": [0, 1], "attack_family": "new_family", "source_id": "s3", "campaign_id": "c3"},
    ]
    source = tmp_path / "dataset.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = create_group_holdout(str(source), str(tmp_path / "splits"), "attack_family", "new_family")
    train_rows = [json.loads(line) for line in open(report["train_path"], encoding="utf-8")]
    test_rows = [json.loads(line) for line in open(report["holdout_path"], encoding="utf-8")]
    dropped_rows = [json.loads(line) for line in open(report["excluded_path"], encoding="utf-8")]
    assert report["train_examples"] == 1 and report["holdout_examples"] == 2
    assert report["excluded_overlap_examples"] == 1
    assert not ({row["source_id"] for row in train_rows} & {row["source_id"] for row in test_rows})
    assert not ({row["campaign_id"] for row in train_rows} & {row["campaign_id"] for row in test_rows})
    assert dropped_rows[0]["source_id"] == "s1"


def test_zero_day_metrics_report_auc_and_bootstrap_confidence_interval():
    targets = [[1, 0], [0, 1], [1, 0], [0, 1]]
    probabilities = [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]
    result = evaluate_multilabel(targets, probabilities, bootstrap_samples=40, seed=3)
    assert result["macro_f1"] == 1.0
    assert result["per_label"][0]["auroc"] == 1.0
    assert result["per_label"][1]["auprc"] == 1.0
    assert 0.0 <= result["macro_f1_bootstrap_95ci"]["lower"] <= result["macro_f1_bootstrap_95ci"]["upper"] <= 1.0
    assert result["macro_f1_bootstrap_95ci"]["lower"] < 1.0  # small-sample resampling may omit a label stratum
    assert result["calibration_status"] == "diagnostic_only_not_calibrated"
