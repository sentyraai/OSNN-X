"""Independent group-holdout split utilities for OSNN-X zero-day evaluation.

Rows sharing a source_id or campaign_id with the holdout are excluded from the
training side, even when their held-out taxonomy field differs. This prevents a
source/campaign from crossing the evaluation boundary.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_no}: each JSONL row must be an object")
            yield row


def create_group_holdout(input_jsonl: str, output_dir: str, group_field: str,
                         held_out_value: str) -> dict:
    """Create a train/test JSONL pair with strict source/campaign isolation."""
    source = Path(input_jsonl)
    if not group_field or not isinstance(group_field, str):
        raise ValueError("group_field must be a non-empty string")
    if held_out_value is None or str(held_out_value) == "":
        raise ValueError("held_out_value must be non-empty")
    held_out_value = str(held_out_value)
    holdout_sources, holdout_campaigns = set(), set()
    holdout_count = 0
    for row in _read_rows(source):
        if str(row.get(group_field, "")) == held_out_value:
            holdout_count += 1
            if row.get("source_id"):
                holdout_sources.add(str(row["source_id"]))
            if row.get("campaign_id"):
                holdout_campaigns.add(str(row["campaign_id"]))
    if holdout_count == 0:
        raise ValueError(f"no rows match {group_field}={held_out_value!r}")

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", held_out_value).strip("_.-")[:48] or "holdout"
    tag = hashlib.sha256((group_field + "\0" + held_out_value).encode()).hexdigest()[:10]
    destination = Path(output_dir) / f"{group_field}-{slug}-{tag}"
    destination.mkdir(parents=True, exist_ok=True)
    train_path = destination / "train.jsonl"
    test_path = destination / "holdout.jsonl"
    dropped_path = destination / "excluded-overlap.jsonl"
    temporaries = []
    handles = []
    try:
        for path in (train_path, test_path, dropped_path):
            fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=destination)
            temporaries.append((Path(temp_name), path))
            handles.append(os.fdopen(fd, "w", encoding="utf-8"))
        train_handle, test_handle, dropped_handle = handles
        train_count = test_count = dropped_count = 0
        train_sources, train_campaigns = set(), set()
        test_sources, test_campaigns = set(), set()
        for row in _read_rows(source):
            encoded = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            if str(row.get(group_field, "")) == held_out_value:
                test_handle.write(encoded)
                test_count += 1
                if row.get("source_id"):
                    test_sources.add(str(row["source_id"]))
                if row.get("campaign_id"):
                    test_campaigns.add(str(row["campaign_id"]))
            elif ((row.get("source_id") and str(row["source_id"]) in holdout_sources) or
                  (row.get("campaign_id") and str(row["campaign_id"]) in holdout_campaigns)):
                dropped_handle.write(encoded)
                dropped_count += 1
            else:
                train_handle.write(encoded)
                train_count += 1
                if row.get("source_id"):
                    train_sources.add(str(row["source_id"]))
                if row.get("campaign_id"):
                    train_campaigns.add(str(row["campaign_id"]))
        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        if not train_count or not test_count:
            raise ValueError("group holdout produced an empty training or evaluation split")
        source_overlap = train_sources & test_sources
        campaign_overlap = train_campaigns & test_campaigns
        if source_overlap or campaign_overlap:
            raise RuntimeError("internal leakage audit failed after source/campaign exclusion")
        for temporary, final in temporaries:
            os.replace(temporary, final)
        report = {
            "schema_version": 1, "protocol": "leave-one-group-value-out",
            "group_field": group_field, "held_out_value": held_out_value,
            "train_examples": train_count, "holdout_examples": test_count,
            "excluded_overlap_examples": dropped_count,
            "source_metadata_available": bool(holdout_sources),
            "campaign_metadata_available": bool(holdout_campaigns),
            "source_overlap": 0, "campaign_overlap": 0,
            "input_sha256": _sha256(source),
            "train_sha256": _sha256(train_path), "holdout_sha256": _sha256(test_path),
            "train_path": str(train_path), "holdout_path": str(test_path),
            "excluded_path": str(dropped_path),
            "warning": "Independence is only as strong as the correctness and completeness of source_id/campaign_id annotations.",
        }
        (destination / "split-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return report
    except Exception:
        for handle in handles:
            try:
                handle.close()
            except OSError:
                pass
        for temporary, _final in temporaries:
            temporary.unlink(missing_ok=True)
        raise


def _binary_ranking_metrics(scores, labels):
    pairs = sorted(zip(map(float, scores), map(int, labels)), key=lambda item: item[0], reverse=True)
    positives = sum(label == 1 for _score, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return {"auroc": None, "auprc": None}
    tp = fp = 0
    previous_recall = previous_precision = 0.0
    average_precision = auc = 0.0
    previous_fpr = 0.0
    index = 0
    while index < len(pairs):
        threshold = pairs[index][0]
        while index < len(pairs) and pairs[index][0] == threshold:
            if pairs[index][1] == 1:
                tp += 1
            else:
                fp += 1
            index += 1
        recall = tp / positives
        precision = tp / max(1, tp + fp)
        # ROC trapezoid uses the previous false-positive rate.
        fpr = fp / negatives
        auc += (fpr - previous_fpr) * (recall + previous_recall) / 2.0
        average_precision += (recall - previous_recall) * precision
        previous_fpr, previous_recall = fpr, recall
    return {"auroc": auc, "auprc": average_precision}


def _macro_f1(targets, predictions):
    values = []
    for column in range(len(targets[0])):
        tp = fp = fn = 0
        for y, p in zip(targets, predictions):
            actual, pred = y[column] >= 0.5, p[column] >= 0.5
            tp += int(actual and pred)
            fp += int(not actual and pred)
            fn += int(actual and not pred)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(values) / max(1, len(values))


def evaluate_multilabel(targets, probabilities, thresholds=None, bootstrap_samples: int = 500,
                        seed: int = 42) -> dict:
    """Compute per-label/micro/macro F1, AUROC/AUPRC, Brier, ECE and bootstrap CI."""
    import random
    if not targets or len(targets) != len(probabilities):
        raise ValueError("targets and probabilities must have the same non-zero row count")
    width = len(targets[0])
    if width <= 0 or any(len(row) != width for row in targets + probabilities):
        raise ValueError("targets/probabilities must be rectangular and have matching label width")
    if any(not 0 <= float(value) <= 1 for row in targets + probabilities for value in row):
        raise ValueError("targets and probabilities must be in [0, 1]")
    thresholds = thresholds or [0.5] * width
    if len(thresholds) != width or any(not 0 <= value <= 1 for value in thresholds):
        raise ValueError("thresholds must provide one [0,1] value per label")
    labels = len(targets)
    per_label, totals = [], {key: 0 for key in ("tp", "fp", "fn", "tn")}
    for column in range(width):
        tp = fp = fn = tn = 0
        for target, probability in zip(targets, probabilities):
            actual = float(target[column]) >= 0.5
            predicted = float(probability[column]) >= thresholds[column]
            tp += int(actual and predicted); fp += int(not actual and predicted)
            fn += int(actual and not predicted); tn += int(not actual and not predicted)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ranking = _binary_ranking_metrics([row[column] for row in probabilities],
                                          [int(row[column] >= 0.5) for row in targets])
        per_label.append({"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "precision": precision, "recall": recall, "f1": f1, **ranking})
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            totals[key] += value
    micro_p = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    micro_r = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    errors = [(float(p) - float(y)) ** 2 for yr, pr in zip(targets, probabilities) for y, p in zip(yr, pr)]
    flat_p = [float(p) for row in probabilities for p in row]
    flat_y = [float(y) for row in targets for y in row]
    ece = 0.0
    for bucket in range(10):
        selected = [(p, y) for p, y in zip(flat_p, flat_y)
                    if bucket / 10 <= p < (bucket + 1) / 10 or (bucket == 9 and p == 1.0)]
        if selected:
            confidence = sum(p for p, _ in selected) / len(selected)
            accuracy = sum(y for _, y in selected) / len(selected)
            ece += len(selected) / len(flat_p) * abs(confidence - accuracy)
    result = {"examples": labels, "per_label": per_label, "micro_precision": micro_p,
              "micro_recall": micro_r, "micro_f1": micro_f1,
              "macro_f1": sum(item["f1"] for item in per_label) / width,
              "brier_score": sum(errors) / max(1, len(errors)),
              "expected_calibration_error_10_bins": ece,
              "calibration_status": "diagnostic_only_not_calibrated"}
    if bootstrap_samples > 0 and labels >= 2:
        rng = random.Random(seed)
        samples = []
        for _ in range(bootstrap_samples):
            indices = [rng.randrange(labels) for _ in range(labels)]
            y = [targets[i] for i in indices]
            p = [probabilities[i] for i in indices]
            samples.append(_macro_f1(y, p))
        samples.sort()
        result["macro_f1_bootstrap_95ci"] = {
            "lower": samples[int(0.025 * (len(samples) - 1))],
            "upper": samples[int(0.975 * (len(samples) - 1))],
            "bootstrap_samples": bootstrap_samples,
        }
    return result
