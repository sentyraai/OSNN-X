"""Choose per-label review/flag decision thresholds on a held-out validation JSONL.

This calibrates decision thresholds, not the model's probability outputs. Do not
use the test set for threshold selection; keep it for final, one-time evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from osnn.factory import build_model
from osnn.config import OSNNConfig
from osnn.data import JsonlSecurityDataset, collate_batch
from osnn.model import OSNNSecurityModel


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _choose_threshold(probabilities, targets, fp_cost: float, fn_cost: float, prefer_high: bool,
                      min_threshold: float = 0.0):
    if not math.isfinite(min_threshold) or not 0.0 <= min_threshold <= 1.0:
        raise ValueError("min_threshold must be within [0, 1]")
    choices = []
    first_index = int(math.ceil(min_threshold * 100.0 - 1e-12))
    for index in range(first_index, 101):
        threshold = index / 100.0
        predicted = probabilities >= threshold
        truth = targets >= 0.5
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        tn = int((~predicted & ~truth).sum())
        cost = fp_cost * fp + fn_cost * fn
        choices.append((cost, -threshold if prefer_high else threshold, threshold, tp, fp, fn, tn))
    _, _, threshold, tp, fp, fn, tn = min(choices)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return threshold, {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "precision": precision, "recall": recall, "f1": f1,
        "weighted_error_cost": fp_cost * fp + fn_cost * fn,
    }


def _group_values(dataset, key):
    values = getattr(dataset, "group_ids_by_field", {}).get(key, set())
    return {hashlib.sha256(str(value).encode("utf-8")).hexdigest() for value in values}



def _predict_logits(model, dataset, batch_size: int, device: str, precision: str = "fp32"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    all_logits, all_targets = [], []
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    with torch.inference_mode():
        for batch in loader:
            amp_context = (torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype)
                           if amp_dtype is not None else nullcontext())
            with amp_context:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]
            targets = batch["labels"].to(device)
            if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
                raise FloatingPointError("non-finite logits or labels during calibration")
            all_logits.append(logits.detach().cpu().float())
            all_targets.append(targets.detach().cpu().float())
    if not all_logits:
        raise ValueError("calibration dataset is empty")
    return torch.cat(all_logits), torch.cat(all_targets)


def _brier_ece(probabilities: torch.Tensor, targets: torch.Tensor) -> dict:
    probabilities = probabilities.reshape(-1).float()
    targets = targets.reshape(-1).float()
    brier = float((probabilities - targets).square().mean())
    ece = 0.0
    for index in range(10):
        lower, upper = index / 10.0, (index + 1) / 10.0
        mask = (probabilities >= lower) & (
            (probabilities < upper) if index < 9 else (probabilities <= upper))
        if mask.any():
            confidence = probabilities[mask].mean()
            observed = targets[mask].mean()
            ece += float(mask.float().mean()) * abs(float(confidence - observed))
    return {"brier_score": brier, "expected_calibration_error_10_bins": ece}


def _fit_probability_calibration(logits: torch.Tensor, targets: torch.Tensor,
                                 labels: list[str], min_class_count: int,
                                 regularization: float) -> dict:
    """Fit positive-scale per-label Platt maps; mark unsupported labels explicitly."""
    parameters = {}
    before = _brier_ece(torch.sigmoid(logits), targets)
    transformed = torch.empty_like(logits)
    all_labels_valid = True
    for index, label in enumerate(labels):
        raw = logits[:, index].double()
        target = targets[:, index].double()
        positives = int((target >= 0.5).sum())
        negatives = int((target < 0.5).sum())
        if positives < min_class_count or negatives < min_class_count:
            all_labels_valid = False
            scale, bias = 1.0, 0.0
            status = "insufficient_class_support_identity_fallback"
        else:
            log_scale = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
            offset = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
            optimizer = torch.optim.LBFGS([log_scale, offset], lr=0.5, max_iter=100,
                                          tolerance_grad=1e-9, tolerance_change=1e-12,
                                          line_search_fn="strong_wolfe")
            criterion = torch.nn.BCEWithLogitsLoss()

            def closure():
                optimizer.zero_grad(set_to_none=True)
                positive_scale = torch.exp(torch.clamp(log_scale, min=-3.0, max=3.0))
                bounded_offset = torch.clamp(offset, min=-8.0, max=8.0)
                calibrated_logits = raw * positive_scale + bounded_offset
                loss = criterion(calibrated_logits, target) + regularization * (
                    log_scale.square() + offset.square())
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite Platt calibration loss")
                loss.backward()
                return loss

            optimizer.step(closure)
            scale = float(torch.exp(log_scale.detach().clamp(-3.0, 3.0)))
            bias = float(offset.detach().clamp(-8.0, 8.0))
            status = "fitted"
        if not math.isfinite(scale) or scale <= 0 or not math.isfinite(bias):
            raise FloatingPointError(f"invalid fitted calibrator for label {label!r}")
        transformed[:, index] = torch.sigmoid(logits[:, index] * scale + bias)
        parameters[label] = {"scale": scale, "bias": bias, "status": status,
                             "positive_examples": positives, "negative_examples": negatives,
                             "validation_examples": len(targets)}
    after = _brier_ece(transformed, targets)
    return {
        "schema_version": 1,
        "method": "per_label_platt_scaling_positive_scale_affine_logit",
        "validated": all_labels_valid,
        "minimum_class_count": min_class_count,
        "regularization": regularization,
        "parameters": parameters,
        "fit_data_diagnostics_in_sample_only": {"before": before, "after": after},
        "warning": "In-sample calibration diagnostics are optimistic; verify on a separate untouched test set.",
    }


def _apply_probability_calibration(logits: torch.Tensor, calibration: dict,
                                   labels: list[str]) -> torch.Tensor:
    params = calibration["parameters"]
    scales = torch.tensor([params[label]["scale"] for label in labels], dtype=logits.dtype)
    biases = torch.tensor([params[label]["bias"] for label in labels], dtype=logits.dtype)
    return torch.sigmoid(logits * scales + biases)


def _assert_split_disjoint(left, right, left_name: str, right_name: str) -> None:
    for key in ("source_id", "campaign_id"):
        left_values = getattr(left, "group_ids_by_field", {}).get(key, set())
        right_values = getattr(right, "group_ids_by_field", {}).get(key, set())
        overlap = left_values & right_values
        if overlap:
            raise ValueError(f"data leakage: {len(overlap)} {key} value(s) occur in {left_name} and {right_name}")

def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit OSNN per-label decision thresholds on validation data")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation", required=True,
                        help="held-out split used only for threshold selection")
    parser.add_argument("--probability-validation",
                        help="optional separate held-out split for per-label Platt probability calibration")
    parser.add_argument("--min-calibration-class-count", type=int, default=10,
                        help="minimum positives and negatives per label for probability calibration")
    parser.add_argument("--calibration-regularization", type=float, default=0.01,
                        help="L2 penalty on Platt scale/bias parameters")
    parser.add_argument("--output", default="artifacts/osnn-thresholds.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32",
                        help="must match the precision used by OSNNScorer at inference")
    parser.add_argument("--review-fp-cost", type=float, default=1.0)
    parser.add_argument("--review-fn-cost", type=float, default=3.0)
    parser.add_argument("--flag-fp-cost", type=float, default=5.0)
    parser.add_argument("--flag-fn-cost", type=float, default=1.0)
    args = parser.parse_args(argv)
    if (args.batch_size <= 0 or (args.max_tokens is not None and args.max_tokens <= 0)
            or args.min_calibration_class_count <= 0):
        parser.error("batch-size, max-tokens, and min-calibration-class-count must be positive")
    if not math.isfinite(args.calibration_regularization) or args.calibration_regularization < 0:
        parser.error("calibration-regularization must be finite and non-negative")
    costs = (args.review_fp_cost, args.review_fn_cost, args.flag_fp_cost, args.flag_fn_cost)
    if any(not math.isfinite(value) or value <= 0 for value in costs):
        parser.error("all FP/FN costs must be finite and positive")
    device_type = torch.device(args.device).type
    if device_type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.precision == "fp16" and device_type != "cuda":
        parser.error("FP16 calibration is supported only on CUDA")
    if args.precision == "bf16" and device_type not in ("cpu", "cuda"):
        parser.error("BF16 calibration is supported only on CPU/CUDA")
    if args.precision == "bf16" and device_type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("This CUDA device does not support BF16")

    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("state_dict"), dict):
        parser.error("checkpoint is missing a valid state_dict")
    cfg = OSNNConfig.from_dict(bundle["config"])
    metadata = bundle.get("metadata") or {}
    max_tokens = args.max_tokens or cfg.max_context_tokens
    if max_tokens > cfg.max_context_tokens:
        parser.error("max-tokens must not exceed checkpoint max_context_tokens")
    dataset = JsonlSecurityDataset(args.validation, max_tokens=max_tokens,
                                   vocab_size=cfg.vocab_size, num_labels=cfg.num_labels)
    probability_dataset = None
    if args.probability_validation:
        probability_dataset = JsonlSecurityDataset(args.probability_validation, max_tokens=max_tokens,
                                                  vocab_size=cfg.vocab_size, num_labels=cfg.num_labels)
    for split_name, split in (("threshold validation", dataset),
                              ("probability calibration", probability_dataset)):
        if split is None:
            continue
        for key in ("source_id", "campaign_id"):
            trained_groups = set(metadata.get("train_" + key + "s", []))
            split_groups = _group_values(split, key)
            if trained_groups & split_groups:
                parser.error(f"{split_name} data leaks {key} values used in training")
    if probability_dataset is not None:
        _assert_split_disjoint(dataset, probability_dataset, "threshold validation", "probability calibration")

    model = build_model(cfg).to(args.device).eval()
    model.load_state_dict(bundle["state_dict"], strict=True)
    validation_logits, truth = _predict_logits(model, dataset, args.batch_size, args.device, args.precision)
    probability_calibration = None
    if probability_dataset is not None:
        calibration_logits, calibration_targets = _predict_logits(
            model, probability_dataset, args.batch_size, args.device, args.precision)
        probability_calibration = _fit_probability_calibration(
            calibration_logits, calibration_targets, list(cfg.label_names),
            args.min_calibration_class_count, args.calibration_regularization)
        probs = _apply_probability_calibration(validation_logits, probability_calibration,
                                               list(cfg.label_names))
    else:
        probs = torch.sigmoid(validation_logits)
    if not torch.isfinite(probs).all() or not torch.isfinite(truth).all():
        raise FloatingPointError("non-finite values in threshold validation predictions")

    review_thresholds, flag_thresholds, measurements = {}, {}, {}
    for index, label in enumerate(cfg.label_names):
        review, review_metrics = _choose_threshold(probs[:, index], truth[:, index],
                                                  args.review_fp_cost, args.review_fn_cost, prefer_high=False)
        flag, flag_metrics = _choose_threshold(probs[:, index], truth[:, index],
                                               args.flag_fp_cost, args.flag_fn_cost,
                                               prefer_high=True, min_threshold=review)
        # Flag threshold is constrained during optimization, so reported metrics correspond
        # exactly to the deployed threshold and the higher-confidence action is stricter.
        review_metrics["threshold"] = review
        review_thresholds[label] = review
        flag_thresholds[label] = flag
        measurements[label] = {"review": review_metrics, "flag": flag_metrics}

    artifact = {
        "schema_version": 1,
        "precision": args.precision,
        "method": "grid_search_weighted_false_positive_false_negative_cost",
        "checkpoint_sha256": sha256(args.checkpoint),
        "validation_sha256": sha256(args.validation),
        "probability_validation_sha256": sha256(args.probability_validation) if args.probability_validation else None,
        "label_names": list(cfg.label_names),
        "validation_examples": len(dataset),
        "review_costs": {"false_positive": args.review_fp_cost, "false_negative": args.review_fn_cost},
        "flag_costs": {"false_positive": args.flag_fp_cost, "false_negative": args.flag_fn_cost},
        "review_thresholds": review_thresholds,
        "flag_thresholds": flag_thresholds,
        "measurements": measurements,
        "probability_calibration_performed": bool(probability_calibration and probability_calibration["validated"]),
        "probability_calibration": probability_calibration,
        "warning": "Thresholds are validation-set operating points, not proof of safety. Any calibration diagnostics are in-sample; use an untouched final test set.",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    print(json.dumps({"output": str(path), "validation_examples": len(dataset), "precision": args.precision,
                      "review_thresholds": review_thresholds, "flag_thresholds": flag_thresholds,
                      "probability_calibration_performed": bool(
                          probability_calibration and probability_calibration["validated"])},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
