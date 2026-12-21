"""Evaluate a checkpoint on an independent JSONL holdout without fitting anything."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import tempfile
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from osnn.factory import build_model
from osnn.config import OSNNConfig
from osnn.model import OSNNSecurityModel
from osnn.data import JsonlSecurityDataset, collate_batch
from evaluation.zero_day import evaluate_multilabel, _binary_ranking_metrics
from train import _model_inputs


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_checkpoint(checkpoint: str, test_jsonl: str, output_path: str,
                        batch_size: int = 2, device: str = "cpu",
                        allow_missing_group_metadata: bool = False,
                        bootstrap_samples: int = 500) -> dict:
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
        raise ValueError("invalid OSNN checkpoint bundle")
    cfg = OSNNConfig.from_dict(bundle["config"])
    model = build_model(cfg)
    model.load_state_dict(bundle["state_dict"], strict=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    target_device = torch.device(device)
    model.to(target_device).eval()
    dataset = JsonlSecurityDataset(
        test_jsonl, vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
        agent_event_dim=cfg.agent_event_dim, modality_feature_dim=cfg.modality_feature_dim,
        severity_classes=cfg.severity_classes, max_agent_events=cfg.max_agent_events,
        max_modality_tokens=cfg.max_modality_tokens, max_provenance_nodes=cfg.max_provenance_nodes,
        architecture_version=cfg.architecture_version,
    )
    if cfg.pretrained_backbone_name:
        expected_fingerprint = (cfg.pretrained_tokenizer_identity or {}).get("vocabulary_fingerprint")
        if (not expected_fingerprint or dataset.pretrained_input_rows != len(dataset)
                or dataset.pretrained_tokenizer_fingerprints != {expected_fingerprint}):
            raise ValueError("test JSONL tokenizer fingerprint does not match the checkpoint's exact tokenizer identity")
    metadata = bundle.get("metadata", {})
    train_sources = set(metadata.get("train_source_ids", []))
    train_campaigns = set(metadata.get("train_campaign_ids", []))
    test_sources = {hashlib.sha256(str(v).encode("utf-8")).hexdigest()
                    for v in dataset.group_ids_by_field["source_id"]}
    test_campaigns = {hashlib.sha256(str(v).encode("utf-8")).hexdigest()
                      for v in dataset.group_ids_by_field["campaign_id"]}
    missing = not train_sources or not test_sources or not train_campaigns or not test_campaigns
    source_overlap = train_sources & test_sources
    campaign_overlap = train_campaigns & test_campaigns
    if source_overlap or campaign_overlap:
        raise ValueError(f"independent evaluation leakage: source overlap={len(source_overlap)}, campaign overlap={len(campaign_overlap)}")
    if missing and not allow_missing_group_metadata:
        raise ValueError("independent evaluation requires non-empty source_id and campaign_id metadata in both train checkpoint and test JSONL; pass explicit override only when independently audited")

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=partial(collate_batch, agent_event_dim=cfg.agent_event_dim,
                           modality_feature_dim=cfg.modality_feature_dim,
                           provenance_node_dim=cfg.provenance_node_dim,
                           max_provenance_nodes=cfg.max_provenance_nodes,
                           pretrained_backbone_pad_token_id=cfg.pretrained_backbone_pad_token_id),
    )
    all_targets, all_probs = [], []
    ood_scores, ood_targets = [], []
    open_scores, open_targets = [], []
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(target_device)
            mask = batch["attention_mask"].to(target_device)
            kwargs = _model_inputs(batch, target_device) if cfg.architecture_version >= 2 else {}
            output = model(ids, mask, **kwargs)
            probs = torch.sigmoid(output["logits"].float()).cpu().tolist()
            targets = batch["labels"].cpu().tolist()
            all_probs.extend(probs); all_targets.extend(targets)
            for sample_id, y, p in zip(batch["sample_ids"], targets, probs):
                predictions.append({"sample_id": sample_id,
                                    "target": y, "probabilities": p,
                                    "predicted_labels_at_0_5": [cfg.label_names[i] for i, value in enumerate(p) if value >= 0.5]})
            if "ood_labels" in batch:
                y = batch["ood_labels"].tolist()
                s = torch.sigmoid(output["ood_logits"].float()).cpu().tolist()
                for label, score in zip(y, s):
                    if label >= 0:
                        ood_targets.append(int(label)); ood_scores.append(float(score))
            if cfg.architecture_version >= 3 and "open_set_logits" in output:
                y = batch.get("ood_labels", torch.full((len(probs),), -1)).tolist()
                s = torch.sigmoid(output["open_set_logits"].float()).cpu().tolist()
                for label, score in zip(y, s):
                    if label >= 0:
                        open_targets.append(int(label)); open_scores.append(float(score))
    metrics = evaluate_multilabel(all_targets, all_probs, bootstrap_samples=bootstrap_samples)
    metrics["ood_head_ranking"] = _binary_ranking_metrics(ood_scores, ood_targets) if ood_targets else None
    metrics["open_set_fusion_ranking"] = _binary_ranking_metrics(open_scores, open_targets) if open_targets else None
    report = {
        "schema_version": 1, "protocol": "independent_final_holdout_no_refit",
        "architecture_version": cfg.architecture_version,
        "checkpoint_sha256": _sha256(checkpoint), "test_sha256": _sha256(test_jsonl),
        "parameter_count": model.parameter_count(), "device": str(target_device),
        "examples": len(dataset), "metrics": metrics,
        "data_independence": {
            "train_source_metadata_count": len(train_sources),
            "test_source_metadata_count": len(test_sources),
            "train_campaign_metadata_count": len(train_campaigns),
            "test_campaign_metadata_count": len(test_campaigns),
            "source_overlap": len(source_overlap), "campaign_overlap": len(campaign_overlap),
            "metadata_complete": not missing,
            "override_used": bool(missing and allow_missing_group_metadata),
        },
        "calibration_status": "not_fitted_by_this_evaluator",
        "decision_status": "metrics_only_not_a_safety_verdict",
        "predictions": predictions,
    }
    destination = Path(output_path); destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="artifacts/zero-day-evaluation.json")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-missing-group-metadata", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.bootstrap_samples < 0:
        parser.error("batch-size must be positive and bootstrap-samples non-negative")
    report = evaluate_checkpoint(args.checkpoint, args.test, args.output, args.batch_size,
                                 args.device, args.allow_missing_group_metadata, args.bootstrap_samples)
    print(json.dumps({"examples": report["examples"], "metrics": report["metrics"],
                      "data_independence": report["data_independence"], "output": args.output},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
