"""Fit v3 reference-normal statistics and its learned open-set fusion head.

Use disjoint data roles: reference-normal sets the SVDD center/covariance;
fusion-training fits the evidence combiner. The final test set must be separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from osnn.factory import build_model
from osnn import OSNNConfig, OSNNSecurityModel
from osnn.data import JsonlSecurityDataset, collate_batch
from train import _model_inputs, _assert_group_separation


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset(path: str, cfg: OSNNConfig, batch_size: int, max_tokens: int) -> tuple:
    dataset = JsonlSecurityDataset(
        path, max_tokens=max_tokens, vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
        agent_event_dim=cfg.agent_event_dim, modality_feature_dim=cfg.modality_feature_dim,
        severity_classes=cfg.severity_classes, max_agent_events=cfg.max_agent_events,
        max_modality_tokens=cfg.max_modality_tokens,
        max_provenance_nodes=cfg.max_provenance_nodes,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=lambda rows: collate_batch(
            rows, agent_event_dim=cfg.agent_event_dim,
            modality_feature_dim=cfg.modality_feature_dim,
            provenance_node_dim=cfg.provenance_node_dim,
            max_provenance_nodes=cfg.max_provenance_nodes,
        ),
    )
    return dataset, loader


@torch.no_grad()
def _collect_reference(model, loader, device: torch.device) -> torch.Tensor:
    vectors = []
    for batch in loader:
        if "ood_labels" not in batch:
            raise ValueError("reference-normal rows must include explicit ood_label=0")
        ood = batch["ood_labels"]
        if torch.any(ood != 0):
            raise ValueError("reference-normal dataset must contain only examples with ood_label=0")
        output = model(
            batch["input_ids"].to(device), batch["attention_mask"].to(device),
            **_model_inputs(batch, device),
        )
        vectors.append(output["svdd_embedding"].detach().float().cpu())
    values = torch.cat(vectors, dim=0) if vectors else torch.empty((0, model.config.open_set_embedding_dim))
    if values.shape[0] < 2:
        raise ValueError("reference-normal dataset must contain at least two rows")
    return values


@torch.no_grad()
def _collect_fusion_data(model, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    features, labels = [], []
    for batch in loader:
        if "ood_labels" not in batch:
            raise ValueError("fusion-training rows must include explicit ood_label values")
        targets = batch["ood_labels"]
        if torch.any((targets != 0) & (targets != 1)):
            raise ValueError("fusion-training ood_label values must all be 0 or 1")
        output = model(
            batch["input_ids"].to(device), batch["attention_mask"].to(device),
            **_model_inputs(batch, device),
        )
        features.append(output["open_set_features"].detach().float().cpu())
        labels.append(targets.detach().float().cpu())
    if not features:
        raise ValueError("fusion-training dataset is empty")
    x, y = torch.cat(features), torch.cat(labels)
    if torch.unique(y).numel() != 2:
        raise ValueError("fusion-training data must include both normal (0) and OOD (1) labels")
    return x, y



@torch.no_grad()
def _collect_calibration_logits(model, loader, device: torch.device) -> torch.Tensor:
    """Collect only explicitly benign examples for false-positive calibration."""
    values = []
    for batch in loader:
        if "ood_labels" not in batch:
            raise ValueError("calibration-normal rows must include explicit ood_label=0")
        if torch.any(batch["ood_labels"] != 0):
            raise ValueError("calibration-normal dataset must contain only ood_label=0")
        output = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                       **_model_inputs(batch, device))
        values.append(output["open_set_logits"].detach().float().cpu())
    if not values:
        raise ValueError("calibration-normal dataset is empty")
    return torch.cat(values)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fit OSNN-X v3 open-set reference and fusion")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-normal", required=True,
                        help="training-only JSONL containing exclusively explicit ood_label=0 rows")
    parser.add_argument("--fusion-train", required=True,
                        help="separate labeled JSONL containing both ood_label=0 and ood_label=1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration-normal", default=None,
                        help="optional disjoint benign-only JSONL (>=100 rows) for a target-FPR threshold")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.epochs <= 0 or args.max_tokens <= 0 or args.lr <= 0:
        parser.error("batch-size, epochs, max-tokens, and lr must be positive")
    if not 0.0 < args.target_fpr < 0.5:
        parser.error("target-fpr must be in (0, 0.5)")
    if args.calibration_normal and args.target_fpr <= 0:
        parser.error("target-fpr must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
        parser.error("checkpoint must be an OSNN bundle with config and state_dict")
    cfg = OSNNConfig.from_dict(bundle["config"])
    if cfg.architecture_version < 3:
        parser.error("fit_open_set.py requires architecture_version=3")
    # rows longer than the model accepts are truncated, as in training, instead of failing inside the forward pass
    args.max_tokens = min(args.max_tokens, cfg.max_context_tokens)
    model = build_model(cfg)
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.to(device).eval()

    reference_ds, reference_loader = _dataset(args.reference_normal, cfg, args.batch_size, args.max_tokens)
    fusion_ds, fusion_loader = _dataset(args.fusion_train, cfg, args.batch_size, args.max_tokens)
    for field in ("source_id", "campaign_id"):
        if not reference_ds.group_ids_by_field[field] or not fusion_ds.group_ids_by_field[field]:
            parser.error(f"both open-set fitting datasets must include non-empty {field} metadata")
    _assert_group_separation(reference_ds, fusion_ds)
    calibration_ds = calibration_loader = None
    if args.calibration_normal:
        calibration_ds, calibration_loader = _dataset(
            args.calibration_normal, cfg, args.batch_size, args.max_tokens)
        if not calibration_ds.group_ids_by_field["source_id"] or not calibration_ds.group_ids_by_field["campaign_id"]:
            parser.error("calibration-normal must include non-empty source_id and campaign_id metadata")
        _assert_group_separation(reference_ds, calibration_ds)
        _assert_group_separation(fusion_ds, calibration_ds)

    reference = _collect_reference(model, reference_loader, device)
    model.open_set_detector.fit_reference(reference.to(device))
    fusion_features, fusion_targets = _collect_fusion_data(model, fusion_loader, device)
    model.open_set_detector.fit_feature_scaler(fusion_features.to(device))

    normalized = (fusion_features.to(device) - model.open_set_detector.feature_mean) / model.open_set_detector.feature_scale
    labels = fusion_targets.to(device)
    optimizer = torch.optim.AdamW(model.open_set_detector.fusion.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in range(args.epochs):
        permutation = torch.randperm(normalized.shape[0], device=device)
        total_loss = 0.0
        batches = 0
        model.open_set_detector.fusion.train()
        for start in range(0, normalized.shape[0], args.batch_size):
            indices = permutation[start:start + args.batch_size]
            logits = model.open_set_detector.fusion(normalized.index_select(0, indices)).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.index_select(0, indices))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite open-set fusion loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.open_set_detector.fusion.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        mean_loss = total_loss / max(batches, 1)
        history.append(mean_loss)
        print(json.dumps({"epoch": epoch + 1, "fusion_train_loss": mean_loss}, allow_nan=False))
    model.open_set_detector.fusion.eval()
    model.open_set_detector.fusion_trained.fill_(True)
    calibration_count = 0
    if calibration_loader is not None:
        benign_logits = _collect_calibration_logits(model, calibration_loader, device)
        model.open_set_detector.fit_decision_threshold(benign_logits, args.target_fpr)
        calibration_count = int(benign_logits.numel())
    if not model.open_set_detector.fusion_ready():
        raise RuntimeError("open-set detector did not reach the fitted state")

    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    metadata = dict(bundle.get("metadata", {}))
    metadata.update({
        "open_set_reference_fitted": True,
        "open_set_fusion_trained": True,
        "open_set_reference_rows": int(reference.shape[0]),
        "open_set_fusion_rows": int(fusion_targets.shape[0]),
        "open_set_calibration_rows": calibration_count,
        "open_set_decision_calibrated": bool(model.open_set_detector.decision_calibrated),
        "open_set_decision_threshold": (float(model.open_set_detector.decision_threshold)
                                         if bool(model.open_set_detector.decision_calibrated) else None),
        "open_set_calibration_target_fpr": (args.target_fpr if calibration_count else None),
        "open_set_reference_sha256": _sha256(args.reference_normal),
        "open_set_fusion_train_sha256": _sha256(args.fusion_train),
        "open_set_fusion_train_loss_history": history,
        "open_set_fit_note": "Reference and fusion fit complete; final independent evaluation and threshold calibration remain required.",
    })
    output_bundle = dict(bundle)
    output_bundle["state_dict"] = state
    output_bundle["metadata"] = metadata
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
    os.close(fd)
    try:
        torch.save(output_bundle, temporary)
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    print(json.dumps({"output": str(destination), "open_set_ready": True,
                      "decision_calibrated": bool(model.open_set_detector.decision_calibrated),
                      "calibration_rows": calibration_count,
                      "reference_rows": int(reference.shape[0]),
                      "fusion_rows": int(fusion_targets.shape[0])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
