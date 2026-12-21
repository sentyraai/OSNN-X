"""Reproducible supervised training for the OSNN multi-label classifier.

The script trains from labeled JSONL data. It does not manufacture labels or
claim calibration: a separate, held-out evaluation is required before deployment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import inspect
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from osnn import OSNNConfig, OSNNSecurityModel, preset_config
from osnn.data import JsonlSecurityDataset, collate_batch
from osnn.contrastive import CrossBatchMemoryBank


def _atomic_json(path: str, payload) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=str(destination.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _atomic_checkpoint(path: str, bundle: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=str(destination.parent))
    os.close(fd)
    try:
        torch.save(bundle, temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group_fingerprints(dataset, key: str) -> list[str]:
    values = getattr(dataset, "group_ids_by_field", {}).get(key, set())
    return sorted(hashlib.sha256(str(value).encode("utf-8")).hexdigest() for value in values)


def _assert_group_separation(train_ds, validation_ds) -> None:
    for key in ("source_id", "campaign_id"):
        train_values = getattr(train_ds, "group_ids_by_field", {}).get(key, set())
        validation_values = getattr(validation_ds, "group_ids_by_field", {}).get(key, set())
        overlap = train_values & validation_values
        if overlap:
            raise ValueError(f"data leakage: {len(overlap)} {key} value(s) occur in both splits")



def _available_memory_bytes(device_type: str) -> int | None:
    if device_type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.mem_get_info()[0])
    if device_type == "cpu":
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
    return None


def _resolve_device(requested: str, parameter_count: int) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("MPS was requested but is unavailable")
        return device
    minimum_state_bytes = parameter_count * 16  # FP32 weights + gradients + AdamW moments; activations excluded.
    candidates = []
    if torch.cuda.is_available():
        free = _available_memory_bytes("cuda")
        if free is None or free >= minimum_state_bytes:
            candidates.append((free if free is not None else 0, torch.device("cuda")))
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        candidates.append((0, torch.device("mps")))
    cpu_free = _available_memory_bytes("cpu")
    if cpu_free is None or cpu_free >= minimum_state_bytes:
        candidates.append((cpu_free if cpu_free is not None else 0, torch.device("cpu")))
    if not candidates:
        raise MemoryError(
            f"No available device reports the {minimum_state_bytes / (1024**3):.2f} GiB "
            "parameter-state lower bound required for this model. Use a smaller config."
        )
    # CUDA first when it can hold the optimizer-state lower bound; otherwise CPU/MPS.
    candidates.sort(key=lambda item: (item[1].type == "cuda", item[0]), reverse=True)
    return candidates[0][1]


def _resolve_amp(mode: str, device: torch.device) -> tuple[bool, torch.dtype | None, str]:
    selected = mode
    if mode == "auto":
        if device.type == "cuda":
            selected = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        elif device.type == "cpu":
            selected = "none"
        else:
            selected = "none"
    if selected == "none":
        return False, None, selected
    if selected == "fp16":
        if device.type != "cuda":
            raise ValueError("FP16 training is enabled only on CUDA; use --amp bf16 or none")
        return True, torch.float16, selected
    if selected == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support BF16")
        if device.type not in ("cuda", "cpu"):
            raise ValueError("BF16 autocast is supported only on CPU/CUDA in this trainer")
        return True, torch.bfloat16, selected
    raise ValueError(f"unsupported AMP mode {mode!r}")


def _autocast_context(device: torch.device, enabled: bool, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def _metrics(probabilities: torch.Tensor, targets: torch.Tensor, labels: tuple[str, ...]) -> dict:
    if probabilities.shape != targets.shape or probabilities.ndim != 2:
        raise ValueError("probabilities and targets must have identical [examples, labels] shapes")
    if not torch.isfinite(probabilities).all() or not torch.isfinite(targets).all():
        raise FloatingPointError("non-finite values encountered during evaluation")
    predicted = probabilities >= 0.5
    truth = targets >= 0.5
    per_label = {}
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for index, label in enumerate(labels):
        p, y = predicted[:, index], truth[:, index]
        tp = int((p & y).sum())
        fp = int((p & ~y).sum())
        fn = int((~p & y).sum())
        tn = int((~p & ~y).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        pr_curve = []
        for step in range(21):
            threshold = step / 20.0
            p_at = probabilities[:, index] >= threshold
            tp_at = int((p_at & y).sum())
            fp_at = int((p_at & ~y).sum())
            fn_at = int((~p_at & y).sum())
            precision_at = tp_at / (tp_at + fp_at) if tp_at + fp_at else 0.0
            recall_at = tp_at / (tp_at + fn_at) if tp_at + fn_at else 0.0
            pr_curve.append({"threshold": threshold, "precision": precision_at, "recall": recall_at})
        per_label[label] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "false_positive_rate_at_0_5": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate_at_0_5": fn / (fn + tp) if fn + tp else 0.0,
            "precision_at_0_5": precision, "recall_at_0_5": recall, "f1_at_0_5": f1,
            "precision_recall_curve_0_to_1_step_0_05": pr_curve,
        }
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            totals[key] += value
    micro_precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    micro_recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                if micro_precision + micro_recall else 0.0)
    flat_error = (probabilities - targets).square()
    ece = 0.0
    flat_p, flat_y = probabilities.reshape(-1), targets.reshape(-1)
    for lower in torch.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        mask = (flat_p >= lower) & ((flat_p < upper) if upper < 1.0 else (flat_p <= upper))
        if mask.any():
            confidence = flat_p[mask].mean()
            accuracy = flat_y[mask].mean()
            ece += float(mask.float().mean()) * abs(float(confidence - accuracy))
    return {
        "examples": int(targets.shape[0]),
        "per_label": per_label,
        "micro_precision_at_0_5": micro_precision,
        "micro_recall_at_0_5": micro_recall,
        "micro_f1_at_0_5": micro_f1,
        "macro_f1_at_0_5": sum(v["f1_at_0_5"] for v in per_label.values()) / len(per_label),
        "brier_score": float(flat_error.mean()),
        "expected_calibration_error_10_bins": ece,
        "probability_calibration_status": "diagnostic_only_not_calibrated",
    }


def _model_inputs(batch: dict, device: torch.device) -> dict:
    kwargs = {}
    for source, target in (
        ("agent_events", "agent_events"), ("event_mask", "event_mask"),
        ("event_adjacency", "event_adjacency"),
        ("modality_features", "modality_features"), ("modality_mask", "modality_mask"),
        ("provenance_node_features", "provenance_node_features"),
        ("provenance_edge_index", "provenance_edge_index"),
        ("provenance_edge_types", "provenance_edge_types"),
        ("provenance_node_mask", "provenance_node_mask"),
        ("provenance_edge_mask", "provenance_edge_mask"),
        ("agent_edge_index", "agent_edge_index"), ("agent_edge_types", "agent_edge_types"),
        ("agent_edge_mask", "agent_edge_mask"), ("agent_timestamps", "agent_timestamps"),
        ("agent_timestamp_mask", "agent_timestamp_mask"),
        ("pretrained_input_ids", "pretrained_input_ids"),
        ("pretrained_attention_mask", "pretrained_attention_mask"),
    ):
        if source in batch:
            kwargs[target] = batch[source].to(device, non_blocking=device.type == "cuda")
    return kwargs


def _supervised_contrastive_loss(embeddings: torch.Tensor, targets: torch.Tensor,
                                 temperature: float) -> torch.Tensor:
    """Multi-label supervised contrastive objective; returns zero if no positives exist."""
    if embeddings.ndim != 2 or targets.ndim != 2 or embeddings.shape[0] != targets.shape[0]:
        raise ValueError("contrastive embeddings and targets must share the batch dimension")
    if embeddings.shape[0] < 2:
        return embeddings.new_zeros(())
    normalized = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    similarities = torch.matmul(normalized, normalized.t()) / temperature
    batch_size = targets.shape[0]
    off_diagonal = ~torch.eye(batch_size, dtype=torch.bool, device=targets.device)
    binary_targets = targets >= 0.5
    positive = (binary_targets.float() @ binary_targets.float().t()) > 0
    positive = positive & off_diagonal
    valid_anchors = positive.any(dim=1)
    if not valid_anchors.any():
        return embeddings.new_zeros(())
    denominator_logits = similarities.masked_fill(~off_diagonal, torch.finfo(similarities.dtype).min)
    log_probabilities = similarities - torch.logsumexp(denominator_logits, dim=1, keepdim=True)
    positive_log_probabilities = (log_probabilities * positive.to(log_probabilities.dtype)).sum(dim=1)
    positive_counts = positive.sum(dim=1).clamp_min(1)
    return -(positive_log_probabilities[valid_anchors] / positive_counts[valid_anchors]).mean()


def _combined_loss(outputs: dict, targets: torch.Tensor, batch: dict,
                   criterion, cfg: OSNNConfig) -> tuple[torch.Tensor, dict]:
    label_loss = criterion(outputs["logits"].float(), targets)
    total = label_loss
    components = {"label_loss": label_loss.detach()}
    if cfg.architecture_version >= 2:
        balance = outputs["expert_balance_loss"].float()
        total = total + cfg.expert_balance_weight * balance
        components["expert_balance_loss"] = balance.detach()
        contrastive = _supervised_contrastive_loss(
            outputs["contrastive_embeddings"], targets, cfg.contrastive_temperature
        )
        total = total + cfg.contrastive_loss_weight * contrastive
        components["contrastive_loss"] = contrastive.detach()
        if "ood_labels" in batch:
            ood_targets = batch["ood_labels"].to(outputs["ood_logits"].device)
            known = ood_targets >= 0
            if known.any():
                ood_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    outputs["ood_logits"][known].float(), ood_targets[known]
                )
                total = total + cfg.ood_loss_weight * ood_loss
                components["ood_loss"] = ood_loss.detach()
        if "severity_labels" in batch:
            severity_targets = batch["severity_labels"].to(outputs["severity_logits"].device)
            known = severity_targets >= 0
            if known.any():
                severity_loss = torch.nn.functional.cross_entropy(
                    outputs["severity_logits"][known].float(), severity_targets[known]
                )
                total = total + cfg.severity_loss_weight * severity_loss
                components["severity_loss"] = severity_loss.detach()
        if cfg.architecture_version >= 3 and bool(outputs["svdd_center_initialized"]):
            if "ood_labels" in batch:
                ood_targets = batch["ood_labels"].to(outputs["svdd_distance"].device)
                normal = ood_targets == 0
            else:
                normal = targets[:, 0] >= 0.5
            if not normal.any():
                normal = targets[:, 0] >= 0.5
            if normal.any():
                svdd_loss = outputs["svdd_distance"][normal].float().mean()
                if not torch.isfinite(svdd_loss):
                    raise FloatingPointError("non-finite DeepSVDD objective")
                total = total + cfg.deep_svdd_loss_weight * svdd_loss
                components["deep_svdd_loss"] = svdd_loss.detach()
    if "conflict_logits" in outputs and "conflict_labels" in batch:
        conflict_targets = batch["conflict_labels"].to(outputs["conflict_logits"].device)
        valid = (conflict_targets >= 0) & outputs["conflict_mask"]
        if valid.any():
            conflict_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs["conflict_logits"][valid].float(), conflict_targets[valid].float()
            )
            total = total + cfg.conflict_loss_weight * conflict_loss
            components["cross_modal_conflict_loss"] = conflict_loss.detach()
    return total, components


def _evaluate(model, loader, device, criterion, labels, cfg,
              amp_enabled=False, amp_dtype=None) -> tuple[float, dict]:
    model.eval()
    losses, all_probs, all_targets = [], [], []
    ood_correct, ood_total = 0, 0
    severity_correct, severity_total = 0, 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=device.type == "cuda")
            mask = batch["attention_mask"].to(device, non_blocking=device.type == "cuda")
            target = batch["labels"].to(device, non_blocking=device.type == "cuda")
            kwargs = _model_inputs(batch, device) if cfg.architecture_version >= 2 else {}
            with _autocast_context(device, amp_enabled, amp_dtype):
                outputs = model(ids, mask, **kwargs)
                loss, _ = _combined_loss(outputs, target, batch, criterion, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite validation loss")
            losses.append(float(loss))
            all_probs.append(torch.sigmoid(outputs["logits"]).cpu())
            all_targets.append(target.cpu())
            if cfg.architecture_version >= 2 and "ood_labels" in batch:
                ood_target = batch["ood_labels"].to(device)
                known = ood_target >= 0
                if known.any():
                    ood_prediction = outputs["ood_logits"] >= 0
                    ood_correct += int((ood_prediction[known] == ood_target[known].bool()).sum())
                    ood_total += int(known.sum())
            if cfg.architecture_version >= 2 and "severity_labels" in batch:
                severity_target = batch["severity_labels"].to(device)
                known = severity_target >= 0
                if known.any():
                    severity_prediction = outputs["severity_logits"].argmax(dim=-1)
                    severity_correct += int((severity_prediction[known] == severity_target[known]).sum())
                    severity_total += int(known.sum())
    if not all_probs:
        raise ValueError("validation set is empty")
    probs, targets = torch.cat(all_probs), torch.cat(all_targets)
    metrics = _metrics(probs, targets, labels)
    if ood_total:
        metrics["ood_accuracy"] = ood_correct / ood_total
        metrics["ood_labeled_examples"] = ood_total
    if severity_total:
        metrics["severity_accuracy"] = severity_correct / severity_total
        metrics["severity_labeled_examples"] = severity_total
    return sum(losses) / len(losses), metrics


@torch.no_grad()
def _initialize_svdd_center(model, loader, device: torch.device) -> int:
    """Estimate the initial DeepSVDD center from explicitly benign training rows."""
    model.eval()
    embeddings = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        if "ood_labels" in batch:
            normal = batch["ood_labels"].to(device) == 0
        else:
            normal = labels[:, 0] >= 0.5
        if not normal.any():
            normal = labels[:, 0] >= 0.5
        if not normal.any():
            continue
        output = model(ids, mask, **_model_inputs(batch, device))
        embeddings.append(output["svdd_embedding"][normal].detach().float().cpu())
    if not embeddings:
        model.train()
        raise ValueError(
            "OSNN-X v3 requires benign training examples (ood_label=0 or benign label at index 0) "
            "to initialize DeepSVDD"
        )
    values = torch.cat(embeddings, dim=0)
    if values.shape[0] < 2:
        model.train()
        raise ValueError("OSNN-X v3 DeepSVDD center initialization requires at least two normal examples")
    model.open_set_detector.svdd.fit_center(values.to(device))
    model.train()
    return int(values.shape[0])


def _requests_v6(argv) -> bool:
    """True when the command line selects architecture v6 (a ``v6-*`` profile or a config with architecture_version=6)."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    for i, token in enumerate(tokens):
        value = token.split("=", 1)[1] if token.startswith(("--config=", "--profile=")) else (
            tokens[i + 1] if token in ("--config", "--profile") and i + 1 < len(tokens) else None)
        if value is None:
            continue
        if token.startswith("--profile"):
            return value.startswith("v6-")
        try:
            return json.loads(Path(value).read_text()).get("architecture_version") == 6
        except (OSError, ValueError, AttributeError):
            return False
    return False


def _requests_v5(argv) -> bool:
    """True when the command line selects architecture v5 (a v5 profile or a config with architecture_version=5)."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    for i, token in enumerate(tokens):
        value = token.split("=", 1)[1] if token.startswith(("--config=", "--profile=")) else (
            tokens[i + 1] if token in ("--config", "--profile") and i + 1 < len(tokens) else None)
        if value is None:
            continue
        if token.startswith("--profile"):
            return True
        try:
            return json.loads(Path(value).read_text()).get("architecture_version") == 5
        except (OSError, ValueError, AttributeError):
            return False
    return False


def main(argv=None):
    if _requests_v6(argv):
        from train_v6 import main as _train_v6
        return _train_v6(argv)
    if _requests_v5(argv):
        from train_v5 import main as _train_v5
        return _train_v5(argv)
    parser = argparse.ArgumentParser(description="Train OSNN multi-label security classifier")
    parser.add_argument("--train", required=True, help="JSONL with input_ids, labels and optional source_id/campaign_id")
    parser.add_argument("--validation", help="held-out validation JSONL; recommended for checkpoint selection")
    parser.add_argument("--preset", default="150M", help="model preset, ignored when --config is provided")
    parser.add_argument("--config", help="JSON OSNNConfig; use configs/tiny-test.json for a smoke test")
    parser.add_argument("--config-out", default="artifacts/config.json")
    parser.add_argument("--output", default="artifacts/osnn.pt", help="best-validation checkpoint")
    parser.add_argument("--latest-output", help="latest-epoch resumable checkpoint; defaults to OUTPUT.last")
    parser.add_argument("--history", default="artifacts/training-history.json")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, help="per-example truncation limit; defaults to config context or 8192")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda[:N], or mps")
    parser.add_argument("--amp", choices=("auto", "none", "fp16", "bf16"), default="auto")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="microbatches per optimizer step; effective batch = batch-size * this value")
    parser.add_argument("--compile", action="store_true", help="use torch.compile when available; first-step overhead may be high")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="recompute Transformer layer activations to reduce training RAM/VRAM; slower per step")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="avoid a full random permutation index for very large JSONL datasets")
    parser.add_argument("--non-deterministic", action="store_true", help="allow nondeterministic backend operations")
    parser.add_argument("--resume", help="resume from an OSNN training checkpoint; config and dataset fingerprints must match")
    args = parser.parse_args(argv)
    latest_output = args.latest_output or (args.output + ".last")

    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0 or args.grad_accum_steps <= 0:
        parser.error("epochs, batch-size, patience and grad-accum-steps must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("lr and grad-clip must be positive; weight-decay must be non-negative")
    if args.num_workers < 0:
        parser.error("num-workers must be non-negative")
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            cfg = OSNNConfig.from_dict(json.load(handle))
        max_tokens = args.max_tokens or cfg.max_context_tokens
    else:
        max_tokens = args.max_tokens or 8192
        cfg = preset_config(args.preset, max_context_tokens=max(max_tokens, 2048))
    if max_tokens <= 0 or max_tokens > cfg.max_context_tokens:
        parser.error(f"max-tokens must be in [1, max_context_tokens={cfg.max_context_tokens}]")

    if args.gradient_checkpointing:
        cfg.gradient_checkpointing = True
        cfg.validate()

    _seed_everything(args.seed, deterministic=not args.non_deterministic)
    train_ds = JsonlSecurityDataset(args.train, max_tokens=max_tokens,
                                    vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
                                    agent_event_dim=cfg.agent_event_dim,
                                    modality_feature_dim=cfg.modality_feature_dim,
                                    severity_classes=cfg.severity_classes,
                                    max_agent_events=cfg.max_agent_events,
                                    max_modality_tokens=cfg.max_modality_tokens,
                                    max_provenance_nodes=cfg.max_provenance_nodes,
                                    architecture_version=cfg.architecture_version)
    val_ds = None
    if args.validation:
        val_ds = JsonlSecurityDataset(args.validation, max_tokens=max_tokens,
                                      vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
                                      agent_event_dim=cfg.agent_event_dim,
                                      modality_feature_dim=cfg.modality_feature_dim,
                                      severity_classes=cfg.severity_classes,
                                      max_agent_events=cfg.max_agent_events,
                                      max_modality_tokens=cfg.max_modality_tokens,
                                    max_provenance_nodes=cfg.max_provenance_nodes,
                                    architecture_version=cfg.architecture_version)
        _assert_group_separation(train_ds, val_ds)

    pretrained_tokenizer = None
    if cfg.architecture_version >= 4 and cfg.pretrained_backbone_name:
        from osnn.backbones.tokenization import load_tokenizer
        from osnn.backbones.base import tokenizer_identity, verify_tokenizer_identity
        pretrained_tokenizer = load_tokenizer(
            cfg.pretrained_backbone_name, revision=cfg.pretrained_backbone_revision,
            local_files_only=cfg.pretrained_backbone_local_files_only,
        )
        actual_identity = tokenizer_identity(
            pretrained_tokenizer, cfg.pretrained_backbone_name, cfg.pretrained_backbone_revision
        ).to_dict()
        if cfg.pretrained_tokenizer_identity is not None:
            verify_tokenizer_identity(cfg.pretrained_tokenizer_identity, actual_identity)
        else:
            cfg.pretrained_tokenizer_identity = actual_identity
        if pretrained_tokenizer.pad_token_id is None:
            raise ValueError("pretrained tokenizer must define pad_token_id")
        cfg.pretrained_backbone_pad_token_id = int(pretrained_tokenizer.pad_token_id)
        expected_fingerprint = actual_identity["vocabulary_fingerprint"]
        if (not getattr(train_ds, "has_pretrained_input_ids", False)
                or train_ds.pretrained_input_rows != len(train_ds)
                or train_ds.pretrained_tokenizer_fingerprints != {expected_fingerprint}):
            raise ValueError("training JSONL must have pretrained_input_ids for every row and the exact checkpoint tokenizer fingerprint; run prepare_pretrained_tokens.py with the staged revision")
        if val_ds is not None and (
                val_ds.pretrained_input_rows != len(val_ds)
                or val_ds.pretrained_tokenizer_fingerprints != {expected_fingerprint}):
            raise ValueError("validation JSONL must use the same pretrained tokenizer fingerprint as training and checkpoint")
    elif args.resume:
        # Resume may use a pretrained checkpoint; model configuration below remains authoritative.
        pass
    base_model = OSNNSecurityModel(cfg)
    param_count = base_model.parameter_count()
    device = _resolve_device(args.device, param_count)
    amp_enabled, amp_dtype, amp_mode = _resolve_amp(args.amp, device)
    base_model = base_model.to(device)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "collate_fn": partial(
            collate_batch, agent_event_dim=cfg.agent_event_dim,
            modality_feature_dim=cfg.modality_feature_dim,
            provenance_node_dim=cfg.provenance_node_dim,
            max_provenance_nodes=cfg.max_provenance_nodes,
            pretrained_backbone_pad_token_id=cfg.pretrained_backbone_pad_token_id,
        ),
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_ds, shuffle=not args.no_shuffle, **loader_kwargs)
    val_loader = None
    if val_ds is not None:
        val_kwargs = dict(loader_kwargs)
        val_kwargs["pin_memory"] = device.type == "cuda"
        val_loader = DataLoader(val_ds, shuffle=False, **val_kwargs)
    svdd_center_examples = None
    if cfg.architecture_version >= 3:
        svdd_center_examples = _initialize_svdd_center(base_model, train_loader, device)
        print(f"DeepSVDD center initialized from {svdd_center_examples} benign training examples")
    model = base_model
    if args.compile:
        if not hasattr(torch, "compile"):
            parser.error("--compile requires PyTorch 2.x with torch.compile")
        model = torch.compile(base_model)
    minimum_train_bytes = param_count * 16
    available_bytes = _available_memory_bytes(device.type)
    print(f"Parameters: {param_count:,}; dataset index RAM: {train_ds.index_bytes / (1024 ** 2):.2f} MiB; "
          f"shuffle: {'off' if args.no_shuffle else 'on'}")
    print(f"Device: {device}; AMP: {amp_mode}; gradient_checkpointing: {cfg.gradient_checkpointing}; "
          f"context: {cfg.max_context_tokens:,}; train examples: {len(train_ds)}")
    print(f"Optimizer-state lower bound: {minimum_train_bytes / (1024 ** 3):.2f} GiB "
          "(FP32 weights + gradients + AdamW moments; activations and workspaces are additional)")
    if available_bytes is not None and available_bytes < minimum_train_bytes:
        print("WARNING: reported free memory is below the parameter/optimizer lower bound; reduce model size or batch size")
    if val_ds is None:
        print("Validation: absent; checkpoint selection, calibration and generalization are unverified")
    optimizer_kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(base_model.parameters(), **optimizer_kwargs)
    memory_bank = None
    if cfg.architecture_version >= 4 and cfg.cross_batch_loss_weight > 0:
        memory_bank = CrossBatchMemoryBank(
            cfg.cross_batch_memory_size, embedding_dim=128, label_dim=cfg.num_labels,
            temperature=cfg.contrastive_temperature,
        ).to(device)
    scaler_enabled = amp_mode == "fp16" and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:  # compatibility with older supported PyTorch builds
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
                 if val_loader is not None else None)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_validation_loss = math.inf
    epochs_without_improvement = 0
    history = []
    start_epoch = 0
    if args.resume:
        resume_bundle = torch.load(args.resume, map_location=device, weights_only=True)
        if not isinstance(resume_bundle, dict) or not isinstance(resume_bundle.get("config"), dict):
            raise ValueError("resume file is not a valid OSNN checkpoint")
        resume_cfg = OSNNConfig.from_dict(resume_bundle["config"])
        if resume_cfg.to_dict() != cfg.to_dict():
            raise ValueError("resume checkpoint config differs from requested config")
        resume_meta = resume_bundle.get("metadata", {})
        expected_train_hash = _file_sha256(args.train)
        expected_validation_hash = _file_sha256(args.validation) if args.validation else None
        if resume_meta.get("train_sha256") != expected_train_hash:
            raise ValueError("resume training dataset fingerprint does not match")
        if resume_meta.get("validation_sha256") != expected_validation_hash:
            raise ValueError("resume validation dataset fingerprint does not match")
        base_model.load_state_dict(resume_bundle["state_dict"], strict=True)
        training_state = resume_bundle.get("training_state")
        if not isinstance(training_state, dict):
            raise ValueError("checkpoint lacks optimizer/scheduler state required for exact resume")
        optimizer.load_state_dict(training_state["optimizer"])
        scaler.load_state_dict(training_state.get("scaler", {}))
        if scheduler is not None and training_state.get("scheduler") is not None:
            scheduler.load_state_dict(training_state["scheduler"])
        if memory_bank is not None and resume_bundle.get("contrastive_memory_bank") is not None:
            memory_bank.load_state_dict(resume_bundle["contrastive_memory_bank"], strict=True)
        start_epoch = int(resume_meta.get("epoch_saved", 0))
        history = list(training_state.get("history", []))
        best_validation_loss = float(training_state.get("best_validation_loss", math.inf))
        epochs_without_improvement = int(training_state.get("epochs_without_improvement", 0))
        rng_state = training_state.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch"].cpu())
            if torch.cuda.is_available() and rng_state.get("cuda"):
                torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])
        if start_epoch < 0 or start_epoch > args.epochs:
            raise ValueError("checkpoint epoch is outside the requested total epoch range")
        print(f"Resumed checkpoint at epoch {start_epoch}; optimizer and contrastive memory restored")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_sum, batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        total_batches = len(train_loader)
        for batch_index, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device, non_blocking=device.type == "cuda")
            mask = batch["attention_mask"].to(device, non_blocking=device.type == "cuda")
            targets = batch["labels"].to(device, non_blocking=device.type == "cuda")
            group_start = (batch_index // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(args.grad_accum_steps, total_batches - group_start)
            kwargs = _model_inputs(batch, device) if cfg.architecture_version >= 2 else {}
            with _autocast_context(device, amp_enabled, amp_dtype):
                outputs = model(ids, mask, **kwargs)
                raw_loss, loss_components = _combined_loss(outputs, targets, batch, criterion, cfg)
                if memory_bank is not None:
                    memory_loss = memory_bank.loss(
                        outputs["contrastive_embeddings"], targets,
                        sample_ids=batch.get("sample_ids"),
                        source_ids=batch.get("source_ids"),
                        campaign_ids=batch.get("campaign_ids"),
                    )
                    raw_loss = raw_loss + cfg.cross_batch_loss_weight * memory_loss
                    loss_components["cross_batch_contrastive_loss"] = memory_loss.detach()
                loss = raw_loss / group_size
            if not torch.isfinite(raw_loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            if memory_bank is not None:
                # Only training rows reach the persistent queue. Validation, calibration,
                # and test loaders never call update(), preventing split leakage.
                memory_bank.update_distributed(
                    outputs["contrastive_embeddings"].detach(), targets.detach(),
                    sample_ids=batch.get("sample_ids"),
                    source_ids=batch.get("source_ids"),
                    campaign_ids=batch.get("campaign_ids"),
                )
            loss_sum += float(raw_loss.detach())
            batches += 1
            optimizer_boundary = ((batch_index + 1) % args.grad_accum_steps == 0
                                   or batch_index + 1 == total_batches)
            if optimizer_boundary:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                if not torch.isfinite(torch.as_tensor(grad_norm)):
                    raise FloatingPointError(f"non-finite gradient norm at epoch {epoch + 1}")
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        train_loss = loss_sum / max(batches, 1)
        row = {"epoch": epoch + 1, "train_loss": train_loss,
               "learning_rate": float(optimizer.param_groups[0]["lr"])}
        validation_loss = None
        metrics = None
        if val_loader is not None:
            validation_loss, metrics = _evaluate(
                model, val_loader, device, criterion, cfg.label_names, cfg, amp_enabled, amp_dtype
            )
            row["validation_loss"] = validation_loss
            row["validation_metrics"] = metrics
            scheduler.step(validation_loss)
            improved = validation_loss < best_validation_loss
        else:
            improved = True

        history.append(row)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))
        if improved:
            best_validation_loss = validation_loss if validation_loss is not None else best_validation_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        bundle = {
            "schema_version": 1,
            "state_dict": {key: value.detach().cpu() for key, value in base_model.state_dict().items()},
            "config": cfg.to_dict(),
            "contrastive_memory_bank": ({key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                                          for key, value in memory_bank.state_dict().items()}
                                         if memory_bank is not None else None),
            "training_state": {
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "history": history,
                "best_validation_loss": best_validation_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "rng_state": {"python": random.getstate(), "torch": torch.get_rng_state(),
                              "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
            },
            "metadata": {
                "training_seed": args.seed,
                "epoch_saved": epoch + 1,
                "train_examples": len(train_ds),
                "validation_examples": len(val_ds) if val_ds is not None else None,
                "train_sha256": _file_sha256(args.train),
                "validation_sha256": _file_sha256(args.validation) if args.validation else None,
                "validation_metrics": metrics,
                "train_source_ids": _group_fingerprints(train_ds, "source_id"),
                "train_campaign_ids": _group_fingerprints(train_ds, "campaign_id"),
                "probability_calibrated": False,
                "thresholds_calibrated": False,
                "label_names": list(cfg.label_names),
                "torch_version": str(torch.__version__),
                "device": str(device),
                "amp_mode": amp_mode,
                "grad_accum_steps": args.grad_accum_steps,
                "compile_enabled": bool(args.compile),
                "gradient_checkpointing": bool(cfg.gradient_checkpointing),
                "shuffle_enabled": not args.no_shuffle,
                "dataset_index_bytes": train_ds.index_bytes,
                "mil_fusion_weight": cfg.mil_fusion_weight,
                "architecture_version": cfg.architecture_version,
                "agent_event_examples": bool(train_ds.has_advanced_fields),
                "parameter_count": param_count,
                "deep_svdd_center_examples": svdd_center_examples,
                "open_set_fusion_trained": False,
                "provenance_schema_version": 1 if cfg.architecture_version >= 3 else None,
                "cross_batch_memory_count": int(memory_bank.count.item()) if memory_bank is not None else 0,
                "cross_batch_memory_enabled": memory_bank is not None,
                "pretrained_backbone_configured": bool(cfg.pretrained_backbone_name),
            },
        }
        _atomic_checkpoint(latest_output, bundle)
        if improved:
            _atomic_checkpoint(args.output, bundle)
        else:
            print(f"Validation did not improve; latest resumable checkpoint updated at {latest_output}")
        if val_loader is not None and epochs_without_improvement >= args.patience:
            print(f"Early stopping after {epoch + 1} epochs; best validation loss={best_validation_loss:.6f}")
            break

    _atomic_json(args.config_out, cfg.to_dict())
    _atomic_json(args.history, {
        "schema_version": 1,
        "validation_used_for_checkpoint_selection": val_ds is not None,
        "calibration_performed": False,
        "runtime": {"device": str(device), "amp_mode": amp_mode,
                    "grad_accum_steps": args.grad_accum_steps, "compile_enabled": bool(args.compile),
                    "gradient_checkpointing": bool(cfg.gradient_checkpointing),
                    "shuffle_enabled": not args.no_shuffle},
        "training_data_sha256": _file_sha256(args.train),
        "validation_data_sha256": _file_sha256(args.validation) if args.validation else None,
        "architecture_version": cfg.architecture_version,
        "parameter_count": param_count,
        "advanced_training_fields_present": bool(train_ds.has_advanced_fields),
        "deep_svdd_center_examples": svdd_center_examples,
        "open_set_fusion_requires_fit": cfg.architecture_version >= 3,
        "epochs": history,
    })
    print(f"Saved best checkpoint atomically: {args.output}")
    print(f"Saved latest resumable checkpoint atomically: {latest_output}")
    if val_ds is None:
        print("WARNING: model is trained but unvalidated and uncalibrated; do not treat scores as production verdicts.")


if __name__ == "__main__":
    main()
