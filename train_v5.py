#!/usr/bin/env python3
"""Train OSNN-X architecture v5. Usage:

    python train_v5.py --train data/train.jsonl --validation data/val.jsonl --profile base --media-root media/ \
        --output checkpoints/osnn-x-v5.pt

v1-v4 training stays in train.py (which forwards here when a v5 profile/config is requested)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import train as v4
from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.splits import assert_group_separation, file_sha256, group_fingerprints, warn_if_ungrouped
from osnn.v5.data import JsonlSecurityDatasetV5, ModalityAwareBatchSampler, V5Collator, model_inputs_v5
from osnn.v5.media import MediaLimits
from osnn.v5.profiles import PROFILES, v5_profile_config
from osnn.v5.training import (LRConfig, LossWeights, ParameterEMA, TrainingDiagnostics, build_param_groups,
                              compute_v5_loss, set_backbone_trainable, warmup_cosine)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--validation")
    p.add_argument("--config", help="v5 config JSON (architecture_version=5)")
    p.add_argument("--profile", choices=sorted(PROFILES), help="named v5 profile (alternative to --config)")
    p.add_argument("--multilingual", action="store_true", help="pretrained multilingual tokenizer+backbone as input")
    p.add_argument("--media-root")
    p.add_argument("--lenient-media", action="store_true", help="degrade unreadable media to 'missing' (recorded)")
    p.add_argument("--output", default="osnn-x-v5.pt")
    p.add_argument("--latest-output")
    p.add_argument("--history", default="osnn-x-v5-history.json")
    p.add_argument("--config-out", default="osnn-x-v5-config.json")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--layer-decay", type=float, default=0.9)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.0, help="0 disables EMA")
    p.add_argument("--amp", default="none", choices=["none", "auto", "bf16", "fp16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke runs)")
    p.add_argument("--diagnostics-every", type=int, default=0, help="record layer diagnostics every N optimizer steps")
    p.add_argument("--backbone-unfreeze", default="", help="epoch:last_n pairs, e.g. '0:0,2:2,4:6' (gradual unfreezing)")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--no-shuffle", action="store_true")
    return p


def _load_config(args) -> OSNNConfig:
    if args.config:
        cfg = OSNNConfig.from_dict(json.loads(Path(args.config).read_text()))
    elif args.profile:
        cfg = v5_profile_config(args.profile, multilingual=args.multilingual)
    else:
        raise SystemExit("train_v5.py needs --config or --profile")
    if cfg.architecture_version != 5:
        raise SystemExit("train_v5.py only trains architecture_version=5; use train.py for v1-v4")
    return cfg.validate()


def _loader(ds, cfg, args, train: bool):
    collate = V5Collator(cfg, args.media_root, MediaLimits(), strict_media=not args.lenient_media)
    sampler = ModalityAwareBatchSampler(ds, args.batch_size, shuffle=train and not args.no_shuffle, seed=args.seed)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers), sampler


def _init_svdd(model, loader, device) -> int:
    model.eval()
    values = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            normal = (batch["ood_labels"].to(device) == 0) if "ood_labels" in batch else labels[:, 0] >= 0.5
            if not normal.any():
                normal = labels[:, 0] >= 0.5
            if normal.any():
                out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                            **model_inputs_v5(batch, device))
                values.append(out["svdd_embedding"][normal].detach().float().cpu())
    model.train()
    flat = torch.cat(values) if values else torch.zeros(0, 1)
    if flat.shape[0] < 2:
        raise ValueError("v5 DeepSVDD needs at least two benign training rows (ood_label=0 or label index 0)")
    model.open_set_detector.svdd.fit_center(flat.to(device))
    return int(flat.shape[0])


@torch.no_grad()
def evaluate(model, loader, device, criterion, cfg, label_groups, windows, amp):
    model.eval()
    losses, probs, targets = [], [], []
    for batch in loader:
        target = batch["labels"].to(device)
        with v4._autocast_context(device, amp[0], amp[1]):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                        **model_inputs_v5(batch, device))
            loss, _ = compute_v5_loss(out, target, batch, cfg, v4._combined_loss, criterion, LossWeights(),
                                      label_groups, windows)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite validation loss")
        losses.append(float(loss))
        probs.append(torch.sigmoid(out["logits"].float()).cpu())
        targets.append(target.cpu())
    model.train()
    p, t = torch.cat(probs), torch.cat(targets)
    return sum(losses) / len(losses), v4._metrics(p, t, cfg.label_names)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _load_config(args)
    v4._seed_everything(args.seed, False)
    train_ds = JsonlSecurityDatasetV5(args.train, cfg)
    val_ds = JsonlSecurityDatasetV5(args.validation, cfg) if args.validation else None
    if val_ds is not None:
        warn_if_ungrouped(train_ds, "the training split")
        warn_if_ungrouped(val_ds, "the validation split")
        assert_group_separation(train_ds, val_ds)
    train_loader, train_sampler = _loader(train_ds, cfg, args, True)
    val_loader = _loader(val_ds, cfg, args, False)[0] if val_ds is not None else None
    model = build_model(cfg)
    device = v4._resolve_device(args.device, model.parameter_count())
    amp = v4._resolve_amp(args.amp, device)[:2]
    amp_mode = v4._resolve_amp(args.amp, device)[2]
    model.to(device).train()
    groups, group_report = build_param_groups(model, LRConfig(args.lr, args.weight_decay, layer_decay=args.layer_decay))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(s, warmup, total_steps, args.min_lr_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_mode == "fp16" and device.type == "cuda")
    ema = ParameterEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    diagnostics = TrainingDiagnostics()
    criterion = torch.nn.BCEWithLogitsLoss()
    label_groups = model.heads.hierarchical.groups if model.heads.hierarchical is not None else None
    windows = list(model.opts.scale_windows)
    svdd_examples = _init_svdd(model, train_loader, device) if cfg.architecture_version >= 3 else None
    unfreeze = {int(a): int(b) for a, b in (pair.split(":") for pair in args.backbone_unfreeze.split(",") if pair)}
    history, diag_log, best, bad_epochs, step, started = [], [], float("inf"), 0, 0, time.time()
    latest = args.latest_output or str(Path(args.output).with_suffix(".latest.pt"))
    for epoch in range(args.epochs):
        if epoch in unfreeze and model.pretrained_backbone is not None:
            print(f"epoch {epoch}: {set_backbone_trainable(model, unfreeze[epoch])} backbone parameters trainable")
        train_sampler.set_epoch(epoch)
        running, count, accum = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        batches = len(train_loader)
        for index, batch in enumerate(train_loader):
            target = batch["labels"].to(device)
            sample_diag = args.diagnostics_every and (step + 1) % args.diagnostics_every == 0 and accum == 0
            if sample_diag:
                diagnostics.snapshot(model)
            with v4._autocast_context(device, amp[0], amp[1]):
                out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                            **model_inputs_v5(batch, device))
                loss, comps = compute_v5_loss(out, target, batch, cfg, v4._combined_loss, criterion, LossWeights(),
                                              label_groups, windows)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            scaler.scale(loss / args.grad_accum_steps).backward()
            running, count, accum = running + float(loss.detach()), count + 1, accum + 1
            if accum < args.grad_accum_steps and index + 1 < batches:
                continue
            scaler.unscale_(optimizer)
            if accum < args.grad_accum_steps:          # short final window: keep it a mean over what it holds
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(args.grad_accum_steps / accum)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            if sample_diag:
                report = diagnostics.after_step(model)
                diag_log.append({"step": step + 1, "grad_norm": float(grad_norm), "flags": report["flags"]})
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
            accum, step = 0, step + 1
            if args.max_steps and step >= args.max_steps:
                break
        if ema is not None:
            ema.swap_in(model)
        val_loss, metrics = (evaluate(model, val_loader, device, criterion, cfg, label_groups, windows, amp)
                             if val_loader is not None else (None, None))
        row = {"epoch": epoch + 1, "step": step, "train_loss": running / max(1, count), "validation_loss": val_loss,
               "validation_metrics": metrics, "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - started, 1),
               "routing": model.routing_report()["moe"]}
        improved = val_loss is None or val_loss < best
        if val_loss is not None and improved:
            best, bad_epochs = val_loss, 0
        elif val_loss is not None:
            bad_epochs += 1
        history.append(row)
        brief = {k: v for k, v in row.items() if k not in ("routing", "validation_metrics")}
        if metrics:
            brief["validation_summary"] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        print(json.dumps(brief, allow_nan=False))
        bundle = {
            "schema_version": 1, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg.to_dict(), "contrastive_memory_bank": None,
            "training_state": {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                               "scheduler": scheduler.state_dict(), "history": history, "best_validation_loss": best,
                               "epochs_without_improvement": bad_epochs,
                               "ema": None if ema is None else {k: v.cpu() for k, v in ema.shadow.items()}},
            "metadata": {"training_seed": args.seed, "epoch_saved": epoch + 1, "train_examples": len(train_ds), "train_sha256": file_sha256(args.train),
                         "train_source_ids": group_fingerprints(train_ds, "source_id"), "train_campaign_ids": group_fingerprints(train_ds, "campaign_id"),
                         "validation_examples": len(val_ds) if val_ds is not None else None,
                         "validation_metrics": metrics, "label_names": list(cfg.label_names),
                         "torch_version": str(torch.__version__), "device": str(device), "amp_mode": amp_mode,
                         "architecture_version": 5, "parameter_count": model.parameter_count(),
                         "deep_svdd_center_examples": svdd_examples, "probability_calibrated": False,
                         "thresholds_calibrated": False, "open_set_fusion_trained": False,
                         "mil_fusion_weight": cfg.mil_fusion_weight, "provenance_schema_version": 1,
                         "agent_event_examples": bool(train_ds.has_advanced_fields),
                         "v5_param_groups": group_report, "v5_dataset_stats": train_ds.v5_stats,
                         "ema_in_weights": ema is not None, "gradient_checkpointing": bool(cfg.gradient_checkpointing),
                         "pretrained_backbone_configured": bool(cfg.pretrained_backbone_name)}}
        v4._atomic_checkpoint(latest, bundle)
        if improved:
            v4._atomic_checkpoint(args.output, bundle)
        if ema is not None:
            ema.swap_out(model)
        if val_loader is not None and bad_epochs >= args.patience:
            print(f"early stop after {epoch + 1} epochs")
            break
        if args.max_steps and step >= args.max_steps:
            break
    model.eval()
    first = next(iter(train_loader))
    layer = diagnostics.layer_report(model, first["input_ids"].to(device), first["attention_mask"].to(device))
    Path(args.config_out).write_text(json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n")
    Path(args.history).write_text(json.dumps({"schema_version": 1, "history": history, "diagnostics": diag_log,
                                              "layer_report": layer, "param_groups": group_report}, indent=2,
                                             allow_nan=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
