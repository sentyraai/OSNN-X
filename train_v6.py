#!/usr/bin/env python3
"""Train OSNN-X architecture v6. Usage:

    python train_v6.py --train data/train.jsonl --validation data/val.jsonl --profile v6-base --output checkpoints/osnn-x-v6.pt
    torchrun --nproc_per_node=4 train_v6.py ... --distributed

Adds to the v5 trainer: the eight-group loss (lambda_1..lambda_8 via --loss-weights), adaptive loss weighting (--balancer fixed|uncertainty|gradnorm), class-imbalance handling
(effective-number weights, focal, hard-negative mining), curriculum and difficult-example sampling, FGSM embedding adversary + consistency loss, fused AdamW, EMA, AMP and gradient
accumulation. v1-v5 training stays in train.py / train_v5.py (train.py forwards here for v6 profiles / configs)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import train as v4
from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.v5.media import MediaLimits
from osnn.v5.training import LRConfig, ParameterEMA, TrainingDiagnostics, set_backbone_trainable, warmup_cosine
from osnn.v6.data import JsonlSecurityDatasetV6, V6BatchSampler, V6Collator, model_inputs_v6
from osnn.v6.profiles import PROFILES, v6_profile_config
from osnn.v6.training import (DifficultyTracker, EmbeddingAdversary, ImbalanceAwareBCE, LossBalancer, V6LossWeights, build_param_groups6, compute_v6_loss,
                              curriculum_progress, effective_number_weights, group_losses, static_difficulty)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--validation")
    p.add_argument("--config", help="v6 config JSON (architecture_version=6)")
    p.add_argument("--profile", choices=sorted(f"v6-{n}" for n in PROFILES) + sorted(PROFILES), help="named v6 profile")
    p.add_argument("--multilingual", action="store_true")
    p.add_argument("--media-root")
    p.add_argument("--lenient-media", action="store_true")
    p.add_argument("--output", default="osnn-x-v6.pt")
    p.add_argument("--latest-output")
    p.add_argument("--history", default="osnn-x-v6-history.json")
    p.add_argument("--config-out", default="osnn-x-v6-config.json")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--layer-decay", type=float, default=0.9, help="layer-wise learning-rate decay (1.0 disables)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--amp", default="none", choices=["none", "auto", "bf16", "fp16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--diagnostics-every", type=int, default=0)
    p.add_argument("--backbone-unfreeze", default="")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--loss-weights", default="", help="JSON object of V6LossWeights fields (lambda_1..lambda_8 and per-term weights)")
    p.add_argument("--balancer", default="fixed", choices=["fixed", "uncertainty", "gradnorm"])
    p.add_argument("--gradnorm-every", type=int, default=10)
    p.add_argument("--focal-gamma", type=float, default=0.0)
    p.add_argument("--hard-negative-ratio", type=float, default=0.0, help="fraction of benign rows up-weighted by online mining")
    p.add_argument("--effective-number-beta", type=float, default=0.0, help=">0: class-balanced positive weights (Cui et al.)")
    p.add_argument("--curriculum-start", type=float, default=1.0, help="<1: start on the easiest fraction of rows")
    p.add_argument("--curriculum-ramp", type=float, default=0.5)
    p.add_argument("--hard-example-beta", type=float, default=0.0, help=">0: resample rows with weight ~ EMA-loss^beta")
    p.add_argument("--adversarial-epsilon", type=float, default=0.0, help=">0: FGSM embedding view + consistency loss")
    p.add_argument("--group-map", default="", help="JSON list: expert group per label (-1 = none) for weak routing supervision")
    p.add_argument("--distributed", action="store_true", help="wrap the model in DistributedDataParallel (needs torchrun env)")
    return p


def _load_config(args) -> OSNNConfig:
    if args.config:
        cfg = OSNNConfig.from_dict(json.loads(Path(args.config).read_text()))
    elif args.profile:
        cfg = v6_profile_config(args.profile.replace("v6-", ""), multilingual=args.multilingual)
    else:
        raise SystemExit("train_v6.py needs --config or --profile")
    if cfg.architecture_version != 6:
        raise SystemExit("train_v6.py only trains architecture_version=6")
    return cfg.validate()


def _label_counts(ds, num_labels: int) -> torch.Tensor:
    counts = torch.zeros(num_labels)
    for i in range(len(ds)):
        counts += ds[i][1]
    return counts


def _init_svdd(model, loader, device) -> int:
    model.eval()
    values, docs = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            normal = (batch["ood_labels"].to(device) == 0) if "ood_labels" in batch else labels[:, 0] >= 0.5
            if not normal.any():
                normal = labels[:, 0] >= 0.5
            if normal.any():
                out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), **model_inputs_v6(batch, device))
                values.append(out["svdd_embedding"][normal].detach().float().cpu())
                docs.append(out["document_embedding"][normal].detach().float().cpu())
    model.train()
    flat = torch.cat(values) if values else torch.zeros(0, 1)
    if flat.shape[0] < 2:
        raise ValueError("DeepSVDD needs at least two benign training rows (ood_label=0 or label index 0)")
    model.open_set_detector.svdd.fit_center(flat.to(device))
    model.svdd6.fit_reference(torch.cat(docs).to(device))
    return int(flat.shape[0])


def _loader(ds, cfg, args, train: bool, rank: int = 0, world: int = 1, difficulty=None):
    collate = V6Collator(cfg, args.media_root, MediaLimits(), strict_media=not args.lenient_media)
    sampler = V6BatchSampler(ds, args.batch_size, shuffle=train and not args.no_shuffle, seed=args.seed, difficulty=difficulty if train and args.curriculum_start < 1.0 else None)
    if world > 1:
        class Shard(torch.utils.data.Sampler):
            def __init__(self, base):
                self.base = base

            def set_epoch(self, e):
                self.base.set_epoch(e)

            def __iter__(self):
                b = list(iter(self.base))
                return iter(b[:(len(b) // world) * world][rank::world])

            def __len__(self):
                return len(self.base._batches()) // world
        return DataLoader(ds, batch_sampler=Shard(sampler), collate_fn=collate, num_workers=args.workers), sampler
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers), sampler


@torch.no_grad()
def evaluate(model, loader, device, criterion, cfg, label_groups, windows, amp, weights, group_of_label):
    model.eval()
    losses, probs, targets = [], [], []
    balancer = LossBalancer(weights, "fixed")
    for batch in loader:
        target = batch["labels"].to(device)
        with v4._autocast_context(device, amp[0], amp[1]):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), **model_inputs_v6(batch, device))
            terms, _ = compute_v6_loss(out, target, batch, cfg, criterion, weights, label_groups, group_of_label, windows)
            loss, _ = balancer(group_losses(terms))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite validation loss")
        losses.append(float(loss))
        probs.append(torch.sigmoid(out["logits"].float()).cpu())
        targets.append(target.cpu())
    model.train()
    return sum(losses) / len(losses), v4._metrics(torch.cat(probs), torch.cat(targets), cfg.label_names)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _load_config(args)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if args.distributed or world > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        world, rank = dist.get_world_size(), dist.get_rank()
    v4._seed_everything(args.seed + rank, False)
    weights = V6LossWeights.from_dict(json.loads(args.loss_weights) if args.loss_weights else None)
    group_of_label = torch.tensor(json.loads(args.group_map)) if args.group_map else None
    train_ds = JsonlSecurityDatasetV6(args.train, cfg)
    val_ds = JsonlSecurityDatasetV6(args.validation, cfg) if args.validation else None
    difficulty = static_difficulty(train_ds) if args.curriculum_start < 1.0 else None
    train_loader, train_sampler = _loader(train_ds, cfg, args, True, rank, world, difficulty)
    val_loader = _loader(val_ds, cfg, args, False)[0] if val_ds is not None and rank == 0 else None
    model = build_model(cfg)
    device = v4._resolve_device(args.device, model.parameter_count())
    amp, amp_mode = v4._resolve_amp(args.amp, device)[:2], v4._resolve_amp(args.amp, device)[2]
    model.to(device).train()
    model.combiner.requires_grad_(False)                      # fitted post hoc (calibration), never by SGD
    lr_cfg = LRConfig(args.lr, args.weight_decay, layer_decay=args.layer_decay)
    lr_cfg.multipliers["router"] = model.opts.router_lr_multiplier          # routers learn more slowly (default 0.5)
    groups, group_report = build_param_groups6(model, lr_cfg)
    balancer = LossBalancer(weights, args.balancer).to(device)
    if args.balancer == "uncertainty":
        groups.append({"params": [balancer.log_var], "lr": args.lr, "weight_decay": 0.0, "group": "balancer", "layer_scale": 1.0})
    try:                                   # fused AdamW (CPU and CUDA): measured faster than the foreach implementation on CPU
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8, fused=True)
    except (RuntimeError, ValueError, TypeError):
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if world > 1 else model
    total_steps = args.max_steps or max(1, len(train_loader) // args.grad_accum_steps) * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(s, warmup, total_steps, args.min_lr_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_mode == "fp16" and device.type == "cuda")
    ema = ParameterEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    diagnostics = TrainingDiagnostics()
    pos_weight = effective_number_weights(_label_counts(train_ds, cfg.num_labels), args.effective_number_beta).to(device) if args.effective_number_beta > 0 else None
    criterion = ImbalanceAwareBCE(pos_weight, args.focal_gamma, args.hard_negative_ratio).to(device)
    tracker = DifficultyTracker(len(train_ds)) if args.hard_example_beta > 0 else None
    adversary = EmbeddingAdversary(model, args.adversarial_epsilon) if args.adversarial_epsilon > 0 else None
    label_groups = model.heads.hierarchical.groups if model.heads.hierarchical is not None else None
    windows = list(model.opts.scale_windows)
    svdd_examples = _init_svdd(model, train_loader, device)
    unfreeze = {int(a): int(b) for a, b in (pair.split(":") for pair in args.backbone_unfreeze.split(",") if pair)}
    history, diag_log, best, bad_epochs, step, started = [], [], float("inf"), 0, 0, time.time()
    latest = args.latest_output or str(Path(args.output).with_suffix(".latest.pt"))
    for epoch in range(args.epochs):
        if epoch in unfreeze and model.pretrained_backbone is not None:
            print(f"epoch {epoch}: {set_backbone_trainable(model, unfreeze[epoch])} backbone parameters trainable")
        train_sampler.set_epoch(epoch)
        running, count, accum, group_sums = 0.0, 0, 0, {}
        optimizer.zero_grad(set_to_none=True)
        for batch in train_loader:
            train_sampler.set_progress(curriculum_progress(step, total_steps, args.curriculum_start, args.curriculum_ramp))
            target = batch["labels"].to(device)
            sample_diag = args.diagnostics_every and (step + 1) % args.diagnostics_every == 0 and accum == 0
            if sample_diag:
                diagnostics.snapshot(model)
            other = None
            if adversary is not None:
                other = adversary.view({"token_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device), **model_inputs_v6(batch, device)}, target,
                                       lambda o, t: criterion(o["logits"].float(), t))
            with v4._autocast_context(device, amp[0], amp[1]):
                out = net(batch["input_ids"].to(device), batch["attention_mask"].to(device), **model_inputs_v6(batch, device))
                terms, _ = compute_v6_loss(out, target, batch, cfg, criterion, weights, label_groups, group_of_label, windows, other_view=other, svdd6=model.svdd6, conflict_module=model.conflict)
                glosses = group_losses(terms)
                if args.balancer == "gradnorm" and step % max(1, args.gradnorm_every) == 0 and accum == 0:
                    balancer.gradnorm_update(glosses, out["document_embedding"])
                loss, parts = balancer(glosses)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            if tracker is not None and "example_index" in batch:
                tracker.update(batch["example_index"], criterion.per_sample(out["logits"], target))
            scaler.scale(loss / args.grad_accum_steps).backward()
            running, count, accum = running + float(loss.detach()), count + 1, accum + 1
            for g, v in parts.items():
                group_sums[g] = group_sums.get(g, 0.0) + float(v)
            if accum < args.grad_accum_steps:
                continue
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            if sample_diag:
                diag_log.append({"step": step + 1, "grad_norm": float(grad_norm), "flags": diagnostics.after_step(model)["flags"]})
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
            accum, step = 0, step + 1
            if tracker is not None and step % 10 == 0:
                train_sampler.set_weights(tracker.sampling_weights(args.hard_example_beta))
            if args.max_steps and step >= args.max_steps:
                break
        if rank != 0:
            if args.max_steps and step >= args.max_steps:
                break
            continue
        if ema is not None:
            ema.swap_in(model)
        val_loss, metrics = evaluate(model, val_loader, device, criterion, cfg, label_groups, windows, amp, weights, group_of_label) if val_loader is not None else (None, None)
        row = {"epoch": epoch + 1, "step": step, "train_loss": running / max(1, count), "validation_loss": val_loss, "validation_metrics": metrics, "lr": scheduler.get_last_lr()[0],
               "seconds": round(time.time() - started, 1), "group_losses": {g: v / max(1, count) for g, v in group_sums.items()}, "routing": model.routing_report()["moe"],
               "curriculum_progress": train_sampler.progress}
        improved = val_loss is None or val_loss < best
        if val_loss is not None:
            best, bad_epochs = (val_loss, 0) if improved else (best, bad_epochs + 1)
        history.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("routing", "validation_metrics")}, allow_nan=False))
        bundle = {"schema_version": 1, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": cfg.to_dict(), "contrastive_memory_bank": None,
                  "training_state": {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict(), "history": history,
                                     "best_validation_loss": best, "epochs_without_improvement": bad_epochs, "balancer": balancer.state_dict(),
                                     "ema": None if ema is None else {k: v.cpu() for k, v in ema.shadow.items()}},
                  "metadata": {"training_seed": args.seed, "epoch_saved": epoch + 1, "train_examples": len(train_ds), "validation_examples": len(val_ds) if val_ds is not None else None,
                               "validation_metrics": metrics, "label_names": list(cfg.label_names), "torch_version": str(torch.__version__), "device": str(device), "amp_mode": amp_mode,
                               "architecture_version": 6, "parameter_count": model.parameter_count(), "deep_svdd_center_examples": svdd_examples, "probability_calibrated": False,
                               "thresholds_calibrated": False, "open_set_fusion_trained": False, "verdict_calibrated": False, "mil_fusion_weight": cfg.mil_fusion_weight,
                               "provenance_schema_version": 1, "agent_event_examples": bool(train_ds.has_advanced_fields), "v6_param_groups": group_report,
                               "v6_loss_weights": weights.__dict__, "v6_balancer": args.balancer, "world_size": world, "ema_in_weights": ema is not None,
                               "gradient_checkpointing": bool(cfg.gradient_checkpointing), "pretrained_backbone_configured": bool(cfg.pretrained_backbone_name)}}
        v4._atomic_checkpoint(latest, bundle)
        if improved:
            v4._atomic_checkpoint(args.output, bundle)
        if ema is not None:
            ema.swap_out(model)
        if (val_loader is not None and bad_epochs >= args.patience) or (args.max_steps and step >= args.max_steps):
            break
    if rank == 0:
        model.eval()
        first = next(iter(train_loader))
        layer = diagnostics.layer_report(model, first["input_ids"].to(device), first["attention_mask"].to(device))
        Path(args.config_out).write_text(json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n")
        Path(args.history).write_text(json.dumps({"schema_version": 1, "history": history, "diagnostics": diag_log, "layer_report": layer, "param_groups": group_report},
                                                 indent=2, allow_nan=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
