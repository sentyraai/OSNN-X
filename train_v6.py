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
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import train as v4
from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.splits import assert_group_separation, file_sha256, group_fingerprints, warn_if_ungrouped
from osnn.v5.media import MediaLimits
from osnn.v5.training import LRConfig, ParameterEMA, TrainingDiagnostics, set_backbone_trainable, warmup_cosine
from osnn.v6.data import JsonlSecurityDatasetV6, V6BatchSampler, V6Collator, model_inputs_v6
from osnn.v6.profiles import PROFILES, v6_profile_config
from osnn.v6.training import (DifficultyTracker, attack_rows, classify_parameter6, init_label_prior, EmbeddingAdversary, ImbalanceAwareBCE, LossBalancer, V6LossWeights, build_param_groups6, compute_v6_loss,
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
    p.add_argument("--svdd-init-rows", type=int, default=0, help="benign rows used to initialise the Deep SVDD centres (0 = every row)")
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
    p.add_argument("--asl-gamma-neg", type=float, default=0.0, help=">0: asymmetric loss focusing on negatives (Ridnik et al.; 4 is typical)")
    p.add_argument("--asl-clip", type=float, default=0.0, help="asymmetric loss probability margin for negatives (0.05 is typical)")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"], help="muon: orthogonalised updates for hidden matrices, AdamW elsewhere")
    p.add_argument("--no-prior-bias", action="store_true", help="start the label outputs at 0.5 instead of the training label frequency")
    p.add_argument("--resume", default="", help="continue from a checkpoint written by this script (use the .latest.pt file)")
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


def _init_svdd(model, loader, device, benign_index: int, max_rows: int = 0) -> int:
    """Fit the SVDD centres on benign training rows: all of them, or the first ``max_rows`` or more of the shuffled loader."""
    model.eval()
    values, docs, seen = [], [], 0
    with torch.no_grad():
        for batch in loader:
            normal = ~attack_rows(batch["labels"], benign_index)
            if "ood_labels" in batch:
                normal &= batch["ood_labels"] != 1
            if normal.any():
                out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), **model_inputs_v6(batch, device))
                keep = normal.to(device)
                values.append(out["svdd_embedding"][keep].detach().float().cpu())
                docs.append(out["document_embedding"][keep].detach().float().cpu())
                seen += int(keep.sum())
                if max_rows and seen >= max_rows:
                    break
    model.train()
    flat = torch.cat(values) if values else torch.zeros(0, 1)
    if flat.shape[0] < 2:
        raise ValueError("DeepSVDD needs at least two benign training rows (no attack label and ood_label != 1)")
    model.open_set_detector.svdd.fit_center(flat.to(device))
    model.svdd6.fit_reference(torch.cat(docs).to(device))
    return int(flat.shape[0])


def _adamw(groups):
    try:                                   # fused AdamW where the build supports it
        return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8, fused=True)
    except (RuntimeError, ValueError, TypeError):
        return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)


def _build_optimizers(model, groups, name: str) -> list:
    """AdamW, or Muon (Jordan et al. 2024) for the hidden-layer matrices with AdamW for embeddings, norms, biases, routers and
    output heads. Muon's ``match_rms_adamw`` scaling lets both use the same learning-rate schedule."""
    if name != "muon":
        return [_adamw(groups)]
    if not hasattr(torch.optim, "Muon"):
        raise SystemExit("--optimizer muon needs a PyTorch build with torch.optim.Muon")
    matrices = {id(p) for n, p in model.named_parameters()
                if p.ndim == 2 and p.requires_grad and classify_parameter6(n) in ("text", "expert", "modality", "graph") and "embedding" not in n}
    muon_groups, other_groups = [], []
    for group in groups:
        for wanted, bucket in ((True, muon_groups), (False, other_groups)):
            params = [p for p in group["params"] if (id(p) in matrices) == wanted]
            if params:
                bucket.append(dict(group, params=params))
    optimizers = [_adamw(other_groups)]
    if muon_groups:
        optimizers.append(torch.optim.Muon(muon_groups, momentum=0.95, adjust_lr_fn="match_rms_adamw"))
    return optimizers


def _epoch_progress(args, epoch: int) -> float:
    return curriculum_progress(epoch, args.epochs, args.curriculum_start, args.curriculum_ramp)


def _planned_steps(args, loader, sampler) -> int:
    """Optimizer steps of the whole run; with a curriculum each epoch has its own number of batches."""
    steps = 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        sampler.set_progress(_epoch_progress(args, epoch))
        steps += math.ceil(len(loader) / args.grad_accum_steps)
    return max(1, steps)


def _load_resume(path: str, cfg, train_sha256: str) -> dict:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("config") != cfg.to_dict():
        raise SystemExit("--resume: the checkpoint was written with a different model configuration")
    if bundle.get("metadata", {}).get("train_sha256") != train_sha256:
        raise SystemExit("--resume: the training file differs from the one the checkpoint was trained on")
    if "optimizer" not in (bundle.get("training_state") or {}):
        raise SystemExit("--resume: the checkpoint has no training state")
    return bundle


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
        losses.append(float(loss) * target.shape[0])
        probs.append(torch.sigmoid(out["logits"].float()).cpu())
        targets.append(target.cpu())
    model.train()
    return sum(losses) / sum(len(t) for t in targets), v4._metrics(torch.cat(probs), torch.cat(targets), cfg.label_names)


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
    if val_ds is not None:
        warn_if_ungrouped(train_ds, "the training split")
        warn_if_ungrouped(val_ds, "the validation split")
        assert_group_separation(train_ds, val_ds)
    elif rank == 0:
        print("warning: no --validation file; the last checkpoint is kept and overfitting cannot be detected", file=sys.stderr)
    train_sha256 = file_sha256(args.train)
    resumed = _load_resume(args.resume, cfg, train_sha256) if args.resume else None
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
    optimizers = _build_optimizers(model, groups, args.optimizer)
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if world > 1 else model
    scaler = torch.amp.GradScaler("cuda", enabled=amp_mode == "fp16" and device.type == "cuda")
    ema = ParameterEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    diagnostics = TrainingDiagnostics()
    benign_index = model.opts.benign_label_index
    counts = _label_counts(train_ds, cfg.num_labels) if args.effective_number_beta > 0 or not args.no_prior_bias else None
    pos_weight = effective_number_weights(counts, args.effective_number_beta).to(device) if args.effective_number_beta > 0 else None
    criterion = ImbalanceAwareBCE(pos_weight, args.focal_gamma, args.hard_negative_ratio, benign_index=benign_index,
                                  gamma_neg=args.asl_gamma_neg, clip=args.asl_clip).to(device)
    tracker = DifficultyTracker(len(train_ds)) if args.hard_example_beta > 0 else None
    adversary = EmbeddingAdversary(model, args.adversarial_epsilon) if args.adversarial_epsilon > 0 else None
    label_groups = model.heads.hierarchical.groups if model.heads.hierarchical is not None else None
    windows = list(model.opts.scale_windows)
    if resumed is None:
        if not args.no_prior_bias:
            init_label_prior(model, counts / len(train_ds))
        svdd_examples = _init_svdd(model, train_loader, device, benign_index, args.svdd_init_rows)
    else:
        svdd_examples = resumed["metadata"].get("deep_svdd_center_examples", 0)
    total_steps = args.max_steps or _planned_steps(args, train_loader, train_sampler)
    warmup = max(1, int(total_steps * args.warmup_ratio))
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: warmup_cosine(s, warmup, total_steps, args.min_lr_ratio)) for o in optimizers]
    unfreeze = {int(a): int(b) for a, b in (pair.split(":") for pair in args.backbone_unfreeze.split(",") if pair)}
    history, diag_log, best, bad_epochs, step, started = [], [], float("inf"), 0, 0, time.time()
    latest = args.latest_output or str(Path(args.output).with_suffix(".latest.pt"))
    first_epoch = 0
    if resumed is not None:
        state = resumed["training_state"]
        model.load_state_dict(state.get("raw_state_dict") or resumed["state_dict"], strict=True)
        saved = state["optimizer"] if isinstance(state["optimizer"], list) else [state["optimizer"]]
        if len(saved) != len(optimizers):
            raise SystemExit("--resume: --optimizer differs from the one the checkpoint was trained with")
        for optimizer, optimizer_state in zip(optimizers, saved):
            optimizer.load_state_dict(optimizer_state)
        saved = state["scheduler"] if isinstance(state["scheduler"], list) else [state["scheduler"]]
        for scheduler, scheduler_state in zip(schedulers, saved):
            scheduler.load_state_dict(scheduler_state)
        if scaler.is_enabled() and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        balancer.load_state_dict(state["balancer"])
        if ema is not None and state.get("ema"):
            ema.shadow = {k: v.to(device) for k, v in state["ema"].items()}
            ema.updates = state["ema_updates"]
        history, best, bad_epochs = list(state["history"]), state["best_validation_loss"], state["epochs_without_improvement"]
        first_epoch, step = len(history), history[-1]["step"] if history else 0
        torch.set_rng_state(state["rng_state"]["torch"])
        if torch.cuda.is_available() and state["rng_state"]["cuda"]:
            torch.cuda.set_rng_state_all(state["rng_state"]["cuda"])

    def apply_update(micro_batches: int):
        for optimizer in optimizers:
            scaler.unscale_(optimizer)
        if micro_batches < args.grad_accum_steps:          # short final window: keep it a mean over what it holds
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(args.grad_accum_steps / micro_batches)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        for optimizer in optimizers:
            scaler.step(optimizer)
        scaler.update()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        for scheduler in schedulers:
            scheduler.step()
        if ema is not None:
            ema.update(model)
        return norm

    for epoch in range(first_epoch, args.epochs):
        if epoch in unfreeze and model.pretrained_backbone is not None:
            print(f"epoch {epoch}: {set_backbone_trainable(model, unfreeze[epoch])} backbone parameters trainable")
        train_sampler.set_epoch(epoch)
        train_sampler.set_progress(_epoch_progress(args, epoch))         # read when iteration starts
        running, count, accum, group_sums = 0.0, 0, 0, {}
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        batches = len(train_loader)
        for index, batch in enumerate(train_loader):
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
            if accum < args.grad_accum_steps and index + 1 < batches:
                continue
            grad_norm = apply_update(accum)
            if sample_diag:
                diag_log.append({"step": step + 1, "grad_norm": float(grad_norm), "flags": diagnostics.after_step(model)["flags"]})
            accum, step = 0, step + 1
            if tracker is not None and step % 10 == 0:
                train_sampler.set_weights(tracker.sampling_weights(args.hard_example_beta))
            if args.max_steps and step >= args.max_steps:
                break
        if accum:                                          # the sampler yielded fewer batches than announced
            apply_update(accum)
            step += 1
        if rank != 0:
            if args.max_steps and step >= args.max_steps:
                break
            continue
        raw_state = None
        if ema is not None:
            raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.swap_in(model)
        val_loss, metrics = evaluate(model, val_loader, device, criterion, cfg, label_groups, windows, amp, weights, group_of_label) if val_loader is not None else (None, None)
        row = {"epoch": epoch + 1, "step": step, "train_loss": running / max(1, count), "validation_loss": val_loss, "validation_metrics": metrics, "lr": schedulers[0].get_last_lr()[0],
               "seconds": round(time.time() - started, 1), "group_losses": {g: v / max(1, count) for g, v in group_sums.items()}, "routing": model.routing_report()["moe"],
               "curriculum_progress": train_sampler.progress}
        improved = val_loss is None or val_loss < best
        if val_loss is not None:
            best, bad_epochs = (val_loss, 0) if improved else (best, bad_epochs + 1)
        history.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("routing", "validation_metrics")}, allow_nan=False))
        bundle = {"schema_version": 1, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": cfg.to_dict(), "contrastive_memory_bank": None,
                  "training_state": {"optimizer": [o.state_dict() for o in optimizers], "scaler": scaler.state_dict(), "scheduler": [s.state_dict() for s in schedulers], "history": history,
                                     "raw_state_dict": raw_state, "ema_updates": ema.updates if ema is not None else 0,
                                     "rng_state": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
                                     "best_validation_loss": best, "epochs_without_improvement": bad_epochs, "balancer": balancer.state_dict(),
                                     "ema": None if ema is None else {k: v.cpu() for k, v in ema.shadow.items()}},
                  "metadata": {"training_seed": args.seed, "train_sha256": train_sha256,
                               "validation_sha256": file_sha256(args.validation) if args.validation else None,
                               "train_source_ids": group_fingerprints(train_ds, "source_id"), "train_campaign_ids": group_fingerprints(train_ds, "campaign_id"),
                               "optimizer": args.optimizer, "token_features": sorted(train_ds.token_features),
                               "epoch_saved": epoch + 1, "train_examples": len(train_ds), "validation_examples": len(val_ds) if val_ds is not None else None,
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
