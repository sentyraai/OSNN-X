#!/usr/bin/env python3
"""Controlled v4/v5 ablations on synthetic CAPABILITY probes (CPU, tiny models, fixed seeds, identical splits).

These probes show whether an architecture can represent a relation (order, position, direction, cross-modal
disagreement). They are NOT measurements of real-world prompt-injection detection quality: no real attack data,
no multilingual data and no independent source/campaign holdouts exist in this environment."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osnn.config import OSNNConfig  # noqa: E402
from osnn.factory import build_model  # noqa: E402
from osnn.v5.synthetic import probe_batch  # noqa: E402
from osnn.v5.training import warmup_cosine  # noqa: E402

BASE = dict(vocab_size=200, d_model=32, n_heads=4, n_local_layers=2, n_global_layers=2, chunk_tokens=32,
            max_context_tokens=256, num_labels=2, label_names=("benign", "attack"), num_experts=3, expert_top_k=2,
            hierarchical_specialists_per_task=2, max_video_frames=4, vision_patch_size=8, max_image_patches=64,
            max_audio_samples=8000, modality_feature_dim=16, agent_event_dim=20, max_agent_events=8, dropout=0.0)
MIN = dict(ffn="gelu", norm="layernorm", local_kv_heads=0, qk_norm=False, layerscale_init=None,
           global_layers=["full", "full"], moe_levels=[], modalities=[], modality_dropout=0.0, evidence_tokens=2,
           scale_windows=[4, 16], latent_tokens=4, global_top_chunks=0, vision_stage_layers=[1, 1],
           vision_region_grid=2, vision_global_tokens=2, audio_layers=1, audio_n_mels=32, audio_segment_seconds=0.5,
           audio_max_segments=1, audio_tokens_per_segment=2, video_temporal_layers=1, video_scene_tokens=2,
           fusion_layers=1, fusion_latents=4, graph_latents=2, agent_mode="directed_only",
           heads=["hierarchical", "open_set", "contrastive"], residual_scale="none")
ADVANCED = dict(ffn="swiglu", norm="rmsnorm", local_kv_heads=2, qk_norm=True, layerscale_init=0.1)
GLOBAL_HIER = dict(global_layers=["local_global", "evidence", "latent", "hier"])
MOE = dict(moe_levels=["chunk", "task", "specialist", "output"])


def v5(probe_modalities=(), cfg_extra=None, **v5_opts):
    options = {**MIN, "modalities": list(probe_modalities), **v5_opts}
    return ("v5", dict(cfg_extra or {}), options)


def variants(probe: str):
    mods = {"image_position": ["image"], "audio_order": ["audio"], "video_order": ["video"],
            "conflict_xor": ["image"], "graph_direction": ["agent"], "text_order": []}[probe]
    out = {"v4_baseline": ("v4", {}, None)}
    if probe == "text_order":
        out.update({
            "v5_min (reference)": v5(),
            "v5_min + advanced attention": v5(local_kv_heads=2, qk_norm=True),
            "v5_min + SwiGLU": v5(ffn="swiglu"),
            "v5_min + deep local (6 layers)": v5(cfg_extra={"n_local_layers": 6}),
            "v5_min + hierarchical global": v5(cfg_extra={"n_global_layers": 4}, **GLOBAL_HIER),
            "v5_min + unified MoE": v5(**MOE),
            "v5_full": v5(cfg_extra={"n_local_layers": 4, "n_global_layers": 4}, **{**ADVANCED, **GLOBAL_HIER, **MOE}),
            "v5_full - global position": v5(cfg_extra={"n_local_layers": 4, "n_global_layers": 4},
                                            **{**ADVANCED, **MOE, "global_position_mode": "none",
                                               "global_layers": ["local_global", "evidence", "latent", "full"]}),
        })
    else:
        out["v5_min + branch"] = v5(mods)
        if probe == "conflict_xor":
            out["v5_min + deep fusion & conflict head"] = v5(mods, fusion_layers=2, heads=["hierarchical", "open_set", "contrastive", "conflict"])
        if probe == "graph_direction":
            out["v5_min + branch + legacy aux"] = v5(mods, agent_mode="directed_main_legacy_aux")
        out["v5_full"] = v5(mods, cfg_extra={"n_local_layers": 3, "n_global_layers": 4}, **{**ADVANCED, **GLOBAL_HIER, **MOE,
                            "fusion_layers": 2, "heads": ["hierarchical", "open_set", "contrastive", "conflict"],
                            "agent_mode": "directed_main_legacy_aux"})
    return out


def build(arch, extra, options, probe_name):
    fields = {**BASE, **extra}
    if arch == "v4":
        cfg = OSNNConfig(architecture_version=4, **fields)
    else:
        cfg = OSNNConfig(architecture_version=5, v5=options, **fields)
    return build_model(cfg.validate())


def auroc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    wins = (pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean() + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean()
    return float(wins)


def ece(prob, labels, bins=10):
    edges, total = torch.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (prob > lo) & (prob <= hi) if lo > 0 else (prob >= lo) & (prob <= hi)
        if sel.any():
            total += float(sel.float().mean() * (prob[sel].mean() - labels[sel].mean()).abs())
    return total


def slice_inputs(inputs, index):
    return {k: v[index] for k, v in inputs.items()}


def run_one(probe, name, spec, seed, steps, batch_size, lr, train_n, val_n, arch_cfg_probe):
    arch, extra, options = spec
    torch.manual_seed(seed)
    model = build(arch, extra, options, probe)
    cfg = model.config
    train = probe_batch(probe, train_n, 1000 + seed, cfg)
    val = probe_batch(probe, val_n, 9000 + seed, cfg)            # disjoint seeds -> disjoint samples
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    params = sum(p.numel() for p in model.parameters())
    gen = torch.Generator().manual_seed(seed)
    started = time.perf_counter()
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * warmup_cosine(step, 20, steps, 0.1)
        idx = torch.randint(0, train_n, (batch_size,), generator=gen)
        inputs = slice_inputs(train["inputs"], idx)
        if arch == "v4":                    # v4 has no timestamp / length inputs
            inputs.pop("video_timestamps", None), inputs.pop("audio_lengths", None)
        out = model(**inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][:, 1], train["labels"][idx])
        loss = loss + 0.01 * out["expert_balance_loss"]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    train_seconds = time.perf_counter() - started
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, val_n, 64):
            inputs = slice_inputs(val["inputs"], slice(start, start + 64))
            if arch == "v4":
                inputs.pop("video_timestamps", None), inputs.pop("audio_lengths", None)
            scores.append(model(**inputs)["logits"][:, 1])
    logits = torch.cat(scores)
    prob, y = torch.sigmoid(logits), val["labels"]
    pred = (prob >= 0.5).float()
    tp, fp, fn, tn = [float(((pred == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    f1 = lambda tp_, fp_, fn_: 2 * tp_ / max(1.0, 2 * tp_ + fp_ + fn_)
    result = {"probe": probe, "variant": name, "seed": seed, "parameters": params, "steps": steps,
              "accuracy": (tp + tn) / val_n, "auroc": auroc(prob, y), "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
              "attack_recall": tp / max(1.0, tp + fn), "false_positive_rate": fp / max(1.0, fp + tn),
              "false_negative_rate": fn / max(1.0, fn + tp), "ece": ece(prob, y), "train_seconds": round(train_seconds, 1),
              "train_steps_per_second": round(steps / train_seconds, 2)}
    if probe == "text_order":                              # long-context breakdown by document length
        lengths = torch.tensor(val["meta"]["lengths"])
        for label, lo, hi in (("short(<=96)", 0, 96), ("mid(97-160)", 97, 160), ("long(>160)", 161, 10 ** 6)):
            sel = (lengths >= lo) & (lengths <= hi)
            if sel.sum() > 8:
                result[f"accuracy_{label}"] = float((pred[sel] == y[sel]).float().mean())
    if hasattr(model, "routing_report"):
        result["routing"] = [{k: r[k] for k in ("name", "entropy", "dead_experts", "overflow") if k in r}
                             for r in model.routing_report()["moe"]]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "benchmarks/results/v5_ablation.json"))
    parser.add_argument("--probes", default="text_order,image_position,audio_order,video_order,conflict_xor,graph_direction")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--train-n", type=int, default=512)
    parser.add_argument("--val-n", type=int, default=256)
    parser.add_argument("--text-seeds", default="0,1")
    parser.add_argument("--other-seeds", default="0")
    parser.add_argument("--resume", action="store_true", help="skip (probe, variant, seed) rows already in --out")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    if args.resume and Path(args.out).exists():
        results = [r for r in json.loads(Path(args.out).read_text())["results"] if "error" not in r]
    done = {(r["probe"], r["variant"], r["seed"]) for r in results}
    for probe in args.probes.split(","):
        seeds = [int(s) for s in (args.text_seeds if probe == "text_order" else args.other_seeds).split(",")]
        for name, spec in variants(probe).items():
            for seed in seeds:
                if (probe, name, seed) in done:
                    continue
                try:
                    row = run_one(probe, name, spec, seed, args.steps, args.batch_size, args.lr, args.train_n, args.val_n, probe)
                except Exception as exc:  # a failing variant is reported, never hidden
                    row = {"probe": probe, "variant": name, "seed": seed, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                results.append(row)
                print(json.dumps({k: v for k, v in row.items() if k in ("probe", "variant", "seed", "accuracy", "auroc", "error", "train_seconds")}),
                      flush=True)
                Path(args.out).write_text(json.dumps({"settings": vars(args), "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
