#!/usr/bin/env python3
"""v6 ablations on synthetic capability probes (CPU, tiny widths, ablation_v5 recipe: 300 steps, AdamW 3e-3, batch 16, 512 / 256 rows, disjoint seeds, 3 seeds).
These show whether a component can learn a structural rule at toy scale; they are NOT estimates of real-world detection quality, and differences inside the seed spread are not findings.
E1 local depth (12 / 24 / 32 layers + no-stabiliser control; 16 and 20 are constructed and unit-tested but not trained), E3 attention kind, E7 adaptive depth (chunk-local marker probe), E9 bf16."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from v6_common import ROOT, RowCache, aux_losses, build_v6, train_probe, v6_options

import torch  # noqa: E402

from ablation_v5 import slice_inputs  # noqa: E402
from osnn.v5.synthetic import _pad, probe_batch  # noqa: E402
from osnn.v5.training import warmup_cosine  # noqa: E402
from osnn.v6.training import V6LossWeights, exit_losses  # noqa: E402

torch.set_num_threads(1)
SEEDS = (0, 1, 2)
CACHE = RowCache(ROOT / "benchmarks/results/v6_ablation_rows.jsonl")
MARKER = [191, 192, 193, 194]


def V(_extra=None, **o):
    return lambda: build_v6(dict(_extra) if _extra else None, v6_options((), equivalent=True, **o))


def grad_report(model, probe="text_order", seed=0):
    """One backward pass at initialisation: gradient norm of the first / last local layer (signal-propagation health)."""
    batch = probe_batch(probe, 16, 500 + seed, model.config)
    model.train()
    out = model(**batch["inputs"])
    (torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][:, 1], batch["labels"]) + aux_losses(out)).backward()
    norms = [float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in layer.parameters() if p.grad is not None))) for layer in model.local_encoder.stack.layers]
    model.zero_grad(set_to_none=True)
    return {"first_layer_grad": norms[0], "last_layer_grad": norms[-1], "first_over_last": norms[0] / max(norms[-1], 1e-12)}


def run(experiment, name, make, probe="text_order", seeds=SEEDS, steps=300, with_grad=False, **kw):
    rows = []
    for seed in seeds:
        cached = CACHE.get(experiment, name, seed)
        if cached is not None:
            rows.append(cached)
            continue
        torch.manual_seed(seed)
        model = make()
        gr = grad_report(model, probe, seed) if with_grad else {}
        res, _, _ = train_probe(model, probe, seed, steps=steps, **kw)
        res.update(experiment=experiment, variant=name, nan=any(not torch.isfinite(p).all() for p in model.parameters()), **gr)
        CACHE.put(res)
        rows.append(res)
        print(f"[{experiment}] {name:62s} seed={seed} acc={res['accuracy']:.3f} auroc={res['auroc']:.3f} params={res['parameters']:,} ({res['train_seconds']}s)", flush=True)
    return rows


def marker_doc_batch(n, seed, cfg, chunks=(2, 5)):
    """Attack docs hold a 4-token marker in ONE random chunk (a chunk-local property exit heads can decide); benign docs are filler."""
    rng = random.Random(seed)
    rows, lab, mark, where = [], [], [], []
    for _ in range(n):
        length = rng.randint(*chunks) * cfg.chunk_tokens
        ids, m, positive, chunk = [rng.randint(40, 185) for _ in range(length)], [0] * length, rng.random() < 0.5, -1
        if positive:
            chunk = rng.randrange(length // cfg.chunk_tokens)
            at = chunk * cfg.chunk_tokens + rng.randint(0, cfg.chunk_tokens - len(MARKER))
            ids[at:at + 4], m[at:at + 4] = MARKER, [1] * 4
        rows.append(ids), lab.append(float(positive)), mark.append(m), where.append(chunk)
    ids, mask = _pad(rows)
    marks = torch.zeros(ids.shape)
    for i, m in enumerate(mark):
        marks[i, :len(m)] = torch.tensor(m, dtype=torch.float)
    return {"inputs": {"token_ids": ids, "attention_mask": mask}, "labels": torch.tensor(lab), "marker": marks, "chunk": torch.tensor(where)}


def e7_adaptive(seeds, steps=300):
    """Adaptive depth: clean chunks may leave the local stack early, chunks holding the marker (risky evidence) must not."""
    rows, w, name = [], V6LossWeights(), "adaptive depth (8 layers, exits every 2), marker probe with evidence supervision"
    for seed in seeds:
        cached = CACHE.get("E7", name, seed)
        if cached is not None:
            rows.append(cached)
            continue
        torch.manual_seed(seed)
        model = build_v6({"n_local_layers": 8, "max_context_tokens": 256}, v6_options((), equivalent=True, adaptive_depth=True, exit_every=2, min_depth=2, exit_max_uncertainty=0.5,
                                                                                          exit_max_risk=0.4, exit_halt_threshold=0.7))
        cfg = model.config
        train, val = marker_doc_batch(512, 1000 + seed, cfg), marker_doc_batch(256, 9000 + seed, cfg)
        opt, gen = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01), torch.Generator().manual_seed(seed)
        model.train()
        started = time.perf_counter()
        for step in range(steps):
            idx = torch.randint(0, 512, (16,), generator=gen)
            inp = {k: v[idx] for k, v in train["inputs"].items()}
            out, y = model(**inp), train["labels"][idx]
            S = inp["token_ids"].shape[1]
            ev = out["token_evidence_scores"].reshape(len(idx), -1)[:, :S]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][:, 1], y) + aux_losses(out) + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(
                ev, train["marker"][idx], reduction="none")[inp["attention_mask"] > 0].mean()
            tg = torch.zeros(len(idx), cfg.num_labels)
            tg[:, 1] = y
            ex = exit_losses(out, tg, w)
            loss = loss + sum(wt * ex[k] for k, wt in (("deep", w.exit_deep), ("distill", w.exit_distill), ("halt", w.exit_halt), ("risk", w.exit_risk)) if k in ex)
            for g in opt.param_groups:
                g["lr"] = 3e-3 * warmup_cosine(step, 20, steps, 0.1)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            full, adapt, depth, cmask, t_full, t_ad = [], [], [], [], 0.0, 0.0
            for s0 in range(0, 256, 64):
                inp = slice_inputs(val["inputs"], slice(s0, s0 + 64))
                t0 = time.perf_counter(); a = model(**inp); t_full += time.perf_counter() - t0
                t0 = time.perf_counter(); b = model(**inp, adaptive_depth=True); t_ad += time.perf_counter() - t0
                full.append(a["logits"][:, 1]), adapt.append(b["logits"][:, 1]), depth.append(b["local_depth_used"]), cmask.append(b["chunk_mask"])
        L = max(d.shape[1] for d in depth)
        pad = lambda t, v: torch.nn.functional.pad(t, (0, L - t.shape[1]), value=v)
        depth, cmask = torch.cat([pad(d, 0) for d in depth]), torch.cat([pad(m.long(), 0) for m in cmask]).bool()
        full, adapt, y = torch.cat(full), torch.cat(adapt), val["labels"]
        risky = torch.zeros_like(cmask)
        for i, c in enumerate(val["chunk"].tolist()):
            if c >= 0:
                risky[i, c] = True
        clean = cmask & ~risky & (y.unsqueeze(1) == 0)
        row = {"experiment": "E7", "variant": name, "seed": seed, "accuracy_full_depth": float(((full > 0).float() == y).float().mean()), "accuracy_adaptive": float(((adapt > 0).float() == y).float().mean()),
               "prediction_agreement": float(((full > 0) == (adapt > 0)).float().mean()), "mean_depth_all_chunks": float(depth[cmask].float().mean()),
               "mean_depth_clean_chunks": float(depth[clean].float().mean()) if clean.any() else None, "mean_depth_marker_chunks": float(depth[risky].float().mean()) if risky.any() else None,
               "early_exit_fraction": float((depth[cmask] < 8).float().mean()), "marker_chunks_that_exited_early": float(((depth < 8) & risky).sum() / risky.sum().clamp_min(1)),
               "latency_ratio_adaptive_over_full": t_ad / t_full, "max_abs_logit_change": float((full - adapt).abs().max()), "train_seconds": round(time.perf_counter() - started, 1)}
        CACHE.put(row)
        rows.append(row)
        print(f"[E7] seed={seed} {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k not in ('experiment', 'variant')})}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="E1,E3,E7,E9")
    ap.add_argument("--depths", default="12,24,32")
    args = ap.parse_args()
    for e in args.experiments.split(","):
        if e == "E1":
            adv = dict(ffn="swiglu", norm="rmsnorm", local_kv_heads=2, qk_norm=True, layerscale_init=0.1, residual_scale="depth")
            for L in [int(x) for x in args.depths.split(",")]:
                run("E1", f"local layers = {L} (pre-norm RMSNorm, LayerScale, depth-scaled residuals)", V({"n_local_layers": L}, **adv), with_grad=True)
            plain = dict(ffn="swiglu", norm="rmsnorm", local_kv_heads=2, qk_norm=True, layerscale_init=None, residual_scale="none")
            run("E1", "local layers = 32 CONTROL (no LayerScale / residual scaling)", V({"n_local_layers": 32}, **plain), with_grad=True)
        elif e == "E3":
            for name, kw in (("exact attention (reference)", {}), ("local linear (elu)", dict(local_attention="linear")),
                             ("local linear (FAVOR+ 32 features)", dict(local_attention="linear", linear_feature_map="favor", linear_features=32)),
                             ("local hybrid (every 2nd layer exact)", dict(local_attention="hybrid", hybrid_exact_every=2)),
                             ("global retrieval layers", dict(global_layers=["retrieval", "retrieval"]))):
                run("E3", name, V({"n_local_layers": 4}, **kw))
        elif e == "E7":
            e7_adaptive(SEEDS)
        elif e == "E9":
            run("E9", "fp32", V()), run("E9", "bf16 autocast (CPU)", V(), amp="bf16")
    print("done")


if __name__ == "__main__":
    main()
