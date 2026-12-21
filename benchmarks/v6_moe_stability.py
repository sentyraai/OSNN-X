#!/usr/bin/env python3
"""Why did the v5 unified MoE sometimes stay at chance (v5 ablation report: ``v5_min + unified MoE`` seed 0 = 0.527, seed 1 = 1.000, two seeds)?
Protocol (text_order probe, 300 steps, ablation_v5 recipe, SYNTHETIC): (1) re-run the v5 recipe on the v5 stack and on the v6 stack in v5-equivalent mode over many seeds; (2) record the MoE-output /
input RMS ratio at step 0; (3) v6 MoE and single-factor ablations; (4) a learning-rate stress test (3x and 10x). A run 'fails' if validation accuracy < 0.7 (chance = 0.5)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from v6_common import ROOT, RowCache, build_v6, train_probe, v6_options

import torch  # noqa: E402

from ablation_v5 import MOE, build, v5  # noqa: E402

torch.set_num_threads(1)
FAIL = 0.7
CACHE = RowCache(ROOT / "benchmarks/results/v6_moe_stability_rows.jsonl")


class Probe:
    def __init__(self, model):
        self.ratios, self.handles = [], [m.register_forward_hook(self._hook) for m in (getattr(model, "chunk_moe", None),) if m is not None]

    def _hook(self, module, inputs, out):
        x, y = inputs[0], out[0]
        self.ratios.append(float(y.float().pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt().clamp_min(1e-9)))

    def close(self):
        [h.remove() for h in self.handles]


def run(name, make, seeds, steps, lr=3e-3):
    rows = []
    for seed in seeds:
        cached = CACHE.get("MOE", name, seed)
        if cached is not None:
            rows.append(cached)
            continue
        torch.manual_seed(seed)
        model = make()
        probe = Probe(model)
        res, _, _ = train_probe(model, "text_order", seed, steps=steps, curve_every=50, lr=lr)
        res.update(experiment="MOE", variant=name, moe_to_input_rms_first=probe.ratios[:1], failed=res["accuracy"] < FAIL)
        probe.close()
        CACHE.put(res)
        rows.append(res)
        print(f"{name:70s} seed={seed} acc={res['accuracy']:.3f} ({res['train_seconds']}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/v6_moe_stability.json"))
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    levels = ["chunk", "specialist", "output"]
    v5_make = lambda **o: (lambda: build("v5", {}, v5(**o)[2], "text_order"))
    v6 = lambda **o: (lambda: build_v6(None, v6_options((), equivalent=True, **o)))
    moe6 = dict(moe_impl="v6", moe_levels=levels)
    arms = [("v5 min, no MoE", v5_make(), range(5)), ("v5 min + unified MoE (v5 implementation)", v5_make(**MOE), range(10)),
            ("v6 stack, v5-equivalent + unified MoE", v6(moe_levels=MOE["moe_levels"]), range(5)), ("v6 MoE (all pieces)", v6(**moe6), range(10)),
            ("v6 MoE, output gate initialised to 1 (no identity start)", v6(**moe6, moe_output_scale_init=1.0), range(5)),
            ("v6 MoE, no overflow recovery", v6(**moe6, overflow_recovery=False), range(5)), ("v6 MoE, linear router (no cosine)", v6(**moe6, router_semantic=False), range(5))]
    rows = []
    for name, make, seeds in arms:
        rows += run(name, make, seeds, args.steps)
    for lr in (1e-2, 3e-2):                                   # stability margin: the same recipe with 3x / 10x the learning rate
        for name, make, _ in (arms[1], arms[3]):
            rows += run(f"{name} @ lr={lr:g}", make, range(4), args.steps, lr)
    Path(args.out).write_text(json.dumps({"probe": "text_order", "steps": args.steps, "fail_threshold": FAIL, "rows": rows}, indent=1, default=str))
    print("done")


if __name__ == "__main__":
    main()
