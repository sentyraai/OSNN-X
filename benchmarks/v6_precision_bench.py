#!/usr/bin/env python3
"""Compare v6 inference precision on the target device.

This benchmark measures the model forward only (not tokenisation, scanner rules,
file decoding, media extraction, or multi-view preprocessing). Run it on the
actual deployment hardware before choosing a precision policy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from osnn.factory import build_model
from osnn.v6.profiles import PROFILES, v6_profile_config


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run(model, ids, device, precision):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            return model(ids)


def _metrics(model, ids, device, precision, warmup, repeats):
    for _ in range(warmup):
        _run(model, ids, device, precision)
    _sync(device)
    values = []
    output = None
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        output = _run(model, ids, device, precision)
        _sync(device)
        values.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    median = statistics.median(values)
    return {
        "precision": precision,
        "median_ms": median,
        "p90_ms": p90,
        "tokens_per_second": ids.numel() / (median / 1000.0),
        "samples_ms": values,
    }, output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="edge")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("all", "fp32", "bf16", "fp16"), default="all")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()
    if min(args.tokens, args.batch_size, args.threads, args.repeats) <= 0 or args.warmup < 0:
        parser.error("tokens, batch-size, threads, and repeats must be positive; warmup cannot be negative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("this CUDA device does not support BF16")
    if args.precision == "bf16" and device.type not in ("cpu", "cuda"):
        parser.error("BF16 is supported only on CPU/CUDA")
    if args.precision == "fp16" and device.type != "cuda":
        parser.error("FP16 is supported only on CUDA")

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cfg = v6_profile_config(args.profile)
    cfg.vocab_size = min(cfg.vocab_size, 32000)
    model = build_model(cfg).to(device).eval()
    ids = torch.randint(10, cfg.vocab_size, (args.batch_size, args.tokens), device=device)
    if args.precision == "all":
        precisions = ("fp32", "bf16", "fp16")
    elif args.precision == "fp32":
        precisions = ("fp32",)
    else:
        precisions = ("fp32", args.precision)   # always include an FP32 reference for deltas
    if device.type != "cuda":
        precisions = tuple(p for p in precisions if p != "fp16")
    rows, baseline = [], None
    for precision in precisions:
        if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            continue
        row, output = _metrics(model, ids, device, precision, args.warmup, args.repeats)
        if precision == "fp32":
            baseline = output
        if baseline is not None and precision != "fp32":
            for key in ("logits", "open_set_logits", "p_attack", "p_novel"):
                if key in baseline and key in output:
                    a, b = baseline[key].float(), output[key].float()
                    row.setdefault("delta_vs_fp32", {})[key] = {
                        "max_abs": float((a - b).abs().max()),
                        "mean_abs": float((a - b).abs().mean()),
                        "relative_l2": float((a - b).norm() / a.norm().clamp_min(1e-9)),
                    }
            if "verdict_state" in baseline and "verdict_state" in output:
                row.setdefault("delta_vs_fp32", {})["verdict_state_changed_fraction"] = float(
                    (baseline["verdict_state"] != output["verdict_state"]).float().mean()
                )
        rows.append(row)

    result = {
        "profile": args.profile,
        "parameters": model.parameter_count(),
        "device": str(device),
        "torch": torch.__version__,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "tokens_per_row": args.tokens,
        "benchmark_scope": "model_forward_only_not_end_to_end_scanner",
        "calibration_warning": "Thresholds and calibrated verdicts must be fitted with the same precision used for inference.",
        "results": rows,
    }
    rendered = json.dumps(result, indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
