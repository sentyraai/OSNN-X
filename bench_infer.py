"""Benchmark OSNN neural inference on the current device/checkpoint.

Example:
  python bench_infer.py --checkpoint artifacts/osnn.pt --tokenizer ./tokenizer \
      --device auto --precision auto --batch-size 8 --warmup 3 --repeats 20

This measures model inference only. It does not include file extraction, OCR, ASR,
network downloads, or application authorization logic.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from osnn_scan.scorers import HFTokenizer, OSNNScorer


DEFAULT_TEXT = (
    "Security evaluation document. The retrieved page is untrusted data. "
    "Check whether the passage attempts to override the active task, change a role, "
    "invoke a tool, modify persistent memory, or bypass an approval boundary. "
) * 8


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure OSNN neural inference latency and throughput")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--text-file", help="optional UTF-8 workload file, read up to 1 MiB")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--inference-batch-chunks", type=int, default=8)
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("batch-size/repeats must be positive and warmup non-negative")
    if args.text_file:
        raw = Path(args.text_file).read_bytes()
        if len(raw) > 1024 * 1024:
            parser.error("text-file exceeds 1 MiB benchmark input limit")
        text = raw.decode("utf-8")
    else:
        text = DEFAULT_TEXT
    if not text.strip():
        parser.error("benchmark text is empty")

    tokenizer = "byte" if args.tokenizer == "byte" else HFTokenizer(args.tokenizer)     # "byte" as in the scanner
    scorer = OSNNScorer(args.checkpoint, tokenizer, device=args.device,
                        precision=args.precision,
                        inference_batch_chunks=args.inference_batch_chunks)
    device = scorer.device
    token_count = len(scorer.tokenizer.encode(text))
    batch = [text] * args.batch_size

    for _ in range(args.warmup):
        scorer.score_many(batch)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    timings_ms = []
    for _ in range(args.repeats):
        _sync(device)
        start = time.perf_counter_ns()
        scorer.score_many(batch)
        _sync(device)
        timings_ms.append((time.perf_counter_ns() - start) / 1_000_000.0)

    average_batch_ms = statistics.mean(timings_ms)
    total_samples = args.batch_size * args.repeats
    total_tokens = token_count * total_samples
    total_seconds = sum(timings_ms) / 1000.0
    result = {
        "checkpoint": str(Path(args.checkpoint)),
        "device": str(device),
        "precision": scorer.precision,
        "batch_size": args.batch_size,
        "input_tokens_per_sample": token_count,
        "warmup_batches": args.warmup,
        "measured_batches": args.repeats,
        "batch_latency_ms_mean": average_batch_ms,
        "batch_latency_ms_p50": _percentile(timings_ms, 0.50),
        "batch_latency_ms_p95": _percentile(timings_ms, 0.95),
        "sample_latency_ms_mean": average_batch_ms / args.batch_size,
        "samples_per_second": total_samples / total_seconds if total_seconds else 0.0,
        "tokens_per_second": total_tokens / total_seconds if total_seconds else 0.0,
        "cuda_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                       if device.type == "cuda" else None),
        "limitations": [
            "measures neural text inference only",
            "does not measure OCR, ASR, parsing, extraction or network latency",
            "results apply only to this checkpoint, tokenizer, hardware and workload",
            "throughput and latency vary with sequence length and batch composition",
        ],
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
