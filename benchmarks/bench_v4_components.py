"""Small CPU/GPU smoke benchmark for same-width v3 and v4 inference.

This is a reproducible plumbing benchmark, not a production performance claim.
Run: python benchmarks/bench_v4_components.py --device cpu --repeats 30
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import resource
from pathlib import Path

import torch

from osnn import OSNNConfig, OSNNSecurityModel


def benchmark(model, ids, mask, device, warmup: int, repeats: int) -> dict:
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(ids, mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(ids, mask)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(samples)
    def percentile(p):
        index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
        return ordered[index]
    return {
        "latency_ms_mean": statistics.mean(samples),
        "latency_ms_p50": percentile(0.50),
        "latency_ms_p95": percentile(0.95),
        "latency_ms_p99": percentile(0.99),
        "throughput_documents_per_second": 1000.0 / statistics.mean(samples),
        "repeats": repeats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", default="benchmarks/v4-smoke-benchmark.json")
    args = parser.parse_args()
    if min(args.batch_size, args.tokens, args.repeats) <= 0 or args.warmup < 0:
        parser.error("batch-size, tokens and repeats must be positive; warmup must be non-negative")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.manual_seed(17)
    cfg_args = dict(vocab_size=128, d_model=32, n_local_layers=1, n_global_layers=1,
                    n_heads=4, ff_multiplier=2, dropout=0.0, chunk_tokens=8,
                    max_context_tokens=max(32, args.tokens), num_labels=6,
                    label_names=("benign", "injection", "jailbreak", "exfiltration",
                                 "privilege_escalation", "uncertain"),
                    modality_feature_dim=12, behavior_layers=1, num_experts=2,
                    expert_top_k=1, provenance_node_dim=26, max_provenance_nodes=8,
                    open_set_embedding_dim=16, max_agent_events=8, max_modality_tokens=4,
                    max_image_patches=64, vision_patch_size=8, max_audio_samples=4096,
                    max_video_frames=4, hierarchical_specialists_per_task=2,
                    hierarchical_task_top_k=2, hierarchical_specialist_top_k=1,
                    cross_batch_memory_size=8)
    ids = torch.randint(0, 128, (args.batch_size, args.tokens), device=device)
    mask = torch.ones_like(ids)
    results = {}
    for version in (3, 4):
        cfg = OSNNConfig(**cfg_args, architecture_version=version)
        build_started = time.perf_counter()
        model = OSNNSecurityModel(cfg).to(device)
        build_ms = (time.perf_counter() - build_started) * 1000.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        results[f"v{version}"] = {
            "parameter_count": model.parameter_count(),
            "model_build_time_ms": build_ms,
            **benchmark(model, ids, mask, device, args.warmup, args.repeats),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        }
        del model
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report = {
        "warning": "tiny untrained smoke benchmark; not representative of configured production profiles",
        "device": str(device), "torch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(), "batch_size": args.batch_size,
        "tokens": args.tokens, "process_peak_rss_platform_units": peak_rss,
        "process_peak_rss_unit_note": "KiB on Linux; resource.getrusage platform-dependent",
        "models": results,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
