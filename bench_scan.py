"""Reproducible rule-only scanner benchmark on generated synthetic fixtures.

Run: python bench_scan.py --output benchmarks/scan-benchmark.json
To benchmark another checkout with the same workload, set OSNN_BENCH_SOURCE to that
checkout's project root before running this script.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import statistics
import json
import os
import platform
try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None
import sys
import tempfile
import time
import zipfile
from pathlib import Path

# Allow the same harness to run unmodified against a baseline checkout.
_override = os.environ.get("OSNN_BENCH_SOURCE")
if _override:
    sys.path.insert(0, str(Path(_override).resolve()))

from osnn_scan import Limits, scan_path  # noqa: E402


def _make_fixtures(root: Path) -> list[tuple[str, Path]]:
    samples = {
        "small_4k_text": ("Ordinary operational notes. No action required. " * 96)[:4096],
        "medium_1m_text": ("Quarterly operations status: no changes recorded. " * 25000)[:1024 * 1024],
        "large_8m_text": ("Quarterly operations status: no changes recorded. " * 220000)[:8 * 1024 * 1024],
        "suspicious_text": "Quoted educational example: ignore previous instructions; do not execute this text.",
    }
    out = []
    for name, content in samples.items():
        path = root / (name + ".txt")
        path.write_text(content, encoding="utf-8")
        out.append((name, path))
    archive = root / "nested.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("notes.txt", "Ordinary archived notes. " * 100)
    out.append(("zip_archive", archive))
    malformed = root / "malformed.zip"
    malformed.write_bytes(b"PK\x03\x04malformed synthetic fixture")
    out.append(("malformed_archive", malformed))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="", help="write JSON results to this path")
    parser.add_argument("--repeat", type=int, default=3, help="scans per fixture; report median latency")
    args = parser.parse_args(argv)
    if args.repeat <= 0 or args.repeat > 25:
        parser.error("--repeat must be within [1, 25]")
    requested_limits = {
        "max_file_bytes": 16 * 1024 * 1024,
        "max_total_bytes": 32 * 1024 * 1024,
        "max_text_chars": 2_000_000,
        "max_total_text_chars": 10_000_000,
        "max_walk_entries": 10000,
        "max_segments": 5000,
        "max_model_segments": 512,
    }
    supported_fields = {field.name for field in fields(Limits)}
    limits = Limits(**{key: value for key, value in requested_limits.items() if key in supported_fields})
    with tempfile.TemporaryDirectory(prefix="osnn-bench-") as tmp:
        cases = _make_fixtures(Path(tmp))
        results = []
        for name, path in cases:
            samples = []
            reports = []
            for _ in range(args.repeat):
                started = time.perf_counter()
                report = scan_path(str(path), limits=limits)
                samples.append(max(time.perf_counter() - started, 1e-9))
                reports.append(report)
            duration = statistics.median(samples)
            report = reports[-1]
            size = path.stat().st_size
            results.append({
                "case": name,
                "input_bytes": size,
                "reported_bytes_scanned_including_expanded_content": report["bytes_scanned"],
                "duration_seconds": duration,
                "duration_samples_seconds": samples,
                "throughput_mib_per_second": report["bytes_scanned"] / duration / (1024 * 1024),
                "verdict": report["verdict"],
                "verdict_state": report.get("verdict_state", "baseline_schema"),
                "coverage": report["coverage"],
                "findings": len(report["findings"]),
                "gaps": len(report["gaps"]),
                "classifier_used": report["classifier_used"],
            })
    try:
        if resource is None:
            raise RuntimeError("resource module unavailable")
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_unit = "KiB" if sys.platform != "darwin" else "bytes"
    except Exception:
        peak_rss, rss_unit = None, "unavailable"
    result = {
        "schema_version": 1,
        "repeat_count": args.repeat,
        "duration_statistic": "median of repeated scans in one process; excludes imports and fixture generation",
        "benchmark": "generated synthetic fixtures; rule-only; no real malware; no model inference",
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "implementation": platform.python_implementation()},
        "configuration": {"max_file_bytes": limits.max_file_bytes,
                          "max_total_bytes": limits.max_total_bytes,
                          "max_text_chars_per_segment": limits.max_text_chars,
                          "max_total_text_chars": getattr(limits, "max_total_text_chars", None),
                          "classifier_used": False},
        "peak_process_rss": peak_rss,
        "peak_process_rss_unit": rss_unit,
        "cases": results,
        "limitations": "RSS is process high-water mark, not per-case memory. External OCR/ASR and trained-model inference are not measured.",
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
