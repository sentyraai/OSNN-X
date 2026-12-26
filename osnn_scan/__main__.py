"""Command line.

    python -m osnn_scan doctor
    python -m osnn_scan scan PATH [--checkpoint CKPT --tokenizer ID] [--json report.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import hashlib
import math
import shutil
import subprocess
import sys

from .core import Limits, Options
from .pipeline import scan_path

EXIT_CODES = {"no_signal": 0, "unverified": 1, "review": 1, "flagged": 2}


def _doctor() -> int:
    print("Python packages:")
    for name in ("torch", "PIL", "pytesseract", "pypdf", "pdfplumber", "faster_whisper",
                 "transformers", "defusedxml"):
        state = "ok" if importlib.util.find_spec(name) else "missing"
        print(f"  [{state}] {name}")
    print("Command-line tools:")
    for name in ("ffmpeg", "ffprobe", "pdftoppm", "pdftotext", "tesseract"):
        state = "ok" if shutil.which(name) else "missing"
        print(f"  [{state}] {name}")
    if shutil.which("tesseract"):
        proc = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
        langs = proc.stdout.strip().splitlines()[1:] if proc.returncode == 0 else []
        print(f"Tesseract languages: {', '.join(langs) or 'none'}")
    return 0


# C0/C1 controls (terminal escape sequences), carriage returns, zero-width and bidirectional overrides
_UNPRINTABLE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")


def _printable(value) -> str:
    """Show untrusted text from scanned files without letting it drive the terminal or reorder the report."""
    return _UNPRINTABLE.sub(lambda m: f"\\u{ord(m.group()):04x}", str(value)).replace("\n", " ")


def _summary(report: dict) -> str:
    lines = [
        f"verdict:  {report['verdict']}",
        f"coverage: {report['coverage']}",
        f"files: {report['files_scanned']}   segments: {report['segments_scanned']}   "
        f"classifier: {'yes' if report['classifier_used'] else 'no (rule checks only)'}",
        report["advisory"],
    ]
    if report["findings"]:
        lines.append(f"\nFindings ({len(report['findings'])}):")
        for f in report["findings"][:30]:
            where = _printable(f["source"]) + (f" [{_printable(f['location'])}]" if f["location"] else "")
            lines.append(f"  [{f['severity']}] {where}: {f['rule']} - {_printable(f['detail'])}")
            if f["excerpt"]:
                lines.append(f"      excerpt: {_printable(f['excerpt'])}")
    if report["gaps"]:
        lines.append(f"\nNot checked ({len(report['gaps'])}):")
        for g in report["gaps"][:30]:
            lines.append(f"  {_printable(g['source'])}: {_printable(g['reason'])}")
    return "\n".join(lines)


def _load_scoring_config(path):
    if not path:
        return {"version": "deterministic-severity-v1", "review_threshold": 0.3,
                "flag_threshold": 0.5, "severity_overrides": {}}, "builtin"
    with open(path, "rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("scoring config exceeds 1 MiB")
    digest = hashlib.sha256(raw).hexdigest()
    config = json.loads(raw.decode("utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("scoring config must be an object with schema_version=1")
    required = ("version", "review_threshold", "flag_threshold", "severity_overrides")
    if any(key not in config for key in required):
        raise ValueError("scoring config is missing required fields")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError("scoring config version must be a non-empty string")
    for key in ("review_threshold", "flag_threshold"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"scoring config {key} must be a finite number")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"scoring config {key} must be within [0, 1]")
    if config["review_threshold"] > config["flag_threshold"]:
        raise ValueError("review_threshold must not exceed flag_threshold")
    overrides = config["severity_overrides"]
    if not isinstance(overrides, dict) or any(
            not isinstance(rule, str) or not rule.strip() or severity not in ("low", "medium", "high")
            for rule, severity in overrides.items()):
        raise ValueError("severity_overrides must map non-empty rule IDs to low, medium, or high")
    return config, digest


def _scan(args) -> int:
    scorer = None
    scoring_config, scoring_hash = _load_scoring_config(args.scoring_config)
    if args.checkpoint and args.encoder:
        from .segment_scorer import SegmentScorer

        scorer = SegmentScorer(args.checkpoint, args.encoder, device=args.device, precision=args.precision)
    elif args.checkpoint:
        from .scorers import HFTokenizer, OSNNScorer

        scorer = OSNNScorer(args.checkpoint, args.tokenizer if args.tokenizer == "byte" else HFTokenizer(args.tokenizer), device=args.device,
                            calibration=args.calibration, precision=args.precision)
    report = scan_path(
        args.path,
        opts=Options(ocr_enabled=not args.no_ocr, ocr_langs=args.ocr_langs,
                     asr_enabled=not args.no_asr, asr_model=args.asr_model,
                     flag_threshold=(args.flag_threshold if args.flag_threshold is not None else
                                     scoring_config["flag_threshold"]),
                     review_threshold=(args.review_threshold if args.review_threshold is not None else
                                       scoring_config["review_threshold"]),
                     scoring_policy_version=str(scoring_config["version"]),
                     scoring_policy_hash=scoring_hash,
                     severity_overrides=scoring_config["severity_overrides"]),
        limits=Limits(frame_interval_s=args.frame_interval, max_files=args.max_files),
        scorer=scorer,
    )
    print(_summary(report))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"\nFull report written to {args.json}")
    return EXIT_CODES[report["verdict"]]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="osnn_scan",
        description="Advisory scanner for injected instructions in files, folders, archives, "
                    "documents, images, audio and video.")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan a file or folder")
    scan.add_argument("path")
    scan.add_argument("--checkpoint", help="trained OSNN checkpoint (.pt); omit to run rule checks only")
    scan.add_argument("--tokenizer", help="Hugging Face tokenizer id or path, or 'byte' (required with --checkpoint)")
    scan.add_argument("--encoder", help="local multilingual encoder directory; --checkpoint is then a segment-head checkpoint "
                      "from train_segment_head.py (thresholds are stored in it)")
    scan.add_argument("--calibration", help="held-out validation threshold artifact created by calibrate.py")
    scan.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    scan.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
                       help="inference precision; auto uses CUDA BF16/FP16 when available")
    scan.add_argument("--flag-threshold", type=float, help="override scoring-config flag threshold")
    scan.add_argument("--review-threshold", type=float, help="override scoring-config review threshold")
    scan.add_argument("--scoring-config", help="versioned JSON rule-severity and model-threshold policy")
    scan.add_argument("--ocr-langs", default="eng", help="Tesseract languages, e.g. eng+ara")
    scan.add_argument("--no-ocr", action="store_true")
    scan.add_argument("--no-asr", action="store_true")
    scan.add_argument("--asr-model", default="base")
    scan.add_argument("--frame-interval", type=float, default=2.0, help="seconds between sampled video frames")
    scan.add_argument("--max-files", type=int, default=5000)
    scan.add_argument("--json", help="write the full report to this file")

    sub.add_parser("doctor", help="show which optional packages and tools are installed")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor()
    if args.encoder and not args.checkpoint:
        parser.error("--encoder needs --checkpoint")
    if args.encoder and (args.tokenizer or args.calibration):
        parser.error("--encoder carries its own tokenizer and thresholds; drop --tokenizer / --calibration")
    if args.checkpoint and not (args.tokenizer or args.encoder):
        parser.error("--checkpoint needs --tokenizer (OSNN model) or --encoder (segment head)")
    if args.calibration and not args.checkpoint:
        parser.error("--calibration needs --checkpoint")
    try:
        return _scan(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
