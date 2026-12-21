#!/usr/bin/env python3
"""Turn text rows into v6 training rows (token ids + per-token obfuscation flags + boundary hints), optionally with adversarial augmentation copies. Input JSONL rows need
``text`` and ``labels`` (+ any v5 fields); ``source_id`` / ``campaign_id`` are preserved.
    python tools/annotate_v6.py --input text_rows.jsonl --output rows_v6.jsonl --vocab-size 32000 --augment 2
    python tools/annotate_v6.py --input text_rows.jsonl --output rows_v6.jsonl --tokenizer /path/to/local/fast/tokenizer"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from osnn.v6.multilingual import AUGMENTATIONS, annotate_rows  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", help="local directory of a FAST Hugging Face tokenizer (offsets required); default: byte folding")
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--augment", type=int, default=0, help="label-preserving adversarial copies per row")
    p.add_argument("--ops", default="", help=f"comma list from {sorted(AUGMENTATIONS)}; default: random pair per copy")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, use_fast=True)
        if not tok.is_fast:
            raise SystemExit("a fast tokenizer with offset mapping is required")
    rows = (json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip())
    n = 0
    with open(args.output, "w") as out:
        for row in annotate_rows(rows, tok, args.vocab_size, args.augment, [o for o in args.ops.split(",") if o] or None, args.seed):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
