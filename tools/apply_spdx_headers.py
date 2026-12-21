#!/usr/bin/env python3
"""Add a copyright / SPDX header to Python files, as a separate reviewable change.

Dry run by default. With --apply the script inserts two comment lines after any
shebang and encoding line. It writes a file only if ast.dump() of the module is
identical before and after, so executable code cannot change. Run it only after the
owner has confirmed ownership of the files (see COPYRIGHT.md, docs/release/LICENSE_AUDIT.md).

    python tools/apply_spdx_headers.py                       # list what would change
    python tools/apply_spdx_headers.py --apply --confirm-ownership
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLDER = "Sentyra Ai"
LICENSE_ID = "Apache-2.0"
SKIP_PARTS = {".git", "__pycache__", ".venv", "venv"}
ENCODING = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")


def header(year: str) -> list[str]:
    return [f"# Copyright {year} {HOLDER}\n", f"# SPDX-License-Identifier: {LICENSE_ID}\n"]


def insertion_index(lines: list[str]) -> int:
    i = 0
    if lines and lines[0].startswith("#!"):
        i = 1
    if i < len(lines) and ENCODING.match(lines[i]):
        i += 1
    elif i == 1 and len(lines) > 1 and ENCODING.match(lines[1]):
        i = 2
    return i


def process(path: Path, year: str, apply: bool) -> str:
    raw = path.read_bytes()
    if b"SPDX-License-Identifier" in raw or b"\r\n" in raw:
        return "skip (already has SPDX header or CRLF line endings)"
    text = raw.decode("utf-8")
    before = ast.dump(ast.parse(text))
    lines = text.splitlines(keepends=True)
    idx = insertion_index(lines)
    if idx and not lines[idx - 1].endswith("\n"):
        return "skip (unterminated first line)"
    new_text = "".join(lines[:idx] + header(year) + lines[idx:])
    if ast.dump(ast.parse(new_text)) != before:
        return "REFUSED (AST changed)"
    if apply:
        path.write_text(new_text, encoding="utf-8", newline="")
        return "written"
    return "would write"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write files (default is a dry run)")
    ap.add_argument("--confirm-ownership", action="store_true", help="required with --apply: the owner has verified ownership of the selected files")
    ap.add_argument("--year", default="2026", help="copyright year or range to write (the owner must confirm it)")
    ap.add_argument("--exclude", action="append", default=[], help="path prefix (relative to the repository root) to skip; repeatable")
    args = ap.parse_args()
    if args.apply and not args.confirm_ownership:
        print("--apply requires --confirm-ownership", file=sys.stderr)
        return 2
    counts: dict[str, int] = {}
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if SKIP_PARTS & set(path.relative_to(ROOT).parts) or any(rel.startswith(p) for p in args.exclude):
            continue
        status = process(path, args.year, args.apply)
        counts[status] = counts.get(status, 0) + 1
        if status.startswith("REFUSED"):
            print(f"{status}: {rel}", file=sys.stderr)
    for status, n in sorted(counts.items()):
        print(f"{n:4d}  {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
