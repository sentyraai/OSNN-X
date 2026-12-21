#!/usr/bin/env bash
# Reproduces every v6 measurement in benchmarks/results/. Each script caches finished (experiment, variant, seed) rows in benchmarks/results/*_rows.jsonl, so re-running this file after an
# interruption resumes instead of restarting. Single CPU thread; roughly 1-1.5 hours on a 1-core machine. Skips scripts that are absent.
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
LOG="${LOG_DIR:-/tmp/v6_exp}"; mkdir -p "$LOG"
run() { [ -f "$1" ] || return 0; echo "== $* ($(date +%T))"; "$PY" "$@" >> "$LOG/$(basename "$1" .py).log" 2>&1 || echo "FAILED: $*"; }
run v6_multilingual_eval.py
run v6_conflict_xor.py
run v6_moe_stability.py
run v6_open_set_eval.py
run v6_bench.py
for e in E7 E3 E9 E1; do run v6_ablation.py --experiments "$e"; done
run make_v6_reports.py
echo "== all done ($(date +%T))"
