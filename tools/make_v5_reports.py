#!/usr/bin/env python3
"""Render the data-driven v5 reports from the JSON files in benchmarks/results/.

    python tools/make_v5_reports.py            -> OSNN_X_V5_BENCHMARK_REPORT.md, OSNN_X_V5_ABLATION_REPORT.md
Numbers are copied from the JSON, never typed in; hand-written interpretation lives in
benchmarks/results/*_commentary.md and is appended verbatim."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks/results"


def load(name):
    path = RES / name
    return json.loads(path.read_text()) if path.exists() else None


def m(x, digits=1):
    return f"{x / 1e6:.{digits}f} M"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def commentary(name):
    path = RES / name
    return path.read_text().strip() + "\n" if path.exists() else "_(no commentary file)_\n"


def benchmark_report() -> str:
    b, depth, cov = load("v5_cpu_bench.json"), load("v5_depth_search.json"), load("v5_branch_coverage_edge_allmod.json")
    out = ["# OSNN-X v5 — Benchmark report (CPU only)", "",
           "All numbers below come from `benchmarks/bench_v5.py`, `tools/v5_depth_search.py` and `tools/v5_branch_coverage.py`; "
           "raw JSON is in `benchmarks/results/`. Each measurement ran in its own subprocess (isolated peak RSS), "
           "`torch.set_num_threads(1)`, fp32 unless stated, random-initialised weights (latency/memory do not depend on training).",
           "", "## 0. Hardware and scope", ""]
    h = b["hardware"]
    out += [f"* CPU count visible: {h['cpu_count']} (1 thread used) · {h['platform']} · torch {h['torch']} · CUDA available: **{h['cuda_available']}**",
            f"* GPU: **{h['gpu_results']}**. Peak VRAM, flash-attention, `torch.compile` speed-ups, fused optimizers, CUDA graphs, DDP and FSDP "
            "were **not measured**; no GPU optimisation is claimed.",
            "* v4 and v5 are compared with the same hardware, batch, sequence length, precision and random-token workload; the v5 profile "
            "`edge` (6 local layers, GQA, SwiGLU, MoE levels chunk/task/specialist) is *larger* than v4 `edge` (4 local layers) — "
            "this is a like-for-profile-name comparison, not an iso-parameter one.", "",
            "## 1. Exact parameter counts (constructed models)", "",
            "Counts come from building the model on the meta device (every parameter is created, none allocated). "
            "v4 has no `research` profile; its larger profiles are shown for reference.", ""]
    rows = []
    for arch in ("v4", "v5"):
        for name, e in b["parameter_counts"][arch].items():
            top = ", ".join(f"{k} {m(v)}" for k, v in list(e["by_component"].items())[:4])
            rows.append([arch, name, f"{e['parameters']:,}", m(e["parameters"]), top])
    out += [table(["arch", "profile", "parameters", "≈", "largest components"], rows), ""]
    out += ["Profile names are labels only; sizes are whatever the constructed model has.", "", "## 2. Inference latency (batch 1, text only, edge profiles)", ""]
    rows = []
    for r in b["inference"]:
        rows.append([r["arch"], r.get("length"), "error: " + r["error"] if "error" in r else f"{r['p50_ms']:.0f}",
                     "" if "error" in r else f"{r['p95_ms']:.0f}", "" if "error" in r else f"{r['p99_ms']:.0f}",
                     "" if "error" in r else r["n"], "" if "error" in r else f"{r['peak_rss_mb']:.0f}"])
    out += [table(["arch", "tokens", "p50 ms", "p95 ms", "p99 ms", "runs", "peak RSS MB"], rows), "",
            "p95/p99 over 5–12 runs on a shared single core are noisy; treat them as indicative only.", "",
            "## 3. Training throughput (fwd+bwd+AdamW, batch 2 × 1024 tokens)", ""]
    rows = [[r["arch"], f"{r['tokens_per_second']:.0f}" if "tokens_per_second" in r else "error: " + r.get("error", ""),
             f"{r['p50_ms']:.0f}" if "p50_ms" in r else "", f"{r.get('peak_rss_mb', 0):.0f}"] for r in b["training"]]
    out += [table(["arch", "tokens/s", "p50 step ms", "peak RSS MB"], rows), "", "## 4. bf16 autocast on CPU (1024 tokens)", ""]
    rows = []
    for r in b["bf16_cpu"]:
        rows.append([r["arch"]] + (["not runnable: " + r["error"], "", ""] if "error" in r else
                                   [f"{r['p50_ms']:.0f}", f"{r['max_abs_logit_diff']:.4f}", str(r["argmax_agreement"])]))
    out += [table(["arch", "p50 ms (bf16)", "max |Δlogit| vs fp32", "argmax agrees"], rows), "",
            "A v4 failure here is a property of the unchanged v4 code on CPU autocast, reported as found.", "",
            "## 5. Where the time goes (v5 edge, 2048 tokens)", ""]
    c = b["components"][0]
    if "components_ms" in c:
        rows = [[k, f"{v:.1f}", f"{100 * v / c['total_ms']:.1f} %"] for k, v in sorted(c["components_ms"].items(), key=lambda kv: -kv[1])]
        out += [table(["module", "ms", "share of forward"], rows), "",
                f"Total forward {c['total_ms']:.0f} ms. **Expert dispatch overhead (all MoE levels): {100 * c['moe_share']:.1f} % of the forward.**", ""]
    out += ["## 6. Modality encoding time (one sample, after warm-up)", ""]
    rows = []
    for r in b["modalities"]:
        if "encode_ms" in r:
            rows.append([r["profile"], json.dumps(r["input_shapes"]), ", ".join(f"{k} {v:.0f} ms" for k, v in r["encode_ms"].items())])
        else:
            rows.append([r.get("profile", "?"), "", "error: " + r.get("error", "")])
    out += [table(["profile", "inputs", "encoder wall time"], rows), "", "## 7. Complete scanner-to-model latency", ""]
    sm = b.get("scanner_to_model", [])
    rows = [[r["arch"], r.get("characters"), "error: " + r["error"] if "error" in r else f"{r['p50_ms']:.0f}",
             "" if "error" in r else f"{r['p95_ms']:.0f}", "" if "error" in r else f"{r['p99_ms']:.0f}"] for r in sm]
    out += [table(["arch", "chars", "p50 ms", "p95 ms", "p99 ms"], rows), "",
            "Pipeline = tokenisation + windowing + model + aggregation with `OSNNScorer.score_many`; document extraction "
            "(PDF/Office parsing, OCR) is not included.", "", "## 8. Attention memory (analytic)", "",
            "Dense local attention materialises at most `chunks × heads × T² × 4 B` of scores per layer on the math path "
            "(SDPA memory-efficient/flash kernels avoid it where available — not measurable here). Global attention is over "
            "chunk summaries (and evidence tokens), so it grows with `chunks²`, not `tokens²`.", ""]
    rows = []
    for prof, heads, T, ctx in (("edge", 8, 256, 8192), ("base", 8, 512, 32768), ("large", 12, 512, 65536)):
        chunks = ctx // T
        local = chunks * heads * T * T * 4 / 2**20
        glob = heads * (chunks + 0) ** 2 * 4 / 2**20
        rows.append([prof, ctx, T, chunks, f"{local:.0f} MiB (all chunks at once; per layer)", f"{glob:.2f} MiB"])
    out += [table(["profile", "context", "chunk", "chunks", "local scores / layer (math path)", "global scores / layer"], rows), "",
            "## 9. Local-encoder depth candidates (12 / 16 / 20 / 24)", ""]
    if depth:
        rows = [[r["local_layers"], f"{r['base_width_total_parameters']:,}", f"{r['base_width_local_encoder_parameters']:,}",
                 f"{r['activation_rms_growth']:.4f}", f"{r['grad_ratio_max_over_min']:.2f}", f"{r['min_attention_entropy']:.3f}",
                 f"{r['mean_update_ratio']:.4f}", r["fwd_bwd_seconds_cpu"]] for r in depth["rows"]]
        out += [table(["local layers", "total params (base width)", "local-encoder params", "activation RMS growth", "grad-norm max/min over layers",
                       "min attention entropy", "mean layer update ratio", "fwd+bwd s (d=128, CPU)"], rows), "",
                "Stability columns are random-initialisation diagnostics at width 128 (depth is real). They show that deep pre-norm stacks with "
                "LayerScale and `1/√(2L)` residual scaling start well-conditioned; they say nothing about which depth is *better* — that needs real data.", ""]
    out += ["## 10. Training coverage of every branch (real collator → full v5 loss, one batch)", ""]
    if cov:
        rows = [[k, v["status"], f"{v['parameters']:,}", f"{v['gradient_fraction']:.3f}", ", ".join(v["idle_tensors"][:3])]
                for k, v in sorted(cov["branches"].items())]
        out += [f"Profile `{cov['profile']}` with all six modality branches enabled. Loss terms exercised: {', '.join(cov['loss_terms'])}.", "",
                table(["branch", "status", "parameters", "fraction with gradient", "idle tensors (first 3)"], rows), "",
                "`PARTIAL` rows are label-gated or post-hoc by design: token-type/segment/source embeddings (rows carried no such streams), the "
                "`ood` head (no `ood_label`), and the open-set fusion MLP (fitted by `fit_open_set.py` after training, as in v4). "
                "Not wired into any training path: " + "; ".join(f"`{k}` — {v}" for k, v in cov["not_wired"].items()) + ".", ""]
    out += ["## 11. Not measured", "",
            "GPU latency/throughput, peak VRAM, flash-attention speed, `torch.compile`, CUDA graphs, fused optimisers, "
            "DistributedDataParallel and FSDP. Each needs hardware that is not present; none is claimed.", ""]
    extra = load("v5_compile_check.json")
    if extra:
        out += ["### `torch.compile` check (CPU)", "", "```json", json.dumps(extra, indent=2), "```", ""]
    return "\n".join(out)


def ablation_report() -> str:
    data = load("v5_ablation.json")
    results = [r for r in data["results"] if "error" not in r]
    errors = [r for r in data["results"] if "error" in r]
    out = ["# OSNN-X v5 — Ablation report (synthetic capability probes)", "",
           "## What this is — and is not", "",
           "Controlled comparisons of v4 against v5 variants on six small **synthetic probes**, each of which isolates one relation that a "
           "layer family claims to represent. Same hyper-parameters, step count (300), batch (16), learning rate, seeds and train/validation "
           "splits (disjoint generator seeds) for every variant; models are tiny (d_model 32). Hyper-parameters were fixed before any run; "
           "nothing was tuned on the validation split.", "",
           "It is **not** a measurement of real prompt-injection detection quality. Not available here, therefore not measured: real attack "
           "data, multilingual data (Macro-F1/AUROC per language), per-attack-family recall beyond one synthetic 'attack' class, open-set "
           "AUROC/AUPRC, calibration on real data, independent source/campaign/language/attack-family holdouts, 4K–32K *trained* "
           "performance (those lengths are only forward-tested), throughput/memory at full size (see the benchmark report). "
           "With 256 validation samples a 95 % binomial interval is about ±6 points near 50 % and ±2 near 98 %; one or two seeds "
           "means small gaps are not evidence.", "",
           "Variant mapping to the requested comparison list: 1 v4 baseline · 2 advanced attention · 3 SwiGLU · 4 global position encoding "
           "(measured as *leave-one-out* from v5_full) · 5 deep local · 6 hierarchical global · 7 vision · 8 audio · 9 video · "
           "10 cross-modal fusion · 11 temporal graph · 12 unified MoE · 13 full v5. For 7–11 the 'v5_min + branch' row differs from v4 in the "
           "whole v5 stack, not in that encoder alone, so it shows capability, not a clean single-component effect.", ""]
    probes = list(dict.fromkeys(r["probe"] for r in results))
    descriptions = {"text_order": "attack iff pattern A (first quarter) precedes pattern B (last quarter); the benign class has the SAME two patterns in reverse order, so an order-blind model sits at 50 %",
                    "image_position": "bright square in the left half (attack) vs right half", "audio_order": "tone 500 Hz→1500 Hz vs reversed",
                    "video_order": "blob moving left→right vs right→left over four timestamped frames",
                    "conflict_xor": "attack iff the text claim token and the image brightness disagree",
                    "graph_direction": "attack iff the edge goes untrusted-source → privileged-action (node order shuffled)"}
    for probe in probes:
        out += [f"## Probe `{probe}`", "", descriptions.get(probe, ""), ""]
        variants = list(dict.fromkeys(r["variant"] for r in results if r["probe"] == probe))
        rows = []
        for v in variants:
            rs = [r for r in results if r["probe"] == probe and r["variant"] == v]

            def cell(key, fmt="{:.3f}"):
                vals = [r[key] for r in rs]
                s = fmt.format(statistics.fmean(vals))
                return s if len(vals) == 1 else f"{s} ({fmt.format(min(vals))}–{fmt.format(max(vals))})"
            rows.append([v, rs[0]["parameters"], len(rs), cell("accuracy"), cell("auroc"), cell("macro_f1"), cell("attack_recall"),
                         cell("false_positive_rate"), cell("false_negative_rate"), cell("ece"), cell("train_seconds", "{:.0f}")])
        out += [table(["variant", "params", "seeds", "accuracy", "AUROC", "macro-F1", "attack recall", "FPR", "FNR", "ECE", "train s"], rows), ""]
        if probe == "text_order":
            keys = sorted({k for r in results if r["probe"] == probe for k in r if k.startswith("accuracy_")})
            if keys:
                rows = []
                for v in variants:
                    rs = [r for r in results if r["probe"] == probe and r["variant"] == v]
                    rows.append([v] + [f"{statistics.fmean([r[k] for r in rs if k in r]):.3f}" if any(k in r for r in rs) else "–" for k in keys])
                out += ["Accuracy by document length (long-context breakdown; documents are 2–8 chunks of 32 tokens):", "",
                        table(["variant"] + [k.replace("accuracy_", "") for k in keys], rows), ""]
            routing = [(r["variant"], r["seed"], r["routing"]) for r in results if r["probe"] == probe and r.get("routing")]
            if routing:
                out += ["MoE routing health after training (EMA over the last training steps):", ""]
                rows = [[v, s, r["name"], f"{r['entropy']:.3f}", r.get("overflow", 0), r["dead_experts"]] for v, s, rs in routing for r in rs]
                out += [table(["variant", "seed", "level", "router entropy", "overflow", "dead experts"], rows), ""]
    if errors:
        out += ["## Runs that failed", "", table(["probe", "variant", "seed", "error"], [[r["probe"], r["variant"], r["seed"], r["error"]] for r in errors]), ""]
    out += ["## Interpretation", "", commentary("ablation_commentary.md")]
    return "\n".join(out)


if __name__ == "__main__":
    (ROOT / "OSNN_X_V5_BENCHMARK_REPORT.md").write_text(benchmark_report() + "\n")
    if load("v5_ablation.json"):
        (ROOT / "OSNN_X_V5_ABLATION_REPORT.md").write_text(ablation_report() + "\n")
    print("reports written")
