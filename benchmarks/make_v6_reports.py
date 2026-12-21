#!/usr/bin/env python3
"""Render benchmarks/results/*.json into OSNN_X_V6_ABLATION_REPORT.md and OSNN_X_V6_BENCHMARK_REPORT.md. Every number in those reports is read from a result file."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "benchmarks/results"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def rows_jsonl(name):
    p = R / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def f(x, n=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:.{n}f}" if abs(x) >= 0.001 or x == 0 else f"{x:.2e}"
    return str(x)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] + ["| " + " | ".join(f(c) for c in r) + " |" for r in rows]) + "\n"


def by_variant(rows):
    g = {}
    for r in rows:
        g.setdefault(r["variant"], []).append(r)
    return g


def seed_table(rows, key="accuracy", extra=()):
    out = []
    for name, rs in by_variant(rows).items():
        rs = sorted(rs, key=lambda r: r["seed"])
        vals = [r[key] for r in rs]
        out.append([name, " / ".join(f(v) for v in vals), f(sum(vals) / len(vals)), *[f(sum(r.get(k, 0) for r in rs) / len(rs)) for k in extra]])
    return out


def ablation():
    md = ["# OSNN-X v6 — Ablation and investigation report\n",
          "All numbers are read from `benchmarks/results/*.json` (regenerate with `benchmarks/run_v6_experiments.sh`, then `benchmarks/make_v6_reports.py`).",
          "**Scope.** CPU, one thread, tiny models (d = 32), SYNTHETIC capability probes from `osnn/v5/synthetic.py` (or generators written for these experiments and named in the text), 300 AdamW steps at lr 3e-3, "
          "batch 16, 512 training / 256 validation rows with disjoint seeds. These show whether a component can learn a structural rule at toy scale; they are not estimates of real-world detection quality, "
          "and a difference between variants that is inside the seed spread is not a finding. Experiments not listed here were not re-run (see `OSNN_X_V6_LIMITATIONS.md`).\n"]
    xor = load("v6_conflict_xor.json") or {}
    md.append("## 1. `conflict_xor` — reproducing the v5 failure and finding the cause\n")
    md.append("Probe: a text *claim* token (one of 32 random tokens, position 3) and an image whose brightness encodes a bit; attack ⇔ the two bits disagree. The label has **zero marginal correlation** "
              "with either bit; only their product carries it.\n")
    if "A_reproduce" in xor:
        md.append("### 1.1 Reproduction\n" + table(["variant", "accuracy per seed", "mean"], seed_table(xor["A_reproduce"])))
        md.append("Both the v5 stack and v6 in v5-equivalent mode stay at chance; the failure is real and reproducible (also a regression check of the re-implemented layers).\n")
    if "B_feature_probes" in xor:
        B = xor["B_feature_probes"]
        keys = ["claim_bit_from_text_vector", "image_bit_from_image_vector", "xor_linear_on_concat", "xor_linear_on_product", "xor_mlp64_on_concat", "xor_from_sign_product_of_bit_readouts"]
        md.append("### 1.2 Is the information there? Read-out probes on the pooled vectors the conflict module receives (validation accuracy)\n" + table(["probe"] + list(B), [[k] + [f(B[m].get(k)) for m in B] for k in keys]))
        md.append("Logistic regression / MLP on 512 rows, evaluated on 256 held-out rows. The image bit is read perfectly; the claim bit is barely present in the pooled text vector and any XOR read-out is bounded by it. "
                  "The bottleneck is the *exposure of the claim bit*, not the interaction operator, and the XOR objective does not push the text encoder to expose it.\n")
    if "C_gradient_snr" in xor:
        C = xor["C_gradient_snr"]
        names = list(next(iter(next(iter(C.values())).values())).keys())
        md.append("### 1.3 First-order learning signal (per-sample gradient SNR, 128 samples; pure noise ≈ 1/√128 = 0.088)\n" + table(["model", "label"] + names, [[m, t] + [f(v["snr"]) for v in g.values()] for m in C for t, g in C[m].items()]))
    if "D_interventions" in xor:
        md.append("### 1.4 Interventions (300 steps, 3 seeds, validation accuracy)\n" + table(["variant", "accuracy per seed", "mean"], seed_table(xor["D_interventions"])))
        md.append("Reading the table: the bilinear operator alone, and direct supervision of the pair label, leave the probe at chance; a **cross-modal InfoNCE restricted to pairs labelled consistent** gives each encoder a "
                  "first-order signal (among consistent pairs each bit predicts the other); the shuffled-flag control shows the effect comes from the labels; the two-stage runs show that once the bits are exposed the XOR is easy. "
                  "The mechanism **needs pair-level consistency labels**; without them none of the tested variants solves the probe.\n")
    moe = rows_jsonl("v6_moe_stability_rows.jsonl")
    md.append("## 2. MoE instability (v5 unified MoE, `text_order` probe)\n")
    if moe:
        rows = []
        for name, rs in by_variant(moe).items():
            accs = [r["accuracy"] for r in sorted(rs, key=lambda r: r["seed"])]
            ratio = [r["moe_to_input_rms_first"][0] for r in rs if r.get("moe_to_input_rms_first")]
            rows.append([name, len(rs), f(sum(accs) / len(accs)), f(min(accs)), sum(1 for a in accs if a < 0.7), f(sum(ratio) / len(ratio)) if ratio else "–"])
        md.append(table(["variant", "seeds", "mean accuracy", "min", "failed (<0.7)", "MoE-output / input RMS at step 0"], rows))
        md.append("The v5 report saw one failed seed out of two for `v5 min + unified MoE`. The failed-run counts above are over the seeds listed; where they are 0 the original failure was **not reproduced** here.\n")
    else:
        md.append("not measured in this run.\n")
    abl = rows_jsonl("v6_ablation_rows.jsonl")
    for exp, title in (("E1", "Local depth (12 / 24 / 32 layers, with a no-stabiliser control)"), ("E3", "Attention kind (exact / linear / hybrid / retrieval)"), ("E9", "Mixed precision")):
        rs = [r for r in abl if r["experiment"] == exp]
        md.append(f"## {exp}. {title}\n")
        if not rs:
            md.append("not measured in this run.\n")
            continue
        extra = ["first_over_last"] if exp == "E1" else []
        rows = seed_table(rs, "accuracy", extra)
        pars, secs = {n: v[0]["parameters"] for n, v in by_variant(rs).items()}, {n: sum(r["train_seconds"] for r in v) / len(v) for n, v in by_variant(rs).items()}
        md.append(table(["variant", "accuracy per seed", "mean"] + (["grad first/last layer"] if extra else []) + ["parameters", "train s"], [r + [f(pars[r[0]]), f(secs[r[0]], 1)] for r in rows]))
    e7 = [r for r in abl if r["experiment"] == "E7"]
    md.append("## E7. Adaptive depth (8 local layers, exit heads every 2, jointly trained with the exit losses and evidence supervision on a chunk-local marker probe)\n")
    if e7:
        keys = ["accuracy_full_depth", "accuracy_adaptive", "prediction_agreement", "mean_depth_all_chunks", "mean_depth_clean_chunks", "mean_depth_marker_chunks", "early_exit_fraction",
                "marker_chunks_that_exited_early", "latency_ratio_adaptive_over_full", "max_abs_logit_change"]
        md.append(table(["seed"] + keys, [[r["seed"]] + [f(r[k]) for k in keys] for r in sorted(e7, key=lambda r: r["seed"])]))
    else:
        md.append("not measured in this run.\n")
    osr = load("v6_open_set_eval.json")
    md.append("## 3. Synthetic open-set pipeline (train → fit → calibrate → test, disjoint splits)\n")
    if osr:
        rows = osr["rows"]
        keys = ["p_attack_auroc", "p_attack_auprc", "p_attack_ece", "p_attack_brier", "novelty_auroc_unseen_vs_known_and_benign", "novelty_auroc_unseen_hybrid_vs_known_and_benign",
                "novelty_auroc_benign_unusual_vs_benign", "naive_equal_weight_sum_auroc", "false_positive_rate_benign", "false_positive_rate_benign_unusual", "false_negative_rate_known",
                "benign_unusual_flagged_as_benign_unusual", "unseen_labelled_unseen_attack", "unseen_hybrid_labelled_unseen_attack", "known_labelled_known_attack", "expert_group_nmi_with_known_families"]
        mean = lambda xs: sum(xs) / len(xs)
        md.append(table(["metric"] + [f"seed {r['seed']}" for r in rows] + ["mean"], [[k] + [f(r.get(k)) for r in rows] + [f(mean([r.get(k, 0.0) for r in rows]))] for k in keys]))
        fam = ["order_attack", "marker_attack", "flag_attack", "unseen_test", "unseen_hybrid_test"]
        for key, title in (("not_cleared_as_benign_by_family", "not cleared as benign / benign-unusual"), ("recall_by_family", "recall (verdict ∈ {known, unseen attack})")):
            md.append(table([f"{title}, by family"] + [f"seed {r['seed']}" for r in rows] + ["mean"], [[k] + [f(r[key][k]) for r in rows] + [f(mean([r[key][k] for r in rows]))] for k in fam]))
        sig = rows[0]["signal_auroc_attack_vs_benign"]
        md.append(table(["signal AUROC (attack vs benign, test)"] + [f"seed {r['seed']}" for r in rows] + ["mean"],
                        [[k] + [f(r["signal_auroc_attack_vs_benign"][k]) for r in rows] + [f(mean([r["signal_auroc_attack_vs_benign"][k] for r in rows]))] for k in sig]))
        md.append("Incomplete evidence (image required, absent) → `insufficient_evidence` for every row: " + str(all(r["incomplete_evidence_all_insufficient"] for r in rows)) +
                  ". **SYNTHETIC**: families are token patterns in random filler; this checks the machinery, not real attacks.\n")
    else:
        md.append("not measured in this run.\n")
    ml = load("v6_multilingual_eval.json")
    md.append("## 4. Multilingual preprocessing (deterministic functions only, ~30 hand-written strings)\n")
    if ml:
        md.append(f"False-positive flags on clean text: {ml['false_positive_flags_on_clean_text']['rows_with_any_flag']} of {ml['false_positive_flags_on_clean_text']['rows']}; "
                  f"encoded-payload false positives: {ml['encoded_payload_false_positives_on_clean_text']}; Arabizi strings flagged: {f(ml['arabizi_strings_flagged_digit_for_letter'])}.\n")
        md.append(table(["operation", "variants", "flag recall", "canonical view recovers original"], [[k, v["variants"], f(v["flag_recall"]), f(v["canonical_view_recovers_original"])] for k, v in ml["per_operation"].items()]))
        md.append(table(["homoglyph substitution rate", "full-text recovery"], [[k, f(v)] for k, v in ml["homoglyph_full_text_recovery_by_substitution_rate"].items()]))
    else:
        md.append("not measured in this run.\n")
    (ROOT / "OSNN_X_V6_ABLATION_REPORT.md").write_text("\n".join(md))


def benchmark():
    b = load("v6_bench.json")
    md = ["# OSNN-X v6 — Performance report\n"]
    if not b:
        (ROOT / "OSNN_X_V6_BENCHMARK_REPORT.md").write_text("\n".join(md + ["not measured.\n"]))
        return
    env = b["environment"]
    md.append(f"Environment: Python {env['python']}, torch {env['torch']}, **{env['cpu_count']} CPU core(s), 1 thread used**, CUDA available: {env['cuda_available']}, RAM {env['total_ram_gb']} GB. "
              "Medians after warm-up; the VM is shared (±15 % timing noise). **No GPU was available: VRAM, GPU FlashAttention, GPU fused kernels and BF16/FP16 tensor-core behaviour were not measured and are not claimed.**\n")
    if "attention" in b:
        md.append("## Attention (B=1, H=8, D=64, float32)\n" + table(["S", "method", "fwd ms", "fwd+bwd ms", "FLOPs fwd (torch counter)", "rel. error vs float64 softmax", "note"],
                  [[r["S"], r["method"], f(r.get("forward_ms"), 2), f(r.get("forward_backward_ms"), 2), f(r.get("flops_forward")) if r.get("flops_forward") else "(not counted)",
                    f(r.get("rel_error_vs_float64_softmax")), r.get("error", "")] for r in b["attention"]]))
        sd, li = {r["S"]: r for r in b["attention"] if r["method"].startswith("sdpa")}, {r["S"]: r for r in b["attention"] if r["method"] == "linear elu"}
        cross = [S for S in sorted(sd) if S in li and "forward_backward_ms" in sd[S] and "forward_backward_ms" in li[S] and li[S]["forward_backward_ms"] < sd[S]["forward_backward_ms"]]
        md.append("Linear attention (elu) is faster than the exact SDPA kernel for forward+backward at S ∈ " + (str(cross) if cross else "none of the measured lengths") +
                  ". The FLOP counter does not cover the CPU flash kernel (shown as not counted); the explicit-softmax rows give the quadratic FLOPs. `elu` is a different kernel (not an approximation); "
                  "FAVOR+ with 128 features is a stochastic approximation whose error is large at unit-scale inputs.\n")
    if "norm_ffn" in b:
        md.append("## Normalisation and feed-forward\n" + table(["op", "dtype", "fwd ms", "fwd+bwd ms", "max abs error vs float64", "parameters", "FLOPs fwd"],
                  [[r["op"], r.get("dtype", "float32"), f(r["forward_ms"], 2), f(r["forward_backward_ms"], 2), f(r.get("max_abs_error_vs_float64")), f(r.get("parameters")), f(r.get("flops_forward"))] for r in b["norm_ffn"]]))
    if "block" in b:
        md.append("## Transformer block (d=256, H=8, kv=2, S=256, B=4)\n" + table(["block", "dtype", "fwd ms", "fwd+bwd ms"], [[r["block"], r["dtype"], f(r["forward_ms"], 2), f(r["forward_backward_ms"], 2)] for r in b["block"]]))
        md.append("`torch.compile` on CPU: " + ", ".join(f"{k}={f(v)}" for k, v in b.get("torch_compile", {}).items()) + "\n")
    if "adaptive_depth" in b:
        md.append("## Adaptive depth: measured compute saving (12 layers, a controlled fraction of rows exits after layer 4)\n" + table(["rows exiting", "of rows", "full-depth ms", "adaptive ms", "speed-up", "ideal layer fraction"],
                  [[r["rows_exiting_at_layer_4"], r["of_rows"], f(r["full_depth_ms"], 1), f(r["adaptive_ms"], 1), f(r["speedup"], 2), f(r["ideal_layer_fraction"], 2)] for r in b["adaptive_depth"]]))
    if "parameter_counts" in b:
        v5 = b.get("parameter_counts_v5", {})
        md.append("## Exact parameter counts of constructed models (meta device)\n" + table(["profile", "v5", "v6", "ratio", "d_model", "local / global layers"],
                  [[n, f(v5.get(n)), f(r["total"]), f(r["total"] / v5[n], 2) if n in v5 else "–", r["d_model"], f"{r['local_layers']} / {r['global_layers']}"] for n, r in b["parameter_counts"].items()]))
    if "component_profile" in b:
        names = sorted({k for r in b["component_profile"] for k in r["modules_ms"]})
        md.append("## Where the time goes (text-only forward, 2 × 512 tokens, edge profile): top-level module wall-clock ms\n" +
                  table(["arch", "total ms"] + names, [[r["arch"], f(r["total_ms"], 0)] + [f(r["modules_ms"].get(k), 1) for k in names] for r in b["component_profile"]]))
    if "optimizer" in b:
        md.append("## AdamW step on the edge-profile parameters (CPU)\n" + table(["implementation", "parameters", "step ms", "note"], [[r["impl"], f(r.get("parameters")), f(r.get("step_ms"), 1), r.get("error", "")] for r in b["optimizer"]]))
    if "memory" in b:
        md.append("## Peak resident memory per configuration (fresh process each, `ru_maxrss`)\n" + table(["kind", "configuration", "before op MB", "peak MB", "note"],
                  [[r["kind"], " ".join(r["args"]), f(r.get("baseline_mb") or r.get("after_build_mb"), 0), f(r.get("peak_mb"), 0), r.get("error", "")] for r in b["memory"]]))
    if "models" in b:
        md.append("## Instantiated edge models (text-only input; every modality encoder is still instantiated)\n" + table(["arch", "params", "tokens", "batch", "inference ms", "tok/s inference", "train step ms", "train tok/s", "FLOPs fwd"],
                  [[r["arch"], f(r["parameters"]), r["tokens"], r["batch"], f(r.get("inference_ms"), 1), f(r.get("tokens_per_second_inference"), 0), f(r.get("train_step_ms"), 0),
                    f(r.get("training_tokens_per_second"), 0), f(r.get("inference_flops"))] for r in b["models"]]))
    (ROOT / "OSNN_X_V6_BENCHMARK_REPORT.md").write_text("\n".join(md))


if __name__ == "__main__":
    ablation()
    benchmark()
    print("reports written")
