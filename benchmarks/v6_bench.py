#!/usr/bin/env python3
"""v6 performance engineering benchmarks (CPU only: no GPU in this environment, so VRAM / FlashAttention-on-GPU / GPU-fused-kernel numbers are NOT measured and not claimed). Single thread, float32
unless stated, median of repeated timed runs after warm-up (the VM is shared: expect ~+-15 % timing noise). Peak memory is measured per configuration in a fresh process (ru_maxrss)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osnn.factory import build_model  # noqa: E402
from osnn.layers import BlockConfig, TransformerBlock  # noqa: E402
from osnn.layers.feed_forward import FeedForward  # noqa: E402
from osnn.layers.normalization import RMSNorm  # noqa: E402
from osnn.v5.profiles import PROFILES as V5P, v5_profile_config as v5_profile  # noqa: E402
from osnn.v6.adaptive_depth import AdaptiveDepthStack  # noqa: E402
from osnn.v6.attention import linear_attention, make_favor_projection, softmax_attention_reference  # noqa: E402
from osnn.v6.layers import FusedRMSNorm, GLUFeedForward, V6Block, V6BlockSpec  # noqa: E402
from osnn.v6.profiles import parameter_count_report, v6_profile_config  # noqa: E402

torch.set_num_threads(1)


def timeit(fn, repeats=5, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000.0


def flops(fn):
    with FlopCounterMode(display=False) as c:
        fn()
    return c.get_total_flops()


def rel_err(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def bench_attention(lengths, B=1, H=8, D=64):
    rows = []
    for S in lengths:
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(B, H, S, D, generator=g) for _ in range(3))
        truth, proj = (softmax_attention_reference(q, k, v) if S <= 1024 else None), make_favor_projection(D, 128)
        methods = {"sdpa (exact)": lambda q, k, v: F.scaled_dot_product_attention(q, k, v), "explicit softmax (math)": lambda q, k, v: torch.softmax(q @ k.transpose(-1, -2) / D ** 0.5, -1) @ v,
                   "linear elu": lambda q, k, v: linear_attention(q, k, v), "linear FAVOR+ m=128": lambda q, k, v: linear_attention(q, k, v, None, "favor", proj)}
        for name, fn in methods.items():
            if "math" in name and S > 2048:
                continue
            row = {"S": S, "method": name}
            try:
                row["forward_ms"] = timeit(lambda: fn(q, k, v), 3 if S >= 2048 else 5)
                qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
                row["forward_backward_ms"] = timeit(lambda: fn(qq, kk, vv).sum().backward(), 3 if S >= 2048 else 5)
                row["flops_forward"] = flops(lambda: fn(q, k, v))
                if truth is not None:
                    row["rel_error_vs_float64_softmax"] = rel_err(fn(q, k, v), truth)
            except Exception as exc:                                    # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print("attn", {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in row.items()}, flush=True)
    return rows


def bench_norm_ffn():
    rows, x, w = [], torch.randn(8, 512, 1024), torch.randn(1024)
    ref, fused, ln = RMSNorm(1024), FusedRMSNorm(1024), torch.nn.LayerNorm(1024)
    ref.weight.data, fused.weight.data = w.clone(), w.clone()
    truth = (x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.double()
    for dtype in (torch.float32, torch.bfloat16):
        xd = x.to(dtype)
        for name, mod in (("RMSNorm (v5 reference)", ref), ("RMSNorm (v6 FusedRMSNorm)", fused), ("LayerNorm", ln)):
            xr = xd.clone().requires_grad_()
            row = {"op": name, "dtype": str(dtype).split(".")[-1], "forward_ms": timeit(lambda: mod(xd)), "forward_backward_ms": timeit(lambda: mod(xr).sum().backward())}
            if "RMS" in name:
                row["max_abs_error_vs_float64"] = float((mod(xd).double() - truth).abs().max())
            rows.append(row)
            print("norm", row, flush=True)
    d, xs = 512, torch.randn(4, 512, 512)
    for name, mod in (("SwiGLU v5 (2 matmuls)", FeedForward(d, 4.0, "swiglu")), ("SwiGLU v6 fused gate+up", GLUFeedForward(d, 4.0, "swiglu")),
                      ("SwiGLU v6 fused + rank-64 down", GLUFeedForward(d, 4.0, "swiglu", down_rank=64)), ("GEGLU v6 fused", GLUFeedForward(d, 4.0, "geglu")),
                      ("GELU MLP expansion 4", GLUFeedForward(d, 4.0, "gelu"))):
        xr = xs.clone().requires_grad_()
        rows.append({"op": name, "parameters": sum(p.numel() for p in mod.parameters()), "forward_ms": timeit(lambda: mod(xs)), "forward_backward_ms": timeit(lambda: mod(xr).sum().backward()),
                     "flops_forward": flops(lambda: mod(xs))})
        print("ffn", rows[-1], flush=True)
    return rows


def bench_block():
    rows, d, H, S, B = [], 256, 8, 256, 4
    v6 = V6Block(V6BlockSpec(d_model=d, num_heads=H, num_kv_heads=2, layerscale_init=0.1, qk_norm=True).validate()).eval()
    v5 = TransformerBlock(BlockConfig(d, H, num_kv_heads=2, ffn_kind="swiglu", norm="rmsnorm", qk_norm=True, layerscale_init=0.1, rope=True).validate()).eval()
    x, pos = torch.randn(B, S, d), torch.arange(S).float().expand(B, S)
    valid, allowed = torch.ones(B, S, dtype=torch.bool), torch.ones(B, 1, S, S, dtype=torch.bool)
    for name, mod in (("v5 TransformerBlock", v5), ("v6 V6Block (fused qkv / glu / rms)", v6)):
        for dtype in ("float32", "bfloat16"):
            ctx = (lambda: torch.autocast("cpu", dtype=torch.bfloat16)) if dtype == "bfloat16" else (lambda: torch.autocast("cpu", enabled=False))
            xr = x.clone().requires_grad_()

            def fwd():
                with ctx():
                    return mod(x, pos, allowed, valid)

            def fb():
                with ctx():
                    out = mod(xr, pos, allowed, valid)
                out.float().sum().backward()
            rows.append({"block": name, "dtype": dtype, "forward_ms": timeit(fwd), "forward_backward_ms": timeit(fb)})
            print("block", rows[-1], flush=True)
    info = {"cxx_compiler": shutil.which("g++") or shutil.which("gcc") or shutil.which("c++"), "torch": torch.__version__}
    try:
        compiled = torch.compile(v6, mode="default")
        t0 = time.perf_counter()
        compiled(x, pos, allowed, valid)
        info.update(compile_seconds=round(time.perf_counter() - t0, 1), compiled_forward_ms=timeit(lambda: compiled(x, pos, allowed, valid)), eager_forward_ms=timeit(lambda: v6(x, pos, allowed, valid)),
                    max_abs_diff=float((compiled(x, pos, allowed, valid) - v6(x, pos, allowed, valid)).abs().max()))
    except Exception as exc:                                             # noqa: BLE001
        info["torch_compile_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print("compile", info, flush=True)
    return rows, info


def bench_adaptive():
    """Controlled compute saving: a fraction of rows is allowed to leave after layer 4 of 12 (exit decisions forced), so the measurement isolates the batch-compaction mechanism."""
    d, L, N, T, out = 256, 12, 16, 128, []
    spec = V6BlockSpec(d_model=d, num_heads=8, num_kv_heads=2, layerscale_init=0.1).validate()
    from osnn.layers.masks import build_pattern_mask
    from osnn.layers.positional import local_positions
    for frac in (0.0, 0.5, 1.0):
        torch.manual_seed(0)
        st = AdaptiveDepthStack(spec, L, 8, [4, 8], 4, 0.5, 1.0, 1.0).eval()
        x, valid = torch.randn(N, T, d), torch.ones(N, T, dtype=torch.bool)
        pos = local_positions(valid)
        allowed = build_pattern_mask("full", pos, pos, valid, valid)
        k = int(round(frac * N))
        marker = torch.zeros(N, dtype=torch.bool)
        marker[:k] = True
        st.exit_allowed = lambda logits, halt, risk, val, m=marker: ((m if halt.shape[0] == N else torch.zeros(halt.shape[0], dtype=torch.bool)), {})
        full_ms, ad_ms = timeit(lambda: st(x, pos, allowed, valid)), timeit(lambda: st(x, pos, allowed, valid, adaptive=True))
        out.append({"rows_exiting_at_layer_4": k, "of_rows": N, "layers": L, "full_depth_ms": full_ms, "adaptive_ms": ad_ms, "speedup": full_ms / ad_ms, "ideal_layer_fraction": 1.0 - (k / N) * (L - 4) / L})
        print("adaptive", out[-1], flush=True)
    return out


def bench_components(tokens=512, profile="edge"):
    """Wall-clock share of every top-level module in a text-only forward pass (v5 vs v6)."""
    rows = []
    for arch, make in (("v5", lambda: v5_profile(profile)), ("v6", lambda: v6_profile_config(profile))):
        torch.manual_seed(0)
        cfg = make()
        cfg.vocab_size = min(cfg.vocab_size, 32000)
        model = build_model(cfg).eval()
        ids, spent, handles = torch.randint(10, 31000, (2, tokens)), {}, []
        for name, mod in model.named_children():
            def pre(m, a):
                m._t0 = time.perf_counter()

            def post(m, a, o, n=name):
                spent[n] = spent.get(n, 0.0) + time.perf_counter() - m._t0
            handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
        with torch.no_grad():
            model(ids)
            spent.clear()
            t0 = time.perf_counter()
            for _ in range(3):
                model(ids)
            total = (time.perf_counter() - t0) / 3
        [h.remove() for h in handles]
        rows.append({"arch": arch, "profile": profile, "tokens": tokens, "total_ms": total * 1000, "modules_ms": {k: v / 3 * 1000 for k, v in sorted(spent.items(), key=lambda kv: -kv[1])[:8]}})
        print("components", arch, {k: round(v) for k, v in rows[-1]["modules_ms"].items()}, flush=True)
        del model
    return rows


def bench_optimizer(profile="edge"):
    rows = []
    for impl, kw in (("foreach", dict(foreach=True)), ("for-loop", dict(foreach=False)), ("fused", dict(fused=True))):
        torch.manual_seed(0)
        model = build_model(v6_profile_config(profile))
        for p in model.parameters():
            p.grad = torch.randn_like(p) * 1e-3
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, **kw)
            rows.append({"impl": impl, "parameters": model.parameter_count(), "step_ms": timeit(opt.step, repeats=3, warmup=1)})
        except Exception as exc:                                       # noqa: BLE001
            rows.append({"impl": impl, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
        print("optimizer", rows[-1], flush=True)
        del model
    return rows


def _child(argv):
    """Peak resident set of ONE configuration in a fresh process (ru_maxrss is a high-water mark, so isolation is required)."""
    def rss():                                   # VmHWM = high-water RSS of THIS process image (ru_maxrss is inherited across fork/exec and would report the parent's peak)
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
        return float("nan")
    out = {"kind": argv[0], "args": argv[1:]}
    if argv[0] == "attention":
        S, method = int(argv[1]), argv[2]
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(1, 8, S, 64, generator=g, requires_grad=True) for _ in range(3))
        proj = make_favor_projection(64, 128)
        fn = {"sdpa": lambda: F.scaled_dot_product_attention(q, k, v), "math": lambda: torch.softmax(q @ k.transpose(-1, -2) / 8.0, -1) @ v, "linear": lambda: linear_attention(q, k, v),
              "favor": lambda: linear_attention(q, k, v, None, "favor", proj)}[method]
        out["baseline_mb"] = rss()
        fn().sum().backward()
        out["peak_mb"] = rss()
    else:
        arch, profile, tokens, mode = argv[1], argv[2], int(argv[3]), argv[4]
        cfg = (v5_profile if arch == "v5" else v6_profile_config)(profile)
        cfg.vocab_size = min(cfg.vocab_size, 32000)
        model = build_model(cfg)
        import gc
        gc.collect()
        out["after_build_mb"] = rss()
        ids = torch.randint(10, 31000, (1, tokens))
        if mode == "infer":
            with torch.no_grad():
                model.eval()
                model(ids)
        else:
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            o = model(ids)
            (o["logits"].sum() + o["expert_balance_loss"]).backward()
            opt.step()
        out["peak_mb"], out["parameters"] = rss(), model.parameter_count()
    print("CHILD " + json.dumps(out))


def bench_memory():
    rows = []
    configs = [["attention", str(S), m] for S in (1024, 4096) for m in ("sdpa", "math", "linear", "favor") if not (m == "math" and S > 2048)]
    configs += [["model", arch, "edge", str(T), mode] for T, mode in ((512, "infer"), (2048, "infer"), (512, "train")) for arch in ("v5", "v6")]
    for cfg in configs:
        r = subprocess.run([sys.executable, __file__, "--child", *cfg], capture_output=True, text=True, timeout=280)
        line = next((l for l in r.stdout.splitlines() if l.startswith("CHILD ")), None)
        rows.append(json.loads(line[6:]) if line else {"kind": cfg[0], "args": cfg[1:], "error": (r.stderr or "no output")[-200:]})
        print("memory", rows[-1], flush=True)
    return rows


def bench_models(lengths, profile="edge"):
    rows = []
    for arch, make in (("v5", lambda: v5_profile(profile)), ("v6", lambda: v6_profile_config(profile))):
        torch.manual_seed(0)
        cfg = make()
        cfg.vocab_size = min(cfg.vocab_size, 32000)
        model = build_model(cfg).eval()
        for S in lengths:
            ids = torch.randint(10, 31000, (1 if S > 1024 else 2, S))
            row = {"profile": profile, "arch": arch, "parameters": model.parameter_count(), "tokens": S, "batch": ids.shape[0]}
            try:
                with torch.no_grad():
                    row["inference_ms"] = timeit(lambda: model(ids), repeats=3, warmup=1)
                    row["inference_flops"] = flops(lambda: model(ids))
                row["tokens_per_second_inference"] = ids.numel() / (row["inference_ms"] / 1000)
                if S <= 512:
                    model.train()
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

                    def step():
                        o = model(ids)
                        (o["logits"].sum() + o["expert_balance_loss"]).backward()
                        opt.step(); opt.zero_grad(set_to_none=True)
                    row["train_step_ms"] = timeit(step, repeats=2, warmup=1)
                    row["training_tokens_per_second"] = ids.numel() / (row["train_step_ms"] / 1000)
                    del opt
                    model.eval()
            except Exception as exc:                                     # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print("model", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del model
    return rows


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return _child(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/v6_bench.json"))
    ap.add_argument("--sections", default="attention,norm_ffn,block,adaptive,params,components,optimizer,memory,models")
    ap.add_argument("--force", default="")
    args = ap.parse_args()
    out, force = Path(args.out), set(args.force.split(","))
    result = json.loads(out.read_text()) if out.exists() else {}
    result["environment"] = {"python": platform.python_version(), "torch": torch.__version__, "cpu_count": os.cpu_count(), "threads_used": 1, "cuda_available": torch.cuda.is_available(),
                             "total_ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 2), "platform": platform.platform()}

    def section(name, key, fn):
        if name in args.sections.split(",") and (key not in result or name in force):
            result[key] = fn()
            out.write_text(json.dumps(result, indent=1, default=str))
    section("attention", "attention", lambda: bench_attention([128, 256, 512, 1024, 2048, 4096]))
    section("norm_ffn", "norm_ffn", bench_norm_ffn)
    if "block" in args.sections.split(",") and ("block" not in result or "block" in force):
        result["block"], result["torch_compile"] = bench_block()
        out.write_text(json.dumps(result, indent=1, default=str))
    section("adaptive", "adaptive_depth", bench_adaptive)

    def params():
        v5c = {}
        for name in V5P:
            with torch.device("meta"):
                v5c[name] = sum(p.numel() for p in build_model(v5_profile(name)).parameters())
        result["parameter_counts_v5"] = v5c
        return parameter_count_report()
    section("params", "parameter_counts", params)
    section("components", "component_profile", bench_components)
    section("optimizer", "optimizer", bench_optimizer)
    section("memory", "memory", bench_memory)
    section("models", "models", lambda: bench_models([256, 512, 1024]))
    out.write_text(json.dumps(result, indent=1, default=str))
    print("done")


if __name__ == "__main__":
    main()
