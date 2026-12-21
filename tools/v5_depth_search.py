#!/usr/bin/env python3
"""Local-encoder depth search candidates (12 / 16 / 20 / 24 layers): exact parameter counts at the base width and
random-init stability diagnostics at a reduced width (depth is real, width is shrunk so it runs on CPU).
Candidates only - which depth is best has to be decided on real data."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osnn.factory import build_model  # noqa: E402
from osnn.v5.profiles import v5_profile_config  # noqa: E402

DEPTHS = (12, 16, 20, 24)


def main():
    torch.set_num_threads(1)
    rows = []
    for depth in DEPTHS:
        base = v5_profile_config("base", n_local_layers=depth)
        (ROOT / "configs/search" / f"osnn-x-v5-local-{depth}.json").write_text(
            json.dumps(base.to_dict(), indent=2, sort_keys=True) + "\n")
        with torch.device("meta"):
            params = sum(p.numel() for p in build_model(base).parameters())
            local = sum(p.numel() for p in build_model(base).local_encoder.parameters())
        small = v5_profile_config("edge", n_local_layers=depth, d_model=128, n_heads=4, chunk_tokens=128,
                                  max_context_tokens=1024, v5={"local_kv_heads": 2, "modalities": [], "moe_levels": []})
        torch.manual_seed(0)
        model = build_model(small).train()
        ids = torch.randint(1, 31999, (2, 512))
        start = time.perf_counter()
        out = model(ids)
        (out["logits"].square().mean() + out["chunk_logits"].square().mean()).backward()
        step_seconds = time.perf_counter() - start
        report = type("R", (), {})()
        from osnn.v5.training import TrainingDiagnostics
        layers = TrainingDiagnostics().layer_report(model, ids)["layers"]
        grads = [layer.attn.q_proj.weight.grad.norm().item() for layer in model.local_encoder.stack.layers]
        rms = [s["activation_rms"] for s in layers]
        rows.append({"local_layers": depth, "base_width_total_parameters": params, "base_width_local_encoder_parameters": local,
                     "stability_width": 128, "activation_rms_first": rms[0], "activation_rms_last": rms[-1],
                     "activation_rms_growth": rms[-1] / rms[0], "grad_norm_first_layer": grads[0],
                     "grad_norm_last_layer": grads[-1], "grad_ratio_max_over_min": max(grads) / max(min(grads), 1e-30),
                     "min_attention_entropy": min(s["attention_entropy"] for s in layers),
                     "mean_update_ratio": sum(s["update_ratio"] for s in layers) / len(layers),
                     "fwd_bwd_seconds_cpu": round(step_seconds, 2), "finite": bool(torch.isfinite(out["logits"]).all())})
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}))
    out = ROOT / "benchmarks/results/v5_depth_search.json"
    out.write_text(json.dumps({"note": "random-init diagnostics only; no accuracy claim", "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
