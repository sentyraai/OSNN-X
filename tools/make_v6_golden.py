#!/usr/bin/env python3
"""Regenerate tests/golden/v6_tiny.json: a self-generated REGRESSION ANCHOR for the current v6 implementation (detects unintended numerical changes; not an external reference)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from v6_helpers import full_inputs, tiny_model  # noqa: E402

KEYS = ("logits", "document_logits", "chunk_logits", "conflict_logits", "token_evidence_scores", "detection_signals", "p_attack", "p_novel", "document_embedding", "severity_logits")


def snapshot() -> dict:
    torch.manual_seed(123)
    model = tiny_model(seed=7).eval()
    torch.manual_seed(5)
    inputs = full_inputs()
    with torch.no_grad():
        out = model(**inputs)
    snap = {"parameter_count": model.parameter_count(), "verdict_state": out["verdict_state"].tolist(), "local_depth_used": out["local_depth_used"].tolist()}
    for key in KEYS:
        t = out[key].detach().float()
        snap[key] = {"shape": list(t.shape), "head": [round(v, 5) for v in t.flatten()[:12].tolist()], "sum": round(float(t.sum()), 4)}
    return snap


if __name__ == "__main__":
    path = ROOT / "tests/golden/v6_tiny.json"
    path.write_text(json.dumps(snapshot(), indent=1) + "\n")
    print("wrote", path)
