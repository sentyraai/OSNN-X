"""Shared helpers for the v6 capability probes / ablations (same synthetic probes, splits and budget as ablation_v5.py)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from ablation_v5 import BASE, MIN, auroc, ece, slice_inputs  # noqa: E402
from osnn.config import OSNNConfig  # noqa: E402
from osnn.factory import build_model  # noqa: E402
from osnn.v5.synthetic import probe_batch  # noqa: E402
from osnn.v5.training import warmup_cosine  # noqa: E402
from osnn.v6.migration import equivalence_options  # noqa: E402


def v6_options(mods=(), equivalent=True, **opts) -> dict:
    """Options for a v6 probe model. ``equivalent=True`` starts from the v5-equivalent implementation of every component of the minimal probe stack; keyword options switch v6 components on."""
    base = equivalence_options({**MIN, "modalities": list(mods)}) if equivalent else {**MIN, "modalities": list(mods)}
    base.update(opts)
    return base


def build_v6(extra=None, options=None):
    return build_model(OSNNConfig(architecture_version=6, v6=options or v6_options(), **{**BASE, **(extra or {})}).validate())


def aux_losses(out) -> torch.Tensor:
    loss = 0.01 * out["expert_balance_loss"]
    if out.get("router_z_loss") is not None:
        loss = loss + 1e-3 * out["router_z_loss"]
    if torch.is_tensor(out.get("group_balance_loss")):
        loss = loss + 1e-2 * out["group_balance_loss"]
    return loss


def evaluate_probe(model, val, val_n):
    model.eval()
    with torch.no_grad():
        scores = [model(**slice_inputs(val["inputs"], slice(s, s + 64)))["logits"][:, 1] for s in range(0, val_n, 64)]
    prob, y = torch.sigmoid(torch.cat(scores)), val["labels"]
    pred = (prob >= 0.5).float()
    tp, fp, fn, tn = [float(((pred == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    f1 = lambda a, b, c: 2 * a / max(1.0, 2 * a + b + c)
    hits = y[torch.argsort(-prob)]
    auprc = float((torch.cumsum(hits, 0) / torch.arange(1, len(hits) + 1) * hits).sum() / hits.sum().clamp_min(1.0))
    return {"accuracy": (tp + tn) / val_n, "auroc": auroc(prob, y), "auprc": auprc, "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2, "precision": tp / max(1.0, tp + fp),
            "attack_recall": tp / max(1.0, tp + fn), "false_positive_rate": fp / max(1.0, fp + tn), "false_negative_rate": fn / max(1.0, fn + tp), "ece": ece(prob, y),
            "brier": float(((prob - y) ** 2).mean())}


def train_probe(model, probe, seed, steps=300, batch_size=16, lr=3e-3, train_n=512, val_n=256, extra_loss=None, curve_every=0, params=None, amp=None):
    """Same optimisation recipe as ablation_v5.run_one. ``extra_loss(out, inputs, labels, idx) -> tensor`` adds terms."""
    cfg = model.config
    train, val = probe_batch(probe, train_n, 1000 + seed, cfg), probe_batch(probe, val_n, 9000 + seed, cfg)
    optimizer = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr, weight_decay=0.01)
    for group in optimizer.param_groups:
        group.setdefault("lr_mult", 1.0)
    gen, curve, started = torch.Generator().manual_seed(seed), [], time.perf_counter()
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_mult"] * warmup_cosine(step, 20, steps, 0.1)
        idx = torch.randint(0, train_n, (batch_size,), generator=gen)
        inputs = slice_inputs(train["inputs"], idx)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp == "bf16"):
            out = model(**inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][:, 1].float(), train["labels"][idx]) + aux_losses(out)
        if extra_loss is not None:
            loss = loss + extra_loss(out, inputs, train["labels"][idx], idx)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if curve_every and (step + 1) % curve_every == 0:
            curve.append((step + 1, float(loss.detach())))
    result = {"probe": probe, "seed": seed, "steps": steps, "parameters": sum(p.numel() for p in model.parameters()), "train_seconds": round(time.perf_counter() - started, 1),
              **evaluate_probe(model, val, val_n)}
    if curve:
        result["curve"] = curve
    return result, train, val


class RowCache:
    """Append-only JSONL cache keyed by (experiment, variant, seed): long experiments resume after an interruption (the sandbox restarted repeatedly during the original runs)."""

    def __init__(self, path):
        self.path, self.rows = Path(path), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[(row["experiment"], row["variant"], row["seed"])] = row

    def get(self, experiment, variant, seed):
        return self.rows.get((experiment, variant, seed))

    def put(self, row):
        self.rows[(row["experiment"], row["variant"], row["seed"])] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
