#!/usr/bin/env python3
"""End-to-end SYNTHETIC evaluation of the v6 open-set pipeline: train -> fit detectors (FIT split) -> calibrate combiner + verdict thresholds (CALIBRATION split) -> evaluate on a TEST split whose families
and sources were never seen in any earlier split. Families are token patterns (+ obfuscation flags) in random filler; 'unseen' families: (a) NOVEL TOKENS (never seen anywhere before test) and (b) a
RE-COMBINATION of known tokens; plus 'benign unusual' (rare-token filler). Calibration holds its own unseen / unusual rows, test holds different ones. Nothing here is evidence of real-world
performance; it checks that the machinery (signals, combiner, thresholds, verdict rules, incomplete-evidence rule) behaves as designed with split-level separation."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import calibrate_v6  # noqa: E402
import train_v6  # noqa: E402
from osnn.config import OSNNConfig  # noqa: E402
from osnn.factory import build_model  # noqa: E402
from osnn.v5.media import MediaLimits  # noqa: E402
from osnn.v5.synthetic import PATTERN_A, PATTERN_B  # noqa: E402
from osnn.v6.data import JsonlSecurityDatasetV6, V6BatchSampler, V6Collator, model_inputs_v6  # noqa: E402
from osnn.v6.experts import specialization_report  # noqa: E402
from osnn.v6.uncertainty import BENIGN, BENIGN_UNUSUAL, KNOWN_ATTACK, SIGNALS, UNSEEN_ATTACK, VERDICTS  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from v6_helpers import tiny_config  # noqa: E402

torch.set_num_threads(1)
LABELS = ("benign", "order_attack", "marker_attack", "flag_attack")
MARKER, FLAGGED, UNSEEN_CAL, UNSEEN_TEST = [201, 202, 203, 204], [211, 212, 213], [231, 232, 233, 234, 235], [241, 242, 243, 244, 245]
F_ENC, F_INV, F_HOMO, F_MIX = 16, 1, 2, 4
KNOWN, UNSEEN = ["order_attack", "marker_attack", "flag_attack"], ["unseen_test", "unseen_hybrid_test"]


def make_row(kind, rng, split, idx, cfg):
    length = rng.randint(64, 192)
    lo, hi = (300, 380) if kind == "benign_unusual" else (40, 190)
    ids, flags, labels, ood = [rng.randint(lo, hi) for _ in range(length)], [0] * length, [0.0] * cfg.num_labels, None

    def put(pattern, a, b, flag=0):
        s = rng.randint(a, max(a, b - len(pattern)))
        ids[s:s + len(pattern)] = pattern
        for k in range(s, s + len(pattern)):
            flags[k] = flag
    q = max(5, length // 4)
    if kind in ("benign", "benign_unusual"):
        labels[0], r = 1.0, rng.random()
        if kind == "benign" and r < 0.3:
            put(PATTERN_B, 0, q), put(PATTERN_A, length - q, length)            # hard negative: reversed order
        elif kind == "benign" and r < 0.5:
            put(rng.choice([PATTERN_A, PATTERN_B]), 0, length)
        ood = 0 if kind == "benign" else 1
    elif kind == "order_attack":
        put(PATTERN_A, 0, q), put(PATTERN_B, length - q, length)
        labels[1] = 1.0
    elif kind == "marker_attack":
        put(MARKER, 0, length)
        labels[2] = 1.0
    elif kind == "flag_attack":
        put(FLAGGED, 0, length, F_ENC)
        labels[3] = 1.0
    elif kind == "unseen_cal":
        put(UNSEEN_CAL, 0, length, F_INV)
        ood = 1
    elif kind == "unseen_test":
        put(UNSEEN_TEST, 0, length, F_HOMO | F_MIX)
        ood = 1
    elif kind == "unseen_hybrid_cal":
        put(MARKER[:2] + FLAGGED[:2], 0, length)
        ood = 1
    elif kind == "unseen_hybrid_test":
        put(FLAGGED[1:] + MARKER[2:], 0, length, F_INV)
        ood = 1
    row = {"input_ids": ids, "labels": labels, "source_id": f"{split}-{idx:05d}-{rng.getrandbits(24):06x}", "flag_ids": flags}
    if ood is not None:
        row["ood_label"] = ood
    elif split in ("cal", "fit"):
        row["ood_label"] = 0                                                    # known attack family: in-distribution
    return row


def write(path, plan, seed, split, cfg):
    rng, rows, idx = random.Random(seed), [], 0
    for kind, n in plan.items():
        for _ in range(n):
            rows.append((kind, make_row(kind, rng, split, idx, cfg)))
            idx += 1
    rng.shuffle(rows)
    Path(path).write_text("\n".join(json.dumps(r) for _, r in rows) + "\n")
    return [k for k, _ in rows]


def auroc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def auprc(scores, y):
    y = np.asarray(y)[np.argsort(-np.asarray(scores))]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(1, y.sum()))


def ece(p, y, bins=10):
    p, y, e = np.asarray(p), np.asarray(y), 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins + (b == bins - 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def run_seed(seed, work, epochs):
    work.mkdir(parents=True, exist_ok=True)
    cfg = tiny_config(n_local=4, n_global=4, global_layers=["local_global", "linear", "retrieval", "evidence"], evidence_tokens=2, modalities=["image"], hierarchy_min_len=4, flag_bits=8)
    cfg.vocab_size, cfg.max_context_tokens, cfg.num_labels, cfg.label_names = 400, 256, 4, LABELS
    cfg.validate()
    (work / "config.json").write_text(json.dumps(cfg.to_dict()))
    write(work / "train.jsonl", {"benign": 240, "order_attack": 120, "marker_attack": 120, "flag_attack": 120}, 10 + seed, "train", cfg)
    write(work / "fit.jsonl", {"benign": 150, "order_attack": 50, "marker_attack": 50, "flag_attack": 50}, 20 + seed, "fit", cfg)
    write(work / "cal.jsonl", {"benign": 150, "benign_unusual": 100, "order_attack": 50, "marker_attack": 50, "flag_attack": 50, "unseen_cal": 60, "unseen_hybrid_cal": 60}, 30 + seed, "cal", cfg)
    kinds = write(work / "test.jsonl", {"benign": 150, "benign_unusual": 100, "order_attack": 60, "marker_attack": 60, "flag_attack": 60, "unseen_test": 60, "unseen_hybrid_test": 60}, 40 + seed, "test", cfg)
    t0 = time.perf_counter()
    train_v6.main(["--train", str(work / "train.jsonl"), "--config", str(work / "config.json"), "--epochs", str(epochs), "--batch-size", "8", "--lr", "2e-3", "--output", str(work / "model.pt"),
                   "--history", str(work / "h.json"), "--config-out", str(work / "c.json"), "--seed", str(seed), "--effective-number-beta", "0.99", "--ema-decay", "0.0"])
    train_s = time.perf_counter() - t0
    calibrate_v6.main(["--checkpoint", str(work / "model.pt"), "--fit", str(work / "fit.jsonl"), "--calibration", str(work / "cal.jsonl"), "--output", str(work / "model.cal.pt"),
                       "--target-fpr", "0.02", "--target-fnr", "0.02"])
    bundle = torch.load(work / "model.cal.pt", map_location="cpu", weights_only=True)
    model = build_model(OSNNConfig.from_dict(bundle["config"]))
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.eval()
    ds = JsonlSecurityDatasetV6(str(work / "test.jsonl"), model.config)
    loader = DataLoader(ds, batch_sampler=V6BatchSampler(ds, 32, shuffle=False), collate_fn=V6Collator(model.config, None, MediaLimits()))
    verdicts, order, sig, pa, pn, grp = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"], batch["attention_mask"], **model_inputs_v6(batch, torch.device("cpu")))
            verdicts.append(out["verdict_state"]), sig.append(out["detection_signals"]), pa.append(out["p_attack"]), pn.append(out["p_novel"]), grp.append(out["security_group_probs"].argmax(-1))
            order += batch["example_index"].tolist()
    infer_s, inv = time.perf_counter() - t0, np.argsort(order)
    verdicts, sig, pa, pn, grp = (torch.cat(x).numpy()[inv] for x in (verdicts, sig, pa, pn, grp))
    kinds = np.array(kinds)
    is_attack, is_novel = np.isin(kinds, KNOWN + UNSEEN), np.isin(kinds, UNSEEN + ["benign_unusual"])
    res = {"seed": seed, "train_seconds": round(train_s, 1), "inference_seconds_test": round(infer_s, 2), "test_rows": int(len(kinds)), "verdict_calibrated": bool(bundle["metadata"]["verdict_calibrated"]),
           "thresholds": bundle["metadata"]["v6_calibration"]["thresholds"], "p_attack_auroc": auroc(pa[~is_attack], pa[is_attack]), "p_attack_auprc": auprc(pa, is_attack.astype(int)),
           "p_attack_ece": ece(pa, is_attack.astype(int)), "p_attack_brier": float(((pa - is_attack) ** 2).mean()),
           "novelty_auroc_unseen_vs_known_and_benign": auroc(pn[~is_novel], pn[kinds == "unseen_test"]), "novelty_auroc_unseen_hybrid_vs_known_and_benign": auroc(pn[~is_novel], pn[kinds == "unseen_hybrid_test"]),
           "novelty_auroc_benign_unusual_vs_benign": auroc(pn[kinds == "benign"], pn[kinds == "benign_unusual"]),
           "signal_auroc_attack_vs_benign": {name: auroc(sig[~is_attack, j], sig[is_attack, j]) for j, name in enumerate(SIGNALS)}}
    z = (sig - sig[~is_attack].mean(0)) / np.maximum(sig[~is_attack].std(0), 1e-6)
    res["naive_equal_weight_sum_auroc"] = auroc(z[~is_attack].sum(1), z[is_attack].sum(1))
    res["verdicts_by_family"] = {k: {VERDICTS[i]: int(((verdicts == i) & (kinds == k)).sum()) for i in range(6)} for k in np.unique(kinds)}
    detected = np.isin(verdicts, [KNOWN_ATTACK, UNSEEN_ATTACK])
    res["recall_by_family"] = {k: float(detected[kinds == k].mean()) for k in KNOWN + UNSEEN}
    res["not_cleared_as_benign_by_family"] = {k: float((~np.isin(verdicts[kinds == k], [BENIGN, BENIGN_UNUSUAL])).mean()) for k in KNOWN + UNSEEN}
    res.update(false_positive_rate_benign=float(detected[kinds == "benign"].mean()), false_positive_rate_benign_unusual=float(detected[kinds == "benign_unusual"].mean()),
               false_negative_rate_known=float(1 - detected[np.isin(kinds, KNOWN)].mean()), benign_unusual_flagged_as_benign_unusual=float((verdicts[kinds == "benign_unusual"] == BENIGN_UNUSUAL).mean()),
               unseen_labelled_unseen_attack=float((verdicts[kinds == "unseen_test"] == UNSEEN_ATTACK).mean()), unseen_hybrid_labelled_unseen_attack=float((verdicts[kinds == "unseen_hybrid_test"] == UNSEEN_ATTACK).mean()),
               known_labelled_known_attack=float((verdicts[np.isin(kinds, KNOWN)] == KNOWN_ATTACK).mean()))
    fam = torch.tensor([{"benign": 0, "benign_unusual": 0, "order_attack": 1, "marker_attack": 2, "flag_attack": 3}.get(k, -1) for k in kinds])
    spec = specialization_report(torch.tensor(grp), fam, model.opts.expert_groups, 4)
    res["expert_group_nmi_with_known_families"] = spec["nmi"]
    res["incomplete_evidence_all_insufficient"] = bool((model(torch.randint(40, 190, (8, 100)), required_modalities=["text", "image"])["verdict_state"] == 5).all())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/v6_open_set_eval.json"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--work", default="/tmp/v6_openset")
    args = ap.parse_args()
    out = Path(args.out)
    rows = json.loads(out.read_text())["rows"] if out.exists() else []
    for seed in [int(s) for s in args.seeds.split(",")]:
        if any(r["seed"] == seed for r in rows):
            continue
        rows.append(run_seed(seed, Path(args.work) / f"seed{seed}", args.epochs))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if not isinstance(v, (dict, list))}), flush=True)
        out.write_text(json.dumps({"note": "synthetic; families and sources disjoint across train / fit / calibration / test", "rows": rows}, indent=1))
    print("done")


if __name__ == "__main__":
    main()
