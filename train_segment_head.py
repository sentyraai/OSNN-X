#!/usr/bin/env python3
"""Train and calibrate the scanner's segment head over a local multilingual encoder.

    python train_segment_head.py --train train.jsonl --val val.jsonl --encoder ./multilingual-e5-small --output segment_head.pt

Rows are {"text": str, "label": 0 | 1}. The epoch is chosen by validation average precision; the flag and review thresholds are
the (1 - fpr) quantiles of the validation benign probabilities. Scan with:

    python -m osnn_scan scan PATH --checkpoint segment_head.pt --encoder ./multilingual-e5-small
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from osnn.segment_head import SegmentHead, save_head
from osnn_scan.segment_scorer import WINDOWING, WindowEncoder


def load_rows(path: str) -> tuple[list[str], torch.Tensor]:
    texts, labels = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("text"), str) or row.get("label") not in (0, 1):
            raise ValueError(f"{path}:{number}: expected a string 'text' and a 'label' of 0 or 1")
        texts.append(row["text"])
        labels.append(row["label"])
    if not texts:
        raise ValueError(f"{path} has no rows")
    return texts, torch.tensor(labels, dtype=torch.float32)


def encode(encoder: WindowEncoder, texts: list[str], labels: torch.Tensor, chunk: int = 2048) -> dict:
    """Flat window vectors plus per-document offsets and counts."""
    windows, counts, truncated = [], [], 0
    for text in texts:
        doc, cut = encoder.windows(text)
        windows += doc
        counts.append(len(doc))
        truncated += cut
    vectors = []
    for start in range(0, len(windows), chunk):
        vectors.append(encoder.vectors(windows[start:start + chunk]))
        print(f"encoded {min(start + chunk, len(windows))}/{len(windows)} windows", flush=True)
    counts = torch.tensor(counts)
    return {"vectors": torch.cat(vectors), "counts": counts, "offsets": counts.cumsum(0) - counts, "labels": labels,
            "truncated": truncated}


def batch(features: dict, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    counts, offsets = features["counts"][ids], features["offsets"][ids][:, None]
    slots = torch.arange(int(counts.max()))[None]
    mask = slots < counts[:, None]
    index = torch.where(mask, offsets + slots, offsets)
    return features["vectors"][index], mask


def predict(head: SegmentHead, features: dict, batch_size: int = 512) -> torch.Tensor:
    head.eval()
    with torch.inference_mode():
        return torch.cat([head(*batch(features, ids)) for ids in torch.arange(len(features["labels"])).split(batch_size)])


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    hits = labels[torch.argsort(scores, descending=True, stable=True)]
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum().clamp_min(1))


def train_head(train: dict, val: dict, epochs: int = 12, batch_size: int = 128, lr: float = 1e-3, weight_decay: float = 0.01,
               seed: int = 0, width: int = 128) -> tuple[SegmentHead, float]:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = SegmentHead(train["vectors"].shape[1], width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(train["labels"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (n // batch_size + 1))
    best, state = -1.0, None
    for epoch in range(epochs):
        head.train()
        for ids in torch.randperm(n, generator=generator).split(batch_size):
            loss = F.binary_cross_entropy_with_logits(head(*batch(train, ids)), train["labels"][ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        score = average_precision(predict(head, val), val["labels"])
        print(f"epoch {epoch + 1}: validation average precision {score:.4f}", flush=True)
        if score > best:
            best, state = score, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return head.eval(), best


def thresholds_from(probabilities: torch.Tensor, labels: torch.Tensor, flag_fpr: float = 0.01, review_fpr: float = 0.05) -> dict:
    """Probability thresholds at the requested benign false-positive rates."""
    if not 0 < flag_fpr <= review_fpr < 1:
        raise ValueError("need 0 < flag_fpr <= review_fpr < 1")
    benign = probabilities[labels == 0]
    if benign.numel() < 1 / flag_fpr:
        raise ValueError(f"validation needs at least {int(1 / flag_fpr)} benign rows to calibrate a {flag_fpr:.2%} rate")
    return {"flag": float(torch.quantile(benign, 1 - flag_fpr)), "review": float(torch.quantile(benign, 1 - review_fpr))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--encoder", required=True, help="local transformers encoder directory with safetensors weights")
    parser.add_argument("--output", default="segment_head.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flag-fpr", type=float, default=0.01)
    parser.add_argument("--review-fpr", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    args = parser.parse_args(argv)
    try:
        train_texts, train_labels = load_rows(args.train)
        val_texts, val_labels = load_rows(args.val)
        if len(set(val_labels.tolist())) < 2 or len(set(train_labels.tolist())) < 2:
            raise ValueError("train and val must each contain both labels")
        encoder = WindowEncoder(args.encoder, args.device, args.precision)
        train_features = encode(encoder, train_texts, train_labels)
        val_features = encode(encoder, val_texts, val_labels)
        head, best = train_head(train_features, val_features, args.epochs, args.batch_size, args.lr, seed=args.seed)
        probabilities = torch.sigmoid(predict(head, val_features))
        thresholds = thresholds_from(probabilities, val_labels, args.flag_fpr, args.review_fpr)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    metadata = {"seed": args.seed, "val_average_precision": best, "train_rows": len(train_texts), "val_rows": len(val_texts),
                "train_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
                "val_sha256": hashlib.sha256(Path(args.val).read_bytes()).hexdigest(),
                "flag_fpr": args.flag_fpr, "review_fpr": args.review_fpr,
                "truncated_documents": train_features["truncated"] + val_features["truncated"]}
    save_head(args.output, head, thresholds, WINDOWING, metadata)
    print(json.dumps({"output": args.output, "thresholds": thresholds, **metadata}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
