#!/usr/bin/env python3
"""Fit the v6 open-set detectors on a FIT split and the calibrated combiner / verdict thresholds on a disjoint CALIBRATION split, then write a new checkpoint whose
metadata records the calibration:
    python calibrate_v6.py --checkpoint osnn-x-v6.pt --fit fit.jsonl --calibration cal.jsonl --output osnn-x-v6.calibrated.pt"""
import argparse
import json
import sys

import torch
from torch.utils.data import DataLoader

import train as v4
from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.splits import assert_group_separation, assert_unseen_by_checkpoint
from osnn.v5.media import MediaLimits
from osnn.v6.calibration import calibrate, fit_detectors
from osnn.v6.data import JsonlSecurityDatasetV6, V6BatchSampler, V6Collator


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fit", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32",
                   help="must match the inference precision used by OSNNScorer")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--target-fpr", type=float, default=0.01)
    p.add_argument("--target-fnr", type=float, default=0.01)
    p.add_argument("--media-root")
    args = p.parse_args(argv)
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = OSNNConfig.from_dict(bundle["config"])
    model = build_model(cfg)
    model.load_state_dict(bundle["state_dict"], strict=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is unavailable")
    if args.precision == "fp16" and device.type != "cuda":
        p.error("FP16 calibration is supported only on CUDA")
    if args.precision == "bf16" and device.type not in ("cpu", "cuda"):
        p.error("BF16 calibration is supported only on CPU/CUDA")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("This CUDA device does not support BF16")
    model.to(device)
    datasets = [JsonlSecurityDatasetV6(path, cfg) for path in (args.fit, args.calibration)]
    metadata = bundle.get("metadata", {})
    if not metadata.get("train_source_ids"):
        print("warning: the checkpoint records no training group ids; overlap with the training data cannot be checked", file=sys.stderr)
    for ds, name in zip(datasets, ("the fit split", "the calibration split")):
        assert_unseen_by_checkpoint(ds, metadata, name)
    assert_group_separation(datasets[0], datasets[1], "the fit split", "the calibration split")
    loaders = [DataLoader(ds, batch_sampler=V6BatchSampler(ds, args.batch_size, shuffle=False),
                          collate_fn=V6Collator(cfg, args.media_root, MediaLimits())) for ds in datasets]
    fit = fit_detectors(model, loaders[0], device, precision=args.precision)
    cal = calibrate(model, loaders[1], device, args.target_fpr, args.target_fnr, precision=args.precision)
    bundle["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    bundle.setdefault("metadata", {}).update(verdict_calibrated=True, v6_calibration_precision=args.precision,
                               v6_detector_fit=fit, v6_calibration=cal, fit_split=args.fit, calibration_split=args.calibration)
    v4._atomic_checkpoint(args.output, bundle)
    print(json.dumps({"fit": fit, "calibration": cal}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
