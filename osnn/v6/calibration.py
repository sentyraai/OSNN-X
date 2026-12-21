"""Post-hoc fitting of the v6 open-set detectors, the calibrated combiner and the verdict thresholds. Three DISJOINT splits are expected (the caller owns source-/campaign-level separation):
  fit          reference statistics: multi-centre SVDD centres (benign), tied-covariance Mahalanobis (known classes), shift-monitor bank
  calibration  combiner NLL fit (novelty, attack | in-distribution, attack | novel) and verdict thresholds at the requested FPR / FNR
  test         never touched here
Labels: ``labels[:, benign_label_index] >= 0.5`` = benign; any other positive label = known attack. ``ood_labels`` 0 = in-distribution (benign normal AND known attacks), 1 = novel
(unseen attacks, which carry no known label, AND merely unusual benign rows), -1 = unknown. A checkpoint reports ``verdict_calibrated = False`` until this has been run."""
from __future__ import annotations

import torch
from contextlib import nullcontext

from .data import model_inputs_v6
from .uncertainty import SIGNALS, VerdictPolicy


@torch.no_grad()
def collect(model, loader, device, precision: str = "fp32") -> dict:
    model.eval()
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32, bf16, or fp16")
    device_type = torch.device(device).type
    if precision == "fp16" and device_type != "cuda":
        raise ValueError("FP16 calibration is supported only on CUDA")
    if precision == "bf16" and device_type not in ("cpu", "cuda"):
        raise ValueError("BF16 calibration is supported only on CPU/CUDA")
    if precision == "bf16" and device_type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16")
    keep = {k: [] for k in ("embedding", "logits", "signals", "labels", "ood", "complete", "epistemic", "p_attack", "p_novel")}
    for batch in loader:
        amp_context = (torch.autocast(device_type=device_type, dtype=amp_dtype)
                       if amp_dtype is not None else nullcontext())
        with amp_context:
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), **model_inputs_v6(batch, device))
        B = batch["labels"].shape[0]
        keep["embedding"].append(out["document_embedding"].float().cpu())
        keep["logits"].append(out["logits"].float().cpu())
        keep["signals"].append(out["detection_signals"].float().cpu())
        keep["labels"].append(batch["labels"].float())
        keep["ood"].append(batch["ood_labels"].float() if "ood_labels" in batch else torch.full((B,), -1.0))
        keep["complete"].append(out["evidence_complete"].cpu())
        keep["epistemic"].append(out.get("epistemic_uncertainty", torch.zeros(B, device=device)).float().cpu())
        keep["p_attack"].append(out["p_attack"].float().cpu())
        keep["p_novel"].append(out["p_novel"].float().cpu())
    return {k: torch.cat(v) for k, v in keep.items()}


def fit_detectors(model, loader, device, benign_index: int | None = None, precision: str = "fp32") -> dict:
    benign_index = model.opts.benign_label_index if benign_index is None else benign_index
    data = collect(model, loader, device, precision)
    benign = data["labels"][:, benign_index] >= 0.5
    if int(benign.sum()) < 4:
        raise ValueError("detector fitting needs at least four benign rows")
    classes = torch.zeros(data["labels"].shape[0], dtype=torch.long)
    attack_cols = [c for c in range(data["labels"].shape[1]) if c != benign_index]
    if attack_cols:
        classes = torch.where(data["labels"][:, attack_cols].sum(1) > 0, data["labels"][:, attack_cols].argmax(1) + 1, classes)
    emb = data["embedding"].to(device)
    with torch.no_grad():
        model.svdd6.fit_reference(emb[benign.to(device)])
        model.mahal6.fit(emb, classes.to(device))
        model.shift.fit_reference(emb[benign.to(device)], batch_size=min(32, int(benign.sum()) // 2), n_boot=60)
    return {"benign_rows": int(benign.sum()), "rows": int(emb.shape[0]), "oas_shrinkage": float(model.mahal6.rho)}


def calibrate(model, loader, device, target_fpr: float = 0.01, target_fnr: float = 0.01, benign_index: int | None = None,
              novel_quantile: float = 0.95, precision: str = "fp32") -> dict:
    benign_index = model.opts.benign_label_index if benign_index is None else benign_index
    data = collect(model, loader, device, precision)                       # signals now use the fitted detectors
    labels = data["labels"]
    benign = labels[:, benign_index] >= 0.5
    attack_cols = [c for c in range(labels.shape[1]) if c != benign_index]
    attack = (labels[:, attack_cols].sum(1) > 0) | ((data["ood"] == 1) & ~benign)       # a benign row that is merely unusual is novel but NOT an attack
    y_attack = torch.where(attack, torch.ones_like(labels[:, 0]), torch.where(benign, torch.zeros_like(labels[:, 0]), torch.full_like(labels[:, 0], -1))).long()
    has_novel = bool((data["ood"] >= 0).any())
    y_novel = torch.where(data["ood"] >= 0, (data["ood"] == 1).long(), torch.full_like(y_attack, -1)) if has_novel else None
    in_dist = (y_novel == 0) if has_novel else torch.ones_like(y_attack, dtype=torch.bool)
    ref_mask = (y_attack == 0) & in_dist
    model.combiner.fit(data["signals"].to(device), y_attack.to(device), None if y_novel is None else y_novel.to(device),
                       benign_reference=data["signals"][ref_mask].to(device) if bool(ref_mask.any()) else None)
    comb = model.combiner(data["signals"].to(device))
    p_known, p_nov_att, p_novel = (comb[k].detach().cpu() for k in ("p_attack_known", "p_attack_novel", "p_novel"))
    policy = VerdictPolicy(model.verdict_thresholds.policy().t)
    novel_rows = (y_novel == 1) if has_novel else torch.zeros_like(in_dist)
    kn, nv = in_dist & (y_attack >= 0), novel_rows & (y_attack >= 0)
    t = policy.fit_thresholds(p_known[kn], y_attack[kn], p_nov_att[nv] if bool(nv.any()) else None, y_attack[nv] if bool(nv.any()) else None, target_fpr, target_fnr)
    if bool(in_dist.any()):
        t.tau_novel = float(p_novel[in_dist].quantile(novel_quantile).clamp(0.05, 0.99))
        t.max_epistemic = float(data["epistemic"][in_dist].quantile(0.99).clamp_min(0.05))
    model.verdict_thresholds.store(t)
    return {"rows": int(labels.shape[0]), "attack_rows": int((y_attack == 1).sum()), "benign_rows": int((y_attack == 0).sum()), "novel_rows": int(novel_rows.sum()),
            "thresholds": t.__dict__, "signals": list(SIGNALS), "precision": precision}
