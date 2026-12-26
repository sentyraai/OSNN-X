"""V6 training: eight-group multi-objective loss, adaptive loss weighting, mining, imbalance handling, curriculum and difficulty tracking, adversarial views, consistency.

    L_total = l1 L_classification + l2 L_severity + l3 L_evidence + l4 L_contrastive + l5 L_ood + l6 L_conflict + l7 L_routing + l8 L_consistency
Every group is a sum of label-GATED terms: a term exists only if the batch carries its target (or the model produced the output it regularises); unlabeled rows and absent
modalities switch terms off; nothing is supervised artificially.
  classification  weighted / focal BCE with online hard-negative mining, hierarchical, family, unknown, review, risk heads, prototype head, ensemble members (bootstrap weights)
  severity        cross-entropy on the (ordinal) severity log-probabilities
  evidence        chunk / token / level localisation (fixed windows or learned-boundary spans), global evidence scores, modality evidence
  contrastive     supervised contrastive loss with hard-negative mining
  ood             OOD BCE, v4 + multi-centre Deep SVDD (benign pull-in, attack push-out), energy margin (on the final logits)
  conflict        binary pair conflict BCE, 6-way (or v5 5-way) outcome CE, consistent-pair cross-modal InfoNCE
  routing         expert balance + z-loss + group balance (+ optional weak group supervision), boundary-rate / hint regularisers, exit-head deep supervision / distillation / halting / risk imitation
  consistency     clean-vs-perturbed view agreement (binary KL + embedding cosine)"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..v5.training import LRConfig, _bce, _layer_scale, _window_overlap, evidence_targets
from .fusion import MOD_INDEX, V6_OUTCOMES, V6_PAIRS, map_v5_outcomes
from .uncertainty import energy_margin_loss, energy_score

GROUPS = ("classification", "severity", "evidence", "contrastive", "ood", "conflict", "routing", "consistency")


@dataclass
class V6LossWeights:
    classification: float = 1.0          # lambda_1 .. lambda_8
    severity: float = 1.0
    evidence: float = 1.0
    contrastive: float = 1.0
    ood: float = 1.0
    conflict: float = 1.0
    routing: float = 1.0
    consistency: float = 1.0
    hier_group: float = 0.10             # per-term weights inside the groups (v5 defaults where a v5 term exists)
    family: float = 0.10
    unknown: float = 0.10
    review: float = 0.05
    agent_risk: float = 0.05
    provenance_risk: float = 0.05
    prototype: float = 0.10
    ensemble: float = 0.10
    chunk_localization: float = 0.20
    token_evidence: float = 0.10
    level_supervision: float = 0.05
    modality_evidence: float = 0.05
    global_evidence: float = 0.05
    svdd6: float = 0.05
    energy_margin: float = 0.02
    conflict_outcome: float = 0.10
    alignment: float = 0.10              # cross-modal InfoNCE on pairs LABELLED consistent
    alignment_temperature: float = 0.1
    router_z: float = 1e-3
    group_balance: float = 1e-2
    group_supervision: float = 0.05
    boundary_rate: float = 0.05
    boundary_hint: float = 0.10
    exit_deep: float = 0.05
    exit_distill: float = 0.10
    exit_halt: float = 0.10
    exit_risk: float = 0.05
    consistency_kl: float = 1.0
    consistency_cos: float = 0.5
    supcon_temperature: float = 0.1
    supcon_hard_k: int = 0               # 0 = all negatives; k > 0 = keep only the k hardest negatives per anchor
    halt_tolerance: float = 0.10

    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        bad = set(d) - set(cls.__dataclass_fields__)
        if bad:
            raise ValueError(f"unknown loss weight(s): {sorted(bad)}")
        return cls(**d)


def effective_number_weights(counts, beta: float = 0.999) -> torch.Tensor:
    """Class-balanced weights (Cui et al. 2019): w_c = (1 - beta) / (1 - beta^n_c), normalised to mean 1 over labels with n_c > 0."""
    n = torch.as_tensor(counts, dtype=torch.float64).clamp_min(0)
    w = torch.where(n > 0, (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta, dtype=torch.float64), n)), torch.zeros_like(n))
    return (w / w[n > 0].mean().clamp_min(1e-12)).float() if bool((n > 0).any()) else torch.ones_like(n).float()


def attack_rows(targets: torch.Tensor, benign_index: int = 0) -> torch.Tensor:
    """Rows carrying at least one positive label other than the benign column (benign rows are labelled, not all-zero)."""
    positive = targets > 0.5
    if 0 <= benign_index < targets.shape[1]:
        positive = positive.clone()
        positive[:, benign_index] = False
    return positive.any(-1)


def label_affinity(targets: torch.Tensor) -> torch.Tensor:
    """Jaccard overlap of the positive label sets of every pair of rows; rows without any positive label match each other."""
    b = (targets > 0.5).float()
    inter = b @ b.t()
    size = b.sum(1)
    union = size.unsqueeze(0) + size.unsqueeze(1) - inter
    return torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(inter))


class ImbalanceAwareBCE(nn.Module):
    """BCE with per-label positive weights, optional focal or asymmetric (Ridnik et al. 2021: ``gamma_neg``, ``clip``) modulation and online
    hard-negative mining (the ``hard_negative_ratio`` fraction of benign rows with the largest loss is up-weighted by 1 + boost)."""

    def __init__(self, pos_weight=None, gamma: float = 0.0, hard_negative_ratio: float = 0.0, boost: float = 1.0, benign_index: int = 0,
                 gamma_neg: float = 0.0, clip: float = 0.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32) if pos_weight is not None else None)
        self.gamma, self.ratio, self.boost = float(gamma), float(hard_negative_ratio), float(boost)
        self.benign_index, self.gamma_neg, self.clip = int(benign_index), float(gamma_neg), float(clip)
        if not 0.0 <= self.clip < 1.0 or self.gamma_neg < 0:
            raise ValueError("gamma_neg must be >= 0 and clip in [0, 1)")

    def per_sample(self, logits, targets):
        if self.gamma_neg > 0 or self.clip > 0:
            return self._asymmetric(logits.float(), targets.float()).mean(-1)
        loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), pos_weight=self.pos_weight, reduction="none")
        if self.gamma > 0:
            p = torch.sigmoid(logits.float())
            loss = loss * (1 - (p * targets + (1 - p) * (1 - targets))).pow(self.gamma)
        return loss.mean(-1)

    def _asymmetric(self, logits, targets):
        p = torch.sigmoid(logits)
        shifted = (p - self.clip).clamp_min(0.0)                 # very easy negatives contribute nothing
        weight = 1.0 if self.pos_weight is None else self.pos_weight
        positive = -F.logsigmoid(logits) * (1 - p).pow(self.gamma) * weight
        negative = -torch.log1p(-shifted.clamp_max(1 - 1e-7)) * shifted.pow(self.gamma_neg)
        return targets * positive + (1 - targets) * negative

    def forward(self, logits, targets):
        per = self.per_sample(logits, targets)
        if self.ratio > 0:
            benign = ~attack_rows(targets, self.benign_index)
            k = int(math.ceil(self.ratio * int(benign.sum())))
            if k > 0:
                idx = benign.nonzero(as_tuple=True)[0]
                w = torch.ones_like(per)
                w[idx[per[idx].detach().topk(min(k, idx.numel())).indices]] = 1.0 + self.boost
                per = per * w
        return per.mean()


def supervised_contrastive_loss(emb, targets, temperature: float = 0.1, hard_k: int = 0):
    """Supervised contrastive loss (Khosla et al. 2020) for multi-label rows. Every pair is weighted by the Jaccard overlap of its label
    sets, so attacks sharing some families attract in proportion instead of being pushed apart as negatives; identical sets weigh 1,
    which is the single-label loss. ``hard_k > 0`` keeps only the k hardest fully disjoint rows per anchor."""
    z = F.normalize(emb.float(), dim=-1)
    n = z.shape[0]
    if n < 2:
        return emb.new_zeros(())
    sim = z @ z.t() / temperature
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    weight = label_affinity(targets).masked_fill(eye, 0.0)
    neg = (weight == 0) & ~eye
    logits = sim.masked_fill(eye, float("-inf"))
    if hard_k > 0:
        keep = torch.zeros_like(neg).scatter(1, sim.masked_fill(~neg, float("-inf")).topk(min(hard_k, n - 1), dim=1).indices, True) & neg
        logits = logits.masked_fill(neg & ~keep, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    total = weight.sum(1)
    valid = total > 0
    if not bool(valid.any()):
        return emb.new_zeros(())
    return -((weight * log_prob.masked_fill(weight == 0, 0.0)).sum(1)[valid] / total[valid]).mean()


def binary_kl(p_logits, q_logits):
    """KL(Bernoulli(sigmoid(q)) || Bernoulli(sigmoid(p))) averaged over elements (q = teacher)."""
    p, q = torch.sigmoid(p_logits.float()).clamp(1e-6, 1 - 1e-6), torch.sigmoid(q_logits.float()).clamp(1e-6, 1 - 1e-6)
    return (q * (q / p).log() + (1 - q) * ((1 - q) / (1 - p)).log()).mean()


def _add(terms: dict, group: str, name: str, weight: float, value):
    if torch.is_tensor(value) and not torch.isfinite(value).all():
        raise FloatingPointError(f"non-finite loss term {name!r}")
    if torch.is_tensor(value):
        terms.setdefault(group, []).append((name, weight, value))


def _masked_mean(x, mask):
    m = mask.float()
    return (x * m).sum() / m.sum().clamp_min(1.0)


def exit_losses(outputs: dict, targets: torch.Tensor, w: V6LossWeights) -> dict:
    """Adaptive-depth objectives. Self-supervised from the last exit / evidence head, except deep supervision (document label through MIL pooling over chunks)."""
    logits, halts, risks = outputs["local_exit_logits"], outputs["local_halt_logits"], outputs["local_risk_logits"]
    B, C = outputs["chunk_mask"].shape
    valid_chunks = outputs["chunk_mask"].reshape(-1)
    tok_valid = outputs["token_valid"].reshape(B * C, -1)
    final_p = torch.sigmoid(logits[-1].detach())
    ev_p = torch.sigmoid(outputs["token_evidence_scores"].detach().reshape(B * C, -1).float())
    ev_peak = ev_p.masked_fill(~tok_valid, 0.0).amax(1)
    out = {"deep": [], "distill": [], "halt": [], "risk": []}
    for j in range(len(logits)):
        lj = logits[j].float()
        pool = lj.view(B, C, -1).masked_fill(~outputs["chunk_mask"].unsqueeze(-1), float("-inf"))
        n = outputs["chunk_mask"].sum(1, keepdim=True).clamp_min(1).float()
        doc = torch.where(outputs["chunk_mask"].any(1, keepdim=True), torch.logsumexp(pool, 1) - n.log(), torch.zeros_like(pool[:, 0]))
        out["deep"].append(F.binary_cross_entropy_with_logits(doc, targets.float()))
        rj = risks[j].float()
        out["risk"].append(_masked_mean(F.binary_cross_entropy_with_logits(rj, ev_p, reduction="none"), tok_valid))
        if j < len(logits) - 1:
            out["distill"].append(_masked_mean(F.binary_cross_entropy_with_logits(lj, final_p, reduction="none").mean(-1), valid_chunks))
            agree = ((torch.sigmoid(lj.detach()) - final_p).abs().amax(-1) <= w.halt_tolerance) & \
                ((torch.sigmoid(rj.detach()).masked_fill(~tok_valid, 0.0).amax(1) - ev_peak).abs() <= w.halt_tolerance)
            out["halt"].append(_masked_mean(F.binary_cross_entropy_with_logits(halts[j].float(), agree.float(), reduction="none"), valid_chunks))
    return {k: torch.stack(v).mean() for k, v in out.items() if v}


def consistency_loss(outputs: dict, other: dict, w: V6LossWeights):
    """Agreement between this (student) view and a perturbed / adversarial view of the SAME rows; the other view is the detached target."""
    a, b = F.normalize(outputs["document_embedding"].float(), dim=-1), F.normalize(other["document_embedding"].detach().float(), dim=-1)
    return w.consistency_kl * binary_kl(outputs["logits"], other["logits"].detach()) + w.consistency_cos * (1.0 - (a * b).sum(-1)).mean()


def cross_modal_alignment_loss(outputs: dict, conflict_labels: torch.Tensor, conflict_module, temperature: float = 0.1):
    """Symmetric InfoNCE between the rank-r projections of the two pooled modality vectors, computed ONLY over rows whose pair label says 'consistent' (conflict label 0)
    and whose two modalities are present. Among consistent pairs each modality predicts the other, so both encoders get a first-order signal that the conflict objective alone
    does not provide (XOR has no marginal signal). No consistent rows -> no term. Returns None when nothing applies."""
    pooled = outputs.get("modality_pooled")
    if not pooled or conflict_module is None or not hasattr(conflict_module, "W"):
        return None
    present, losses = outputs["modality_present"], []
    for k, (a, b) in enumerate(V6_PAIRS):
        if k >= conflict_labels.shape[1] or a not in pooled or b not in pooled:
            continue
        rows = ((conflict_labels[:, k] == 0) & present[a] & present[b]).nonzero(as_tuple=True)[0]
        if rows.numel() < 2:
            continue
        za = F.normalize(conflict_module.W[a](pooled[a][rows] - conflict_module.mu[MOD_INDEX[a]].to(pooled[a].dtype)).float(), dim=-1)
        zb = F.normalize(conflict_module.W[b](pooled[b][rows] - conflict_module.mu[MOD_INDEX[b]].to(pooled[b].dtype)).float(), dim=-1)
        logits, labels = za @ zb.t() / temperature, torch.arange(rows.numel(), device=za.device)
        losses.append(0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)))
    return sum(losses) / len(losses) if losses else None


def cfg_rate(cfg) -> float:
    return float((cfg.v6 or {}).get("boundary_target_rate", 0.25))


def compute_v6_loss(outputs: dict, targets: torch.Tensor, batch: dict, cfg, criterion, weights: V6LossWeights | None = None, label_groups=None, group_of_label=None,
                    scale_windows=None, other_view: dict | None = None, svdd6=None, conflict_module=None):
    """Returns (terms, comps): ``terms[group]`` = [(name, weight, tensor)]; ``comps`` = detached unweighted values. Combine with ``group_losses`` + ``LossBalancer``."""
    w = weights or V6LossWeights()
    dev = targets.device
    terms: dict = {}
    # ---------------- classification
    _add(terms, "classification", "label_loss", 1.0, criterion(outputs["logits"].float(), targets))
    if "hier_group_logits" in outputs and label_groups is not None:
        g = outputs["hier_group_logits"]
        group_t = torch.zeros_like(g.float()).scatter_reduce(1, label_groups.to(dev).unsqueeze(0).expand(targets.shape[0], -1), targets.float(), "amax", include_self=False)
        _add(terms, "classification", "hier_group_loss", w.hier_group, _bce(g, group_t))
    if "family_logits" in outputs and "family_labels" in batch:
        fam = batch["family_labels"].to(dev)
        if (fam >= 0).any():
            _add(terms, "classification", "family_loss", w.family, F.cross_entropy(outputs["family_logits"][fam >= 0].float(), fam[fam >= 0]))
    for key, out_key, weight in (("unknown_labels", "unknown_logits", w.unknown), ("review_labels", "review_logits", w.review), ("agent_risk_labels", "agent_risk_logits", w.agent_risk),
                                 ("provenance_risk_labels", "provenance_risk_logits", w.provenance_risk)):
        if outputs.get(out_key) is not None and key in batch:
            lab = batch[key].to(dev)
            if (lab >= 0).any():
                _add(terms, "classification", key.replace("_labels", "_loss"), weight, _bce(outputs[out_key][lab >= 0], lab[lab >= 0]))
    if outputs.get("prototype_logits") is not None:
        _add(terms, "classification", "prototype_loss", w.prototype, _bce(outputs["prototype_logits"], targets))
    if outputs.get("ensemble_logits") is not None:
        el = outputs["ensemble_logits"].float()
        boot = torch.poisson(torch.ones(el.shape[:2], device=dev)) if el.requires_grad else torch.ones(el.shape[:2], device=dev)
        per = F.binary_cross_entropy_with_logits(el, targets.unsqueeze(0).expand_as(el).float(), reduction="none").mean(-1)
        _add(terms, "classification", "ensemble_loss", w.ensemble, (per * boot).sum() / boot.sum().clamp_min(1.0))
    # ---------------- severity
    if outputs.get("severity_logits") is not None and "severity_labels" in batch:
        sev = batch["severity_labels"].to(dev)
        if (sev >= 0).any():
            _add(terms, "severity", "severity_loss", cfg.severity_loss_weight, F.cross_entropy(outputs["severity_logits"][sev >= 0].float(), sev[sev >= 0]))
    # ---------------- contrastive
    if outputs.get("contrastive_embeddings") is not None:
        _add(terms, "contrastive", "supcon_loss", cfg.contrastive_loss_weight, supervised_contrastive_loss(outputs["contrastive_embeddings"], targets, w.supcon_temperature, w.supcon_hard_k))
    # ---------------- ood
    ood_t = batch["ood_labels"].to(dev) if "ood_labels" in batch else None
    if ood_t is not None and (ood_t >= 0).any():
        known = ood_t >= 0
        _add(terms, "ood", "ood_loss", cfg.ood_loss_weight, F.binary_cross_entropy_with_logits(outputs["ood_logits"][known].float(), ood_t[known]))
    attacked = attack_rows(targets, int((cfg.v6 or {}).get("benign_label_index", 0)))
    anomalous = attacked | (ood_t == 1) if ood_t is not None else attacked
    normal = ~anomalous                       # one-class centres model benign traffic only
    if bool(outputs.get("svdd_center_initialized", False)) and bool(normal.any()):
        _add(terms, "ood", "deep_svdd_loss", cfg.deep_svdd_loss_weight, outputs["svdd_distance"][normal].float().mean())
    if svdd6 is not None and outputs.get("svdd6_embedding") is not None and targets.shape[0] > 0:
        d6 = outputs["svdd6_distance"].float()
        parts = ([d6[normal].mean()] if bool(normal.any()) else []) + ([(1.0 / (d6[anomalous] + 1e-3)).clamp(max=1e3).mean()] if bool(anomalous.any()) else [])
        _add(terms, "ood", "svdd6_loss", w.svdd6, sum(parts) / len(parts))
    if ood_t is not None and (ood_t >= 0).any():
        energy = energy_score(outputs["logits"])
        _add(terms, "ood", "energy_margin_loss", w.energy_margin, energy_margin_loss(energy[ood_t == 0], energy[ood_t == 1] if (ood_t == 1).any() else None))
    # ---------------- conflict
    if "conflict_logits" in outputs and "conflict_labels" in batch:
        lab = batch["conflict_labels"].to(dev)
        P = min(lab.shape[1], outputs["conflict_logits"].shape[1])
        valid = (lab[:, :P] >= 0) & outputs["conflict_mask"][:, :P]
        if valid.any():
            _add(terms, "conflict", "cross_modal_conflict_loss", cfg.conflict_loss_weight,
                 F.binary_cross_entropy_with_logits(outputs["conflict_logits"][:, :P][valid].float(), lab[:, :P][valid].float()))
        if conflict_module is not None:
            align = cross_modal_alignment_loss(outputs, lab, conflict_module, w.alignment_temperature)
            if align is not None:
                _add(terms, "conflict", "cross_modal_alignment_loss", w.alignment, align)
    if "conflict_outcome_logits" in outputs and ("conflict_outcomes" in batch or "conflict_labels" in batch):
        logits = outputs["conflict_outcome_logits"]
        if logits.shape[-1] == len(V6_OUTCOMES):
            lab = torch.full(logits.shape[:2], -1, dtype=torch.long, device=dev)
            if "conflict_labels" in batch:                              # binary label 0 = the pair is consistent
                bl = batch["conflict_labels"].to(dev)
                P = min(bl.shape[1], lab.shape[1])
                lab[:, :P] = torch.where(bl[:, :P] == 0, torch.zeros_like(lab[:, :P]), lab[:, :P])
            if "conflict_outcomes" in batch:
                o5 = map_v5_outcomes(batch["conflict_outcomes"].to(dev))
                P = min(o5.shape[1], lab.shape[1])
                lab[:, :P] = torch.where(o5[:, :P] >= 0, o5[:, :P], lab[:, :P])
        else:
            lab = batch["conflict_outcomes"].to(dev) if "conflict_outcomes" in batch else None
        if lab is not None:
            valid = (lab >= 0) & outputs["conflict_mask"]
            if valid.any():
                _add(terms, "conflict", "conflict_outcome_loss", w.conflict_outcome, F.cross_entropy(logits[valid].float(), lab[valid]))
    # ---------------- evidence
    if "has_evidence_annotation" in batch and bool(batch["has_evidence_annotation"].any()):
        boundary_mode = "level0_start" in outputs        # learned segments: level targets come from their own spans below
        view = {k: v for k, v in outputs.items() if not (boundary_mode and k.startswith("level") and k.endswith("_logits"))}
        t = evidence_targets({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}, {**view, "_scale_windows": scale_windows or []})
        has = t["has"].to(dev)
        cmask = outputs["chunk_mask"] & has.unsqueeze(1)
        if cmask.any():
            _add(terms, "evidence", "chunk_localization_loss", w.chunk_localization, _bce(outputs["chunk_logits"], t["chunk"], cmask))
            _add(terms, "evidence", "token_evidence_loss", w.token_evidence, _bce(outputs["token_evidence_scores"], t["token"], outputs["token_valid"] & has.view(-1, 1, 1)))
            spans, slabels, smask = batch["evidence_spans"].to(dev), batch["evidence_span_labels"].to(dev), batch["evidence_span_mask"].to(dev)
            level_losses, i = [], 0
            while f"level{i}_logits" in outputs and spans.shape[1] > 0:
                tgt = _window_overlap(outputs[f"level{i}_start"], outputs[f"level{i}_end"], outputs[f"level{i}_mask"], spans, slabels, smask)[0] if boundary_mode else t["levels"][i]
                level_losses.append(_bce(outputs[f"level{i}_logits"], tgt, outputs[f"level{i}_mask"] & has.view(-1, 1, 1)))
                i += 1
            if level_losses:
                _add(terms, "evidence", "level_supervision_loss", w.level_supervision, sum(level_losses) / len(level_losses))
            if outputs.get("evidence_global_scores") is not None and spans.shape[1] > 0:
                pos = outputs["evidence_positions"]
                cov = ((pos.unsqueeze(-1) >= spans[..., 0].unsqueeze(1)) & (pos.unsqueeze(-1) < spans[..., 1].unsqueeze(1)) & smask.unsqueeze(1)).any(-1).float()
                _add(terms, "evidence", "global_evidence_loss", w.global_evidence, _bce(outputs["evidence_global_scores"], cov, outputs["evidence_valid"] & has.unsqueeze(1)))
    for ev_key, score_key, mask_key in (("region_evidence", "region_scores", "region_valid"), ("audio_segment_evidence", "audio_segment_scores", None),
                                        ("video_frame_evidence", "video_frame_scores", None), ("agent_event_evidence", "agent_event_scores", "agent_event_mask"),
                                        ("provenance_node_evidence", "provenance_node_scores", "provenance_node_mask")):
        tgt_key, known_key = ev_key.replace("_evidence", "_evidence_targets"), ev_key.replace("_evidence", "_evidence_known")
        if score_key in outputs and tgt_key in batch and bool(batch[known_key].any()):
            scores = outputs[score_key]
            tgt = F.pad(batch[tgt_key].to(dev)[:, :scores.shape[1]], (0, scores.shape[1] - min(batch[tgt_key].shape[1], scores.shape[1])))
            mask = batch[known_key].to(dev).unsqueeze(1).expand_as(scores)
            if mask_key and mask_key in outputs:
                mask = mask & outputs[mask_key]
            _add(terms, "evidence", ev_key.replace("_evidence", "_evidence_loss"), w.modality_evidence, _bce(scores, tgt, mask))
    # ---------------- routing
    if outputs.get("expert_balance_loss") is not None:
        _add(terms, "routing", "expert_balance_loss", cfg.expert_balance_weight, outputs["expert_balance_loss"].float())
    if outputs.get("router_z_loss") is not None:
        _add(terms, "routing", "router_z_loss", w.router_z, outputs["router_z_loss"].float())
    if torch.is_tensor(outputs.get("group_balance_loss")):
        _add(terms, "routing", "group_balance_loss", w.group_balance, outputs["group_balance_loss"].float())
    if outputs.get("security_group_logits") is not None and group_of_label is not None:
        gmap = group_of_label.to(dev)
        mapped = (targets > 0.5) & (gmap.unsqueeze(0) >= 0)
        if mapped.any():
            dist = torch.zeros(targets.shape[0], outputs["security_group_logits"].shape[-1], device=dev)
            dist.scatter_add_(1, gmap.clamp_min(0).unsqueeze(0).expand_as(targets), mapped.float())
            has = dist.sum(1) > 0
            dist = dist[has] / dist[has].sum(1, keepdim=True)
            _add(terms, "routing", "group_supervision_loss", w.group_supervision, -(dist * torch.log_softmax(outputs["security_group_logits"][has].float(), -1)).sum(-1).mean())
    i = 0
    while f"boundary_prob{i}" in outputs:
        _add(terms, "routing", f"boundary_rate_loss{i}", w.boundary_rate, (_masked_mean(outputs[f"boundary_prob{i}"], outputs[f"boundary_in_valid{i}"]) - cfg_rate(cfg)) ** 2)
        i += 1
    if outputs.get("hint_tokens") is not None and "boundary_prob0" in outputs and (outputs["hint_tokens"] >= 1).any():
        bce = F.binary_cross_entropy(outputs["boundary_prob0"].float().clamp(1e-6, 1 - 1e-6), (outputs["hint_tokens"] >= 1).float(), reduction="none")
        _add(terms, "routing", "boundary_hint_loss", w.boundary_hint, _masked_mean(bce, outputs["boundary_in_valid0"]))
    if outputs.get("local_exit_logits") is not None:
        ex = exit_losses(outputs, targets, w)
        for key, weight in (("deep", w.exit_deep), ("distill", w.exit_distill), ("halt", w.exit_halt), ("risk", w.exit_risk)):
            if key in ex:
                _add(terms, "routing", f"exit_{key}_loss", weight, ex[key])
    # ---------------- consistency
    if other_view is not None:
        _add(terms, "consistency", "consistency_loss", 1.0, consistency_loss(outputs, other_view, w))
    return terms, {name: val.detach() for items in terms.values() for name, _, val in items}


def group_losses(terms: dict) -> dict:
    return {g: sum(weight * val for _, weight, val in items) for g, items in terms.items() if items}


class LossBalancer(nn.Module):
    """Combines group losses: ``fixed`` (lambda only), ``uncertainty`` (Kendall et al.: exp(-s_k) L_k + s_k, learnable s_k) or ``gradnorm`` (Chen et al.: group weights adapted so every
    group's gradient norm on the shared document embedding follows its relative inverse training rate; sign-step variant). The multipliers lambda_k of ``V6LossWeights`` always apply."""

    def __init__(self, weights: V6LossWeights, mode: str = "fixed", gradnorm_alpha: float = 1.5, gradnorm_lr: float = 0.025):
        super().__init__()
        if mode not in ("fixed", "uncertainty", "gradnorm"):
            raise ValueError("mode must be fixed, uncertainty or gradnorm")
        self.mode, self.alpha, self.lr = mode, float(gradnorm_alpha), float(gradnorm_lr)
        self.lam = {g: float(getattr(weights, g)) for g in GROUPS}
        self.log_var = nn.Parameter(torch.zeros(len(GROUPS)), requires_grad=mode == "uncertainty")
        self.register_buffer("gn_w", torch.ones(len(GROUPS)))
        self.register_buffer("initial", torch.zeros(len(GROUPS)))
        self.register_buffer("initial_set", torch.zeros(len(GROUPS), dtype=torch.bool))

    def forward(self, groups: dict):
        total, parts = None, {}
        for k, g in enumerate(GROUPS):
            if g not in groups:
                continue
            L = groups[g]
            term = self.lam[g] * ((torch.exp(-self.log_var[k]) * L + self.log_var[k]) if self.mode == "uncertainty" else (self.gn_w[k] * L if self.mode == "gradnorm" else L))
            parts[g] = term.detach()
            total = term if total is None else total + term
        return total, parts

    def gradnorm_update(self, groups: dict, shared: torch.Tensor):
        if self.mode != "gradnorm":
            return
        norms, losses, idx = [], [], []
        for k, g in enumerate(GROUPS):
            if g in groups and groups[g].requires_grad:
                grad = torch.autograd.grad(self.gn_w[k] * groups[g], shared, retain_graph=True, allow_unused=True)[0]
                if grad is not None:
                    norms.append(grad.float().norm()), losses.append(groups[g].detach()), idx.append(k)
        if len(idx) < 2:
            return
        norms, losses = torch.stack(norms), torch.stack(losses)
        for j, k in enumerate(idx):
            if not bool(self.initial_set[k]):
                self.initial[k], self.initial_set[k] = losses[j], True
        rel = losses / self.initial[idx].clamp_min(1e-8)
        target = norms.mean() * (rel / rel.mean().clamp_min(1e-8)).pow(self.alpha)
        w = (self.gn_w[idx] - self.lr * torch.sign(norms - target.detach())).clamp_min(0.05)      # G_k is linear in w_k: move w_k against sign(G_k - target_k)
        new = self.gn_w.clone()
        new[idx] = w
        self.gn_w.copy_(new * (len(GROUPS) / new.sum()))


class DifficultyTracker:
    """EMA of per-example loss keyed by dataset index -> sampling weights (difficult-example sampling) and curriculum order."""

    def __init__(self, n: int, momentum: float = 0.5, init: float = 1.0):
        self.ema, self.seen, self.m = torch.full((n,), float(init)), torch.zeros(n, dtype=torch.bool), float(momentum)

    def update(self, indices: torch.Tensor, losses: torch.Tensor):
        idx, losses = indices.cpu(), losses.detach().cpu().float()
        keep = idx >= 0
        idx, losses = idx[keep], losses[keep]
        self.ema[idx] = torch.where(~self.seen[idx], losses, self.m * self.ema[idx] + (1 - self.m) * losses)
        self.seen[idx] = True

    def sampling_weights(self, beta: float = 1.0, floor: float = 0.2) -> list[float]:
        w = self.ema.clamp_min(1e-6) ** beta
        return (w / w.mean()).clamp_min(floor).tolist()

    def difficulty(self) -> list[float]:
        return self.ema.tolist()


def curriculum_progress(step: int, total_steps: int, start: float = 0.3, ramp: float = 0.5) -> float:
    """Fraction of the (easiest-first) data available: ``start`` -> 1 linearly over the first ``ramp`` of training."""
    return 1.0 if total_steps <= 0 or start >= 1.0 else min(1.0, start + (1.0 - start) * min(1.0, step / max(1.0, ramp * total_steps)))


def static_difficulty(dataset, max_tokens: int = 1 << 20) -> list[float]:
    """Cheap a-priori difficulty: token count + number of positive labels + number of media items."""
    scores = []
    for i in range(len(dataset)):
        item = dataset[i]
        extras = item[2] if len(item) > 2 else {}
        scores.append(len(item[0]) / max_tokens + float(item[1].sum()) + 0.5 * len(extras.get("media", []) or []))
    return scores


class EmbeddingAdversary:
    """FGSM-style perturbation of the TOKEN-EMBEDDING output: one probe forward/backward finds sign(grad), a second forward with delta = eps * sign(grad) gives the adversarial view
    for the consistency loss. Regulariser, not a robustness guarantee; unavailable in pretrained_canonical mode."""

    def __init__(self, model, epsilon: float = 0.01):
        if getattr(model, "canonical", False):
            raise ValueError("embedding adversary needs the learned token embedding (text_input_mode='learned')")
        self.model, self.eps = model, float(epsilon)

    def view(self, inputs: dict, targets: torch.Tensor, loss_fn) -> dict:
        store = {}

        def capture(_, __, out):
            if not out.requires_grad:                    # frozen embedding table
                out = out.detach().requires_grad_(True)
            store["emb"] = out
            return out

        handle = self.model.embeddings.token.register_forward_hook(capture)
        try:
            loss = loss_fn(self.model(**inputs), targets)
        finally:
            handle.remove()
        # gradient of the embedding output only: parameter .grad buffers may already hold earlier micro-batches
        grad = torch.autograd.grad(loss, store["emb"])[0]
        delta = self.eps * grad.sign()
        handle = self.model.embeddings.token.register_forward_hook(lambda _, __, out: out + delta.to(out.dtype))
        try:
            with torch.no_grad():                        # the view is only a detached consistency target
                return self.model(**inputs)
        finally:
            handle.remove()


def init_label_prior(model, prior: torch.Tensor) -> None:
    """Start every label output at its training frequency (Lin et al. 2017), so early updates learn features instead of
    spending steps pushing rare labels down from 0.5."""
    p = prior.detach().float().clamp(1e-3, 1 - 1e-3)
    logit = lambda q: torch.log(q) - torch.log1p(-q)
    heads = model.heads
    with torch.no_grad():
        if heads.hierarchical is None:
            heads.flat[-1].bias.copy_(logit(p))
        else:
            head = heads.hierarchical
            groups = head.groups.cpu()
            top = torch.stack([p[groups == g].max() if bool((groups == g).any()) else p.new_tensor(0.5) for g in range(head.num_groups)])
            head.group_head.bias.copy_(logit(top))
            head.child[-1].bias.copy_(logit((p / top[groups]).clamp(1e-3, 1 - 1e-3)))
        model.chunk_classifier.bias.copy_(logit(p))


def classify_parameter6(name: str) -> str:
    if name.startswith("pretrained_backbone."):
        return "backbone"
    if "experts." in name or ".shared." in name:
        return "expert"
    if ".router." in name or "group_router" in name or "expert_router" in name or "specialist_routers" in name or name.startswith("output_router.") or name.endswith(".out_scale"):
        return "router"
    if name.startswith(("embeddings.", "local_encoder.", "hierarchy.", "levels.", "evidence.", "global_encoder.", "chunk_classifier.", "level_heads.")):
        return "text"
    if name.startswith(("vision.", "audio.", "video.", "extraction_proj.")):
        return "modality"
    if name.startswith(("agent_graph.", "prov_graph.", "legacy_", "agent_event_score.", "prov_node_score.")):
        return "graph"
    return "head"


def build_param_groups6(model, lr: LRConfig):
    """Layer-wise LR decay, no decay on norms / biases / embeddings / routers; frozen parameters (the post-hoc combiner) are left out."""
    c = model.config
    buckets: dict = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = classify_parameter6(name)
        scale = _layer_scale(name, c.n_local_layers, c.n_global_layers, lr.layer_decay)
        decayed = p.ndim >= 2 and "embedding" not in name and group != "router" and not name.endswith(".missing")
        buckets.setdefault((group, round(scale, 8), decayed), []).append((name, p))
    groups, report = [], []
    for (group, scale, decayed), members in sorted(buckets.items()):
        value = lr.base_lr * lr.multipliers.get(group, 1.0) * scale
        groups.append({"params": [p for _, p in members], "lr": value, "weight_decay": lr.weight_decay if decayed else 0.0, "group": group, "layer_scale": scale})
        report.append({"group": group, "lr": value, "layer_scale": scale, "tensors": len(members), "parameters": sum(p.numel() for _, p in members)})
    assert sum(len(g["params"]) for g in groups) == sum(1 for p in model.parameters() if p.requires_grad), "a trainable parameter was assigned twice or not at all"
    return groups, report
