"""Training support for the deep v5 stack: optimizer groups with layer-wise LR decay, warmup+cosine schedule,
EMA, label-gated losses and layer-level diagnostics (dead / vanishing / exploding / collapsed detection)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

GROUPS = ("backbone", "text", "modality", "graph", "router", "expert", "head")


# ------------------------------------------------------------------------------------------ optimizer
def classify_parameter(name: str) -> str:
    if name.startswith("pretrained_backbone."):
        return "backbone"
    if "experts." in name:
        return "expert"
    if ".router." in name or "group_router" in name or "specialist_routers" in name or name.startswith("output_router."):
        return "router"
    if name.startswith(("embeddings.", "local_encoder.", "levels.", "evidence.", "global_encoder.", "chunk_classifier.",
                        "level_heads.")):
        return "text"
    if name.startswith(("vision.", "audio.", "video.", "extraction_proj.")):
        return "modality"
    if name.startswith(("agent_graph.", "prov_graph.", "legacy_", "agent_event_score.", "prov_node_score.")):
        return "graph"
    return "head"


@dataclass
class LRConfig:
    base_lr: float = 2e-4
    weight_decay: float = 0.01
    multipliers: dict = field(default_factory=lambda: {"backbone": 0.1, "text": 1.0, "modality": 1.0, "graph": 1.0,
                                                       "router": 0.5, "expert": 1.0, "head": 1.0})
    layer_decay: float = 0.9      # < 1: earlier local/global layers learn more slowly (1.0 disables LLRD)


def _layer_scale(name: str, n_local: int, n_global: int, decay: float) -> float:
    if decay >= 1.0:
        return 1.0
    m = re.match(r"local_encoder\.stack\.layers\.(\d+)\.", name)
    if m:
        return decay ** (n_local - 1 - int(m.group(1)))
    m = re.match(r"global_encoder\.layers\.(\d+)\.", name)
    if m:
        return decay ** (n_global - 1 - int(m.group(1)))
    if name.startswith("embeddings."):
        return decay ** n_local
    return 1.0


def build_param_groups(model, lr: LRConfig) -> tuple[list[dict], list[dict]]:
    """Returns (optimizer groups, human-readable report). Every parameter lands in exactly one group."""
    c = model.config
    buckets: dict = {}
    for name, p in model.named_parameters():
        group = classify_parameter(name)
        scale = _layer_scale(name, c.n_local_layers, c.n_global_layers, lr.layer_decay)
        decayed = p.ndim >= 2 and "embedding" not in name and group != "router" and not name.endswith(".missing")
        buckets.setdefault((group, round(scale, 8), decayed), []).append((name, p))
    groups, report, seen = [], [], set()
    for (group, scale, decayed), members in sorted(buckets.items()):
        value = lr.base_lr * lr.multipliers[group] * scale
        groups.append({"params": [p for _, p in members], "lr": value, "weight_decay": lr.weight_decay if decayed else 0.0,
                       "group": group, "layer_scale": scale})
        report.append({"group": group, "lr": value, "weight_decay": groups[-1]["weight_decay"], "layer_scale": scale,
                       "tensors": len(members), "parameters": sum(p.numel() for _, p in members),
                       "trainable": sum(p.numel() for _, p in members if p.requires_grad)})
        seen.update(id(p) for _, p in members)
    assert len(seen) == sum(1 for _ in model.parameters()), "a parameter was assigned twice"
    return groups, report


def warmup_cosine(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_backbone_trainable(model, last_n: int) -> int:
    """Gradual unfreezing: make the last ``last_n`` blocks of the pretrained backbone trainable (0 = frozen)."""
    backbone = getattr(model, "pretrained_backbone", None)
    if backbone is None:
        return 0
    stacks = [m for m in backbone.modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 1]
    layers = max(stacks, key=len) if stacks else None
    for name, p in backbone.named_parameters():
        if not name.startswith("projection"):
            p.requires_grad = False
    if layers is not None and last_n > 0:
        for layer in list(layers)[-last_n:]:
            for p in layer.parameters():
                p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


class ParameterEMA:
    def __init__(self, model, decay: float = 0.999):
        self.decay, self.updates = decay, 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters()}
        self._backup = None

    @torch.no_grad()
    def update(self, model) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for n, p in model.named_parameters():
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_in(self, model) -> None:
        self._backup = {n: p.detach().clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.copy_(self.shadow[n])

    @torch.no_grad()
    def swap_out(self, model) -> None:
        for n, p in model.named_parameters():
            p.copy_(self._backup[n])
        self._backup = None


# ------------------------------------------------------------------------------------------ losses
@dataclass
class LossWeights:
    conflict_outcome: float = 0.10
    family: float = 0.10
    unknown: float = 0.10
    review: float = 0.05
    agent_risk: float = 0.05
    provenance_risk: float = 0.05
    chunk_localization: float = 0.20
    token_evidence: float = 0.10
    level_supervision: float = 0.05
    hier_group: float = 0.10
    modality_evidence: float = 0.05
    router_z: float = 1e-3


def _bce(logits, target, mask=None):
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    if mask is None:
        return loss.mean()
    mask = mask.float()
    while mask.ndim < loss.ndim:
        mask = mask.unsqueeze(-1)
    return (loss * mask).sum() / (mask.expand_as(loss).sum().clamp_min(1.0))


def _window_overlap(start, end, valid, spans, span_labels, span_mask):
    """start/end/valid: [B, C, G]; spans [B, K, 2] -> label presence [B, C, G, L] (any overlapping span)."""
    s0, s1 = spans[..., 0][:, None, None, :], spans[..., 1][:, None, None, :]
    hit = (start.unsqueeze(-1) < s1) & (end.unsqueeze(-1) > s0) & valid.unsqueeze(-1) & span_mask[:, None, None, :]
    return (hit.unsqueeze(-1).float() * span_labels[:, None, None, :, :]).amax(3), hit.any(-1)


def _window_bounds(token_index, token_valid, size):
    B, C, T = token_index.shape
    pad = (-T) % size
    idx = F.pad(token_index, (0, pad), value=0)
    val = F.pad(token_valid, (0, pad), value=False)
    G = idx.shape[-1] // size
    idx, val = idx.view(B, C, G, size), val.view(B, C, G, size)
    big = torch.iinfo(torch.long).max // 2
    start = torch.where(val, idx, torch.full_like(idx, big)).amin(-1)
    end = torch.where(val, idx + 1, torch.full_like(idx, -big)).amax(-1)
    return start, end, val.any(-1)


def evidence_targets(batch, outputs):
    """Chunk-, level- and token-level targets derived from annotated absolute-token evidence spans."""
    spans, labels, smask = batch["evidence_spans"], batch["evidence_span_labels"], batch["evidence_span_mask"]
    has = batch["has_evidence_annotation"]
    idx, valid = outputs["token_index"], outputs["token_valid"]
    out = {"has": has}
    if spans.shape[1] == 0:        # annotated rows without any span: everything is a negative
        L = labels.shape[-1]
        B, C, T = idx.shape
        out["chunk"] = idx.new_zeros((B, C, L), dtype=torch.float)
        out["token"] = idx.new_zeros((B, C, T), dtype=torch.float)
        out["levels"] = {}
        return out
    start, end, any_valid = _window_bounds(idx, valid, idx.shape[-1])
    out["chunk"], _ = _window_overlap(start, end, any_valid, spans, labels, smask)
    out["chunk"] = out["chunk"][:, :, 0]
    cov = (idx.unsqueeze(-1) >= spans[..., 0][:, None, None, :]) & (idx.unsqueeze(-1) < spans[..., 1][:, None, None, :]) \
        & smask[:, None, None, :]
    out["token"] = (cov.any(-1) & valid).float()
    out["levels"] = {}
    for i in range(len([k for k in outputs if k.startswith("level") and k.endswith("_logits")])):
        size = int(outputs["_scale_windows"][i])
        s, e, v = _window_bounds(idx, valid, size)
        out["levels"][i], _ = _window_overlap(s, e, v, spans, labels, smask)
    return out


def compute_v5_loss(outputs: dict, targets: torch.Tensor, batch: dict, cfg, base_loss_fn, criterion,
                    weights: LossWeights | None = None, label_groups: torch.Tensor | None = None,
                    scale_windows=None):
    """v4 terms (label, balance, contrastive, ood, severity, svdd, binary conflict) + label-gated v5 terms."""
    w = weights or LossWeights()
    base_outputs = outputs
    if "conflict_logits" in outputs and outputs["conflict_logits"].shape[-1] > 6:
        base_outputs = {**outputs, "conflict_logits": outputs["conflict_logits"][:, :6],
                        "conflict_mask": outputs["conflict_mask"][:, :6]}      # v4 pair order is the first six
    total, comps = base_loss_fn(base_outputs, targets, batch, criterion, cfg)
    dev = targets.device

    def add(name, weight, value):
        nonlocal total
        if torch.is_tensor(value):
            total = total + weight * value
            comps[name] = value.detach()

    if outputs.get("router_z_loss") is not None:
        add("router_z_loss", w.router_z, outputs["router_z_loss"].float())
    if "hier_group_logits" in outputs and label_groups is not None:
        g = outputs["hier_group_logits"]
        group_t = torch.zeros_like(g.float()).scatter_reduce(1, label_groups.to(dev).unsqueeze(0).expand(targets.shape[0], -1),
                                                             targets.float(), "amax", include_self=False)
        add("hier_group_loss", w.hier_group, _bce(g, group_t))
    if "family_logits" in outputs and "family_labels" in batch:
        fam = batch["family_labels"].to(dev)
        known = fam >= 0
        if known.any():
            add("family_loss", w.family, F.cross_entropy(outputs["family_logits"][known].float(), fam[known]))
    for key, out_key, weight in (("unknown_labels", "unknown_logits", w.unknown), ("review_labels", "review_logits", w.review),
                                 ("agent_risk_labels", "agent_risk_logits", w.agent_risk),
                                 ("provenance_risk_labels", "provenance_risk_logits", w.provenance_risk)):
        if out_key in outputs and key in batch:
            lab = batch[key].to(dev)
            known = lab >= 0
            if known.any():
                add(key.replace("_labels", "_loss"), weight, _bce(outputs[out_key][known], lab[known]))
    if "conflict_outcome_logits" in outputs and "conflict_outcomes" in batch:
        lab = batch["conflict_outcomes"].to(dev)
        valid = (lab >= 0) & outputs["conflict_mask"]
        if valid.any():
            add("conflict_outcome_loss", w.conflict_outcome,
                F.cross_entropy(outputs["conflict_outcome_logits"][valid].float(), lab[valid]))
    if "has_evidence_annotation" in batch and bool(batch["has_evidence_annotation"].any()):
        outputs = {**outputs, "_scale_windows": scale_windows or []}
        t = evidence_targets({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}, outputs)
        has = t["has"].to(dev)
        chunk_mask = outputs["chunk_mask"] & has.unsqueeze(1)
        if chunk_mask.any():
            add("chunk_localization_loss", w.chunk_localization, _bce(outputs["chunk_logits"], t["chunk"], chunk_mask))
            token_mask = outputs["token_valid"] & has.view(-1, 1, 1)
            add("token_evidence_loss", w.token_evidence, _bce(outputs["token_evidence_scores"], t["token"], token_mask))
            level_total = None
            for i, target in t["levels"].items():
                logits, lmask = outputs[f"level{i}_logits"], outputs[f"level{i}_mask"] & has.view(-1, 1, 1)
                loss = _bce(logits, target, lmask)
                level_total = loss if level_total is None else level_total + loss
            if level_total is not None:
                add("level_supervision_loss", w.level_supervision, level_total / max(1, len(t["levels"])))
    for ev_key, score_key, mask_key in (("region_evidence", "region_scores", "region_valid"),
                                        ("audio_segment_evidence", "audio_segment_scores", None),
                                        ("video_frame_evidence", "video_frame_scores", None),
                                        ("agent_event_evidence", "agent_event_scores", "agent_event_mask"),
                                        ("provenance_node_evidence", "provenance_node_scores", "provenance_node_mask")):
        tgt_key, known_key = ev_key.replace("_evidence", "_evidence_targets"), ev_key.replace("_evidence", "_evidence_known")
        if score_key in outputs and tgt_key in batch and bool(batch[known_key].any()):
            scores = outputs[score_key]
            tgt = batch[tgt_key].to(dev)[:, :scores.shape[1]]
            tgt = F.pad(tgt, (0, scores.shape[1] - tgt.shape[1]))
            mask = batch[known_key].to(dev).unsqueeze(1).expand_as(scores)
            if mask_key and mask_key in outputs:
                mask = mask & outputs[mask_key]
            add(ev_key.replace("_evidence", "_evidence_loss"), w.modality_evidence, _bce(scores, tgt, mask))
    return total, comps


# ------------------------------------------------------------------------------------------ diagnostics
class TrainingDiagnostics:
    """Per-module gradient/parameter statistics and automatic detection of unhealthy layers."""

    def __init__(self, vanishing: float = 1e-9, exploding: float = 1e3, entropy_floor: float = 0.05):
        self.vanishing, self.exploding, self.entropy_floor = vanishing, exploding, entropy_floor
        self._before: dict | None = None

    @staticmethod
    def _module_of(name: str) -> str:
        parts = name.split(".")
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                return ".".join(parts[:i + 2])
        return ".".join(parts[:2]) if len(parts) > 2 else parts[0]

    def snapshot(self, model) -> None:
        self._before = {n: p.detach().clone() for n, p in model.named_parameters()}

    def after_step(self, model, frozen_expected: tuple = ("pretrained_backbone.",)) -> dict:
        per_module: dict = {}
        for n, p in model.named_parameters():
            m = per_module.setdefault(self._module_of(n), {"grad_sq": 0.0, "param_sq": 0.0, "update_sq": 0.0,
                                                           "params": 0, "with_grad": 0, "frozen": 0})
            m["params"] += p.numel()
            m["param_sq"] += float(p.detach().float().pow(2).sum())
            if not p.requires_grad:
                m["frozen"] += p.numel()
            if p.grad is not None:
                m["with_grad"] += p.numel()
                m["grad_sq"] += float(p.grad.detach().float().pow(2).sum())
            if self._before is not None:
                m["update_sq"] += float((p.detach() - self._before[n]).float().pow(2).sum())
        report = {}
        for name, m in per_module.items():
            report[name] = {"grad_norm": math.sqrt(m["grad_sq"]), "param_norm": math.sqrt(m["param_sq"]),
                            "update_norm": math.sqrt(m["update_sq"]), "params": m["params"],
                            "grad_coverage": m["with_grad"] / max(1, m["params"])}
        flags = {"dead": [], "vanishing": [], "exploding": [], "frozen_unintended": []}
        for name, r in report.items():
            if r["grad_coverage"] == 0.0 and per_module[name]["frozen"] < per_module[name]["params"]:
                flags["dead"].append(name)
            elif r["grad_norm"] < self.vanishing:
                flags["vanishing"].append(name)
            if not math.isfinite(r["grad_norm"]) or r["grad_norm"] > self.exploding:
                flags["exploding"].append(name)
        for n, p in model.named_parameters():
            if not p.requires_grad and not n.startswith(frozen_expected):
                flags["frozen_unintended"].append(n)
        self._before = None
        return {"modules": report, "flags": flags}

    @torch.no_grad()
    def layer_report(self, model, token_ids, attention_mask=None, **kwargs) -> dict:
        """Activation RMS, residual magnitudes, update ratio and attention entropy per local layer, plus routing."""
        from .text import make_chunks
        was_training = model.training
        model.eval()
        c, o = model.config, model.opts
        ch = make_chunks(token_ids, attention_mask, c.chunk_tokens, o.chunk_stride, None, None, None, pad_id=model.pad_id)
        B, C, T = ch.ids.shape
        flat = lambda t: t.reshape(B * C, *t.shape[2:])
        ids, valid, index = flat(ch.ids), flat(ch.valid), flat(ch.token_index)
        semantic = None
        if model.canonical:
            mask = valid.clone()
            mask[:, 0] = True
            semantic, _ = model.pretrained_backbone(ids, mask.long())
        x = model.embeddings(ids, valid, index, {}, semantic)
        from ..layers import build_pattern_mask, local_positions
        pos = local_positions(valid)
        allowed = build_pattern_mask(o.local_pattern, pos, pos, valid, valid, window=o.local_window,
                                     dilation=o.local_dilation, stride=max(1, o.local_window // 2))
        stats = model.local_encoder.stack.layer_diagnostics(x, pos, allowed, valid)
        flags = {"attention_collapse": [s["layer"] for s in stats if s["attention_entropy"] < self.entropy_floor],
                 "dead_layers": [s["layer"] for s in stats if s["update_ratio"] < 1e-6],
                 "exploding_activations": [s["layer"] for s in stats if not math.isfinite(s["activation_rms"])
                                           or s["activation_rms"] > 1e3]}
        routing = model.routing_report()["moe"]
        for r in routing:
            r["collapsed"] = bool(r["dead_experts"]) or (r["max_entropy"] > 0 and r["entropy"] < 0.3 * r["max_entropy"])
        flags["expert_collapse"] = [r["name"] for r in routing if r["collapsed"]]
        model.train(was_training)
        return {"layers": stats, "routing": routing, "flags": flags}
