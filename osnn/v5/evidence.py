"""Evidence attribution for v5 predictions.

Attention weights and the supervised evidence-head scores are NOT presented as faithful explanations here.
Attribution comes from Integrated Gradients (completeness-checked) and chunk occlusion, and is validated against
annotated evidence with precision@k / AUROC / deletion curves. Every report carries coverage and uncertainty."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .text import make_chunks


# ------------------------------------------------------------------------------------------ core IG
def integrated_gradients(fn, x: torch.Tensor, baseline: torch.Tensor | None = None, steps: int = 32):
    """Midpoint-rule IG of scalar-valued ``fn`` at ``x``. fn(x_interp) must return a tensor whose sum is the
    attributed quantity. Returns (attribution, f(x), f(baseline)); sum(attribution) ~ f(x) - f(baseline)."""
    baseline = torch.zeros_like(x) if baseline is None else baseline
    total = torch.zeros_like(x)
    for k in range(steps):
        point = (baseline + (k + 0.5) / steps * (x - baseline)).detach().requires_grad_(True)
        value = fn(point).sum()
        total += torch.autograd.grad(value, point)[0]
    with torch.no_grad():
        f_x, f_base = fn(x).sum(), fn(baseline).sum()
    return (x - baseline) * total / steps, float(f_x), float(f_base)


def _completeness(attr: torch.Tensor, f_x: float, f_base: float) -> dict:
    gap = float(attr.sum()) - (f_x - f_base)
    scale = max(abs(f_x - f_base), 1e-6)
    return {"f_input": f_x, "f_baseline": f_base, "attribution_sum": float(attr.sum()), "completeness_gap": gap,
            "relative_gap": abs(gap) / scale}


@dataclass
class EvidenceReport:
    method: str
    target: int
    items: dict = field(default_factory=dict)
    completeness: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    caveats: list = field(default_factory=list)


def _coverage(outputs: dict) -> dict:
    cov = {"modalities_present": {k: bool(v.all()) for k, v in outputs.get("modality_present", {}).items()}}
    for key in ("audio_coverage", "audio_status", "video_coverage", "image_resized", "provenance_dropped_edges"):
        if key in outputs and torch.is_tensor(outputs[key]):
            cov[key] = outputs[key].tolist()
    return cov


# ------------------------------------------------------------------------------------------ text
def text_attribution(model, token_ids, attention_mask=None, target: int = 0, steps: int = 32, **kwargs) -> EvidenceReport:
    """Token-level IG at the embedding injection point, mapped back to absolute token positions.
    Overlapping chunk contributions are averaged. Chunk scores are sums of their tokens' scores."""
    was_training = model.training
    model.eval()
    module = model.embeddings.token if model.embeddings.token is not None else model.pretrained_backbone
    on_backbone = model.embeddings.token is None
    captured = {}

    def capture(_m, _i, out):
        captured["x"] = (out[0] if on_backbone else out).detach()

    handle = module.register_forward_hook(capture)
    with torch.no_grad():
        reference = model(token_ids, attention_mask, **kwargs)
    handle.remove()
    x = captured["x"]
    state = {}

    def swap(_m, _i, out):
        point = state["point"]
        return (point, out[1]) if on_backbone else point

    def fn(point):
        state["point"] = point
        handle = module.register_forward_hook(swap)
        try:
            out = model(token_ids, attention_mask, **kwargs)
        finally:
            handle.remove()
        return out["logits"][:, target]

    attr, f_x, f_base = integrated_gradients(fn, x, None, steps)
    token_scores = attr.sum(-1)                                           # [B*C, T]
    cfg, opts = model.config, model.opts
    ch = make_chunks(token_ids, attention_mask, cfg.chunk_tokens, opts.chunk_stride, None, kwargs.get("position_offset"),
                     None, pad_id=model.pad_id)
    B, C, T = ch.ids.shape
    scores = token_scores.view(B, C, T) * ch.valid
    S = int(ch.token_index[ch.valid].max()) + 1            # padded slots carry positions but no tokens
    flat = torch.zeros(B, S)
    count = torch.zeros(B, S)
    index = (ch.token_index - ch.token_index[ch.valid].min()).clamp(0, S - 1)
    flat.scatter_add_(1, index.view(B, -1), scores.view(B, -1))
    count.scatter_add_(1, index.view(B, -1), ch.valid.float().view(B, -1))
    report = EvidenceReport("integrated_gradients(embedding, midpoint rule)", target)
    report.items = {"token_attribution": flat / count.clamp_min(1.0), "chunk_attribution": scores.sum(-1),
                    "chunk_offsets": ch.offsets}
    report.completeness = _completeness(attr, f_x, f_base)
    report.coverage = _coverage(reference)
    report.caveats = ["attribution explains the logit of the chosen label for this exact input and baseline",
                      "attention weights and evidence-head scores are not used as explanations"]
    model.train(was_training)
    return report


def chunk_occlusion(model, token_ids, attention_mask=None, target: int = 0, **kwargs) -> torch.Tensor:
    """Drop in the target logit when each chunk is removed (model-agnostic cross-check for IG chunk scores)."""
    was_training = model.training
    model.eval()
    cfg, opts = model.config, model.opts
    ch = make_chunks(token_ids, attention_mask, cfg.chunk_tokens, opts.chunk_stride, None, None, None, pad_id=model.pad_id)
    B, C, _ = ch.ids.shape
    mask = torch.ones_like(token_ids) if attention_mask is None else attention_mask.clone()
    drops = torch.zeros(B, C)
    with torch.no_grad():
        base = model(token_ids, mask, **kwargs)["logits"][:, target]
        for c in range(C):
            occluded = mask.clone()
            for b in range(B):
                positions = ch.token_index[b, c][ch.valid[b, c]].clamp_max(token_ids.shape[1] - 1)
                occluded[b, positions] = 0
            if int(occluded.sum(1).min()) == 0:
                drops[:, c] = float("nan")          # a row would become empty: undefined, never silently zero
                continue
            drops[:, c] = base - model(token_ids, occluded, **kwargs)["logits"][:, target]
    model.train(was_training)
    return drops


# ------------------------------------------------------------------------------------------ other modalities
def _modal_ig(model, inputs: dict, key: str, target: int, steps: int, baseline=None):
    model.eval()

    def fn(point):
        return model(**{**inputs, key: point})["logits"][:, target]

    attr, f_x, f_base = integrated_gradients(fn, inputs[key].float(), baseline, steps)
    return attr, _completeness(attr, f_x, f_base)


def image_region_attribution(model, inputs: dict, target: int = 0, steps: int = 16) -> EvidenceReport:
    """IG over pixels, summed into the encoder's region grid (signed). inputs: kwargs for model(...)."""
    attr, comp = _modal_ig(model, inputs, "raw_images", target, steps)
    grid = model.opts.vision_region_grid
    pixels = attr.sum(1, keepdim=True)
    regions = torch.nn.functional.adaptive_avg_pool2d(pixels, grid) * (pixels.shape[-2] * pixels.shape[-1] / grid ** 2)
    report = EvidenceReport("integrated_gradients(pixels->regions)", target, {"pixel_attribution": attr.sum(1),
                                                                             "region_attribution": regions.flatten(1)}, comp)
    report.caveats = ["image evidence is separate from OCR text evidence; OCR alone does not cover hidden visual content"]
    return report


def audio_segment_attribution(model, inputs: dict, target: int = 0, steps: int = 16, bin_samples: int = 1600) -> EvidenceReport:
    attr, comp = _modal_ig(model, inputs, "raw_audio", target, steps)
    pad = (-attr.shape[1]) % bin_samples
    binned = torch.nn.functional.pad(attr, (0, pad)).view(attr.shape[0], -1, bin_samples).sum(-1)
    report = EvidenceReport("integrated_gradients(waveform->time bins)", target,
                            {"sample_attribution": attr, "bin_attribution": binned, "bin_samples": bin_samples}, comp)
    report.caveats = ["time bins are fixed windows of the input waveform, not phoneme or word alignments"]
    return report


def video_frame_attribution(model, inputs: dict, target: int = 0, steps: int = 8) -> EvidenceReport:
    attr, comp = _modal_ig(model, inputs, "raw_video_frames", target, steps)
    return EvidenceReport("integrated_gradients(frames)", target,
                          {"frame_attribution": attr.flatten(2).sum(-1), "timestamps": inputs.get("video_timestamps")}, comp)


def top_causal_paths(edge_index: torch.Tensor, edge_scores: torch.Tensor, causal_edge: torch.Tensor, k: int = 3,
                     max_len: int = 6) -> list[dict]:
    """Highest-scoring paths made only of causal edges (never inferred from timing/order). Single graph."""
    edges = [(int(s), int(d), float(w)) for (s, d), w, c in zip(edge_index.tolist(), edge_scores.tolist(),
                                                                causal_edge.tolist()) if c]
    out_edges: dict = {}
    for s, d, w in edges:
        out_edges.setdefault(s, []).append((d, w))
    paths = []

    def walk(node, path, score, seen):
        if len(path) > 1:
            paths.append({"nodes": list(path), "score": score})
        if len(path) >= max_len:
            return
        for d, w in out_edges.get(node, []):
            if d not in seen:
                walk(d, path + [d], score + w, seen | {d})

    for start in list(out_edges):
        walk(start, [start], 0.0, {start})
    return sorted(paths, key=lambda p: -p["score"])[:k]


def agent_graph_evidence(model, inputs: dict, target: int = 0, steps: int = 16, k: int = 3) -> EvidenceReport:
    """Event-level IG over agent event features and edge-level IG over edge evidence; causal paths are built from
    causal-class edges only (sequence/precedes and correlation never form causal paths)."""
    from ..layers.graphs import CAUSAL, agent_relation_classes
    events_attr, comp_e = _modal_ig(model, inputs, "agent_events", target, steps)
    edge_evidence = inputs.get("agent_edge_evidence")
    if edge_evidence is None:
        edge_evidence = torch.ones(inputs["agent_edge_types"].shape)
    attr, comp_edges = _modal_ig(model, {**inputs, "agent_edge_evidence": edge_evidence},
                                 "agent_edge_evidence", target, steps, torch.full_like(edge_evidence, 1e-3))
    classes = torch.tensor(agent_relation_classes())
    paths = [top_causal_paths(inputs["agent_edge_index"][b], attr[b], classes[inputs["agent_edge_types"][b]] == CAUSAL, k)
            for b in range(attr.shape[0])]
    report = EvidenceReport("integrated_gradients(agent events, edge evidence)", target,
                            {"event_attribution": events_attr.sum(-1), "edge_attribution": attr, "causal_paths": paths},
                            {"events": comp_e, "edges": comp_edges})
    report.caveats = ["paths use recorded causal relations only; temporal proximity is not causality"]
    return report


# ------------------------------------------------------------------------------------------ validation
def evidence_agreement(attribution: torch.Tensor, spans: list[tuple[int, int]], k: int | None = None) -> dict:
    """Compare one attribution vector [S] with annotated evidence spans: precision@k, AUROC, top-k IoU."""
    S = attribution.numel()
    truth = torch.zeros(S, dtype=torch.bool)
    for start, end in spans:
        truth[start:end] = True
    k = k or max(1, int(truth.sum()))
    top = attribution.topk(min(k, S)).indices
    chosen = torch.zeros(S, dtype=torch.bool)
    chosen[top] = True
    positives, negatives = attribution[truth], attribution[~truth]
    if positives.numel() and negatives.numel():
        wins = (positives.unsqueeze(1) > negatives.unsqueeze(0)).float().mean() + \
               0.5 * (positives.unsqueeze(1) == negatives.unsqueeze(0)).float().mean()
        auroc = float(wins)
    else:
        auroc = float("nan")
    inter, union = int((chosen & truth).sum()), int((chosen | truth).sum())
    return {"precision_at_k": inter / max(1, chosen.sum().item()), "auroc": auroc, "top_k_iou": inter / max(1, union), "k": k}


@torch.no_grad()
def deletion_curve(model, token_ids, attribution: torch.Tensor, target: int = 0, fractions=(0.0, 0.1, 0.25, 0.5),
                   baseline_id: int = 0, attention_mask=None, seed: int = 0, **kwargs) -> dict:
    """Replace the top-attributed tokens (vs random tokens) with a neutral id; a faithful attribution makes the
    target logit fall faster than random deletion. Single example [1, S]."""
    model.eval()
    S = token_ids.shape[1]
    order = attribution[0].argsort(descending=True)
    gen = torch.Generator().manual_seed(seed)
    random_order = torch.randperm(S, generator=gen)
    rows = {"fractions": list(fractions), "top": [], "random": []}
    for name, ordering in (("top", order), ("random", random_order)):
        for f in fractions:
            ids = token_ids.clone()
            ids[0, ordering[:int(round(f * S))]] = baseline_id
            rows[name].append(float(model(ids, attention_mask, **kwargs)["logits"][0, target]))
    rows["faithfulness_gap"] = (sum(rows["random"]) - sum(rows["top"])) / len(fractions)   # >0: better than chance
    return rows
