"""v5 dataset schema, collation, modality-aware batching and model-input assembly.

Extends the v4 JSONL schema with: media references (never raw bytes), per-token metadata streams, five-way
conflict outcomes, family / unknown / review / risk labels and evidence annotations. Everything is optional;
labels that are absent simply switch the corresponding loss term off."""
from __future__ import annotations

import math
import random
from array import array
from collections import defaultdict

import torch
from torch.utils.data import Sampler

from ..config import OSNNConfig
from ..data import JsonlSecurityDataset, collate_batch
from ..layers.fusion import PAIRS
from .config import OSNNV5Options
from .media import KINDS, MediaError, MediaLimits, MediaLoader, validate_reference

# NOTE: the v4 batch already uses "source_ids" for per-row source-group strings, so the token-level source
# stream travels as "token_source_ids" in rows/batches and is passed to the model as source_ids.
META_STREAMS = {"token_type_ids": "num_token_types", "segment_ids": "num_segments", "token_source_ids": "num_sources",
                "language_ids": "num_languages", "trust_ids": "num_trust_levels",
                "provenance_ids": "num_provenance_kinds"}
BINARY_LABELS = ("unknown_label", "review_label", "agent_risk_label", "provenance_risk_label")
INDEX_EVIDENCE = ("agent_event_evidence", "provenance_node_evidence", "region_evidence", "audio_segment_evidence",
                  "video_frame_evidence")
V5_ROW_KEYS = (tuple(META_STREAMS) + BINARY_LABELS + INDEX_EVIDENCE +
               ("media", "family_label", "conflict_outcomes", "evidence_spans"))
# Modules that exist but have NO training path from this data pipeline (see tools/v5_branch_coverage.py for the measured list).
IMPLEMENTED_NOT_TRAINED = {
    "osnn.layers.audio.PretrainedSpeechAdapter": "implemented and unit-tested with an injected backbone; not selectable from "
                                                 "OSNNV5Options, so no model/training path reaches it",
}


class JsonlSecurityDatasetV5(JsonlSecurityDataset):
    def __init__(self, path, cfg: OSNNConfig, max_tokens: int | None = None, max_media_items: int = 3, **kwargs):
        if cfg.architecture_version != 5:
            raise ValueError("JsonlSecurityDatasetV5 requires an architecture_version=5 config")
        self.cfg, self.opts = cfg, OSNNV5Options.from_dict(cfg.v5)
        self.max_media_items = max_media_items
        self.signatures = array("H")
        self.v5_stats = {"rows_with_media": 0, "rows_with_evidence": 0, "rows_with_outcomes": 0}
        super().__init__(path, max_tokens=max_tokens, vocab_size=cfg.vocab_size, num_labels=cfg.num_labels,
                         agent_event_dim=cfg.agent_event_dim, modality_feature_dim=cfg.modality_feature_dim,
                         severity_classes=cfg.severity_classes, max_agent_events=cfg.max_agent_events,
                         max_modality_tokens=cfg.max_modality_tokens, max_provenance_nodes=cfg.max_provenance_nodes,
                         architecture_version=5, **kwargs)
        self.has_advanced_fields = True     # v5 collation always carries the extras dictionary

    # -------------------------------------------------------------- validation
    def _decode_and_validate(self, line: bytes, line_no: int) -> dict:
        row = super()._decode_and_validate(line, line_no)
        where = f"Line {line_no}"
        n_ids = len(row["input_ids"])
        for key, size_name in META_STREAMS.items():
            if key in row:
                values, size = row[key], getattr(self.opts, size_name)
                if (not isinstance(values, list) or len(values) != n_ids
                        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= size for v in values)):
                    raise ValueError(f"{where}: {key} must hold one integer in [0, {size - 1}] per input id")
        media = row.get("media", [])
        if not isinstance(media, list) or len(media) > self.max_media_items:
            raise ValueError(f"{where}: media must be a list of at most {self.max_media_items} references")
        kinds = []
        for entry in media:
            try:
                validate_reference(entry, f"{where} media")
            except MediaError as exc:
                raise ValueError(str(exc)) from exc
            kinds.append(entry["kind"])
        if len(kinds) != len(set(kinds)):
            raise ValueError(f"{where}: at most one media reference per kind (one image, one audio, one video)")
        if "family_label" in row:
            fam = row["family_label"]
            families = self.opts.num_attack_families or self.num_labels
            if isinstance(fam, bool) or not isinstance(fam, int) or not -1 <= fam < families:
                raise ValueError(f"{where}: family_label must be -1 or an integer below {families}")
        for key in BINARY_LABELS:
            if key in row and (isinstance(row[key], bool) or row[key] not in (-1, 0, 1)):
                raise ValueError(f"{where}: {key} must be -1, 0 or 1")
        if "conflict_outcomes" in row:
            values = row["conflict_outcomes"]
            if (not isinstance(values, list) or len(values) != len(PAIRS)
                    or any(isinstance(v, bool) or not isinstance(v, int) or not -1 <= v <= 4 for v in values)):
                raise ValueError(f"{where}: conflict_outcomes needs {len(PAIRS)} integers in -1..4")
            self.v5_stats["rows_with_outcomes"] += 1
        if "evidence_spans" in row:
            spans = row["evidence_spans"]
            if not isinstance(spans, list):
                raise ValueError(f"{where}: evidence_spans must be a list")
            for span in spans:
                ok = (isinstance(span, dict) and set(span) <= {"start", "end", "labels"}
                      and isinstance(span.get("start"), int) and isinstance(span.get("end"), int)
                      and 0 <= span["start"] < span["end"] <= n_ids
                      and isinstance(span.get("labels"), list)
                      and all(isinstance(i, int) and 0 <= i < self.num_labels for i in span["labels"]))
                if not ok:
                    raise ValueError(f"{where}: each evidence span needs 0 <= start < end <= {n_ids} and valid labels")
            self.v5_stats["rows_with_evidence"] += 1
        for key in INDEX_EVIDENCE:
            if key in row and (not isinstance(row[key], list)
                               or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in row[key])):
                raise ValueError(f"{where}: {key} must be a list of non-negative integers")
        if media:
            self.v5_stats["rows_with_media"] += 1
        bits = sum(1 << i for i, kind in enumerate(KINDS) if kind in kinds)
        bits |= (bool(row.get("agent_events") or row.get("agent_event_records")) << 3) | \
                (bool(row.get("provenance_events")) << 4) | (bool(row.get("modality_features")) << 5)
        bucket = min(15, max(0, math.ceil(math.log2(max(1, n_ids) / 32.0))))
        self.signatures.append(bits | (bucket << 6))
        return row

    def _augment_extras(self, row, extras) -> None:
        for key in V5_ROW_KEYS:
            if key in row:
                extras[key] = row[key]


class ModalityAwareBatchSampler(Sampler):
    """Batches rows with the same modality signature and length bucket together, so a batch does not pay
    for image/audio/video encoders (or padding) that most of its rows do not use."""

    def __init__(self, dataset: JsonlSecurityDatasetV5, batch_size: int, shuffle: bool = True, seed: int = 0):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.signatures, self.batch_size, self.shuffle, self.seed, self.epoch = dataset.signatures, batch_size, shuffle, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups = defaultdict(list)
        for index, sig in enumerate(self.signatures):
            groups[sig].append(index)
        batches, leftovers = [], []
        for sig in sorted(groups):
            members = groups[sig]
            if self.shuffle:
                rng.shuffle(members)
            full = len(members) - len(members) % self.batch_size
            batches += [members[i:i + self.batch_size] for i in range(0, full, self.batch_size)]
            leftovers += members[full:]
        leftovers.sort(key=lambda i: self.signatures[i])      # neighbours in signature space share a batch
        batches += [leftovers[i:i + self.batch_size] for i in range(0, len(leftovers), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        groups = defaultdict(int)
        for sig in self.signatures:
            groups[sig] += 1
        full = sum(n // self.batch_size for n in groups.values())
        rest = sum(n % self.batch_size for n in groups.values())
        return full + math.ceil(rest / self.batch_size)


class V5Collator:
    """Picklable collate function. Media is loaded lazily here (inside DataLoader workers), verified against
    its recorded sha256 and bounded by MediaLimits. strict_media=False degrades a failed file to 'missing'
    and records the error instead of dropping the row silently."""

    def __init__(self, cfg: OSNNConfig, media_root=None, limits: MediaLimits = MediaLimits(), strict_media: bool = True):
        self.cfg, self.media_root, self.limits, self.strict = cfg, media_root, limits, strict_media
        self._loader = None

    def _media_loader(self) -> MediaLoader:
        if self._loader is None:
            if self.media_root is None:
                raise MediaError("rows reference media but no media_root was configured")
            self._loader = MediaLoader(self.media_root, self.limits)
        return self._loader

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_loader"] = None
        return state

    def __call__(self, rows):
        c = self.cfg
        batch = collate_batch(rows, c.agent_event_dim, c.modality_feature_dim, c.provenance_node_dim,
                              c.max_provenance_nodes, c.pretrained_backbone_pad_token_id)
        extras = [r[2] if len(r) > 2 else {} for r in rows]
        B, S = batch["input_ids"].shape
        lengths = [len(r[0]) for r in rows]
        for key in META_STREAMS:
            if any(key in e for e in extras):
                tensor = torch.zeros((B, S), dtype=torch.long)
                for i, e in enumerate(extras):
                    if key in e:
                        tensor[i, :lengths[i]] = torch.tensor(e[key][:lengths[i]], dtype=torch.long)
                batch[key] = tensor
        batch["family_labels"] = torch.tensor([e.get("family_label", -1) for e in extras], dtype=torch.long)
        for key in BINARY_LABELS:
            batch[key.replace("_label", "_labels")] = torch.tensor([float(e.get(key, -1)) for e in extras])
        outcomes = torch.full((B, len(PAIRS)), -1, dtype=torch.long)
        for i, e in enumerate(extras):
            if "conflict_outcomes" in e:
                outcomes[i] = torch.tensor(e["conflict_outcomes"], dtype=torch.long)
        batch["conflict_outcomes"] = outcomes
        spans = [e.get("evidence_spans") for e in extras]
        k = max((len(s) for s in spans if s), default=0)
        span_idx = torch.zeros((B, k, 2), dtype=torch.long)
        span_labels = torch.zeros((B, k, c.num_labels))
        span_mask = torch.zeros((B, k), dtype=torch.bool)
        for i, s in enumerate(spans):
            for j, span in enumerate(s or []):
                span_idx[i, j] = torch.tensor([span["start"], min(span["end"], lengths[i])])
                span_mask[i, j] = span["start"] < lengths[i]
                span_labels[i, j, span["labels"]] = 1.0
        batch.update(evidence_spans=span_idx, evidence_span_labels=span_labels, evidence_span_mask=span_mask,
                     has_evidence_annotation=torch.tensor([s is not None for s in spans]))
        for key in INDEX_EVIDENCE:
            if any(key in e for e in extras):
                width = max((max(e[key], default=-1) + 1 for e in extras if key in e), default=1)
                target = torch.zeros((B, max(width, 1)))
                known = torch.zeros(B, dtype=torch.bool)
                for i, e in enumerate(extras):
                    if key in e:
                        known[i] = True
                        if e[key]:
                            target[i, torch.tensor(e[key])] = 1.0
                batch[key.replace("_evidence", "_evidence_targets")], batch[key.replace("_evidence", "_evidence_known")] = target, known
        self._attach_media(batch, extras)
        return batch

    def _attach_media(self, batch: dict, extras: list) -> None:
        B = len(extras)
        loaded: list[dict] = [{} for _ in range(B)]
        report: list[dict] = [{} for _ in range(B)]
        for i, e in enumerate(extras):
            for item in e.get("media", []):
                try:
                    loaded[i][item["kind"]] = self._media_loader().load(item)
                    info = loaded[i][item["kind"]]
                    report[i][item["kind"]] = {k: v for k, v in info.items() if not torch.is_tensor(v)
                                               and k not in ("valid_hw",)}
                except MediaError as exc:
                    if self.strict:
                        raise
                    report[i][item["kind"]] = {"error": str(exc)}
        batch["media_report"] = report
        if not any("image" in m for m in loaded) and not any("audio" in m for m in loaded) \
                and not any("video" in m for m in loaded):
            return
        if any("image" in m for m in loaded):
            hs = [m["image"]["tensor"].shape[-2] for m in loaded if "image" in m]
            ws = [m["image"]["tensor"].shape[-1] for m in loaded if "image" in m]
            images = torch.zeros((B, 3, max(hs), max(ws)))
            valid_hw = torch.zeros((B, 2), dtype=torch.long)
            for i, m in enumerate(loaded):
                if "image" in m:
                    t = m["image"]["tensor"]
                    images[i, :, :t.shape[1], :t.shape[2]] = t
                    valid_hw[i] = torch.tensor(t.shape[-2:])
            batch.update(raw_images=images, image_valid_hw=valid_hw.clamp_min(1),
                         image_present=torch.tensor(["image" in m for m in loaded]))
        if any("audio" in m for m in loaded):
            n = max(m["audio"]["length"] for m in loaded if "audio" in m)
            audio = torch.zeros((B, max(n, 1)))
            lengths = torch.zeros(B, dtype=torch.long)
            source = torch.zeros(B, dtype=torch.long)
            for i, m in enumerate(loaded):
                if "audio" in m:
                    t = m["audio"]["tensor"]
                    audio[i, :t.numel()], lengths[i], source[i] = t, t.numel(), m["audio"]["source_length"]
            batch.update(raw_audio=audio, audio_lengths=lengths, audio_source_lengths=source)
        if any("video" in m for m in loaded):
            vids = [m["video"] for m in loaded if "video" in m]
            f = max(v["tensor"].shape[0] for v in vids)
            h, w = max(v["tensor"].shape[2] for v in vids), max(v["tensor"].shape[3] for v in vids)
            frames = torch.zeros((B, f, 3, h, w))
            mask = torch.zeros((B, f), dtype=torch.bool)
            times = torch.zeros((B, f))
            for i, m in enumerate(loaded):
                if "video" in m:
                    t = m["video"]["tensor"]
                    frames[i, :t.shape[0], :, :t.shape[2], :t.shape[3]] = t
                    mask[i, :t.shape[0]] = True
                    if m["video"]["timestamps"] is not None:
                        times[i, :t.shape[0]] = m["video"]["timestamps"]
            batch.update(raw_video_frames=frames, video_frame_mask=mask)
            if all(v["timestamps"] is not None for v in vids):   # never invent times for rows that lack them
                batch["video_timestamps"] = times
            if all(v["duration"] is not None for v in vids):
                batch["video_duration"] = torch.tensor([m["video"]["duration"] if "video" in m else 1.0 for m in loaded])


_V4_MAP = ("agent_events", "event_mask", "event_adjacency", "modality_features", "modality_mask",
           "provenance_node_features", "provenance_edge_index", "provenance_edge_types", "provenance_node_mask",
           "provenance_edge_mask", "agent_edge_index", "agent_edge_types", "agent_edge_mask", "agent_timestamps",
           "agent_timestamp_mask")
_V5_MAP = tuple(META_STREAMS) + ("raw_images", "image_valid_hw", "image_present", "raw_audio", "audio_lengths",
                                 "audio_source_lengths", "raw_video_frames", "video_frame_mask", "video_timestamps",
                                 "video_duration")


_RENAME = {"token_source_ids": "source_ids"}


def model_inputs_v5(batch: dict, device: torch.device) -> dict:
    """Every tensor the v5 forward can consume, taken from a collated batch (text ids go positionally)."""
    kwargs = {}
    for key in _V4_MAP + _V5_MAP:
        if key in batch:
            kwargs[_RENAME.get(key, key)] = batch[key].to(device, non_blocking=device.type == "cuda")
    return kwargs
