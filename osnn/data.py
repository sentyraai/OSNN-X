"""Validated, disk-indexed JSONL dataset utilities.

The previous reader materialized every token ID and label in RAM before training.
This implementation validates in one streaming pass, stores compact byte offsets,
and reads individual rows lazily. Source/campaign metadata is retained as unique
sets for split-leakage checks rather than duplicated for every training example.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import math
import os
from typing import Optional

import torch
from torch.utils.data import Dataset

from .provenance import SCHEMA_VERSION as PROVENANCE_SCHEMA_VERSION, encode_provenance_events


_ANNOTATION_KEYS = frozenset({"source_id", "campaign_id", "language", "modality", "labels", "provenance", "attack_family", "split", "example_id"})
_ANNOTATION_SUFFIXES = ("_label", "_labels", "_evidence", "_targets", "_spans", "_outcomes")


def content_digest(row: dict) -> bytes:
    """Fingerprint of the model inputs only, so a relabelled or re-attributed copy of a row is still recognised."""
    inputs = {k: v for k, v in row.items() if k not in _ANNOTATION_KEYS and not k.endswith(_ANNOTATION_SUFFIXES)}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")).digest()


class JsonlSecurityDataset(Dataset):
    def __init__(self, path, max_tokens: Optional[int] = None, vocab_size: Optional[int] = None,
                 num_labels: int = 6, max_line_bytes: int = 8 * 1024 * 1024,
                 agent_event_dim: int = 20, modality_feature_dim: int = 256,
                 severity_classes: int = 4, max_agent_events: int = 256,
                 max_modality_tokens: int = 64, max_provenance_nodes: int = 256,
                 architecture_version: int = 3):
        if max_tokens is not None and (isinstance(max_tokens, bool) or max_tokens <= 0):
            raise ValueError("max_tokens must be positive")
        if isinstance(num_labels, bool) or num_labels <= 0:
            raise ValueError("num_labels must be positive")
        if isinstance(max_line_bytes, bool) or not isinstance(max_line_bytes, int) or max_line_bytes <= 0:
            raise ValueError("max_line_bytes must be a positive integer")
        self.path = os.fspath(path)
        self.max_tokens = max_tokens
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.max_line_bytes = max_line_bytes
        self.agent_event_dim = agent_event_dim
        self.modality_feature_dim = modality_feature_dim
        self.severity_classes = severity_classes
        self.max_agent_events = max_agent_events
        self.max_modality_tokens = max_modality_tokens
        self.max_provenance_nodes = max_provenance_nodes
        if architecture_version not in (1, 2, 3, 4, 5, 6):
            raise ValueError("architecture_version must be 1, 2, 3, 4, 5, or 6")
        self.architecture_version = architecture_version
        self.has_advanced_fields = False
        self.has_pretrained_input_ids = False
        self.pretrained_input_rows = 0
        self.pretrained_tokenizer_fingerprints = set()
        self.offsets = array("Q")
        self.lengths = array("I")
        self.group_ids_by_field = {"source_id": set(), "campaign_id": set()}
        self.content_digests = set()
        self.token_features = set()           # optional per-token streams present in the rows
        self._handle = None
        self._handle_pid = None
        self._signature = None

        try:
            with open(self.path, "rb") as handle:
                before = os.fstat(handle.fileno())
                physical_line = 0
                while True:
                    offset = handle.tell()
                    line = handle.readline(max_line_bytes + 1)
                    if not line:
                        break
                    physical_line += 1
                    if len(line) > max_line_bytes:
                        raise ValueError(
                            f"Line {physical_line} exceeds max_line_bytes={max_line_bytes}"
                        )
                    if not line.strip():
                        continue
                    row = self._decode_and_validate(line, physical_line)
                    self.has_advanced_fields = self.has_advanced_fields or any(
                        key in row for key in (
                            "agent_events", "agent_event_records", "modality_features", "ood_label", "severity_label",
                            "provenance_events", "agent_edge_index", "conflict_labels",
                            "pretrained_input_ids",
                        )
                    ) or (self.architecture_version >= 4 and any(
                        key in row for key in ("source_id", "campaign_id", "language", "modality")
                    ))
                    if "pretrained_input_ids" in row:
                        self.has_pretrained_input_ids = True
                        self.pretrained_input_rows += 1
                        self.pretrained_tokenizer_fingerprints.add(row["pretrained_tokenizer_fingerprint"])
                    if len(line) > 0xFFFFFFFF:
                        raise ValueError("JSONL line is too large for the compact byte index")
                    self.offsets.append(offset)
                    self.lengths.append(len(line))
                    self.content_digests.add(content_digest(row))
                    self.token_features.update(k for k in ("flag_ids", "boundary_hints") if k in row)
                    for field in self.group_ids_by_field:
                        value = row.get(field)
                        if value is not None:
                            if not isinstance(value, str):
                                raise ValueError(f"Line {physical_line}: {field} must be a string")
                            if value:
                                self.group_ids_by_field[field].add(value)
                after = os.fstat(handle.fileno())
                self._signature = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != self._signature:
                    raise RuntimeError("dataset file changed while its index was being built")
        except OSError:
            raise
        if not self.offsets:
            raise ValueError(f"Dataset {path!r} has no examples")

    def _decode_and_validate(self, line: bytes, line_no: int) -> dict:
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            reason = exc.msg if isinstance(exc, json.JSONDecodeError) else "invalid UTF-8"
            raise ValueError(f"Line {line_no} is not valid UTF-8 JSON: {reason}") from exc
        if not isinstance(row, dict) or "input_ids" not in row or "labels" not in row:
            raise ValueError(f"Line {line_no} needs input_ids and labels")
        ids, labels = row["input_ids"], row["labels"]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Line {line_no}: input_ids must be a non-empty list")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in ids):
            raise ValueError(f"Line {line_no}: input_ids must contain only integers")
        if any(x < 0 or (self.vocab_size is not None and x >= self.vocab_size) for x in ids):
            upper = f" and less than {self.vocab_size}" if self.vocab_size is not None else ""
            raise ValueError(f"Line {line_no}: token IDs must be non-negative{upper}")
        if not isinstance(labels, list) or len(labels) != self.num_labels:
            raise ValueError(f"Line {line_no}: labels must be a {self.num_labels}-element list")
        for value in labels:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Line {line_no}: labels must be numeric values in [0, 1]")
            if not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Line {line_no}: labels must be finite values in [0, 1]")

        if "agent_event_records" in row:
            records = row["agent_event_records"]
            if not isinstance(records, list) or len(records) > self.max_agent_events:
                raise ValueError(f"Line {line_no}: agent_event_records must be a bounded list")
            try:
                from .agent_features import encode_directed_agent_events
                encoded_vectors, _, _, _, _ = encode_directed_agent_events(records)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Line {line_no}: invalid agent_event_records: {exc}") from exc
            if "agent_events" in row:
                if not isinstance(row["agent_events"], list):
                    raise ValueError(f"Line {line_no}: agent_events must be a list")
                if len(row["agent_events"]) not in (0, len(encoded_vectors)):
                    raise ValueError(f"Line {line_no}: agent_events and agent_event_records have different event counts")
        if "agent_events" in row:
            events = row["agent_events"]
            if not isinstance(events, list):
                raise ValueError(f"Line {line_no}: agent_events must be a list")
            if len(events) > self.max_agent_events:
                raise ValueError(f"Line {line_no}: agent_events exceeds max_agent_events={self.max_agent_events}")
            for event in events:
                if (not isinstance(event, list) or len(event) != self.agent_event_dim
                        or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(float(v)) for v in event)):
                    raise ValueError(
                        f"Line {line_no}: each agent_events vector must contain {self.agent_event_dim} finite numbers"
                    )
        if "event_adjacency" in row:
            adjacency = row["event_adjacency"]
            event_count = len(row.get("agent_events", [])) or len(row.get("agent_event_records", []))
            if (not isinstance(adjacency, list) or len(adjacency) != event_count
                    or any(not isinstance(r, list) or len(r) != event_count for r in adjacency)):
                raise ValueError(f"Line {line_no}: event_adjacency must be square and match agent_events")
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(float(v)) or float(v) < 0 for r in adjacency for v in r):
                raise ValueError(f"Line {line_no}: event_adjacency must contain finite non-negative numbers")
        for field_name in ("source_id", "campaign_id", "language", "modality"):
            if field_name in row and row[field_name] is not None and not isinstance(row[field_name], str):
                raise ValueError(f"Line {line_no}: {field_name} must be a string or null")
        if "conflict_labels" in row:
            conflict = row["conflict_labels"]
            if (not isinstance(conflict, list) or len(conflict) != 6
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(float(v)) or float(v) not in (-1.0, 0.0, 1.0)
                           for v in conflict)):
                raise ValueError(f"Line {line_no}: conflict_labels must contain 6 values from -1, 0, 1")
        if "pretrained_input_ids" in row:
            pretrained_ids = row["pretrained_input_ids"]
            if (not isinstance(pretrained_ids, list) or not pretrained_ids
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in pretrained_ids)):
                raise ValueError(f"Line {line_no}: pretrained_input_ids must be a non-empty list of non-negative integers")
            fingerprint = row.get("pretrained_tokenizer_fingerprint")
            if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                    or any(char not in "0123456789abcdef" for char in fingerprint.lower())):
                raise ValueError(f"Line {line_no}: pretrained_input_ids require a 64-character SHA-256 tokenizer fingerprint")
        elif "pretrained_tokenizer_fingerprint" in row:
            raise ValueError(f"Line {line_no}: pretrained_tokenizer_fingerprint requires pretrained_input_ids")
        if "agent_edge_index" in row:
            edges = row["agent_edge_index"]
            event_count = len(row.get("agent_events", [])) or len(row.get("agent_event_records", []))
            if not isinstance(edges, list):
                raise ValueError(f"Line {line_no}: agent_edge_index must be a list")
            for edge in edges:
                if (not isinstance(edge, list) or len(edge) != 2
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in edge)
                        or any(v < 0 or v >= event_count for v in edge)):
                    raise ValueError(f"Line {line_no}: each agent edge must be [source, target] within agent_events")
            edge_types = row.get("agent_edge_types")
            if (not isinstance(edge_types, list) or len(edge_types) != len(edges)
                    or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 16 for v in edge_types)):
                raise ValueError(f"Line {line_no}: agent_edge_types must contain one relation ID in [0, 15] per edge")
        elif "agent_edge_types" in row:
            raise ValueError(f"Line {line_no}: agent_edge_types requires agent_edge_index")
        if "agent_timestamps" in row:
            timestamps = row["agent_timestamps"]
            event_count = len(row.get("agent_events", [])) or len(row.get("agent_event_records", []))
            if (not isinstance(timestamps, list) or len(timestamps) != event_count
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
                           for v in timestamps)):
                raise ValueError(f"Line {line_no}: agent_timestamps must contain one finite number per event")
        if "agent_timestamp_mask" in row:
            timestamp_mask = row["agent_timestamp_mask"]
            event_count = len(row.get("agent_events", [])) or len(row.get("agent_event_records", []))
            if (not isinstance(timestamp_mask, list) or len(timestamp_mask) != event_count
                    or any(not isinstance(value, bool) for value in timestamp_mask)):
                raise ValueError(f"Line {line_no}: agent_timestamp_mask must contain one boolean per event")
            if "agent_timestamps" not in row:
                raise ValueError(f"Line {line_no}: agent_timestamp_mask requires agent_timestamps")
        if "conflict_labels" in row:
            values = row["conflict_labels"]
            if (not isinstance(values, list) or len(values) != 6
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(float(v)) or float(v) not in (-1.0, 0.0, 1.0)
                           for v in values)):
                raise ValueError(f"Line {line_no}: conflict_labels must contain six values in {-1, 0, 1}")
        if "modality_features" in row:
            features = row["modality_features"]
            if not isinstance(features, list):
                raise ValueError(f"Line {line_no}: modality_features must be a list")
            if len(features) > self.max_modality_tokens:
                raise ValueError(
                    f"Line {line_no}: modality_features exceeds max_modality_tokens={self.max_modality_tokens}"
                )
            for feature in features:
                if (not isinstance(feature, list) or len(feature) != self.modality_feature_dim
                        or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(float(v)) for v in feature)):
                    raise ValueError(
                        f"Line {line_no}: each modality vector must contain {self.modality_feature_dim} finite numbers"
                    )
        if "ood_label" in row:
            value = row["ood_label"]
            if isinstance(value, bool) or value not in (0, 1):
                raise ValueError(f"Line {line_no}: ood_label must be 0 or 1")
        if "severity_label" in row:
            value = row["severity_label"]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < self.severity_classes:
                raise ValueError(
                    f"Line {line_no}: severity_label must be an integer in [0, {self.severity_classes - 1}]"
                )
        if "provenance_events" in row:
            if row.get("provenance_schema_version") != PROVENANCE_SCHEMA_VERSION:
                raise ValueError(
                    f"Line {line_no}: provenance_schema_version must equal {PROVENANCE_SCHEMA_VERSION}"
                )
            if not isinstance(row["provenance_events"], list):
                raise ValueError(f"Line {line_no}: provenance_events must be a list")
            try:
                encode_provenance_events(row["provenance_events"], max_nodes=self.max_provenance_nodes)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Line {line_no}: invalid provenance graph: {exc}") from exc
        elif "provenance_schema_version" in row:
            raise ValueError(f"Line {line_no}: provenance_schema_version requires provenance_events")
        return row

    @property
    def index_bytes(self) -> int:
        return len(self.offsets) * self.offsets.itemsize + len(self.lengths) * self.lengths.itemsize

    def _ensure_handle(self) -> None:
        pid = os.getpid()
        if self._handle is not None and self._handle_pid == pid:
            return
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
        handle = open(self.path, "rb")
        current = os.fstat(handle.fileno())
        signature = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
        if signature != self._signature:
            handle.close()
            raise RuntimeError("dataset file changed after validation/indexing; rebuild the dataset index")
        self._handle = handle
        self._handle_pid = pid

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self.offsets)
        if idx < 0 or idx >= len(self.offsets):
            raise IndexError(idx)
        self._ensure_handle()
        self._handle.seek(self.offsets[idx])
        line = self._handle.read(self.lengths[idx])
        if len(line) != self.lengths[idx]:
            raise RuntimeError("dataset line became truncated after indexing")
        row = json.loads(line.decode("utf-8"))
        ids = row["input_ids"]
        if self.max_tokens is not None:
            ids = ids[:self.max_tokens]
        if not ids:
            raise RuntimeError("indexed dataset row became empty after truncation")
        sample = (torch.tensor(ids, dtype=torch.long), torch.tensor(row["labels"], dtype=torch.float32))
        if not self.has_advanced_fields:
            return sample
        model_agent_events = row.get("agent_events", [])
        derived_edge_index = []
        derived_edge_types = []
        derived_timestamps = None
        timestamp_presence = None
        if self.architecture_version >= 4 and row.get("agent_event_records") is not None:
            from .agent_features import encode_directed_agent_events
            vectors, edges, relation_ids, inferred_times, timestamp_present = encode_directed_agent_events(
                row["agent_event_records"]
            )
            if not model_agent_events:
                model_agent_events = vectors
            elif len(model_agent_events) != len(vectors):
                raise ValueError("agent_events and agent_event_records must have the same event count")
            derived_edge_index = edges
            derived_edge_types = relation_ids
            derived_timestamps = inferred_times
            timestamp_presence = timestamp_present
        extras = {
            "agent_events": model_agent_events,
            "event_adjacency": row.get("event_adjacency"),
            "modality_features": row.get("modality_features", []),
            "ood_label": row.get("ood_label"),
            "severity_label": row.get("severity_label"),
            "provenance_events": row.get("provenance_events"),
            "provenance_schema_version": row.get("provenance_schema_version"),
            "agent_edge_index": row.get("agent_edge_index", derived_edge_index),
            "agent_edge_types": row.get("agent_edge_types", derived_edge_types),
            "agent_timestamps": row.get("agent_timestamps", derived_timestamps),
            "agent_timestamp_mask": row.get("agent_timestamp_mask", timestamp_presence),
            "conflict_labels": row.get("conflict_labels"),
            "source_id": row.get("source_id"),
            "campaign_id": row.get("campaign_id"),
            "language": row.get("language"),
            "modality": row.get("modality"),
            "pretrained_input_ids": row.get("pretrained_input_ids"),
        }
        if self.architecture_version >= 4 and timestamp_presence is not None:
            extras["agent_timestamps_inferred"] = not all(timestamp_presence)
        self._augment_extras(row, extras)
        return sample + (extras,)

    def _augment_extras(self, row, extras) -> None:
        """Extension point for architecture-specific row fields (v5 adds media references and labels)."""
        return None

    def __len__(self):
        return len(self.offsets)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = None
        return state

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass


def collate_batch(rows, agent_event_dim: int = 20, modality_feature_dim: int = 256,
                  provenance_node_dim: int = 26, max_provenance_nodes: int = 256,
                  pretrained_backbone_pad_token_id: int = 1):
    if not rows:
        raise ValueError("Cannot collate an empty batch")
    max_len = max(len(x[0]) for x in rows)
    if max_len <= 0:
        raise ValueError("Cannot collate empty token sequences")
    ids, masks, labels = [], [], []
    for row in rows:
        token_ids, target = row[0], row[1]
        pad = max_len - len(token_ids)
        ids.append(torch.nn.functional.pad(token_ids, (0, pad), value=0))
        masks.append(torch.cat([torch.ones(len(token_ids)), torch.zeros(pad)]))
        labels.append(target)
    batch = {
        "input_ids": torch.stack(ids),
        "attention_mask": torch.stack(masks).long(),
        "labels": torch.stack(labels),
    }
    import hashlib
    identities = []
    for row in rows:
        token_ids, target = row[0], row[1]
        # Identity is content-derived, not label-derived: conflicting annotations
        # for the same exact token sequence must not be treated as independent views.
        payload = token_ids.tolist().__repr__().encode("utf-8")
        identities.append(hashlib.sha256(payload).hexdigest())
    batch["sample_ids"] = identities
    if not any(len(row) > 2 for row in rows):
        return batch

    extras = [row[2] if len(row) > 2 else {} for row in rows]
    event_dim = next((len(v) for e in extras for v in e.get("agent_events", [])), agent_event_dim)
    modality_dim = next((len(v) for e in extras for v in e.get("modality_features", [])), modality_feature_dim)
    max_events = max((len(e.get("agent_events", [])) for e in extras), default=0)
    max_modalities = max((len(e.get("modality_features", [])) for e in extras), default=0)
    batch_size = len(rows)

    events = torch.zeros((batch_size, max_events, event_dim), dtype=torch.float32)
    event_mask = torch.zeros((batch_size, max_events), dtype=torch.bool)
    adjacency = torch.zeros((batch_size, max_events, max_events), dtype=torch.float32)
    modalities = torch.zeros((batch_size, max_modalities, modality_dim), dtype=torch.float32)
    modality_mask = torch.zeros((batch_size, max_modalities), dtype=torch.bool)
    ood_targets = torch.full((batch_size,), -1.0, dtype=torch.float32)
    severity_targets = torch.full((batch_size,), -1, dtype=torch.long)
    conflict_targets = torch.full((batch_size, 6), -1.0, dtype=torch.float32)
    source_ids, campaign_ids = [], []
    languages, modalities_meta = [], []
    max_agent_edges = max((len(e.get("agent_edge_index", [])) for e in extras), default=0)
    agent_edges = torch.zeros((batch_size, max_agent_edges, 2), dtype=torch.long)
    agent_edge_types = torch.zeros((batch_size, max_agent_edges), dtype=torch.long)
    agent_edge_mask = torch.zeros((batch_size, max_agent_edges), dtype=torch.bool)
    timestamps = torch.zeros((batch_size, max_events), dtype=torch.float32)
    timestamp_masks = torch.zeros((batch_size, max_events), dtype=torch.bool)
    timestamp_present = False

    for i, extra in enumerate(extras):
        source_ids.append(extra.get("source_id"))
        campaign_ids.append(extra.get("campaign_id"))
        languages.append(extra.get("language"))
        modalities_meta.append(extra.get("modality"))
        current_events = extra.get("agent_events", [])
        if current_events:
            tensor = torch.tensor(current_events, dtype=torch.float32)
            if tensor.shape[-1] != event_dim:
                raise ValueError("inconsistent agent event feature dimensions in batch")
            count = tensor.shape[0]
            events[i, :count] = tensor
            event_mask[i, :count] = True
            supplied_adjacency = extra.get("event_adjacency")
            if supplied_adjacency is None:
                adjacency[i, :count, :count] = torch.eye(count)
                if count > 1:
                    adjacency[i, torch.arange(count - 1), torch.arange(1, count)] = 1.0
            else:
                adjacency[i, :count, :count] = torch.tensor(supplied_adjacency, dtype=torch.float32)
            edge_pairs = extra.get("agent_edge_index", [])
            edge_relations = extra.get("agent_edge_types", [])
            if edge_pairs:
                edge_count = len(edge_pairs)
                agent_edges[i, :edge_count] = torch.tensor(edge_pairs, dtype=torch.long)
                agent_edge_types[i, :edge_count] = torch.tensor(edge_relations, dtype=torch.long)
                agent_edge_mask[i, :edge_count] = True
            current_times = extra.get("agent_timestamps")
            if current_times is not None:
                timestamps[i, :count] = torch.tensor(current_times, dtype=torch.float32)
                current_presence = extra.get("agent_timestamp_mask")
                if current_presence is None:
                    timestamp_masks[i, :count] = True
                else:
                    timestamp_masks[i, :count] = torch.tensor(current_presence, dtype=torch.bool)
                timestamp_present = True
        current_modalities = extra.get("modality_features", [])
        if current_modalities:
            tensor = torch.tensor(current_modalities, dtype=torch.float32)
            if tensor.shape[-1] != modality_dim:
                raise ValueError("inconsistent modality feature dimensions in batch")
            count = tensor.shape[0]
            modalities[i, :count] = tensor
            modality_mask[i, :count] = True
        if extra.get("ood_label") is not None:
            ood_targets[i] = float(extra["ood_label"])
        if extra.get("severity_label") is not None:
            severity_targets[i] = int(extra["severity_label"])
        if extra.get("conflict_labels") is not None:
            conflict_targets[i] = torch.tensor(extra["conflict_labels"], dtype=torch.float32)

    batch.update({
        "agent_events": events, "event_mask": event_mask,
        "event_adjacency": adjacency,
        "modality_features": modalities, "modality_mask": modality_mask,
        "ood_labels": ood_targets, "severity_labels": severity_targets,
        "conflict_labels": conflict_targets,
        "agent_edge_index": agent_edges, "agent_edge_types": agent_edge_types,
        "agent_edge_mask": agent_edge_mask,
        "source_ids": source_ids, "campaign_ids": campaign_ids,
        "languages": languages, "modalities_meta": modalities_meta,
    })
    if timestamp_present:
        batch["agent_timestamps"] = timestamps
        batch["agent_timestamp_mask"] = timestamp_masks
    pretrained_rows = [extra.get("pretrained_input_ids") for extra in extras]
    if any(row is not None for row in pretrained_rows):
        if any(row is None for row in pretrained_rows):
            raise ValueError("pretrained_input_ids must be supplied for every example in a batch")
        max_pretrained = max(len(row) for row in pretrained_rows)
        pretrained_ids = torch.full((batch_size, max_pretrained), int(pretrained_backbone_pad_token_id), dtype=torch.long)
        pretrained_mask = torch.zeros((batch_size, max_pretrained), dtype=torch.long)
        for i, row in enumerate(pretrained_rows):
            pretrained_ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            pretrained_mask[i, :len(row)] = 1
        batch["pretrained_input_ids"] = pretrained_ids
        batch["pretrained_attention_mask"] = pretrained_mask

    from .provenance import encode_provenance_events
    encoded_graphs = [
        encode_provenance_events(extra.get("provenance_events") or [], max_nodes=max_provenance_nodes)
        if extra.get("provenance_events") is not None else None
        for extra in extras
    ]
    if any(graph is not None for graph in encoded_graphs):
        max_nodes = max(1, max((len(graph["node_features"]) for graph in encoded_graphs if graph), default=0))
        max_edges = max((len(graph["edge_index"]) for graph in encoded_graphs if graph), default=0)
        node_features = torch.zeros((batch_size, max_nodes, provenance_node_dim), dtype=torch.float32)
        node_mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool)
        edge_index = torch.zeros((batch_size, max_edges, 2), dtype=torch.long)
        edge_types = torch.zeros((batch_size, max_edges), dtype=torch.long)
        edge_mask = torch.zeros((batch_size, max_edges), dtype=torch.bool)
        for i, graph in enumerate(encoded_graphs):
            if graph is None or not graph["node_features"]:
                continue
            node_count = len(graph["node_features"])
            features = torch.tensor(graph["node_features"], dtype=torch.float32)
            if features.shape[-1] != provenance_node_dim:
                raise ValueError("provenance feature dimension does not match provenance_node_dim")
            node_features[i, :node_count] = features
            node_mask[i, :node_count] = True
            edge_count = len(graph["edge_index"])
            if edge_count:
                edge_index[i, :edge_count] = torch.tensor(graph["edge_index"], dtype=torch.long)
                edge_types[i, :edge_count] = torch.tensor(graph["edge_types"], dtype=torch.long)
                edge_mask[i, :edge_count] = True
        batch.update({
            "provenance_node_features": node_features,
            "provenance_edge_index": edge_index,
            "provenance_edge_types": edge_types,
            "provenance_node_mask": node_mask,
            "provenance_edge_mask": edge_mask,
        })
    return batch
