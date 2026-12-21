"""Deterministic featureization for agent/tool/MCP execution traces.

Raw event text should remain separately tokenized. This module encodes provenance,
capability and action metadata; it does not execute tools or interpret untrusted text.
"""
from __future__ import annotations

import math
from typing import Iterable

EVENT_TYPES = (
    "user_message", "assistant_message", "retrieval_read", "tool_call", "tool_result",
    "memory_read", "memory_write", "mcp_call", "skill_load", "handoff",
    "file_read", "file_write", "network_request", "privilege_change", "unknown",
)
NUMERIC_FEATURES = (
    "source_trust", "external_untrusted", "side_effect", "sensitive_data",
    "policy_or_permission_change",
)
AGENT_EVENT_FEATURES = EVENT_TYPES + NUMERIC_FEATURES
AGENT_EVENT_DIM = len(AGENT_EVENT_FEATURES)


def encode_agent_events(events: Iterable[dict]) -> tuple[list[list[float]], list[list[float]]]:
    """Return fixed 20D event vectors and a causal/temporal adjacency matrix.

    Numeric values are clipped to [0, 1], except source_trust which is clipped
    to [-1, 1]. Sequence edges are always retained; parent_event_id and
    caused_by_event_id add explicit graph edges.
    """
    rows = list(events)
    if not rows:
        return [], []
    ids = {}
    for index, event in enumerate(rows):
        if not isinstance(event, dict):
            raise ValueError(f"event {index} must be an object")
        event_id = event.get("event_id")
        if event_id is not None:
            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"event {index}: event_id must be a non-empty string")
            if event_id in ids:
                raise ValueError(f"duplicate event_id: {event_id}")
            ids[event_id] = index

    vectors = []
    for index, event in enumerate(rows):
        kind = str(event.get("event_type", "unknown")).lower()
        if kind not in EVENT_TYPES:
            kind = "unknown"
        vector = [0.0] * AGENT_EVENT_DIM
        vector[EVENT_TYPES.index(kind)] = 1.0
        for offset, key in enumerate(NUMERIC_FEATURES, start=len(EVENT_TYPES)):
            raw = event.get(key, 0.0)
            if isinstance(raw, bool):
                value = float(raw)
            elif isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                value = float(raw)
            else:
                raise ValueError(f"event {index}: {key} must be finite numeric or boolean")
            lower = -1.0 if key == "source_trust" else 0.0
            vector[offset] = min(1.0, max(lower, value))
        vectors.append(vector)

    adjacency = [[0.0 for _ in rows] for _ in rows]
    for index in range(len(rows)):
        adjacency[index][index] = 1.0
        if index > 0:
            adjacency[index][index - 1] = 1.0
            adjacency[index - 1][index] = 1.0
    for index, event in enumerate(rows):
        for key in ("parent_event_id", "caused_by_event_id"):
            reference = event.get(key)
            if reference is None:
                continue
            if reference not in ids:
                raise ValueError(f"event {index}: {key} refers to an unknown event_id")
            other = ids[reference]
            adjacency[index][other] = 1.0
            adjacency[other][index] = 1.0
    return vectors, adjacency


AGENT_RELATIONS = {
    "sequence": 0, "parent": 1, "caused_by": 2, "precedes": 3,
    "triggers": 4, "produces": 5, "reads": 6, "writes": 7,
    "calls": 8, "returns": 9, "handoff": 10, "influences": 11,
    "trust_flow": 12, "data_flow": 13, "permission_change": 14, "other": 15,
}


def encode_directed_agent_events(events: Iterable[dict]):
    """Encode event vectors plus directed (source, target, relation) edges.

    Sequence is source->next. A parent or caused_by reference is source->current,
    preserving the causal direction rather than symmetrizing the graph. Optional
    explicit `relations` are honored only when both endpoints are present.
    Missing timestamps fall back to stable event ordinals and are marked in the
    returned timestamp-presence list so callers can audit this approximation.
    """
    rows = list(events)
    vectors, _legacy_adjacency = encode_agent_events(rows)
    ids = {event.get("event_id"): index for index, event in enumerate(rows)
           if isinstance(event, dict) and event.get("event_id") is not None}
    edges, relations = [], []
    def add(source: int, target: int, relation: str):
        if source == target:
            return
        relation_name = str(relation).lower()
        rel_id = AGENT_RELATIONS.get(relation_name, AGENT_RELATIONS["other"])
        # Keep one typed edge per ordered pair. Explicit provenance semantics
        # supersede a generic adjacent-sequence edge for the same endpoints.
        if [source, target] in edges:
            position = edges.index([source, target])
            if relation_name != "sequence":
                relations[position] = rel_id
            return
        edges.append([source, target])
        relations.append(rel_id)
    for index, event in enumerate(rows):
        if index > 0:
            add(index - 1, index, "sequence")
        for key, relation in (("parent_event_id", "parent"), ("caused_by_event_id", "caused_by")):
            reference = event.get(key)
            if reference is not None:
                if reference not in ids:
                    raise ValueError(f"event {index}: {key} refers to an unknown event_id")
                add(ids[reference], index, relation)
        explicit = event.get("relations", [])
        if explicit is not None:
            if not isinstance(explicit, list):
                raise ValueError(f"event {index}: relations must be a list")
            for relation in explicit:
                if not isinstance(relation, dict):
                    raise ValueError(f"event {index}: relation entries must be objects")
                source_id, target_id = relation.get("source_event_id"), relation.get("target_event_id")
                if source_id not in ids or target_id not in ids:
                    raise ValueError(f"event {index}: explicit relation has unknown endpoint")
                add(ids[source_id], ids[target_id], relation.get("relation_type", "other"))
    timestamps, timestamp_present = [], []
    previous = 0.0
    for index, event in enumerate(rows):
        value = event.get("timestamp", event.get("event_time"))
        present = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
        timestamp = float(value) if present else float(index)
        if timestamp < previous and index:
            # Non-monotonic wall-clock timestamps remain valid; the temporal encoder
            # can represent signed relative deltas. `previous` is for fallback only.
            pass
        timestamps.append(timestamp)
        timestamp_present.append(bool(present))
        previous = timestamp
    return vectors, edges, relations, timestamps, timestamp_present
