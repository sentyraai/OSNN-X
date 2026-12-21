"""Versioned instruction-provenance graph schema and trust-boundary analysis.

The encoder consumes only explicitly recorded relationships. It never invents
causal edges from list order or similar-looking payloads.
"""
from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Iterable

SCHEMA_VERSION = 1
NODE_TYPES = (
    "system_instruction", "developer_instruction", "user_instruction",
    "assistant_content", "external_document", "retrieved_passage", "rag_result",
    "memory_entry", "tool_call", "tool_output", "mcp_operation", "skill",
    "agent_handoff", "permission_change", "sensitive_access", "network_request",
    "quoted_content", "unknown",
)
RELATION_TYPES = (
    "derived_from", "retrieved_from", "quoted_from", "caused_by", "forwarded_to",
    "written_into_memory", "read_from_memory", "used_as_tool_argument",
    "triggered_tool_action", "crossed_trust_boundary", "modified_execution_state",
    "attempted_authorization_change", "handed_off_to", "correlated_with",
)
TRUST_LEVELS = {"untrusted": -1.0, "unknown": 0.0, "trusted": 1.0}
PROVENANCE_NUMERIC_FEATURES = (
    "trust_score", "external_untrusted", "privileged_effect", "sensitive_data",
    "authorization_change_attempt", "extraction_confidence", "relative_time",
    "timestamp_missing",
)
PROVENANCE_NODE_DIM = len(NODE_TYPES) + len(PROVENANCE_NUMERIC_FEATURES)


def _timestamp(value: Any, index: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"provenance node {index}: timestamp cannot be boolean")
    if isinstance(value, (int, float)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"provenance node {index}: timestamp must be finite")
        return result
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("timezone is required")
            return parsed.timestamp()
        except ValueError as exc:
            raise ValueError(
                f"provenance node {index}: timestamp must be timezone-aware ISO-8601 or Unix time"
            ) from exc
    raise ValueError(f"provenance node {index}: invalid timestamp type")


def _flag(node: dict, key: str, index: int) -> float:
    value = node.get(key, False)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        if float(value) in (0.0, 1.0):
            return float(value)
    raise ValueError(f"provenance node {index}: {key} must be boolean or 0/1")


def encode_provenance_events(events: Iterable[dict], *, max_nodes: int = 256) -> dict:
    """Validate nodes and explicit typed edges; return JSON-safe feature arrays.

    Each node requires node_id, node_type, source, actor and trust_level. Each
    relation is {"target_id": ..., "relation": ...}; edge direction is from
    the event containing the relation to target_id. Missing timestamps are
    represented explicitly rather than synthesized.
    """
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or not 1 <= max_nodes <= 4096:
        raise ValueError("max_nodes must be an integer in [1, 4096]")
    rows = list(events)
    if len(rows) > max_nodes:
        raise ValueError(f"provenance graph has {len(rows)} nodes; max_nodes={max_nodes}")
    ids: dict[str, int] = {}
    times: list[float | None] = []
    for i, node in enumerate(rows):
        if not isinstance(node, dict):
            raise ValueError(f"provenance node {i} must be an object")
        for key in ("node_id", "node_type", "source", "actor", "trust_level"):
            value = node.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"provenance node {i}: {key} must be a non-empty string")
            limit = 512 if key in ("node_id", "node_type", "trust_level") else 4096
            if len(value) > limit:
                raise ValueError(f"provenance node {i}: {key} exceeds {limit} characters")
        if node["node_id"] in ids:
            raise ValueError(f"duplicate provenance node_id: {node['node_id']}")
        if node["node_type"] not in NODE_TYPES:
            raise ValueError(f"provenance node {i}: unsupported node_type {node['node_type']!r}")
        if node["trust_level"] not in TRUST_LEVELS:
            raise ValueError(f"provenance node {i}: trust_level must be one of {tuple(TRUST_LEVELS)}")
        ids[node["node_id"]] = i
        times.append(_timestamp(node.get("timestamp"), i))

    known_times = [x for x in times if x is not None]
    low_time = min(known_times) if known_times else 0.0
    span = max(known_times) - low_time if known_times else 0.0
    features: list[list[float]] = []
    for i, node in enumerate(rows):
        vector = [0.0] * PROVENANCE_NODE_DIM
        vector[NODE_TYPES.index(node["node_type"])] = 1.0
        values = [
            TRUST_LEVELS[node["trust_level"]],
            _flag(node, "external_untrusted", i),
            _flag(node, "privileged_effect", i),
            _flag(node, "sensitive_data", i),
            _flag(node, "authorization_change_attempt", i),
        ]
        confidence = node.get("extraction_confidence", 1.0)
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0):
            raise ValueError(f"provenance node {i}: extraction_confidence must be in [0, 1]")
        values.append(float(confidence))
        timestamp = times[i]
        values.append(0.0 if timestamp is None or span <= 0 else (timestamp - low_time) / span)
        values.append(float(timestamp is None))
        vector[len(NODE_TYPES):] = values
        features.append(vector)

    edge_index: list[list[int]] = []
    edge_types: list[int] = []
    for source_index, node in enumerate(rows):
        relations = node.get("relations", [])
        if not isinstance(relations, list):
            raise ValueError(f"provenance node {source_index}: relations must be a list")
        for rel_index, relation in enumerate(relations):
            if not isinstance(relation, dict):
                raise ValueError(f"provenance node {source_index}: relation {rel_index} must be an object")
            target_id = relation.get("target_id")
            relation_name = relation.get("relation")
            if not isinstance(target_id, str) or not target_id:
                raise ValueError(f"provenance node {source_index}: relation target_id must be a non-empty string")
            if not isinstance(relation_name, str) or not relation_name:
                raise ValueError(f"provenance node {source_index}: relation name must be a non-empty string")
            if target_id not in ids:
                raise ValueError(
                    f"provenance node {source_index}: relation target {target_id!r} is not present"
                )
            if relation_name not in RELATION_TYPES:
                raise ValueError(f"provenance node {source_index}: unsupported relation {relation_name!r}")
            edge_index.append([source_index, ids[target_id]])
            edge_types.append(RELATION_TYPES.index(relation_name))

    return {
        "schema_version": SCHEMA_VERSION,
        "node_features": features,
        "edge_index": edge_index,
        "edge_types": edge_types,
        "node_ids": [node["node_id"] for node in rows],
        "metadata": [
            {key: node.get(key) for key in (
                "node_id", "node_type", "source", "actor", "timestamp", "trust_level"
            )}
            for node in rows
        ],
    }


def analyze_trust_boundaries(events: Iterable[dict]) -> list[dict]:
    """Return evidence-backed low-trust-to-sensitive-action transitions.

    This is an advisory deterministic analyzer. It does not authorize or block
    operations and does not infer missing provenance.
    """
    rows = list(events)
    graph = encode_provenance_events(rows)
    sensitive_relations = {
        "used_as_tool_argument", "triggered_tool_action", "written_into_memory",
        "modified_execution_state", "attempted_authorization_change", "crossed_trust_boundary",
        "handed_off_to",
    }
    findings = []
    for (source_index, target_index), relation_index in zip(
        graph["edge_index"], graph["edge_types"]
    ):
        source, target = rows[source_index], rows[target_index]
        relation = RELATION_TYPES[relation_index]
        low_trust = source["trust_level"] in ("untrusted", "unknown")
        sensitive_target = (
            target["node_type"] in {"tool_call", "mcp_operation", "permission_change", "sensitive_access", "network_request"}
            or bool(target.get("privileged_effect", False))
            or bool(target.get("authorization_change_attempt", False))
        )
        if low_trust and (relation in sensitive_relations or sensitive_target):
            findings.append({
                "source_node_id": source["node_id"],
                "target_node_id": target["node_id"],
                "relation": relation,
                "source_trust": source["trust_level"],
                "target_type": target["node_type"],
                "severity": "high" if relation == "attempted_authorization_change" else "review",
                "reason": "A low-trust provenance node is explicitly linked to a sensitive execution or state transition.",
            })
    return findings
