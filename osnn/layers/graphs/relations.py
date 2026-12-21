"""Relation vocabularies and their causality classes.

A relation is only treated as causal when the recorded relationship type says so. Sequence order,
temporal proximity and correlation never become causal edges."""
from __future__ import annotations

from ...agent_features import AGENT_RELATIONS
from ...provenance import RELATION_TYPES as PROVENANCE_RELATIONS

CAUSAL, SEQUENTIAL, CORRELATIONAL, STRUCTURAL = 0, 1, 2, 3
CLASS_NAMES = ("causal", "sequential", "correlational", "structural")

_AGENT = {"sequence": SEQUENTIAL, "precedes": SEQUENTIAL, "parent": STRUCTURAL, "other": STRUCTURAL}
_PROVENANCE = {"correlated_with": CORRELATIONAL}


def agent_relation_classes() -> tuple[int, ...]:
    names = sorted(AGENT_RELATIONS, key=AGENT_RELATIONS.get)
    return tuple(_AGENT.get(name, CAUSAL) for name in names)


def provenance_relation_classes() -> tuple[int, ...]:
    return tuple(_PROVENANCE.get(name, CAUSAL) for name in PROVENANCE_RELATIONS)
