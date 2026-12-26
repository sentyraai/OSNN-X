"""Train / validation / test separation shared by the trainers and calibration tools.

Checkpoints keep group ids as SHA-256 fingerprints, so a later calibration or evaluation run can show that its rows were
never trained on without the raw ids leaving the training machine.
"""
from __future__ import annotations

import hashlib
import sys

GROUP_FIELDS = ("source_id", "campaign_id")


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_fingerprints(dataset, field: str) -> list[str]:
    values = getattr(dataset, "group_ids_by_field", {}).get(field, set())
    return sorted(hashlib.sha256(str(value).encode("utf-8")).hexdigest() for value in values)


def assert_group_separation(left, right, left_name: str = "training", right_name: str = "validation") -> None:
    """Raise when two datasets share a source, a campaign (the template of generated rows) or an identical input."""
    for field in GROUP_FIELDS:
        overlap = (getattr(left, "group_ids_by_field", {}).get(field, set())
                   & getattr(right, "group_ids_by_field", {}).get(field, set()))
        if overlap:
            raise ValueError(f"data leakage: {len(overlap)} {field} value(s) occur in {left_name} and {right_name}")
    repeated = getattr(left, "content_digests", set()) & getattr(right, "content_digests", set())
    if repeated:
        raise ValueError(f"data leakage: {len(repeated)} example(s) are identical in {left_name} and {right_name}")


def warn_if_ungrouped(dataset, name: str) -> None:
    missing = [f for f in GROUP_FIELDS if not getattr(dataset, "group_ids_by_field", {}).get(f)]
    if missing:
        print(f"warning: {name} has no {' / '.join(missing)}; only identical rows can be checked for leakage",
              file=sys.stderr)


def assert_unseen_by_checkpoint(dataset, metadata: dict, name: str) -> None:
    for field in GROUP_FIELDS:
        if set(metadata.get(f"train_{field}s", ())) & set(group_fingerprints(dataset, field)):
            raise ValueError(f"data leakage: {name} reuses {field} values the checkpoint was trained on")
