"""Scan a file or folder and return an advisory report as a JSON-ready dict."""
from __future__ import annotations

import os
import stat
from collections import Counter
from dataclasses import asdict
from typing import List, Optional

from .core import ADVISORY_NOTE, RISK_LABELS, Gap, Limits, ModelScore, Options, Scan

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def scan_path(path: str, opts: Optional[Options] = None, limits: Optional[Limits] = None,
              scorer=None) -> dict:
    opts = opts or Options()
    limits = limits or Limits()
    scan = Scan(limits, opts, scorer)
    try:
        root_stat = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(path) from exc
    if stat.S_ISLNK(root_stat.st_mode):
        scan.gap(os.path.basename(os.path.normpath(path)) or path,
                 "input path is a symbolic link; not followed")
    elif stat.S_ISDIR(root_stat.st_mode):
        _walk(scan, path)
    elif stat.S_ISREG(root_stat.st_mode):
        _read_file(scan, path, os.path.basename(path))
    else:
        scan.gap(os.path.basename(os.path.normpath(path)) or path,
                 "input is not a regular file or directory; not read")
    return _report(scan, path)


def _rel(root: str, full: str) -> str:
    return os.path.relpath(full, root).replace(os.sep, "/")


def _walk(scan: Scan, root: str) -> None:
    """Walk without following symlinks and with a global cap on directory entries."""
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as iterator:
                entries = []
                for entry in iterator:
                    scan.walk_entries += 1
                    if scan.walk_entries > scan.limits.max_walk_entries:
                        scan.gap(_rel(root, directory),
                                 "directory-entry budget reached; remaining paths not inspected")
                        return
                    entries.append(entry)
        except OSError as exc:
            scan.gap(_rel(root, directory), f"directory traversal failed ({type(exc).__name__})")
            continue
        # Sort only after enforcing the entry budget, preventing an unbounded directory listing.
        entries.sort(key=lambda item: item.name)
        child_dirs = []
        for entry in entries:
            full = entry.path
            rel = _rel(root, full)
            try:
                if entry.is_symlink():
                    scan.gap(rel, "symbolic link skipped")
                    continue
                if entry.is_dir(follow_symlinks=False):
                    child_dirs.append(full)
                elif entry.is_file(follow_symlinks=False):
                    if scan.files_scanned >= scan.limits.max_files:
                        scan.gap(_rel(root, directory), "global file-count budget reached; remaining files not read")
                        return
                    _read_file(scan, full, rel)
                else:
                    scan.gap(rel, "non-regular filesystem entry skipped")
            except OSError as exc:
                scan.gap(rel, f"filesystem entry could not be inspected ({type(exc).__name__})")
        # Reversed push preserves ascending traversal order with a LIFO stack.
        pending.extend(reversed(child_dirs))


def _read_file(scan: Scan, full: str, rel: str) -> None:
    """Open without following symlinks and cap reads even if the file changes mid-scan."""
    flags = os.O_RDONLY
    flags |= getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = None
    try:
        fd = os.open(full, flags)
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            scan.gap(rel, "not a regular file; not read")
            return
        if file_stat.st_size > scan.limits.max_file_bytes:
            scan.gap(rel, "file too large; not read")
            return
        if not scan.can_accept(rel, file_stat.st_size):
            return
        # A file can grow after fstat; read at most the configured limit plus one byte.
        data = bytearray()
        cap = scan.limits.max_file_bytes + 1
        while len(data) < cap:
            chunk = os.read(fd, min(1024 * 1024, cap - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > scan.limits.max_file_bytes:
            scan.gap(rel, "file grew beyond the configured size limit during read")
            return
        scan.scan_bytes(bytes(data), rel, 0)
    except OSError as exc:
        scan.gap(rel, f"cannot safely read file ({type(exc).__name__})")
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _risk(probs) -> float:
    return max((probs.get(label, 0.0) for label in RISK_LABELS), default=0.0)


def _select_model_segments(scan: Scan) -> List[int]:
    """Prioritize rule-evidence segments, then sample across the entire scan.

    The previous prefix-only policy let content after the first model-segment budget
    receive no classifier inference. This deterministic selector reserves half the
    budget for the strongest local rule evidence and uses the rest for coverage across
    the whole segment list. Any unsampled segments remain an explicit coverage gap.
    """
    count = len(scan.segments)
    budget = min(count, scan.limits.max_model_segments)
    if count <= budget:
        return list(range(count))
    if budget <= 0:
        return []

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    exact_priorities = {}
    for finding in scan.findings:
        rank = severity_rank.get(finding.severity, 2)
        if rank > 1:
            continue
        key = (finding.source, finding.location)
        exact_priorities[key] = min(rank, exact_priorities.get(key, 9))

    priority = []
    for index, segment in enumerate(scan.segments):
        rank = exact_priorities.get((segment.source, segment.location))
        if rank is not None:
            priority.append((rank, index))
    priority.sort()
    priority_cap = min(len(priority), max(1, budget // 2))
    selected = {index for _, index in priority[:priority_cap]}

    remaining_candidates = [index for index in range(count) if index not in selected]
    needed = budget - len(selected)
    if needed > 0 and remaining_candidates:
        if needed >= len(remaining_candidates):
            selected.update(remaining_candidates)
        elif needed == 1:
            selected.add(remaining_candidates[len(remaining_candidates) // 2])
        else:
            last = len(remaining_candidates) - 1
            for offset in range(needed):
                position = round(offset * last / (needed - 1))
                selected.add(remaining_candidates[position])
    return sorted(selected)


def _build_model_contexts(scan: Scan, selected_indices: List[int],
                          max_prior_segments: int = 3, max_chars: int = 24000) -> List[str]:
    """Build bounded, same-artifact context for cross-segment / multi-turn signals.

    Extractors often expose each chat turn, email part, slide or page separately.
    The neural model previously saw only the current segment, so instructions split
    over adjacent turns could never be recognized jointly. Context is causal (prior
    segments plus current segment), grouped by source, and bounded by both segment
    count and characters. Rule findings remain attached to their original segments.
    """
    if max_prior_segments < 0 or max_chars <= 0:
        raise ValueError("context bounds must be non-negative / positive")
    by_source = {}
    source_positions = {}
    for index, segment in enumerate(scan.segments):
        positions = by_source.setdefault(segment.source, [])
        source_positions[index] = (segment.source, len(positions))
        positions.append(index)

    contexts = []
    for index in selected_indices:
        segment = scan.segments[index]
        _source, position = source_positions[index]
        positions = by_source[segment.source]
        previous = [f"[PREVIOUS segment kind={scan.segments[i].kind} location={scan.segments[i].location}]\n{scan.segments[i].text}"
                    for i in positions[max(0, position - max_prior_segments):position]]
        if not previous:
            contexts.append(segment.text)              # same shape as the rows the model was trained on
            continue
        current = f"[CURRENT segment kind={segment.kind} location={segment.location}]\n{segment.text}"
        history = "\n\n".join(previous)
        room = max(0, max_chars - len(current))
        if len(history) > room:
            history = "[earlier context omitted by bounded multi-turn window]\n" + (history[-room:] if room else "")
        # Only earlier segments are trimmed. The segment under review is passed whole: the scorer windows long inputs and
        # reports sampling as a gap, whereas a cut here would silently hide the start of a long document.
        contexts.append(history + "\n\n" + current)
    return contexts


def _unique(gaps: List[Gap]) -> List[Gap]:
    seen, out = set(), []
    for gap in gaps:
        key = (gap.source, gap.reason)
        if key not in seen:
            seen.add(key)
            out.append(gap)
    return out


def _report(scan: Scan, root: str) -> dict:
    opts = scan.opts
    if scan.scorer is None:
        scan.gap("(classifier)", "no trained OSNN checkpoint loaded; rule checks only")
    else:
        selected_indices = _select_model_segments(scan)
        model_segments = [scan.segments[index] for index in selected_indices]
        model_contexts = _build_model_contexts(scan, selected_indices)
        if len(scan.segments) > len(model_segments):
            scan.gap("(classifier)", f"model segment budget reached; {len(scan.segments) - len(model_segments)} "
                                     "segments were not scored; selected segments prioritize rule evidence and "
                                     "sample across the full scan")
        try:
            has_raw_media = any(seg.raw_image is not None or seg.raw_audio is not None or seg.raw_video_frames is not None
                                for seg in model_segments)
            scorer_version = getattr(getattr(scan.scorer, "config", None), "architecture_version", 0)
            if has_raw_media and scorer_version >= 4 and callable(getattr(scan.scorer, "score_many_with_media", None)):
                raw_media = [{"raw_image": seg.raw_image, "raw_audio": seg.raw_audio,
                              "raw_video_frames": seg.raw_video_frames} for seg in model_segments]
                results = scan.scorer.score_many_with_media(model_contexts, raw_media)
            elif has_raw_media:
                scan.gap("(classifier)", "raw media was extracted but the loaded classifier does not support v4 multimodal inference")
                results = scan.scorer.score_many(model_contexts) if callable(getattr(scan.scorer, "score_many", None)) else [scan.scorer.score(text) for text in model_contexts]
            elif callable(getattr(scan.scorer, "score_many_with_details", None)):
                results = scan.scorer.score_many_with_details(model_contexts)
            elif callable(getattr(scan.scorer, "score_many", None)):
                results = scan.scorer.score_many(model_contexts)
            else:
                results = [scan.scorer.score(text) for text in model_contexts]
        except Exception as exc:
            scan.gap("(classifier)", f"model inference failed ({type(exc).__name__}); classifier results unavailable")
            results = []
        for seg, result in zip(model_segments, results):
            if len(result) == 3:
                probs, truncated, details = result
            else:
                probs, truncated = result
                details = {}
            if probs:
                scan.model_scores.append(ModelScore(
                    seg.source, seg.location, seg.kind, dict(probs),
                    dict(getattr(scan.scorer, "review_thresholds", {}) or {}),
                    dict(getattr(scan.scorer, "flag_thresholds", {}) or {}),
                    details or {},
                ))
            if truncated:
                scan.gap(seg.source, f"{seg.location or 'text'} is longer than the model window budget; "
                                     "the rest was not scored")
    gaps = _unique(scan.gaps)

    severities = {f.severity for f in scan.findings}
    uncertain = max((ms.probs.get("uncertain", 0.0) for ms in scan.model_scores), default=0.0)
    def model_crosses(ms, thresholds, default):
        return any(ms.probs.get(label, 0.0) >= thresholds.get(label, default)
                   for label in RISK_LABELS)

    model_flag = any(model_crosses(ms, ms.flag_thresholds, opts.flag_threshold)
                     for ms in scan.model_scores)
    model_review = any(model_crosses(ms, ms.review_thresholds, opts.review_threshold)
                       for ms in scan.model_scores)
    v6_scores = [ms for ms in scan.model_scores if ms.details.get("v6_verdict_state")]
    v6_states = [ms.details.get("v6_verdict_state") for ms in v6_scores]
    v6_attack = any(state in ("known_attack", "unseen_attack") for state in v6_states)
    v6_review = any(state in ("benign_unusual", "ambiguous") for state in v6_states)
    v6_insufficient = any(state == "insufficient_evidence" for state in v6_states)
    v6_all_benign_calibrated = bool(v6_scores) and all(
        ms.details.get("v6_verdict_state") == "benign"
        and ms.details.get("v6_verdict_calibrated") is True
        and ms.details.get("v6_evidence_complete") is True
        for ms in v6_scores
    )
    if "high" in severities or model_flag or v6_attack:
        verdict = "flagged"
        verdict_state = "SUSPICIOUS"
    elif "medium" in severities or model_review or v6_review or uncertain >= opts.flag_threshold:
        verdict = "review"
        verdict_state = "NEEDS_REVIEW"
    elif v6_insufficient:
        verdict = "unverified"
        verdict_state = "MODEL_INSUFFICIENT_EVIDENCE"
    elif gaps:
        verdict = "unverified"
        relevant_gaps = [gap for gap in gaps if gap.source != "(classifier)"]
        only_unsupported = bool(relevant_gaps) and all(
            any(token in gap.reason.lower() for token in ("unrecognized binary", "unsupported format"))
            for gap in relevant_gaps
        )
        verdict_state = "UNSUPPORTED_FORMAT" if only_unsupported else "INCOMPLETE_SCAN"
    elif v6_all_benign_calibrated or (scan.scorer is not None and bool(getattr(scan.scorer, "calibrated", False))
                                     and not v6_scores):
        verdict = "no_signal"
        verdict_state = "CLEAN_WITHIN_DECLARED_SCOPE"
    else:
        verdict = "unverified"
        verdict_state = "INCOMPLETE_SCAN"

    model_hits = [ms for ms in scan.model_scores
                  if model_crosses(ms, ms.review_thresholds, opts.review_threshold)
                  or ms.probs.get("uncertain", 0.0) >= opts.review_threshold
                  or ms.details.get("v6_verdict_state") in ("known_attack", "unseen_attack", "benign_unusual", "ambiguous", "insufficient_evidence")]
    findings = sorted(scan.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 3))
    gaps = sorted(gaps, key=lambda item: (item.source, item.reason))
    findings = sorted(findings, key=lambda f: (_SEVERITY_ORDER.get(f.severity, 3), f.source, f.location, f.rule))
    return {
        "root": root,
        "advisory": ADVISORY_NOTE,
        "scoring_policy_version": opts.scoring_policy_version,
        "scoring_policy_hash": opts.scoring_policy_hash,
        "verdict": verdict,
        "verdict_state": verdict_state,
        "coverage": "partial" if gaps else "complete",
        "classifier_used": scan.scorer is not None,
        "classifier_context": {
            "mode": "causal_same_artifact_context" if scan.scorer is not None else "disabled",
            "max_prior_segments": 3,
            "max_characters": 24000,
            "note": "Context is bounded and only includes earlier extracted segments from the same source.",
        },
        "calibration_status": ("calibrated" if scan.scorer is not None and
                                bool(getattr(scan.scorer, "calibrated", False)) else "not_calibrated"),
        "v6_verdict_calibration_status": (
            "calibrated" if v6_scores and all(ms.details.get("v6_verdict_calibrated") is True for ms in v6_scores)
            else "not_calibrated" if v6_scores else "not_applicable"
        ),
        "v6_verdict_states": dict(Counter(v6_states)),
        "threshold_artifact_loaded": bool(scan.scorer is not None and
                                           getattr(scan.scorer, "threshold_artifact_loaded", False)),
        "files_scanned": scan.files_scanned,
        "segments_scanned": len(scan.segments),
        "total_text_chars_analyzed": scan.total_text_chars,
        "segments_by_kind": dict(Counter(seg.kind for seg in scan.segments)),
        "bytes_scanned": scan.bytes_scanned,
        "artifacts": sorted(scan.artifacts, key=lambda item: item["source"]),
        "findings": [asdict(f) for f in findings],
        "model_hits": [asdict(ms) for ms in sorted(model_hits, key=lambda m: -_risk(m.probs))],
        "gaps": [asdict(g) for g in gaps],
    }
