"""Shared types, limits and the Scan accumulator used by every extractor."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Dict, List

from security_taxonomy import CORE_LABELS as LABELS, RISK_LABELS

ADVISORY_NOTE = (
    "Advisory only. no_signal is not a safety guarantee and does not authorize any "
    "action; enforce permissions and tool allowlists in application code."
)


@dataclass
class Segment:
    text: str
    kind: str             # text, ocr, transcript, subtitle, metadata, hidden, comment, notes, alt_text, strings
    source: str           # path relative to the scan root; archive members look like "bundle.zip!/dir/a.txt"
    location: str = ""    # "page 3", "slide 2", "frame @00:00:04", ...
    trusted: bool = True  # False for OCR, speech-to-text and raw strings
    raw_image: object | None = None
    raw_audio: object | None = None
    raw_video_frames: object | None = None


@dataclass
class Gap:
    source: str
    reason: str           # something that was not read, so it could not be checked


@dataclass
class Finding:
    rule: str
    severity: str         # low | medium | high
    source: str
    location: str
    detail: str
    label: str = "injection"
    excerpt: str = ""
    family: str = ""


@dataclass
class ModelScore:
    source: str
    location: str
    kind: str
    probs: Dict[str, float]
    review_thresholds: Dict[str, float] = field(default_factory=dict)
    flag_thresholds: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class Limits:
    max_file_bytes: int = 200 * 1024 * 1024
    max_total_bytes: int = 2 * 1024 * 1024 * 1024
    max_files: int = 5000
    max_walk_entries: int = 20000
    max_depth: int = 6
    max_archive_members: int = 2000
    max_archive_bytes: int = 500 * 1024 * 1024
    max_text_chars: int = 2_000_000
    max_total_text_chars: int = 20_000_000
    max_segments: int = 5000
    max_model_segments: int = 512
    max_pdf_pages: int = 100
    ocr_dpi: int = 200
    max_ocr_pixels: int = 40_000_000
    frame_interval_s: float = 2.0
    max_frames: int = 300
    max_audio_seconds: float = 2 * 3600
    max_compression_ratio: float = 100.0

    def __post_init__(self):
        positive_ints = (
            "max_file_bytes", "max_total_bytes", "max_files", "max_walk_entries", "max_depth",
            "max_archive_members", "max_archive_bytes", "max_text_chars", "max_total_text_chars",
            "max_segments", "max_model_segments", "max_pdf_pages", "ocr_dpi", "max_ocr_pixels", "max_frames",
        )
        for field_name in positive_ints:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if (isinstance(self.frame_interval_s, bool) or not isinstance(self.frame_interval_s, (int, float))
                or not math.isfinite(self.frame_interval_s) or self.frame_interval_s <= 0
                or isinstance(self.max_audio_seconds, bool) or not isinstance(self.max_audio_seconds, (int, float))
                or not math.isfinite(self.max_audio_seconds) or self.max_audio_seconds <= 0):
            raise ValueError("media time limits must be finite and positive")
        if (isinstance(self.max_compression_ratio, bool)
                or not isinstance(self.max_compression_ratio, (int, float))
                or not math.isfinite(self.max_compression_ratio) or self.max_compression_ratio <= 1):
            raise ValueError("max_compression_ratio must be finite and greater than 1")


@dataclass
class Options:
    ocr_enabled: bool = True
    ocr_langs: str = "eng"
    asr_enabled: bool = True
    asr_model: str = "base"
    flag_threshold: float = 0.5
    review_threshold: float = 0.3
    scoring_policy_version: str = "deterministic-severity-v1"
    scoring_policy_hash: str = "builtin"
    severity_overrides: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("flag_threshold", "review_threshold"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be a finite number between 0 and 1")
        if self.review_threshold > self.flag_threshold:
            raise ValueError("review_threshold must not exceed flag_threshold")
        if not isinstance(self.scoring_policy_version, str) or not self.scoring_policy_version.strip():
            raise ValueError("scoring_policy_version must be a non-empty string")
        if not isinstance(self.severity_overrides, dict):
            raise ValueError("severity_overrides must be an object mapping rule IDs to severities")
        if any(not isinstance(rule, str) or not rule.strip() or severity not in ("low", "medium", "high")
               for rule, severity in self.severity_overrides.items()):
            raise ValueError("severity_overrides values must be low, medium, or high")


class Scan:
    """Collects what was read, what was found, and what was not read, for one run."""

    def __init__(self, limits: Limits, opts: Options, scorer=None):
        self.limits = limits
        self.opts = opts
        self.scorer = scorer
        self.segments: List[Segment] = []
        self.findings: List[Finding] = []
        self.gaps: List[Gap] = []
        self.model_scores: List[ModelScore] = []
        self.files_scanned = 0
        self.bytes_scanned = 0
        self.total_text_chars = 0
        self.walk_entries = 0
        self.artifacts: List[dict] = []

    def can_accept(self, name: str, size: int, record_gap: bool = True) -> bool:
        """Check global artifact, per-file and expanded-byte budgets before processing."""
        reason = None
        if size < 0:
            reason = "invalid negative input size; not read"
        elif size > self.limits.max_file_bytes:
            reason = "file too large; not read"
        elif self.files_scanned >= self.limits.max_files:
            reason = "global file-count budget reached; not read"
        elif self.bytes_scanned + size > self.limits.max_total_bytes:
            reason = "global input and expanded-byte budget reached; not read"
        if reason and record_gap:
            self.gap(name, reason)
        return reason is None

    def account_extracted_artifact(self, name: str, data: bytes, kind: str) -> bool:
        """Account for a decompressed package part without dispatching it recursively."""
        if not self.can_accept(name, len(data)):
            return False
        self.files_scanned += 1
        self.bytes_scanned += len(data)
        self.artifacts.append({
            "source": name,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "detected_kind": kind,
        })
        return True

    def add_segment(self, text: str, kind: str, source: str, location: str = "",
                    trusted: bool = True) -> None:
        from .signals import analyze_segment  # local import avoids a module cycle

        text = text or ""
        if not text.strip():
            return
        if len(self.segments) >= self.limits.max_segments:
            self.gap(source, "global extracted-segment limit reached; remaining text not analyzed")
            return
        if len(text) > self.limits.max_text_chars:
            self.gap(source, f"{location or 'text'} cut at {self.limits.max_text_chars} characters")
            text = text[: self.limits.max_text_chars]
        remaining = self.limits.max_total_text_chars - self.total_text_chars
        if remaining <= 0:
            self.gap(source, "global extracted-text character budget reached; text not analyzed")
            return
        if len(text) > remaining:
            self.gap(source, f"{location or 'text'} cut at the remaining global text budget")
            text = text[:remaining]
        if not text:
            return
        self.total_text_chars += len(text)
        seg = Segment(text=text, kind=kind, source=source, location=location, trusted=trusted)
        self.segments.append(seg)
        for finding in analyze_segment(seg):
            finding.severity = self.opts.severity_overrides.get(finding.rule, finding.severity)
            self.findings.append(finding)

    def add_raw_media(self, modality: str, tensor, source: str, location: str = "") -> None:
        """Attach bounded decoded media tensors to an evidence segment for v4 inference."""
        if modality not in {"image", "audio", "video"}:
            raise ValueError("raw media modality must be image, audio or video")
        if len(self.segments) >= self.limits.max_segments:
            self.gap(source, "global extracted-segment limit reached; raw media not analyzed")
            return
        placeholder = {"image": "[raw image content supplied to multimodal encoder]",
                       "audio": "[raw audio waveform supplied to multimodal encoder]",
                       "video": "[sampled video frames supplied to multimodal encoder]"}[modality]
        kwargs = {"raw_image": tensor if modality == "image" else None,
                  "raw_audio": tensor if modality == "audio" else None,
                  "raw_video_frames": tensor if modality == "video" else None}
        self.segments.append(Segment(text=placeholder, kind=modality, source=source,
                                     location=location or modality, trusted=False, **kwargs))

    def add_finding(self, rule: str, severity: str, source: str, location: str, detail: str,
                    label: str = "injection", excerpt: str = "", family: str = "") -> None:
        severity = self.opts.severity_overrides.get(rule, severity)
        excerpt = " ".join(excerpt.split())[:160]
        self.findings.append(Finding(rule, severity, source, location, detail, label, excerpt, family))

    def gap(self, source: str, reason: str) -> None:
        self.gaps.append(Gap(source, reason))

    def scan_bytes(self, data: bytes, name: str, depth: int = 0) -> None:
        """Identify one untrusted artifact; account globally before dispatching it."""
        from . import sniff, extract_docs, extract_media, extract_archive

        if depth > self.limits.max_depth:
            self.gap(name, "nested too deeply; not read")
            return
        if not self.can_accept(name, len(data)):
            return
        self.files_scanned += 1
        self.bytes_scanned += len(data)
        try:
            kind = sniff.kind_of(data, name)
            if kind == "zip":
                kind = sniff.refine_zip(data)
            self.artifacts.append({
                "source": name,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "detected_kind": kind,
            })
            expected = sniff.expected_kind(name)
            if expected and expected != kind:
                self.add_finding(
                    "file_type_mismatch", "medium", name, "file signature",
                    f"extension suggests {expected}, content parser identified {kind}",
                    label="parser_anomaly",
                )
            if kind == "text":
                extract_docs.handle_text(self, data, name, depth)
            elif kind == "email":
                extract_docs.handle_email(self, data, name, depth)
            elif kind == "pdf":
                extract_docs.handle_pdf(self, data, name, depth)
            elif kind in ("docx", "pptx", "xlsx"):
                extract_docs.handle_ooxml(self, data, name, depth, kind)
            elif kind in ("odt", "epub"):
                extract_docs.handle_odf_epub(self, data, name, depth, kind)
            elif kind == "ole":
                extract_docs.handle_legacy_office(self, data, name, depth)
            elif kind == "image":
                extract_media.handle_image(self, data, name, depth)
            elif kind == "media":
                extract_media.handle_media(self, data, name, depth)
            elif kind == "gzip":
                extract_archive.handle_gzip(self, data, name, depth)
            elif kind == "archive":
                extract_archive.handle_zip(self, data, name, depth)
            elif kind == "tar":
                extract_archive.handle_tar(self, data, name, depth)
            else:
                extract_docs.handle_binary(self, data, name, depth)
        except Exception as exc:
            # Untrusted parser input must never turn a failed inspection into a clean verdict.
            self.gap(name, f"inspection failed safely ({type(exc).__name__})")
