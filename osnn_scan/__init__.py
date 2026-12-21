"""osnn_scan: advisory scanner for injected instructions in text, documents, images,
audio, video, archives and folders."""
from .core import LABELS, RISK_LABELS, Limits, Options
from .pipeline import scan_path

__all__ = ["scan_path", "Limits", "Options", "LABELS", "RISK_LABELS"]
