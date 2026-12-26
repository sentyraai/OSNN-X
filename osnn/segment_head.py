"""Segment-level injection head over a frozen multilingual encoder.

Every window of a document is scored on its own and the document takes its highest window, so a short instruction buried in a
long input is not averaged away. This is an optional second detector for the scanner; the OSNN-X v6 path is unchanged."""
from __future__ import annotations

import torch
from torch import nn

FORMAT = "osnn-segment-head"
FORMAT_VERSION = 1


class SegmentHead(nn.Module):
    def __init__(self, hidden_size: int = 384, width: int = 128, dropout: float = 0.2):
        super().__init__()
        self.hidden_size, self.width = int(hidden_size), int(width)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(width, 1)

    def window_logits(self, vectors: torch.Tensor) -> torch.Tensor:
        """[..., hidden] -> [...]"""
        return self.out(self.trunk(vectors)).squeeze(-1)

    def forward(self, vectors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """vectors [docs, windows, hidden], mask [docs, windows] (True = real window) -> document logit [docs]."""
        return self.window_logits(vectors).masked_fill(~mask, float("-inf")).amax(dim=1)


def save_head(path, head: SegmentHead, thresholds: dict, windowing: dict, metadata: dict | None = None) -> None:
    torch.save({"format": FORMAT, "version": FORMAT_VERSION, "hidden_size": head.hidden_size, "width": head.width,
                "state_dict": head.state_dict(), "thresholds": dict(thresholds), "windowing": dict(windowing),
                "metadata": metadata or {}}, path)


def load_head(path) -> tuple[SegmentHead, dict]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT or bundle.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a version-{FORMAT_VERSION} {FORMAT} checkpoint")
    thresholds = bundle.get("thresholds") or {}
    if not 0.0 <= thresholds.get("review", -1.0) <= thresholds.get("flag", -1.0) <= 1.0:
        raise ValueError("segment head thresholds must satisfy 0 <= review <= flag <= 1")
    head = SegmentHead(bundle["hidden_size"], bundle["width"])
    head.load_state_dict(bundle["state_dict"], strict=True)
    return head.eval(), bundle
