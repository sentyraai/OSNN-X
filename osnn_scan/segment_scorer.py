"""Scanner backend for the segment head: a local multilingual encoder scores overlapping windows; the highest window wins.

Requires ``requirements-backbone.txt``. The encoder is loaded from a local directory only (safetensors, no remote code)."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from osnn.segment_head import load_head

# window counts special tokens' content (prefix + text); "query: " is the input convention of the e5 encoder family.
WINDOWING = {"window": 124, "stride": 92, "prefix": "query: ", "max_windows": 64}
LABEL = "injection"


def window_starts(length: int, budget: int, stride: int, max_windows: int) -> tuple[list[int], bool]:
    """Start offsets covering the whole sequence. Over ``max_windows`` the kept ones are spread from head to tail (never a
    prefix-only cut) and the result is flagged as truncated."""
    if budget <= 0 or stride <= 0 or stride > budget or max_windows <= 0:
        raise ValueError("need budget > 0, 0 < stride <= budget and max_windows > 0")
    starts = [0]
    while starts[-1] + budget < length:
        starts.append(starts[-1] + stride)
    if len(starts) <= max_windows:
        return starts, False
    if max_windows == 1:
        return [starts[-1]], True
    keep = dict.fromkeys(round(k * (len(starts) - 1) / (max_windows - 1)) for k in range(max_windows))
    return [starts[i] for i in keep], True


class WindowEncoder:
    """Text -> one L2-normalised, mean-pooled encoder vector per window."""

    def __init__(self, encoder_dir: str, device: str = "cpu", precision: str = "auto", windowing: dict | None = None,
                 batch_windows: int = 32):
        try:
            from tokenizers import Tokenizer
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("install requirements-backbone.txt to use the segment detector") from exc
        if precision not in ("auto", "fp32", "bf16"):
            raise ValueError("precision must be auto, fp32 or bf16")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.bf16 = precision == "bf16" or (precision == "auto" and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.windowing = dict(windowing or WINDOWING)
        self.batch_windows = int(batch_windows)
        serialised = Path(encoder_dir) / "tokenizer.json"
        if not serialised.is_file():
            raise ValueError(f"{encoder_dir} has no tokenizer.json (a fast tokenizer is required)")
        # Encode from the serialised pipeline itself: transformers wrapper classes rebuild it differently across versions
        # (XLM-R loses the trailing-space piece), which would shift features away from the ones the head was trained on.
        self.tokenizer = Tokenizer.from_file(str(serialised))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.model = AutoModel.from_pretrained(encoder_dir, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True).to(self.device).eval()
        self.hidden_size = int(self.model.config.hidden_size)
        special = AutoTokenizer.from_pretrained(encoder_dir, local_files_only=True)
        self.cls_id, self.sep_id = special.cls_token_id, special.sep_token_id
        self.pad_id = special.pad_token_id
        if None in (self.cls_id, self.sep_id, self.pad_id):
            raise ValueError("encoder tokenizer needs cls, sep and pad tokens")
        self.prefix = self._ids(self.windowing["prefix"])

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def windows(self, text: str) -> tuple[list[list[int]], bool]:
        body = self._ids(text)
        budget = self.windowing["window"] - len(self.prefix)
        starts, truncated = window_starts(len(body), budget, self.windowing["stride"], self.windowing["max_windows"])
        return [[self.cls_id, *self.prefix, *body[s:s + budget], self.sep_id] for s in starts], truncated

    def vectors(self, windows: list[list[int]]) -> torch.Tensor:
        """[n_windows, hidden]. Windows are batched by length so padding stays small."""
        out = torch.empty(len(windows), self.hidden_size)
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()
        with torch.inference_mode(), amp:
            for start in range(0, len(order), self.batch_windows):
                rows = order[start:start + self.batch_windows]
                length = max(len(windows[i]) for i in rows)
                ids = torch.full((len(rows), length), self.pad_id, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for r, i in enumerate(rows):
                    ids[r, :len(windows[i])] = torch.tensor(windows[i])
                    mask[r, :len(windows[i])] = 1
                ids, mask = ids.to(self.device), mask.to(self.device)
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
                pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                out[rows] = torch.nn.functional.normalize(pooled, dim=-1).cpu()
        return out


class SegmentScorer:
    """Same contract as ``OSNNScorer``: ``score_many(texts) -> [(probabilities, truncated)]`` with flag / review thresholds
    calibrated on validation data (stored in the head checkpoint)."""

    calibrated = True
    config = None

    def __init__(self, checkpoint: str, encoder_dir: str, device: str = "cpu", precision: str = "auto"):
        head, bundle = load_head(checkpoint)
        self.encoder = WindowEncoder(encoder_dir, device, precision, bundle["windowing"])
        if self.encoder.hidden_size != head.hidden_size:
            raise ValueError(f"encoder hidden size {self.encoder.hidden_size} does not match the head ({head.hidden_size})")
        self.head = head
        self.flag_thresholds = {LABEL: float(bundle["thresholds"]["flag"])}
        self.review_thresholds = {LABEL: float(bundle["thresholds"]["review"])}
        self.metadata = bundle.get("metadata", {})

    def score_many(self, texts: List[str]) -> List[Tuple[Dict[str, float], bool]]:
        if not texts:
            return []
        per_doc = [self.encoder.windows(t) for t in texts]
        with torch.inference_mode():
            logits = self.head.window_logits(self.encoder.vectors([w for windows, _ in per_doc for w in windows]))
        out, i = [], 0
        for windows, truncated in per_doc:
            out.append(({LABEL: float(torch.sigmoid(logits[i:i + len(windows)].max()))}, truncated))
            i += len(windows)
        return out

    def score(self, text: str) -> Tuple[Dict[str, float], bool]:
        return self.score_many([text])[0]
