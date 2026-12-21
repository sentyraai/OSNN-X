"""v6 data path = the v5 data path (same JSONL schema) bound to a v6 config through a v5-shaped view, plus optional per-token ``flag_ids`` / ``boundary_hints`` row fields,
a stable ``example_index`` per row (difficulty tracking) and a curriculum / difficulty-aware batch sampler. Rows without the new fields behave exactly like v5 rows."""
from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from dataclasses import fields

import torch

from ..v5.config import OSNNV5Options
from ..v5.data import JsonlSecurityDatasetV5, ModalityAwareBatchSampler, V5Collator, model_inputs_v5
from .config import OSNNV6Options

V6_ROW_KEYS = ("flag_ids", "boundary_hints")


class JsonlSecurityDatasetV6(JsonlSecurityDatasetV5):
    def __init__(self, path, cfg, max_tokens: int | None = None, max_media_items: int = 3, **kwargs):
        if cfg.architecture_version != 6:
            raise ValueError("JsonlSecurityDatasetV6 requires an architecture_version=6 config")
        view = copy.copy(cfg)
        view.architecture_version = 5
        shared = {f.name for f in fields(OSNNV5Options)}
        view.v5 = {k: v for k, v in cfg.v6.items() if k in shared}
        super().__init__(path, view, max_tokens, max_media_items, **kwargs)
        self.cfg, self.opts = cfg, OSNNV6Options.from_dict(cfg.v6)

    def _augment_extras(self, row, extras) -> None:
        super()._augment_extras(row, extras)
        for key in V6_ROW_KEYS:
            if key in row:
                extras[key] = row[key]

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if len(item) > 2:
            item[2]["example_index"] = idx if idx >= 0 else idx + len(self)
        return item


class V6Collator(V5Collator):
    def __call__(self, rows):
        batch = super().__call__(rows)
        extras = [r[2] if len(r) > 2 else {} for r in rows]
        B, S = batch["input_ids"].shape
        lengths = [len(r[0]) for r in rows]
        for key in V6_ROW_KEYS:
            if any(key in e for e in extras):
                t = torch.zeros((B, S), dtype=torch.long)
                for i, e in enumerate(extras):
                    if key in e:
                        t[i, :lengths[i]] = torch.tensor(e[key][:lengths[i]], dtype=torch.long)
                batch[key] = t
        if any("example_index" in e for e in extras):
            batch["example_index"] = torch.tensor([e.get("example_index", -1) for e in extras], dtype=torch.long)
        return batch


def model_inputs_v6(batch: dict, device: torch.device) -> dict:
    kwargs = model_inputs_v5(batch, device)
    for key in V6_ROW_KEYS:
        if key in batch:
            kwargs[key] = batch[key].to(device)
    return kwargs


class V6BatchSampler(ModalityAwareBatchSampler):
    """Modality-aware batches over a CURRICULUM subset (easiest ``progress`` fraction by ``difficulty``) with optional difficult-example resampling (``weights``).
    ``progress=1`` and ``weights=None`` reproduces v5."""

    def __init__(self, dataset, batch_size: int, shuffle: bool = True, seed: int = 0, difficulty=None, weights=None):
        super().__init__(dataset, batch_size, shuffle, seed)
        self.difficulty = None if difficulty is None else list(difficulty)
        self.weights = None if weights is None else list(weights)
        self.progress = 1.0
        if self.difficulty is not None and len(self.difficulty) != len(self.signatures):
            raise ValueError("difficulty must have one score per dataset row")

    def set_progress(self, progress: float) -> None:
        self.progress = min(1.0, max(0.0, float(progress)))

    def set_weights(self, weights) -> None:
        if weights is not None and len(weights) != len(self.signatures):
            raise ValueError("weights must have one value per dataset row")
        self.weights = None if weights is None else list(weights)

    def _selected(self, rng: random.Random) -> list[int]:
        pool = list(range(len(self.signatures)))
        if self.difficulty is not None and self.progress < 1.0:
            pool = sorted(pool, key=lambda i: (self.difficulty[i], i))[:max(self.batch_size, int(math.ceil(self.progress * len(pool))))]
        if self.weights is not None:
            pool = rng.choices(pool, weights=[max(self.weights[i], 1e-6) for i in pool], k=len(pool))     # with replacement: hard rows may repeat
        return pool

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups = defaultdict(list)
        for index in self._selected(rng):
            groups[self.signatures[index]].append(index)
        batches, leftovers = [], []
        for sig in sorted(groups):
            members = groups[sig]
            if self.shuffle:
                rng.shuffle(members)
            full = len(members) - len(members) % self.batch_size
            batches += [members[i:i + self.batch_size] for i in range(0, full, self.batch_size)]
            leftovers += members[full:]
        leftovers.sort(key=lambda i: self.signatures[i])
        batches += [leftovers[i:i + self.batch_size] for i in range(0, len(leftovers), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __len__(self) -> int:
        return len(self._batches())
