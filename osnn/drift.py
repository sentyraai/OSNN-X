"""Lightweight population-stability monitor for deployment score streams.

This is an alerting aid, not a detection classifier and not an online learner.
Reference distributions must be built from an approved, representative baseline.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Mapping


class ScoreDistributionDrift:
    def __init__(self, reference: Mapping[str, Iterable[float]], bins: int = 10,
                 window_size: int = 256, psi_threshold: float = 0.20,
                 smoothing: float = 1e-6):
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if isinstance(psi_threshold, bool) or not isinstance(psi_threshold, (int, float)) or psi_threshold <= 0:
            raise ValueError("psi_threshold must be positive")
        if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)) or smoothing <= 0:
            raise ValueError("smoothing must be positive")
        if not isinstance(reference, Mapping) or not reference:
            raise ValueError("reference must map feature names to non-empty score samples")
        self.bins = bins
        self.window_size = window_size
        self.psi_threshold = float(psi_threshold)
        self.smoothing = float(smoothing)
        self.reference = {}
        for name, samples in reference.items():
            values = self._validate_values(name, samples)
            if not values:
                raise ValueError(f"reference feature {name!r} has no samples")
            self.reference[name] = self._histogram(values)
        self.pending = defaultdict(list)

    def _validate_values(self, name: str, values: Iterable[float]) -> list[float]:
        output = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name}: scores must be numeric")
            value = float(value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}: scores must be finite and within [0, 1]")
            output.append(value)
        return output

    def _histogram(self, values: list[float]) -> list[float]:
        counts = [0] * self.bins
        for value in values:
            index = min(int(value * self.bins), self.bins - 1)
            counts[index] += 1
        total = max(sum(counts), 1)
        return [count / total for count in counts]

    def observe(self, scores: Mapping[str, float]) -> dict:
        if not isinstance(scores, Mapping):
            raise ValueError("scores must be a mapping")
        unknown = set(scores) - set(self.reference)
        if unknown:
            raise ValueError(f"unknown drift feature(s): {', '.join(sorted(unknown))}")
        reports = {}
        for name, raw in scores.items():
            value = self._validate_values(name, [raw])[0]
            window = self.pending[name]
            window.append(value)
            if len(window) < self.window_size:
                continue
            current = self._histogram(window)
            reference = self.reference[name]
            psi = 0.0
            for expected, actual in zip(reference, current):
                expected = max(expected, self.smoothing)
                actual = max(actual, self.smoothing)
                psi += (actual - expected) * math.log(actual / expected)
            reports[name] = {
                "psi": psi,
                "drift_detected": psi >= self.psi_threshold,
                "window_size": len(window),
                "threshold": self.psi_threshold,
            }
            self.pending[name] = []
        return reports
