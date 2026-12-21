"""Small name->constructor registry so architectures are selected by configuration, not code edits."""
from __future__ import annotations

from typing import Callable

from . import masks
from .feed_forward import FFN_KINDS, FeedForward
from .normalization import NORM_KINDS, make_norm

_REGISTRY: dict[str, dict[str, Callable]] = {"norm": {}, "ffn": {}, "attention_pattern": {}}


def register(kind: str, name: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        if kind not in _REGISTRY:
            raise KeyError(f"unknown registry kind {kind!r}")
        if name in _REGISTRY[kind]:
            raise KeyError(f"{kind}:{name} already registered")
        _REGISTRY[kind][name] = fn
        return fn
    return decorator


def get(kind: str, name: str) -> Callable:
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"{kind}:{name} is not registered; available: {available(kind)}") from None


def available(kind: str) -> list[str]:
    return sorted(_REGISTRY[kind])


for _n in NORM_KINDS:
    register("norm", _n)(lambda dim, eps=1e-6, _k=_n: make_norm(_k, dim, eps))
for _f in FFN_KINDS:
    register("ffn", _f)(lambda d_model, expansion=4.0, **kw: FeedForward(d_model, expansion, **kw))
for _p in masks.PATTERNS:
    register("attention_pattern", _p)(lambda *a, _pattern=_p, **kw: masks.build_pattern_mask(_pattern, *a, **kw))
