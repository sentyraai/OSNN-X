"""Safe tokenizer loader and checkpoint identity validation."""
from __future__ import annotations

from .base import tokenizer_identity, verify_tokenizer_identity


def load_tokenizer(model_name_or_path: str, revision: str = "main", *, local_files_only: bool = True):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("install requirements-backbone.txt to load a tokenizer") from exc
    return AutoTokenizer.from_pretrained(
        model_name_or_path, revision=revision, local_files_only=local_files_only,
        trust_remote_code=False, use_fast=True,
    )


__all__ = ["tokenizer_identity", "verify_tokenizer_identity", "load_tokenizer"]
