"""Backbone interfaces and immutable tokenizer identity helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class TokenizerIdentity:
    tokenizer_id: str
    tokenizer_revision: str
    vocabulary_fingerprint: str
    special_token_ids: dict[str, int | None]
    padding_side: str
    truncation_side: str
    vocab_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TokenizerIdentity":
        return cls(**value)


def tokenizer_identity(tokenizer, tokenizer_id: str, revision: str) -> TokenizerIdentity:
    if not hasattr(tokenizer, "get_vocab"):
        raise TypeError("tokenizer must expose get_vocab()")
    vocab = tokenizer.get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("tokenizer vocabulary is empty or invalid")
    canonical = json.dumps(sorted((str(token), int(index)) for token, index in vocab.items()),
                           ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    names = ("bos_token_id", "eos_token_id", "unk_token_id", "sep_token_id",
             "pad_token_id", "cls_token_id", "mask_token_id")
    special = {name: getattr(tokenizer, name, None) for name in names}
    return TokenizerIdentity(
        tokenizer_id=str(tokenizer_id), tokenizer_revision=str(revision),
        vocabulary_fingerprint=fingerprint, special_token_ids=special,
        padding_side=str(getattr(tokenizer, "padding_side", "right")),
        truncation_side=str(getattr(tokenizer, "truncation_side", "right")),
        vocab_size=len(vocab),
    )


def verify_tokenizer_identity(expected: dict[str, Any] | TokenizerIdentity,
                              actual: dict[str, Any] | TokenizerIdentity) -> None:
    left = expected.to_dict() if isinstance(expected, TokenizerIdentity) else dict(expected)
    right = actual.to_dict() if isinstance(actual, TokenizerIdentity) else dict(actual)
    differences = [key for key in TokenizerIdentity.__dataclass_fields__ if left.get(key) != right.get(key)]
    if differences:
        raise ValueError("tokenizer/checkpoint identity mismatch: " + ", ".join(differences))
