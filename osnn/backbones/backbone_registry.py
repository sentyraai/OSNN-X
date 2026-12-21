"""Documented multilingual encoder defaults and adapter construction."""
from __future__ import annotations

from .multilingual import MultilingualPretrainedEncoder

RECOMMENDED_MULTILINGUAL_ENCODER = {
    "model_id": "intfloat/multilingual-e5-base",
    "revision": "main",
    "license": "MIT",
    "parameters": 278_000_000,
    "embedding_dimension": 768,
    "languages": "100 languages listed by the model card; low-resource performance may degrade",
    "max_sequence_length": 512,
    "rationale": "A multilingual XLM-R-derived encoder trained with large-scale multilingual contrastive data; suitable as a semantic feature backbone, subject to OSNN-specific fine-tuning and validation.",
    "limitations": "The model card recommends the query: prefix for embedding features and notes truncation around 512 tokens. It is not a security classifier and does not establish injection detection performance.",
}


def build_multilingual_backbone(projection_dim: int, *, model_name_or_path: str = "intfloat/multilingual-e5-base",
                                revision: str = "main", local_files_only: bool = True,
                                fine_tune_mode: str = "frozen", unfreeze_last_n: int = 0):
    return MultilingualPretrainedEncoder(
        model_name_or_path=model_name_or_path, projection_dim=projection_dim,
        revision=revision, local_files_only=local_files_only,
        fine_tune_mode=fine_tune_mode, unfreeze_last_n=unfreeze_last_n,
    )
