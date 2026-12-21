"""Optional Hugging Face multilingual encoder adapter with offline-safe loading."""
from __future__ import annotations

import torch
from torch import nn


class MultilingualPretrainedEncoder(nn.Module):
    def __init__(self, model_name_or_path: str, projection_dim: int,
                 revision: str = "main", local_files_only: bool = True,
                 fine_tune_mode: str = "frozen", unfreeze_last_n: int = 0,
                 encoder: nn.Module | None = None, hidden_size: int | None = None):
        super().__init__()
        if fine_tune_mode not in {"frozen", "partial", "full"}:
            raise ValueError("fine_tune_mode must be frozen, partial or full")
        if encoder is None:
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise ImportError("install requirements-backbone.txt to load a pretrained backbone") from exc
            encoder = AutoModel.from_pretrained(
                model_name_or_path, revision=revision, local_files_only=local_files_only,
                trust_remote_code=False, use_safetensors=True,
            )
        self.encoder = encoder
        configured_hidden = getattr(getattr(encoder, "config", None), "hidden_size", None)
        if hidden_size is not None and configured_hidden is not None and int(configured_hidden) != int(hidden_size):
            raise ValueError(f"pretrained hidden size mismatch: config expects {hidden_size}, model provides {configured_hidden}")
        inferred = configured_hidden if configured_hidden is not None else hidden_size
        if not isinstance(inferred, int) or inferred <= 0:
            raise ValueError("cannot determine pretrained encoder hidden_size")
        self.hidden_size = inferred
        self.projection = nn.Sequential(nn.Linear(inferred, projection_dim), nn.LayerNorm(projection_dim))
        self.fine_tune_mode = fine_tune_mode
        if fine_tune_mode == "frozen":
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
        elif fine_tune_mode == "partial":
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            layers = self._encoder_layers()
            if unfreeze_last_n <= 0 or unfreeze_last_n > len(layers):
                raise ValueError("partial fine-tuning requires unfreeze_last_n within encoder depth")
            for layer in layers[-unfreeze_last_n:]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)

    def _encoder_layers(self):
        candidates = (
            getattr(getattr(self.encoder, "encoder", None), "layer", None),
            getattr(getattr(getattr(self.encoder, "roberta", None), "encoder", None), "layer", None),
            getattr(getattr(getattr(self.encoder, "bert", None), "encoder", None), "layer", None),
        )
        for layers in candidates:
            if layers is not None:
                return list(layers)
        raise ValueError("could not locate transformer layers for partial fine-tuning")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("pretrained input_ids and attention_mask must have equal [batch, seq] shapes")
        if attention_mask.dtype not in (torch.int32, torch.int64, torch.bool):
            raise ValueError("pretrained attention_mask must be integral or boolean")
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        mask = attention_mask.bool().unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.projection(hidden), self.projection(pooled)
