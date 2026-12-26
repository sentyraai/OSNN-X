"""Optional OSNN classifier wrapper. Without a checkpoint only deterministic rules run."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


class ByteTokenizer:
    """Fallback byte-folding tokenizer; useful for tests, not a pretrained tokenizer."""

    def __init__(self, vocab_size: int):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2 (id 0 is reserved for padding)")
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        span = self.vocab_size - 1
        return [1 + (byte % span) for byte in text.encode("utf-8")]


class HFTokenizer:
    """Hugging Face tokenizer adapter. Verify its vocabulary against the model config."""

    def __init__(self, name_or_path: str, revision: str = "main", *, local_files_only: bool = True):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            name_or_path, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, use_fast=True,
        )
        self.vocab_size = len(self.tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_window_starts(token_count: int, window_size: int, step: int,
                          max_windows: int) -> tuple[list[int], bool]:
    """Select windows across the complete token sequence, including its tail.

    The earlier prefix-only cap could miss an instruction placed at the end of a
    long file. This sampler preserves first and last windows whenever the budget
    permits, and spaces intermediate windows uniformly across the document.
    """
    if token_count <= 0 or window_size <= 0 or step <= 0 or max_windows <= 0:
        raise ValueError("token_count, window_size, step, and max_windows must be positive")
    last_start = max(0, token_count - window_size)
    regular_count = last_start // step + 1
    has_tail = last_start % step != 0
    total_windows = regular_count + int(has_tail)
    truncated = total_windows > max_windows
    if not truncated:
        starts = list(range(0, last_start + 1, step))
        if not starts:
            starts = [0]
        if starts[-1] != last_start:
            starts.append(last_start)
        return starts, False
    if max_windows == 1:
        return [last_start], True
    indices = [round(index * (total_windows - 1) / (max_windows - 1))
               for index in range(max_windows)]
    starts = [last_start if has_tail and item == total_windows - 1 else item * step
              for item in indices]
    # Rounding at extreme ratios can theoretically duplicate an index; retain
    # deterministic order and never exceed the declared window budget.
    starts = list(dict.fromkeys(starts))
    return starts, True


class OSNNScorer:
    """Scores text in bounded overlapping windows and returns per-label max scores.

    Scores are sigmoid outputs, not calibrated probabilities unless the checkpoint
    explicitly contains a validated probability-calibration object. A threshold
    artifact affects decisions only; it does not transform probabilities.
    """

    def __init__(self, checkpoint: str, tokenizer, device: str = "cpu", overlap: int | None = None,
                 max_windows: int = 64, calibration: str | None = None,
                 inference_batch_chunks: int = 8, precision: str = "auto"):
        import torch

        from osnn.config import OSNNConfig
        from osnn.factory import build_model

        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(bundle, dict) or not isinstance(bundle.get("config"), dict):
            raise ValueError("checkpoint must contain a valid config and state_dict")
        if not isinstance(bundle.get("state_dict"), dict):
            raise ValueError("checkpoint is missing state_dict")
        self.config = OSNNConfig.from_dict(bundle["config"])
        checkpoint_metadata = bundle.get("metadata") or {}
        v6_calibrated = bool(checkpoint_metadata.get("verdict_calibrated", False))
        # Only the token streams the checkpoint was trained with are attached at inference (None: not recorded).
        self._trained_token_features = checkpoint_metadata.get("token_features")
        v6_threshold_state = bundle["state_dict"].get("verdict_thresholds.calibrated")
        if v6_threshold_state is not None:
            v6_calibrated = v6_calibrated or bool(v6_threshold_state.item())
        v6_calibration_precision = checkpoint_metadata.get("v6_calibration_precision", "fp32")
        calibration_artifact = None
        if calibration:
            with open(calibration, "rb") as handle:
                raw_artifact = handle.read(1024 * 1024 + 1)
            if len(raw_artifact) > 1024 * 1024:
                raise ValueError("threshold/calibration artifact exceeds 1 MiB")
            calibration_artifact = json.loads(raw_artifact.decode("utf-8"))
            if not isinstance(calibration_artifact, dict):
                raise ValueError("threshold/calibration artifact must be a JSON object")
        self.model = build_model(self.config)
        self.model.load_state_dict(bundle["state_dict"], strict=True)
        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                try:
                    free_bytes, _total_bytes = torch.cuda.mem_get_info()
                    parameter_bytes = sum(tensor.numel() * tensor.element_size()
                                          for tensor in bundle["state_dict"].values())
                    # Weights are FP32 in memory; reserve an additional 25% or
                    # 256 MiB for runtime tensors/allocator overhead, whichever is larger.
                    reserve = max(256 * 1024 * 1024, parameter_bytes // 4)
                    if free_bytes >= parameter_bytes + reserve:
                        device = "cuda"
                except Exception:
                    # Auto mode is conservative when free-memory discovery fails.
                    device = "cpu"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA inference was requested but CUDA is unavailable")
        self.model.to(self.device).eval()
        del bundle
        self.torch = torch
        selected_precision = precision
        if selected_precision == "auto":
            # Preserve the precision under which any supplied calibration was fitted.
            if calibration_artifact is not None:
                selected_precision = calibration_artifact.get("precision", "fp32")
            elif self.config.architecture_version == 6 and v6_calibrated:
                selected_precision = v6_calibration_precision
            elif self.device.type == "cuda":
                selected_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            else:
                selected_precision = "fp32"
        if selected_precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be auto, fp32, fp16, or bf16")
        if selected_precision == "fp16" and self.device.type != "cuda":
            raise ValueError("FP16 inference is supported only on CUDA")
        if selected_precision == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support BF16 inference")
        if selected_precision == "bf16" and self.device.type not in ("cpu", "cuda"):
            raise ValueError("BF16 inference is supported only on CPU/CUDA")
        if self.config.architecture_version == 6 and v6_calibrated and selected_precision != v6_calibration_precision:
            raise ValueError(
                f"v6 checkpoint thresholds were calibrated with {v6_calibration_precision}; "
                f"requested {selected_precision}. Re-run calibrate_v6.py with --precision {selected_precision}."
            )
        self.precision = selected_precision
        self.amp_enabled = selected_precision != "fp32"
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(selected_precision)
        self.tokenizer = ByteTokenizer(self.config.vocab_size) if tokenizer == "byte" else tokenizer
        self.pretrained_tokenizer = None
        self.pretrained_tokenizer_identity = None
        self._text_prefix = ""
        if self.config.architecture_version in (5, 6) and self.config.pretrained_backbone_name:
            # v5 never runs a second tokenisation: the checkpoint's pretrained tokenizer IS the input tokenizer
            from osnn.backbones.base import tokenizer_identity, verify_tokenizer_identity
            inner = getattr(tokenizer, "tokenizer", None)
            if inner is None or self.config.pretrained_tokenizer_identity is None:
                raise ValueError("v5 canonical text input needs the pretrained Hugging Face tokenizer and a stored identity fingerprint")
            self.pretrained_tokenizer_identity = tokenizer_identity(
                inner, self.config.pretrained_backbone_name, self.config.pretrained_backbone_revision).to_dict()
            verify_tokenizer_identity(self.config.pretrained_tokenizer_identity, self.pretrained_tokenizer_identity)
            self._text_prefix = self.config.pretrained_backbone_prefix
        elif self.config.architecture_version >= 4 and self.config.pretrained_backbone_name:
            from osnn.backbones.base import tokenizer_identity, verify_tokenizer_identity
            from osnn.backbones.tokenization import load_tokenizer
            self.pretrained_tokenizer = load_tokenizer(
                self.config.pretrained_backbone_name,
                revision=self.config.pretrained_backbone_revision,
                local_files_only=self.config.pretrained_backbone_local_files_only,
            )
            self.pretrained_tokenizer_identity = tokenizer_identity(
                self.pretrained_tokenizer, self.config.pretrained_backbone_name,
                self.config.pretrained_backbone_revision,
            ).to_dict()
            if self.config.pretrained_tokenizer_identity is None:
                raise ValueError("v4 checkpoint is missing its pretrained tokenizer identity fingerprint")
            verify_tokenizer_identity(self.config.pretrained_tokenizer_identity,
                                      self.pretrained_tokenizer_identity)
            if self.pretrained_tokenizer.pad_token_id != self.config.pretrained_backbone_pad_token_id:
                raise ValueError("pretrained tokenizer pad_token_id differs from checkpoint config")
        if overlap is None:       # 256, or a quarter of the context for models too small to hold that
            overlap = 256 if self.config.max_context_tokens > 256 else self.config.max_context_tokens // 4
        if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
            raise ValueError("overlap must be a non-negative integer")
        if overlap >= self.config.max_context_tokens:
            raise ValueError("overlap must be less than max_context_tokens")
        if isinstance(max_windows, bool) or not isinstance(max_windows, int) or max_windows <= 0:
            raise ValueError("max_windows must be a positive integer")
        if (isinstance(inference_batch_chunks, bool) or not isinstance(inference_batch_chunks, int)
                or inference_batch_chunks <= 0):
            raise ValueError("inference_batch_chunks must be a positive integer")
        tokenizer_vocab = getattr(tokenizer, "vocab_size", None)
        if tokenizer_vocab is not None and tokenizer_vocab > self.config.vocab_size:
            raise ValueError("tokenizer vocabulary exceeds checkpoint vocab_size")
        self.overlap = overlap
        self.max_windows = max_windows
        # Bounds activation memory by the aggregate number of local chunks in a
        # batch. A single long window can exceed the budget and is processed alone.
        self.inference_batch_chunks = inference_batch_chunks
        self.label_names = list(self.config.label_names)
        self.calibrated = False
        self.calibration_status = "not_calibrated"
        self.review_thresholds: Dict[str, float] = {}
        self.flag_thresholds: Dict[str, float] = {}
        self.threshold_artifact_loaded = False
        self.probability_scales = torch.ones(len(self.label_names), dtype=torch.float32, device=self.device)
        self.probability_biases = torch.zeros(len(self.label_names), dtype=torch.float32, device=self.device)
        self.checkpoint_sha256 = _sha256(checkpoint)
        if calibration_artifact is not None:
            artifact = calibration_artifact
            if artifact.get("checkpoint_sha256") != self.checkpoint_sha256:
                raise ValueError("threshold artifact was generated for a different checkpoint")
            if artifact.get("label_names") != self.label_names:
                raise ValueError("threshold artifact label mapping does not match checkpoint")
            artifact_precision = artifact.get("precision", "fp32")
            if artifact_precision != self.precision:
                raise ValueError(
                    f"threshold artifact was calibrated with {artifact_precision}; requested {self.precision}. "
                    f"Re-run calibrate.py with --precision {self.precision}."
                )
            self.review_thresholds = self._validate_thresholds(artifact.get("review_thresholds"), "review")
            self.flag_thresholds = self._validate_thresholds(artifact.get("flag_thresholds"), "flag")
            for label in self.label_names:
                if self.review_thresholds[label] > self.flag_thresholds[label]:
                    raise ValueError(f"review threshold exceeds flag threshold for label {label!r}")
            calibration_data = artifact.get("probability_calibration")
            if calibration_data is not None:
                scales, biases, calibrated = self._validate_probability_calibration(calibration_data)
                self.probability_scales = torch.tensor(scales, dtype=torch.float32, device=self.device)
                self.probability_biases = torch.tensor(biases, dtype=torch.float32, device=self.device)
                self.calibrated = calibrated
                self.calibration_status = "calibrated" if calibrated else "partial_or_insufficient_calibration_data"
            self.threshold_artifact_loaded = True

    def _validate_thresholds(self, value, kind: str) -> Dict[str, float]:
        if not isinstance(value, dict) or set(value) != set(self.label_names):
            raise ValueError(f"calibration artifact must provide {kind} thresholds for every label")
        out = {}
        for label in self.label_names:
            threshold = value[label]
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"invalid {kind} threshold for {label}")
            if not math.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
                raise ValueError(f"{kind} threshold for {label} must be within [0, 1]")
            out[label] = float(threshold)
        return out

    def _validate_probability_calibration(self, value: dict) -> tuple[list[float], list[float], bool]:
        if not isinstance(value, dict) or value.get("schema_version") != 1:
            raise ValueError("probability calibration must use schema_version=1")
        if value.get("method") != "per_label_platt_scaling_positive_scale_affine_logit":
            raise ValueError("unsupported probability calibration method")
        params = value.get("parameters")
        if not isinstance(params, dict) or set(params) != set(self.label_names):
            raise ValueError("probability calibration must provide parameters for every label")
        scales, biases, statuses = [], [], []
        for label in self.label_names:
            item = params[label]
            if not isinstance(item, dict):
                raise ValueError(f"invalid probability calibration parameters for {label!r}")
            scale, bias, status = item.get("scale"), item.get("bias"), item.get("status")
            if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                    or not math.isfinite(float(scale)) or float(scale) <= 0):
                raise ValueError(f"calibration scale for {label!r} must be finite and positive")
            if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(float(bias)):
                raise ValueError(f"calibration bias for {label!r} must be finite")
            if status not in ("fitted", "insufficient_class_support_identity_fallback"):
                raise ValueError(f"invalid calibration status for {label!r}")
            scales.append(float(scale))
            biases.append(float(bias))
            statuses.append(status)
        claimed_valid = value.get("validated") is True
        all_fitted = all(status == "fitted" for status in statuses)
        if claimed_valid and not all_fitted:
            raise ValueError("calibration marked validated but one or more labels use identity fallback")
        return scales, biases, claimed_valid and all_fitted

    def _conflict_pairs(self):
        if self.config.architecture_version == 6:
            from osnn.v6.fusion import V6_PAIRS
            return V6_PAIRS
        if self.config.architecture_version == 5:
            from osnn.layers.fusion import PAIRS
            return PAIRS
        return (("text", "image"), ("text", "audio"), ("text", "video"),
                ("image", "audio"), ("image", "video"), ("audio", "video"))

    def _v6_token_features(self, text: str, token_ids: List[int]) -> dict:
        """Return token-aligned v6 security flags / boundary hints when alignment is provable.

        The scanner's ByteTokenizer is byte-aligned by construction. Hugging Face
        tokenizers must be fast tokenizers with offsets, and their produced IDs must
        exactly match the IDs sent to the model. We never guess an alignment.
        """
        if self.config.architecture_version != 6:
            return {}
        opts = getattr(self.model, "opts", None)
        if opts is None or (not int(opts.flag_bits) and not bool(opts.use_boundary_hints)):
            return {}

        from osnn.v6.multilingual import byte_token_features, encode_with_flags

        if isinstance(self.tokenizer, ByteTokenizer):
            encoded = byte_token_features(text, self.config.vocab_size)
        else:
            inner = getattr(self.tokenizer, "tokenizer", None)
            if inner is None or not bool(getattr(inner, "is_fast", False)):
                return {}
            encoded = encode_with_flags(text, inner, with_hints=bool(opts.use_boundary_hints))
        if list(encoded["input_ids"]) != list(token_ids):
            raise ValueError("v6 feature tokenizer alignment mismatch; refusing to attach misaligned flags/hints")

        features = {}
        if int(opts.flag_bits):
            features["flag_ids"] = encoded["flags"]
        if bool(opts.use_boundary_hints):
            features["boundary_hints"] = encoded.get("hints", [0] * len(token_ids))
        for name, values in features.items():
            if len(values) != len(token_ids):
                raise ValueError(f"v6 {name} length does not match token IDs")
        trained = self._trained_token_features
        return features if trained is None else {k: v for k, v in features.items() if k in trained}

    def score(self, text: str) -> Tuple[Dict[str, float], bool]:
        return self.score_many([text])[0]

    def score_with_context(self, text: str, agent_events=None, modality_features=None,
                           provenance_events=None, raw_image=None, raw_audio=None,
                           raw_video_frames=None) -> dict:
        """Score text plus optional agent telemetry and precomputed modality embeddings.

        `modality_features` must come from separately configured image/audio/document
        encoders. This classifier does not turn raw pixels or waveforms into embeddings.
        The agent event vectors use osnn.agent_features.AGENT_EVENT_DIM.
        """
        if self.config.architecture_version < 2:
            raise RuntimeError("score_with_context requires an architecture_version=2, 3 or 4 checkpoint")
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        from osnn.agent_features import encode_agent_events, encode_directed_agent_events
        from osnn.provenance import encode_provenance_events, analyze_trust_boundaries

        kwargs = {}
        trust_boundary_findings = []
        if any(value is not None for value in (raw_image, raw_audio, raw_video_frames)):
            if self.config.architecture_version < 4:
                raise RuntimeError("raw image/audio/video inference requires an architecture_version=4 checkpoint")
            if raw_image is not None:
                image_tensor = self.torch.as_tensor(raw_image, dtype=self.torch.float32, device=self.device)
                if image_tensor.ndim == 3:
                    image_tensor = image_tensor.unsqueeze(0)
                kwargs["raw_images"] = image_tensor
            if raw_audio is not None:
                audio_tensor = self.torch.as_tensor(raw_audio, dtype=self.torch.float32, device=self.device)
                if audio_tensor.ndim == 1:
                    audio_tensor = audio_tensor.unsqueeze(0)
                kwargs["raw_audio"] = audio_tensor
            if raw_video_frames is not None:
                video_tensor = self.torch.as_tensor(raw_video_frames, dtype=self.torch.float32, device=self.device)
                if video_tensor.ndim == 4:
                    video_tensor = video_tensor.unsqueeze(0)
                kwargs["raw_video_frames"] = video_tensor
        if agent_events is not None:
            event_vectors, adjacency = encode_agent_events(agent_events)
            if len(event_vectors) > self.config.max_agent_events:
                raise ValueError(f"agent_events exceeds max_agent_events={self.config.max_agent_events}")
            if event_vectors:
                kwargs["agent_events"] = self.torch.tensor(
                    event_vectors, dtype=self.torch.float32, device=self.device
                ).unsqueeze(0)
                kwargs["event_mask"] = self.torch.ones(
                    (1, len(event_vectors)), dtype=self.torch.bool, device=self.device
                )
                kwargs["event_adjacency"] = self.torch.tensor(
                    adjacency, dtype=self.torch.float32, device=self.device
                ).unsqueeze(0)
                if self.config.architecture_version >= 4:
                    _vectors, edges, relation_ids, timestamps, timestamp_present = encode_directed_agent_events(agent_events)
                    kwargs["agent_timestamp_mask"] = self.torch.tensor(
                        timestamp_present, dtype=self.torch.bool, device=self.device
                    ).unsqueeze(0)
                    kwargs["agent_edge_index"] = self.torch.tensor(edges, dtype=self.torch.long,
                                                                     device=self.device).reshape(1, -1, 2)
                    kwargs["agent_edge_types"] = self.torch.tensor(relation_ids, dtype=self.torch.long,
                                                                     device=self.device).reshape(1, -1)
                    kwargs["agent_edge_mask"] = self.torch.ones((1, len(edges)), dtype=self.torch.bool,
                                                                 device=self.device)
                    kwargs["agent_timestamps"] = self.torch.tensor(timestamps, dtype=self.torch.float32,
                                                                     device=self.device).unsqueeze(0)
        if provenance_events is not None:
            if self.config.architecture_version < 3:
                raise RuntimeError("provenance_events require an architecture_version=3 checkpoint")
            encoded_graph = encode_provenance_events(
                provenance_events, max_nodes=self.config.max_provenance_nodes
            )
            if encoded_graph["node_features"]:
                node_features = self.torch.tensor(
                    encoded_graph["node_features"], dtype=self.torch.float32, device=self.device
                ).unsqueeze(0)
                edge_index = self.torch.tensor(
                    encoded_graph["edge_index"], dtype=self.torch.long, device=self.device
                ).reshape(1, -1, 2)
                edge_types = self.torch.tensor(
                    encoded_graph["edge_types"], dtype=self.torch.long, device=self.device
                ).reshape(1, -1)
                kwargs.update({
                    "provenance_node_features": node_features,
                    "provenance_edge_index": edge_index,
                    "provenance_edge_types": edge_types,
                    "provenance_node_mask": self.torch.ones(
                        (1, node_features.shape[1]), dtype=self.torch.bool, device=self.device
                    ),
                    "provenance_edge_mask": self.torch.ones(
                        (1, edge_index.shape[1]), dtype=self.torch.bool, device=self.device
                    ),
                })
                trust_boundary_findings = analyze_trust_boundaries(provenance_events)
        if modality_features is not None:
            values = self.torch.as_tensor(modality_features, dtype=self.torch.float32, device=self.device)
            if values.ndim != 2 or values.shape[-1] != self.config.modality_feature_dim:
                raise ValueError(
                    f"modality_features must have shape [tokens, {self.config.modality_feature_dim}]"
                )
            if values.shape[0] > self.config.max_modality_tokens:
                raise ValueError(f"modality_features exceeds max_modality_tokens={self.config.max_modality_tokens}")
            if not self.torch.isfinite(values).all():
                raise ValueError("modality_features must contain only finite values")
            kwargs["modality_features"] = values.unsqueeze(0)
            kwargs["modality_mask"] = self.torch.ones(
                (1, values.shape[0]), dtype=self.torch.bool, device=self.device
            )

        if self.pretrained_tokenizer is not None:
            encoded_pretrained = self.pretrained_tokenizer(
                self.config.pretrained_backbone_prefix + text, add_special_tokens=True,
                truncation=True, max_length=self.config.pretrained_backbone_max_length,
                padding=False, return_attention_mask=True,
            )
            pids = encoded_pretrained.get("input_ids", [])
            pmask = encoded_pretrained.get("attention_mask", [1] * len(pids))
            if not pids:
                pids = [int(self.config.pretrained_backbone_pad_token_id)]
                pmask = [0]
            kwargs["pretrained_input_ids"] = self.torch.tensor([pids], dtype=self.torch.long, device=self.device)
            kwargs["pretrained_attention_mask"] = self.torch.tensor([pmask], dtype=self.torch.long, device=self.device)

        model_text = self._text_prefix + text
        token_ids = self.tokenizer.encode(model_text)
        if not token_ids:
            return {"scores": {}, "truncated": False, "ood_score": None,
                    "severity_probabilities": None}
        v6_features = self._v6_token_features(model_text, token_ids)
        starts, truncated = _select_window_starts(
            len(token_ids), self.config.max_context_tokens,
            self.config.max_context_tokens - self.overlap, self.max_windows,
        )
        windows = [token_ids[start:start + self.config.max_context_tokens] for start in starts]
        best = [0.0] * len(self.label_names)
        best_ood = None
        best_open_set = None
        open_set_ready = False
        open_set_decision_ready = False
        open_set_flagged = False
        severity_sum = None
        severity_windows = 0
        conflict_pairs = self._conflict_pairs()
        conflict_scores = [None] * len(conflict_pairs)
        conflict_present = [False] * len(conflict_pairs)
        inference_calls = 0
        v6_states = []
        v6_calibrated = []
        v6_complete = []
        v6_reasons = set()
        v6_values = {name: None for name in ("p_attack", "p_novel", "p_attack_known", "p_attack_novel")}
        pending = []
        pending_starts = []
        pending_max_chunks = 0

        def flush_context_batch():
            nonlocal pending, pending_starts, pending_max_chunks, best, best_ood, best_open_set, open_set_ready
            nonlocal open_set_decision_ready, open_set_flagged
            nonlocal severity_sum, severity_windows, inference_calls, conflict_scores, conflict_present
            nonlocal v6_states, v6_calibrated, v6_complete, v6_reasons, v6_values
            if not pending:
                return
            max_len = max(len(window) for window in pending)
            ids = self.torch.zeros((len(pending), max_len), dtype=self.torch.long, device=self.device)
            mask = self.torch.zeros_like(ids)
            for row, window in enumerate(pending):
                ids[row, :len(window)] = self.torch.as_tensor(window, dtype=self.torch.long,
                                                               device=self.device)
                mask[row, :len(window)] = 1
            batch_kwargs = {
                name: value.expand(len(pending), *value.shape[1:]).contiguous()
                for name, value in kwargs.items()
            }
            if v6_features:
                for feature_name, feature_values in v6_features.items():
                    feature_tensor = self.torch.zeros((len(pending), max_len), dtype=self.torch.long, device=self.device)
                    for row, window_start in enumerate(pending_starts):
                        window_end = min(window_start + len(pending[row]), len(feature_values))
                        values = feature_values[window_start:window_end]
                        if values:
                            feature_tensor[row, :len(values)] = self.torch.as_tensor(values, dtype=self.torch.long, device=self.device)
                    batch_kwargs[feature_name] = feature_tensor
            if self.config.architecture_version in (5, 6):   # absolute document offsets keep window geometry honest
                batch_kwargs["position_offset"] = self.torch.tensor(pending_starts, dtype=self.torch.long, device=self.device)
            with self.torch.inference_mode():
                with self.torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                         enabled=self.amp_enabled):
                    output = self.model(ids, mask, **batch_kwargs)
            logits = output["logits"].float() * self.probability_scales + self.probability_biases
            probabilities = self.torch.sigmoid(logits).tolist()
            if "conflict_logits" in output:
                conflict_probabilities = self.torch.sigmoid(output["conflict_logits"].float())
                conflict_mask = output["conflict_mask"]
                for pair_index in range(conflict_probabilities.shape[1]):
                    if bool(conflict_mask[:, pair_index].any()):
                        value = float(conflict_probabilities[:, pair_index][conflict_mask[:, pair_index]].max())
                        conflict_scores[pair_index] = value if conflict_scores[pair_index] is None else max(conflict_scores[pair_index], value)
                        conflict_present[pair_index] = True
            ood_values = self.torch.sigmoid(output["ood_logits"].float()).tolist()
            severity_values = self.torch.softmax(output["severity_logits"].float(), dim=-1).tolist()
            if self.config.architecture_version == 6 and "verdict_state" in output:
                from osnn.v6.uncertainty import VERDICTS
                states = output["verdict_state"].detach().cpu().tolist()
                v6_states.extend(VERDICTS[int(value)] for value in states)
                calibrated_values = output["verdict_calibrated"]
                if not isinstance(calibrated_values, self.torch.Tensor):
                    calibrated_values = self.torch.full((len(states),), bool(calibrated_values), device=self.device)
                v6_calibrated.extend(bool(value) for value in calibrated_values.detach().cpu().tolist())
                complete_values = output.get("evidence_complete")
                if complete_values is not None:
                    v6_complete.extend(bool(value) for value in complete_values.detach().cpu().tolist())
                reason_values = output.get("evidence_incomplete_reasons")
                if reason_values is not None:
                    v6_reasons.update(int(value) for value in reason_values.detach().cpu().tolist() if int(value))
                for name in v6_values:
                    if name in output:
                        values = output[name].detach().float().cpu().tolist()
                        current = max((float(v) for v in values), default=None)
                        if current is not None:
                            v6_values[name] = current if v6_values[name] is None else max(v6_values[name], current)
            if self.config.architecture_version >= 3 and output.get("open_set_ready", False):
                open_set_ready = True
                open_set_decision_ready = bool(output.get("open_set_decision_ready", False))
                if open_set_decision_ready:
                    open_set_flagged = open_set_flagged or bool(output["open_set_flagged"].any())
                open_set_values = self.torch.sigmoid(output["open_set_logits"].float()).tolist()
            else:
                open_set_values = [None] * len(probabilities)
            for probs, ood_value, severity_value, open_set_value in zip(
                    probabilities, ood_values, severity_values, open_set_values):
                best = [max(old, float(value)) for old, value in zip(best, probs)]
                best_ood = float(ood_value) if best_ood is None else max(best_ood, float(ood_value))
                if open_set_value is not None:
                    best_open_set = float(open_set_value) if best_open_set is None else max(
                        best_open_set, float(open_set_value)
                    )
                if severity_sum is None:
                    severity_sum = [float(value) for value in severity_value]
                else:
                    severity_sum = [a + float(b) for a, b in zip(severity_sum, severity_value)]
                severity_windows += 1
            inference_calls += 1
            pending = []
            pending_starts = []
            pending_max_chunks = 0

        for window, window_start in zip(windows, starts):
            chunk_count = max(1, (len(window) + self.config.chunk_tokens - 1) // self.config.chunk_tokens)
            next_max_chunks = max(pending_max_chunks, chunk_count)
            if pending and next_max_chunks * (len(pending) + 1) > self.inference_batch_chunks:
                flush_context_batch()
                next_max_chunks = chunk_count
            pending.append(window)
            pending_starts.append(window_start)
            pending_max_chunks = next_max_chunks
            if (pending_max_chunks * len(pending) >= self.inference_batch_chunks
                    or chunk_count > self.inference_batch_chunks):
                flush_context_batch()
        flush_context_batch()

        severity = ([value / severity_windows for value in severity_sum]
                    if severity_sum is not None and severity_windows else None)
        return {
            "scores": dict(zip(self.label_names, best)),
            "truncated": truncated,
            "ood_score": best_ood,
            "open_set_score": best_open_set if open_set_ready else None,
            "open_set_state": (
                "FLAGGED" if open_set_decision_ready and open_set_flagged else
                "CLEAN_WITHIN_CALIBRATED_OPEN_SET_SCOPE" if open_set_decision_ready else
                "NEEDS_REVIEW_UNCALIBRATED" if open_set_ready else
                "NOT_APPLICABLE" if self.config.architecture_version < 3 else "NEEDS_FIT"
            ),
            "open_set_decision_calibrated": open_set_decision_ready,
            "trust_boundary_findings": trust_boundary_findings,
            "severity_probabilities": severity,
            "severity_order": (["informational", "low", "medium", "high"][:self.config.severity_classes]
                               + [f"severity_{i}" for i in range(4, self.config.severity_classes)]),
            "windows_scored": len(windows),
            "inference_calls": inference_calls,
            "cross_modal_conflicts": {
                f"{left}-{right}": conflict_scores[index]
                for index, (left, right) in enumerate(conflict_pairs) if conflict_present[index]
            },
            "v6_verdict_state": max(v6_states, key={"benign": 0, "benign_unusual": 1, "insufficient_evidence": 2, "ambiguous": 3, "known_attack": 4, "unseen_attack": 5}.get) if v6_states else None,
            "v6_verdict_calibrated": bool(v6_calibrated) and all(v6_calibrated) if v6_calibrated else False,
            "v6_evidence_complete": bool(v6_complete) and all(v6_complete) if v6_complete else False,
            "v6_evidence_incomplete_reasons": sorted(v6_reasons),
            **{f"v6_{name}": value for name, value in v6_values.items()},
        }

    def score_many_with_media(self, texts: List[str], media_inputs: List[dict]):
        """Score bounded extracted segments with their matching raw media evidence.

        Raw media inference is deliberately per-segment so variable audio/frame sizes
        cannot silently balloon a padded batch. Text-only batches keep the faster
        score_many path.
        """
        if len(texts) != len(media_inputs):
            raise ValueError("texts and media_inputs must have equal lengths")
        results = []
        for text, media in zip(texts, media_inputs):
            output = self.score_with_context(
                text, raw_image=media.get("raw_image"),
                raw_audio=media.get("raw_audio"),
                raw_video_frames=media.get("raw_video_frames"),
            )
            details = {key: output.get(key) for key in (
                "cross_modal_conflicts", "open_set_state", "ood_score",
                "open_set_score", "open_set_decision_calibrated",
                "v6_verdict_state", "v6_verdict_calibrated", "v6_evidence_complete",
                "v6_evidence_incomplete_reasons", "v6_p_attack", "v6_p_novel",
                "v6_p_attack_known", "v6_p_attack_novel",
            )}
            results.append((output.get("scores", {}), bool(output.get("truncated", False)), details))
        return results

    def _score_many_impl(self, texts: List[str], *, include_details: bool = False):
        """Batched window inference shared by the legacy and v6 detail APIs.

        For v6 detail calls, suspicious Unicode / encoded inputs are also scored in
        bounded canonical/decoded views. Every view keeps its own token offsets,
        flags and hints; scores are combined by per-label maximum (never by averaging
        away a stronger alarm). The ordinary score_many API remains a two-tuple.
        """
        if not texts:
            return []
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("all texts must be strings")
        size = self.config.max_context_tokens
        step = size - self.overlap
        if step <= 0:
            raise ValueError("model context must exceed overlap")

        use_v6_details = include_details and self.config.architecture_version == 6
        candidate_texts: List[str] = []
        candidate_owners: List[int] = []
        candidate_views: List[str] = []
        if use_v6_details:
            from osnn.v6.views import text_views
            for owner, text in enumerate(texts):
                for view_name, (view_text, _offset_map) in text_views(text).items():
                    candidate_texts.append(view_text)
                    candidate_owners.append(owner)
                    candidate_views.append(view_name)
        else:
            candidate_texts = list(texts)
            candidate_owners = list(range(len(texts)))
            candidate_views = ["original"] * len(texts)

        candidates = []
        for candidate_index, text in enumerate(candidate_texts):
            model_text = self._text_prefix + text
            token_ids = self.tokenizer.encode(model_text)
            if not token_ids:
                candidates.append({"ids": [], "features": {}, "starts": [], "truncated": False})
                continue
            features = self._v6_token_features(model_text, token_ids) if self.config.architecture_version == 6 else {}
            starts, truncated = _select_window_starts(len(token_ids), size, step, self.max_windows)
            candidates.append({"ids": token_ids, "features": features, "starts": starts, "truncated": truncated})

        best_scores = [[0.0] * len(self.label_names) for _ in candidate_texts]
        details_by_candidate = [{
            "states": [], "calibrated": [], "complete": [], "reasons": set(),
            "p_attack": None, "p_novel": None, "p_attack_known": None, "p_attack_novel": None,
            "ood_score": None, "open_set_score": None, "open_set_ready": False,
            "open_set_decision_calibrated": False, "windows_scored": 0,
        } for _ in candidate_texts]

        batch = []
        batch_starts: List[int] = []
        batch_max_chunks = 0
        pretrained_by_candidate = {}
        if self.pretrained_tokenizer is not None:
            prefix = self.config.pretrained_backbone_prefix
            for candidate_index, text in enumerate(candidate_texts):
                encoded = self.pretrained_tokenizer(
                    prefix + text, add_special_tokens=True, truncation=True,
                    max_length=self.config.pretrained_backbone_max_length,
                    padding=False, return_attention_mask=False,
                )
                ids_for_doc = encoded.get("input_ids", [])
                if not ids_for_doc:
                    ids_for_doc = [self.pretrained_tokenizer.pad_token_id]
                pretrained_by_candidate[candidate_index] = ids_for_doc

        def _max_into(target: dict, name: str, value):
            if value is None:
                return
            value = float(value)
            old = target.get(name)
            target[name] = value if old is None else max(float(old), value)

        def flush_batch():
            nonlocal batch, batch_starts, batch_max_chunks
            if not batch:
                return
            max_len = max(len(item[1]) for item in batch)
            lengths = [len(item[1]) for item in batch]
            ids_tensor = self.torch.zeros((len(batch), max_len), dtype=self.torch.long, device=self.device)
            mask_tensor = self.torch.arange(max_len, device=self.device).unsqueeze(0) < self.torch.tensor(lengths, device=self.device).unsqueeze(1)
            for row, item in enumerate(batch):
                window = item[1]
                ids_tensor[row, :len(window)] = self.torch.as_tensor(window, dtype=self.torch.long, device=self.device)

            model_kwargs = {}
            if self.pretrained_tokenizer is not None:
                max_pretrained = max(len(pretrained_by_candidate[candidate_index]) for candidate_index, *_ in batch)
                pretrained_ids = self.torch.full(
                    (len(batch), max_pretrained), int(self.config.pretrained_backbone_pad_token_id),
                    dtype=self.torch.long, device=self.device,
                )
                pretrained_mask = self.torch.zeros_like(pretrained_ids)
                for row, (candidate_index, _window, _flags, _hints) in enumerate(batch):
                    values = pretrained_by_candidate[candidate_index]
                    pretrained_ids[row, :len(values)] = self.torch.as_tensor(values, dtype=self.torch.long, device=self.device)
                    pretrained_mask[row, :len(values)] = 1
                model_kwargs.update(pretrained_input_ids=pretrained_ids, pretrained_attention_mask=pretrained_mask)

            if self.config.architecture_version == 6:
                for feature_name, feature_index in (("flag_ids", 2), ("boundary_hints", 3)):
                    if any(item[feature_index] is not None for item in batch):
                        feature_tensor = self.torch.zeros((len(batch), max_len), dtype=self.torch.long, device=self.device)
                        for row, item in enumerate(batch):
                            values = item[feature_index]
                            if values is not None:
                                window_values = values[batch_starts[row]:batch_starts[row] + lengths[row]]
                                if window_values:
                                    feature_tensor[row, :len(window_values)] = self.torch.as_tensor(
                                        window_values, dtype=self.torch.long, device=self.device
                                    )
                        model_kwargs[feature_name] = feature_tensor

            if self.config.architecture_version in (5, 6):
                model_kwargs["position_offset"] = self.torch.tensor(batch_starts, dtype=self.torch.long, device=self.device)

            with self.torch.inference_mode():
                with self.torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                    output = self.model(ids_tensor, mask_tensor.long(), **model_kwargs)
                logits = output["logits"].float() * self.probability_scales + self.probability_biases
                batch_probs = self.torch.sigmoid(logits).tolist()
                ood_values = self.torch.sigmoid(output["ood_logits"].float()).detach().cpu().tolist() if "ood_logits" in output else [None] * len(batch)
                open_set_values = [None] * len(batch)
                if self.config.architecture_version >= 3 and bool(output.get("open_set_ready", False)) and "open_set_logits" in output:
                    open_set_values = self.torch.sigmoid(output["open_set_logits"].float()).detach().cpu().tolist()

                for row, (candidate_index, _window, _flags, _hints) in enumerate(batch):
                    best_scores[candidate_index] = [
                        max(old, float(value)) for old, value in zip(best_scores[candidate_index], batch_probs[row])
                    ]
                    detail = details_by_candidate[candidate_index]
                    detail["windows_scored"] += 1
                    _max_into(detail, "ood_score", ood_values[row])
                    if open_set_values[row] is not None:
                        _max_into(detail, "open_set_score", open_set_values[row])
                        detail["open_set_ready"] = True
                    if "verdict_state" in output:
                        from osnn.v6.uncertainty import VERDICTS
                        detail["states"].append(VERDICTS[int(output["verdict_state"][row].item())])
                        calibrated = output["verdict_calibrated"]
                        if isinstance(calibrated, self.torch.Tensor):
                            calibrated = bool(calibrated[row].item())
                        detail["calibrated"].append(bool(calibrated))
                        if "evidence_complete" in output:
                            detail["complete"].append(bool(output["evidence_complete"][row].item()))
                        if "evidence_incomplete_reasons" in output:
                            reason = int(output["evidence_incomplete_reasons"][row].item())
                            if reason:
                                detail["reasons"].add(reason)
                        for name in ("p_attack", "p_novel", "p_attack_known", "p_attack_novel"):
                            if name in output:
                                _max_into(detail, name, output[name][row].item())
            batch = []
            batch_starts = []
            batch_max_chunks = 0

        for candidate_index, candidate in enumerate(candidates):
            ids = candidate["ids"]
            if not ids:
                continue
            flags = candidate["features"].get("flag_ids")
            hints = candidate["features"].get("boundary_hints")
            for start in candidate["starts"]:
                window = ids[start:start + size]
                item = (candidate_index, window, flags, hints)
                window_chunks = max(1, (len(window) + self.config.chunk_tokens - 1) // self.config.chunk_tokens)
                prospective_max = max(batch_max_chunks, window_chunks)
                if batch and prospective_max * (len(batch) + 1) > self.inference_batch_chunks:
                    flush_batch()
                    prospective_max = window_chunks
                batch.append(item)
                batch_starts.append(start)
                batch_max_chunks = prospective_max
                if batch_max_chunks * len(batch) >= self.inference_batch_chunks or window_chunks > self.inference_batch_chunks:
                    flush_batch()
        flush_batch()

        # Reduce views only after every window has been evaluated. The strongest
        # per-label score and most conservative calibrated state are retained.
        outputs = []
        state_priority = {"benign": 0, "benign_unusual": 1, "insufficient_evidence": 2,
                          "ambiguous": 3, "known_attack": 4, "unseen_attack": 5}
        reason_names = {1: "text_empty", 2: "required_modality_missing", 4: "extraction_failed"}
        for owner in range(len(texts)):
            candidate_indices = [i for i, item_owner in enumerate(candidate_owners) if item_owner == owner]
            valid_candidates = [i for i in candidate_indices if details_by_candidate[i]["windows_scored"] > 0]
            scores_by_view = {}
            for i in candidate_indices:
                view = candidate_views[i]
                scores_by_view[view] = dict(zip(self.label_names, best_scores[i]))
            combined = [0.0] * len(self.label_names)
            winning_view = {}
            for label_index, label in enumerate(self.label_names):
                best_value, best_view = -1.0, "original"
                for i in candidate_indices:
                    value = float(best_scores[i][label_index])
                    if value > best_value:
                        best_value, best_view = value, candidate_views[i]
                combined[label_index] = max(0.0, best_value)
                winning_view[label] = best_view
            truncated = any(candidates[i]["truncated"] for i in candidate_indices)
            scores = dict(zip(self.label_names, combined)) if valid_candidates else {}
            if include_details:
                details = {
                    "windows_scored": sum(details_by_candidate[i]["windows_scored"] for i in candidate_indices),
                    "views_scored": [candidate_views[i] for i in valid_candidates],
                    "per_view_scores": scores_by_view,
                    "winning_view": winning_view,
                }
                states = [state for i in valid_candidates for state in details_by_candidate[i]["states"]]
                details["v6_verdict_state"] = max(states, key=lambda item: state_priority.get(item, 2)) if states else None
                calibrations = [value for i in valid_candidates for value in details_by_candidate[i]["calibrated"]]
                complete_values = [value for i in valid_candidates for value in details_by_candidate[i]["complete"]]
                details["v6_verdict_calibrated"] = bool(calibrations) and all(calibrations)
                details["v6_evidence_complete"] = bool(complete_values) and all(complete_values)
                reasons = sorted({reason for i in valid_candidates for reason in details_by_candidate[i]["reasons"]})
                details["v6_evidence_incomplete_reasons"] = reasons
                for name in ("p_attack", "p_novel", "p_attack_known", "p_attack_novel", "ood_score", "open_set_score"):
                    values = [details_by_candidate[i].get(name) for i in valid_candidates]
                    values = [float(value) for value in values if value is not None]
                    details[f"v6_{name}" if name.startswith("p_") else name] = max(values) if values else None
                state = details["v6_verdict_state"]
                if state in ("known_attack", "unseen_attack"):
                    details["open_set_state"] = "FLAGGED"
                elif details["v6_verdict_calibrated"] and state == "benign":
                    details["open_set_state"] = "CLEAN_WITHIN_CALIBRATED_OPEN_SET_SCOPE"
                elif any(details_by_candidate[i]["open_set_ready"] for i in valid_candidates):
                    details["open_set_state"] = "NEEDS_REVIEW_UNCALIBRATED"
                else:
                    details["open_set_state"] = "NEEDS_FIT"
                details["open_set_decision_calibrated"] = details["v6_verdict_calibrated"]
                details["v6_evidence_incomplete_reason_names"] = [
                    name for bit, name in reason_names.items() if any(reason & bit for reason in reasons)
                ]
                outputs.append((scores, truncated, details))
            else:
                outputs.append((scores, truncated))
        return outputs

    def score_many(self, texts: List[str]) -> List[Tuple[Dict[str, float], bool]]:
        """Score many segments in bounded dynamic batches (legacy two-tuple API)."""
        return self._score_many_impl(texts, include_details=False)

    def score_many_with_details(self, texts: List[str]):
        """Batched scan API that also exposes v6 calibrated verdicts and evidence state."""
        return self._score_many_impl(texts, include_details=True)
