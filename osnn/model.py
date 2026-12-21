from typing import Dict, Optional
import torch
from torch import nn
from .config import OSNNConfig
from .advanced import (
    SparseMixtureOfExperts, AgentGraphTemporalEncoder, CrossModalContextFusion,
    RelationalProvenanceEncoder,
)
from .open_set import OpenSetDetector
from .graphs import DirectedTemporalRelationalEncoder
from .moe import HierarchicalSparseMoE
from .multimodal import VisionEncoder, AudioEncoder, VideoEncoder, CrossModalConflictHead
from .backbones import MultilingualPretrainedEncoder

class OSNNSecurityModel(nn.Module):
    """
    Hierarchical long-context security classifier.

    Input is token IDs, not raw text. Tokenization is deliberately external so
    the deployment can use a tokenizer compatible with the selected base model.

    Each chunk is encoded locally; chunk summaries are then analyzed globally.
    This permits long documents to be processed without a full dense attention
    matrix over every input token. It does NOT make the model immune to missed
    attacks; training and evaluation on long-range attacks remain essential.
    """
    def __init__(self, config: OSNNConfig):
        super().__init__()
        self.config = config.validate()
        c = config
        self.token_embedding = nn.Embedding(c.vocab_size, c.d_model)
        self.local_pos_embedding = nn.Embedding(c.chunk_tokens, c.d_model)
        local_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=c.d_model * c.ff_multiplier,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.local_encoder = nn.TransformerEncoder(
            local_layer, num_layers=c.n_local_layers,
            enable_nested_tensor=False
        )
        self.local_norm = nn.LayerNorm(c.d_model)
        global_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=c.d_model * c.ff_multiplier,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(
            global_layer, num_layers=c.n_global_layers,
            enable_nested_tensor=False
        )
        self.global_norm = nn.LayerNorm(c.d_model)
        self.classifier = nn.Sequential(
            nn.Linear(c.d_model, c.d_model // 2),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.d_model // 2, c.num_labels),
        )
        self.chunk_classifier = nn.Linear(c.d_model, c.num_labels)
        self.mil_fusion_weight = float(c.mil_fusion_weight)
        self.gradient_checkpointing = bool(c.gradient_checkpointing)
        self.advanced = c.architecture_version >= 2
        if self.advanced:
            self.agent_encoder = AgentGraphTemporalEncoder(
                input_dim=c.agent_event_dim, d_model=c.d_model, heads=c.n_heads,
                layers=c.behavior_layers, dropout=c.dropout,
            )
            self.modality_projection = nn.Sequential(
                nn.Linear(c.modality_feature_dim, c.d_model),
                nn.LayerNorm(c.d_model), nn.GELU(),
            )
            self.context_fusion = CrossModalContextFusion(c.d_model, c.n_heads, c.dropout)
            self.expert_router = SparseMixtureOfExperts(
                c.d_model, c.num_experts, c.expert_top_k, c.dropout,
            )
            self.severity_head = nn.Sequential(
                nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.d_model // 2),
                nn.GELU(), nn.Dropout(c.dropout), nn.Linear(c.d_model // 2, c.severity_classes),
            )
            self.ood_head = nn.Sequential(
                nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.d_model // 4),
                nn.GELU(), nn.Linear(c.d_model // 4, 1),
            )
            self.contrastive_projection = nn.Sequential(
                nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.d_model // 2),
                nn.GELU(), nn.Linear(c.d_model // 2, 128),
            )
        if c.architecture_version >= 3:
            self.provenance_encoder = RelationalProvenanceEncoder(
                input_dim=c.provenance_node_dim, d_model=c.d_model, heads=c.n_heads,
                layers=c.behavior_layers, num_relations=c.provenance_relation_types,
                dropout=c.dropout,
            )
            self.open_set_detector = OpenSetDetector(c.d_model, c.open_set_embedding_dim)
        if c.architecture_version >= 4:
            self.directed_agent_encoder = DirectedTemporalRelationalEncoder(
                input_dim=c.agent_event_dim, d_model=c.d_model, heads=c.n_heads,
                layers=c.behavior_layers, num_relations=c.agent_relation_types, dropout=c.dropout,
            )
            self.hierarchical_router = HierarchicalSparseMoE(
                c.d_model, specialists_per_task=c.hierarchical_specialists_per_task,
                task_top_k=c.hierarchical_task_top_k,
                specialist_top_k=c.hierarchical_specialist_top_k, dropout=c.dropout,
            )
            self.vision_encoder = VisionEncoder(
                c.d_model, patch_size=c.vision_patch_size, max_patches=c.max_image_patches,
            )
            self.audio_encoder = AudioEncoder(c.d_model, max_samples=c.max_audio_samples)
            self.video_encoder = VideoEncoder(
                c.d_model, vision_patch_size=c.vision_patch_size, max_frames=c.max_video_frames,
                max_patches_per_frame=min(c.max_image_patches, 256),
                temporal_layers=max(1, c.behavior_layers), heads=c.n_heads, dropout=c.dropout,
            )
            self.conflict_head = CrossModalConflictHead(c.d_model, c.dropout)
            if c.pretrained_backbone_name:
                self.pretrained_backbone = MultilingualPretrainedEncoder(
                    c.pretrained_backbone_name, projection_dim=c.d_model,
                    revision=c.pretrained_backbone_revision,
                    local_files_only=c.pretrained_backbone_local_files_only,
                    fine_tune_mode=c.pretrained_backbone_fine_tune_mode,
                    unfreeze_last_n=c.pretrained_backbone_unfreeze_last_n,
                    hidden_size=c.pretrained_backbone_hidden_size,
                )
                self.pretrained_fusion_gate = nn.Sequential(
                    nn.Linear(c.d_model * 2, c.d_model), nn.Sigmoid(),
                )
                self.pretrained_fusion_norm = nn.LayerNorm(c.d_model)
            else:
                self.pretrained_backbone = None

    def _run_encoder(self, encoder: nn.TransformerEncoder, hidden: torch.Tensor,
                     key_padding_mask: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            # Recompute each Transformer layer during backward instead of retaining
            # all layer activations. State-dict names and inference behavior are unchanged.
            from torch.utils.checkpoint import checkpoint
            for layer in encoder.layers:
                hidden = checkpoint(layer, hidden, src_key_padding_mask=key_padding_mask,
                                    use_reentrant=False)
            if encoder.norm is not None:
                hidden = encoder.norm(hidden)
            return hidden
        return encoder(hidden, src_key_padding_mask=key_padding_mask)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _encode_chunks(self, token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]):
        c = self.config
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        batch, seq_len = token_ids.shape
        if batch == 0:
            raise ValueError("Empty batch: provide at least one example.")
        if token_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("token_ids must use an integer tensor dtype")
        if token_ids.numel() and (int(token_ids.min()) < 0 or int(token_ids.max()) >= c.vocab_size):
            raise ValueError(f"token IDs must be in [0, {c.vocab_size - 1}]")
        if attention_mask is not None:
            if attention_mask.shape != token_ids.shape:
                raise ValueError("attention_mask must have the same shape as token_ids")
            if attention_mask.device != token_ids.device:
                raise ValueError("attention_mask and token_ids must be on the same device")
            if attention_mask.dtype != torch.bool:
                if attention_mask.is_floating_point() and not torch.isfinite(attention_mask).all():
                    raise ValueError("attention_mask must contain only finite 0/1 values")
                if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                    raise ValueError("attention_mask must contain only 0/1 values")
        if seq_len > c.max_context_tokens:
            raise ValueError(
                f"Input has {seq_len} tokens, exceeding configured max_context_tokens="
                f"{c.max_context_tokens}. Increase config or split upstream."
            )
        # Pad to complete chunks; padding positions are masked.
        chunk_size = c.chunk_tokens
        n_chunks = (seq_len + chunk_size - 1) // chunk_size
        padded_len = n_chunks * chunk_size
        if padded_len > seq_len:
            token_ids = torch.nn.functional.pad(token_ids, (0, padded_len - seq_len), value=0)
            if attention_mask is None:
                attention_mask = torch.ones((batch, seq_len), device=token_ids.device, dtype=torch.long)
            attention_mask = torch.nn.functional.pad(attention_mask, (0, padded_len - seq_len), value=0)
        elif attention_mask is None:
            attention_mask = torch.ones_like(token_ids)

        ids = token_ids.view(batch, n_chunks, chunk_size)
        masks = attention_mask.view(batch, n_chunks, chunk_size).bool()
        ids = ids.reshape(batch * n_chunks, chunk_size)
        masks = masks.reshape(batch * n_chunks, chunk_size)

        positions = torch.arange(chunk_size, device=token_ids.device).unsqueeze(0)
        x = self.token_embedding(ids) + self.local_pos_embedding(positions)
        # True means ignore for PyTorch key_padding_mask.
        # A chunk made only of padding would give a fully masked attention row (NaN after softmax).
        # Keep position 0 visible to the encoder; pooling below still ignores padding.
        attend = masks.clone()
        attend[:, 0] = True
        x = self._run_encoder(self.local_encoder, x, ~attend)
        x = self.local_norm(x)

        # Masked mean pooling; avoid dividing by zero for empty chunks.
        weights = masks.unsqueeze(-1).to(x.dtype)
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        chunk_logits = self.chunk_classifier(pooled).view(batch, n_chunks, -1)
        pooled = pooled.view(batch, n_chunks, -1)

        chunk_valid = masks.view(batch, n_chunks, chunk_size).any(dim=-1)
        return pooled, chunk_logits, chunk_valid

    def forward(self, token_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                agent_events: Optional[torch.Tensor] = None,
                event_mask: Optional[torch.Tensor] = None,
                event_adjacency: Optional[torch.Tensor] = None,
                modality_features: Optional[torch.Tensor] = None,
                modality_mask: Optional[torch.Tensor] = None,
                provenance_node_features: Optional[torch.Tensor] = None,
                provenance_edge_index: Optional[torch.Tensor] = None,
                provenance_edge_types: Optional[torch.Tensor] = None,
                provenance_node_mask: Optional[torch.Tensor] = None,
                provenance_edge_mask: Optional[torch.Tensor] = None,
                agent_edge_index: Optional[torch.Tensor] = None,
                agent_edge_types: Optional[torch.Tensor] = None,
                agent_edge_mask: Optional[torch.Tensor] = None,
                agent_timestamps: Optional[torch.Tensor] = None,
                agent_timestamp_mask: Optional[torch.Tensor] = None,
                raw_images: Optional[torch.Tensor] = None,
                raw_audio: Optional[torch.Tensor] = None,
                raw_video_frames: Optional[torch.Tensor] = None,
                pretrained_input_ids: Optional[torch.Tensor] = None,
                pretrained_attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Returns logits, not calibrated probabilities.
        token_ids: [batch, sequence]
        attention_mask: 1 for real tokens, 0 for padding
        """
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        if token_ids.shape[1] == 0:
            raise ValueError("Empty input: nothing to score.")
        chunks, chunk_logits, chunk_valid = self._encode_chunks(token_ids, attention_mask)
        # Global sequence length is number of chunks, not number of tokens.
        # Chunk 0 stays visible to the global encoder so no attention row is fully masked (NaN).
        chunk_attend = chunk_valid.clone()
        chunk_attend[:, 0] = True
        global_x = self._run_encoder(self.global_encoder, chunks, ~chunk_attend)
        global_x = self.global_norm(global_x)
        valid = chunk_valid.unsqueeze(-1).to(global_x.dtype)
        document_vector = (global_x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        pretrained_tokens = None
        if self.config.architecture_version >= 4:
            if self.pretrained_backbone is not None:
                if pretrained_input_ids is None or pretrained_attention_mask is None:
                    raise ValueError("configured pretrained backbone requires pretrained_input_ids and pretrained_attention_mask")
                if pretrained_input_ids.device != token_ids.device or pretrained_attention_mask.device != token_ids.device:
                    raise ValueError("pretrained backbone inputs and token_ids must share a device")
                pretrained_tokens, pretrained_vector = self.pretrained_backbone(
                    pretrained_input_ids, pretrained_attention_mask
                )
                gate = self.pretrained_fusion_gate(torch.cat([document_vector, pretrained_vector], dim=-1))
                document_vector = self.pretrained_fusion_norm(
                    document_vector + gate * pretrained_vector
                )
            elif pretrained_input_ids is not None or pretrained_attention_mask is not None:
                raise ValueError("pretrained inputs supplied but no pretrained backbone is configured")
        expert_balance_loss = document_vector.new_zeros(())
        severity_logits = None
        ood_logits = None
        if self.advanced:
            event_tokens = None
            encoded_event_mask = None
            if agent_events is not None:
                if agent_events.ndim != 3 or agent_events.shape[0] != token_ids.shape[0]:
                    raise ValueError("agent_events must have shape [batch, events, agent_event_dim]")
                if agent_events.shape[-1] != self.config.agent_event_dim:
                    raise ValueError(f"agent_events feature dimension must match config.agent_event_dim={self.config.agent_event_dim}")
                if agent_events.shape[1] > self.config.max_agent_events:
                    raise ValueError(f"agent_events exceeds max_agent_events={self.config.max_agent_events}")
                if agent_events.device != token_ids.device:
                    raise ValueError("agent_events and token_ids must be on the same device")
                if not torch.isfinite(agent_events).all():
                    raise ValueError("agent_events must contain only finite values")
                event_tokens, encoded_event_mask = self.agent_encoder(
                    agent_events, event_mask, event_adjacency
                )
                directed_inputs = (agent_edge_index, agent_edge_types, agent_edge_mask)
                if any(value is not None for value in directed_inputs):
                    if any(value is None for value in directed_inputs):
                        raise ValueError("agent_edge_index, agent_edge_types and agent_edge_mask must be supplied together")
                    has_directed_edges = agent_edge_index.shape[1] > 0
                    if (has_directed_edges or agent_timestamps is not None) and self.config.architecture_version < 4:
                        raise ValueError("directed temporal event graphs require architecture_version=4")
                    if agent_events.shape[1] > 0 and self.config.architecture_version >= 4 and (has_directed_edges or agent_timestamps is not None):
                        directed_tokens, directed_mask = self.directed_agent_encoder(
                            agent_events, encoded_event_mask, agent_edge_index, agent_edge_types,
                            agent_edge_mask, agent_timestamps, agent_timestamp_mask,
                        )
                        event_tokens = torch.cat([event_tokens, directed_tokens], dim=1)
                        encoded_event_mask = torch.cat([encoded_event_mask, directed_mask], dim=1)
                elif agent_timestamps is not None:
                    raise ValueError("agent_timestamps require directed event edges")
            elif (event_mask is not None or event_adjacency is not None or agent_edge_index is not None
                  or agent_edge_types is not None or agent_edge_mask is not None or agent_timestamps is not None
                  or agent_timestamp_mask is not None):
                raise ValueError("event graph inputs require agent_events")

            modality_tokens = None
            encoded_modality_mask = None
            if modality_features is not None:
                if modality_features.ndim != 3 or modality_features.shape[0] != token_ids.shape[0]:
                    raise ValueError("modality_features must have shape [batch, modalities, feature_dim]")
                if modality_features.shape[-1] != self.config.modality_feature_dim:
                    raise ValueError(f"modality feature dimension must be {self.config.modality_feature_dim}")
                if modality_features.shape[1] > self.config.max_modality_tokens:
                    raise ValueError(f"modality_features exceeds max_modality_tokens={self.config.max_modality_tokens}")
                if modality_features.device != token_ids.device:
                    raise ValueError("modality_features and token_ids must be on the same device")
                if not torch.isfinite(modality_features).all():
                    raise ValueError("modality_features must contain only finite values")
                if modality_mask is None:
                    encoded_modality_mask = torch.ones(
                        modality_features.shape[:2], dtype=torch.bool, device=modality_features.device
                    )
                else:
                    if modality_mask.shape != modality_features.shape[:2]:
                        raise ValueError("modality_mask must have shape [batch, modalities]")
                    if modality_mask.dtype != torch.bool:
                        if modality_mask.is_floating_point() and not torch.isfinite(modality_mask).all():
                            raise ValueError("modality_mask must contain finite 0/1 values")
                        if not torch.all((modality_mask == 0) | (modality_mask == 1)):
                            raise ValueError("modality_mask must contain only 0/1 values")
                    encoded_modality_mask = modality_mask.to(device=modality_features.device, dtype=torch.bool)
                modality_tokens = self.modality_projection(modality_features)
            elif modality_mask is not None:
                raise ValueError("modality_mask requires modality_features")

            raw_representations = {"text": document_vector}
            raw_present = {"text": torch.ones(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)}
            raw_tokens = []
            raw_masks = []
            if self.config.architecture_version >= 4:
                for input_tensor, encoder, name in (
                    (raw_images, self.vision_encoder, "image"),
                    (raw_audio, self.audio_encoder, "audio"),
                    (raw_video_frames, self.video_encoder, "video"),
                ):
                    if input_tensor is not None:
                        tokens, pooled = encoder(input_tensor)
                        if tokens.shape[0] != token_ids.shape[0] or tokens.device != token_ids.device:
                            raise ValueError(f"raw {name} input batch/device must match token_ids")
                        raw_tokens.append(tokens)
                        raw_masks.append(torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device))
                        raw_representations[name] = pooled
                        raw_present[name] = torch.ones(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
                    else:
                        raw_representations[name] = torch.zeros_like(document_vector)
                        raw_present[name] = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
                for name in ("image", "audio", "video"):
                    raw_representations.setdefault(name, torch.zeros_like(document_vector))
                    raw_present.setdefault(name, torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device))
            if raw_tokens:
                raw_concat = torch.cat(raw_tokens, dim=1)
                raw_mask = torch.cat(raw_masks, dim=1)
                if modality_tokens is None:
                    modality_tokens, encoded_modality_mask = raw_concat, raw_mask
                else:
                    modality_tokens = torch.cat([modality_tokens, raw_concat], dim=1)
                    encoded_modality_mask = torch.cat([encoded_modality_mask, raw_mask], dim=1)

            provenance_tokens = None
            provenance_summary = None
            if self.config.architecture_version >= 3:
                provenance_inputs = (
                    provenance_node_features, provenance_edge_index, provenance_edge_types,
                    provenance_node_mask, provenance_edge_mask,
                )
                if any(value is not None for value in provenance_inputs):
                    if any(value is None for value in provenance_inputs):
                        raise ValueError("all provenance graph tensors must be provided together")
                    if provenance_node_features.shape[0] != token_ids.shape[0]:
                        raise ValueError("provenance graph batch dimension must match token_ids")
                    if provenance_node_features.shape[-1] != self.config.provenance_node_dim:
                        raise ValueError(
                            f"provenance node feature dimension must be {self.config.provenance_node_dim}"
                        )
                    if provenance_node_features.shape[1] > self.config.max_provenance_nodes:
                        raise ValueError(
                            f"provenance graph exceeds max_provenance_nodes={self.config.max_provenance_nodes}"
                        )
                    if provenance_node_features.device != token_ids.device:
                        raise ValueError("provenance graph tensors and token_ids must share a device")
                    provenance_tokens, provenance_mask, provenance_summary = self.provenance_encoder(
                        provenance_node_features, provenance_edge_index, provenance_edge_types,
                        provenance_node_mask, provenance_edge_mask,
                    )
                    if event_tokens is None:
                        event_tokens, encoded_event_mask = provenance_tokens, provenance_mask
                    else:
                        event_tokens = torch.cat((event_tokens, provenance_tokens), dim=1)
                        encoded_event_mask = torch.cat((encoded_event_mask, provenance_mask), dim=1)
            fused_vector = self.context_fusion(
                document_vector, event_tokens, encoded_event_mask,
                modality_tokens, encoded_modality_mask,
            )
            routed_vector, expert_balance_loss, expert_probabilities = self.expert_router(fused_vector)
            hierarchical_routing = None
            if self.config.architecture_version >= 4:
                routed_vector, hierarchy_balance, hierarchical_routing = self.hierarchical_router(routed_vector)
                expert_balance_loss = expert_balance_loss + hierarchy_balance
            document_logits = self.classifier(routed_vector)
            severity_logits = self.severity_head(routed_vector)
            ood_logits = self.ood_head(routed_vector).squeeze(-1)
            contrastive_embeddings = torch.nn.functional.normalize(
                self.contrastive_projection(routed_vector).float(), dim=-1
            )
        else:
            document_logits = self.classifier(document_vector)
            routed_vector = document_vector
            expert_probabilities = None
            hierarchical_routing = None
            contrastive_embeddings = None
        # Multiple-instance learning: document labels supervise a smooth
        # log-mean-exp over valid chunk logits. This gives chunk_classifier a
        # real gradient without falsely copying the document label to every
        # chunk. Subtracting log(valid_count) controls document-length bias.
        if self.mil_fusion_weight > 0.0:
            valid_count = chunk_valid.sum(dim=1, keepdim=True).clamp_min(1)
            floor = torch.finfo(chunk_logits.dtype).min
            masked_chunk_logits = chunk_logits.masked_fill(~chunk_valid.unsqueeze(-1), floor)
            mil_logits = torch.logsumexp(masked_chunk_logits, dim=1) - valid_count.to(
                chunk_logits.dtype
            ).log()
            has_valid = chunk_valid.any(dim=1, keepdim=True)
            mil_logits = torch.where(has_valid, mil_logits, document_logits)
            logits = (1.0 - self.mil_fusion_weight) * document_logits + self.mil_fusion_weight * mil_logits
        else:
            # Compatibility path for checkpoints produced before MIL training.
            mil_logits = document_logits
            logits = document_logits
        result = {
            "logits": logits,
            "document_logits": document_logits,
            "mil_logits": mil_logits,
            "chunk_logits": chunk_logits,
            "chunk_mask": chunk_valid,
            "expert_balance_loss": expert_balance_loss,
        }
        if self.advanced:
            result["severity_logits"] = severity_logits
            result["ood_logits"] = ood_logits
            result["expert_probabilities"] = expert_probabilities
            result["document_embedding"] = routed_vector
            result["contrastive_embeddings"] = contrastive_embeddings
            if self.config.architecture_version >= 4:
                result["hierarchical_routing"] = hierarchical_routing
                if raw_tokens:
                    conflict_logits, conflict_mask = self.conflict_head(raw_representations, raw_present)
                    result["conflict_logits"] = conflict_logits
                    result["conflict_mask"] = conflict_mask
        if self.config.architecture_version >= 3:
            open_set_output = self.open_set_detector(routed_vector, document_logits, ood_logits)
            result.update(open_set_output)
            result["provenance_embedding"] = provenance_summary
            result["svdd_center_initialized"] = self.open_set_detector.svdd.center_initialized
            result["mahalanobis_fitted"] = self.open_set_detector.mahalanobis.fitted
            result["open_set_ready"] = self.open_set_detector.fusion_ready()
            result["open_set_decision_ready"] = self.open_set_detector.decision_ready()
        return result

    @torch.no_grad()
    def predict(self, token_ids, attention_mask=None, thresholds=None):
        self.eval()
        out = self(token_ids, attention_mask)
        probs = torch.sigmoid(out["logits"])
        if thresholds is None:
            thresholds = torch.full_like(probs, 0.5)
        else:
            thresholds = torch.as_tensor(thresholds, device=probs.device, dtype=probs.dtype)
        out["probabilities"] = probs
        out["predictions"] = probs >= thresholds
        if self.config.architecture_version >= 3:
            out["open_set_ready"] = self.open_set_detector.fusion_ready()
            out["open_set_decision_ready"] = self.open_set_detector.decision_ready()
            out["open_set_score"] = out["open_set_logits"]
            if out["open_set_decision_ready"]:
                out["open_set_state"] = torch.where(
                    out["open_set_flagged"],
                    torch.ones_like(out["open_set_flagged"], dtype=torch.int64),
                    torch.zeros_like(out["open_set_flagged"], dtype=torch.int64),
                )
            else:
                # 2 means review-required; never collapse an unfitted detector to clean.
                out["open_set_state"] = torch.full_like(
                    out["open_set_flagged"], 2, dtype=torch.int64
                )
        return out
