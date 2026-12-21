"""OSNN-X architecture v5 model: hierarchical long-context text core + modality branches + deep fusion +
unified MoE + security heads. v1-v4 code in osnn/model.py is untouched."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from ..advanced import AgentGraphTemporalEncoder
from ..config import OSNNConfig
from ..layers import BlockConfig, CrossAttentionBlock, make_norm
from ..layers.audio import AudioEncoderV5
from ..layers.fusion import MODALITIES, CrossModalConflictModule, DeepFusionEngine
from ..layers.graphs import GraphEncoderV5, agent_relation_classes, provenance_relation_classes
from ..layers.moe import HierarchicalMoE, ModalityMoE, OutputRouter, SparseMoE
from ..layers.video import VideoEncoderV5
from ..layers.vision import PretrainedVisionAdapter, VisionEncoderV5
from ..open_set import OpenSetDetector
from ..provenance import NODE_TYPES
from .config import OSNNV5Options
from .heads import SecurityHeads
from .text import (DeepLocalEncoder, EvidenceSelector, GlobalEncoder, HierarchicalLevels, V5Embeddings,
                   make_chunks)

METADATA_ARGS = {"token_type_ids": "token_type", "segment_ids": "segment", "source_ids": "source",
                 "language_ids": "language", "trust_ids": "trust", "provenance_ids": "provenance"}
TASK_GROUPS = 5


class OSNNSecurityModelV5(nn.Module):
    """Hierarchical long-context, multimodal security model (architecture_version=5).

    Text is chunked, deeply encoded, summarised at several scales (keeping token-level evidence) and reasoned
    over by a global encoder whose geometry comes from absolute document offsets. Raw image/audio/video, agent
    and provenance graphs, and extraction evidence form separate token streams that a perceiver-style fusion
    engine reads and writes bidirectionally. Conflicts re-enter the decision path. Routing is a unified
    sparse/hierarchical MoE."""

    def __init__(self, config: OSNNConfig, backbone: nn.Module | None = None,
                 vision_backbone: nn.Module | None = None):
        super().__init__()
        if config.architecture_version != 5:
            raise ValueError("OSNNSecurityModelV5 requires architecture_version=5")
        self.config = config.validate()
        c = self.config
        self.opts = OSNNV5Options.from_dict(c.v5).validate(c)
        o, d, heads = self.opts, c.d_model, c.n_heads
        self.canonical = o.text_input_mode == "pretrained_canonical"
        self.pad_id = int(c.pretrained_backbone_pad_token_id) if self.canonical else 0
        if self.canonical:
            if backbone is None:
                from ..backbones import MultilingualPretrainedEncoder
                backbone = MultilingualPretrainedEncoder(
                    c.pretrained_backbone_name, projection_dim=d, revision=c.pretrained_backbone_revision,
                    local_files_only=c.pretrained_backbone_local_files_only,
                    fine_tune_mode=c.pretrained_backbone_fine_tune_mode,
                    unfreeze_last_n=c.pretrained_backbone_unfreeze_last_n, hidden_size=c.pretrained_backbone_hidden_size)
            self.pretrained_backbone = backbone
        elif backbone is not None:
            raise ValueError("a backbone can only be supplied with text_input_mode='pretrained_canonical'")
        else:
            self.pretrained_backbone = None
        # ---- text ------------------------------------------------------------------------------
        self.embeddings = V5Embeddings(c, o)
        self.local_encoder = DeepLocalEncoder(c, o)
        self.levels = HierarchicalLevels(d, list(o.scale_windows), o.norm)
        self.evidence = EvidenceSelector(d, o.evidence_tokens)
        self.global_encoder = GlobalEncoder(c, o)
        self.chunk_classifier = nn.Linear(d, c.num_labels)
        self.level_heads = nn.ModuleList(nn.Linear(d, c.num_labels) for _ in o.scale_windows)
        self.mil_fusion_weight = float(c.mil_fusion_weight)
        # ---- modality branches -------------------------------------------------------------------
        mods = set(o.modalities)
        self.vision = self.audio = self.video = self.agent_graph = self.prov_graph = self.extraction_proj = None
        if "image" in mods:
            if vision_backbone is not None or o.vision_backbone_name:
                if not o.vision_backbone_hidden:
                    raise ValueError("vision_backbone_hidden must be set to use a pretrained vision backbone")
                self.vision = PretrainedVisionAdapter(
                    d, heads, o.vision_backbone_hidden, backbone=vision_backbone, name=o.vision_backbone_name or None,
                    revision=o.vision_backbone_revision or None, region_grid=o.vision_region_grid,
                    global_tokens=o.vision_global_tokens, norm=o.norm)
            else:
                self.vision = VisionEncoderV5(
                    d, heads, tuple(o.vision_stage_layers), c.vision_patch_size, 3, o.vision_global_tokens,
                    o.vision_region_grid, c.max_image_patches * c.vision_patch_size ** 2, o.vision_dense_limit,
                    norm=o.norm, ffn=o.ffn, expansion=2.0, dropout=c.dropout)
        if "audio" in mods:
            bound = int(o.audio_segment_seconds * o.audio_sample_rate) * o.audio_max_segments
            self.audio = AudioEncoderV5(
                d, heads, o.audio_layers, o.audio_sample_rate, o.audio_n_mels, o.audio_conv_kernel,
                o.audio_segment_seconds, o.audio_max_segments, o.audio_tokens_per_segment, o.norm, o.ffn, 2.0,
                c.dropout, max_samples=min(c.max_audio_samples, bound))
        if "video" in mods:
            self.video = VideoEncoderV5(
                d, heads, o.video_spatial_layers, o.video_temporal_layers, c.vision_patch_size, o.video_region_grid,
                o.video_scene_tokens, o.video_motion, o.video_factorized, c.max_video_frames, o.video_time_unit,
                o.norm, o.ffn, 2.0, c.dropout, max_pixels=min(c.max_image_patches, 256) * c.vision_patch_size ** 2)
        if "agent" in mods:
            if len(agent_relation_classes()) != c.agent_relation_types:
                raise ValueError("agent_relation_types does not match the agent relation vocabulary")
            self.agent_graph = GraphEncoderV5(
                c.agent_event_dim, d, heads, c.behavior_layers, agent_relation_classes(), c.dropout, o.norm, o.ffn,
                2.0, o.graph_causal_hops, o.graph_temporal_layers, o.graph_latents, 1.0, o.layerscale_init)
            self.agent_event_score = nn.Linear(d, 1)
            if o.agent_mode != "directed_only":
                self.legacy_agent = AgentGraphTemporalEncoder(c.agent_event_dim, d, heads, c.behavior_layers, c.dropout)
                if o.agent_mode == "directed_main_legacy_aux":
                    self.legacy_proj = nn.Linear(d, d, bias=False)
                    self.legacy_gate = nn.Parameter(torch.tensor(-1.0))
                else:
                    self.legacy_cross = CrossAttentionBlock(BlockConfig(d, heads, rope=False, qk_norm=True,
                                                                        norm=o.norm, ffn_kind=o.ffn).validate())
        if "provenance" in mods:
            if len(provenance_relation_classes()) != c.provenance_relation_types:
                raise ValueError("provenance_relation_types does not match the provenance relation vocabulary")
            self.prov_graph = GraphEncoderV5(
                c.provenance_node_dim, d, heads, c.behavior_layers, provenance_relation_classes(), c.dropout, o.norm,
                o.ffn, 2.0, o.graph_causal_hops, o.graph_temporal_layers, o.graph_latents, 1000.0, o.layerscale_init)
            self.prov_node_score = nn.Linear(d, 1)
        if "extraction" in mods:
            self.extraction_proj = nn.Sequential(nn.Linear(c.modality_feature_dim, d), make_norm(o.norm, d), nn.GELU())
        # ---- fusion, conflict, MoE, heads ------------------------------------------------------------
        self.fusion = DeepFusionEngine(d, heads, o.fusion_layers, o.fusion_latents, o.modality_dropout, o.norm, o.ffn,
                                       2.0, c.dropout)
        self.conflict = CrossModalConflictModule(d, c.dropout, o.norm) if "conflict" in o.heads else None
        levels = set(o.moe_levels)
        kw = dict(expansion=o.moe_expansion, ffn_kind=o.ffn, capacity_factor=o.moe_capacity_factor)
        self.chunk_moe = SparseMoE(d, c.num_experts, c.expert_top_k, name="chunk", **kw) if "chunk" in levels else None
        self.modality_moe = ModalityMoE(d, len(MODALITIES), c.num_experts, c.expert_top_k, **kw) \
            if "modality" in levels else None
        self.doc_moe = HierarchicalMoE(
            d, TASK_GROUPS, c.hierarchical_specialists_per_task, c.hierarchical_task_top_k,
            c.hierarchical_specialist_top_k, o.moe_expansion, o.ffn, o.moe_capacity_factor, c.dropout) \
            if levels & {"task", "specialist"} else None
        w = self.mil_fusion_weight
        self.output_router = OutputRouter(d, 3, prior=[max(1.0 - w, 1e-3), max(w, 1e-3), 1e-3]) \
            if "output" in levels and w > 0 else None
        self.heads = SecurityHeads(c, o)
        self.open_set_detector = OpenSetDetector(d, c.open_set_embedding_dim)

    # ------------------------------------------------------------------ helpers
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _validate_text(self, token_ids, attention_mask):
        c = self.config
        if token_ids.ndim not in (2, 3):
            raise ValueError("token_ids must have shape [batch, sequence] or [batch, chunks, tokens]")
        if token_ids.shape[0] == 0 or token_ids.shape[1:].numel() == 0:
            raise ValueError("Empty input: nothing to score.")
        if token_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("token_ids must use an integer tensor dtype")
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= c.vocab_size:
            raise ValueError(f"token IDs must be in [0, {c.vocab_size - 1}]")
        if attention_mask is not None:
            if attention_mask.shape != token_ids.shape:
                raise ValueError("attention_mask must have the same shape as token_ids")
            if attention_mask.device != token_ids.device:
                raise ValueError("attention_mask and token_ids must be on the same device")
            if attention_mask.dtype != torch.bool and not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0/1 values")
        if token_ids.ndim == 2 and token_ids.shape[1] > c.max_context_tokens:
            raise ValueError(f"Input has {token_ids.shape[1]} tokens, exceeding configured "
                             f"max_context_tokens={c.max_context_tokens}. Increase config or split upstream.")

    @staticmethod
    def _stream(tokens, valid, present, uncertainty, summary=None):
        w = valid.unsqueeze(-1).to(tokens.dtype)
        if summary is None:       # graph streams pass their learned graph vector; others use the masked mean
            summary = (tokens * w).sum(1) / w.sum(1).clamp_min(1.0)
        return {"tokens": torch.cat([summary.unsqueeze(1), tokens], 1),
                "valid": torch.cat([torch.ones_like(valid[:, :1]), valid], 1),
                "present": present, "uncertainty": uncertainty}

    def _agent(self, events, event_mask, adjacency, edge_index, edge_types, edge_mask, timestamps, ts_mask, evidence):
        c, o = self.config, self.opts
        if events.ndim != 3 or events.shape[1] > c.max_agent_events or events.shape[-1] != c.agent_event_dim:
            raise ValueError(f"agent_events must be [batch, <= {c.max_agent_events}, {c.agent_event_dim}]")
        B, N, _ = events.shape
        em = torch.ones((B, N), dtype=torch.bool, device=events.device) if event_mask is None else event_mask.bool()
        if edge_index is None:
            edge_index = torch.zeros((B, 0, 2), dtype=torch.long, device=events.device)
            edge_types = torch.zeros((B, 0), dtype=torch.long, device=events.device)
            edge_mask = torch.zeros((B, 0), dtype=torch.bool, device=events.device)
        out = self.agent_graph(events, em, edge_index, edge_types, edge_mask.bool(), timestamps,
                               None if timestamps is None else ts_mask, evidence)
        nodes, gv = out["nodes"], out["graph_vector"]
        if o.agent_mode != "directed_only":
            legacy, _ = self.legacy_agent(events, em, adjacency)
            if o.agent_mode == "directed_main_legacy_aux":
                delta = torch.sigmoid(self.legacy_gate) * self.legacy_proj(legacy)
            else:
                pair = (em.unsqueeze(2) & em.unsqueeze(1)).unsqueeze(1)
                delta = self.legacy_cross(nodes, legacy, allowed=pair, valid_q=em) - nodes
            nodes = nodes + delta
            w = em.unsqueeze(-1).to(nodes.dtype)
            gv = gv + (delta * w).sum(1) / w.sum(1).clamp_min(1.0)
        nodes = nodes * em.unsqueeze(-1).to(nodes.dtype)
        return nodes, em, gv, self.agent_event_score(nodes).squeeze(-1)

    def _provenance(self, feats, node_mask, edge_index, edge_types, edge_mask, evidence):
        c = self.config
        if feats.ndim != 3 or feats.shape[1] > c.max_provenance_nodes or feats.shape[-1] != c.provenance_node_dim:
            raise ValueError(f"provenance_node_features must be [batch, <= {c.max_provenance_nodes}, "
                             f"{c.provenance_node_dim}]")
        B, N, _ = feats.shape
        nm = torch.ones((B, N), dtype=torch.bool, device=feats.device) if node_mask is None else node_mask.bool()
        if edge_index is None:
            edge_index = torch.zeros((B, 0, 2), dtype=torch.long, device=feats.device)
            edge_types = torch.zeros((B, 0), dtype=torch.long, device=feats.device)
            edge_mask = torch.zeros((B, 0), dtype=torch.bool, device=feats.device)
        base = len(NODE_TYPES)
        conf, rel_t, missing = feats[..., base + 5], feats[..., base + 6], feats[..., base + 7]
        if evidence is None and edge_index.shape[1]:   # evidence of an edge = weaker of its two endpoints' extraction
            rows = torch.arange(B, device=feats.device).unsqueeze(1)
            src, dst = edge_index[..., 0].long().clamp(0, N - 1), edge_index[..., 1].long().clamp(0, N - 1)
            evidence = torch.minimum(conf[rows, src], conf[rows, dst]).clamp(1e-3, 1.0)
        out = self.prov_graph(feats, nm, edge_index.long(), edge_types.long(), edge_mask.bool(), rel_t,
                              (missing < 0.5), evidence)
        nodes = out["nodes"]
        w = nm.float()
        unc = 1.0 - (conf * w).sum(1) / w.sum(1).clamp_min(1.0)
        return nodes, nm, out["graph_vector"], self.prov_node_score(nodes).squeeze(-1), unc, out["dropped_edges"]

    # ------------------------------------------------------------------ forward
    def forward(self, token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                agent_events: Optional[torch.Tensor] = None, event_mask: Optional[torch.Tensor] = None,
                event_adjacency: Optional[torch.Tensor] = None, modality_features: Optional[torch.Tensor] = None,
                modality_mask: Optional[torch.Tensor] = None, provenance_node_features: Optional[torch.Tensor] = None,
                provenance_edge_index: Optional[torch.Tensor] = None, provenance_edge_types: Optional[torch.Tensor] = None,
                provenance_node_mask: Optional[torch.Tensor] = None, provenance_edge_mask: Optional[torch.Tensor] = None,
                agent_edge_index: Optional[torch.Tensor] = None, agent_edge_types: Optional[torch.Tensor] = None,
                agent_edge_mask: Optional[torch.Tensor] = None, agent_timestamps: Optional[torch.Tensor] = None,
                agent_timestamp_mask: Optional[torch.Tensor] = None, raw_images: Optional[torch.Tensor] = None,
                raw_audio: Optional[torch.Tensor] = None, raw_video_frames: Optional[torch.Tensor] = None,
                pretrained_input_ids: Optional[torch.Tensor] = None,
                pretrained_attention_mask: Optional[torch.Tensor] = None, *,
                position_offset=None, chunk_offsets=None, token_type_ids=None, segment_ids=None, source_ids=None,
                language_ids=None, trust_ids=None, provenance_ids=None, agent_edge_evidence=None,
                provenance_edge_evidence=None, image_valid_hw=None, image_present=None, audio_lengths=None,
                audio_source_lengths=None, video_timestamps=None, video_frame_mask=None, video_duration=None) -> Dict[str, torch.Tensor]:
        c, o = self.config, self.opts
        # an input that this profile cannot process must fail loudly, never be dropped (no silent "clean" verdicts)
        for value, branch, name, active in (
                (raw_images, "image", "raw_images", self.vision), (raw_audio, "audio", "raw_audio", self.audio),
                (raw_video_frames, "video", "raw_video_frames", self.video),
                (agent_events if agent_events is not None and agent_events.shape[1] > 0 else None, "agent",
                 "agent_events", self.agent_graph),
                (provenance_node_features if provenance_node_features is not None
                 and provenance_node_features.shape[1] > 0 else None, "provenance", "provenance_node_features",
                 self.prov_graph),
                (modality_features if modality_features is not None and modality_features.shape[1] > 0 else None,
                 "extraction", "modality_features", self.extraction_proj)):
            if value is not None and active is None:
                raise ValueError(f"{name} was supplied but the '{branch}' branch is disabled in this v5 profile "
                                 f"(v5.modalities); refusing to ignore evidence")
        if pretrained_input_ids is not None or pretrained_attention_mask is not None:
            raise ValueError("v5 never mixes two tokenizations: token_ids are the only text input "
                             "(pretrained_canonical mode uses the pretrained tokenizer ids directly)")
        self._validate_text(token_ids, attention_mask)
        supplied = dict(token_type_ids=token_type_ids, segment_ids=segment_ids, source_ids=source_ids,
                        language_ids=language_ids, trust_ids=trust_ids, provenance_ids=provenance_ids)
        meta = {METADATA_ARGS[k]: v for k, v in supplied.items() if v is not None}
        ch = make_chunks(token_ids, attention_mask, c.chunk_tokens, o.chunk_stride, meta, position_offset,
                         chunk_offsets, pad_id=self.pad_id)
        B, C, T = ch.ids.shape
        dev = ch.ids.device
        if C > o.max_chunks:
            raise ValueError(f"input has {C} chunks, above max_chunks={o.max_chunks}")
        if int(ch.offsets.min()) < 0 or int(ch.offsets.max()) + T > (1 << 31):
            raise ValueError("absolute chunk offsets must lie in [0, 2**31) (scanner windows may start anywhere "
                             "in a long document; max_context_tokens bounds one window, not the document)")
        flat = lambda t: t.reshape(B * C, *t.shape[2:])
        ids, valid, index = flat(ch.ids), flat(ch.valid), flat(ch.token_index)
        offsets = ch.offsets
        if o.global_position_mode == "none":     # ablation: remove every source of absolute / chunk position
            index, offsets = torch.zeros_like(index), torch.zeros_like(offsets)
        semantic = None
        if self.canonical:
            backbone_mask = valid.clone()
            backbone_mask[:, 0] = True  # keep one visible key per row; outputs of empty chunks are zeroed
            semantic, _ = self.pretrained_backbone(ids, backbone_mask.long())
        x = self.embeddings(ids, valid, index, {k: flat(v) for k, v in ch.meta.items()}, semantic)
        h = self.local_encoder(x, valid)
        summary, levels = self.levels(h, valid)
        ev, ev_pos, ev_valid, token_scores = self.evidence(h, valid, index)
        k = ev.shape[1]
        g, doc, chunk_risk, global_flags = self.global_encoder(
            summary.view(B, C, -1), offsets, ch.chunk_valid, ev.view(B, C * k, -1),
            ev_pos.view(B, C * k), ev_valid.view(B, C * k))
        aux_terms = []
        if self.chunk_moe is not None:                       # level 3: chunk-granular sparse routing
            moe_out, aux = self.chunk_moe(g, ch.chunk_valid)
            g, _ = g + moe_out, aux_terms.append(aux)
        chunk_logits = self.chunk_classifier(g)
        level_out = {}
        for i, ((lv, lv_valid), head) in enumerate(zip(levels, self.level_heads)):
            level_out[f"level{i}_logits"] = head(lv).view(B, C, lv.shape[1], -1)
            level_out[f"level{i}_mask"] = lv_valid.view(B, C, lv.shape[1])
        # ---- modality streams ---------------------------------------------------------------------
        zeros2 = torch.zeros(B, 2, device=dev, dtype=doc.dtype)
        always = torch.ones(B, dtype=torch.bool, device=dev)
        streams = {"text": self._stream(torch.cat([doc.unsqueeze(1), g], 1),
                                        torch.cat([always.unsqueeze(1), ch.chunk_valid], 1), always, zeros2)}
        extra: dict = {}
        agent_vec = torch.zeros_like(doc)
        prov_vec = torch.zeros_like(doc)
        if raw_images is not None and self.vision is not None:
            img = self.vision(raw_images, image_valid_hw)
            present = always if image_present is None else image_present.bool()
            unc = torch.stack([torch.full((B,), float(img["resized"]), device=dev), torch.zeros(B, device=dev)], -1)
            streams["image"] = self._stream(img["tokens"], img["valid"], present, unc.to(doc.dtype))
            extra["region_scores"], extra["region_valid"] = img["region_scores"], img["region_valid"]
            extra["image_resized"] = torch.tensor(img["resized"], device=dev)
        if raw_audio is not None and self.audio is not None:
            aud = self.audio(raw_audio, audio_lengths, audio_source_lengths)
            present = aud["status"] != 2
            unc = torch.stack([1.0 - aud["coverage"], (aud["status"] == 2).float()], -1)
            streams["audio"] = self._stream(aud["tokens"], aud["valid"], present, unc.to(doc.dtype))
            extra["audio_segment_scores"], extra["audio_coverage"] = aud["segment_scores"], aud["coverage"]
            extra["audio_status"] = aud["status"]
        if raw_video_frames is not None and self.video is not None:
            vid = self.video(raw_video_frames, video_timestamps, video_frame_mask, video_duration)
            cov = vid["coverage"]
            unc = torch.stack([(1.0 - cov[:, 0]) if video_duration is not None else torch.full((B,), 0.5, device=dev),
                               cov[:, 4]], -1)
            streams["video"] = self._stream(vid["tokens"], vid["valid"], vid["frame_mask"].any(1), unc.to(doc.dtype))
            extra["video_frame_scores"], extra["video_coverage"] = vid["frame_scores"], cov
        if agent_events is not None and agent_events.shape[1] > 0 and self.agent_graph is not None:
            nodes, em, agent_vec, scores = self._agent(
                agent_events, event_mask, event_adjacency, agent_edge_index, agent_edge_types, agent_edge_mask,
                agent_timestamps, agent_timestamp_mask, agent_edge_evidence)
            streams["agent"] = self._stream(nodes, em, em.any(1), zeros2, agent_vec)
            extra["agent_event_scores"], extra["agent_event_mask"] = scores, em
        if provenance_node_features is not None and provenance_node_features.shape[1] > 0 \
                and self.prov_graph is not None:
            nodes, nm, prov_vec, scores, unc, dropped = self._provenance(
                provenance_node_features, provenance_node_mask, provenance_edge_index, provenance_edge_types,
                provenance_edge_mask, provenance_edge_evidence)
            streams["provenance"] = self._stream(nodes, nm, nm.any(1), torch.stack([unc, torch.zeros_like(unc)], -1),
                                                 prov_vec)
            extra["provenance_node_scores"], extra["provenance_node_mask"] = scores, nm
            extra["provenance_dropped_edges"] = torch.tensor(dropped, device=dev)
        if modality_features is not None and modality_features.shape[1] > 0 and self.extraction_proj is not None:
            if modality_features.ndim != 3 or modality_features.shape[-1] != c.modality_feature_dim \
                    or modality_features.shape[1] > c.max_modality_tokens:
                raise ValueError(f"modality_features must be [batch, <= {c.max_modality_tokens}, "
                                 f"{c.modality_feature_dim}]")
            mm = torch.ones(modality_features.shape[:2], dtype=torch.bool, device=dev) if modality_mask is None \
                else modality_mask.bool()
            streams["extraction"] = self._stream(self.extraction_proj(modality_features), mm, mm.any(1), zeros2)
        if self.modality_moe is not None:                    # level 2: modality / representation routing
            names = [n for n in MODALITIES if n in streams]
            pooled = torch.stack([streams[n]["tokens"][:, 0] for n in names], 1)
            ids_present = torch.stack([streams[n]["present"] for n in names], 1)
            full = pooled.new_zeros((B, len(MODALITIES), pooled.shape[-1]))
            fp = torch.zeros(B, len(MODALITIES), dtype=torch.bool, device=dev)
            for j, n in enumerate(names):
                full[:, MODALITIES.index(n)], fp[:, MODALITIES.index(n)] = pooled[:, j], ids_present[:, j]
            routed, aux = self.modality_moe(full, fp)
            aux_terms.append(aux)
            for n in names:
                streams[n]["tokens"] = torch.cat([routed[:, MODALITIES.index(n)].unsqueeze(1),
                                                  streams[n]["tokens"][:, 1:]], 1)
        fusion = self.fusion(streams, doc)
        fused = fusion["fused"]
        conflict_out = {}
        if self.conflict is not None:
            conflict_out = self.conflict(fusion["pooled"], fusion["present"], fusion["gates"], fused)
            fused = conflict_out.pop("fused")
        if self.doc_moe is not None:                          # levels 1 + 4: task group -> specialist
            moe_out, aux = self.doc_moe(fused.unsqueeze(1))
            aux_terms.append(aux)
            routed_vector = fused + moe_out.squeeze(1)
            extra["task_group_logits"] = aux.logits
        else:
            routed_vector = fused
        head_out = self.heads(routed_vector, agent_vec, prov_vec)
        document_logits, ood_logits = head_out["document_logits"], head_out["ood_logits"]
        valid_count = ch.chunk_valid.sum(dim=1, keepdim=True).clamp_min(1)
        floor = torch.finfo(chunk_logits.dtype).min
        masked = chunk_logits.masked_fill(~ch.chunk_valid.unsqueeze(-1), floor)
        has_valid = ch.chunk_valid.any(dim=1, keepdim=True)
        mil_logits = torch.where(has_valid, torch.logsumexp(masked, 1) - valid_count.to(chunk_logits.dtype).log(),
                                 document_logits)
        route_weights = None
        if self.mil_fusion_weight > 0.0 and self.output_router is not None:   # level 5: output routing
            peak = torch.where(has_valid, masked.amax(1), document_logits)
            logits, route_weights = self.output_router(routed_vector, torch.stack([document_logits, mil_logits, peak], 1))
        elif self.mil_fusion_weight > 0.0:
            logits = (1.0 - self.mil_fusion_weight) * document_logits + self.mil_fusion_weight * mil_logits
        else:
            mil_logits, logits = document_logits, document_logits
        balance = sum((a.balance_loss for a in aux_terms), document_logits.new_zeros(()))
        z_loss = sum((a.z_loss for a in aux_terms), document_logits.new_zeros(()))
        result = {
            "logits": logits, "document_logits": document_logits, "mil_logits": mil_logits,
            "chunk_logits": chunk_logits, "chunk_mask": ch.chunk_valid, "expert_balance_loss": balance,
            "router_z_loss": z_loss, "document_embedding": routed_vector, "chunk_embeddings": g,
            "chunk_offsets": ch.offsets, "chunk_risk": chunk_risk, "global_chunk_flags": global_flags,
            "token_evidence_scores": token_scores.view(B, C, T), "token_index": ch.token_index,
            "token_valid": ch.valid, "modality_gates": fusion["gates"], "modality_present": fusion["present"],
            "output_route_weights": route_weights, "fusion_latents": fusion["latents"],
            **level_out, **extra, **conflict_out, **{k2: v for k2, v in head_out.items() if k2 != "document_logits"},
        }
        if "severity_logits" not in result:
            result["severity_logits"] = None
        result["expert_probabilities"] = None
        result["hierarchical_routing"] = {"task_group_load": aux_terms[-1].load} if self.doc_moe is not None else None
        open_out = self.open_set_detector(routed_vector, document_logits, ood_logits)
        result.update(open_out)
        result["provenance_embedding"] = prov_vec if self.prov_graph is not None else None
        result["svdd_center_initialized"] = self.open_set_detector.svdd.center_initialized
        result["mahalanobis_fitted"] = self.open_set_detector.mahalanobis.fitted
        result["open_set_ready"] = self.open_set_detector.fusion_ready()
        result["open_set_decision_ready"] = self.open_set_detector.decision_ready()
        return result

    @torch.no_grad()
    def predict(self, token_ids, attention_mask=None, thresholds=None, **kwargs):
        self.eval()
        out = self(token_ids, attention_mask, **kwargs)
        probs = torch.sigmoid(out["logits"])
        thresholds = (torch.full_like(probs, 0.5) if thresholds is None
                      else torch.as_tensor(thresholds, device=probs.device, dtype=probs.dtype))
        out["probabilities"], out["predictions"] = probs, probs >= thresholds
        out["open_set_score"] = out["open_set_logits"]
        if out["open_set_decision_ready"]:
            out["open_set_state"] = out["open_set_flagged"].to(torch.int64)
        else:  # 2 = review required; an unfitted detector is never collapsed to "clean"
            out["open_set_state"] = torch.full_like(out["open_set_flagged"], 2, dtype=torch.int64)
        return out

    @torch.no_grad()
    def routing_report(self) -> dict:
        """Expert utilisation / entropy / overflow / dead experts for every MoE level that ran."""
        reports = []
        for module in (self.chunk_moe, getattr(self.modality_moe, "moe", None), self.doc_moe):
            if module is not None:
                reports.append(module.report())
        return {"moe": reports}
