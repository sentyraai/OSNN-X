"""OSNN-X architecture v6: adaptive-depth local encoder, boundary-aware hierarchy, extended global reasoning, low-rank bilinear cross-modal interaction, security expert groups
with overflow recovery, calibrated open-set verdicts. Reused unchanged from v5: chunking / absolute offsets, image / audio / video encoders, fusion engine, output router,
the v4 open-set detector, input validation and the ``_agent`` / ``_provenance`` helpers (inherited). Security DETECTION only: the model emits scores and a verdict, never an
authorisation or enforcement decision."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from ..advanced import AgentGraphTemporalEncoder
from ..config import OSNNConfig
from ..layers import BlockConfig, CrossAttentionBlock, make_norm
from ..layers.audio import AudioEncoderV5
from ..layers.fusion import MODALITIES, CrossModalConflictModule, DeepFusionEngine
from ..layers.graphs import agent_relation_classes, provenance_relation_classes
from ..layers.moe import HierarchicalMoE, ModalityMoE, OutputRouter, SparseMoE
from ..layers.video import VideoEncoderV5
from ..layers.vision import PretrainedVisionAdapter, VisionEncoderV5
from ..open_set import OpenSetDetector
from ..v5.model import METADATA_ARGS, TASK_GROUPS, OSNNSecurityModelV5
from ..v5.text import EvidenceSelector, HierarchicalLevels, make_chunks
from .config import OSNNV6Options
from .experts import RobustSparseMoE, SecurityExpertMoE
from .fusion import V6_OUTCOMES, CrossModalInteraction
from .graphs import GraphEncoderV6
from .heads import V6Heads
from .hierarchical import BoundaryAwareHierarchy, boundary_hints_from_segments, merge_hints
from .reasoning import V6GlobalEncoder
from .text import V6Embeddings, V6LocalEncoder
from .uncertainty import (AMBIGUOUS, INSUFFICIENT, SIGNALS, VERDICTS, CalibratedSignalCombiner, MultiCenterSVDD, ShiftMonitor, ShrinkageMahalanobis, VerdictPolicy,
                          VerdictThresholds, energy_score)

INCOMPLETE_TEXT_EMPTY, INCOMPLETE_REQUIRED_MISSING, INCOMPLETE_EXTRACTION_FAILED = 1, 2, 4
_THRESHOLD_NAMES = ("tau_attack", "tau_benign", "tau_novel", "max_epistemic", "tau_unseen", "tau_unusual")


class VerdictThresholdBuffers(nn.Module):
    """Verdict thresholds as persistent buffers so a checkpoint carries its calibration (and its 'uncalibrated' state)."""

    def __init__(self):
        super().__init__()
        defaults = VerdictThresholds()
        for name in _THRESHOLD_NAMES:
            self.register_buffer(name, torch.tensor(float(getattr(defaults, name))))
        self.register_buffer("calibrated", torch.tensor(False))

    def policy(self) -> VerdictPolicy:
        return VerdictPolicy(VerdictThresholds(*[float(getattr(self, n)) for n in _THRESHOLD_NAMES], calibrated=bool(self.calibrated)))

    @torch.no_grad()
    def store(self, t: VerdictThresholds):
        for name in _THRESHOLD_NAMES:
            getattr(self, name).fill_(float(getattr(t, name)))
        self.calibrated.fill_(bool(t.calibrated))


class OSNNSecurityModelV6(OSNNSecurityModelV5):
    def __init__(self, config: OSNNConfig, backbone: nn.Module | None = None, vision_backbone: nn.Module | None = None):
        nn.Module.__init__(self)                       # v5 constructor intentionally skipped: v6 builds its own text core
        if config.architecture_version != 6:
            raise ValueError("OSNNSecurityModelV6 requires architecture_version=6")
        self.config = config.validate()
        c = self.config
        self.opts = OSNNV6Options.from_dict(c.v6).validate(c)
        o, d, heads = self.opts, c.d_model, c.n_heads
        reused_ffn = "swiglu" if o.ffn == "reglu" else o.ffn      # reused v5 encoders know gelu / swiglu / geglu / gated_mlp; ReGLU applies to v6 blocks and experts
        self.canonical = o.text_input_mode == "pretrained_canonical"
        self.pad_id = int(c.pretrained_backbone_pad_token_id) if self.canonical else 0
        if self.canonical:
            if backbone is None:
                from ..backbones import MultilingualPretrainedEncoder
                backbone = MultilingualPretrainedEncoder(c.pretrained_backbone_name, projection_dim=d, revision=c.pretrained_backbone_revision,
                                                         local_files_only=c.pretrained_backbone_local_files_only, fine_tune_mode=c.pretrained_backbone_fine_tune_mode,
                                                         unfreeze_last_n=c.pretrained_backbone_unfreeze_last_n, hidden_size=c.pretrained_backbone_hidden_size)
            self.pretrained_backbone = backbone
        elif backbone is not None:
            raise ValueError("a backbone can only be supplied with text_input_mode='pretrained_canonical'")
        else:
            self.pretrained_backbone = None
        # ---- text core
        self.embeddings = V6Embeddings(c, o)
        self.local_encoder = V6LocalEncoder(c, o, c.num_labels)
        if o.hierarchy == "boundary":
            self.hierarchy = BoundaryAwareHierarchy(d, c.chunk_tokens, o.hierarchy_levels, o.hierarchy_min_len, o.norm, o.fused_kernels, o.boundary_target_rate)
            self.levels, n_levels = None, o.hierarchy_levels
        else:
            self.hierarchy, self.levels, n_levels = None, HierarchicalLevels(d, list(o.scale_windows), o.norm), len(o.scale_windows)
        self.evidence = EvidenceSelector(d, o.evidence_tokens)
        self.global_encoder = V6GlobalEncoder(c, o)
        self.chunk_classifier = nn.Linear(d, c.num_labels)
        self.level_heads = nn.ModuleList(nn.Linear(d, c.num_labels) for _ in range(n_levels))
        self.mil_fusion_weight = float(c.mil_fusion_weight)
        # ---- modality branches (same construction as v5; graph encoders are the v6 variants)
        mods = set(o.modalities)
        self.vision = self.audio = self.video = self.agent_graph = self.prov_graph = self.extraction_proj = None
        if "image" in mods:
            if vision_backbone is not None or o.vision_backbone_name:
                if not o.vision_backbone_hidden:
                    raise ValueError("vision_backbone_hidden must be set to use a pretrained vision backbone")
                self.vision = PretrainedVisionAdapter(d, heads, o.vision_backbone_hidden, backbone=vision_backbone, name=o.vision_backbone_name or None,
                                                      revision=o.vision_backbone_revision or None, region_grid=o.vision_region_grid, global_tokens=o.vision_global_tokens, norm=o.norm)
            else:
                self.vision = VisionEncoderV5(d, heads, tuple(o.vision_stage_layers), c.vision_patch_size, 3, o.vision_global_tokens, o.vision_region_grid,
                                              c.max_image_patches * c.vision_patch_size ** 2, o.vision_dense_limit, norm=o.norm, ffn=reused_ffn, expansion=2.0, dropout=c.dropout)
        if "audio" in mods:
            bound = int(o.audio_segment_seconds * o.audio_sample_rate) * o.audio_max_segments
            self.audio = AudioEncoderV5(d, heads, o.audio_layers, o.audio_sample_rate, o.audio_n_mels, o.audio_conv_kernel, o.audio_segment_seconds, o.audio_max_segments,
                                        o.audio_tokens_per_segment, o.norm, reused_ffn, 2.0, c.dropout, max_samples=min(c.max_audio_samples, bound))
        if "video" in mods:
            self.video = VideoEncoderV5(d, heads, o.video_spatial_layers, o.video_temporal_layers, c.vision_patch_size, o.video_region_grid, o.video_scene_tokens, o.video_motion,
                                        o.video_factorized, c.max_video_frames, o.video_time_unit, o.norm, reused_ffn, 2.0, c.dropout,
                                        max_pixels=min(c.max_image_patches, 256) * c.vision_patch_size ** 2)
        graph_kw = dict(adaptive=o.graph_adaptive_neighborhood, trust=o.graph_trust_boundary)
        if "agent" in mods:
            if len(agent_relation_classes()) != c.agent_relation_types:
                raise ValueError("agent_relation_types does not match the agent relation vocabulary")
            self.agent_graph = GraphEncoderV6(c.agent_event_dim, d, heads, c.behavior_layers, agent_relation_classes(), dropout=c.dropout, norm=o.norm, ffn=reused_ffn,
                                              expansion=2.0, causal_hops=o.graph_causal_hops, temporal_layers=o.graph_temporal_layers, graph_latents=o.graph_latents,
                                              time_scale=1.0, layerscale_init=o.layerscale_init, **graph_kw)
            self.agent_event_score = nn.Linear(d, 1)
            if o.agent_mode != "directed_only":
                self.legacy_agent = AgentGraphTemporalEncoder(c.agent_event_dim, d, heads, c.behavior_layers, c.dropout)
                if o.agent_mode == "directed_main_legacy_aux":
                    self.legacy_proj = nn.Linear(d, d, bias=False)
                    self.legacy_gate = nn.Parameter(torch.tensor(-1.0))
                else:
                    self.legacy_cross = CrossAttentionBlock(BlockConfig(d, heads, rope=False, qk_norm=True, norm=o.norm, ffn_kind=reused_ffn).validate())
        if "provenance" in mods:
            if len(provenance_relation_classes()) != c.provenance_relation_types:
                raise ValueError("provenance_relation_types does not match the provenance relation vocabulary")
            self.prov_graph = GraphEncoderV6(c.provenance_node_dim, d, heads, c.behavior_layers, provenance_relation_classes(), dropout=c.dropout, norm=o.norm, ffn=reused_ffn,
                                             expansion=2.0, causal_hops=o.graph_causal_hops, temporal_layers=o.graph_temporal_layers, graph_latents=o.graph_latents,
                                             time_scale=1000.0, layerscale_init=o.layerscale_init, **graph_kw)
            self.prov_node_score = nn.Linear(d, 1)
        if "extraction" in mods:
            self.extraction_proj = nn.Sequential(nn.Linear(c.modality_feature_dim, d), make_norm(o.norm, d), nn.GELU())
        # ---- fusion / conflict
        self.fusion = DeepFusionEngine(d, heads, o.fusion_layers, o.fusion_latents, o.modality_dropout, o.norm, reused_ffn, 2.0, c.dropout)
        if "conflict" in o.heads:
            self.conflict = (CrossModalInteraction(d, o.interaction_rank, d, c.dropout, o.norm, o.interaction_center, o.interaction_align, o.fused_kernels,
                                                   token_readout=o.interaction_token_readout)
                             if o.fusion_interaction == "bilinear" else CrossModalConflictModule(d, c.dropout, o.norm))
        else:
            self.conflict = None
        # ---- experts
        levels = set(o.moe_levels)
        if o.moe_impl == "v6":
            kw = dict(expansion=o.moe_expansion, ffn_kind=o.ffn, capacity_factor=o.moe_capacity_factor, dropout=c.dropout, adaptive_topk=o.adaptive_topk,
                      mass=o.adaptive_topk_mass, recovery=o.overflow_recovery, shared_expert=o.shared_expert, output_scale_init=o.moe_output_scale_init, semantic=o.router_semantic)
            self.chunk_moe = RobustSparseMoE(d, c.num_experts, c.expert_top_k, context=o.router_context, name="chunk", **kw) if "chunk" in levels else None
            # modality-specific experts: the router sees a one-hot modality id, so experts can specialise per modality (learned, not wired)
            self.modality_moe = RobustSparseMoE(d, c.num_experts, c.expert_top_k, context_dim=len(MODALITIES), name="modality", **kw) if "modality" in levels else None
            self.doc_moe = SecurityExpertMoE(d, o.expert_groups, o.experts_per_group, o.group_top_k, 1, context_dim=(len(MODALITIES) + len(V6_OUTCOMES)) if o.router_context else 0,
                                             name="security", **kw) if levels & {"task", "specialist"} else None
        else:
            kw = dict(expansion=o.moe_expansion, ffn_kind=o.ffn, capacity_factor=o.moe_capacity_factor)
            self.chunk_moe = SparseMoE(d, c.num_experts, c.expert_top_k, name="chunk", **kw) if "chunk" in levels else None
            self.modality_moe = ModalityMoE(d, len(MODALITIES), c.num_experts, c.expert_top_k, **kw) if "modality" in levels else None
            self.doc_moe = HierarchicalMoE(d, TASK_GROUPS, c.hierarchical_specialists_per_task, c.hierarchical_task_top_k, c.hierarchical_specialist_top_k, o.moe_expansion, o.ffn,
                                           o.moe_capacity_factor, c.dropout) if levels & {"task", "specialist"} else None
        w = self.mil_fusion_weight
        self.output_router = OutputRouter(d, 3, prior=[max(1.0 - w, 1e-3), max(w, 1e-3), 1e-3]) if "output" in levels and w > 0 else None
        # ---- heads / open set / calibrated verdict
        self.heads = V6Heads(c, o)
        self.open_set_detector = OpenSetDetector(d, c.open_set_embedding_dim)
        self.svdd6 = MultiCenterSVDD(d, c.open_set_embedding_dim, o.svdd_centers)
        self.mahal6, self.shift = ShrinkageMahalanobis(d), ShiftMonitor(d)
        self.combiner = CalibratedSignalCombiner()
        self.combiner.requires_grad_(False)         # fitted post hoc by NLL (calibration), never by SGD
        self.verdict_thresholds = VerdictThresholdBuffers()
        self._last_depth: dict | None = None
        self._last_hierarchy: dict | None = None

    # ------------------------------------------------------------------ signals / verdict
    def _signals(self, vec, head_out, final_logits, conflict_out):
        B = vec.shape[0]
        zero = vec.new_zeros(B).float()
        z6, d6 = self.svdd6(vec)
        attack_cols = [i for i in range(final_logits.shape[-1]) if i != self.opts.benign_label_index] or [0]
        cols = {"clf_attack": torch.logsumexp(final_logits.float()[:, attack_cols], dim=-1),      # attack labels only: the benign column is not attack evidence
                "energy": energy_score(final_logits), "svdd": torch.log1p(d6.clamp_min(0)), "mahalanobis": torch.log1p(self.mahal6(vec).clamp_min(0)),
                "prototype": head_out.get("prototype_distance", zero).float(), "epistemic": head_out.get("epistemic_uncertainty", zero).float(),
                "shift": torch.log1p(self.shift.sample_distance(vec).clamp_min(0)),
                "unknown_head": head_out["unknown_logits"].float() if "unknown_logits" in head_out else zero, "ood_head": head_out["ood_logits"].float(), "conflict": zero}
        if conflict_out:
            cols["conflict"] = conflict_out["conflict_logits"].float().masked_fill(~conflict_out["conflict_mask"], -10.0).amax(-1)
        return torch.stack([cols[k] for k in SIGNALS], -1), z6, d6

    def _evidence_complete(self, chunk_valid, present, extra, required):
        B, dev = chunk_valid.shape[0], chunk_valid.device
        reasons = (~chunk_valid.any(1)).long() * INCOMPLETE_TEXT_EMPTY
        for name in required or ():
            if name != "text":
                p = present.get(name)
                reasons = reasons | (torch.ones(B, dtype=torch.bool, device=dev) if p is None else ~p).long() * INCOMPLETE_REQUIRED_MISSING
        if "audio_status" in extra:
            reasons = reasons | (extra["audio_status"] == 2).long() * INCOMPLETE_EXTRACTION_FAILED
        return reasons == 0, reasons

    # ------------------------------------------------------------------ forward
    def forward(self, token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, agent_events=None, event_mask=None, event_adjacency=None,
                modality_features=None, modality_mask=None, provenance_node_features=None, provenance_edge_index=None, provenance_edge_types=None, provenance_node_mask=None,
                provenance_edge_mask=None, agent_edge_index=None, agent_edge_types=None, agent_edge_mask=None, agent_timestamps=None, agent_timestamp_mask=None, raw_images=None,
                raw_audio=None, raw_video_frames=None, pretrained_input_ids=None, pretrained_attention_mask=None, *, position_offset=None, chunk_offsets=None, token_type_ids=None,
                segment_ids=None, source_ids=None, language_ids=None, trust_ids=None, provenance_ids=None, agent_edge_evidence=None, provenance_edge_evidence=None,
                image_valid_hw=None, image_present=None, audio_lengths=None, audio_source_lengths=None, video_timestamps=None, video_frame_mask=None, video_duration=None,
                flag_ids=None, boundary_hints=None, memory_vectors=None, memory_mask=None, required_modalities=None, adaptive_depth: bool | None = None) -> Dict[str, torch.Tensor]:
        c, o = self.config, self.opts
        nonempty = lambda t: t if t is not None and t.shape[1] > 0 else None
        for value, branch, name, active in ((raw_images, "image", "raw_images", self.vision), (raw_audio, "audio", "raw_audio", self.audio),
                                            (raw_video_frames, "video", "raw_video_frames", self.video), (nonempty(agent_events), "agent", "agent_events", self.agent_graph),
                                            (nonempty(provenance_node_features), "provenance", "provenance_node_features", self.prov_graph),
                                            (nonempty(modality_features), "extraction", "modality_features", self.extraction_proj)):
            if value is not None and active is None:
                raise ValueError(f"{name} was supplied but the '{branch}' branch is disabled in this v6 profile (v6.modalities); refusing to ignore evidence")
        if pretrained_input_ids is not None or pretrained_attention_mask is not None:
            raise ValueError("v6 never mixes two tokenizations: token_ids are the only text input")
        if memory_vectors is not None and not o.cross_document_memory:
            raise ValueError("memory_vectors were supplied but cross_document_memory is disabled; refusing to ignore them")
        if flag_ids is not None and not o.flag_bits:
            raise ValueError("flag_ids were supplied but flag_bits == 0; refusing to ignore them")
        for name in required_modalities or ():
            if name not in MODALITIES:
                raise ValueError(f"unknown required modality {name!r}")
        self._validate_text(token_ids, attention_mask)
        supplied = dict(token_type_ids=token_type_ids, segment_ids=segment_ids, source_ids=source_ids, language_ids=language_ids, trust_ids=trust_ids, provenance_ids=provenance_ids)
        meta = {METADATA_ARGS[k]: v for k, v in supplied.items() if v is not None}
        if flag_ids is not None:
            meta["flags"] = flag_ids
        if boundary_hints is not None:
            meta["hint"] = boundary_hints
        ch = make_chunks(token_ids, attention_mask, c.chunk_tokens, o.chunk_stride, meta, position_offset, chunk_offsets, pad_id=self.pad_id)
        B, C, T = ch.ids.shape
        dev = ch.ids.device
        if C > o.max_chunks:
            raise ValueError(f"input has {C} chunks, above max_chunks={o.max_chunks}")
        if int(ch.offsets.min()) < 0 or int(ch.offsets.max()) + T > (1 << 31):
            raise ValueError("absolute chunk offsets must lie in [0, 2**31)")
        flat = lambda t: t.reshape(B * C, *t.shape[2:])
        ids, valid, index = flat(ch.ids), flat(ch.valid), flat(ch.token_index)
        offsets = ch.offsets
        if o.global_position_mode == "none":
            index, offsets = torch.zeros_like(index), torch.zeros_like(offsets)
        meta_flat = {k: flat(v) for k, v in ch.meta.items() if k != "hint"}
        hints = flat(ch.meta["hint"]) if "hint" in ch.meta else None
        if o.use_boundary_hints and "segment" in ch.meta:
            hints = merge_hints(hints, boundary_hints_from_segments(flat(ch.meta["segment"]), valid))
        semantic = None
        if self.canonical:
            backbone_mask = valid.clone()
            backbone_mask[:, 0] = True
            semantic, _ = self.pretrained_backbone(ids, backbone_mask.long())
        x = self.embeddings(ids, valid, index, meta_flat, semantic)
        run_adaptive = (o.adaptive_at_inference if adaptive_depth is None else adaptive_depth) and not self.training and self.local_encoder.adaptive
        h, local_info = self.local_encoder(x, valid, adaptive=run_adaptive)
        hier_out = {}
        if self.hierarchy is not None:
            summary, levels, h_ev, lv, hrep = self.hierarchy(h, valid, index, hints if o.use_boundary_hints else None)
            self._last_hierarchy = {k: v for k, v in hrep.items() if k != "segments"}
            for i, r in enumerate(lv):
                hier_out.update({f"level{i}_start": r["start"].view(B, C, -1), f"level{i}_end": r["end_idx"].view(B, C, -1), f"boundary_prob{i}": r["p"].view(B, C, -1),
                                 f"boundary_in_valid{i}": r["in_valid"].view(B, C, -1)})
            hier_out["hint_tokens"] = None if hints is None else hints.view(B, C, T)
        else:
            summary, levels = self.levels(h, valid)
            h_ev = h
        ev, ev_pos, ev_valid, token_scores = self.evidence(h_ev, valid, index)
        k = ev.shape[1]
        g, doc, chunk_risk, global_flags, gaux = self.global_encoder(summary.view(B, C, -1), offsets, ch.chunk_valid, ev.view(B, C * k, -1), ev_pos.view(B, C * k),
                                                                     ev_valid.view(B, C * k), memory_vectors, memory_mask)
        aux_terms = []
        if self.chunk_moe is not None:
            moe_out, aux = self.chunk_moe(g, ch.chunk_valid)
            g = g + moe_out
            aux_terms.append(aux)
        chunk_logits = self.chunk_classifier(g)
        level_out = {}
        for i, ((lv_vec, lv_valid), head) in enumerate(zip(levels, self.level_heads)):
            level_out[f"level{i}_logits"] = head(lv_vec).view(B, C, lv_vec.shape[1], -1)
            level_out[f"level{i}_mask"] = lv_valid.view(B, C, lv_vec.shape[1])
        # ---- modality streams (identical contract to v5)
        zeros2 = torch.zeros(B, 2, device=dev, dtype=doc.dtype)
        always = torch.ones(B, dtype=torch.bool, device=dev)
        streams = {"text": self._stream(torch.cat([doc.unsqueeze(1), g], 1), torch.cat([always.unsqueeze(1), ch.chunk_valid], 1), always, zeros2)}
        extra: dict = {}
        agent_vec, prov_vec = torch.zeros_like(doc), torch.zeros_like(doc)
        if raw_images is not None and self.vision is not None:
            img = self.vision(raw_images, image_valid_hw)
            present = always if image_present is None else image_present.bool()
            unc = torch.stack([torch.full((B,), float(img["resized"]), device=dev), torch.zeros(B, device=dev)], -1)
            streams["image"] = self._stream(img["tokens"], img["valid"], present, unc.to(doc.dtype))
            extra.update(region_scores=img["region_scores"], region_valid=img["region_valid"], image_resized=torch.tensor(img["resized"], device=dev))
        if raw_audio is not None and self.audio is not None:
            aud = self.audio(raw_audio, audio_lengths, audio_source_lengths)
            unc = torch.stack([1.0 - aud["coverage"], (aud["status"] == 2).float()], -1)
            streams["audio"] = self._stream(aud["tokens"], aud["valid"], aud["status"] != 2, unc.to(doc.dtype))
            extra.update(audio_segment_scores=aud["segment_scores"], audio_coverage=aud["coverage"], audio_status=aud["status"])
        if raw_video_frames is not None and self.video is not None:
            vid = self.video(raw_video_frames, video_timestamps, video_frame_mask, video_duration)
            cov = vid["coverage"]
            unc = torch.stack([(1.0 - cov[:, 0]) if video_duration is not None else torch.full((B,), 0.5, device=dev), cov[:, 4]], -1)
            streams["video"] = self._stream(vid["tokens"], vid["valid"], vid["frame_mask"].any(1), unc.to(doc.dtype))
            extra.update(video_frame_scores=vid["frame_scores"], video_coverage=cov)
        if nonempty(agent_events) is not None and self.agent_graph is not None:
            nodes, em, agent_vec, scores = self._agent(agent_events, event_mask, event_adjacency, agent_edge_index, agent_edge_types, agent_edge_mask, agent_timestamps,
                                                       agent_timestamp_mask, agent_edge_evidence)
            streams["agent"] = self._stream(nodes, em, em.any(1), zeros2, agent_vec)
            extra.update(agent_event_scores=scores, agent_event_mask=em)
        if nonempty(provenance_node_features) is not None and self.prov_graph is not None:
            nodes, nm, prov_vec, scores, unc, dropped = self._provenance(provenance_node_features, provenance_node_mask, provenance_edge_index, provenance_edge_types,
                                                                         provenance_edge_mask, provenance_edge_evidence)
            streams["provenance"] = self._stream(nodes, nm, nm.any(1), torch.stack([unc, torch.zeros_like(unc)], -1), prov_vec)
            extra.update(provenance_node_scores=scores, provenance_node_mask=nm, provenance_dropped_edges=torch.tensor(dropped, device=dev))
        if nonempty(modality_features) is not None and self.extraction_proj is not None:
            if modality_features.ndim != 3 or modality_features.shape[-1] != c.modality_feature_dim or modality_features.shape[1] > c.max_modality_tokens:
                raise ValueError(f"modality_features must be [batch, <= {c.max_modality_tokens}, {c.modality_feature_dim}]")
            mm = torch.ones(modality_features.shape[:2], dtype=torch.bool, device=dev) if modality_mask is None else modality_mask.bool()
            streams["extraction"] = self._stream(self.extraction_proj(modality_features), mm, mm.any(1), zeros2)
        if self.modality_moe is not None:
            names = [n for n in MODALITIES if n in streams]
            full = streams["text"]["tokens"].new_zeros((B, len(MODALITIES), streams["text"]["tokens"].shape[-1]))
            fp = torch.zeros(B, len(MODALITIES), dtype=torch.bool, device=dev)
            for n in names:
                full[:, MODALITIES.index(n)], fp[:, MODALITIES.index(n)] = streams[n]["tokens"][:, 0], streams[n]["present"]
            if isinstance(self.modality_moe, RobustSparseMoE):
                onehot = torch.eye(len(MODALITIES), device=dev, dtype=full.dtype).unsqueeze(0).expand(B, -1, -1).reshape(-1, len(MODALITIES))
                delta, aux = self.modality_moe(full, fp, onehot)
                routed = full + delta
            else:
                routed, aux = self.modality_moe(full, fp)
            aux_terms.append(aux)
            for n in names:
                streams[n]["tokens"] = torch.cat([routed[:, MODALITIES.index(n)].unsqueeze(1), streams[n]["tokens"][:, 1:]], 1)
        fusion = self.fusion(streams, doc)
        fused = fusion["fused"]
        conflict_out = {}
        if self.conflict is not None:
            if isinstance(self.conflict, CrossModalInteraction):
                text_tokens = {"tokens": h_ev.reshape(B, C * T, -1), "valid": valid.reshape(B, C * T)} if self.conflict.token_readout else None
                conflict_out = self.conflict(fusion["pooled"], fusion["present"], fusion["gates"], fused, streams, text_tokens)
            else:
                conflict_out = self.conflict(fusion["pooled"], fusion["present"], fusion["gates"], fused)
            fused = conflict_out.pop("fused")
        if self.doc_moe is not None:
            if isinstance(self.doc_moe, SecurityExpertMoE):
                bits = torch.stack([fusion["present"][n].float() for n in MODALITIES], 1)
                dist = conflict_out["conflict_distribution"].detach().float() if conflict_out.get("conflict_distribution") is not None \
                    and conflict_out["conflict_distribution"].shape[-1] == len(V6_OUTCOMES) else torch.zeros(B, len(V6_OUTCOMES), device=dev)
                moe_out, aux = self.doc_moe(fused.unsqueeze(1), None, torch.cat([bits, dist], -1).to(fused.dtype) if o.router_context else None)
                extra.update(task_group_logits=aux.logits, security_group_logits=aux.group_logits, security_group_probs=aux.group_probs)
            else:
                moe_out, aux = self.doc_moe(fused.unsqueeze(1))
                extra["task_group_logits"] = aux.logits
            aux_terms.append(aux)
            routed_vector = fused + moe_out.squeeze(1)
        else:
            routed_vector = fused
        head_out = self.heads(routed_vector, agent_vec, prov_vec)
        document_logits, ood_logits = head_out["document_logits"], head_out["ood_logits"]
        valid_count = ch.chunk_valid.sum(dim=1, keepdim=True).clamp_min(1)
        masked = chunk_logits.masked_fill(~ch.chunk_valid.unsqueeze(-1), torch.finfo(chunk_logits.dtype).min)
        has_valid = ch.chunk_valid.any(dim=1, keepdim=True)
        mil_logits = torch.where(has_valid, torch.logsumexp(masked, 1) - valid_count.to(chunk_logits.dtype).log(), document_logits)
        route_weights = None
        if self.mil_fusion_weight > 0.0 and self.output_router is not None:
            logits, route_weights = self.output_router(routed_vector, torch.stack([document_logits, mil_logits, torch.where(has_valid, masked.amax(1), document_logits)], 1))
        elif self.mil_fusion_weight > 0.0:
            logits = (1.0 - self.mil_fusion_weight) * document_logits + self.mil_fusion_weight * mil_logits
        else:
            mil_logits, logits = document_logits, document_logits
        zero = document_logits.new_zeros(())
        result = {"logits": logits, "document_logits": document_logits, "mil_logits": mil_logits, "chunk_logits": chunk_logits, "chunk_mask": ch.chunk_valid,
                  "expert_balance_loss": sum((a.balance_loss for a in aux_terms), zero), "router_z_loss": sum((a.z_loss for a in aux_terms), zero),
                  "group_balance_loss": sum((getattr(a, "group_balance_loss", 0.0) for a in aux_terms), zero), "document_embedding": routed_vector, "chunk_embeddings": g,
                  "chunk_offsets": ch.offsets, "chunk_risk": chunk_risk, "global_chunk_flags": global_flags, "token_evidence_scores": token_scores.view(B, C, T),
                  "token_index": ch.token_index, "token_valid": ch.valid, "modality_gates": fusion["gates"], "modality_present": fusion["present"],
                  "output_route_weights": route_weights, "fusion_latents": fusion["latents"], **level_out, **hier_out, **extra, **conflict_out,
                  **{k2: v for k2, v in head_out.items() if k2 != "document_logits"}}
        if "severity_logits" not in result:
            result["severity_logits"] = None
        result["expert_probabilities"] = None
        result["hierarchical_routing"] = {"task_group_load": aux_terms[-1].load} if self.doc_moe is not None else None
        depth = local_info["depth_used"].view(B, C)
        result["local_depth_used"] = depth
        if "exit_logits" in local_info:
            result.update(local_exit_logits=local_info["exit_logits"], local_halt_logits=local_info["halt_logits"], local_risk_logits=local_info["risk_logits"],
                          local_exit_layers=local_info["exit_counts"])
        self._last_depth = {"mean_depth": float(depth.float().mean()), "layers": c.n_local_layers}
        if gaux.get("evidence_risk") is not None:
            result.update(evidence_global_scores=gaux["evidence_risk"], evidence_positions=ev_pos.view(B, C * k), evidence_valid=ev_valid.view(B, C * k))
        if "aggregation_weights" in gaux:
            result["aggregation_weights"] = gaux["aggregation_weights"]
        result["memory_used"] = gaux["memory_used"]
        # ---- open set (v4 detector, unchanged) + v6 signals + verdict
        result.update(self.open_set_detector(routed_vector, document_logits, ood_logits))
        result["provenance_embedding"] = prov_vec if self.prov_graph is not None else None
        result["svdd_center_initialized"] = self.open_set_detector.svdd.center_initialized
        result["mahalanobis_fitted"] = self.open_set_detector.mahalanobis.fitted
        result["open_set_ready"] = self.open_set_detector.fusion_ready()
        result["open_set_decision_ready"] = self.open_set_detector.decision_ready()
        signals, z6, d6 = self._signals(routed_vector, head_out, logits, conflict_out)
        result.update(detection_signals=signals, svdd6_embedding=z6, svdd6_distance=d6)
        complete, reasons = self._evidence_complete(ch.chunk_valid, fusion["present"], extra, required_modalities)
        result["evidence_complete"], result["evidence_incomplete_reasons"] = complete, reasons
        comb = self.combiner(signals)
        result.update(p_attack=comb["p_attack"], p_novel=comb["p_novel"], p_attack_known=comb["p_attack_known"], p_attack_novel=comb["p_attack_novel"])
        epistemic = head_out.get("epistemic_uncertainty", torch.zeros(B, device=dev))
        calibrated = bool(self.combiner.fitted) and bool(self.verdict_thresholds.calibrated)
        state = self.verdict_thresholds.policy()(comb["p_attack_known"].detach(), comb["p_attack_novel"].detach(), comb["p_novel"].detach(), epistemic.detach().float(), complete)
        if not calibrated:      # an uncalibrated model never emits benign / known / unseen: only 'ambiguous' or 'insufficient_evidence'
            state = torch.where(complete, torch.full_like(state, AMBIGUOUS), torch.full_like(state, INSUFFICIENT))
        result["verdict_state"], result["verdict_calibrated"] = state, calibrated
        result["modality_pooled"] = {n: v for n, v in fusion["pooled"].items() if fusion["present"][n].any()}
        return result

    @torch.no_grad()
    def predict(self, token_ids, attention_mask=None, thresholds=None, **kwargs):
        out = super().predict(token_ids, attention_mask, thresholds, **kwargs)
        out["verdict_names"] = [VERDICTS[int(i)] for i in out["verdict_state"]]
        return out

    @torch.no_grad()
    def routing_report(self) -> dict:
        reports = [m.report() for m in (self.chunk_moe, self.modality_moe, self.doc_moe) if m is not None and hasattr(m, "report")]
        return {"moe": reports, "adaptive_depth": self._last_depth, "hierarchy": self._last_hierarchy}
