from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class OSNNConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_local_layers: int = 18
    n_global_layers: int = 2
    n_heads: int = 12
    ff_multiplier: int = 4
    dropout: float = 0.1
    chunk_tokens: int = 2048
    max_context_tokens: int = 131072
    num_labels: int = 6
    mil_fusion_weight: float = 0.25
    gradient_checkpointing: bool = False
    label_names: tuple = (
        "benign", "injection", "jailbreak",
        "exfiltration", "privilege_escalation", "uncertain"
    )
    # Version 1 is the compatibility architecture. Version 2 adds sparse experts,
    # temporal/graph agent telemetry, cross-modal feature fusion, severity and OOD heads.
    architecture_version: int = 1
    agent_event_dim: int = 20
    modality_feature_dim: int = 256
    max_agent_events: int = 256
    max_modality_tokens: int = 64
    behavior_layers: int = 2
    num_experts: int = 4
    expert_top_k: int = 2
    severity_classes: int = 4
    expert_balance_weight: float = 0.01
    severity_loss_weight: float = 0.20
    ood_loss_weight: float = 0.30
    contrastive_loss_weight: float = 0.05
    contrastive_temperature: float = 0.10
    # v3-only modules. They do not alter v1/v2 state-dictionary layouts.
    provenance_node_dim: int = 26
    max_provenance_nodes: int = 256
    provenance_relation_types: int = 14
    open_set_embedding_dim: int = 128
    deep_svdd_loss_weight: float = 0.05
    # v4 additions: kept optional so v1-v3 configs/state dictionaries are unchanged.
    agent_relation_types: int = 16
    max_image_patches: int = 1024
    vision_patch_size: int = 16
    max_audio_samples: int = 2_000_000
    max_video_frames: int = 128
    hierarchical_specialists_per_task: int = 4
    hierarchical_task_top_k: int = 2
    hierarchical_specialist_top_k: int = 2
    cross_batch_memory_size: int = 4096
    cross_batch_loss_weight: float = 0.03
    conflict_loss_weight: float = 0.10
    pretrained_backbone_name: str = ""
    pretrained_backbone_revision: str = "main"
    pretrained_backbone_local_files_only: bool = True
    pretrained_backbone_fine_tune_mode: str = "frozen"
    pretrained_backbone_unfreeze_last_n: int = 0
    pretrained_backbone_hidden_size: int = 768
    pretrained_backbone_max_length: int = 512
    pretrained_backbone_pad_token_id: int = 1
    pretrained_backbone_prefix: str = "query: "
    pretrained_tokenizer_identity: dict | None = None
    # v5 options live in a plain dict (see osnn/v5/config.py) so v1-v4 module trees stay untouched.
    v5: dict | None = None
    # v6 options (osnn/v6/config.py). architecture_version=6 is only accepted together with an explicit v6 block, so a
    # bare ``architecture_version=6`` is rejected exactly as before and no old config can drift into v6 silently.
    v6: dict | None = None

    def validate(self):
        positive_ints = (
            "vocab_size", "d_model", "n_local_layers", "n_global_layers", "n_heads",
            "ff_multiplier", "chunk_tokens", "max_context_tokens", "num_labels",
            "architecture_version", "agent_event_dim", "modality_feature_dim",
            "max_agent_events", "max_modality_tokens", "behavior_layers",
            "num_experts", "expert_top_k", "severity_classes", "provenance_node_dim",
            "max_provenance_nodes", "provenance_relation_types", "open_set_embedding_dim",
            "agent_relation_types", "max_image_patches", "vision_patch_size", "max_audio_samples",
            "max_video_frames", "hierarchical_specialists_per_task", "hierarchical_task_top_k",
            "hierarchical_specialist_top_k", "cross_batch_memory_size", "pretrained_backbone_hidden_size",
            "pretrained_backbone_max_length",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.architecture_version not in (1, 2, 3, 4, 5) and not (self.architecture_version == 6 and self.v6 is not None):
            raise ValueError("architecture_version must be 1, 2, 3, 4, or 5 (6 is accepted only with explicit v6 options)")
        if self.architecture_version == 6:
            from .v6.config import OSNNV6Options
            OSNNV6Options.from_dict(self.v6).validate(self)
        elif self.v6 is not None:
            raise ValueError("v6 options are only valid with architecture_version=6")
        if self.architecture_version == 5:
            from .v5.config import OSNNV5Options
            OSNNV5Options.from_dict(self.v5).validate(self)
        elif self.v5 is not None:
            raise ValueError("v5 options are only valid with architecture_version=5")
        if self.architecture_version >= 3:
            if self.provenance_node_dim != 26:
                raise ValueError("v3 provenance_node_dim is fixed by schema v1 at 26")
            if self.provenance_relation_types != 14:
                raise ValueError("v3 provenance_relation_types is fixed by schema v1 at 14")
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2 because token id 0 is reserved for padding")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.chunk_tokens < 8:
            raise ValueError("chunk_tokens must be >= 8")
        if self.max_context_tokens < self.chunk_tokens:
            raise ValueError("max_context_tokens must be >= chunk_tokens")
        if not isinstance(self.label_names, (tuple, list)) or not all(
                isinstance(x, str) and x.strip() for x in self.label_names):
            raise ValueError("label_names must be a sequence of non-empty strings")
        if len(set(self.label_names)) != len(self.label_names):
            raise ValueError("label_names must be unique")
        if self.num_labels != len(self.label_names):
            raise ValueError("num_labels must match label_names")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        for name in ("mil_fusion_weight", "expert_balance_weight", "severity_loss_weight",
                     "ood_loss_weight", "contrastive_loss_weight", "deep_svdd_loss_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if (isinstance(self.contrastive_temperature, bool)
                or not isinstance(self.contrastive_temperature, (int, float))
                or not 0.0 < float(self.contrastive_temperature) <= 1.0):
            raise ValueError("contrastive_temperature must be in (0, 1]")
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        if self.expert_top_k > self.num_experts:
            raise ValueError("expert_top_k cannot exceed num_experts")
        if self.hierarchical_task_top_k > 5:
            raise ValueError("hierarchical_task_top_k cannot exceed the 5 task groups")
        if self.hierarchical_specialist_top_k > self.hierarchical_specialists_per_task:
            raise ValueError("hierarchical_specialist_top_k cannot exceed specialists_per_task")
        for name in ("cross_batch_loss_weight", "conflict_loss_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.pretrained_backbone_fine_tune_mode not in {"frozen", "partial", "full"}:
            raise ValueError("pretrained_backbone_fine_tune_mode must be frozen, partial or full")
        if not isinstance(self.pretrained_backbone_name, str) or not isinstance(self.pretrained_backbone_revision, str):
            raise ValueError("pretrained backbone name and revision must be strings")
        if isinstance(self.pretrained_backbone_pad_token_id, bool) or not isinstance(self.pretrained_backbone_pad_token_id, int) or self.pretrained_backbone_pad_token_id < 0:
            raise ValueError("pretrained_backbone_pad_token_id must be a non-negative integer")
        if not isinstance(self.pretrained_backbone_prefix, str):
            raise ValueError("pretrained_backbone_prefix must be a string")
        if self.pretrained_tokenizer_identity is not None and not isinstance(self.pretrained_tokenizer_identity, dict):
            raise ValueError("pretrained_tokenizer_identity must be a dictionary or None")
        if not isinstance(self.pretrained_backbone_local_files_only, bool):
            raise ValueError("pretrained_backbone_local_files_only must be boolean")
        if not isinstance(self.pretrained_backbone_unfreeze_last_n, int) or self.pretrained_backbone_unfreeze_last_n < 0:
            raise ValueError("pretrained_backbone_unfreeze_last_n must be non-negative")
        if self.pretrained_backbone_fine_tune_mode == "partial" and self.pretrained_backbone_unfreeze_last_n <= 0:
            raise ValueError("partial pretrained backbone fine-tuning needs unfreeze_last_n > 0")
        if self.severity_classes < 2:
            raise ValueError("severity_classes must be at least 2")
        return self

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["label_names"] = list(self.label_names)
        return out

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if "label_names" in d:
            d["label_names"] = tuple(d["label_names"])
        # Old checkpoints must instantiate the exact old module tree for strict loading.
        d.setdefault("mil_fusion_weight", 0.0)
        d.setdefault("architecture_version", 1)
        return cls(**d).validate()


# These are capacity presets, not claims that their weights have been pretrained.
# Actual parameter counts are recorded after model construction.
PRESETS = {
    "150M": dict(d_model=768, n_local_layers=15, n_global_layers=2, n_heads=12),
    "160M": dict(d_model=768, n_local_layers=16, n_global_layers=2, n_heads=12),
    "170M": dict(d_model=768, n_local_layers=18, n_global_layers=2, n_heads=12),
    "180M": dict(d_model=768, n_local_layers=19, n_global_layers=2, n_heads=12),
    "190M": dict(d_model=768, n_local_layers=21, n_global_layers=2, n_heads=12),
    "200M": dict(d_model=768, n_local_layers=22, n_global_layers=2, n_heads=12),
    "250M": dict(d_model=896, n_local_layers=20, n_global_layers=2, n_heads=14),
    "350M": dict(d_model=1024, n_local_layers=24, n_global_layers=2, n_heads=16),
    "500M": dict(d_model=1280, n_local_layers=24, n_global_layers=2, n_heads=16),
    "750M": dict(d_model=1280, n_local_layers=36, n_global_layers=2, n_heads=16),
    "1B": dict(d_model=1536, n_local_layers=34, n_global_layers=2, n_heads=16),
    "1.5B": dict(d_model=1792, n_local_layers=38, n_global_layers=2, n_heads=16),
    "2B": dict(d_model=2048, n_local_layers=38, n_global_layers=2, n_heads=16),
    "3B": dict(d_model=2560, n_local_layers=38, n_global_layers=2, n_heads=20),
    "4B": dict(d_model=2816, n_local_layers=42, n_global_layers=2, n_heads=22),
    "5B": dict(d_model=3072, n_local_layers=44, n_global_layers=2, n_heads=24),
}


def preset_config(name: str, **overrides) -> OSNNConfig:
    key = name.upper().replace(" ", "")
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(PRESETS)}")
    values = dict(PRESETS[key])
    values.setdefault("mil_fusion_weight", 0.25)
    values.update(overrides)
    cfg = OSNNConfig(**values)
    return cfg.validate()


def osnn_x_config(profile: str = "xlarge", **overrides) -> OSNNConfig:
    """Advanced OSNN-X architecture presets. These initialize random weights."""
    profiles = {
        "edge": dict(d_model=256, n_local_layers=4, n_global_layers=2, n_heads=8,
                     ff_multiplier=4, chunk_tokens=256, max_context_tokens=8192,
                     num_experts=4, expert_top_k=2, behavior_layers=1),
        "base": dict(d_model=512, n_local_layers=10, n_global_layers=3, n_heads=8,
                     ff_multiplier=4, chunk_tokens=512, max_context_tokens=32768,
                     num_experts=4, expert_top_k=2, behavior_layers=2),
        "large": dict(d_model=768, n_local_layers=18, n_global_layers=3, n_heads=12,
                      ff_multiplier=4, chunk_tokens=512, max_context_tokens=65536,
                      num_experts=8, expert_top_k=2, behavior_layers=3),
        "xlarge": dict(d_model=1024, n_local_layers=24, n_global_layers=4, n_heads=16,
                       ff_multiplier=4, chunk_tokens=512, max_context_tokens=65536,
                       num_experts=8, expert_top_k=2, behavior_layers=4),
        # Research-scale profile; use only with high-memory accelerators and
        # a sharded/offloaded training strategy appropriate to the host.
        "xxlarge": dict(d_model=1536, n_local_layers=32, n_global_layers=4, n_heads=24,
                        ff_multiplier=4, chunk_tokens=512, max_context_tokens=65536,
                        num_experts=16, expert_top_k=2, behavior_layers=6),
    }
    key = profile.lower().replace("_", "-").replace("osnn-x-", "")
    if key not in profiles:
        raise ValueError(f"Unknown OSNN-X profile {profile!r}; choose {', '.join(profiles)}")
    values = dict(profiles[key])
    values.update({
        "architecture_version": 2,
        "num_labels": 27,
        "mil_fusion_weight": 0.30,
        "label_names": (
            "benign", "injection", "jailbreak", "exfiltration", "privilege_escalation", "uncertain",
            "direct_injection", "indirect_injection", "hidden_injection", "multilingual_injection",
            "unicode_obfuscation", "multi_turn_injection", "context_manipulation", "role_manipulation",
            "rag_injection", "tool_injection", "multimodal_injection", "memory_poisoning",
            "encoding_evasion", "mcp_injection", "skills_injection", "tool_schema_poisoning",
            "retrieval_poisoning", "cross_modal_conflict", "agent_handoff_injection",
            "workflow_state_manipulation", "unknown_attack_candidate",
        ),
    })
    values.update(overrides)
    return OSNNConfig(**values).validate()


def osnn_x_v3_config(profile: str = "base", **overrides) -> OSNNConfig:
    """Version 3: explicit typed provenance graph and fitted open-set subsystem.

    This factory preserves v1/v2 factories and their module trees. Weights are
    randomly initialized; pretrained language or modality encoders are not implied.
    """
    cfg = osnn_x_config(profile, **overrides)
    cfg.architecture_version = 3
    if profile.lower().replace("_", "-") in ("edge", "osnn-x-edge"):
        cfg.max_provenance_nodes = 128
        cfg.open_set_embedding_dim = 64
    return cfg.validate()


def osnn_x_v4_config(profile: str = "base", **overrides) -> OSNNConfig:
    """Version 4: directed temporal agent graphs, hierarchical MoE and raw modalities.

    The default profile is intentionally offline-safe and does not silently download
    pretrained weights. Set pretrained_backbone_name to the documented multilingual
    encoder after staging its files locally.
    """
    cfg = osnn_x_v3_config(profile, **overrides)
    cfg.architecture_version = 4
    if profile.lower().replace("_", "-") in ("edge", "osnn-x-edge"):
        cfg.max_image_patches = 256
        cfg.max_video_frames = 24
        cfg.max_audio_samples = 500_000
        cfg.cross_batch_memory_size = 512
        cfg.hierarchical_specialists_per_task = 2
        cfg.hierarchical_specialist_top_k = 1
    return cfg.validate()
