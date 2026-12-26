"""OSNN-X v6 options (``OSNNConfig.v6``). ``OSNNV6Options`` extends the v5 option set (same names / meanings for every reused component) and adds the
v6 fields; validation of the shared part is delegated to the v5 validator so the two cannot drift apart."""
from __future__ import annotations

from dataclasses import dataclass, fields

from ..v5.config import GLOBAL_LAYER_KINDS, HEAD_NAMES, OSNNV5Options

V6_GLOBAL_KINDS = GLOBAL_LAYER_KINDS + ("linear", "retrieval", "glcomm")
V6_HEAD_NAMES = HEAD_NAMES + ("prototype", "ensemble")
_V5_ALIAS = {"linear": "full", "retrieval": "full", "glcomm": "evidence"}   # v6-only kinds validate through the v5 kind with the same data needs
ROPE_VARIANTS = ("standard", "linear", "ntk", "yarn")
ATTENTION_KINDS = ("exact", "linear", "hybrid")
FEATURE_MAPS = ("elu", "favor")
HIERARCHIES = ("fixed", "boundary")
INTERACTIONS = ("v5", "bilinear")
MOE_IMPLS = ("v5", "v6")
FFN_KINDS_V6 = ("gelu", "swiglu", "geglu", "reglu", "gated_mlp")
V6_NORMS = ("layernorm", "rmsnorm")


@dataclass
class OSNNV6Options(OSNNV5Options):
    # ---- numerical kernels / layers
    fused_kernels: bool = True            # fused QKV + fused gate/up projection + F.rms_norm (numerically equivalent)
    attention_gate: str = "none"          # none | head | element: gated attention (changes the parameters)
    rope_variant: str = "standard"        # standard | linear (position interpolation) | ntk | yarn
    rope_scale: float = 1.0
    rope_train_length: int = 0            # positions trained on (0 -> chunk_tokens); used by yarn
    rope_fraction: float = 1.0            # fraction of head_dim that is rotated (partial RoPE)
    global_rope_variant: str = "standard"
    global_rope_scale: float = 1.0
    global_rope_train_length: int = 0     # in chunk units (0 -> 8)
    local_attention: str = "exact"        # exact | linear | hybrid (hybrid: every ``hybrid_exact_every``-th layer exact)
    hybrid_exact_every: int = 4
    linear_feature_map: str = "elu"       # elu | favor (positive random features)
    linear_features: int = 0              # favor feature count (0 -> 2 * head_dim)
    linear_rope: bool = True              # RoFormer-style rotation of the numerator features
    ffn_down_rank: int = 0                # >0: low-rank down projection (parameter-efficient FFN)
    # ---- adaptive depth
    adaptive_depth: bool = False
    exit_layers: list | None = None       # layer counts after which an exit head exists (None -> every exit_every)
    exit_every: int = 4
    min_depth: int = 4
    exit_halt_threshold: float = 0.9
    exit_max_uncertainty: float = 0.25
    exit_max_risk: float = 0.3
    adaptive_at_inference: bool = False   # off by default: inference runs full depth unless enabled
    # ---- hierarchy / memory
    hierarchy: str = "boundary"           # fixed (v5 windows) | boundary (learned boundaries + hints)
    hierarchy_levels: int = 3
    hierarchy_min_len: int = 4            # per-level cap = previous cap / hierarchy_min_len
    boundary_target_rate: float = 0.25
    use_boundary_hints: bool = True
    cross_document_memory: bool = False   # needs explicit ``memory_vectors`` input; otherwise never consulted
    memory_slots: int = 16
    # ---- global reasoning
    retrieval_top_k: int = 4
    adaptive_aggregation: bool = True
    # ---- cross-modal
    fusion_interaction: str = "bilinear"  # v5 (existing conflict module) | bilinear (low-rank interaction + MLP)
    interaction_rank: int = 0             # 0 -> d_model // 4
    interaction_center: bool = True
    interaction_align: bool = True
    interaction_token_readout: bool = True
    # ---- experts
    moe_impl: str = "v6"
    expert_groups: int = 13
    experts_per_group: int = 2
    group_top_k: int = 2
    adaptive_topk: bool = True
    adaptive_topk_mass: float = 0.8
    router_context: bool = True
    router_semantic: bool = True
    overflow_recovery: bool = True
    shared_expert: bool = True
    moe_output_scale_init: float = 0.0    # zero-init MoE residual gate => the MoE starts as the identity map
    router_lr_multiplier: float = 0.5
    # ---- graphs
    graph_adaptive_neighborhood: bool = True
    graph_trust_boundary: bool = True
    # ---- heads / uncertainty
    ordinal_severity: bool = True
    benign_label_index: int = 0           # label column meaning 'benign / normal' (v4 / v5 convention); excluded from the attack signal
    prototypes_per_class: int = 2
    ensemble_members: int = 4
    svdd_centers: int = 4
    flag_bits: int = 8                    # obfuscation flag bag per token (0 disables the stream)

    def validate(self, cfg) -> "OSNNV6Options":
        if self.attention_gate not in ("none", "head", "element"):
            raise ValueError("attention_gate must be none | head | element")
        kinds = self.resolved_global_layers(cfg.n_global_layers)
        if len(kinds) != cfg.n_global_layers or any(k not in V6_GLOBAL_KINDS for k in kinds):
            raise ValueError(f"global_layers must list {cfg.n_global_layers} kinds from {V6_GLOBAL_KINDS}")
        if any(h not in V6_HEAD_NAMES for h in self.heads):
            raise ValueError(f"unknown head name; choose from {V6_HEAD_NAMES}")
        view = OSNNV5Options.from_dict({f.name: getattr(self, f.name) for f in fields(OSNNV5Options)})
        view.global_layers = [_V5_ALIAS.get(k, k) for k in kinds]
        view.heads = [h for h in self.heads if h in HEAD_NAMES]
        view.ffn = "swiglu" if self.ffn == "reglu" else self.ffn          # reglu is v6-only; the v5 validator knows the other kinds
        view.validate(cfg)
        if self.ffn not in FFN_KINDS_V6 or self.norm not in V6_NORMS:
            raise ValueError(f"ffn must be in {FFN_KINDS_V6} and norm in {V6_NORMS}")
        if self.ffn == "reglu" and self.moe_impl == "v5" and any(l in ("chunk", "modality", "task", "specialist") for l in self.moe_levels):
            raise ValueError("ffn='reglu' needs moe_impl='v6' (the v5 experts have no ReGLU feed-forward)")
        if self.ffn == "reglu" and "latent" in kinds:
            raise ValueError("'latent' global layers reuse the v5 block, which has no ReGLU feed-forward; choose another ffn or layer kind")
        if self.rope_variant not in ROPE_VARIANTS or self.global_rope_variant not in ROPE_VARIANTS:
            raise ValueError(f"rope variants must be in {ROPE_VARIANTS}")
        if self.rope_scale < 1.0 or self.global_rope_scale < 1.0 or not 0.0 < self.rope_fraction <= 1.0:
            raise ValueError("rope scales must be >= 1 and rope_fraction in (0, 1]")
        if int((cfg.d_model // cfg.n_heads) * self.rope_fraction) // 2 < 1:
            raise ValueError("rope_fraction leaves fewer than two rotated dimensions")
        if self.local_attention not in ATTENTION_KINDS or self.linear_feature_map not in FEATURE_MAPS:
            raise ValueError(f"local_attention in {ATTENTION_KINDS}, linear_feature_map in {FEATURE_MAPS}")
        if self.local_attention != "exact" and (self.local_pattern != "full" or self.relative_bias):
            raise ValueError("linear attention is only defined for key-padding masks (local_pattern='full') and has no relative bias")
        if self.hybrid_exact_every < 1 or self.linear_features < 0 or self.ffn_down_rank < 0:
            raise ValueError("invalid hybrid_exact_every / linear_features / ffn_down_rank")
        if self.exit_every < 1 or self.min_depth < 1 or (self.adaptive_depth and self.min_depth > cfg.n_local_layers):
            raise ValueError("min_depth must be in [1, n_local_layers] (when adaptive_depth is on) and exit_every >= 1")
        if self.adaptive_depth and cfg.n_local_layers < 2:
            raise ValueError("adaptive depth needs at least two local layers")
        if self.exit_layers is not None and any((not isinstance(n, int)) or not 1 <= n < cfg.n_local_layers for n in self.exit_layers):
            raise ValueError("exit_layers must be layer counts in [1, n_local_layers - 1]")
        if not (0 < self.exit_halt_threshold <= 1 and 0 < self.exit_max_uncertainty <= 1 and 0 < self.exit_max_risk <= 1):
            raise ValueError("exit thresholds must be in (0, 1]")
        if self.hierarchy not in HIERARCHIES or self.fusion_interaction not in INTERACTIONS or self.moe_impl not in MOE_IMPLS:
            raise ValueError("invalid hierarchy / fusion_interaction / moe_impl")
        if not 1 <= self.hierarchy_levels <= 4 or self.hierarchy_min_len < 2 or not 0 < self.boundary_target_rate < 1:
            raise ValueError("invalid hierarchy options")
        if self.memory_slots < 1 or self.retrieval_top_k < 1 or not 0 <= self.interaction_rank <= cfg.d_model:
            raise ValueError("invalid memory_slots / retrieval_top_k / interaction_rank")
        if self.expert_groups < 1 or self.experts_per_group < 1 or not 1 <= self.group_top_k <= self.expert_groups:
            raise ValueError("invalid expert_groups / experts_per_group / group_top_k")
        if not 0 < self.adaptive_topk_mass <= 1 or self.moe_output_scale_init < 0 or self.router_lr_multiplier <= 0:
            raise ValueError("invalid adaptive_topk_mass / moe_output_scale_init / router_lr_multiplier")
        if min(self.prototypes_per_class, self.ensemble_members, self.svdd_centers) < 1 or not 0 <= self.flag_bits <= 12:
            raise ValueError("invalid prototype / ensemble / svdd / flag_bits sizes")
        if not 0 <= self.benign_label_index < cfg.num_labels:
            raise ValueError("benign_label_index must be a valid label column")
        return self
