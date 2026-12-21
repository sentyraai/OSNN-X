"""Shared tiny-model builders for the v6 tests (mirrors ``v5_helpers``)."""
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model
from v5_helpers import TINY_V5, full_inputs  # noqa: F401  (re-exported)

TINY_V6 = dict(TINY_V5, global_layers=["local_global", "linear", "retrieval", "evidence"], adaptive_depth=True, exit_every=2, min_depth=2, hierarchy_levels=3, hierarchy_min_len=3,
               max_chunks=32, memory_slots=4, ensemble_members=2, prototypes_per_class=1, svdd_centers=2, experts_per_group=1, group_top_k=2, moe_levels=["chunk", "specialist", "output"])


def tiny_config(n_local=4, n_global=4, **v6):
    options = dict(TINY_V6)
    options.update(v6)
    return OSNNConfig(vocab_size=500, d_model=32, n_local_layers=n_local, n_global_layers=n_global, n_heads=4, chunk_tokens=64, max_context_tokens=4096, num_labels=3,
                      label_names=("a", "b", "c"), architecture_version=6, hierarchical_specialists_per_task=2, num_experts=3, expert_top_k=2, max_video_frames=8,
                      vision_patch_size=8, v6=options).validate()


def tiny_model(seed=0, **v6):
    torch.manual_seed(seed)
    return build_model(tiny_config(**v6))
