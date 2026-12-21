"""Shared tiny-model builders for the v5 integration tests."""
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model

TINY_V5 = {"evidence_tokens": 2, "scale_windows": [4, 16], "latent_tokens": 4, "vision_stage_layers": [1, 1],
           "vision_region_grid": 2, "vision_global_tokens": 2, "audio_layers": 1, "audio_n_mels": 32,
           "audio_segment_seconds": 0.5, "audio_max_segments": 2, "audio_tokens_per_segment": 2,
           "video_temporal_layers": 1, "video_scene_tokens": 2, "fusion_layers": 1, "fusion_latents": 4,
           "graph_latents": 2, "global_top_chunks": 1, "modality_dropout": 0.0}


def tiny_config(**v5):
    options = dict(TINY_V5)
    options.update(v5)
    cfg = OSNNConfig(vocab_size=500, d_model=32, n_local_layers=2, n_global_layers=4, n_heads=4, chunk_tokens=64,
                     max_context_tokens=4096, num_labels=3, label_names=("a", "b", "c"), architecture_version=5,
                     hierarchical_specialists_per_task=2, num_experts=3, expert_top_k=2, max_video_frames=8,
                     vision_patch_size=8, v5=options)
    return cfg.validate()


def tiny_model(seed=0, **v5):
    torch.manual_seed(seed)
    return build_model(tiny_config(**v5))


def full_inputs(B=2, seed=0, text_len=150):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(
        token_ids=torch.randint(1, 500, (B, text_len), generator=g), attention_mask=torch.ones(B, text_len, dtype=torch.long),
        agent_events=r(B, 5, 20), event_mask=torch.ones(B, 5, dtype=torch.bool),
        # in-degree 2 at node 2 so attention scores are not trivially normalised away (softmax over 1 edge)
        agent_edge_index=torch.tensor([[[0, 2], [1, 2], [2, 3], [3, 4], [2, 4]]] * B),
        agent_edge_types=torch.tensor([[2, 4, 0, 8, 5]] * B), agent_edge_mask=torch.ones(B, 5, dtype=torch.bool),
        agent_timestamps=torch.arange(5).float().repeat(B, 1), agent_timestamp_mask=torch.ones(B, 5, dtype=torch.bool),
        event_adjacency=torch.ones(B, 5, 5),
        raw_images=r(B, 3, 32, 32), raw_audio=r(B, 6000), audio_lengths=torch.tensor(([6000, 3000] * B)[:B]),
        raw_video_frames=r(B, 3, 3, 32, 32), video_timestamps=torch.tensor([[0.0, 1.0, 2.5]] * B),
        video_duration=torch.full((B,), 4.0),
        provenance_node_features=torch.rand(B, 4, 26, generator=g),
        provenance_edge_index=torch.tensor([[[0, 2], [1, 2], [2, 3], [1, 3]]] * B),
        provenance_edge_types=torch.tensor([[0, 3, 13, 1]] * B), provenance_edge_mask=torch.ones(B, 4, dtype=torch.bool),
        modality_features=r(B, 2, 256),
    )
