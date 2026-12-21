"""Deterministic configs/inputs used to prove v1-v4 behaviour is unchanged by the v5 work."""
import torch

from osnn.config import OSNNConfig


def golden_config(version: int) -> OSNNConfig:
    return OSNNConfig(vocab_size=300, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4, chunk_tokens=32,
                      max_context_tokens=512, num_labels=3, label_names=("a", "b", "c"), architecture_version=version,
                      num_experts=3, expert_top_k=2, hierarchical_specialists_per_task=2, max_video_frames=4,
                      vision_patch_size=8, max_image_patches=64, max_audio_samples=4000, modality_feature_dim=16,
                      agent_event_dim=20).validate()


def golden_inputs(version: int) -> dict:
    g = torch.Generator().manual_seed(7)
    inputs = {"token_ids": torch.randint(1, 300, (2, 70), generator=g),
              "attention_mask": torch.cat([torch.ones(2, 60), torch.zeros(2, 10)], 1).long()}
    if version >= 2:
        inputs.update(agent_events=torch.randn(2, 3, 20, generator=g), event_mask=torch.ones(2, 3, dtype=torch.bool),
                      modality_features=torch.randn(2, 2, 16, generator=g),
                      modality_mask=torch.ones(2, 2, dtype=torch.bool))
    if version >= 3:
        inputs.update(provenance_node_features=torch.rand(2, 3, 26, generator=g),
                      provenance_edge_index=torch.tensor([[[0, 1], [1, 2]]] * 2),
                      provenance_edge_types=torch.tensor([[0, 3]] * 2),
                      provenance_node_mask=torch.ones(2, 3, dtype=torch.bool),
                      provenance_edge_mask=torch.ones(2, 2, dtype=torch.bool))
    if version >= 4:
        inputs.update(agent_edge_index=torch.tensor([[[0, 1], [1, 2]]] * 2),
                      agent_edge_types=torch.tensor([[2, 4]] * 2), agent_edge_mask=torch.ones(2, 2, dtype=torch.bool),
                      agent_timestamps=torch.tensor([[0.0, 1.0, 2.0]] * 2),
                      agent_timestamp_mask=torch.ones(2, 3, dtype=torch.bool),
                      raw_images=torch.randn(2, 3, 16, 16, generator=g), raw_audio=torch.randn(2, 1600, generator=g),
                      raw_video_frames=torch.randn(2, 2, 3, 16, 16, generator=g))
    return inputs
