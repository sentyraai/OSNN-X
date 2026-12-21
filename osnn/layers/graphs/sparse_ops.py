"""Sparse edge-list utilities (no dense [N, N] adjacency, no per-relation Python loops)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Softmax of ``scores`` [E, H] over edges sharing the same ``index`` [E] (float32 accumulation)."""
    s = scores.float()
    seg_max = s.new_full((num_segments, s.shape[1]), float("-inf"))
    seg_max = seg_max.scatter_reduce(0, index.unsqueeze(1).expand_as(s), s, "amax", include_self=True)
    ex = torch.exp(s - seg_max[index])
    denom = s.new_zeros((num_segments, s.shape[1])).index_add_(0, index, ex)
    return (ex / denom[index].clamp_min(1e-9)).to(scores.dtype)


@dataclass
class EdgeBatch:
    batch: torch.Tensor      # [E] graph index in batch
    src: torch.Tensor        # [E] node index inside its graph
    dst: torch.Tensor
    rel: torch.Tensor        # [E] relation type id
    evidence: torch.Tensor   # [E] in (0, 1]
    num_nodes: int
    batch_size: int
    dropped: int = 0         # edges ignored because an endpoint is a padded node

    @property
    def count(self) -> int:
        return int(self.src.numel())

    @property
    def src_flat(self) -> torch.Tensor:
        return self.batch * self.num_nodes + self.src

    @property
    def dst_flat(self) -> torch.Tensor:
        return self.batch * self.num_nodes + self.dst


def build_edge_batch(edge_index, edge_types, edge_mask, node_mask, num_relations: int,
                     evidence: torch.Tensor | None = None) -> EdgeBatch:
    B, N = node_mask.shape
    if edge_index.ndim != 3 or edge_index.shape[0] != B or edge_index.shape[-1] != 2:
        raise ValueError("edge_index must have shape [batch, edges, 2]")
    if edge_types.shape != edge_index.shape[:2] or edge_mask.shape != edge_index.shape[:2]:
        raise ValueError("edge_types and edge_mask must match [batch, edges]")
    if edge_mask.dtype != torch.bool or node_mask.dtype != torch.bool:
        raise ValueError("node and edge masks must be boolean")
    if edge_mask.any():
        chosen = edge_index[edge_mask]
        if bool((chosen < 0).any() or (chosen >= N).any()):
            raise ValueError("graph edge endpoint is outside the node range")
        kinds = edge_types[edge_mask]
        if bool((kinds < 0).any() or (kinds >= num_relations).any()):
            raise ValueError("graph relation type is outside the configured range")
    if evidence is not None:
        if evidence.shape != edge_mask.shape or not torch.isfinite(evidence).all() \
                or bool((evidence < 0).any() or (evidence > 1).any()):
            raise ValueError("edge evidence must be finite values in [0, 1] with shape [batch, edges]")
    rows = torch.arange(B, device=edge_mask.device).unsqueeze(1).expand_as(edge_mask)
    src = edge_index[..., 0].long().clamp(0, max(N - 1, 0))
    dst = edge_index[..., 1].long().clamp(0, max(N - 1, 0))
    live = edge_mask & node_mask[rows, src] & node_mask[rows, dst]
    ev = torch.ones(edge_mask.shape, device=edge_mask.device) if evidence is None else evidence.float()
    return EdgeBatch(rows[live], src[live], dst[live], edge_types[live].long(), ev[live].clamp_min(1e-4), N, B,
                     int(edge_mask.sum() - live.sum()))
