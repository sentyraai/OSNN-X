"""Directed, relation-aware event graph encoder with continuous-time features."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DirectedTemporalRelationalEncoder(nn.Module):
    def __init__(self, input_dim: int, d_model: int, heads: int, layers: int,
                 num_relations: int = 16, dropout: float = 0.1):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.num_relations = num_relations
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.relation_embedding = nn.Embedding(num_relations, d_model)
        self.time_projection = nn.Sequential(nn.Linear(8, d_model), nn.Tanh())
        self.self_projection = nn.Linear(d_model, d_model, bias=False)
        self.message_projection = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _time_features(delta: torch.Tensor) -> torch.Tensor:
        scales = torch.tensor([1.0, 10.0, 100.0, 1000.0], device=delta.device, dtype=delta.dtype)
        phase = delta.unsqueeze(-1) / scales
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)

    def forward(self, events: torch.Tensor, event_mask: torch.Tensor,
                edge_index: torch.Tensor, edge_types: torch.Tensor,
                edge_mask: torch.Tensor, timestamps: torch.Tensor | None = None,
                timestamp_mask: torch.Tensor | None = None):
        if events.ndim != 3:
            raise ValueError("events must have shape [batch, nodes, features]")
        batch, nodes, features = events.shape
        if features != self.input_proj[0].in_features:
            raise ValueError("event feature dimension mismatch")
        if event_mask.shape != (batch, nodes) or event_mask.dtype != torch.bool:
            raise ValueError("event_mask must be boolean [batch, nodes]")
        if edge_index.ndim != 3 or edge_index.shape[0] != batch or edge_index.shape[-1] != 2:
            raise ValueError("edge_index must have shape [batch, edges, 2]")
        edges = edge_index.shape[1]
        if edge_types.shape != (batch, edges) or edge_mask.shape != (batch, edges):
            raise ValueError("edge_types and edge_mask must match [batch, edges]")
        if edge_mask.dtype != torch.bool:
            raise ValueError("edge_mask must be boolean")
        if timestamps is None:
            timestamps = events.new_zeros((batch, nodes))
            if timestamp_mask is None:
                timestamp_mask = torch.zeros((batch, nodes), dtype=torch.bool, device=events.device)
        if timestamps.shape != (batch, nodes) or not torch.isfinite(timestamps).all():
            raise ValueError("timestamps must be finite [batch, nodes]")
        if timestamp_mask is None:
            timestamp_mask = torch.ones((batch, nodes), dtype=torch.bool, device=events.device)
        if timestamp_mask.shape != (batch, nodes) or timestamp_mask.dtype != torch.bool:
            raise ValueError("timestamp_mask must be boolean [batch, nodes]")
        if edge_mask.any():
            selected = edge_index[edge_mask]
            if torch.any(selected < 0) or torch.any(selected >= nodes):
                raise ValueError("directed event edge endpoint out of bounds")
            selected_types = edge_types[edge_mask]
            if torch.any(selected_types < 0) or torch.any(selected_types >= self.num_relations):
                raise ValueError("event relation type out of bounds")
        hidden = self.input_proj(events)
        # Relative continuous-time node encoding. Values are seconds (or a documented
        # caller-selected unit); only differences are used by this encoder.
        sentinel = torch.full_like(timestamps, torch.inf)
        first_known = torch.where(timestamp_mask, timestamps, sentinel).min(dim=1, keepdim=True).values
        first_known = torch.where(torch.isfinite(first_known), first_known, torch.zeros_like(first_known))
        relative = (timestamps - first_known).masked_fill(~timestamp_mask, 0.0)
        time_node = self.time_projection(self._time_features(relative))
        hidden = hidden + time_node
        if edges:
            batch_ids = torch.arange(batch, device=events.device).unsqueeze(1).expand(batch, edges)
            src = edge_index[..., 0].long()
            dst = edge_index[..., 1].long()
            selected = edge_mask
            src_h = hidden[batch_ids[selected], src[selected]]
            src_t = timestamps[batch_ids[selected], src[selected]]
            dst_t = timestamps[batch_ids[selected], dst[selected]]
            src_time_valid = timestamp_mask[batch_ids[selected], src[selected]]
            dst_time_valid = timestamp_mask[batch_ids[selected], dst[selected]]
            delta = (dst_t - src_t).masked_fill(~(src_time_valid & dst_time_valid), 0.0)
            relation = self.relation_embedding(edge_types[selected].long())
            time_edge = self.time_projection(self._time_features(delta))
            messages = src_h + relation + time_edge
            flat = events.new_zeros((batch * nodes, hidden.shape[-1]))
            target_flat = batch_ids[selected] * nodes + dst[selected]
            flat.index_add_(0, target_flat, messages.to(flat.dtype))
            degree = events.new_zeros(batch * nodes)
            degree.index_add_(0, target_flat, torch.ones_like(target_flat, dtype=events.dtype))
            aggregate = flat.view(batch, nodes, -1) / degree.view(batch, nodes, 1).clamp_min(1.0)
            hidden = self.norm(self.self_projection(hidden) + self.message_projection(aggregate))
        safe_mask = event_mask.clone()
        if nodes:
            safe_mask[:, 0] |= ~safe_mask.any(dim=1)
        hidden = self.temporal(hidden, src_key_padding_mask=~safe_mask)
        hidden = self.output_norm(hidden) * event_mask.unsqueeze(-1).to(hidden.dtype)
        return hidden, event_mask
