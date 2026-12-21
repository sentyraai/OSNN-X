"""OSNN-X advanced components: sparse experts, graph-temporal and multimodal fusion."""
from __future__ import annotations

import torch
from torch import nn


class SparseMixtureOfExperts(nn.Module):
    """Token-independent sparse top-k MoE over document representations."""
    def __init__(self, d_model: int, num_experts: int, top_k: int, dropout: float):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
            ) for _ in range(num_experts)
        ])
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        router_logits = self.router(x).float()
        probabilities = torch.softmax(router_logits, dim=-1)
        top_values, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mixed = torch.zeros_like(x)
        # Dispatch only rows selected for each expert. The routing indices are discrete;
        # gradients still flow through selected router probabilities and expert outputs.
        sentinel = x[:1] * 0.0
        for expert_id, expert in enumerate(self.experts):
            rows, slots = torch.where(top_indices == expert_id)
            # Always execute every expert using one zero sentinel row. This retains
            # genuinely sparse dispatch for real samples while making traced graphs
            # include experts that receive no row in the tracing batch.
            expert_input = torch.cat([x.index_select(0, rows), sentinel], dim=0)
            expert_values = expert(expert_input)[:-1]
            weights = top_values[rows, slots].to(expert_values.dtype).unsqueeze(-1)
            weighted = expert_values * weights
            mixed.index_add_(0, rows, weighted)
        hard_load = torch.nn.functional.one_hot(top_indices[:, 0], self.num_experts).float().mean(dim=0)
        soft_load = probabilities.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(hard_load.detach() * soft_load)
        return self.output_norm(x + mixed), balance_loss, probabilities


class AgentGraphTemporalEncoder(nn.Module):
    """Encodes ordered agent telemetry and optional explicit event-graph edges."""
    def __init__(self, input_dim: int, d_model: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.graph_self = nn.Linear(d_model, d_model, bias=False)
        self.graph_neighbour = nn.Linear(d_model, d_model, bias=False)
        self.graph_norm = nn.LayerNorm(d_model)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(temporal_layer, num_layers=layers,
                                              enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, events: torch.Tensor, event_mask: torch.Tensor | None,
                adjacency: torch.Tensor | None):
        if events.ndim != 3:
            raise ValueError("agent_events must have shape [batch, events, features]")
        batch, count, _ = events.shape
        if event_mask is None:
            event_mask = torch.ones((batch, count), dtype=torch.bool, device=events.device)
        else:
            if event_mask.shape != (batch, count):
                raise ValueError("event_mask must have shape [batch, events]")
            if event_mask.dtype != torch.bool:
                if event_mask.is_floating_point() and not torch.isfinite(event_mask).all():
                    raise ValueError("event_mask must contain finite 0/1 values")
                if not torch.all((event_mask == 0) | (event_mask == 1)):
                    raise ValueError("event_mask must contain only 0/1 values")
            event_mask = event_mask.to(device=events.device, dtype=torch.bool)
        if adjacency is not None:
            if adjacency.shape != (batch, count, count):
                raise ValueError("event_adjacency must have shape [batch, events, events]")
            if not torch.isfinite(adjacency).all() or torch.any(adjacency < 0):
                raise ValueError("event_adjacency must contain finite non-negative weights")
            adjacency = adjacency.to(device=events.device, dtype=events.dtype)
        if count == 0:
            return events.new_zeros((batch, 0, self.graph_self.out_features)), event_mask
        if adjacency is None:
            adjacency = torch.eye(count, device=events.device, dtype=events.dtype).expand(batch, -1, -1)
        valid_pair = event_mask.unsqueeze(1) & event_mask.unsqueeze(2)
        adjacency = adjacency * valid_pair.to(adjacency.dtype)
        eye = torch.eye(count, device=events.device, dtype=adjacency.dtype).unsqueeze(0)
        adjacency = adjacency + eye * event_mask.unsqueeze(-1).to(adjacency.dtype)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = adjacency / degree

        hidden = self.input_proj(events)
        neighbour = torch.bmm(normalized, hidden)
        hidden = self.graph_norm(self.graph_self(hidden) + self.graph_neighbour(neighbour))
        # Keep one key visible in fully padded rows to avoid all-masked attention NaNs;
        # pooling and fusion still use the original mask and ignore that position.
        safe_mask = event_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~safe_mask.any(dim=1))
        hidden = self.temporal(hidden, src_key_padding_mask=~safe_mask)
        hidden = self.output_norm(hidden)
        hidden = hidden * event_mask.unsqueeze(-1).to(hidden.dtype)
        return hidden, event_mask


class CrossModalContextFusion(nn.Module):
    """Cross-attends the text summary to modality and agent-event feature tokens."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.null_memory = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_summary: torch.Tensor,
                event_tokens: torch.Tensor | None, event_mask: torch.Tensor | None,
                modality_tokens: torch.Tensor | None, modality_mask: torch.Tensor | None):
        batch = text_summary.shape[0]
        memories = [self.null_memory.expand(batch, -1, -1)]
        masks = [torch.ones((batch, 1), dtype=torch.bool, device=text_summary.device)]
        if event_tokens is not None:
            memories.append(event_tokens)
            masks.append(event_mask.bool())
        if modality_tokens is not None:
            memories.append(modality_tokens)
            masks.append(modality_mask.bool())
        memory = torch.cat(memories, dim=1)
        memory_mask = torch.cat(masks, dim=1)
        attended, _ = self.attention(
            text_summary.unsqueeze(1), memory, memory,
            key_padding_mask=~memory_mask, need_weights=False,
        )
        attended = attended.squeeze(1)
        gate = self.gate(torch.cat([text_summary, attended], dim=-1))
        fused = self.norm(text_summary + self.dropout(gate * attended))
        return fused


class RelationalProvenanceEncoder(nn.Module):
    """Typed-edge graph encoder for explicit instruction and execution provenance.

    Edges are directed and relation-specific. No sequential edges are inferred;
    integrations must supply verified provenance relationships.
    """
    def __init__(self, input_dim: int, d_model: int, heads: int, layers: int,
                 num_relations: int, dropout: float):
        super().__init__()
        self.num_relations = num_relations
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.self_layers = nn.ModuleList(nn.Linear(d_model, d_model, bias=False) for _ in range(layers))
        self.relation_layers = nn.ModuleList(
            nn.ModuleList(nn.Linear(d_model, d_model, bias=False) for _ in range(num_relations))
            for _ in range(layers)
        )
        self.graph_norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(
            temporal_layer, num_layers=max(1, layers), enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor,
                edge_types: torch.Tensor, node_mask: torch.Tensor,
                edge_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if node_features.ndim != 3:
            raise ValueError("provenance_node_features must have shape [batch, nodes, features]")
        batch, nodes, _ = node_features.shape
        if nodes == 0:
            raise ValueError("provenance graph tensor must contain at least one padded node")
        if edge_index.ndim != 3 or edge_index.shape[0] != batch or edge_index.shape[-1] != 2:
            raise ValueError("provenance_edge_index must have shape [batch, edges, 2]")
        if edge_types.shape != edge_index.shape[:2] or edge_mask.shape != edge_index.shape[:2]:
            raise ValueError("provenance edge type/mask shapes must match [batch, edges]")
        if node_mask.shape != (batch, nodes):
            raise ValueError("provenance_node_mask must have shape [batch, nodes]")
        if node_mask.dtype != torch.bool or edge_mask.dtype != torch.bool:
            raise ValueError("provenance node and edge masks must be boolean")
        if not torch.isfinite(node_features).all():
            raise ValueError("provenance node features must be finite")
        if edge_mask.any():
            selected = edge_index[edge_mask]
            if torch.any(selected < 0) or torch.any(selected >= nodes):
                raise ValueError("provenance edge endpoint is outside the node range")
            selected_types = edge_types[edge_mask]
            if torch.any(selected_types < 0) or torch.any(selected_types >= self.num_relations):
                raise ValueError("provenance relation type is outside the configured range")
        hidden = self.input_proj(node_features)
        batch_ids = torch.arange(batch, device=node_features.device).unsqueeze(1).expand_as(edge_mask)
        for layer_index, relation_linears in enumerate(self.relation_layers):
            aggregate = torch.zeros_like(hidden)
            for relation_id, relation_linear in enumerate(relation_linears):
                selected_mask = edge_mask & (edge_types == relation_id)
                adjacency_flat = node_features.new_zeros(batch * nodes * nodes)
                src = edge_index[..., 0][selected_mask].long()
                dst = edge_index[..., 1][selected_mask].long()
                batch_selected = batch_ids[selected_mask].long()
                flat_indices = batch_selected * (nodes * nodes) + dst * nodes + src
                adjacency_flat.scatter_add_(
                    0, flat_indices, torch.ones_like(flat_indices, dtype=adjacency_flat.dtype)
                )
                adjacency = adjacency_flat.view(batch, nodes, nodes)
                degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
                messages = torch.bmm(adjacency / degree, hidden)
                aggregate = aggregate + relation_linear(messages)
            hidden = self.graph_norms[layer_index](
                self.self_layers[layer_index](hidden) + aggregate / (self.num_relations ** 0.5)
            )
            hidden = torch.nn.functional.gelu(hidden)
        safe_mask = node_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~safe_mask.any(dim=1))
        hidden = self.temporal(hidden, src_key_padding_mask=~safe_mask)
        hidden = self.output_norm(hidden)
        hidden = hidden * node_mask.unsqueeze(-1).to(hidden.dtype)
        valid = node_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return hidden, node_mask, pooled
