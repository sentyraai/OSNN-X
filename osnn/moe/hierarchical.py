"""Two-level sparse task-to-specialist Mixture of Experts."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class HierarchicalSparseMoE(nn.Module):
    """Sparse task routing followed by task-conditioned specialist routing."""
    TASKS = ("text", "multimodal", "agent", "provenance", "open_set")

    def __init__(self, d_model: int, specialists_per_task: int = 4,
                 task_top_k: int = 2, specialist_top_k: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_tasks = len(self.TASKS)
        self.specialists_per_task = specialists_per_task
        self.task_top_k = task_top_k
        self.specialist_top_k = specialist_top_k
        if not 1 <= task_top_k <= self.num_tasks:
            raise ValueError("task_top_k must be within the task count")
        if not 1 <= specialist_top_k <= specialists_per_task:
            raise ValueError("specialist_top_k must be within specialists_per_task")
        self.task_router = nn.Linear(d_model, self.num_tasks)
        self.specialist_routers = nn.ModuleList(nn.Linear(d_model, specialists_per_task)
                                                for _ in self.TASKS)
        self.experts = nn.ModuleList(nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2),
                          nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            for _ in range(specialists_per_task)
        ]) for _ in self.TASKS)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        if x.ndim != 2:
            raise ValueError("HierarchicalSparseMoE expects [batch, hidden]")
        task_logits = self.task_router(x).float()
        task_prob = task_logits.softmax(-1)
        task_values, task_indices = task_prob.topk(self.task_top_k, dim=-1)
        task_values = task_values / task_values.sum(-1, keepdim=True).clamp_min(1e-8)
        output = torch.zeros_like(x)
        specialist_probabilities = x.new_zeros((x.shape[0], self.num_tasks, self.specialists_per_task))
        task_load = F.one_hot(task_indices[:, 0], self.num_tasks).float().mean(0)
        for task_id in range(self.num_tasks):
            rows, slots = torch.where(task_indices == task_id)
            if rows.numel() == 0:
                continue
            local_x = x.index_select(0, rows)
            logits = self.specialist_routers[task_id](local_x).float()
            probs = logits.softmax(-1)
            specialist_probabilities[rows, task_id] = probs
            values, indices = probs.topk(self.specialist_top_k, dim=-1)
            values = values / values.sum(-1, keepdim=True).clamp_min(1e-8)
            local_output = torch.zeros_like(local_x)
            for specialist_id, expert in enumerate(self.experts[task_id]):
                local_rows, local_slots = torch.where(indices == specialist_id)
                if local_rows.numel() == 0:
                    continue
                expert_out = expert(local_x.index_select(0, local_rows))
                weight = values[local_rows, local_slots].to(expert_out.dtype).unsqueeze(-1)
                local_output.index_add_(0, local_rows, expert_out * weight)
            task_weight = task_values[rows, slots].to(local_output.dtype).unsqueeze(-1)
            output.index_add_(0, rows, local_output * task_weight)
        specialist_load = specialist_probabilities.mean(0)
        specialist_balance = self.num_tasks * (
            task_load.detach() * task_prob.mean(0)
        ).sum()
        specialist_balance = specialist_balance + specialist_probabilities.square().mean()
        return self.norm(x + output), specialist_balance, {
            "task_probabilities": task_prob,
            "specialist_probabilities": specialist_probabilities,
        }
