"""Token-choice sparse MoE with capacity factors, overflow handling, grouped dispatch and monitoring.

No sentinel rows are run: an expert executes only on the tokens actually assigned to it."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..feed_forward import FeedForward


@dataclass
class MoEAux:
    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    load: torch.Tensor          # [E] fraction of kept assignments
    entropy: torch.Tensor       # mean router entropy (nats)
    overflow: torch.Tensor      # fraction of valid assignments dropped by capacity
    logits: torch.Tensor        # [tokens, E] router logits (for auxiliary supervision)


def switch_balance(prob_mean: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
    """E * sum_e f_e * P_e; equals 1 for perfectly uniform routing, E for full collapse."""
    return prob_mean.numel() * (load.detach() * prob_mean).sum()


class SparseMoE(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int = 2, expansion: float = 2.0,
                 ffn_kind: str = "swiglu", capacity_factor: float = 1.25, router_noise: float = 0.0,
                 dropout: float = 0.0, name: str = "moe"):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")
        self.num_experts, self.top_k, self.capacity_factor = num_experts, top_k, float(capacity_factor)
        self.router_noise, self.name = float(router_noise), name
        self.router = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.experts = nn.ModuleList(FeedForward(d_model, expansion, ffn_kind, dropout) for _ in range(num_experts))
        self.register_buffer("load_ema", torch.full((num_experts,), 1.0 / num_experts), persistent=False)
        self.register_buffer("entropy_ema", torch.zeros(()), persistent=False)
        self.register_buffer("overflow_ema", torch.zeros(()), persistent=False)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long), persistent=False)

    def _dispatch(self, flat, top_i, gate, keep, token_idx):
        out = torch.zeros_like(flat)
        expert_of = top_i.reshape(-1)
        weight = gate.reshape(-1)
        for e, expert in enumerate(self.experts):
            sel = (expert_of == e) & keep
            if not bool(sel.any()):
                continue
            rows = token_idx[sel]
            out.index_add_(0, rows, expert(flat[rows]) * weight[sel].unsqueeze(-1).to(flat.dtype))
        return out

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None):
        d = x.shape[-1]
        flat = x.reshape(-1, d)
        n = flat.shape[0]
        vmask = torch.ones(n, dtype=torch.bool, device=x.device) if valid is None else valid.reshape(-1).bool()
        logits = self.router(flat).float()
        if self.training and self.router_noise > 0:
            logits = logits + torch.randn_like(logits) * self.router_noise
        probs = torch.softmax(logits, dim=-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)
        gate = top_p / top_p.sum(-1, keepdim=True).clamp_min(1e-9)
        token_idx = torch.arange(n, device=x.device).repeat_interleave(self.top_k)
        expert_of, flat_gate = top_i.reshape(-1), gate.reshape(-1)
        live = vmask[token_idx]
        n_valid = int(vmask.sum())
        capacity = max(1, math.ceil(self.capacity_factor * self.top_k * max(n_valid, 1) / self.num_experts))
        # rank assignments inside each expert queue by gate value (stable), drop what exceeds capacity
        rank_key = torch.where(live, flat_gate, flat_gate.new_full((), -1.0))
        by_gate = rank_key.argsort(descending=True, stable=True)
        by_expert = expert_of[by_gate].argsort(stable=True)
        order = by_gate[by_expert]
        sorted_expert = expert_of[order]
        counts = torch.bincount(sorted_expert, minlength=self.num_experts)
        starts = counts.cumsum(0) - counts
        position = torch.arange(order.numel(), device=x.device) - starts[sorted_expert]
        within = torch.zeros_like(live)
        within[order] = position < capacity
        keep = within & live
        out = self._dispatch(flat, top_i, gate, keep, token_idx).view_as(x)
        valid_assign = live.float().sum().clamp_min(1.0)
        kept_per_expert = torch.zeros(self.num_experts, device=x.device).index_add_(0, expert_of, keep.float())
        load = kept_per_expert / kept_per_expert.sum().clamp_min(1.0)
        vf = vmask.float().unsqueeze(-1)
        prob_mean = (probs * vf).sum(0) / vf.sum().clamp_min(1.0)
        entropy = -(probs.clamp_min(1e-9).log() * probs).sum(-1)
        entropy = (entropy * vmask.float()).sum() / vmask.float().sum().clamp_min(1.0)
        z = (torch.logsumexp(logits, dim=-1).square() * vmask.float()).sum() / vmask.float().sum().clamp_min(1.0)
        overflow = 1.0 - keep.float().sum() / valid_assign
        if self.training or not torch.is_grad_enabled():
            with torch.no_grad():
                m = 0.9 if int(self.steps) else 0.0
                self.load_ema.mul_(m).add_(load.detach() * (1 - m))
                self.entropy_ema.mul_(m).add_(entropy.detach() * (1 - m))
                self.overflow_ema.mul_(m).add_(overflow.detach() * (1 - m))
                self.steps += 1
        out = out * vmask.view(*x.shape[:-1], 1).to(out.dtype)
        return out, MoEAux(switch_balance(prob_mean, load), z, load.detach(), entropy.detach(),
                           overflow.detach(), logits)

    @torch.no_grad()
    def report(self, dead_threshold: float = 0.1) -> dict:
        uniform = 1.0 / self.num_experts
        return {"name": self.name, "load": self.load_ema.tolist(), "entropy": float(self.entropy_ema),
                "max_entropy": math.log(self.num_experts), "overflow": float(self.overflow_ema),
                "dead_experts": [i for i, v in enumerate(self.load_ema.tolist()) if v < dead_threshold * uniform],
                "steps": int(self.steps)}
