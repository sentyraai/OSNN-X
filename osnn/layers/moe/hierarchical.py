"""Two-level routing: task groups -> specialist experts, with balancing restricted to active groups."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..feed_forward import FeedForward
from .sparse import MoEAux, switch_balance


class HierarchicalMoE(nn.Module):
    def __init__(self, d_model: int, groups: int, experts_per_group: int, top_k_groups: int = 1,
                 top_k_experts: int = 1, expansion: float = 2.0, ffn_kind: str = "swiglu",
                 capacity_factor: float = 1.5, dropout: float = 0.0, name: str = "task_specialist"):
        super().__init__()
        if not 1 <= top_k_groups <= groups or not 1 <= top_k_experts <= experts_per_group:
            raise ValueError("invalid hierarchical top-k")
        self.groups, self.per_group = groups, experts_per_group
        self.top_k_groups, self.top_k_experts = top_k_groups, top_k_experts
        self.capacity_factor, self.name = float(capacity_factor), name
        self.group_router = nn.Linear(d_model, groups, bias=False)
        self.specialist_routers = nn.ModuleList(nn.Linear(d_model, experts_per_group, bias=False) for _ in range(groups))
        for r in (self.group_router, *self.specialist_routers):
            nn.init.normal_(r.weight, std=0.02)
        self.experts = nn.ModuleList(
            nn.ModuleList(FeedForward(d_model, expansion, ffn_kind, dropout) for _ in range(experts_per_group))
            for _ in range(groups))
        self.register_buffer("group_load_ema", torch.full((groups,), 1.0 / groups), persistent=False)
        self.register_buffer("expert_load_ema", torch.full((groups, experts_per_group), 1.0 / experts_per_group),
                             persistent=False)
        self.register_buffer("entropy_ema", torch.zeros(()), persistent=False)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None):
        d = x.shape[-1]
        flat = x.reshape(-1, d)
        n = flat.shape[0]
        vmask = torch.ones(n, dtype=torch.bool, device=x.device) if valid is None else valid.reshape(-1).bool()
        n_valid = vmask.float().sum().clamp_min(1.0)
        g_logits = self.group_router(flat).float()
        g_probs = torch.softmax(g_logits, dim=-1)
        gp, gi = g_probs.topk(self.top_k_groups, dim=-1)
        gp = gp / gp.sum(-1, keepdim=True).clamp_min(1e-9)
        out = torch.zeros_like(flat)
        spec_balance = flat.new_zeros(()).float()
        spec_z = flat.new_zeros(()).float()
        active_groups, overflow_num, assign_den = 0, flat.new_zeros(()).float(), flat.new_zeros(()).float()
        group_hits = torch.zeros(self.groups, device=x.device)
        expert_hits = torch.zeros(self.groups, self.per_group, device=x.device)
        for g in range(self.groups):
            hit = (gi == g) & vmask.unsqueeze(-1)            # [n, k_g]
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue                                      # inactive group: no compute, no balance term
            active_groups += 1
            weight = (gp * hit.float()).sum(-1)[rows]
            group_hits[g] = rows.numel()
            xs = flat[rows]
            s_logits = self.specialist_routers[g](xs).float()
            s_probs = torch.softmax(s_logits, dim=-1)
            sp, si = s_probs.topk(self.top_k_experts, dim=-1)
            sp = sp / sp.sum(-1, keepdim=True).clamp_min(1e-9)
            n_g = rows.numel()
            capacity = max(1, math.ceil(self.capacity_factor * self.top_k_experts * n_g / self.per_group))
            local = torch.arange(n_g, device=x.device).repeat_interleave(self.top_k_experts)
            e_flat, g_flat = si.reshape(-1), sp.reshape(-1)
            by_gate = g_flat.argsort(descending=True, stable=True)
            order = by_gate[e_flat[by_gate].argsort(stable=True)]
            se = e_flat[order]
            counts = torch.bincount(se, minlength=self.per_group)
            pos = torch.arange(order.numel(), device=x.device) - (counts.cumsum(0) - counts)[se]
            keep = torch.zeros_like(e_flat, dtype=torch.bool)
            keep[order] = pos < capacity
            ys = torch.zeros_like(xs)
            for e in range(self.per_group):
                sel = (e_flat == e) & keep
                if bool(sel.any()):
                    idx = local[sel]
                    ys.index_add_(0, idx, self.experts[g][e](xs[idx]) * g_flat[sel].unsqueeze(-1).to(xs.dtype))
            out.index_add_(0, rows, ys * weight.unsqueeze(-1).to(ys.dtype))
            kept = torch.zeros(self.per_group, device=x.device).index_add_(0, e_flat, keep.float())
            expert_hits[g] = kept
            load = kept / kept.sum().clamp_min(1.0)
            share = n_g / float(n_valid)                       # weight a group by the tokens it really served
            spec_balance = spec_balance + share * switch_balance(s_probs.mean(0), load)
            spec_z = spec_z + share * torch.logsumexp(s_logits, -1).square().mean()
            overflow_num = overflow_num + (1.0 - keep.float().mean()) * order.numel()
            assign_den = assign_den + order.numel()
        group_load = group_hits / group_hits.sum().clamp_min(1.0)
        vf = vmask.float().unsqueeze(-1)
        group_prob_mean = (g_probs * vf).sum(0) / vf.sum().clamp_min(1.0)
        group_balance = switch_balance(group_prob_mean, group_load)
        group_z = (torch.logsumexp(g_logits, -1).square() * vmask.float()).sum() / n_valid
        with torch.no_grad():
            m = 0.9 if int(self.steps) else 0.0
            self.group_load_ema.mul_(m).add_(group_load * (1 - m))
            row_sum = expert_hits.sum(-1, keepdim=True)
            active = row_sum.squeeze(-1) > 0
            normalised = expert_hits / row_sum.clamp_min(1.0)
            self.expert_load_ema[active] = self.expert_load_ema[active] * m + normalised[active] * (1 - m)
            self.steps += 1
        entropy = -(g_probs.clamp_min(1e-9).log() * g_probs).sum(-1)
        entropy = (entropy * vmask.float()).sum() / n_valid
        with torch.no_grad():
            self.entropy_ema.mul_(0.9 if int(self.steps) > 1 else 0.0).add_(entropy.detach() * (0.1 if int(self.steps) > 1 else 1.0))
        aux = MoEAux(group_balance + spec_balance, group_z + spec_z, group_load.detach(), entropy.detach(),
                     (overflow_num / assign_den.clamp_min(1.0)).detach(), g_logits)
        out = out.view_as(x) * (vmask.view(*x.shape[:-1], 1)).to(out.dtype)
        return out, aux

    @torch.no_grad()
    def report(self, dead_threshold: float = 0.1) -> dict:
        uniform = 1.0 / self.per_group
        return {"name": self.name, "group_load": self.group_load_ema.tolist(), "entropy": float(self.entropy_ema),
                "max_entropy": math.log(self.groups),
                "dead_groups": [g for g, v in enumerate(self.group_load_ema.tolist()) if v < dead_threshold / self.groups],
                "dead_experts": [(g, e) for g in range(self.groups) for e in range(self.per_group)
                                 if float(self.expert_load_ema[g, e]) < dead_threshold * uniform
                                 and float(self.group_load_ema[g]) >= dead_threshold / self.groups],
                "steps": int(self.steps)}
