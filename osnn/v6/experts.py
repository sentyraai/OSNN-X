"""V6 mixture of experts.
``RobustSparseMoE``  token-level experts: normalised float32 router (optionally cosine / "semantic" against learned expert keys, document or explicit context), adaptive top-k
                     (smallest k whose cumulative router mass reaches ``mass``), capacity with OVERFLOW RECOVERY (re-route to next-best experts, then the always-on shared expert; nothing is
                     silently zeroed), zero-initialised output gate (identity at init), EMA monitor of served AND first-choice (pre-capacity) load, dead-expert / collapse flags.
``SecurityExpertMoE`` hierarchical routing P(g, e) = P(g | x, ctx) P(e | g, x, ctx) over 13 named groups. The names are monitoring labels only; routing never reads them and no attack decision
                     is encoded in it. Specialisation must come from the losses (balance, z-loss, optional weak group supervision, task losses) and is measured with ``specialization_report``.
Costs: router O(N d_r E); experts O(N k_eff d h); capacity fill O(N log N). Hard top-k selection is not differentiable w.r.t. which expert is chosen."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .layers import FusedRMSNorm, GLUFeedForward

SECURITY_GROUPS = ("prompt_injection", "indirect_injection", "jailbreak", "multilingual_attack", "unicode_obfuscation", "context_manipulation", "rag_poisoning",
                   "tool_function_injection", "mcp_skills_injection", "agent_handoff", "memory_poisoning", "multimodal_attack", "unknown_threat")


@dataclass
class V6MoEAux:
    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    group_balance_loss: torch.Tensor
    load: torch.Tensor
    group_load: torch.Tensor
    entropy: torch.Tensor
    overflow: torch.Tensor          # share of assignments that did not fit their first-choice expert
    recovered: torch.Tensor
    dropped: torch.Tensor           # share that found no room (served by the shared expert only)
    k_mean: torch.Tensor
    logits: torch.Tensor
    group_logits: torch.Tensor | None = None
    group_probs: torch.Tensor | None = None
    preferred_load: torch.Tensor | None = None


def _fill(expert_ids, prio, used, capacity):
    """Accept assignments in descending priority while the expert queue (already ``used``) has room."""
    m = expert_ids.numel()
    if m == 0:
        return torch.zeros(0, dtype=torch.bool, device=expert_ids.device)
    by_prio = prio.argsort(descending=True, stable=True)
    order = by_prio[expert_ids[by_prio].argsort(stable=True)]
    sorted_e = expert_ids[order]
    counts = torch.bincount(sorted_e, minlength=used.numel())
    position = torch.arange(m, device=expert_ids.device) - (counts.cumsum(0) - counts)[sorted_e] + used[sorted_e]
    accept = torch.zeros(m, dtype=torch.bool, device=expert_ids.device)
    accept[order] = position < capacity
    return accept


def fill_slots(pref, prio, need, num_experts: int, capacity: int, recovery: bool):
    """Capacity-aware slot assignment with overflow recovery. pref/prio [n, S, R] (preference order, -1 = none), need [n, S].
    Returns accepted expert [n, S] (-1 none), its priority, first-try count, recovered count."""
    n, S, R = pref.shape
    dev = pref.device
    used = torch.zeros(num_experts, dtype=torch.long, device=dev)
    taken = torch.zeros(n, num_experts, dtype=torch.bool, device=dev)
    out_e, out_p = torch.full((n, S), -1, dtype=torch.long, device=dev), torch.zeros(n, S, device=dev)
    first_ok = recovered = 0
    for s in range(S):
        pending = need[:, s].clone()
        for r in range(R if recovery else 1):
            rows = pending.nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                break
            e, p = pref[rows, s, r], prio[rows, s, r]
            ok = (e >= 0) & ~taken[rows, e.clamp_min(0)]
            rows_c, e_c, p_c = rows[ok], e[ok], p[ok]
            acc = _fill(e_c, p_c, used, capacity)
            rows_a, e_a = rows_c[acc], e_c[acc]
            used += torch.bincount(e_a, minlength=num_experts)
            taken[rows_a, e_a] = True
            out_e[rows_a, s], out_p[rows_a, s] = e_a, p_c[acc].to(out_p.dtype)
            pending[rows_a] = False
            if r == 0:
                first_ok += int(rows_a.numel())
            else:
                recovered += int(rows_a.numel())
    return out_e, out_p, first_ok, recovered


class _Router(nn.Module):
    """Normalised float32 router; cosine=True: logits = cos(W x, key_e) / tau, else a linear map; optional context term."""

    def __init__(self, d: int, num_experts: int, cosine: bool, context_dim: int = 0, d_router: int = 0):
        super().__init__()
        self.cosine = cosine
        self.norm = FusedRMSNorm(d)
        dr = d_router or max(8, d // 2)
        if cosine:
            self.proj = nn.Linear(d, dr, bias=False)
            self.keys = nn.Parameter(torch.randn(num_experts, dr) * 0.02)
            self.log_tau = nn.Parameter(torch.tensor(math.log(0.1)))
        else:
            self.proj = nn.Linear(d, num_experts, bias=False)
            nn.init.normal_(self.proj.weight, std=0.02)
        self.ctx = nn.Linear(context_dim, dr if cosine else num_experts, bias=False) if context_dim else None
        if self.ctx is not None:
            nn.init.normal_(self.ctx.weight, std=0.02)

    def forward(self, x, context=None):
        h = self.proj(self.norm(x)).float()
        if self.ctx is not None and context is not None:
            h = h + self.ctx(context.to(x.dtype)).float()
        if not self.cosine:
            return h
        return F.normalize(h, dim=-1) @ F.normalize(self.keys.float(), dim=-1).t() / self.log_tau.exp().clamp(0.02, 1.0)


def _mean_prob(probs, vmask):
    vf = vmask.float().unsqueeze(-1)
    return (probs * vf).sum(0) / vf.sum().clamp_min(1.0)


class _MonitorMixin:
    def _init_monitor(self, num_experts: int, num_groups: int = 1):
        for name, size in (("load_ema", num_experts), ("pref_ema", num_experts), ("group_load_ema", num_groups)):
            self.register_buffer(name, torch.full((size,), 1.0 / size), persistent=False)
        for name in ("entropy_ema", "overflow_ema", "recovered_ema", "dropped_ema", "k_ema"):
            self.register_buffer(name, torch.zeros(()), persistent=False)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long), persistent=False)

    @torch.no_grad()
    def _update_monitor(self, aux: V6MoEAux):
        m = 0.9 if int(self.steps) else 0.0
        self.load_ema.mul_(m).add_(aux.load * (1 - m))
        self.group_load_ema.mul_(m).add_(aux.group_load * (1 - m))
        if aux.preferred_load is not None:
            self.pref_ema.mul_(m).add_(aux.preferred_load * (1 - m))
        for name, val in (("entropy_ema", aux.entropy), ("overflow_ema", aux.overflow), ("recovered_ema", aux.recovered), ("dropped_ema", aux.dropped), ("k_ema", aux.k_mean)):
            getattr(self, name).mul_(m).add_(val * (1 - m))
        self.steps += 1

    @torch.no_grad()
    def report(self, dead_threshold: float = 0.1, collapse_share: float = 0.6) -> dict:
        E = self.load_ema.numel()
        uniform, load, pref, max_ent = 1.0 / E, self.load_ema.tolist(), self.pref_ema.tolist(), math.log(E)
        rep = {"name": self.name, "load": load, "preferred_load": pref, "entropy": float(self.entropy_ema), "max_entropy": max_ent, "overflow": float(self.overflow_ema),
               "recovered": float(self.recovered_ema), "dropped": float(self.dropped_ema), "mean_k": float(self.k_ema), "steps": int(self.steps),
               "dead_experts": [i for i, v in enumerate(pref) if v < dead_threshold * uniform], "starved_experts": [i for i, v in enumerate(load) if v < dead_threshold * uniform],
               "collapsed": bool(E > 2 and (max(pref) > collapse_share or (int(self.steps) > 20 and float(self.entropy_ema) < 0.25 * max_ent)))}
        if self.group_load_ema.numel() > 1:
            rep["group_load"] = self.group_load_ema.tolist()
        return rep


def _dispatch(experts, flat, acc_e, gate, shared, out_scale, x, vmask):
    out = torch.zeros_like(flat)
    for e, expert in enumerate(experts):
        sel = acc_e == e
        if bool(sel.any()):
            rows = sel.nonzero(as_tuple=True)
            out.index_add_(0, rows[0], expert(flat[rows[0]]) * gate[sel].unsqueeze(-1).to(flat.dtype))
    if shared is not None:
        out = out + shared(flat)
    return (out * out_scale.to(out.dtype)).view_as(x) * vmask.view(*x.shape[:-1], 1).to(x.dtype)


class RobustSparseMoE(_MonitorMixin, nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int = 2, expansion: float = 1.0, ffn_kind: str = "swiglu", capacity_factor: float = 1.25,
                 dropout: float = 0.0, adaptive_topk: bool = True, mass: float = 0.8, recovery: bool = True, recovery_depth: int = 2, shared_expert: bool = True,
                 output_scale_init: float = 0.0, semantic: bool = True, context: bool = True, name: str = "moe", context_dim: int | None = None):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.E, self.k_max, self.cf, self.name = num_experts, top_k, float(capacity_factor), name
        self.adaptive, self.mass, self.recovery, self.R = bool(adaptive_topk), float(mass), bool(recovery), int(recovery_depth)
        self.explicit_context = context_dim is not None
        self.router = _Router(d_model, num_experts, semantic, context_dim if context_dim is not None else (d_model if context else 0))
        self.experts = nn.ModuleList(GLUFeedForward(d_model, expansion, ffn_kind, dropout) for _ in range(num_experts))
        self.shared = GLUFeedForward(d_model, expansion, ffn_kind, dropout) if shared_expert else None
        self.out_scale = nn.Parameter(torch.full((d_model,), float(output_scale_init)))
        self._init_monitor(num_experts)

    def forward(self, x, valid=None, context=None):
        d = x.shape[-1]
        flat = x.reshape(-1, d)
        n = flat.shape[0]
        vmask = torch.ones(n, dtype=torch.bool, device=x.device) if valid is None else valid.reshape(-1).bool()
        if context is None and self.router.ctx is not None and x.ndim == 3 and not self.explicit_context:       # document context = masked mean over the sequence
            w = (torch.ones(x.shape[:2], device=x.device, dtype=torch.bool) if valid is None else valid).unsqueeze(-1).to(x.dtype)
            context = ((x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)).expand_as(x).reshape(-1, d)
        logits = self.router(flat, context)
        probs = torch.softmax(logits, dim=-1)
        k_max = self.k_max
        sp, si = probs.topk(min(self.E, k_max + (self.R if self.recovery else 0)), dim=-1)
        include = ((sp[:, :k_max].cumsum(-1) - sp[:, :k_max]) < self.mass) if self.adaptive else torch.ones(n, k_max, dtype=torch.bool, device=x.device)
        need = include & vmask.unsqueeze(1)
        pref = torch.cat([si[:, :k_max].unsqueeze(-1), si[:, k_max:].unsqueeze(1).expand(-1, k_max, -1)], dim=-1)
        prio = torch.cat([sp[:, :k_max].unsqueeze(-1), sp[:, k_max:].unsqueeze(1).expand(-1, k_max, -1)], dim=-1)
        capacity = max(1, math.ceil(self.cf * k_max * max(int(vmask.sum()), 1) / self.E))
        acc_e, _, first_ok, recovered = fill_slots(pref, prio, need, self.E, capacity, self.recovery)
        accepted = acc_e >= 0
        gate = torch.where(accepted, probs.gather(1, acc_e.clamp_min(0)), torch.zeros_like(probs[:, :k_max]))
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-9)
        out = _dispatch(self.experts, flat, acc_e, gate, self.shared, self.out_scale, x, vmask)
        total, vf = need.sum().clamp_min(1).float(), vmask.float()
        load = torch.zeros(self.E, device=x.device).index_add_(0, acc_e[accepted], torch.ones(int(accepted.sum()), device=x.device))
        load = load / load.sum().clamp_min(1.0)
        first = torch.bincount(si[vmask, 0], minlength=self.E).float()
        entropy = ((-(probs.clamp_min(1e-9).log() * probs).sum(-1)) * vf).sum() / vf.sum().clamp_min(1.0)
        z = (torch.logsumexp(logits, -1).square() * vf).sum() / vf.sum().clamp_min(1.0)
        aux = V6MoEAux(self.E * (load.detach() * _mean_prob(probs, vmask)).sum(), z, torch.zeros((), device=x.device), load.detach(), torch.ones(1, device=x.device),
                       entropy.detach(), (1.0 - first_ok / total).detach(), torch.tensor(recovered / float(total), device=x.device), ((need & ~accepted).sum().float() / total).detach(),
                       (need.sum(-1).float() * vf).sum() / vf.sum().clamp_min(1.0), logits, preferred_load=first / first.sum().clamp_min(1.0))
        if self.training or not torch.is_grad_enabled():
            self._update_monitor(aux)
        return out, aux


class SecurityExpertMoE(_MonitorMixin, nn.Module):
    """Hierarchical (group -> expert) routing over ``groups`` x ``experts_per_group`` experts."""

    def __init__(self, d_model: int, groups: int = 13, experts_per_group: int = 2, group_top_k: int = 2, expert_top_k: int = 1, expansion: float = 1.0,
                 ffn_kind: str = "swiglu", capacity_factor: float = 1.5, dropout: float = 0.0, adaptive_topk: bool = True, mass: float = 0.8, recovery: bool = True,
                 shared_expert: bool = True, output_scale_init: float = 0.0, semantic: bool = True, context_dim: int = 0, name: str = "security"):
        super().__init__()
        if not 1 <= group_top_k <= groups or not 1 <= expert_top_k <= experts_per_group:
            raise ValueError("invalid group_top_k / expert_top_k")
        self.G, self.Eg, self.gk, self.ek, self.cf, self.name = groups, experts_per_group, group_top_k, expert_top_k, float(capacity_factor), name
        self.adaptive, self.mass, self.recovery = bool(adaptive_topk), float(mass), bool(recovery)
        self.group_router = _Router(d_model, groups, semantic, context_dim)
        self.expert_router = _Router(d_model, groups * experts_per_group, semantic, context_dim)
        self.experts = nn.ModuleList(GLUFeedForward(d_model, expansion, ffn_kind, dropout) for _ in range(groups * experts_per_group))
        self.shared = GLUFeedForward(d_model, expansion, ffn_kind, dropout) if shared_expert else None
        self.out_scale = nn.Parameter(torch.full((d_model,), float(output_scale_init)))
        self.names = SECURITY_GROUPS[:groups] if groups <= len(SECURITY_GROUPS) else tuple(f"group{i}" for i in range(groups))
        self._init_monitor(groups * experts_per_group, groups)

    def forward(self, x, valid=None, context=None):
        d = x.shape[-1]
        flat = x.reshape(-1, d)
        n, E = flat.shape[0], self.G * self.Eg
        vmask = torch.ones(n, dtype=torch.bool, device=x.device) if valid is None else valid.reshape(-1).bool()
        g_logits = self.group_router(flat, context)
        e_logits = self.expert_router(flat, context).view(n, self.G, self.Eg)
        pg, pe = torch.softmax(g_logits, -1), torch.softmax(e_logits, -1)
        sg, gi = pg.topk(self.gk, dim=-1)
        include = ((sg.cumsum(-1) - sg) < self.mass) if self.adaptive else torch.ones_like(sg, dtype=torch.bool)
        pe_sel = pe.gather(1, gi.unsqueeze(-1).expand(-1, -1, self.Eg))
        order = pe_sel.argsort(dim=-1, descending=True)
        flat_e = gi.unsqueeze(-1) * self.Eg + order
        joint = sg.unsqueeze(-1) * pe_sel.gather(-1, order)
        pref_rows, prio_rows, need_rows = [], [], []
        for s in range(self.gk):
            for t in range(self.ek):                               # slot (s, t): t-th best expert of group s first, then the rest of that group as fallback
                idx = [t] + [u for u in range(self.Eg) if u != t]
                pref_rows.append(flat_e[:, s, idx]); prio_rows.append(joint[:, s, idx]); need_rows.append(include[:, s] & vmask)
        pref, prio, need = torch.stack(pref_rows, 1), torch.stack(prio_rows, 1), torch.stack(need_rows, 1)
        capacity = max(1, math.ceil(self.cf * self.gk * self.ek * max(int(vmask.sum()), 1) / E))
        acc_e, _, first_ok, recovered = fill_slots(pref, prio, need, E, capacity, self.recovery)
        accepted = acc_e >= 0
        joint_all = (pg.unsqueeze(-1) * pe).reshape(n, -1)
        gate = torch.where(accepted, joint_all.gather(1, acc_e.clamp_min(0)), torch.zeros(n, need.shape[1], device=x.device))
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-9)
        out = _dispatch(self.experts, flat, acc_e, gate, self.shared, self.out_scale, x, vmask)
        total, vf = need.sum().clamp_min(1).float(), vmask.float()
        load = torch.zeros(E, device=x.device).index_add_(0, acc_e[accepted], torch.ones(int(accepted.sum()), device=x.device))
        load = load / load.sum().clamp_min(1.0)
        gload = load.view(self.G, self.Eg).sum(-1)
        first = torch.bincount(flat_e[vmask, 0, 0], minlength=E).float()
        entropy = ((-(pg.clamp_min(1e-9).log() * pg).sum(-1)) * vf).sum() / vf.sum().clamp_min(1.0)
        z = (torch.logsumexp(g_logits, -1).square() * vf).sum() / vf.sum().clamp_min(1.0) + (torch.logsumexp(e_logits, -1).square().mean(-1) * vf).sum() / vf.sum().clamp_min(1.0)
        aux = V6MoEAux(E * (load.detach() * _mean_prob(joint_all, vmask)).sum(), z, self.G * (gload.detach() * _mean_prob(pg, vmask)).sum(), load.detach(), gload.detach(), entropy.detach(),
                       (1.0 - first_ok / total).detach(), torch.tensor(recovered / float(total), device=x.device), ((need & ~accepted).sum().float() / total).detach(),
                       (need.sum(-1).float() * vf).sum() / vf.sum().clamp_min(1.0), joint_all.log().clamp_min(-30.0), g_logits, pg, first / first.sum().clamp_min(1.0))
        if self.training or not torch.is_grad_enabled():
            self._update_monitor(aux)
        return out, aux


def specialization_report(group_assignment: torch.Tensor, family: torch.Tensor, num_groups: int, num_families: int) -> dict:
    """Normalised mutual information between expert groups and attack families, and per-family purity (family -1 = unlabeled, ignored)."""
    keep = family >= 0
    g, f = group_assignment[keep], family[keep]
    if g.numel() == 0:
        return {"n": 0, "nmi": float("nan"), "per_family": {}}
    joint = torch.zeros(num_groups, num_families)
    joint.index_put_((g, f), torch.ones_like(g, dtype=torch.float), accumulate=True)
    p = joint / joint.sum()
    pg, pf = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
    nz = p > 0
    mi = float((p[nz] * (p[nz] / (pg @ pf)[nz]).log()).sum())
    hg, hf = float(-(pg[pg > 0] * pg[pg > 0].log()).sum()), float(-(pf[pf > 0] * pf[pf > 0].log()).sum())
    return {"n": int(g.numel()), "nmi": mi / math.sqrt(hg * hf) if hg > 0 and hf > 0 else 0.0,
            "per_family": {int(j): {"dominant_group": int(joint[:, j].argmax()), "purity": float(joint[:, j].max() / joint[:, j].sum())} for j in range(num_families) if joint[:, j].sum() > 0}}
