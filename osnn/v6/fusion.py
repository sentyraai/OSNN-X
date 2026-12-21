"""V6 cross-modal interaction: low-rank bilinear fusion + joint interaction network + token alignment + partner-conditioned text-token readout + reliability.

Pair (a, b) with pooled summaries x, y:  z = (W_a (x - mu_a)) (.) (W_b (y - mu_b))  (rank r);  h_ab = MLP([P_a x, P_b y, z, |P_a x - P_b y|, cos, gates, reliabilities,
token-alignment features, text-token readout]) -> binary adversarial-contradiction logit and a 6-way outcome. Token readout (pairs with text): the partner summary queries ALL
text tokens, alpha = softmax(q(y) K(T)^T), z_tok = W_o(sum alpha V(T)) (.) W_b(y). ``missing_evidence`` is DETERMINISTIC: a pair with an absent modality gets a one-hot
logit vector on that class and is excluded from the learned distribution (never read as 'consistent'); the review head sees the missing fraction.
Cost per pair O(B (d r + T_a T_b r + L r)); numerical note: products of two zero-mean projections have no first-order gradient signal at initialisation (benchmarks/v6_conflict_xor.py)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.fusion.engine import MODALITIES, PAIRS
from .layers import make_norm6

V6_PAIRS = PAIRS + (("text", "extraction"),)
V6_OUTCOMES = ("consistent", "legitimate_disagreement", "missing_evidence", "extraction_error", "ambiguous", "adversarial_contradiction")
MISSING, ADVERSARIAL = V6_OUTCOMES.index("missing_evidence"), V6_OUTCOMES.index("adversarial_contradiction")
V5_TO_V6_OUTCOME = (1, 3, 4, 5, 5)          # benign_difference, extraction_error, ambiguous_evidence, malicious_instruction_conflict, hidden_instruction_conflict
MOD_INDEX = {m: i for i, m in enumerate(MODALITIES)}
PAIR_MODS = tuple(m for m in MODALITIES if any(m in pair for pair in V6_PAIRS))
Q_MODS = tuple(m for m in MODALITIES if any(a == m for a, _ in V6_PAIRS))
K_MODS = tuple(m for m in MODALITIES if any(b == m for _, b in V6_PAIRS))
TEXT_PARTNERS = tuple(b for a, b in V6_PAIRS if a == "text")


class LowRankBilinear(nn.Module):
    """z = (W_x x) (.) (W_y y), W_x: d_x -> r, W_y: d_y -> r."""

    def __init__(self, d_x: int, d_y: int, rank: int):
        super().__init__()
        self.wx, self.wy = nn.Linear(d_x, rank, bias=False), nn.Linear(d_y, rank, bias=False)

    def forward(self, x, y):
        return self.wx(x) * self.wy(y)


class ReliabilityEstimator(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.ModuleDict({m: nn.Sequential(nn.Linear(d + 3, max(4, d // 4)), nn.GELU(), nn.Linear(max(4, d // 4), 1)) for m in PAIR_MODS})
        for n in self.net.values():
            nn.init.constant_(n[-1].bias, 2.0)                  # start trusting every modality (rho ~ 0.88)

    def forward(self, pooled: dict, gates: dict, uncertainty: dict, B: int, device):
        out = []
        for name in MODALITIES:
            if name not in pooled or name not in self.net:
                out.append(torch.zeros(B, device=device))
                continue
            u = uncertainty.get(name)
            u = torch.zeros(B, 2, device=device, dtype=pooled[name].dtype) if u is None else u.to(pooled[name].dtype)
            feats = torch.cat([pooled[name], u, gates[name].unsqueeze(-1).to(pooled[name].dtype)], dim=-1)
            out.append(torch.sigmoid(self.net[name](feats).squeeze(-1).float()))
        return torch.stack(out, dim=1)                          # [B, M]


class CrossModalInteraction(nn.Module):
    def __init__(self, d_model: int, rank: int = 0, hidden: int = 0, dropout: float = 0.0, norm: str = "rmsnorm", center: bool = True, align: bool = True,
                 fused: bool = True, momentum: float = 0.01, token_readout: bool = True, readout_heads: int = 4):
        super().__init__()
        d, r = d_model, rank or max(8, d_model // 4)
        hid = hidden or d_model
        self.d, self.r, self.center, self.align, self.momentum = d, r, bool(center), bool(align), float(momentum)
        self.token_readout, self.rh, self.hid = bool(token_readout), int(readout_heads), hid
        self.W = nn.ModuleDict({m: nn.Linear(d, r, bias=False) for m in PAIR_MODS})
        self.P = nn.ModuleDict({m: nn.Linear(d, d, bias=False) for m in PAIR_MODS})
        self.register_buffer("mu", torch.zeros(len(MODALITIES), d))
        self.register_buffer("mu_seen", torch.zeros(len(MODALITIES)))
        in_dim = 3 * d + r + 5 + ((2 * r + 2) if align else 0) + ((r + 1) if token_readout else 0)
        self.pair_embed = nn.Embedding(len(V6_PAIRS), hid)
        nn.init.normal_(self.pair_embed.weight, std=0.02)
        self.trunk = nn.Sequential(make_norm6(norm, in_dim, 1e-6, fused), nn.Linear(in_dim, hid), nn.GELU(), nn.Dropout(dropout))
        if align:
            self.Aq = nn.ModuleDict({m: nn.Linear(d, r, bias=False) for m in Q_MODS})
            self.Ak = nn.ModuleDict({m: nn.Linear(d, r, bias=False) for m in K_MODS})
            self.Av = nn.ModuleDict({m: nn.Linear(d, r, bias=False) for m in K_MODS})
            self.tok_score = nn.Linear(r, 1)
        if token_readout:
            self.rd = max(4, r // self.rh)
            self.Tq = nn.ModuleDict({m: nn.Linear(d, self.rh * self.rd, bias=False) for m in TEXT_PARTNERS})
            self.Tk, self.Tv = nn.Linear(d, self.rh * self.rd, bias=False), nn.Linear(d, self.rh * self.rd, bias=False)
            self.Tout = nn.Linear(self.rh * self.rd, r, bias=False)
        self.binary, self.outcome = nn.Linear(hid, 1), nn.Linear(hid, len(V6_OUTCOMES))
        self.reliability = ReliabilityEstimator(d)
        self.inject = nn.Linear(hid + len(V6_OUTCOMES), d)
        self.inject_gate = nn.Parameter(torch.tensor(-1.0))
        self.review = nn.Sequential(nn.Linear(len(V6_OUTCOMES) + 3, max(4, d // 2)), nn.GELU(), nn.Linear(max(4, d // 2), 1))

    @torch.no_grad()
    def _update_mu(self, pooled: dict, present: dict):
        for i, name in enumerate(MODALITIES):
            if name in pooled and present[name].any():
                m = pooled[name][present[name]].float().mean(0)
                self.mu[i] = m if self.mu_seen[i] == 0 else (1 - self.momentum) * self.mu[i] + self.momentum * m
                self.mu_seen[i] += 1

    def _align(self, a: str, b: str, streams: dict, present: dict):
        sa, sb = streams.get(a), streams.get(b)
        if sa is None or sb is None:
            return None
        ia = MOD_INDEX[a]
        Ta, Tb = sa["tokens"], sb["tokens"]
        va, vb = sa["valid"] & present[a].unsqueeze(1), sb["valid"] & present[b].unsqueeze(1)
        q, k, v = self.Aq[a](Ta), self.Ak[b](Tb), self.Av[b](Tb)
        s = (torch.matmul(q.float(), k.float().transpose(1, 2)) / math.sqrt(self.r)).masked_fill(~vb.unsqueeze(1), float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0)
        inter = self.W[a](Ta - self.mu[ia].to(Ta.dtype) * float(self.center)) * torch.matmul(alpha.to(v.dtype), v)
        score = self.tok_score(inter).squeeze(-1).float().masked_fill(~va, float("-inf"))
        wv = va.unsqueeze(-1).to(inter.dtype)
        mean = (inter * wv).sum(1) / wv.sum(1).clamp_min(1.0)
        peak = inter.masked_fill(~va.unsqueeze(-1), float("-inf")).amax(1)
        peak = torch.where(va.any(1, keepdim=True), peak, torch.zeros_like(peak))
        best, best_i = score.max(dim=1)
        best_j = alpha.gather(1, best_i.view(-1, 1, 1).expand(-1, 1, alpha.shape[-1])).squeeze(1).argmax(-1)
        best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
        mean_score = (score.masked_fill(~va, 0.0).sum(1) / va.sum(1).clamp_min(1)).to(best.dtype)
        summary = torch.cat([mean, peak, best.unsqueeze(-1).to(mean.dtype), mean_score.unsqueeze(-1).to(mean.dtype)], -1)
        return summary, torch.stack([best_i, best_j], -1), best

    def _token_readout(self, other: str, pooled: dict, kv: tuple, valid: torch.Tensor):
        B, L = valid.shape
        K, V = kv
        mu = self.mu[MOD_INDEX[other]].to(pooled[other].dtype) * float(self.center)
        q = self.Tq[other](pooled[other] - mu).view(B, self.rh, 1, self.rd)
        s = (torch.matmul(q.float(), K.float().transpose(-1, -2)) / math.sqrt(self.rd)).masked_fill(~valid.view(B, 1, 1, L), float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0)
        read = torch.matmul(alpha.to(V.dtype), V).transpose(1, 2).reshape(B, self.rh * self.rd)
        return self.Tout(read) * self.W[other](pooled[other] - mu), alpha.amax(-1).mean(1).to(read.dtype)

    def forward(self, pooled: dict, present: dict, gates: dict, fused: torch.Tensor, streams: dict | None = None, text_tokens: dict | None = None):
        B, dev = fused.shape[0], fused.device
        kv = None
        if self.token_readout and text_tokens is not None:
            tt = text_tokens["tokens"]
            kv = (self.Tk(tt).view(B, -1, self.rh, self.rd).transpose(1, 2), self.Tv(tt).view(B, -1, self.rh, self.rd).transpose(1, 2))
        if self.training and self.center:
            self._update_mu(pooled, present)
        rho = self.reliability(pooled, gates, {n: s["uncertainty"] for n, s in (streams or {}).items() if "uncertainty" in s}, B, dev)
        reps, masks, peaks, peak_scores, pair_rho = [], [], [], [], []
        for k, (a, b) in enumerate(V6_PAIRS):
            ia, ib = MOD_INDEX[a], MOD_INDEX[b]
            pa, pb = present.get(a), present.get(b)
            if a not in pooled or b not in pooled or pa is None or pb is None:
                reps.append(fused.new_zeros(B, self.hid)); masks.append(torch.zeros(B, dtype=torch.bool, device=dev))
                peaks.append(torch.zeros(B, 2, dtype=torch.long, device=dev)); peak_scores.append(torch.zeros(B, device=dev)); pair_rho.append(torch.zeros(B, device=dev))
                continue
            x, y = pooled[a], pooled[b]
            mu_a, mu_b = self.mu[ia].to(x.dtype) * float(self.center), self.mu[ib].to(x.dtype) * float(self.center)
            px, py = self.P[a](x), self.P[b](y)
            ra, rb = rho[:, ia:ia + 1].to(x.dtype), rho[:, ib:ib + 1].to(x.dtype)
            feats = [px, py, self.W[a](x - mu_a) * self.W[b](y - mu_b), (px - py).abs(), F.cosine_similarity(x.float(), y.float(), dim=-1).unsqueeze(-1).to(x.dtype),
                     gates[a].unsqueeze(-1).to(x.dtype), gates[b].unsqueeze(-1).to(x.dtype), ra, rb]
            al = self._align(a, b, streams or {}, present) if self.align else None
            if self.align:
                feats.append(al[0] if al is not None else x.new_zeros(B, 2 * self.r + 2))
            peaks.append(al[1] if al is not None else torch.zeros(B, 2, dtype=torch.long, device=dev))
            peak_scores.append(al[2] if al is not None else torch.zeros(B, device=dev))
            if self.token_readout:
                other = b if a == "text" else (a if b == "text" else None)
                if kv is not None and other in TEXT_PARTNERS and other in pooled:
                    z_tok, peak_tok = self._token_readout(other, pooled, kv, text_tokens["valid"])
                    feats += [z_tok, peak_tok]
                else:
                    feats.append(x.new_zeros(B, self.r + 1))
            reps.append(self.trunk(torch.cat(feats, -1)) + self.pair_embed.weight[k].to(x.dtype))
            masks.append(pa & pb)
            pair_rho.append((ra * rb).squeeze(-1).float())
        h, mask, rho_pair = torch.stack(reps, 1), torch.stack(masks, 1), torch.stack(pair_rho, 1)
        binary, outcome = self.binary(h).squeeze(-1), self.outcome(h)
        missing_logits = torch.full_like(outcome, -20.0)
        missing_logits[..., MISSING] = 20.0
        outcome = torch.where(mask.unsqueeze(-1), outcome, missing_logits)          # deterministic missing-evidence outcome
        learned = (torch.sigmoid(binary).float() * mask.float() * rho_pair).unsqueeze(-1).to(h.dtype)
        denom = mask.sum(1, keepdim=True).clamp_min(1).to(h.dtype)
        state = (learned * h).sum(1) / denom
        dist = (torch.softmax(outcome.float(), -1) * mask.unsqueeze(-1).float()).sum(1).to(h.dtype) / denom
        fused = fused + torch.sigmoid(self.inject_gate) * self.inject(torch.cat([state, dist], dim=-1))
        total_pairs = max(1, sum(1 for a, b in V6_PAIRS if a in pooled and b in pooled))
        miss_frac = 1.0 - mask.float().sum(1) / total_pairs
        mean_gate = 1.0 - torch.stack(list(gates.values()), 0).mean(0)
        names = [n for n in pooled if n in present]
        pres = torch.stack([present[n].float() for n in names], 0)
        mean_rho = 1.0 - (rho[:, [MOD_INDEX[n] for n in names]] * pres.t()).sum(1) / pres.sum(0).clamp_min(1.0)
        review = self.review(torch.cat([dist, torch.stack([miss_frac, mean_gate, mean_rho], -1).to(dist.dtype)], -1)).squeeze(-1)
        return {"fused": fused, "conflict_logits": binary, "conflict_outcome_logits": outcome, "conflict_mask": mask, "conflict_state": state, "conflict_distribution": dist,
                "review_logits": review, "conflict_status": (~mask).long(), "modality_reliability": rho, "pair_reliability": rho_pair,
                "conflict_alignment": torch.stack(peaks, 1), "conflict_alignment_score": torch.stack(peak_scores, 1)}


def map_v5_outcomes(outcomes: torch.Tensor) -> torch.Tensor:
    """v5 outcome ids (-1 = unlabeled, 0..4) -> v6 ids; unlabeled stays -1 (no artificial supervision)."""
    return torch.where(outcomes >= 0, torch.tensor(V5_TO_V6_OUTCOME, device=outcomes.device)[outcomes.clamp_min(0)], outcomes)
