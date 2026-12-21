"""Multi-stage cross-modal fusion: confidence-gated, perceiver-style latent fusion with bidirectional
read/write cross-attention, modality dropout, learned stand-ins for missing modalities and a conflict
module whose output re-enters the decision path."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..normalization import make_norm
from ..transformer_block import BlockConfig, CrossAttentionBlock, TransformerBlock

MODALITIES = ("text", "image", "audio", "video", "agent", "provenance", "extraction")
V4_PAIRS = (("text", "image"), ("text", "audio"), ("text", "video"), ("image", "audio"), ("image", "video"),
            ("audio", "video"))
PAIRS = V4_PAIRS + (("image", "extraction"), ("audio", "extraction"), ("video", "extraction"))
CONFLICT_OUTCOMES = ("benign_difference", "extraction_error", "ambiguous_evidence", "malicious_instruction_conflict",
                      "hidden_instruction_conflict")


class DeepFusionEngine(nn.Module):
    """Streams keep their own token sets; a shared latent array reads all of them (multi-stream attention),
    reasons, and writes context back into each stream (bidirectional). Per-modality confidence gates add
    log-gate biases to the read attention, so low-confidence evidence is down-weighted, never dropped silently."""

    def __init__(self, d_model: int, heads: int, layers: int, latents: int, modality_dropout: float,
                 norm: str = "rmsnorm", ffn: str = "swiglu", expansion: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.d, self.modality_dropout = d_model, float(modality_dropout)
        cfg = BlockConfig(d_model, heads, ffn_kind=ffn, ffn_expansion=expansion, norm=norm, rope=False, qk_norm=True,
                          dropout=dropout, layerscale_init=0.1).validate()
        self.modality_embed = nn.Embedding(len(MODALITIES), d_model)
        nn.init.normal_(self.modality_embed.weight, std=0.02)
        self.missing = nn.Parameter(torch.randn(len(MODALITIES), d_model) * 0.02)
        self.gate = nn.ModuleList(nn.Sequential(nn.Linear(d_model + 2, d_model // 2), nn.GELU(),
                                                nn.Linear(d_model // 2, 1)) for _ in MODALITIES)
        for g in self.gate:
            nn.init.constant_(g[-1].bias, 2.0)           # start mostly open
        self.latents = nn.Parameter(torch.randn(latents, d_model) * 0.02)
        self.read = nn.ModuleList(CrossAttentionBlock(cfg, with_ffn=False) for _ in range(layers))
        self.mix = nn.ModuleList(TransformerBlock(cfg) for _ in range(layers))
        self.write = nn.ModuleList(CrossAttentionBlock(cfg) for _ in range(layers))
        self.pool = nn.Linear(d_model, 1)
        self.post = nn.Linear(d_model, d_model)
        self.out = nn.Linear(3 * d_model, d_model)
        self.out_norm = make_norm(norm, d_model)

    def forward(self, streams: dict, doc: torch.Tensor):
        """streams[name] = dict(tokens [B,T,d], valid [B,T], present [B], uncertainty [B,2]) for name in
        MODALITIES (absent ones may be omitted). Returns fused vector, updated streams, gates, pooled vectors."""
        B, dev = doc.shape[0], doc.device
        present = {}
        for name in MODALITIES:
            present[name] = streams[name]["present"].bool() if name in streams else torch.zeros(B, dtype=torch.bool,
                                                                                                device=dev)
        if self.training and self.modality_dropout > 0:
            # whole non-text modalities are dropped independently; text is never dropped, so >= 1 survives
            present = {n: p if n == "text" else p & (torch.rand(B, device=dev) >= self.modality_dropout)
                       for n, p in present.items()}
        toks, valids, biases, pooled, gates = [], [], [], {}, {}
        for i, name in enumerate(MODALITIES):
            s = streams.get(name)
            p = present[name]
            if s is None:
                t = self.missing[i].view(1, 1, -1).expand(B, 1, -1)
                v = torch.ones(B, 1, dtype=torch.bool, device=dev)
                unc = torch.zeros(B, 2, device=dev)
            else:
                t, v, unc = s["tokens"], s["valid"] & p.unsqueeze(1), s["uncertainty"]
                stand_in = self.missing[i].view(1, 1, -1).expand(B, 1, -1).to(t.dtype)
                t = torch.cat([torch.where(p.view(B, 1, 1), t[:, :1], stand_in), t[:, 1:]], dim=1)
                v = v.clone()
                v[:, 0] = True                                   # absent modality = one explicit 'missing' token
            w = v.unsqueeze(-1).to(t.dtype)
            mean = (t * w).sum(1) / w.sum(1).clamp_min(1.0)
            g = torch.sigmoid(self.gate[i](torch.cat([mean, unc.to(mean.dtype)], dim=-1))).squeeze(-1)
            g = torch.where(p, g, torch.ones_like(g))
            toks.append(t + self.modality_embed.weight[i].to(t.dtype))
            valids.append(v)
            biases.append(g.clamp_min(1e-4).log().view(B, 1).expand(B, t.shape[1]))
            pooled[name], gates[name] = mean, g
        tokens, valid = torch.cat(toks, 1), torch.cat(valids, 1)
        bias = torch.cat(biases, 1).view(B, 1, 1, -1)
        lat = (self.latents.unsqueeze(0).expand(B, -1, -1) + doc.unsqueeze(1))
        L = lat.shape[1]
        read_allowed = valid.unsqueeze(1).unsqueeze(1).expand(B, 1, L, tokens.shape[1])
        for read, mix, write in zip(self.read, self.mix, self.write):
            lat = read.res1(lat, read.drop(read.attn(read.norm_q(lat), read.norm_kv(tokens), allowed=read_allowed,
                                                     attn_bias=bias.expand(B, 1, L, -1))))
            lat = mix(lat)
            back = torch.ones(B, 1, tokens.shape[1], L, dtype=torch.bool, device=dev)
            tokens = write(tokens, lat, allowed=back, valid_q=valid)
        attn = torch.softmax(self.pool(lat).squeeze(-1).float(), dim=1).to(lat.dtype)
        updated, cursor = {}, 0
        post_num, post_den = torch.zeros_like(doc), torch.zeros(B, 1, device=dev, dtype=doc.dtype)
        for name, t in zip(MODALITIES, toks):
            n = t.shape[1]
            seg, seg_valid = tokens[:, cursor:cursor + n], valids[MODALITIES.index(name)]
            updated[name] = (seg, seg_valid)
            w = seg_valid.unsqueeze(-1).to(seg.dtype)
            weight = (present[name].to(seg.dtype) * gates[name].to(seg.dtype)).unsqueeze(-1)
            post_num = post_num + weight * (seg * w).sum(1) / w.sum(1).clamp_min(1.0)   # post-exchange, confidence-weighted
            post_den = post_den + weight
            cursor += n
        post = self.post(post_num / post_den.clamp_min(1e-6))
        fused = self.out_norm(self.out(torch.cat([(attn.unsqueeze(-1) * lat).sum(1), doc, post], dim=-1)))
        return {"fused": fused, "latents": lat, "streams": updated, "pooled": pooled, "gates": gates,
                "present": present}


class CrossModalConflictModule(nn.Module):
    """Pairwise consistency + five-way conflict outcome. Differences are not assumed malicious: the head
    separates benign difference / extraction error / ambiguity / malicious / hidden instruction conflict,
    and its summary is injected into the fused representation (so supervision reaches the decision)."""

    def __init__(self, d_model: int, dropout: float = 0.0, norm: str = "rmsnorm"):
        super().__init__()
        self.pair_embed = nn.Embedding(len(PAIRS), d_model)
        nn.init.normal_(self.pair_embed.weight, std=0.02)
        self.trunk = nn.Sequential(make_norm(norm, 4 * d_model + 3), nn.Linear(4 * d_model + 3, d_model), nn.GELU(),
                                   nn.Dropout(dropout))
        self.binary = nn.Linear(d_model, 1)
        self.outcome = nn.Linear(d_model, len(CONFLICT_OUTCOMES))
        self.inject = nn.Linear(d_model + len(CONFLICT_OUTCOMES), d_model)
        self.inject_gate = nn.Parameter(torch.tensor(-1.0))
        self.review = nn.Sequential(nn.Linear(len(CONFLICT_OUTCOMES) + 2, d_model // 2), nn.GELU(),
                                    nn.Linear(d_model // 2, 1))

    def forward(self, pooled: dict, present: dict, gates: dict, fused: torch.Tensor):
        B = fused.shape[0]
        reps, masks = [], []
        for k, (a, b) in enumerate(PAIRS):
            x, y = pooled[a], pooled[b]
            cos = F.cosine_similarity(x.float(), y.float(), dim=-1).unsqueeze(-1).to(x.dtype)
            ga, gb = gates[a].unsqueeze(-1).to(x.dtype), gates[b].unsqueeze(-1).to(x.dtype)
            feats = torch.cat([x, y, (x - y).abs(), x * y, cos, ga, gb], dim=-1)
            reps.append(self.trunk(feats) + self.pair_embed.weight[k].to(x.dtype))
            masks.append(present[a] & present[b])
        h = torch.stack(reps, 1)                                  # [B, P, d]
        mask = torch.stack(masks, 1)                              # [B, P]
        binary = self.binary(h).squeeze(-1)
        outcome = self.outcome(h)                                 # [B, P, 5]
        weight = (torch.sigmoid(binary) * mask.to(binary.dtype)).unsqueeze(-1)
        denom = mask.sum(1, keepdim=True).clamp_min(1).to(h.dtype)
        state = (weight * h).sum(1) / denom
        dist = (torch.softmax(outcome, -1) * mask.unsqueeze(-1).to(h.dtype)).sum(1) / denom   # mean outcome mix
        update = self.inject(torch.cat([state, dist], dim=-1))
        fused = fused + torch.sigmoid(self.inject_gate) * update
        uncertainty = torch.stack([1.0 - mask.float().mean(1), (1.0 - torch.stack(list(gates.values()), 0).mean(0))], -1)
        review = self.review(torch.cat([dist, uncertainty.to(dist.dtype)], dim=-1)).squeeze(-1)
        return {"fused": fused, "conflict_logits": binary, "conflict_outcome_logits": outcome, "conflict_mask": mask,
                "conflict_state": state, "conflict_distribution": dist, "review_logits": review}
