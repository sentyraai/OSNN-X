"""Open-set, uncertainty and shift signals, a calibrated three-head combiner and a conservative two-branch verdict policy.
Signals (larger = more anomalous / attack-like): clf_attack (soft-max over the ATTACK labels of the final logits), energy, multi-centre SVDD, OAS-shrinkage Mahalanobis,
prototype distance, ensemble epistemic uncertainty, shift distance, unknown / OOD heads, max conflict logit.
``CalibratedSignalCombiner``: three logistic heads with NON-NEGATIVE weights on benign-standardised signals (monotone in every signal): p_novel, p_attack_known (attack | in-distribution),
p_attack_novel (unseen attack | novel); fitted post hoc by NLL on a calibration split. ``VerdictPolicy`` maps them to {benign, benign_unusual, known_attack, unseen_attack, ambiguous,
insufficient_evidence}; missing / incomplete evidence can only yield ``insufficient_evidence`` (never benign). A DETECTION verdict only: authorisation / enforcement are out of scope.
Numerics: covariances are OAS-shrunk and Cholesky-factorised in float64 with jitter; the combiner is fitted with L-BFGS."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

VERDICTS = ("benign", "benign_unusual", "known_attack", "unseen_attack", "ambiguous", "insufficient_evidence")
BENIGN, BENIGN_UNUSUAL, KNOWN_ATTACK, UNSEEN_ATTACK, AMBIGUOUS, INSUFFICIENT = range(6)
SIGNALS = ("clf_attack", "energy", "svdd", "mahalanobis", "prototype", "epistemic", "shift", "unknown_head", "ood_head", "conflict")


def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 0) -> torch.Tensor:
    x = x.float()
    k = min(k, x.shape[0])
    centers = x[torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(seed))[:k]].clone()
    for _ in range(iters):
        assign = torch.cdist(x, centers).argmin(1)
        for j in range(k):
            if (assign == j).any():
                centers[j] = x[assign == j].mean(0)
    return centers


def oas_shrinkage(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Oracle Approximating Shrinkage covariance (Chen et al. 2010): (1 - rho) S + rho tr(S)/p I."""
    x = x.double()
    n, p = x.shape
    xc = x - x.mean(0, keepdim=True)
    S = xc.t() @ xc / n
    tr, tr2 = torch.trace(S), torch.trace(S @ S)
    den = (n + 1 - 2.0 / p) * (tr2 - tr ** 2 / p)
    rho = float(min(1.0, max(0.0, ((1 - 2.0 / p) * tr2 + tr ** 2) / den).item())) if den.abs() > 1e-12 else 1.0
    return (1 - rho) * S + rho * tr / p * torch.eye(p, dtype=S.dtype), rho


class MultiCenterSVDD(nn.Module):
    """Bias-free embedding network + K centres; distance = squared distance to the nearest centre."""

    def __init__(self, d_in: int, d_out: int, centers: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_in, bias=False), nn.GELU(), nn.Linear(d_in, d_out, bias=False))
        self.register_buffer("centers", torch.zeros(centers, d_out))
        self.register_buffer("fitted", torch.tensor(False))
        self.k = centers

    def embed(self, x):
        return self.net(x)

    def distance(self, z):
        if not bool(self.fitted):
            return z.float().pow(2).sum(-1)
        return torch.cdist(z.float(), self.centers.float()).pow(2).min(-1).values

    def forward(self, x):
        z = self.embed(x)
        return z, self.distance(z)

    @torch.no_grad()
    def fit_reference(self, doc: torch.Tensor):
        z = self.embed(doc)
        self.centers.copy_(kmeans(z, self.k)[: self.k] if z.shape[0] >= self.k else z.mean(0, keepdim=True).expand(self.k, -1))
        self.fitted.fill_(True)


class ShrinkageMahalanobis(nn.Module):
    def __init__(self, d: int, max_classes: int = 64):
        super().__init__()
        self.register_buffer("means", torch.zeros(max_classes, d))
        self.register_buffer("n_classes", torch.zeros((), dtype=torch.long))
        self.register_buffer("precision", torch.eye(d))
        self.register_buffer("fitted", torch.tensor(False))
        self.rho, self.max_classes = float("nan"), max_classes

    @torch.no_grad()
    def fit(self, z: torch.Tensor, labels: torch.Tensor):
        """z [N, d]; labels [N] known-class ids (>= 0, benign included as its own id). Tied covariance with OAS shrinkage."""
        classes = labels.unique()
        classes = classes[classes >= 0][: self.max_classes]
        centered, means = [], []
        for c in classes:
            mu = z[labels == c].double().mean(0)
            means.append(mu)
            centered.append(z[labels == c].double() - mu)
        cov, self.rho = oas_shrinkage(torch.cat(centered, 0))
        self.precision.copy_(torch.cholesky_inverse(torch.linalg.cholesky(cov + 1e-6 * torch.eye(cov.shape[0], dtype=cov.dtype))).float())
        self.means.zero_()
        self.means[: len(means)] = torch.stack(means).float()
        self.n_classes.fill_(len(means))
        self.fitted.fill_(True)

    def forward(self, z):
        if not bool(self.fitted):
            return z.new_zeros(z.shape[0]).float()
        diff = z.float().unsqueeze(1) - self.means[: int(self.n_classes)].unsqueeze(0)
        return torch.einsum("ncd,de,nce->nc", diff, self.precision, diff).min(dim=1).values


def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return -temperature * torch.logsumexp(logits.float() / temperature, dim=-1)


def energy_margin_loss(energy_in, energy_out=None, m_in: float = -5.0, m_out: float = -1.0):
    loss, parts = energy_in.new_zeros(()), 0
    if energy_in.numel():
        loss, parts = loss + F.relu(energy_in - m_in).pow(2).mean(), parts + 1
    if energy_out is not None and energy_out.numel():
        loss, parts = loss + F.relu(m_out - energy_out).pow(2).mean(), parts + 1
    return loss / max(parts, 1)


class PrototypeHead(nn.Module):
    """Multi-label prototype classifier: logit_c = s * max_p cos(P z, pi_{c,p}) + b_c."""

    def __init__(self, d: int, num_classes: int, per_class: int = 2, d_proj: int = 0):
        super().__init__()
        d_proj = d_proj or max(16, d // 2)
        self.proj = nn.Linear(d, d_proj, bias=False)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_classes, per_class, d_proj), dim=-1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bias = nn.Parameter(torch.full((num_classes,), -5.0))

    def forward(self, x):
        z = F.normalize(self.proj(x).float(), dim=-1)
        best = torch.einsum("bd,cpd->bcp", z, F.normalize(self.prototypes.float(), dim=-1)).max(-1).values
        return self.log_scale.exp() * best + self.bias, 1.0 - best.max(-1).values, z


class EnsembleHeads(nn.Module):
    """K small heads, different initialisation and a fixed random feature subset each; epistemic uncertainty = binary mutual information."""

    def __init__(self, d: int, num_labels: int, members: int = 4, keep: float = 0.75, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("masks", torch.stack([(torch.rand(d, generator=g) < keep).float() for _ in range(members)]) / keep)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(d, max(8, d // 4)), nn.GELU(), nn.Linear(max(8, d // 4), num_labels)) for _ in range(members))

    def forward(self, x):
        logits = torch.stack([h(x * m.to(x.dtype)) for h, m in zip(self.heads, self.masks)], 0)
        p = torch.sigmoid(logits.float()).clamp(1e-6, 1 - 1e-6)
        H = lambda q: -(q * q.log() + (1 - q) * (1 - q).log())
        mi = (H(p.mean(0)) - H(p).mean(0)).clamp_min(0.0)
        return logits, logits.float().mean(0), mi.amax(-1) / math.log(2.0)


class ShiftMonitor(nn.Module):
    """Reference-distribution drift: per-sample Mahalanobis distance and batch MMD^2 (RBF, median heuristic) against a stored bank with a bootstrap null threshold."""

    def __init__(self, d: int, bank: int = 512):
        super().__init__()
        self.register_buffer("bank", torch.zeros(bank, d))
        self.register_buffer("bank_n", torch.zeros((), dtype=torch.long))
        self.register_buffer("mmd_threshold", torch.tensor(float("inf")))
        self.mahal, self.bank_size = ShrinkageMahalanobis(d, 1), bank

    @torch.no_grad()
    def fit_reference(self, z: torch.Tensor, batch_size: int = 32, n_boot: int = 100, quantile: float = 0.99, seed: int = 0):
        z = z.float()
        self.mahal.fit(z, torch.zeros(z.shape[0], dtype=torch.long))
        take = z[torch.randperm(z.shape[0], generator=torch.Generator().manual_seed(seed))[: self.bank_size]]
        self.bank.zero_()
        self.bank[: take.shape[0]] = take
        self.bank_n.fill_(take.shape[0])
        g, half, vals = torch.Generator().manual_seed(seed + 1), take.shape[0] // 2, []
        for _ in range(n_boot):                                       # null distribution: two draws from the SAME reference
            idx = torch.randperm(take.shape[0], generator=g)
            b = min(batch_size, half)
            vals.append(self.mmd2(take[idx[:b]], take[idx[half:half + b]]))
        self.mmd_threshold.fill_(float(torch.tensor(vals).quantile(quantile)))

    @staticmethod
    def mmd2(a: torch.Tensor, b: torch.Tensor) -> float:
        a, b = a.float(), b.float()
        both = torch.cat([a, b])
        med = torch.cdist(both, both).median().clamp_min(1e-6)
        k = lambda x, y: torch.exp(-torch.cdist(x, y).pow(2) / (2 * med ** 2))
        n, m, kaa, kbb, kab = a.shape[0], b.shape[0], k(a, a), k(b, b), k(a, b)
        return float((kaa.sum() - kaa.diag().sum()) / max(n * (n - 1), 1) + (kbb.sum() - kbb.diag().sum()) / max(m * (m - 1), 1) - 2 * kab.mean())

    def sample_distance(self, z):
        return self.mahal(z)

    @torch.no_grad()
    def batch_drift(self, z: torch.Tensor) -> dict:
        if int(self.bank_n) == 0:
            return {"fitted": False}
        stat = self.mmd2(z, self.bank[: int(self.bank_n)])
        return {"fitted": True, "mmd2": stat, "threshold": float(self.mmd_threshold), "drift": bool(stat > float(self.mmd_threshold))}


class CalibratedSignalCombiner(nn.Module):
    HEADS = ("novel", "known", "unseen")

    def __init__(self, signals: tuple = SIGNALS):
        super().__init__()
        K = len(signals)
        self.signals = tuple(signals)
        for h in self.HEADS:
            setattr(self, f"w_{h}", nn.Parameter(torch.full((K,), -1.0)))
            setattr(self, f"b_{h}", nn.Parameter(torch.zeros(())))
        self.register_buffer("mean", torch.zeros(K))
        self.register_buffer("scale", torch.ones(K))
        self.register_buffer("fitted", torch.tensor(False))

    def forward(self, s: torch.Tensor) -> dict:
        z = (s.float() - self.mean) / self.scale.clamp_min(1e-6)
        logit = {h: getattr(self, f"b_{h}") + z @ F.softplus(getattr(self, f"w_{h}")) for h in self.HEADS}
        p = {h: torch.sigmoid(v) for h, v in logit.items()}
        return {"novel_logit": logit["novel"], "p_novel": p["novel"], "p_attack_known": p["known"], "p_attack_novel": p["unseen"],
                "p_attack": (1 - p["novel"]) * p["known"] + p["novel"] * p["unseen"]}

    def fit(self, signals: torch.Tensor, y_attack: torch.Tensor, y_novel: torch.Tensor | None = None, max_iter: int = 200, l2: float = 1e-3,
            benign_reference: torch.Tensor | None = None):
        """signals [N, K]; y_attack in {0, 1, -1 (ignore)}; y_novel in {0 = in-distribution, 1 = novel, -1}. Without y_novel only the ``known`` head is fitted."""
        in_dist = (y_novel == 0) if y_novel is not None else torch.ones_like(y_attack, dtype=torch.bool)
        ref = benign_reference
        if ref is None:
            m = (y_attack == 0) & in_dist
            ref = signals[m] if bool(m.any()) else signals[y_attack == 0]
        self.mean.copy_(ref.float().mean(0))
        if ref.shape[0] > 1:
            # A signal flat on the benign reference takes its spread over all calibration rows. One that is flat everywhere carries
            # no information: an infinite scale pins its z-score to 0, so a later deviation (a modality absent at calibration)
            # cannot be amplified into the verdict.
            spread = signals.float().std(0)
            ref_std = ref.float().std(0)
            scale = torch.where(ref_std > 1e-6, ref_std, spread)
            self.scale.copy_(torch.where(spread > 1e-6, scale.clamp_min(1e-6), torch.full_like(scale, float("inf"))))
        was_trainable = [p.requires_grad for p in self.parameters()]
        for p in self.parameters():                       # the model freezes the combiner against SGD; the post-hoc fit needs gradients
            p.requires_grad_(True)
        opt = torch.optim.LBFGS(list(self.parameters()), lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")
        z = (signals.float() - self.mean) / self.scale.clamp_min(1e-6)
        masks = {"known": in_dist & (y_attack >= 0), "unseen": ((y_novel == 1) & (y_attack >= 0)) if y_novel is not None else torch.zeros_like(in_dist)}

        def closure():
            opt.zero_grad()
            loss = signals.new_zeros(()).float()
            if y_novel is not None and bool((y_novel >= 0).any()):
                mn = y_novel >= 0
                loss = loss + F.binary_cross_entropy_with_logits(self.b_novel + z[mn] @ F.softplus(self.w_novel), y_novel[mn].float())
            for h, m in masks.items():
                if bool(m.any()):
                    loss = loss + F.binary_cross_entropy_with_logits(getattr(self, f"b_{h}") + z[m] @ F.softplus(getattr(self, f"w_{h}")), y_attack[m].float())
            loss = loss + l2 * sum((F.softplus(getattr(self, f"w_{h}")) ** 2).sum() for h in self.HEADS)
            loss.backward()
            return loss
        try:
            with torch.enable_grad():
                opt.step(closure)
        finally:
            for p, flag in zip(self.parameters(), was_trainable):
                p.requires_grad_(flag)
        self.fitted.fill_(True)
        return self


@dataclass
class VerdictThresholds:
    tau_attack: float = 0.9          # in-distribution branch: p_attack_known >= tau_attack -> known attack
    tau_benign: float = 0.1          # ... <= tau_benign -> benign
    tau_novel: float = 0.5           # p_novel >= tau_novel -> the novel branch decides
    max_epistemic: float = 0.5       # ensemble disagreement above this -> ambiguous
    tau_unseen: float = 0.9          # novel branch: p_attack_novel >= tau_unseen -> unseen attack
    tau_unusual: float = 0.1         # ... <= tau_unusual -> benign unusual
    calibrated: bool = False


class VerdictPolicy:
    """not novel: known attack | benign | ambiguous;  novel: unseen attack | benign unusual | ambiguous;  incomplete evidence: insufficient_evidence."""

    def __init__(self, thresholds: VerdictThresholds | None = None):
        self.t = thresholds or VerdictThresholds()

    @staticmethod
    def _bounds(pos, neg, target_fpr, target_fnr, default):
        if pos.numel() >= 2 and neg.numel() >= 2:
            return float(neg.quantile(1.0 - target_fpr).clamp(0.5, 1.0)), float(pos.quantile(target_fnr).clamp(0.0, 0.5))
        return default

    def fit_thresholds(self, p_known, y_attack_known, p_novel_attack=None, y_attack_novel=None, target_fpr: float = 0.01, target_fnr: float = 0.01):
        t = self.t
        t.tau_attack, t.tau_benign = self._bounds(p_known[y_attack_known == 1], p_known[y_attack_known == 0], target_fpr, target_fnr, (t.tau_attack, t.tau_benign))
        if p_novel_attack is not None and y_attack_novel is not None:
            t.tau_unseen, t.tau_unusual = self._bounds(p_novel_attack[y_attack_novel == 1], p_novel_attack[y_attack_novel == 0], target_fpr, target_fnr,
                                                       (t.tau_unseen, t.tau_unusual))
        t.calibrated = True
        return t

    def __call__(self, p_known, p_novel_attack, p_novel, epistemic, evidence_complete) -> torch.Tensor:
        t = self.t
        novel = p_novel >= t.tau_novel
        state = torch.full_like(p_known, AMBIGUOUS, dtype=torch.long)
        for cond, code in ((~novel & (p_known >= t.tau_attack), KNOWN_ATTACK), (~novel & (p_known <= t.tau_benign), BENIGN),
                           (novel & (p_novel_attack >= t.tau_unseen), UNSEEN_ATTACK), (novel & (p_novel_attack <= t.tau_unusual), BENIGN_UNUSUAL),
                           (epistemic > t.max_epistemic, AMBIGUOUS)):
            state = torch.where(cond, torch.full_like(state, code), state)
        return torch.where(evidence_complete.bool(), state, torch.full_like(state, INSUFFICIENT))
