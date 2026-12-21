"""Trainable Deep-SVDD representation and fitted Mahalanobis/open-set scoring."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DeepSVDDHead(nn.Module):
    """Bias-free learned projection with a fitted normal center and squared radius."""
    def __init__(self, input_dim: int, embedding_dim: int):
        super().__init__()
        self.projection = nn.Linear(input_dim, embedding_dim, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.register_buffer("center", torch.zeros(embedding_dim))
        self.register_buffer("center_initialized", torch.tensor(False, dtype=torch.bool))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.projection(features)
        distance = (embedding.float() - self.center.float()).square().sum(dim=-1)
        return embedding, distance

    @torch.no_grad()
    def fit_center(self, embeddings: torch.Tensor, eps: float = 1e-4) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.center.numel() or embeddings.shape[0] < 2:
            raise ValueError("DeepSVDD center fitting requires at least two [samples, embedding_dim] rows")
        if not torch.isfinite(embeddings).all():
            raise ValueError("DeepSVDD center data must be finite")
        center = embeddings.float().mean(dim=0)
        center = torch.where(center.abs() < eps, torch.where(center < 0, -eps, eps), center)
        self.center.copy_(center.to(self.center.device, self.center.dtype))
        self.center_initialized.fill_(True)


class MahalanobisDetector(nn.Module):
    """Shrinkage covariance detector fitted only on a reference-normal split."""
    def __init__(self, dimension: int, shrinkage: float = 0.10, ridge: float = 1e-5):
        super().__init__()
        if not 0.0 <= shrinkage <= 1.0 or ridge <= 0:
            raise ValueError("shrinkage must be in [0,1] and ridge must be positive")
        self.dimension = dimension
        self.shrinkage = float(shrinkage)
        self.ridge = float(ridge)
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("precision", torch.eye(dimension))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, embeddings: torch.Tensor) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension or embeddings.shape[0] < 2:
            raise ValueError("Mahalanobis fitting requires at least two [samples, dimension] rows")
        x = embeddings.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(x).all():
            raise ValueError("Mahalanobis reference embeddings must be finite")
        mean = x.mean(dim=0)
        centered = x - mean
        covariance = centered.T @ centered / max(x.shape[0] - 1, 1)
        diagonal = torch.diag(torch.diagonal(covariance).clamp_min(self.ridge))
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * diagonal
        scale = torch.diagonal(covariance).mean().clamp_min(self.ridge)
        identity = torch.eye(self.dimension, dtype=torch.float64)
        last_error = None
        for multiplier in (1.0, 10.0, 100.0, 1000.0):
            regularized = covariance + identity * (self.ridge * scale * multiplier)
            chol, info = torch.linalg.cholesky_ex(regularized)
            if int(info.max()) == 0:
                precision = torch.cholesky_inverse(chol)
                self.mean.copy_(mean.to(self.mean.device, self.mean.dtype))
                self.precision.copy_(precision.to(self.precision.device, self.precision.dtype))
                self.fitted.fill_(True)
                return
            last_error = int(info.max())
        raise RuntimeError(f"regularized covariance is not positive definite (cholesky info={last_error})")

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        centered = embeddings.float() - self.mean.float()
        score = torch.einsum("bi,ij,bj->b", centered, self.precision.float(), centered)
        return score.clamp_min(0.0)


class OpenSetDetector(nn.Module):
    """Deep-SVDD + Mahalanobis + energy + OOD-head evidence with learned fusion.

    The fusion head is not deployable as a decision rule until fit_fusion has
    been run on a labeled fusion-training split disjoint from final evaluation.
    """
    def __init__(self, input_dim: int, embedding_dim: int):
        super().__init__()
        self.svdd = DeepSVDDHead(input_dim, embedding_dim)
        self.mahalanobis = MahalanobisDetector(embedding_dim)
        self.fusion = nn.Sequential(
            nn.Linear(4, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1)
        )
        self.register_buffer("feature_mean", torch.zeros(4))
        self.register_buffer("feature_scale", torch.ones(4))
        self.register_buffer("feature_scaler_fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("fusion_trained", torch.tensor(False, dtype=torch.bool))
        # A fitted fusion head is not a calibrated decision policy. The threshold
        # is estimated only from a disjoint benign calibration split.
        self.register_buffer("decision_threshold", torch.tensor(float("inf")))
        self.register_buffer("decision_calibrated", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("calibration_target_fpr", torch.tensor(float("nan")))
        self.register_buffer("calibration_examples", torch.tensor(0, dtype=torch.long))

    def forward(self, document_embedding: torch.Tensor, class_logits: torch.Tensor,
                auxiliary_ood_logits: torch.Tensor) -> dict[str, torch.Tensor]:
        latent, svdd_distance = self.svdd(document_embedding)
        mahalanobis_score = self.mahalanobis(latent)
        energy_score = -torch.logsumexp(class_logits.float(), dim=-1)
        raw_features = torch.stack((svdd_distance, mahalanobis_score, energy_score,
                                    auxiliary_ood_logits.float()), dim=-1)
        if bool(self.feature_scaler_fitted):
            fusion_features = (raw_features - self.feature_mean) / self.feature_scale.clamp_min(1e-6)
        else:
            fusion_features = raw_features
        fused_logits = self.fusion(fusion_features).squeeze(-1)
        return {
            "svdd_embedding": latent,
            "svdd_distance": svdd_distance,
            "mahalanobis_score": mahalanobis_score,
            "energy_score": energy_score,
            "open_set_features": raw_features,
            "open_set_logits": fused_logits,
            "open_set_calibrated": self.decision_calibrated.expand(fused_logits.shape[0]),
            "open_set_flagged": (fused_logits >= self.decision_threshold).to(torch.bool)
                if bool(self.decision_calibrated) else torch.zeros_like(fused_logits, dtype=torch.bool),
        }

    @torch.no_grad()
    def fit_reference(self, embeddings: torch.Tensor) -> None:
        """Fit center and covariance on reference-normal embeddings only."""
        self.svdd.fit_center(embeddings)
        self.mahalanobis.fit(embeddings)
        self.fusion_trained.fill_(False)
        self.decision_calibrated.fill_(False)
        self.decision_threshold.fill_(float("inf"))

    @torch.no_grad()
    def fit_decision_threshold(self, benign_logits: torch.Tensor, target_fpr: float = 0.01) -> None:
        """Set a one-sided threshold from held-out benign logits only.

        The empirical upper quantile controls calibration-set FPR approximately;
        it is not a guarantee on future distributions. A minimum of 100 examples
        is required to avoid presenting a tiny sample as a useful tail estimate.
        """
        if not 0.0 < target_fpr < 0.5:
            raise ValueError("target_fpr must be in (0, 0.5)")
        values = benign_logits.detach().float().reshape(-1)
        if values.numel() < 100:
            raise ValueError("at least 100 benign calibration examples are required")
        if not torch.isfinite(values).all():
            raise ValueError("calibration logits must be finite")
        threshold = torch.quantile(values, 1.0 - target_fpr, interpolation="higher")
        self.decision_threshold.copy_(threshold.to(self.decision_threshold.device))
        self.calibration_target_fpr.fill_(float(target_fpr))
        self.calibration_examples.fill_(values.numel())
        self.decision_calibrated.fill_(True)

    @torch.no_grad()
    def fit_feature_scaler(self, features: torch.Tensor) -> None:
        if features.ndim != 2 or features.shape[1] != 4 or features.shape[0] < 2:
            raise ValueError("fusion feature scaling requires at least two [samples, 4] rows")
        if not torch.isfinite(features).all():
            raise ValueError("fusion features must be finite")
        mean = features.float().mean(dim=0)
        scale = features.float().std(dim=0, unbiased=False).clamp_min(1e-4)
        self.feature_mean.copy_(mean.to(self.feature_mean.device))
        self.feature_scale.copy_(scale.to(self.feature_scale.device))
        self.feature_scaler_fitted.fill_(True)

    def fusion_ready(self) -> bool:
        return bool(self.svdd.center_initialized) and bool(self.mahalanobis.fitted) and bool(self.fusion_trained)

    def decision_ready(self) -> bool:
        return self.fusion_ready() and bool(self.decision_calibrated)
