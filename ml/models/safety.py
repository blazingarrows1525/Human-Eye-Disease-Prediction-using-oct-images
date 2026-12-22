"""Calibration, out-of-distribution (OOD) safety gating, and threshold optimization."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Below this the API answers "not sure". Chosen on validation scans, where it holds back the least confident 8%.
MIN_CONFIDENCE = 0.80


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted on validation NLL."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(np.log(initial_temperature), dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(0.1, 10.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(0.1, 10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50) -> float:
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(labels)
    for lo, hi in pairwise(bins):
        mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (mask.sum() / total) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


@dataclass
class OODState:
    energy_threshold: float
    entropy_threshold: float
    mean_embedding: np.ndarray | None = None
    inv_cov_diag: np.ndarray | None = None
    mahalanobis_threshold: float | None = None


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute negative free energy score; lower (more negative) = more in-distribution."""
    scaled = logits / temperature
    max_l = scaled.max(axis=-1, keepdims=True)
    logsumexp = max_l.squeeze(-1) + np.log(np.exp(scaled - max_l).sum(axis=-1))
    return -temperature * logsumexp


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def fit_ood_detector(
    val_logits: np.ndarray,
    val_probs: np.ndarray,
    val_embeddings: np.ndarray | None = None,
    temperature: float = 1.0,
    quantile: float = 0.99,
) -> OODState:
    energies = energy_score(val_logits, temperature)
    entropies = predictive_entropy(val_probs)
    mean_emb = None
    inv_cov_diag = None
    maha_thresh = None
    if val_embeddings is not None and len(val_embeddings) > 1:
        mean_emb = val_embeddings.mean(axis=0)
        var = val_embeddings.var(axis=0) + 1e-4
        inv_cov_diag = 1.0 / var
        dists = np.sqrt(((val_embeddings - mean_emb) ** 2 * inv_cov_diag).sum(axis=1))
        maha_thresh = float(np.quantile(dists, quantile))

    return OODState(
        energy_threshold=float(np.quantile(energies, quantile)),
        entropy_threshold=float(np.quantile(entropies, quantile)),
        mean_embedding=mean_emb,
        inv_cov_diag=inv_cov_diag,
        mahalanobis_threshold=maha_thresh,
    )


def evaluate_ood(
    logits: np.ndarray,
    probs: np.ndarray,
    state: OODState,
    embedding: np.ndarray | None = None,
    temperature: float = 1.0,
) -> dict[str, object]:
    e = float(energy_score(logits, temperature).item())
    h = float(predictive_entropy(probs).item())
    reasons: list[str] = []
    if e > state.energy_threshold:
        reasons.append("high_energy_score")
    if h > state.entropy_threshold:
        reasons.append("high_predictive_entropy")
    maha = None
    if (
        embedding is not None
        and state.mean_embedding is not None
        and state.inv_cov_diag is not None
        and state.mahalanobis_threshold is not None
    ):
        maha = float(np.sqrt(((embedding - state.mean_embedding) ** 2 * state.inv_cov_diag).sum()))
        if maha > state.mahalanobis_threshold:
            reasons.append("embedding_distance_exceeded")

    return {
        "is_ood": len(reasons) > 0,
        "reasons": reasons,
        "energy_score": round(e, 4),
        "entropy": round(h, 4),
        "mahalanobis_distance": round(maha, 4) if maha is not None else None,
    }


def optimize_urgent_thresholds(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    class_names: list[str],
    target_recall: float = 0.98,
    urgent_classes: tuple[str, ...] = ("CNV", "DME"),
) -> dict[str, float]:
    """Choose lower screening thresholds for sight-threatening pathologies to hit target recall."""
    thresholds: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        if name.upper() not in urgent_classes:
            thresholds[name] = 0.50
            continue
        pos_mask = val_labels == idx
        if not np.any(pos_mask):
            thresholds[name] = 0.35
            continue
        pos_scores = np.sort(val_probs[pos_mask, idx])
        q_idx = max(0, int(np.floor((1.0 - target_recall) * len(pos_scores))))
        thresholds[name] = round(float(np.clip(pos_scores[q_idx], 0.15, 0.70)), 4)
    return thresholds
