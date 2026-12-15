"""
EKG-GDS-2026: Multi-label training and evaluation utilities for the 1D-ResNet18.

- Loss: BCE with logits (one independent sigmoid per target).
- Metrics: per-class AUROC (rank-based, no sklearn dependency).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn


def build_loss(pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    """Multi-label loss. pos_weight (one value per class) can rebalance rare targets."""
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str = "cpu",
) -> float:
    """Run one training epoch and return the mean loss."""
    model.train()
    total, count = 0.0, 0
    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * x.shape[0]
        count += x.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader, device: str = "cpu") -> tuple:
    """Return (probabilities, labels) as numpy arrays of shape (N, K)."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, dtype=torch.float32))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Binary AUROC via the Mann-Whitney rank statistic (ties get average rank).
    Returns NaN when only one class is present.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=float)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # average 1-based rank
        i = j + 1

    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def per_class_auroc(y_true: np.ndarray, y_prob: np.ndarray, classes: List[str]) -> Dict[str, float]:
    """AUROC for each target column."""
    return {cls: auroc(y_true[:, k], y_prob[:, k]) for k, cls in enumerate(classes)}
