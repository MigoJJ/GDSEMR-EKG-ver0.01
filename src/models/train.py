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


# ---------- checkpointing and fit loop ----------

def save_checkpoint(path, model, optimizer, scheduler, epoch: int, best_metric: float, history: list) -> None:
    """Save everything needed to resume training."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "history": history,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler) -> tuple:
    """Restore state in place. Returns (epoch, best_metric, history)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state["epoch"], state["best_metric"], state["history"]


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    ckpt_dir,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pos_weight: Optional[torch.Tensor] = None,
    patience: int = 8,
    device: str = "cpu",
) -> dict:
    """
    Train with AdamW + cosine schedule. Writes last.pt every epoch and best.pt when the
    validation mean AUROC improves. Resumes from last.pt when it exists.
    Early stops after `patience` epochs without improvement.
    """
    from pathlib import Path

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = build_loss(pos_weight.to(device) if pos_weight is not None else None)

    start_epoch, best, history = 0, -float("inf"), []
    last = ckpt_dir / "last.pt"
    if last.exists():
        start_epoch, best, history = load_checkpoint(last, model, optimizer, scheduler)
        start_epoch += 1

    bad_epochs = 0
    for epoch in range(start_epoch, epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        y_prob, y_true = predict_probabilities(model, val_loader, device)
        per_cls = per_class_auroc(y_true, y_prob, _class_names(y_true))
        valid = [v for v in per_cls.values() if not np.isnan(v)]
        val_auc = float(np.mean(valid)) if valid else float("nan")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_auroc": val_auc})
        improved = (not np.isnan(val_auc)) and val_auc > best
        if improved:
            best = val_auc
            bad_epochs = 0
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        else:
            bad_epochs += 1

        save_checkpoint(last, model, optimizer, scheduler, epoch, best, history)
        if bad_epochs >= patience:
            break

    return {"best_val_macro_auroc": best, "history": history}


def _class_names(y_true: np.ndarray) -> List[str]:
    from .labels import DIAGNOSIS_CLASSES

    return DIAGNOSIS_CLASSES[: y_true.shape[1]]
