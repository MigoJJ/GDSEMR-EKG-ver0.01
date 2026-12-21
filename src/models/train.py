"""
EKG-GDS-2026: Multi-label training and evaluation utilities for the Multi-Scale 1D CNN + SE + BiGRU.

- Loss: BCE with logits (one independent sigmoid per target).
- Metrics: per-class AUROC (rank-based, no sklearn dependency).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import warnings
import random
from torch import nn
from ..preprocessor import PREPROCESSING_VERSION


def seed_everything(seed: int = 42) -> None:
    """Seed common RNGs; some GPU kernels may still be nondeterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_pos_weight(train_targets: np.ndarray, max_weight: float = 15.0,
                     device: str = "cpu") -> torch.Tensor:
    """Compute clipped negative/positive ratios using training labels only."""
    targets = np.asarray(train_targets)
    if targets.ndim != 2 or not targets.shape[0] or not targets.shape[1]:
        raise ValueError("train_targets must be a nonempty 2D array")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("train_targets must contain only binary 0/1 values")
    if not np.isfinite(max_weight) or max_weight < 1:
        raise ValueError("max_weight must be finite and at least 1")
    counts = targets.sum(axis=0)
    if np.any(counts == 0):
        warnings.warn("Training targets include classes with no positive examples; "
                      "weighting cannot teach those classes", UserWarning, stacklevel=2)
    positive = np.clip(counts, 1, None)
    negative = np.clip(len(targets) - positive, 1, None)
    weights = np.clip(negative / positive, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_loss(pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    """Multi-label loss. pos_weight (one value per class) can rebalance rare targets."""
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str = "cpu",
    max_grad_norm: Optional[float] = 5.0,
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
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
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
    from scipy.stats import rankdata

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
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
            "preprocessing_version": PREPROCESSING_VERSION,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler) -> tuple:
    """Restore state in place. Returns (epoch, best_metric, history)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("Checkpoint preprocessing is incompatible; start a new training run")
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
        if not (ckpt_dir / "best.pt").is_file():
            raise FileNotFoundError("Cannot resume without best.pt from the same training run")
        start_epoch, best, history = load_checkpoint(last, model, optimizer, scheduler)
        start_epoch += 1

    bad_epochs = 0
    for epoch in range(start_epoch, epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        y_prob, y_true = predict_probabilities(model, val_loader, device)
        per_cls = per_class_auroc(y_true, y_prob, _class_names(y_true))
        valid = [v for v in per_cls.values() if not np.isnan(v)]
        if not valid:
            raise ValueError("Validation AUROC is undefined for all classes; check validation labels")
        val_auc = float(np.mean(valid))

        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_auroc": val_auc})
        improved = (not np.isnan(val_auc)) and val_auc > best
        if improved:
            best = val_auc
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "preprocessing_version": PREPROCESSING_VERSION,
                        "classes": _class_names(y_true)},
                       ckpt_dir / "best.pt")
        else:
            bad_epochs += 1

        save_checkpoint(last, model, optimizer, scheduler, epoch, best, history)
        if bad_epochs >= patience:
            break

    return {"best_val_macro_auroc": best, "history": history}


def _class_names(y_true: np.ndarray) -> List[str]:
    from .labels import DIAGNOSIS_CLASSES

    return DIAGNOSIS_CLASSES[: y_true.shape[1]]
