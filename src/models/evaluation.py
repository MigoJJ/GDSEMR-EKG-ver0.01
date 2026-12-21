"""Validation-only threshold selection and explicit multilabel evaluation."""
from __future__ import annotations

import numpy as np

from .train import auroc


def _validate(y_true, y_prob):
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 2 or y.shape != p.shape or not all(y.shape):
        raise ValueError("labels and probabilities must have the same nonempty 2D shape")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("labels must be binary and probabilities finite in [0, 1]")
    return y.astype(bool), p


def find_best_thresholds(y_true, y_prob, candidates=None, default_threshold=0.5, min_positive=5):
    """Select per-class validation F1 thresholds; return thresholds and selection details."""
    y, p = _validate(y_true, y_prob)
    candidates = np.linspace(0.2, 0.8, 61) if candidates is None else np.asarray(candidates, dtype=float)
    if (candidates.ndim != 1 or not len(candidates) or not np.isfinite(candidates).all()
            or np.any((candidates < 0) | (candidates > 1)) or not 0 <= default_threshold <= 1
            or min_positive < 1):
        raise ValueError("invalid threshold selection parameters")
    thresholds = np.full(y.shape[1], default_threshold, dtype=np.float64)
    details = []
    for c in range(y.shape[1]):
        positives = int(y[:, c].sum())
        negatives = len(y) - positives
        eligible = positives >= min_positive and negatives > 0
        best_f1 = None
        if eligible:
            scores = []
            for th in candidates:
                pred = p[:, c] >= th
                tp = np.sum(pred & y[:, c]); fp = np.sum(pred & ~y[:, c]); fn = np.sum(~pred & y[:, c])
                scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
            # Deterministic tie-break: nearest to default, then smaller threshold.
            best_f1 = float(max(scores))
            ties = candidates[np.isclose(scores, best_f1, rtol=0, atol=1e-12)]
            thresholds[c] = min(ties, key=lambda th: (abs(th - default_threshold), th))
        details.append({"n_positive": positives, "n_negative": negatives,
                        "optimized": bool(eligible), "validation_f1": best_f1})
    return thresholds, details


def evaluate_with_thresholds(y_true, y_prob, thresholds, classes, min_reportable_positive=20):
    """Report all class F1s, micro F1, defined AUROCs and support explicitly."""
    y, p = _validate(y_true, y_prob)
    th = np.asarray(thresholds, dtype=float)
    if (th.shape != (y.shape[1],) or len(classes) != y.shape[1]
            or len(set(classes)) != len(classes) or not np.isfinite(th).all()
            or np.any((th < 0) | (th > 1))):
        raise ValueError("thresholds and unique class names must match model outputs")
    pred = p >= th[None, :]
    tp = (pred & y).sum(axis=0); fp = (pred & ~y).sum(axis=0); fn = (~pred & y).sum(axis=0)
    tn = (~pred & ~y).sum(axis=0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)
    per_class = {}
    aucs = []
    for i, name in enumerate(classes):
        score = auroc(y[:, i], p[:, i]); n_pos = int(y[:, i].sum()); n_neg = len(y) - n_pos
        valid_auc = np.isfinite(score)
        if valid_auc: aucs.append(score)
        per_class[name] = {"threshold": float(th[i]), "n_positive": n_pos, "n_negative": n_neg,
                           "reportable": bool(n_pos >= min_reportable_positive and n_neg > 0),
                           "auroc": float(score) if valid_auc else None, "f1": float(f1[i]),
                           "sensitivity": float(tp[i] / n_pos) if n_pos else None,
                           "specificity": float(tn[i] / n_neg) if n_neg else None}
    total = 2 * tp.sum() + fp.sum() + fn.sum()
    return {"macro_auroc": float(np.mean(aucs)) if aucs else None,
            "auroc_defined_classes": len(aucs), "macro_f1": float(f1.mean()),
            "micro_f1": float(2 * tp.sum() / total) if total else 0.0,
            "per_class": per_class}
