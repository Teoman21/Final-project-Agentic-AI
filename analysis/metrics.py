# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Detection metrics: AUROC, TPR at a fixed FPR, accuracy/F1, bootstrap CIs, CV probes."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def auroc(scores, y) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def tpr_at_fpr(scores, y, fpr: float = 0.01) -> float:
    """Detection rate when the threshold is set so that at most `fpr` of negatives fire."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    f, t, _ = roc_curve(y, scores)
    ok = f <= fpr
    return float(t[ok].max()) if ok.any() else 0.0


def classification(p, y, threshold: float = 0.5) -> dict:
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auroc": auroc(p, y),
        "tpr@1%fpr": tpr_at_fpr(p, y, 0.01),
    }


def bootstrap_ci(fn: Callable, scores, y, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    scores, y = np.asarray(scores), np.asarray(y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(scores[i], y[i]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mean_ci(xs) -> tuple[float, float]:
    """Mean and 95% CI half-width (normal approx.), as in MechSuits' 5-seed tables."""
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / np.sqrt(len(xs)))


def cv_probe_auroc(X, y, groups: Optional[np.ndarray] = None, folds: int = 5, seed: int = 0) -> float:
    """Linear decodability: AUROC of a standardized logistic-regression probe, out of fold."""
    y = np.asarray(y)
    if groups is not None and len(np.unique(groups)) >= folds:
        split = GroupKFold(n_splits=folds).split(X, y, groups)
    else:
        split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y)
    out = np.zeros(len(y), dtype=float)
    for tr, te in split:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(X[tr], y[tr])
        out[te] = clf.decision_function(X[te])
    return auroc(out, y)
