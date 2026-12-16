"""Model comparison, decision-threshold selection and hold-out evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)

CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "sensitivity": "recall",
    "precision": "precision",
    "f1": "f1",
    "brier": "neg_brier_score",
}


def compare_models(models: dict, X, y, seed: int = 42) -> pd.DataFrame:
    """5-fold stratified CV repeated 3 times on the training set only."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        row = {"model": name}
        for metric in CV_SCORING:
            values = scores[f"test_{metric}"]
            if metric == "brier":  # sklearn returns the negated Brier score
                values = -values
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)


def out_of_fold_proba(model, X, y, seed: int = 42) -> np.ndarray:
    """Probabilities for every training sample, each predicted by a model that never saw it."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def threshold_for_sensitivity(y_true, proba, target: float = 0.98) -> float:
    """Highest threshold whose sensitivity is still >= target.

    A higher threshold means fewer false alarms, so among all thresholds that
    reach the target sensitivity we keep the strictest one.
    """
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    ok = np.where(tpr >= target)[0]
    if len(ok) == 0:
        raise ValueError(f"No threshold reaches sensitivity {target}")
    best = ok[0]  # thresholds are sorted from high to low
    return float(min(thresholds[best], 1.0))


def binary_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else float("nan")
    return {
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision_ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ranking_metrics(y_true, proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def bootstrap_ci(y_true, proba, threshold: float, n_boot: int = 2000, seed: int = 42) -> dict:
    """95% percentile bootstrap intervals for the hold-out metrics.

    The test set has only ~114 cases, so a single number hides a lot of
    uncertainty; the interval makes that visible.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    stats = {"roc_auc": [], "sensitivity": [], "specificity": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, p = y_true[idx], proba[idx]
        if yt.min() == yt.max():
            continue
        stats["roc_auc"].append(roc_auc_score(yt, p))
        m = binary_metrics(yt, p, threshold)
        stats["sensitivity"].append(m["sensitivity"])
        stats["specificity"].append(m["specificity"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def feature_importance(model, X_test, y_test, seed: int = 42) -> pd.DataFrame:
    """Permutation importance on the hold-out set: drop in ROC-AUC when a feature is shuffled."""
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=seed, n_jobs=-1
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
