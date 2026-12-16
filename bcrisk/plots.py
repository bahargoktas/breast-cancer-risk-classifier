"""Figures for the README. Single-hue where there is one series; text stays in text colours."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REF = "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": REF,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_cv_comparison(cv_df, path: Path) -> None:
    df = cv_df.sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(df))
    upper = np.minimum(df["roc_auc_mean"] + df["roc_auc_std"], 1.0) - df["roc_auc_mean"]
    ax.errorbar(
        df["roc_auc_mean"], y, xerr=[df["roc_auc_std"], upper], fmt="o", color=BLUE,
        ecolor=BLUE, elinewidth=2, capsize=0, markersize=8,
    )
    for yi, (m, u) in enumerate(zip(df["roc_auc_mean"], upper)):
        ax.annotate(f"{m:.3f}", (m + u, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, df["model"], color=TEXT)
    ax.grid(axis="y", visible=False)
    lo = (df["roc_auc_mean"] - df["roc_auc_std"]).min()
    ax.set_xlim(max(0.0, lo - 0.005), 1.006)
    ax.set_xlabel("ROC-AUC (mean ± 1 SD, 5-fold CV × 3 repeats)")
    ax.set_title("Model comparison on the training set")
    _save(fig, path)


def plot_roc(y_test, proba, thr_default: float, thr_tuned: float, auc: float, path: Path) -> None:
    """ROC on the test set, zoomed to the top-left corner where all the differences are."""
    fpr, tpr, _ = roc_curve(y_test, proba)
    y = np.asarray(y_test)

    def point(t):
        pred = proba >= t
        return (pred & (y == 0)).sum() / (y == 0).sum(), (pred & (y == 1)).sum() / (y == 1).sum()

    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2, drawstyle="steps-post")
    x0, y0 = point(thr_default)
    x1, y1 = point(thr_tuned)
    ax.plot(x0, y0, "o", markersize=9, markerfacecolor="white", markeredgecolor=TEXT, markeredgewidth=1.5, zorder=3)
    ax.plot(x1, y1, "o", markersize=9, color=ORANGE, markeredgecolor="white", markeredgewidth=2, zorder=3)
    arrow = dict(arrowstyle="-", color=TEXT_2, linewidth=0.8)
    ax.annotate(f"default threshold {thr_default:.2f}\nsensitivity {y0:.2f}, FPR {x0:.2f}", (x0, y0),
                xytext=(0.09, 0.90), color=TEXT, fontsize=9, arrowprops=arrow)
    ax.annotate(f"screening threshold {thr_tuned:.2f}\nsensitivity {y1:.2f}, FPR {x1:.2f}", (x1, y1),
                xytext=(0.12, 0.945), color=TEXT, fontsize=9, arrowprops=arrow)
    ax.annotate(f"ROC-AUC = {auc:.3f}", (0.19, 0.83), color=TEXT, fontsize=10)
    ax.set_xlim(-0.005, 0.30)
    ax.set_ylim(0.80, 1.005)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("Sensitivity (malignant recall)")
    ax.set_title("ROC curve on the hold-out test set (zoomed)")
    _save(fig, path)


def plot_confusion(cms: list[dict], titles: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 3.8))
    vmax = max(max(cm.values()) for cm in cms)
    for ax, cm, title in zip(np.atleast_1d(axes), cms, titles):
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap=BLUES, vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                v = mat[i, j]
                ax.text(j, i, str(v), ha="center", va="center", fontsize=16, fontweight="bold",
                        color="white" if v > vmax * 0.55 else TEXT)
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11)
    _save(fig, path)


def plot_calibration(y_train, oof_proba, brier: float, path: Path, n_bins: int = 5) -> None:
    """Reliability diagram with equal-width bins; each point is labelled with its sample count."""
    y = np.asarray(y_train)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(oof_proba, edges[1:-1]), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            xs.append(oof_proba[mask].mean()); ys.append(y[mask].mean()); ns.append(int(mask.sum()))
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=REF, linewidth=1)
    ax.plot(xs, ys, "-o", color=BLUE, linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    for x, yv, n in zip(xs, ys, ns):
        ax.annotate(f"n={n}", (x, yv), xytext=(-8, 9), textcoords="offset points",
                    color=TEXT_2, fontsize=8, ha="right")
    ax.annotate(f"Brier score = {brier:.3f}", (0.04, 0.92), color=TEXT, fontsize=10)
    ax.annotate("dashed line = perfect calibration", (0.04, 0.85), color=TEXT_2, fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Mean predicted probability of malignancy")
    ax.set_ylabel("Observed fraction malignant")
    ax.set_title(f"Calibration ({n_bins} equal-width bins, out-of-fold)")
    _save(fig, path)


def plot_importance(imp_df, path: Path, top: int = 10) -> None:
    df = imp_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(df))
    ax.barh(y, df["importance_mean"], height=0.6, color=BLUE)
    ax.errorbar(df["importance_mean"], y, xerr=df["importance_std"], fmt="none",
                ecolor=TEXT_2, elinewidth=1, capsize=0)
    ax.set_yticks(y, df["feature"], color=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled (mean ± SD, 30 repeats)")
    ax.set_title(f"Top {top} features by permutation importance")
    _save(fig, path)
