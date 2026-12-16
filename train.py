"""End-to-end run: compare models, pick a screening threshold, evaluate once on the test set.

Usage:
    python train.py                      # default seed 42, target sensitivity 0.98
    python train.py --target-sensitivity 0.95 --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bcrisk.data import load_data, split_data
from bcrisk.evaluate import (
    binary_metrics,
    bootstrap_ci,
    compare_models,
    feature_importance,
    out_of_fold_proba,
    ranking_metrics,
    threshold_for_sensitivity,
)
from bcrisk.models import build_models
from bcrisk import plots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-sensitivity", type=float, default=0.98)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data: hold out 20% that no model selection step ever sees.
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, seed=args.seed)
    print(f"Train: {len(y_train)} samples ({y_train.sum()} malignant) | "
          f"Test: {len(y_test)} samples ({y_test.sum()} malignant)")

    # 2. Compare five model families with repeated stratified CV on the training set.
    models = build_models(seed=args.seed)
    cv_df = compare_models(models, X_train, y_train, seed=args.seed)
    cv_df.to_csv(args.out / "cv_results.csv", index=False, float_format="%.4f")
    print("\nCross-validation (training set):")
    print(cv_df[["model", "roc_auc_mean", "roc_auc_std", "sensitivity_mean", "brier_mean"]]
          .to_string(index=False, float_format="%.4f"))

    best_name = cv_df.loc[0, "model"]
    best = models[best_name]
    print(f"\nSelected model: {best_name}")

    # 3. Choose a decision threshold from out-of-fold probabilities (still training data only).
    oof = out_of_fold_proba(best, X_train, y_train, seed=args.seed)
    thr = threshold_for_sensitivity(y_train, oof, target=args.target_sensitivity)
    print(f"Threshold for >= {args.target_sensitivity:.0%} sensitivity (OOF): {thr:.3f}")

    # 4. Fit on the full training set and evaluate ONCE on the hold-out test set.
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    rank = ranking_metrics(y_test, proba)
    at_default = binary_metrics(y_test, proba, 0.5)
    at_tuned = binary_metrics(y_test, proba, thr)
    ci = bootstrap_ci(y_test, proba, thr, seed=args.seed)
    imp = feature_importance(best, X_test, y_test, seed=args.seed)
    imp.to_csv(args.out / "permutation_importance.csv", index=False, float_format="%.5f")

    metrics = {
        "dataset": {"n_train": int(len(y_train)), "n_test": int(len(y_test)),
                    "malignant_train": int(y_train.sum()), "malignant_test": int(y_test.sum())},
        "selected_model": best_name,
        "target_sensitivity": args.target_sensitivity,
        "test_ranking": rank,
        "test_at_threshold_0.5": at_default,
        "test_at_tuned_threshold": at_tuned,
        "bootstrap_95ci_tuned": ci,
        "oof_brier_train": float(ranking_metrics(y_train, oof)["brier"]),
        "seed": args.seed,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nTest ROC-AUC {rank['roc_auc']:.3f} | PR-AUC {rank['pr_auc']:.3f} | Brier {rank['brier']:.3f}")
    for label, m in (("0.50", at_default), (f"{thr:.2f}", at_tuned)):
        cm = m["confusion_matrix"]
        print(f"  threshold {label}: sensitivity {m['sensitivity']:.3f}, specificity "
              f"{m['specificity']:.3f}, missed cancers (FN) {cm['fn']}, false alarms (FP) {cm['fp']}")

    # 5. Figures.
    plots.plot_cv_comparison(cv_df, fig_dir / "cv_comparison.png")
    plots.plot_roc(y_test, proba, 0.5, thr, rank["roc_auc"], fig_dir / "roc_curve.png")
    plots.plot_confusion(
        [at_default["confusion_matrix"], at_tuned["confusion_matrix"]],
        ["Default threshold 0.50", f"Screening threshold {thr:.2f}"],
        fig_dir / "confusion_matrices.png",
    )
    plots.plot_calibration(y_train, oof, metrics["oof_brier_train"], fig_dir / "calibration.png")
    plots.plot_importance(imp, fig_dir / "permutation_importance.png")
    print(f"\nSaved metrics and figures to {args.out}/")


if __name__ == "__main__":
    main()
