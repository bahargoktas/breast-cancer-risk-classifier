# Breast Cancer Risk Classifier

Explainable machine-learning models that predict whether a breast tumour is **malignant or benign** from cell-nucleus measurements, with a decision threshold chosen for **screening** (missing a cancer is far worse than a false alarm).

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange) ![tests](https://img.shields.io/badge/tests-pytest-green)

## Why this project

Most tutorials on this dataset stop at "accuracy = 97%". In a clinical screening setting that number is not very useful:

- A **false negative** (a cancer predicted as benign) can delay treatment.
- A **false positive** leads to an extra check-up or biopsy.

So this project treats the problem the way a screening tool would: compare models with proper cross-validation, then **move the decision threshold** so the model catches as many malignant tumours as possible, and report the price paid in false alarms, with confidence intervals.

## Dataset

[Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from the UCI Machine Learning Repository, shipped with scikit-learn (no download needed).

| | |
|---|---|
| Samples | 569 tumours (212 malignant, 357 benign) |
| Features | 30 numeric features computed from digitised fine-needle aspirate (FNA) images: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension. Each one has a *mean*, *standard error* and *worst* (largest) value |
| Label | scikit-learn encodes 0 = malignant. This project flips it so **1 = malignant** and every metric refers to the cancer class |

## Method

1. **Hold-out split.** 80% train (455) / 20% test (114), stratified. The test set is used **once**, at the very end.
2. **Model comparison.** Five model families, compared with 5-fold stratified CV repeated 3 times (15 folds) on the training set:
   Logistic Regression, SVM (RBF, Platt-calibrated), k-NN, Random Forest, Histogram Gradient Boosting.
   Scale-sensitive models get a `StandardScaler` inside the pipeline, so there is no leakage across folds.
3. **Threshold selection.** Out-of-fold probabilities for the best model are used to find the **highest threshold that still reaches ≥ 98% sensitivity**. This is still training data only.
4. **Final evaluation.** Fit on the full training set and evaluate on the test set at both the default 0.50 threshold and the screening threshold. 95% bootstrap intervals (2,000 resamples) show how uncertain a 114-case test set is.
5. **Explainability.** Permutation importance on the test set: how much does ROC-AUC drop when one feature is shuffled?

## Results

### Cross-validation (training set, mean ± SD over 15 folds)

| Model | ROC-AUC | PR-AUC | Sensitivity @0.5 | Brier ↓ |
|---|---|---|---|---|
| **Logistic Regression** | **0.996 ± 0.005** | **0.995** | **0.957** | **0.019** |
| SVM (RBF) | 0.995 ± 0.005 | 0.994 | 0.957 | 0.023 |
| Gradient Boosting | 0.992 ± 0.006 | 0.990 | 0.931 | 0.029 |
| Random Forest | 0.990 ± 0.008 | 0.988 | 0.926 | 0.033 |
| k-NN (k=7) | 0.987 ± 0.014 | 0.981 | 0.916 | 0.031 |

The simplest model wins. On 30 well-engineered features the classes are close to linearly separable, and logistic regression is also the best calibrated (lowest Brier score).

![Model comparison](results/figures/cv_comparison.png)

### Hold-out test set (114 tumours, 42 malignant), Logistic Regression

Test ROC-AUC **0.996** (95% CI 0.986–1.000), PR-AUC 0.994, Brier 0.021.

| Threshold | Sensitivity | Specificity | Precision (PPV) | NPV | Missed cancers (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|
| Default 0.50 | 0.929 (39/42) | 0.986 (71/72) | 0.975 | 0.959 | **3** | 1 |
| Screening 0.21 | **0.976 (41/42)** | 0.958 (69/72) | 0.932 | 0.986 | **1** | 3 |

Lowering the threshold from 0.50 to 0.21 **cuts missed cancers from 3 to 1** at the cost of **2 extra false alarms**. For a screening tool that is usually the right trade.
Bootstrap 95% intervals at the screening threshold are 0.92–1.00 for sensitivity and 0.91–1.00 for specificity. With 42 malignant cases, a single miss moves sensitivity by 2.4 points.

| ROC curve (zoomed) | Confusion matrices |
|---|---|
| ![ROC](results/figures/roc_curve.png) | ![Confusion matrices](results/figures/confusion_matrices.png) |

### Calibration and explainability

| Calibration | Permutation importance |
|---|---|
| ![Calibration](results/figures/calibration.png) | ![Feature importance](results/figures/permutation_importance.png) |

- Predicted probabilities track observed frequencies closely. Most cases sit near 0 or 1, and the few mid-range bins (7–11 samples) are noisy.
- The *worst* (largest-nucleus) measurements of **symmetry, texture and concavity** matter most. Shape irregularity of the most abnormal cells is the strongest signal, which matches how cytopathologists describe malignant nuclei.

## Limitations

- **Small, single-source dataset.** 569 cases from one institution, collected in the early 1990s. Results will not transfer to other hospitals, scanners or populations without external validation.
- **Engineered features, not raw images.** The model sees 30 numbers that a human-guided image analysis produced, not the slides themselves.
- **Correlated features.** Radius, perimeter and area are almost collinear, so permutation importance spreads credit between them and can understate each one.
- **Not a medical device.** This is an educational project and must not be used for diagnosis.

## How to run

```bash
git clone https://github.com/bahargoktas/breast-cancer-risk-classifier.git
cd breast-cancer-risk-classifier
pip install -r requirements.txt

python train.py                              # full pipeline, about 15 s on a laptop CPU
python train.py --target-sensitivity 0.95    # try a different screening target
pytest -q                                    # 9 tests
```

Outputs are written to `results/`: `metrics.json`, `cv_results.csv`, `permutation_importance.csv` and the figures. Everything is seeded (`--seed 42`) and reproducible.

## Project structure

```
breast-cancer-risk-classifier/
├── bcrisk/
│   ├── data.py        # loading + label flip + stratified split
│   ├── models.py      # five candidate pipelines
│   ├── evaluate.py    # CV comparison, threshold search, metrics, bootstrap CIs, permutation importance
│   └── plots.py       # README figures
├── tests/
│   └── test_pipeline.py
├── results/           # metrics and figures from the last run
├── train.py           # end-to-end entry point
└── requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
