"""Candidate models. Distance- and margin-based models get a scaler in their pipeline."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_models(seed: int = 42) -> dict[str, Pipeline]:
    """Five model families, from a linear baseline to tree ensembles."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed)
        ),
        # SVC has no native probabilities; Platt scaling via CalibratedClassifierCV adds them.
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), ensemble=False),
        ),
        "k-NN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        ),
        "Gradient Boosting": make_pipeline(HistGradientBoostingClassifier(random_state=seed)),
    }
