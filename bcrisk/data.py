"""Data loading for the Wisconsin Diagnostic Breast Cancer (WDBC) dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return features and a binary label where 1 = malignant, 0 = benign.

    scikit-learn encodes the WDBC target as 0 = malignant and 1 = benign.
    In a screening setting the class we care about catching is the malignant
    one, so we flip the encoding to make "malignant" the positive class.
    Every metric in this project (sensitivity, precision, ...) is therefore
    reported for malignant tumours.
    """
    ds = load_breast_cancer(as_frame=True)
    X = ds.data
    y = (ds.target == 0).astype(int).rename("malignant")
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out split. The test set is touched once, at the very end."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
