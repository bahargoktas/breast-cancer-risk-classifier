import numpy as np
import pytest

from bcrisk.data import load_data, split_data
from bcrisk.evaluate import binary_metrics, threshold_for_sensitivity
from bcrisk.models import build_models


def test_label_encoding_marks_malignant_as_positive():
    X, y = load_data()
    assert X.shape == (569, 30)
    # WDBC has 212 malignant and 357 benign tumours.
    assert y.sum() == 212
    assert (y == 0).sum() == 357


def test_split_is_stratified():
    X, y = load_data()
    _, _, y_train, y_test = split_data(X, y, seed=0)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


@pytest.mark.parametrize("name", list(build_models().keys()))
def test_every_model_outputs_probabilities(name):
    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y, seed=0)
    model = build_models()[name].fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    thr = threshold_for_sensitivity(y, proba, target=0.95)
    assert binary_metrics(y, proba, thr)["sensitivity"] >= 0.95


def test_binary_metrics_on_known_confusion_matrix():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.2, 0.8, 0.1])
    m = binary_metrics(y, proba, 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5
