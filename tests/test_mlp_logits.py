"""Slice L: MLP logits and temperature scaling on logits."""

import warnings

import numpy as np
import pytest
from scipy.special import log_softmax, softmax
from sklearn.datasets import load_digits, make_classification
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_eval_calibration.mlp import mlp_logits
from model_eval_calibration.multiclass import LogitTemperature, MulticlassTemperature


@pytest.fixture(scope="module")
def fitted():
    x, y = make_classification(n_samples=600, n_features=10, n_informative=6, n_classes=4, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=200, random_state=0))
        m.fit(x[:400], y[:400])
    return m, x[400:], y[400:]


def test_softmax_of_logits_is_predict_proba(fitted):
    m, x, _ = fitted
    np.testing.assert_allclose(softmax(mlp_logits(m, x), axis=1), m.predict_proba(x), atol=1e-10)


@pytest.mark.parametrize("act", ["tanh", "logistic", "identity"])
def test_other_activations(act):
    x, y = load_digits(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = MLPClassifier(hidden_layer_sizes=(12,), activation=act, max_iter=30, random_state=1).fit(x[:300], y[:300])
    np.testing.assert_allclose(softmax(mlp_logits(m, x[300:400]), axis=1), m.predict_proba(x[300:400]), atol=1e-10)


def test_rejects_non_mlp_and_binary():
    x, y = make_classification(n_samples=100, random_state=0)
    with pytest.raises(ValueError):
        mlp_logits(LogisticRegression().fit(x, y), x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        b = MLPClassifier(max_iter=5, random_state=0).fit(x, y)
    with pytest.raises(ValueError):
        mlp_logits(b, x)


def test_logit_temperature_matches_probability_path_without_underflow(fitted):
    m, x, y = fitted
    z = mlp_logits(m, x)
    p = m.predict_proba(x)
    assert p.min() > 1e-10  # no class underflows the 1e-12 clip here
    lt, pt = LogitTemperature().fit(z, y), MulticlassTemperature().fit(p, y)
    assert abs(lt.T_ - pt.T_) < 1e-4
    np.testing.assert_allclose(lt.transform(z), pt.transform(p), atol=1e-6)


def test_logit_temperature_is_shift_invariant_and_recovers_t():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, size=(4000, 5))
    y = np.array([rng.choice(5, p=q) for q in softmax(z / 2.5, axis=1)])
    t = LogitTemperature().fit(z, y)
    assert abs(t.T_ - 2.5) < 0.15
    t2 = LogitTemperature().fit(z + rng.normal(size=(4000, 1)) * 50, y)
    assert abs(t2.T_ - t.T_) < 1e-6


def test_logit_temperature_differs_when_probabilities_underflow():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 25, size=(3000, 4))  # logit gaps far beyond log(1e12) ~ 27.6
    y = np.array([rng.choice(4, p=q) for q in softmax(z / 8.0, axis=1)])
    p = np.exp(log_softmax(z, axis=1))
    assert (p < 1e-12).mean() > 0.2
    lt, pt = LogitTemperature().fit(z, y), MulticlassTemperature().fit(p, y)
    assert abs(lt.T_ - 8.0) < 0.6 and abs(pt.T_ - lt.T_) > 0.3


def test_logit_temperature_validates():
    with pytest.raises(ValueError):
        LogitTemperature().fit(np.zeros((3, 2)), np.array([0, 2, 1]))
    with pytest.raises(RuntimeError):
        LogitTemperature().transform(np.zeros((2, 2)))
