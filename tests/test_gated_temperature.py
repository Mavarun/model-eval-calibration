"""Slice M's GatedTemperature: opens on miscalibrated scores, closes on calibrated ones, never sees test rows."""

import numpy as np
import pytest
from scipy.special import softmax

from model_eval_calibration.multiclass import GatedTemperature, MulticlassTemperature, fit_multiclass_map


def _scores(n=1500, k=4, temp=1.0, seed=0):
    """Labels drawn from softmax(z); scores reported as softmax(z / temp) (temp < 1: over-confident)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, k))
    y = np.array([rng.choice(k, p=row) for row in softmax(z, axis=1)])
    return softmax(z / temp, axis=1), y


def test_opens_on_overconfident_scores():
    p, y = _scores(temp=0.4)
    g = GatedTemperature(seed=1).fit(p, y)
    assert g.applied_ and g.cv_gain_ > 0.05
    full = MulticlassTemperature().fit(p, y)
    assert g.T_ == pytest.approx(full.T_) and np.allclose(g.transform(p), full.transform(p))


def test_closes_on_calibrated_scores():
    p, y = _scores(temp=1.0, seed=3)
    g = GatedTemperature(seed=1).fit(p, y)
    assert not g.applied_ and g.cv_gain_ <= 0.002 and g.T_ == 1.0
    assert np.array_equal(g.transform(p), p)


def test_deterministic_and_seeded():
    p, y = _scores(temp=0.9, seed=5)
    a, b = GatedTemperature(seed=7).fit(p, y), GatedTemperature(seed=7).fit(p, y)
    assert a.cv_gain_ == b.cv_gain_


def test_eps_is_the_gate():
    p, y = _scores(temp=0.4)
    g = GatedTemperature(seed=1).fit(p, y)
    assert not GatedTemperature(seed=1, eps=g.cv_gain_ + 1e-9).fit(p, y).applied_


def test_fit_multiclass_map_and_errors():
    p, y = _scores(temp=0.4)
    assert isinstance(fit_multiclass_map(p, y, "gated_temperature"), GatedTemperature)
    with pytest.raises(RuntimeError):
        GatedTemperature().transform(p)
    with pytest.raises(ValueError):
        GatedTemperature(folds=1)
    y1 = y.copy()
    y1[:] = 0
    y1[0] = 1  # one row of class 1: cannot stratify
    with pytest.raises(ValueError):
        GatedTemperature().fit(p, y1)
