import json
from pathlib import Path

import numpy as np
import pytest

from model_eval_calibration.multiclass import (
    RECOMMENDED_MULTICLASS_MAP, GatedTemperature, MulticlassTemperature, VectorScaling, fit_multiclass_map,
)

ROOT = Path(__file__).resolve().parents[1]


def test_default_follows_the_recorded_decisions():
    rec = json.loads((ROOT / "results" / "slice_g_decisions.json").read_text())
    assert rec["recommended"] == "temperature"  # slice G chose temperature over none / vector
    m = json.loads((ROOT / "results" / "slice_m_decisions.json").read_text())
    assert RECOMMENDED_MULTICLASS_MAP == m["recommended_map"] == "gated_temperature"  # slice M put it behind a gate
    n = json.loads((ROOT / "results" / "slice_n_decisions.json").read_text())
    assert RECOMMENDED_MULTICLASS_MAP == n["recommended_map"]  # slice N kept it head to head vs temperature
    assert GatedTemperature().eps == n["gate_default_eps"] == n["eps_star"] == 0.0


def test_fit_multiclass_map_dispatch():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), size=500)
    y = rng.integers(0, 3, size=500)
    assert isinstance(fit_multiclass_map(p, y), GatedTemperature)
    assert isinstance(fit_multiclass_map(p, y, "temperature"), MulticlassTemperature)
    assert isinstance(fit_multiclass_map(p, y, "vector"), VectorScaling)
    np.testing.assert_array_equal(fit_multiclass_map(p, y, "none").transform(p), p)
    with pytest.raises(ValueError):
        fit_multiclass_map(p, y, "isotonic")
