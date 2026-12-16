"""Slice N's eps choice reproduces from slice M's committed grid (no refit)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_eval_calibration import multiclass_n as N

ROOT = Path(__file__).resolve().parents[1]


def test_eps_star_reproduces():
    t = N.dev_eps_table(pd.read_csv(ROOT / N.DEV_GRID))
    rec = json.loads((ROOT / "results" / "slice_n_dev_eps.json").read_text())
    assert N.choose_eps(t) == rec["eps_star"] == 0.0
    np.testing.assert_allclose(t["mean_diff_vs_temperature"], [r["mean_diff_vs_temperature"] for r in rec["table"]])
    # every gate is worse than plain temperature on the dev seeds, and less so the lower eps is
    assert (t["mean_diff_vs_temperature"] > 0).all() and t["mean_diff_vs_temperature"].is_monotonic_increasing


def test_eps_0002_row_matches_slice_m():
    m = json.loads((ROOT / "results" / "slice_m_decisions.json").read_text())
    worst = max(c["nll_gated"] - c["nll_temperature"] for c in m["cells"])
    row = N.dev_eps_table(pd.read_csv(ROOT / N.DEV_GRID), [0.002]).iloc[0]
    assert abs(row["max_cell_diff"] - worst) < 1e-6


def test_ties_go_to_the_larger_eps():
    t = pd.DataFrame({"eps": [0.0, 0.001], "mean_diff_vs_temperature": [0.1, 0.1]})
    assert N.choose_eps(t) == 0.001
