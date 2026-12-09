"""Slice M's post-hoc reading (decides nothing) recomputes from the committed grid."""

import json
from pathlib import Path

import pandas as pd

from model_eval_calibration import multiclass_m as M

RES = Path(__file__).resolve().parents[1] / "results"
PH = json.loads((RES / "slice_m_posthoc_closed.json").read_text())


def test_recomputes():
    assert M.posthoc_closed(pd.read_csv(RES / "slice_m_grid.csv")) == PH


def test_reading():
    # the gate closed on 35 (cell, seed) pairs; temperature would have been worse on test NLL on only 10 of them
    assert (PH["n_closed"], PH["temp_worse_nll_closed"]) == (35, 10)
    assert round(PH["mean_nll_given_up"], 4) == 0.0013 and round(PH["max_nll_harm_avoided"], 4) == 0.0011
    # the CV gain ranks temperature's real test gain well: the gate measures the right thing, the eps is the issue
    assert PH["spearman_cv_gain_vs_test_gain"] > 0.9
    assert {(c["dataset"], c["model"]) for c in PH["cells"]} == {
        ("digits", "logistic"), ("digits", "mlp_long"), ("synth5", "logistic"), ("synth5", "mlp_es")}
