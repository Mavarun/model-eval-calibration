"""Slice M's committed results: the decision recomputes from the grid, the reading holds, one seed reproduces."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_eval_calibration import multiclass_m as M

RES = Path(__file__).resolve().parents[1] / "results"
GRID = pd.read_csv(RES / "slice_m_grid.csv")
DEC = json.loads((RES / "slice_m_decisions.json").read_text())
CELLS = {(c["dataset"], c["model"]): c for c in DEC["cells"]}


def test_grid_and_decision():
    assert len(GRID) == 2 * 5 * 10 * 3 and set(GRID.seed) == set(M.EVAL_SEEDS)
    assert DEC["preregistered"] == M.PREREGISTERED
    got = M.decide(GRID)
    assert (got["M1"], got["M2"], got["M3"]) == (DEC["M1"], DEC["M2"], DEC["M3"]) == (True, True, True)
    assert got["recommended_map"] == DEC["recommended_map"] == "gated_temperature"
    assert got["n_fix_cells"] == 6


def test_reading():
    fix = {k for k, c in CELLS.items() if c["fix_cell"]}
    assert fix == {("digits", "random_forest"), ("digits", "naive_bayes"), ("digits", "mlp_es"),
                   ("synth5", "random_forest"), ("synth5", "naive_bayes"), ("synth5", "mlp_long")}
    for k in fix:  # the gate opened on every seed where there was something to fix, so it kept all of it
        assert CELLS[k]["gate_open_share"] == 1.0 and abs(CELLS[k]["kept_share"] - 1.0) < 1e-12
    # where it closed, it mostly gave up temperature's small gains: on mean NLL gated is worse than temperature
    # in 3 cells, equal in the 6 fix cells, and better in 1 (synth5/logistic) by 0.00003
    d = {k: c["nll_gated"] - c["nll_temperature"] for k, c in CELLS.items()}
    assert sorted(k for k, v in d.items() if v > 1e-12) == [("digits", "logistic"), ("digits", "mlp_long"), ("synth5", "mlp_es")]
    assert [k for k, v in d.items() if v < -1e-12] == [("synth5", "logistic")] and d[("synth5", "logistic")] > -1e-4
    lost = CELLS[("digits", "logistic")]
    assert round(lost["nll_gated"] - lost["nll_temperature"], 4) == 0.0034 and lost["gate_open_share"] == 0.1


def test_one_seed_reproduces():
    rows = pd.DataFrame(M.run_cell("synth5", "mlp_es", 60))
    ref = GRID[(GRID.dataset == "synth5") & (GRID.model == "mlp_es") & (GRID.seed == 60)]
    assert np.allclose(rows.nll.values, ref.nll.values, atol=1e-5)
    assert np.array_equal(rows.gate_open.fillna(-1).values, ref.gate_open.fillna(-1).values)
