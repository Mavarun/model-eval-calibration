"""Slice N's committed results: the decision recomputes from the grid, the reading holds, one seed reproduces."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_eval_calibration import multiclass_n as N

RES = Path(__file__).resolve().parents[1] / "results"
GRID = pd.read_csv(RES / "slice_n_grid.csv")
DEC = json.loads((RES / "slice_n_decisions.json").read_text())
CELLS = {(c["dataset"], c["model"]): c for c in DEC["cells"]}


def test_grid_and_decision():
    assert len(GRID) == 2 * 5 * 10 * 4 and set(GRID.seed) == set(N.EVAL_SEEDS)
    assert DEC["preregistered"] == N.PREREGISTERED and DEC["eps_star"] == 0.0
    got = N.decide(GRID, 0.0)
    assert (got["N1"], got["N2"], got["N3"]) == (DEC["N1"], DEC["N2"], DEC["N3"]) == (True, True, True)
    assert got["recommended_map"] == DEC["recommended_map"] == "gated_temperature"
    assert got["gate_default_eps"] == 0.0


def test_reading():
    # N1 passes by noise: gated eps 0 beats temperature by 0.00004 nats averaged over the cells
    assert -1e-4 < DEC["mean_d_nll_star"] < 0
    d = {k: c["d_nll_star"] for k, c in CELLS.items()}
    assert [k for k, v in d.items() if v > 1e-12] == [("digits", "logistic")] and round(d[("digits", "logistic")], 4) == 0.0007
    assert sorted(k for k, v in d.items() if v < -1e-12) == [("digits", "mlp_long"), ("synth5", "logistic"), ("synth5", "mlp_es")]
    # the eps 0.002 gate (the slice M default) would have failed N1 and N2 on these seeds
    assert DEC["mean_d_nll_m"] > 0 and DEC["max_d_nll_m"] > N.CELL_SLACK_NLL
    for k in [("digits", "random_forest"), ("digits", "naive_bayes"), ("digits", "mlp_es"),
              ("synth5", "random_forest"), ("synth5", "naive_bayes"), ("synth5", "mlp_long")]:
        assert CELLS[k]["open_star"] == 1.0 and abs(d[k]) < 1e-12


def test_one_seed_reproduces():
    got = pd.DataFrame(N.run_cell("synth5", "logistic", 70, 0.0))
    ref = GRID[(GRID.dataset == "synth5") & (GRID.model == "logistic") & (GRID.seed == 70)]
    np.testing.assert_allclose(got["nll"].to_numpy(), ref["nll"].to_numpy(), atol=1e-6)
