"""Slice L's committed results: the decision recomputes from the grid, and one seed reproduces."""

import json
from pathlib import Path

import pandas as pd

from model_eval_calibration import multiclass_l as L

RES = Path(__file__).resolve().parents[1] / "results"
GRID = pd.read_csv(RES / "slice_l_grid.csv")
DEC = json.loads((RES / "slice_l_decisions.json").read_text())


def test_grid_and_decision():
    assert len(GRID) == 2 * 2 * 10 * 3 and set(GRID.seed) == set(L.EVAL_SEEDS)
    assert DEC["preregistered"] == L.PREREGISTERED
    got = L.decide(GRID)
    assert (got["H1"], got["H2"]) == (DEC["H1"], DEC["H2"]) == (False, False)
    assert got["temperature_for_mlps"] == "not validated" and got["recommended_path"] == "probabilities"
    for a, b in zip(got["temperature_vs_none"], DEC["temperature_vs_none"]):
        assert a["ece_wins"] == b["ece_wins"] and abs(a["nll_diff"] - b["nll_diff"]) < 1e-5


def test_reading():
    t = {(r["dataset"], r["model"]): r for r in DEC["temperature_vs_none"]}
    # temperature wins every seed where the net is miscalibrated, in either direction ...
    assert t[("digits", "mlp_es")]["ece_wins"] == 10 and t[("synth5", "mlp_long")]["ece_wins"] == 10
    # ... is a coin flip where it is not, and never costs NLL
    assert t[("digits", "mlp_long")]["ece_wins"] < 7 and t[("synth5", "mlp_es")]["ece_wins"] < 7
    assert max(r["nll_diff"] for r in t.values()) < 0.01
    lg = {(r["dataset"], r["model"]): r for r in DEC["logit_vs_probability"]}
    assert all(r["nll_wins"] == 0 for r in lg.values())
    assert lg[("synth5", "mlp_long")]["nll_diff"] > 0  # the logit path is worse where rows underflow
    m = GRID[GRID["map"] == "temperature"].groupby(["dataset", "model"])["T"].mean()
    assert m[("digits", "mlp_es")] < 0.7 and m[("synth5", "mlp_long")] > 4


def test_one_seed_reproduces():
    ref = GRID[(GRID.seed == 50) & (GRID.dataset == "digits") & (GRID.model == "mlp_es")].set_index("map")
    for r in L.run_cell("digits", "mlp_es", 50):
        for k in ("classwise_ece", "nll", "T"):
            assert abs(r[k] - ref.loc[r["map"], k]) < 1e-5 or (pd.isna(r[k]) and pd.isna(ref.loc[r["map"], k])), k
