"""Slice N: gated vs plain temperature, head to head (the bar slice M did not set).

Slice M's weakness: its three bars only guarded against harm, so ``gated_temperature`` became the default
while on mean NLL it was weakly *worse* than plain temperature (3 cells worse by up to 0.0034, 1 better by
0.00003). It named the next pre-registration: a head-to-head bar, with the gate's eps chosen on dev seeds or
set to 0, and "if it fails, the default should go back to plain temperature". Slice N is that test.

* **Dev (eps choice only):** slice M's committed grid (seeds 60-69, now spent). On a (cell, seed) the gate
  with threshold ``eps`` equals plain temperature when the recorded CV gain is > eps and 'none' otherwise,
  so every eps in :data:`EPS_GRID` is scored from the committed rows without refitting. ``eps*`` is the eps
  with the lowest mean (over the 10 cells) of mean NLL(gated) - mean NLL(temperature); ties go to the larger
  eps.
* **Eval:** fresh seeds 70-79 (G 0-9, H 20-29, I 30-39, J/K 40-49, L 50-59, M 60-69 are used), slice M's 10
  cells and split. Maps: ``none``, ``temperature``, ``gated_star`` (GatedTemperature with eps*) and
  ``gated_m`` (eps 0.002, the current default; reported, not decided).

:data:`PREREGISTERED` is committed before any evaluation seed runs and before eps* is computed.
"""

from __future__ import annotations

EVAL_SEEDS = tuple(range(70, 80))
DEV_GRID = "results/slice_m_grid.csv"
EPS_GRID = (0.0, 0.0005, 0.001, 0.002)
GATE_FOLDS = 5
CURRENT_EPS = 0.002
CELL_SLACK_NLL = 0.001
ECE_SLACK = 0.002
MAPS = ("none", "temperature", "gated_star", "gated_m")

PREREGISTERED = {
    "eps_choice": (
        "eps* = argmin over EPS_GRID (0, 0.0005, 0.001, 0.002) of the mean over the 10 cells of mean NLL(gated eps) - "
        "mean NLL(temperature) on slice M's committed seeds 60-69 (gate = temperature iff recorded CV gain > eps); "
        "ties go to the larger eps."
    ),
    "N1_head_to_head": (
        "On seeds 70-79, the mean over the 10 cells of mean test NLL(gated_star) - mean test NLL(temperature) is <= 0."
    ),
    "N2_no_cell_worse": (
        "In none of the 10 cells is gated_star's mean test NLL more than 0.001 above plain temperature's."
    ),
    "N3_ece": (
        "In none of the 10 cells is gated_star's mean test classwise ECE more than 0.002 above plain temperature's."
    ),
    "decision": (
        "If N1, N2 and N3 all pass, RECOMMENDED_MULTICLASS_MAP stays 'gated_temperature' and GatedTemperature's "
        "default eps becomes eps*. Otherwise RECOMMENDED_MULTICLASS_MAP reverts to 'temperature' (as slice M said) and "
        "gated_temperature stays selectable."
    ),
    "expectation": (
        "Written before eps* or any evaluation seed: eps* = 0, because every positive eps only closes the gate on "
        "seeds where temperature's CV gain is small but mostly real (slice M post-hoc: 25 of 35 closed seeds would "
        "have gained). N2 and N3 pass (the gate is temperature or none, and both are close where T ~ 1). N1 is a "
        "coin flip with a lean to fail: a gate can only match temperature where it opens and can only win where "
        "temperature hurts, which slice M saw on 10 of 100 pairs by at most 0.0011. Guess: N1 fails narrowly and the "
        "default reverts to plain temperature."
    ),
    "reported_not_decided": (
        "gated_m (eps 0.002) vs temperature on the fresh seeds; gate-open share and mean CV gain per cell; "
        "the dev table for every eps; accuracy, top-label ECE, Brier."
    ),
}


# ---------------------------------------------------------------------------
# The run (written after the protocol above was committed; nothing in it changes a frozen choice).

import json  # noqa: E402
import warnings  # noqa: E402
from typing import Iterable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def dev_eps_table(dev: pd.DataFrame, eps_grid: Iterable[float] = EPS_GRID) -> pd.DataFrame:
    """Score every eps on the committed slice M rows: gated(eps) = temperature iff cv_gain > eps, else none."""
    w = dev.pivot_table(index=["dataset", "model", "seed"], columns="map", values="nll")
    gain = dev[dev["map"] == "gated_temperature"].set_index(["dataset", "model", "seed"])["cv_gain"].loc[w.index]
    rows = []
    for eps in eps_grid:
        gated = np.where(gain > eps, w["temperature"], w["none"])
        diff = pd.Series(gated - w["temperature"].to_numpy(), index=w.index)
        per_cell = diff.groupby(level=[0, 1], sort=False).mean()
        rows.append({"eps": eps, "mean_diff_vs_temperature": float(per_cell.mean()),
                     "max_cell_diff": float(per_cell.max()), "cells_worse": int((per_cell > 0).sum()),
                     "cells_better": int((per_cell < 0).sum()), "open_share": float((gain > eps).mean())})
    return pd.DataFrame(rows)


def choose_eps(table: pd.DataFrame) -> float:
    """Lowest mean difference; ties go to the larger eps."""
    best = table["mean_diff_vs_temperature"].min()
    return float(table.loc[np.isclose(table["mean_diff_vs_temperature"], best, rtol=0, atol=1e-12), "eps"].max())
