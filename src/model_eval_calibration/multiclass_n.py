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


def run_cell(dataset: str, model: str, seed: int, eps_star: float) -> list[dict]:
    from model_eval_calibration.multiclass import (
        GatedTemperature, MulticlassTemperature, classwise_ece, multiclass_brier, multiclass_nll, top_label_ece,
    )
    from model_eval_calibration.multiclass_eval import _renorm, load, split
    from model_eval_calibration.multiclass_m import _fit_model

    x, y = load(dataset, seed)
    x_tr, y_tr, x_cal, y_cal, x_te, y_te = split(x, y, seed)
    m = _fit_model(model, seed, x_tr, y_tr)
    p_cal, p_te = _renorm(m.predict_proba(x_cal)), _renorm(m.predict_proba(x_te))
    out = []
    for name in MAPS:
        extra = {"T": np.nan, "gate_open": np.nan, "cv_gain": np.nan}
        if name == "none":
            q = p_te
        elif name == "temperature":
            f = MulticlassTemperature().fit(p_cal, y_cal)
            q, extra["T"] = f.transform(p_te), f.T_
        else:
            eps = eps_star if name == "gated_star" else CURRENT_EPS
            f = GatedTemperature(folds=GATE_FOLDS, eps=eps, seed=seed).fit(p_cal, y_cal)
            q = f.transform(p_te)
            extra.update(T=f.T_, gate_open=float(f.applied_), cv_gain=f.cv_gain_)
        out.append({"seed": seed, "dataset": dataset, "model": model, "map": name, "n_test": len(y_te),
                    "accuracy": float((q.argmax(axis=1) == y_te).mean()), "classwise_ece": classwise_ece(y_te, q),
                    "top_label_ece": top_label_ece(y_te, q), "brier": multiclass_brier(y_te, q),
                    "nll": multiclass_nll(y_te, q), **extra})
    return out


def run_grid(eps_star: float, seeds: Iterable[int] = EVAL_SEEDS, datasets=("digits", "synth5"),
             models=("logistic", "random_forest", "naive_bayes", "mlp_es", "mlp_long")) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame([r for d in datasets for m in models for s in seeds for r in run_cell(d, m, s, eps_star)])


def cell_table(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["dataset", "model", "map"], sort=False)[["nll", "classwise_ece"]].mean().unstack("map")
    rows = []
    for (d, m), r in g.iterrows():
        sub = long[(long.dataset == d) & (long.model == m)]
        row = {"dataset": d, "model": m}
        for k in MAPS:
            row[f"nll_{k}"], row[f"ece_{k}"] = r[("nll", k)], r[("classwise_ece", k)]
        row["d_nll_star"] = row["nll_gated_star"] - row["nll_temperature"]
        row["d_nll_m"] = row["nll_gated_m"] - row["nll_temperature"]
        row["d_ece_star"] = row["ece_gated_star"] - row["ece_temperature"]
        row["open_star"] = float(sub[sub["map"] == "gated_star"].gate_open.mean())
        row["open_m"] = float(sub[sub["map"] == "gated_m"].gate_open.mean())
        row["mean_cv_gain"] = float(sub[sub["map"] == "gated_star"].cv_gain.mean())
        row["mean_T"] = float(sub[sub["map"] == "temperature"]["T"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def decide(long: pd.DataFrame, eps_star: float) -> dict:
    """Apply :data:`PREREGISTERED`."""
    t = cell_table(long)
    n1 = bool(t.d_nll_star.mean() <= 0)
    n2 = bool((t.d_nll_star <= CELL_SLACK_NLL).all())
    n3 = bool((t.d_ece_star <= ECE_SLACK).all())
    keep = n1 and n2 and n3
    return {"eps_star": eps_star, "N1": n1, "N2": n2, "N3": n3,
            "mean_d_nll_star": float(t.d_nll_star.mean()), "max_d_nll_star": float(t.d_nll_star.max()),
            "max_d_ece_star": float(t.d_ece_star.max()), "mean_d_nll_m": float(t.d_nll_m.mean()),
            "max_d_nll_m": float(t.d_nll_m.max()),
            "cells_star_worse": int((t.d_nll_star > 0).sum()), "cells_star_better": int((t.d_nll_star < 0).sum()),
            "recommended_map": "gated_temperature" if keep else "temperature",
            "gate_default_eps": eps_star if keep else CURRENT_EPS, "cells": t.to_dict("records")}


def posthoc_paired(long: pd.DataFrame, dev: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Post-hoc reading that decides nothing: is N1's margin distinguishable from zero?

    Per (cell, seed): d = NLL(gated_star) - NLL(temperature). Reports how many pairs differ, the sign split, an
    exact two-sided sign test on the differing pairs, and a seed-level bootstrap 95% CI of the cell-averaged
    mean d (resampling the 10 seeds, all cells together). Also the same mean on slice M's dev seeds at eps 0 and
    the pooled 20-seed mean.
    """
    from scipy.stats import binomtest

    w = long.pivot_table(index=["dataset", "model", "seed"], columns="map", values="nll")
    d = (w["gated_star"] - w["temperature"])
    nz = d[np.abs(d) > 1e-12]
    by_seed = d.groupby(level="seed").mean()
    rng = np.random.default_rng(seed)
    seeds = by_seed.to_numpy()
    boot = rng.choice(seeds, size=(n_boot, len(seeds)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    dev_row = dev_eps_table(dev, [0.0]).iloc[0]
    eval_mean = float(d.groupby(level=[0, 1]).mean().mean())
    return {"n_pairs": int(len(d)), "n_differ": int(len(nz)), "gated_better": int((nz < 0).sum()),
            "gated_worse": int((nz > 0).sum()),
            "sign_test_p": float(binomtest(int((nz < 0).sum()), int(len(nz))).pvalue) if len(nz) else 1.0,
            "mean_d_eval": eval_mean, "boot_ci95": [float(lo), float(hi)],
            "mean_d_dev_eps0": float(dev_row["mean_diff_vs_temperature"]),
            "mean_d_pooled_20_seeds": float((eval_mean + dev_row["mean_diff_vs_temperature"]) / 2)}
