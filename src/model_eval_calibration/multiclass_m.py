"""Slice M: temperature scaling behind a calibration-set gate (apply T only when cross-validation says it helps).

Slice L's weakness: its H1 bar counted cells, and half the cells had nothing to fix. Where a model is
already calibrated (fitted T near 1), temperature is a coin flip on test ECE (4/10 seeds) and can nudge
NLL up (digits/mlp_long +0.001). Slice L named the missing rule: one *conditioned on whether there is
miscalibration to fix*, e.g. on the calibration-set NLL gain. Slice M pre-registers that rule.

* **Gate** (:class:`GatedTemperature`): split the calibration rows into ``GATE_FOLDS`` = 5 stratified
  folds (seeded by the run seed). On each fold, fit temperature on the other four and score held-out
  NLL with and without it. Apply the full-calibration-set T iff the mean held-out NLL gain is greater
  than ``GATE_EPS`` = 0.002 nats; otherwise the map is the identity. Test rows are never seen.
* **Cells:** slice G's 6 (``logistic``, ``random_forest``, ``naive_bayes`` on ``digits`` and ``synth5``)
  plus slice L's 4 (``mlp_es``, ``mlp_long``) = 10 cells, slice G's 50/20/30 split.
* **Maps:** ``none``, ``temperature`` (shipped default), ``gated_temperature``.
* **Seeds:** evaluation 60-69, fresh (G 0-9, H 20-29, I 30-39, J/K 40-49, L 50-59). No dev run.

:data:`PREREGISTERED` is committed before any evaluation seed runs.
"""

from __future__ import annotations

EVAL_SEEDS = tuple(range(60, 70))
GATE_FOLDS = 5
GATE_EPS = 0.002
FIX_CELL_GAIN = 0.01  # a cell "has something to fix" if shipped temperature lowers mean test NLL vs none by more
KEEP_SHARE = 0.90
HARM_NLL = 0.001
ECE_SLACK = 0.002
MAPS = ("none", "temperature", "gated_temperature")
MODELS_G = ("logistic", "random_forest", "naive_bayes")
MODELS_L = ("mlp_es", "mlp_long")

PREREGISTERED = {
    "M1_no_harm": (
        "In none of the 10 cells does gated temperature raise mean test NLL vs 'none' by more than 0.001."
    ),
    "M2_keeps_the_fixes": (
        "In every cell where shipped temperature lowers mean test NLL vs 'none' by more than 0.01 (a cell with "
        "something to fix, read off the evaluation seeds), gated temperature keeps >= 90% of that NLL gain."
    ),
    "M3_ece": (
        "In none of the 10 cells is gated temperature's mean test classwise ECE more than 0.002 above shipped "
        "temperature's."
    ),
    "decision": (
        "RECOMMENDED_MULTICLASS_MAP switches from 'temperature' to 'gated_temperature' iff M1, M2 and M3 all pass. "
        "Otherwise gated temperature is an opt-in method of fit_multiclass_map and the default stays."
    ),
    "expectation": (
        "Written before any evaluation seed (no dev run): the gate opens on essentially every seed in the cells with "
        "a large fix (random forest and naive Bayes are badly calibrated in slice G, synth5/mlp_long T ~ 6, "
        "digits/mlp_es T ~ 0.55), so M2 passes; M1 passes because the gate closes where T ~ 1 and shipped "
        "temperature already never raised NLL by more than 0.001 in slice L. M3 is the risk: where the gate closes, "
        "the result is 'none', which lost classwise ECE to temperature on about half the seeds, though by little. "
        "Guess: all three pass and the default switches, with a small chance M3 fails in a calibrated cell."
    ),
    "reported_not_decided": (
        "Share of seeds on which the gate opens per cell, the mean CV gain, fitted T, accuracy, top-label ECE, Brier."
    ),
}


# ---------------------------------------------------------------------------
# The run (written after the protocol above was committed; nothing in it changes a frozen choice).

import warnings  # noqa: E402
from typing import Iterable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _fit_model(model: str, seed: int, x_tr, y_tr):
    from sklearn.exceptions import ConvergenceWarning

    from model_eval_calibration.multiclass_eval import make_model
    from model_eval_calibration.multiclass_l import make_mlp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = make_mlp(model, seed) if model in MODELS_L else make_model(model, seed)
        return m.fit(x_tr, y_tr)


def run_cell(dataset: str, model: str, seed: int) -> list[dict]:
    from model_eval_calibration.multiclass import (
        GatedTemperature, MulticlassTemperature, classwise_ece, multiclass_brier, multiclass_nll, top_label_ece,
    )
    from model_eval_calibration.multiclass_eval import _renorm, load, split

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
            f = GatedTemperature(folds=GATE_FOLDS, eps=GATE_EPS, seed=seed).fit(p_cal, y_cal)
            q = f.transform(p_te)
            extra.update(T=f.T_, gate_open=float(f.applied_), cv_gain=f.cv_gain_)
        out.append({"seed": seed, "dataset": dataset, "model": model, "map": name, "n_test": len(y_te),
                    "accuracy": float((q.argmax(axis=1) == y_te).mean()), "classwise_ece": classwise_ece(y_te, q),
                    "top_label_ece": top_label_ece(y_te, q), "brier": multiclass_brier(y_te, q),
                    "nll": multiclass_nll(y_te, q), **extra})
    return out


def run_grid(seeds: Iterable[int] = EVAL_SEEDS, datasets=("digits", "synth5"), models=MODELS_G + MODELS_L) -> pd.DataFrame:
    return pd.DataFrame([r for d in datasets for m in models for s in seeds for r in run_cell(d, m, s)])


def cell_table(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["dataset", "model", "map"], sort=False)[["nll", "classwise_ece", "accuracy"]].mean().unstack("map")
    rows = []
    for (d, m), r in g.iterrows():
        sub = long[(long.dataset == d) & (long.model == m) & (long["map"] == "gated_temperature")]
        gain_t = r[("nll", "none")] - r[("nll", "temperature")]
        gain_g = r[("nll", "none")] - r[("nll", "gated_temperature")]
        rows.append({"dataset": d, "model": m,
                     "nll_none": r[("nll", "none")], "nll_temperature": r[("nll", "temperature")],
                     "nll_gated": r[("nll", "gated_temperature")],
                     "ece_none": r[("classwise_ece", "none")], "ece_temperature": r[("classwise_ece", "temperature")],
                     "ece_gated": r[("classwise_ece", "gated_temperature")],
                     "gain_temperature": gain_t, "gain_gated": gain_g,
                     "fix_cell": bool(gain_t > FIX_CELL_GAIN),
                     "kept_share": gain_g / gain_t if gain_t > FIX_CELL_GAIN else np.nan,
                     "gate_open_share": float(sub.gate_open.mean()), "mean_cv_gain": float(sub.cv_gain.mean()),
                     "mean_T_temperature": float(long[(long.dataset == d) & (long.model == m)
                                                      & (long["map"] == "temperature")]["T"].mean())})
    return pd.DataFrame(rows)


def decide(long: pd.DataFrame) -> dict:
    """Apply :data:`PREREGISTERED`."""
    t = cell_table(long)
    m1 = bool(((t.nll_gated - t.nll_none) <= HARM_NLL).all())
    fix = t[t.fix_cell]
    m2 = bool(len(fix) > 0 and (fix.kept_share >= KEEP_SHARE).all())
    m3 = bool(((t.ece_gated - t.ece_temperature) <= ECE_SLACK).all())
    return {"M1": m1, "M2": m2, "M3": m3, "n_cells": int(len(t)), "n_fix_cells": int(len(fix)),
            "recommended_map": "gated_temperature" if (m1 and m2 and m3) else "temperature",
            "cells": t.to_dict("records")}


def posthoc_closed(long: pd.DataFrame) -> dict:
    """Post-hoc reading that decides nothing: what closing the gate cost or saved, seed by seed.

    On every (cell, seed) where the gate closed, the test NLL / classwise ECE difference temperature - none
    is what the gate avoided (positive: it avoided a harm) or gave up (negative). Also the rank correlation
    between the gate's CV gain and temperature's test NLL gain over all (cell, seed) pairs.
    """
    from scipy.stats import spearmanr

    w = long.pivot_table(index=["dataset", "model", "seed"], columns="map", values=["nll", "classwise_ece"])
    g = long[long["map"] == "gated_temperature"].set_index(["dataset", "model", "seed"])
    d_nll = w[("nll", "temperature")] - w[("nll", "none")]
    d_ece = w[("classwise_ece", "temperature")] - w[("classwise_ece", "none")]
    closed = g["gate_open"] == 0
    rows = []
    for (d, m), sub in d_nll[closed].groupby(level=[0, 1], sort=False):
        e = d_ece[closed].loc[(d, m)]
        rows.append({"dataset": d, "model": m, "n_closed": int(len(sub)),
                     "temp_worse_nll": int((sub > 0).sum()), "mean_nll_temp_minus_none": float(sub.mean()),
                     "max_nll_harm_avoided": float(sub.max()), "temp_worse_ece": int((e > 0).sum())})
    rho = spearmanr(g["cv_gain"], -d_nll.loc[g.index]).statistic
    c = d_nll[closed]
    return {"n_closed": int(closed.sum()), "temp_worse_nll_closed": int((c > 0).sum()),
            "mean_nll_given_up": float(-c.mean()), "max_nll_harm_avoided": float(c.max()),
            "spearman_cv_gain_vs_test_gain": float(rho), "cells": rows}
