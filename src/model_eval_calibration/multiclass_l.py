"""Slice L: multiclass temperature scaling for neural nets, on probabilities or on logits.

Slices G-K calibrated logistic regression, a random forest and naive Bayes. The "next slices" list
named temperature scaling for neural nets, where it was first proposed, as untested in the
multiclass case. Two questions:

1. Does the shipped default (:data:`~model_eval_calibration.multiclass.RECOMMENDED_MULTICLASS_MAP`,
   temperature on probabilities) help an MLP, in both directions of miscalibration? An
   early-stopped, regularised net and a long-trained, barely regularised one are both tested.
2. Does it matter that the shipped map sees ``log p`` clipped at ``log(1e-12)`` rather than the
   logits? :class:`~model_eval_calibration.multiclass.LogitTemperature` on
   :func:`~model_eval_calibration.mlp.mlp_logits` is the same map wherever no class underflows the
   clip, so any difference comes from saturated rows.

* Datasets: slice G's ``digits`` and ``synth5`` with its 50/20/30 stratified split.
* Models: ``mlp_es`` = StandardScaler + MLP(64), alpha 1e-3, early stopping on 10% of the training
  rows; ``mlp_long`` = StandardScaler + MLP(128), alpha 1e-6, up to 2,000 epochs, no early stopping.
* Maps: ``none``, ``temperature`` (shipped, probabilities), ``logit_temperature``.
* Seeds: evaluation 50-59, fresh (G 0-9, H 20-29, I 30-39, J/K 40-49). Dev seeds 100-102 were run
  once to write the expectation.

:data:`PREREGISTERED` was committed before any evaluation seed ran.
"""

from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_eval_calibration.mlp import mlp_logits
from model_eval_calibration.multiclass import (
    LogitTemperature, MulticlassTemperature, classwise_ece, multiclass_brier, multiclass_nll, top_label_ece,
)
from model_eval_calibration.multiclass_eval import DATASETS, _cell_stats, _renorm, load, split

MODELS = ("mlp_es", "mlp_long")
MAPS = ("none", "temperature", "logit_temperature")
EVAL_SEEDS = tuple(range(50, 60))
DEV_SEEDS = (100, 101, 102)
UNDERFLOW = 1e-12
TIE = 1e-9  # NLL differences smaller than this are float noise, not wins

PREREGISTERED = {
    "H1_temperature_for_mlps": (
        "The shipped default (temperature on probabilities) is confirmed for MLPs iff, in >= 3 of the 4 "
        "(dataset, MLP) cells, it lowers test classwise ECE vs 'none' on >= 7 of 10 seeds (50-59), AND in no cell "
        "does it raise mean test NLL by more than 0.01. Otherwise the README marks temperature as not validated "
        "for neural nets."
    ),
    "H2_logit_path": (
        "LogitTemperature on mlp_logits becomes the recommended path for models that expose logits iff, in >= 2 of "
        "4 cells, it lowers test NLL vs probability-path temperature by more than 1e-9 (float noise is a tie) on "
        ">= 7 of 10 seeds, AND in no cell does it "
        "raise mean test classwise ECE by more than 0.002. Otherwise OFF (the probability path stays)."
    ),
    "expectation": (
        "Written before the run, from dev seeds 100-102: H1 passes (temperature wins ECE on 3/3 dev seeds in "
        "digits/mlp_es, synth5/mlp_es and synth5/mlp_long; digits/mlp_long is already calibrated, T ~ 1, and "
        "loses, with NLL +0.001 to +0.007). The early-stopped net is under-confident on digits (T ~ 0.5), not "
        "over-confident. H2 fails: the two paths agree to float precision except synth5/mlp_long, where about 19% "
        "of test rows have a class below 1e-12 and the logit path is slightly worse on NLL (+0.004)."
    ),
    "reported_not_decided": "Fitted T, accuracy, top-label ECE, Brier, and the share of test rows with an underflowing class.",
}


def make_mlp(name: str, seed: int):
    if name == "mlp_es":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True,
                                                             max_iter=500, random_state=seed))
    if name == "mlp_long":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-6, max_iter=2000,
                                                             random_state=seed))
    raise ValueError(name)


def run_cell(dataset: str, model: str, seed: int) -> list[dict]:
    x, y = load(dataset, seed)
    x_tr, y_tr, x_cal, y_cal, x_te, y_te = split(x, y, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = make_mlp(model, seed).fit(x_tr, y_tr)
    p_cal, p_te = _renorm(m.predict_proba(x_cal)), _renorm(m.predict_proba(x_te))
    z_cal, z_te = mlp_logits(m, x_cal), mlp_logits(m, x_te)
    underflow = float((p_te.min(axis=1) < UNDERFLOW).mean())
    out = []
    for name in MAPS:
        if name == "none":
            q, t = p_te, np.nan
        elif name == "temperature":
            f = MulticlassTemperature().fit(p_cal, y_cal)
            q, t = f.transform(p_te), f.T_
        else:
            f = LogitTemperature().fit(z_cal, y_cal)
            q, t = f.transform(z_te), f.T_
        out.append({"seed": seed, "dataset": dataset, "model": model, "map": name, "n_test": len(y_te),
                    "accuracy": float((q.argmax(axis=1) == y_te).mean()), "classwise_ece": classwise_ece(y_te, q),
                    "top_label_ece": top_label_ece(y_te, q), "brier": multiclass_brier(y_te, q),
                    "nll": multiclass_nll(y_te, q), "T": float(t), "share_underflow": underflow})
    return out


def run_grid(seeds: Iterable[int] = EVAL_SEEDS, datasets=DATASETS, models=MODELS) -> pd.DataFrame:
    return pd.DataFrame([r for d in datasets for m in models for s in seeds for r in run_cell(d, m, s)])


def decide(long: pd.DataFrame) -> dict:
    """Apply :data:`PREREGISTERED`."""
    t = _cell_stats(long, "none", "temperature")
    h1 = bool((t.ece_wins >= 7).sum() >= 3 and (t.nll_diff <= 0.01).all())
    rows = []
    for (d, m), sub in long.groupby(["dataset", "model"], sort=False):
        w = sub.pivot(index="seed", columns="map")
        rows.append({"dataset": d, "model": m,
                     "nll_wins": int((w["nll"]["logit_temperature"] < w["nll"]["temperature"] - TIE).sum()),
                     "nll_diff": float((w["nll"]["logit_temperature"] - w["nll"]["temperature"]).mean()),
                     "ece_diff": float((w["classwise_ece"]["logit_temperature"] - w["classwise_ece"]["temperature"]).mean()),
                     "n_seeds": int(len(w))})
    lg = pd.DataFrame(rows)
    h2 = bool((lg.nll_wins >= 7).sum() >= 2 and (lg.ece_diff <= 0.002).all())
    return {"H1": h1, "H2": h2, "temperature_for_mlps": "validated" if h1 else "not validated",
            "recommended_path": "logits" if h2 else "probabilities",
            "temperature_vs_none": t.to_dict("records"), "logit_vs_probability": lg.to_dict("records")}


def posthoc_clip(seeds: Iterable[int] = EVAL_SEEDS, dataset: str = "synth5", model: str = "mlp_long") -> pd.DataFrame:
    """Post-hoc reading that decides nothing: where the logit path loses NLL to the probability path.

    The two paths differ only through the 1e-12 clip on ``log p``. Test rows are split by whether the
    base model's probability for the *true* class underflows the clip (a confidently wrong row). The
    clip caps those rows' log-loss before scaling, so the probability path both pays less on them and
    fits a slightly lower T. Reports, per seed, the share of such rows and the mean per-row NLL
    difference (logit - probability) on them and on the rest.
    """
    rows = []
    for s in seeds:
        x, y = load(dataset, s)
        x_tr, y_tr, x_cal, y_cal, x_te, y_te = split(x, y, s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = make_mlp(model, s).fit(x_tr, y_tr)
        p_cal, p_te = _renorm(m.predict_proba(x_cal)), _renorm(m.predict_proba(x_te))
        pt = MulticlassTemperature().fit(p_cal, y_cal)
        lt = LogitTemperature().fit(mlp_logits(m, x_cal), y_cal)
        idx = np.arange(y_te.size)
        q_p = np.clip(pt.transform(p_te)[idx, y_te], 1e-12, 1.0)
        q_l = np.clip(lt.transform(mlp_logits(m, x_te))[idx, y_te], 1e-12, 1.0)
        d = np.log(q_p) - np.log(q_l)  # per-row NLL(logit) - NLL(probability)
        wrong = p_te[idx, y_te] < UNDERFLOW
        rows.append({"seed": s, "T_prob": pt.T_, "T_logit": lt.T_, "share_true_underflow": float(wrong.mean()),
                     "nll_diff_underflow_rows": float(d[wrong].mean()) if wrong.any() else np.nan,
                     "nll_diff_other_rows": float(d[~wrong].mean()),
                     "nll_diff_total": float(d.mean()),
                     "share_of_diff_from_underflow_rows": float(d[wrong].sum() / d.sum()) if d.sum() != 0 else np.nan})
    return pd.DataFrame(rows)
