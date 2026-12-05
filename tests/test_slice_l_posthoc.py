"""Slice L post-hoc (decides nothing): the logit path's NLL loss comes from confidently wrong rows the clip caps."""

from pathlib import Path

import pandas as pd

from model_eval_calibration import multiclass_l as L

PH = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "slice_l_posthoc_clip.csv")


def test_reading():
    assert list(PH.seed) == list(L.EVAL_SEEDS)
    assert (PH.share_true_underflow < 0.02).all() and PH.share_true_underflow.mean() < 0.01
    # on every seed the whole difference (or more) sits in those rows; elsewhere the logit path is level or better
    assert (PH.share_of_diff_from_underflow_rows > 0.95).all()
    assert PH.nll_diff_other_rows.mean() < 0 and (PH.nll_diff_underflow_rows > 0.5).all()
    assert (PH.T_logit > PH.T_prob).all()


def test_one_seed_reproduces():
    got = L.posthoc_clip(seeds=(52,)).iloc[0]
    ref = PH[PH.seed == 52].iloc[0]
    for k in ("T_prob", "T_logit", "share_true_underflow", "nll_diff_total"):
        assert abs(got[k] - ref[k]) < 1e-5, k
