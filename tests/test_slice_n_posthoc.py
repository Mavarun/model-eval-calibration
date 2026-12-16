"""Slice N post-hoc (decides nothing): N1's margin is not distinguishable from zero."""

import json
from pathlib import Path

import pandas as pd

from model_eval_calibration import multiclass_n as N

ROOT = Path(__file__).resolve().parents[1]


def test_posthoc_reproduces_and_reads_as_noise():
    ph = N.posthoc_paired(pd.read_csv(ROOT / "results" / "slice_n_grid.csv"), pd.read_csv(ROOT / N.DEV_GRID))
    rec = json.loads((ROOT / "results" / "slice_n_posthoc_paired.json").read_text())
    assert ph == rec
    assert (ph["n_pairs"], ph["n_differ"], ph["gated_better"], ph["gated_worse"]) == (100, 19, 12, 7)
    assert ph["sign_test_p"] > 0.3
    lo, hi = ph["boot_ci95"]
    assert lo < 0 < hi and lo < ph["mean_d_eval"] < hi
    # on the dev seeds the same gate was worse than temperature, so over all 20 seeds it is slightly worse
    assert ph["mean_d_dev_eps0"] > 0 and ph["mean_d_pooled_20_seeds"] > 0
