"""Slice N's frozen protocol: fresh seeds, the eps grid and the head-to-head rules, fixed before seeds 70-79 ran."""

from model_eval_calibration import multiclass_m as M
from model_eval_calibration import multiclass_n as N


def test_frozen_and_fresh():
    used = set(range(10)) | set(range(20, 70)) | {100, 101, 102}
    assert N.EVAL_SEEDS == tuple(range(70, 80)) and not used & set(N.EVAL_SEEDS)
    assert set(M.EVAL_SEEDS) <= used
    assert N.EPS_GRID == (0.0, 0.0005, 0.001, 0.002) and N.CURRENT_EPS == M.GATE_EPS
    assert (N.GATE_FOLDS, N.CELL_SLACK_NLL, N.ECE_SLACK) == (M.GATE_FOLDS, 0.001, 0.002)
    assert N.MAPS == ("none", "temperature", "gated_star", "gated_m")
    assert N.DEV_GRID == "results/slice_m_grid.csv"
    assert set(N.PREREGISTERED) == {"eps_choice", "N1_head_to_head", "N2_no_cell_worse", "N3_ece", "decision",
                                    "expectation", "reported_not_decided"}
    assert "reverts to 'temperature'" in N.PREREGISTERED["decision"]
