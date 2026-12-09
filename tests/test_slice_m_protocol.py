"""Slice M's frozen protocol: fresh seeds, gate constants and the rules, fixed before seeds 60-69 ran."""

from model_eval_calibration import multiclass_m as M


def test_frozen_and_fresh():
    used = set(range(10)) | set(range(20, 60)) | {100, 101, 102}
    assert M.EVAL_SEEDS == tuple(range(60, 70)) and not used & set(M.EVAL_SEEDS)
    assert (M.GATE_FOLDS, M.GATE_EPS, M.FIX_CELL_GAIN, M.KEEP_SHARE, M.HARM_NLL, M.ECE_SLACK) == (5, 0.002, 0.01, 0.90, 0.001, 0.002)
    assert M.MAPS == ("none", "temperature", "gated_temperature")
    assert M.MODELS_G == ("logistic", "random_forest", "naive_bayes") and M.MODELS_L == ("mlp_es", "mlp_long")
    assert set(M.PREREGISTERED) == {"M1_no_harm", "M2_keeps_the_fixes", "M3_ece", "decision", "expectation",
                                    "reported_not_decided"}
