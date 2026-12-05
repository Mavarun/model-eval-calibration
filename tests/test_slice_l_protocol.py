"""Slice L's frozen protocol and decision rules, fixed before evaluation seeds 50-59 ran."""

import pandas as pd

from model_eval_calibration import multiclass_l as L


def test_frozen_and_fresh():
    assert L.EVAL_SEEDS == tuple(range(50, 60)) and not set(L.EVAL_SEEDS) & set(L.DEV_SEEDS)
    used = set(range(10)) | set(range(20, 50))
    assert not used & set(L.EVAL_SEEDS)
    assert L.MODELS == ("mlp_es", "mlp_long") and L.MAPS == ("none", "temperature", "logit_temperature")
    assert set(L.PREREGISTERED) == {"H1_temperature_for_mlps", "H2_logit_path", "expectation", "reported_not_decided"}
    assert L.TIE == 1e-9 and L.UNDERFLOW == 1e-12


def _long(cells):
    """cells: {(dataset, model): [(ece_none, ece_t, ece_l, nll_none, nll_t, nll_l), ...]}"""
    rows = []
    for (d, m), seeds in cells.items():
        for s, (en, et, el, nn, nt, nl) in enumerate(seeds):
            for name, e, n in (("none", en, nn), ("temperature", et, nt), ("logit_temperature", el, nl)):
                rows.append({"seed": s, "dataset": d, "model": m, "map": name, "classwise_ece": e, "nll": n,
                             "accuracy": 0.9})
    return pd.DataFrame(rows)


CELLS = [("digits", "mlp_es"), ("digits", "mlp_long"), ("synth5", "mlp_es"), ("synth5", "mlp_long")]


def test_h1_passes_and_fails():
    good = [(0.03, 0.01, 0.01, 0.5, 0.4, 0.4)] * 10
    flat = [(0.01, 0.011, 0.011, 0.1, 0.105, 0.105)] * 10
    r = L.decide(_long({CELLS[0]: good, CELLS[1]: flat, CELLS[2]: good, CELLS[3]: good}))
    assert r["H1"] and r["temperature_for_mlps"] == "validated"
    assert not L.decide(_long({CELLS[0]: good, CELLS[1]: flat, CELLS[2]: flat, CELLS[3]: good}))["H1"]
    bad_nll = [(0.01, 0.011, 0.011, 0.1, 0.12, 0.12)] * 10
    assert not L.decide(_long({CELLS[0]: good, CELLS[1]: bad_nll, CELLS[2]: good, CELLS[3]: good}))["H1"]


def test_h2_counts_float_noise_as_a_tie():
    same = [(0.03, 0.01, 0.01, 0.5, 0.4, 0.4 - 1e-15)] * 10
    r = L.decide(_long({c: same for c in CELLS}))
    assert not r["H2"] and all(x["nll_wins"] == 0 for x in r["logit_vs_probability"])
    better = [(0.03, 0.01, 0.01, 0.5, 0.4, 0.39)] * 10
    r = L.decide(_long({CELLS[0]: better, CELLS[1]: better, CELLS[2]: same, CELLS[3]: same}))
    assert r["H2"] and r["recommended_path"] == "logits"
    worse_ece = [(0.03, 0.01, 0.013, 0.5, 0.4, 0.39)] * 10
    assert not L.decide(_long({CELLS[0]: better, CELLS[1]: better, CELLS[2]: worse_ece, CELLS[3]: same}))["H2"]


def test_one_dev_cell_runs():
    rows = L.run_cell("digits", "mlp_es", 100)
    by = {r["map"]: r for r in rows}
    assert set(by) == set(L.MAPS) and by["temperature"]["T"] < 1.0  # dev: the early-stopped net is under-confident
    assert abs(by["temperature"]["nll"] - by["logit_temperature"]["nll"]) < 1e-6
    assert by["temperature"]["classwise_ece"] < by["none"]["classwise_ece"]
