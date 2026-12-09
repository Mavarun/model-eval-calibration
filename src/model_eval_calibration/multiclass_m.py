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
