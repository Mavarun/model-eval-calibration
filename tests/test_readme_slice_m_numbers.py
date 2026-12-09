"""Every slice-M number in the README comes from the committed results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice M (2026-12-09)"): README.index("## Slice L (2026-12-05)")]
FLAT = " ".join(SEC.split())
D = json.loads((ROOT / "results" / "slice_m_decisions.json").read_text())
PH = json.loads((ROOT / "results" / "slice_m_posthoc_closed.json").read_text())
CELLS = {(c["dataset"], c["model"]): c for c in D["cells"]}


def test_overview_order_and_run_line():
    assert "13. **Slice M (this PR)**" in README and "12. **Slice L**:" in README
    assert README.index("## Slice M (2026-12-09)") < README.index("## Slice L (2026-12-05)")
    assert "python scripts/run_slice_m.py" in README


def test_table():
    for c in D["cells"]:
        row = ("| {dataset} | {model} | {mean_T_temperature:.2f} | {gate_open_share:.1f} | {mean_cv_gain:+.4f} | "
               "{nll_none:.4f} / {nll_temperature:.4f} / {nll_gated:.4f} | "
               "{ece_none:.4f} / {ece_temperature:.4f} / {ece_gated:.4f} |").format(**c)
        assert row in SEC, row


def test_prose():
    assert D["M1"] and D["M2"] and D["M3"] and D["recommended_map"] == "gated_temperature"
    assert "M1, M2 and M3 pass, so the default switches to `gated_temperature`" in FLAT
    assert f"all {D['n_fix_cells']} cells with something to fix" in FLAT
    d = {k: c["nll_gated"] - c["nll_temperature"] for k, c in CELLS.items()}
    assert f"digits/logistic +{d[('digits', 'logistic')]:.4f}" in FLAT
    assert f"synth5/logistic, by {-d[('synth5', 'logistic')]:.5f}" in FLAT
    ece = max(abs(c["ece_gated"] - c["ece_temperature"]) for c in CELLS.values())
    assert f"within {ece:.4f} of plain temperature everywhere" in FLAT


def test_posthoc():
    assert f"closed on {PH['n_closed']} (cell, seed) pairs" in FLAT
    assert f"only {PH['temp_worse_nll_closed']} (largest harm avoided {PH['max_nll_harm_avoided']:.4f} nats)" in FLAT
    assert f"gave up {PH['mean_nll_given_up']:.4f} nats per closed seed" in FLAT
    assert f"(Spearman {PH['spearman_cv_gain_vs_test_gain']:.2f})" in FLAT
