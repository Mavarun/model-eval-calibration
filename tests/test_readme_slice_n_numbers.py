"""Every slice-N number in the README comes from the committed results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice N (2026-12-16)"): README.index("## Slice M (2026-12-09)")]
FLAT = " ".join(SEC.split())
D = json.loads((ROOT / "results" / "slice_n_decisions.json").read_text())
DEV = json.loads((ROOT / "results" / "slice_n_dev_eps.json").read_text())
PH = json.loads((ROOT / "results" / "slice_n_posthoc_paired.json").read_text())
CELLS = {(c["dataset"], c["model"]): c for c in D["cells"]}


def test_overview_order_and_run_line():
    assert "14. **Slice N (this PR)**" in README and "13. **Slice M**:" in README
    assert README.index("## Slice N (2026-12-16)") < README.index("## Slice M (2026-12-09)")
    assert "python scripts/run_slice_n.py --dev" in README


def test_dev_and_table():
    t = {r["eps"]: r["mean_diff_vs_temperature"] for r in DEV["table"]}
    assert f"(eps 0: +{t[0.0]:.5f}; 0.002: +{t[0.002]:.5f})" in FLAT and DEV["eps_star"] == 0.0
    for c in D["cells"]:
        row = ("| {dataset} | {model} | {mean_T:.2f} | {open_star:.1f} / {open_m:.1f} | "
               "{nll_temperature:.4f} / {nll_gated_star:.4f} / {nll_gated_m:.4f} | {d_nll_star:+.4f} |").format(**c)
        assert row in SEC, row


def test_prose():
    assert D["N1"] and D["N2"] and D["N3"] and D["recommended_map"] == "gated_temperature"
    assert f"The mean head-to-head difference is {D['mean_d_nll_star']:.5f} nats" in FLAT
    worst = max(D["cells"], key=lambda c: c["d_nll_star"])
    assert f"the worst cell is {worst['dataset']}/{worst['model']} at +{worst['d_nll_star']:.4f}" in FLAT
    assert f"at most {D['max_d_ece_star']:.4f} above temperature" in FLAT
    assert f"(+{D['mean_d_nll_m']:.4f} mean, +{D['max_d_nll_m']:.4f} in digits/logistic)" in FLAT
    assert (f"differ on only {PH['n_differ']} of {PH['n_pairs']} (cell, seed) pairs: gated better on "
            f"{PH['gated_better']}, worse on {PH['gated_worse']} (exact sign test p = {PH['sign_test_p']:.2f})") in FLAT
    lo, hi = PH["boot_ci95"]
    assert f"[{lo:.5f}, +{hi:.5f}]" in FLAT
    assert f"+{PH['mean_d_dev_eps0']:.5f}, so over all 20 seeds it is +{PH['mean_d_pooled_20_seeds']:.5f}" in FLAT
