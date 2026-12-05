"""Every slice-L number in the README comes from the committed results."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice L (2026-12-05)"): README.index("## Slice K (2026-11-24)")]
D = json.loads((ROOT / "results" / "slice_l_decisions.json").read_text())
G = pd.read_csv(ROOT / "results" / "slice_l_grid.csv")
PH = pd.read_csv(ROOT / "results" / "slice_l_posthoc_clip.csv")
FLAT = " ".join(SEC.split())  # prose checks ignore line wrapping


def _signed(x):
    return "0.000" if abs(x) < 5e-4 else f"{x:+.3f}"


def test_overview_order_and_run_line():
    assert "12. **Slice L (this PR)**" in README and "11. **Slice K**:" in README
    assert README.index("## Slice L (2026-12-05)") < README.index("## Slice K (2026-11-24)")
    assert "python scripts/run_slice_l.py" in README


def test_table():
    m = G.groupby(["dataset", "model", "map"], sort=False).mean(numeric_only=True)
    lv = {(r["dataset"], r["model"]): r for r in D["logit_vs_probability"]}
    for r in D["temperature_vs_none"]:
        k = (r["dataset"], r["model"])
        n, t = m.loc[(*k, "none")], m.loc[(*k, "temperature")]
        row = (f"| {k[0]} | {k[1]} | {n.accuracy:.3f} | {t['T']:.2f} | {n.classwise_ece:.4f} / {t.classwise_ece:.4f} | "
               f"{r['ece_wins']}/10 | {n.nll:.3f} / {t.nll:.3f} | {_signed(lv[k]['nll_diff'])} ({lv[k]['nll_wins']}/10) | "
               f"{n.share_underflow:.3f} |")
        assert row in SEC, row


def test_prose():
    t = {(r["dataset"], r["model"]): r for r in D["temperature_vs_none"]}
    assert not D["H1"] and not D["H2"]
    cells = sum(r["ece_wins"] >= 7 for r in t.values())
    assert f"**H1 fails ({cells} of 4 cells against a bar of 3).**" in FLAT
    assert f"never raises NLL by more than {max(r['nll_diff'] for r in t.values()):.3f}" in FLAT
    lg = [r for r in D["logit_vs_probability"] if r["dataset"] == "synth5" and r["model"] == "mlp_long"][0]
    assert f"(NLL +{lg['nll_diff']:.3f}, {lg['nll_wins']}/10 wins)" in FLAT


def test_posthoc_prose():
    assert f"comes from {PH.share_true_underflow.mean():.1%} of test rows" in FLAT
    assert f"They cost +{PH.nll_diff_underflow_rows.mean():.2f} nats each" in FLAT
    assert f"the logit path is {-PH.nll_diff_other_rows.mean():.4f} better" in FLAT
    assert f"({PH.T_prob.mean():.2f} vs {PH.T_logit.mean():.2f}, lower on all 10 seeds)" in FLAT
    assert (PH.T_prob < PH.T_logit).all()
