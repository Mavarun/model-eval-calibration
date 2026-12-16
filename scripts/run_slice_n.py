#!/usr/bin/env python3
"""Slice N: gated vs plain temperature head to head.

--dev: choose eps* on slice M's committed grid (seeds 60-69) -> results/slice_n_dev_eps.json.
--posthoc: paired reading of N1's margin (decides nothing) -> results/slice_n_posthoc_paired.json.
(default): seeds 70-79 -> results/slice_n_grid.csv, results/slice_n_decisions.json (needs the dev file).
Rules: model_eval_calibration.multiclass_n.PREREGISTERED (committed before either step).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_eval_calibration import multiclass_n as N  # noqa: E402

OUT = ROOT / "results"


def dev() -> int:
    t = N.dev_eps_table(pd.read_csv(ROOT / N.DEV_GRID))
    eps = N.choose_eps(t)
    (OUT / "slice_n_dev_eps.json").write_text(json.dumps({"eps_star": eps, "table": t.to_dict("records")}, indent=2) + "\n")
    print(t.to_string(index=False))
    print("eps* =", eps)
    return 0


def posthoc() -> int:
    ph = N.posthoc_paired(pd.read_csv(OUT / "slice_n_grid.csv"), pd.read_csv(ROOT / N.DEV_GRID))
    (OUT / "slice_n_posthoc_paired.json").write_text(json.dumps(ph, indent=2) + "\n")
    print(json.dumps(ph))
    return 0


def main() -> int:
    if "--dev" in sys.argv[1:]:
        return dev()
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    eps = json.loads((OUT / "slice_n_dev_eps.json").read_text())["eps_star"]
    grid = N.run_grid(eps)
    grid.to_csv(OUT / "slice_n_grid.csv", index=False, float_format="%.6f")
    dec = {**N.decide(grid, eps), "preregistered": N.PREREGISTERED}
    (OUT / "slice_n_decisions.json").write_text(json.dumps(dec, indent=2) + "\n")
    print(N.cell_table(grid).round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in dec.items() if k not in ("cells", "preregistered")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
