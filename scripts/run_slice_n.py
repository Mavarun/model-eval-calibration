#!/usr/bin/env python3
"""Slice N: gated vs plain temperature head to head.

--dev: choose eps* on slice M's committed grid (seeds 60-69) -> results/slice_n_dev_eps.json.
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


def main() -> int:
    if "--dev" in sys.argv[1:]:
        return dev()
    raise SystemExit("evaluation step not written yet")


if __name__ == "__main__":
    raise SystemExit(main())
