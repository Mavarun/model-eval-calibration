#!/usr/bin/env python3
"""Slice M: temperature behind a calibration-set gate, 10 cells, seeds 60-69.

Writes results/slice_m_grid.csv and results/slice_m_decisions.json.
Rules: model_eval_calibration.multiclass_m.PREREGISTERED (committed before this run). ~3 min.
--posthoc: what closing the gate cost or saved (decides nothing) -> results/slice_m_posthoc_closed.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_eval_calibration import multiclass_m as M  # noqa: E402


def posthoc() -> int:
    grid = __import__("pandas").read_csv(ROOT / "results" / "slice_m_grid.csv")
    ph = M.posthoc_closed(grid)
    (ROOT / "results" / "slice_m_posthoc_closed.json").write_text(json.dumps(ph, indent=2) + "\n")
    print(json.dumps({k: v for k, v in ph.items() if k != "cells"}))
    return 0


def main() -> int:
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    grid = M.run_grid()
    grid.to_csv(out / "slice_m_grid.csv", index=False, float_format="%.6f")
    dec = {**M.decide(grid), "preregistered": M.PREREGISTERED}
    (out / "slice_m_decisions.json").write_text(json.dumps(dec, indent=2) + "\n")
    t = M.cell_table(grid)
    print(t.round(4).to_string(index=False))
    print(json.dumps({k: dec[k] for k in ("M1", "M2", "M3", "n_fix_cells", "recommended_map")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
