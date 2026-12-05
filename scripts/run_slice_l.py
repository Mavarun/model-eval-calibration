#!/usr/bin/env python3
"""Slice L: multiclass temperature for MLPs, probability path vs logit path (seeds 50-59).

Writes results/slice_l_grid.csv and results/slice_l_decisions.json.
Rules: model_eval_calibration.multiclass_l.PREREGISTERED (committed before this run). ~2 min.
--posthoc: where the logit path loses NLL (decides nothing) -> results/slice_l_posthoc_clip.csv, ~2 min.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_eval_calibration import multiclass_l as L  # noqa: E402


def posthoc() -> int:
    ph = L.posthoc_clip()
    ph.to_csv(ROOT / "results" / "slice_l_posthoc_clip.csv", index=False, float_format="%.6f")
    print(ph.round(4).to_string(index=False))
    return 0


def main() -> int:
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    grid = L.run_grid()
    grid.to_csv(out / "slice_l_grid.csv", index=False, float_format="%.6f")
    dec = {**L.decide(grid), "preregistered": L.PREREGISTERED}
    (out / "slice_l_decisions.json").write_text(json.dumps(dec, indent=2) + "\n")
    cols = ["accuracy", "classwise_ece", "top_label_ece", "nll", "T", "share_underflow"]
    print(grid.groupby(["dataset", "model", "map"], sort=False)[cols].mean().round(4).to_string())
    print(json.dumps({k: dec[k] for k in ("H1", "H2", "temperature_for_mlps", "recommended_path")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
