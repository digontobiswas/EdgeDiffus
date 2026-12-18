"""Read the nuPlan simulator's aggregated metrics and print the closed-loop score.

    python scripts/summarize_nuplan.py $NUPLAN_EXP_ROOT/exp/edgediffus/<split>/<run>/...

Accepts an experiment folder (searched recursively for aggregator_metric/*.parquet)
and writes closed_loop_summary.json next to it. The 'final_score' row of the
aggregator is the CLS (non-reactive or reactive, depending on the challenge run).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "**", "aggregator_metric", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"no aggregator_metric/*.parquet under {root}")
    results = {}
    for f in files:
        df = pd.read_parquet(f)
        row = df[df["scenario"] == "final_score"] if "scenario" in df.columns else df.tail(1)
        if row.empty:
            continue
        row = row.iloc[0]
        numeric = {k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and pd.notna(v)}
        results[os.path.relpath(f, root)] = numeric
        print(f"\n{f}")
        for key in ("score", "no_ego_at_fault_collisions", "drivable_area_compliance",
                    "time_to_collision_within_bound", "ego_progress", "speed_limit_compliance",
                    "ego_is_comfortable", "driving_direction_compliance", "ego_is_making_progress", "num_scenarios"):
            if key in numeric:
                print(f"  {key:34s} {numeric[key]:.4f}")
    out = os.path.join(root, "closed_loop_summary.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
