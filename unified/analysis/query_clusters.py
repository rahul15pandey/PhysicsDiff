"""Cluster labels of the benchmark query windows, for cluster-level inference (utils/stats.py).

Windows of one asset or period are correlated, so intervals and paired tests resample clusters:

  C-MAPSS              engine (test unit)
  synthetic fleet      plate (test unit)
  battery              contiguous blocks of 20 cycles (the window length) within the test cell;
                       with one test cell per fold this is descriptive only
  wind farm            calendar day (UTC), all turbines together, since the turbines share the
                       weather; "sensitivity": calendar week

Writes benchmark*/clusters.json next to queries.json: {"primary": [...], "sensitivity": [...],
"definition": ...}. Labels are prefixed with the experiment so that pooled folds stay distinct.

Usage: python analysis/query_clusters.py [--experiments FD001,Wind]
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.experiments import ALL_EXPERIMENTS, get_config, load_bundle  # noqa: E402
from pipeline import load_json, save_json  # noqa: E402

STEPS_PER_DAY = 24 * 6  # wind windows end on 10-minute steps
BATTERY_BLOCK = 20


def labels(cfg, q, ends):
    name, ds = cfg["name"], cfg["dataset"]
    unit = np.asarray(q["unit"])
    if ds in ("cmapss", "paris"):
        what = "engine" if ds == "cmapss" else "plate"
        prim = [f"{name}:{u}" for u in unit]
        return prim, prim, f"{what} (test unit)"
    if ds == "battery":
        prim = [f"{name}:{u}:{int(e) // BATTERY_BLOCK}" for u, e in zip(unit, ends)]
        return prim, prim, f"blocks of {BATTERY_BLOCK} cycles within the test cell"
    if ds == "wind":
        day = [f"{name}:d{int(e) // STEPS_PER_DAY}" for e in ends]
        week = [f"{name}:w{int(e) // (7 * STEPS_PER_DAY)}" for e in ends]
        return day, week, "calendar day, all turbines (sensitivity: calendar week)"
    raise ValueError(ds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiments", default=None)
    args = p.parse_args()
    names = args.experiments.split(",") if args.experiments else ALL_EXPERIMENTS
    bundles = {}
    for name in names:
        cfg = get_config(name)
        for qpath in sorted(glob.glob(os.path.join(cfg["out_dir"], "benchmark*", "queries.json"))):
            q = load_json(qpath)
            ends = q.get("end")
            if ends is None:  # queries saved before "end" was stored
                key = cfg["models_from"]
                if key not in bundles:
                    bundles[key] = load_bundle(cfg)
                ends = bundles[key].test.end[np.asarray(q["index"])]
            prim, sens, definition = labels(cfg, q, ends)
            out = {"primary": prim, "sensitivity": sens, "definition": definition,
                   "n_windows": len(prim), "n_clusters": len(set(prim)), "n_clusters_sensitivity": len(set(sens))}
            save_json(out, os.path.join(os.path.dirname(qpath), "clusters.json"))
            print(f"{name} {os.path.basename(os.path.dirname(qpath))}: {len(prim)} windows, "
                  f"{out['n_clusters']} clusters ({definition}); sensitivity {out['n_clusters_sensitivity']}")


if __name__ == "__main__":
    main()
