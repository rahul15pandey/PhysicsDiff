"""Summary of the grid extension (extend_grids.py) for the paper and the supplement.

Validation: per method, how many selections (experiment x extension) changed, how
many still lie at an end of the extended grid, and the change of the critic-robust
VP rate of the selected setting. Test: per method and main block, the robust VP
rate before (results_v2/robust_vp_before_extension.json) and after the extension.

Usage: python analysis/extension_summary.py
Writes results_v2/extension_summary.json.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.experiments import ALL_EXPERIMENTS, RESULTS_ROOT, get_config  # noqa: E402
from pipeline import MAIN_METHODS, load_json, save_json  # noqa: E402

TUNED = [m for m in MAIN_METHODS if m != "NUN (retrieval)"]


def row_of(entry, params):
    for r in entry["rows"] + entry.get("rows_superseded", []):
        if r["params"] == params:
            return r
    raise KeyError(params)


def main():
    validation = {m: {"settings": 0, "changed": 0, "at_end": 0, "gain": [], "rows_added": 0, "cases": []}
                  for m in TUNED}
    for name in ALL_EXPERIMENTS:
        report = load_json(os.path.join(get_config(name)["out_dir"], "tuning_report.json"))
        for delta, target in report["targets"].items():
            for m, entry in target["methods"].items():
                if m not in validation or "selected_grid" not in entry:
                    continue
                v = validation[m]
                before, after = entry["selected_grid"], entry["selected"]
                gain = row_of(entry, after)["robust_vp_critic"] - row_of(entry, before)["robust_vp_critic"]
                v["settings"] += 1
                v["changed"] += before != after
                v["at_end"] += bool(entry.get("at_end_after_extension"))
                v["gain"].append(gain)
                v["rows_added"] += sum(1 for r in entry["rows"] if r.get("extension") or r.get("retuned"))
                v["cases"].append({"experiment": name, "delta": float(delta), "before": before, "after": after,
                                   "validation_gain": gain, "at_end": entry.get("at_end_after_extension", [])})
    for m, v in validation.items():
        g = np.asarray(v.pop("gain")) if v["gain"] else np.zeros(1)
        v.update(mean_gain=float(g.mean()), max_gain=float(g.max()))

    test = {}
    before_path = os.path.join(RESULTS_ROOT, "robust_vp_before_extension.json")
    if os.path.exists(before_path):
        old = load_json(before_path)["robust_vp"]
        new = load_json(os.path.join(RESULTS_ROOT, "aggregate.json"))["blocks"]
        for key in new:
            for m in TUNED:
                a, b = old.get(key, {}).get(m), new[key]["methods"].get(m)
                if a is not None and b:
                    test.setdefault(m, {})[key] = {"before": a, "after": b["robust_vp"]["mean"]}
    for m, blocks in test.items():
        main_blocks = [v for k, v in blocks.items() if "@" not in k]
        if main_blocks:
            validation[m]["test_mean_change_main"] = float(np.mean([v["after"] - v["before"] for v in main_blocks]))
    save_json({"validation": validation, "test_robust_vp": test}, os.path.join(RESULTS_ROOT, "extension_summary.json"))
    for m, v in validation.items():
        print(f"{m:12s} changed {v['changed']}/{v['settings']}, still at an end {v['at_end']}, "
              f"validation gain mean {v['mean_gain']:+.3f} max {v['max_gain']:+.3f}, rows added {v['rows_added']}, "
              f"test change (main blocks) {v.get('test_mean_change_main', float('nan')):+.3f}")


if __name__ == "__main__":
    main()
