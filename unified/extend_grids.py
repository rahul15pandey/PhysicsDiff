"""Extend tuning grids whose selected value lies at an end of the grid (validation windows only).

The grids of tune_methods.py are small, and many selected weights lay at an end
of their grid. For every method, experiment and extension, each tuned weight
whose selected value lies at an end of its grid is moved one step further along
a fixed progression (EXTEND), crossed with all margins and with the other
weights at their selected values. The selection rule of tune_methods.py is then
applied to every setting evaluated so far, and the search continues while the
selected value lies at the new end, up to the last value listed in EXTEND.
The margin is not extended: it is bounded by design (mu <= 1, so no method aims
at more than twice the requested extension), as is the edit strength (rho < 1;
rho = 1 is the unanchored ablation).

The constrained optimizers inherit settings of their unconstrained counterparts
(tune_methods.INHERITED): Registry-CF the initial target weight of Wachter-CF,
PhysVAE-CF the latent settings of VAE-CF. Where the extension changes these,
the constrained optimizer is re-tuned on its grid with the new settings (the
earlier rows are kept as "rows_superseded") before its own weight is extended.

Rows added here carry "extension": true. transfer_params.py ignores them, so
the transferred settings still come from the grid shared by all experiments.
The selection before the extension is kept as "selected_grid".

Usage: python extend_grids.py --experiment FD001 [--methods Wachter-CF,Registry-CF] [--check]
"""

import argparse
import warnings

import numpy as np
import torch

from configs.experiments import ALL_EXPERIMENTS, get_config, load_bundle
from pipeline import Artifacts, actionable_queries, build_method, device, load_json, methods_for, params_path, save_json
from tune_methods import INHERITED, MARGINS, choose, evaluate

# (values below the grid, values above the grid), in the order they are tried
EXTEND = {
    ("PhysDiffCF", "rho"): ((0.05, 0.02), (0.85,)),
    ("PhysDiffCF", "lam_rul"): ((0.01, 0.003, 0.001), (0.3, 1.0, 3.0)),
    ("PhysDiffCF", "lam_phys"): ((0.01, 0.003, 0.001), (0.3, 1.0, 3.0)),
    ("Target-only (tuned)", "rho"): ((0.05, 0.02), (0.85,)),
    ("Target-only (tuned)", "lam_rul"): ((0.01, 0.003, 0.001), (0.3, 1.0, 3.0)),
    ("Wachter-CF", "lam0"): ((0.01, 0.001), (10.0, 100.0, 1000.0, 10000.0)),
    ("DiCE", "lam_prox"): ((0.02, 0.004), (2.5, 12.5, 62.5)),
    ("Registry-CF", "lam_phys"): ((0.01, 0.001), (100.0, 1000.0, 10000.0)),
    ("VAE-CF", "lam_latent"): ((0.01, 0.001, 0.0001), (10.0, 100.0, 1000.0)),
    ("VAE-CF", "latent_temp"): ((0.25, 0.125), (2.0, 4.0)),
    ("PhysVAE-CF", "lam_phys"): ((0.1, 0.01), (1000.0, 10000.0, 100000.0)),
}
# counterparts before the methods that inherit from them
ORDER = ["PhysDiffCF", "Target-only (tuned)", "Wachter-CF", "Registry-CF", "DiCE", "VAE-CF", "PhysVAE-CF"]
DEFAULTS = {"lam0": 1.0}  # settings absent from a row take the method's default


def key(params):
    return tuple(sorted(params.items()))


def show(delta, name, params, res, tag):
    print(f"  delta={delta:g} {name:11s} {params} -> rVP(h) {res['robust_vp_critic']:.3f} valid {res['valid']:.3f} "
          f"h-valid {res['critic_valid']:.3f} env {res['in_envelope']:.3f} prox {res['proximity']:.3f} "
          f"({res['seconds']:.1f}s) [{tag}]", flush=True)


def retune_inherited(name, art, x, delta, K, entry, base_params):
    """Re-tune a constrained optimizer if the settings it inherits changed in the extension."""
    grid = INHERITED[name][1](base_params)
    inherited = {k: v for k, v in grid[0].items() if k not in ("lam_phys", "margin_frac")}
    same = lambda r: all(r["params"].get(k, DEFAULTS.get(k)) == v for k, v in inherited.items())
    stale = [r for r in entry["rows"] if not same(r)]
    if not stale:
        return
    entry.setdefault("selected_grid", entry["selected"])
    entry.setdefault("rows_superseded", []).extend(stale)
    entry["rows"] = [r for r in entry["rows"] if same(r)]
    seen = {key(r["params"]) for r in entry["rows"]}
    for p in grid:
        if key(p) in seen:
            continue
        res = evaluate(build_method(name, art, p), art, x, delta, K, seed=0)
        entry["rows"].append({"params": p, **res, "retuned": True})
        show(delta, name, p, res, f"re-tuned: inherits {inherited}")


def extend(name, art, x, delta, K, budget, entry):
    rows = entry["rows"]
    seen = {key(r["params"]) for r in rows}
    tuned = [k for (m, k) in EXTEND if m == name]
    values = {k: sorted({r["params"][k] for r in rows}) for k in tuned}
    used = {(k, d): sum(v in values[k] for v in EXTEND[(name, k)][d]) for k in tuned for d in (0, 1)}
    while True:
        sel = choose(rows, budget)["params"]
        proposals = []
        for k in tuned:
            ends = (values[k][0], values[k][-1])
            for d in (0, 1):  # 0: below the grid, 1: above it
                steps = EXTEND[(name, k)][d]
                if len(values[k]) > 1 and sel[k] == ends[d] and used[(k, d)] < len(steps):
                    new = steps[used[(k, d)]]
                    used[(k, d)] += 1
                    values[k] = sorted(values[k] + [new])
                    proposals += [{**sel, k: new, "margin_frac": m} for m in MARGINS]
        proposals = [p for p in proposals if key(p) not in seen]
        if not proposals:
            break
        for p in proposals:
            res = evaluate(build_method(name, art, p), art, x, delta, K, seed=0)
            rows.append({"params": p, **res, "extension": True})
            seen.add(key(p))
            show(delta, name, p, res, "extension")
    best = choose(rows, budget)
    entry.setdefault("selected_grid", entry["selected"])
    entry["selected"] = best["params"]
    entry["within_budget"] = best["proximity"] <= budget
    entry["at_end_after_extension"] = [k for k in tuned if len(values[k]) > 1
                                       and best["params"][k] in (values[k][0], values[k][-1])]
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=ALL_EXPERIMENTS)
    parser.add_argument("--methods", default=None, help="comma-separated subset of methods")
    parser.add_argument("--check", action="store_true",
                        help="only re-evaluate each selected setting and compare with the stored row")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    art = Artifacts(cfg, b, dev)
    K = cfg["num_cf_samples"]
    report_path = params_path(cfg).replace("selected_params.json", "tuning_report.json")
    report, selected = load_json(report_path), load_json(params_path(cfg))
    idx = actionable_queries(b, "val", art.predictor, max(cfg["targets"]), 100, cfg["split_seed"], dev,
                             reach_limit=art.nun.reach_limit)
    assert report["query_index"] == idx.tolist(), "validation queries differ from the tuning run"
    x = torch.as_tensor(b.val.x[idx], device=dev)
    names = [m for m in ORDER if m in methods_for(cfg) and (not args.methods or m in args.methods.split(","))]
    print(f"{args.experiment}: {len(idx)} validation windows, methods {names}", flush=True)

    for delta in cfg["targets"]:
        target = report["targets"][str(delta)]
        budget = target["proximity_budget"]
        assert np.isclose(art.nun.median_distance(x, delta), budget, rtol=1e-4), "proximity budget differs"
        for name in names:
            entry = target["methods"][name]
            if args.check:
                row = next(r for r in entry["rows"] if r["params"] == entry["selected"])
                res = evaluate(build_method(name, art, row["params"]), art, x, delta, K, seed=0)
                print(f"  check delta={delta:g} {name}: stored rVP(h) {row['robust_vp_critic']:.4f} "
                      f"prox {row['proximity']:.5f} | now {res['robust_vp_critic']:.4f} "
                      f"prox {res['proximity']:.5f}", flush=True)
                continue
            if name in INHERITED:
                retune_inherited(name, art, x, delta, K, entry, selected[str(delta)][INHERITED[name][0]])
            before = entry.get("selected_grid", entry["selected"])
            best = extend(name, art, x, delta, K, budget, entry)
            selected[str(delta)][name] = best["params"]
            print(f"  -> delta={delta:g} {name} {'CHANGED' if best['params'] != before else 'unchanged'}: "
                  f"{before} -> {best['params']} (rVP(h) {best['robust_vp_critic']:.3f}, prox {best['proximity']:.3f}, "
                  f"budget {budget:.3f}; still at an end: {entry['at_end_after_extension']})", flush=True)
            save_json(report, report_path)
            save_json(selected, params_path(cfg))


if __name__ == "__main__":
    main()
