"""Test-set benchmark of PhysDiffCF, its ablations and the baselines.

* Query windows: actionable test windows (true RUL >= 15, f(x) + max delta
  <= RUL cap, and f(x) + max delta reachable: at most the largest prediction over
  the training windows), stratified over true-RUL tertiles, sampled once with a
  fixed seed and shared by every method, target and generation seed.
  --all-eligible drops the reachability rule (written to benchmark_<tag>/).
* NUN: a query with fewer than K qualifying training windows gets no candidate in
  the missing slots. Those slots count as failures in every validity rate; the
  candidate properties (proximity, envelope, realism) are NaN there, and the
  metric "retrieved" records retrieval coverage.
* Every method uses the parameters selected on validation windows
  (tune_methods.py); ablations change one component of the tuned PhysDiffCF.
* Per-query metrics are stored for every seed so statistics can be computed
  at the window level (aggregate_results.py).

Usage: python run_benchmark.py --experiment FD001 [--seeds 0,1,2,3,4] [--quick]
"""

import argparse
import os
import time
import warnings

import numpy as np
import torch

from configs.experiments import ALL_EXPERIMENTS, get_config, load_bundle
from pipeline import (ABLATIONS, Artifacts, actionable_queries, build_method, device, load_json, load_transferred,
                      methods_for, params_path, save_json, unreachable_count)
from utils.evaluation import candidate_metrics, nearest_distance

DETERMINISTIC = {"NUN (retrieval)"}
# outcome metrics: a missing candidate is a failure (0); every other metric describes a candidate (NaN if missing)
OUTCOMES = ("valid", "vp", "independent_valid", "robust_vp", "critic_valid", "robust_vp_critic")


def mask_unretrieved(m, retrieved):
    """Metrics of a retrieval method whose missing candidates are the query itself (see NUNCF)."""
    miss = ~retrieved
    out = {}
    for k, v in m.items():
        v = v.astype(np.float32)
        if k in OUTCOMES or k.startswith("valid_"):
            v = np.where(miss, 0.0, v) if v.shape == miss.shape else v
        elif v.shape == miss.shape:
            v = np.where(miss, np.nan, v)
        elif k == "diversity":
            v = np.where(miss.any(axis=1), np.nan, v)
        out[k] = v
    out["retrieved"] = retrieved.astype(np.float32)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=ALL_EXPERIMENTS)
    parser.add_argument("--seeds", default=None, help="comma-separated generation seeds (default: config)")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", default=None, help="only run these methods and merge them into existing results")
    parser.add_argument("--all-eligible", action="store_true",
                        help="drop the reachability rule of the query selection (sensitivity run)")
    parser.add_argument("--tag", default=None, help="write to benchmark_<tag>/ instead of benchmark/")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    art = Artifacts(cfg, b, dev)
    selected = load_json(params_path(cfg))
    transferred = load_transferred(cfg)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["generation_seeds"]
    K = cfg["num_cf_samples"]
    n_eval = 12 if args.quick else cfg["eval_windows"]
    if args.quick:
        seeds = seeds[:1]

    reach = art.nun.reach_limit
    idx = actionable_queries(b, "test", art.predictor, max(cfg["targets"]), n_eval, cfg["eval_window_seed"], dev,
                             reach_limit=None if args.all_eligible else reach)
    excluded, eligible = unreachable_count(b, "test", art.predictor, max(cfg["targets"]), dev, reach)
    x = torch.as_tensor(b.test.x[idx], device=dev)
    out_dir = os.path.join(cfg["out_dir"], f"benchmark_{args.tag}" if args.tag else "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    pool = torch.as_tensor(b.prior.x, device=dev)
    knn_scale = float(nearest_distance(x, pool).median())
    with torch.no_grad():
        real_env = float(art.registry.in_envelope(x).float().mean())
        reachable = (art.predictor(x) + max(cfg["targets"]) <= reach).cpu().numpy()
    save_json({"index": idx.tolist(), "true_rul": b.test.y[idx].tolist(), "unit": b.test.unit[idx].tolist(),
               "end": b.test.end[idx].tolist(), "knn_scale": knn_scale, "real_in_envelope": real_env,
               "reach_limit": reach, "reachability_rule": not args.all_eligible,
               "unreachable_excluded": excluded if not args.all_eligible else 0, "eligible": eligible,
               "reachable": reachable.tolist()},
              os.path.join(out_dir, "queries.json"))
    print(f"{args.experiment}: {len(idx)} query windows, seeds {seeds}, real in-envelope {real_env:.3f}")

    methods = methods_for(cfg) + sorted(transferred)
    if args.methods:  # add or replace these methods in existing result files
        methods = [m for m in args.methods.split(",")]
    for delta in cfg["targets"]:
        params = selected[str(delta)]
        arrays, summary, cf_store, timing = {}, {}, {}, {}
        tag = f"delta_{delta:g}"
        if args.methods and os.path.exists(os.path.join(out_dir, f"{tag}_summary.json")):
            old = np.load(os.path.join(out_dir, f"{tag}_metrics.npz"))
            arrays = {k: old[k] for k in old.files if k.split("|")[0] not in methods}
            old_cf = np.load(os.path.join(out_dir, f"{tag}_cf_seed{seeds[0]}.npz"))
            cf_store = {k: old_cf[k] for k in old_cf.files if k != "query" and k not in methods}
            summary = {k: v for k, v in load_json(os.path.join(out_dir, f"{tag}_summary.json"))["summary"].items()
                       if k not in methods}
        for name in methods:
            if name in transferred:
                p = transferred[name][str(delta)]
            else:
                p = params["PhysDiffCF"] if name in ABLATIONS else params.get(name, {})
            method = build_method(name, art, p)
            per_seed = []
            for seed in seeds:
                if name in DETERMINISTIC and per_seed:
                    m = per_seed[0]
                else:
                    torch.cuda.synchronize()
                    t0 = time.time()
                    cf = method.generate(x, delta, K, seed)
                    torch.cuda.synchronize()
                    timing.setdefault(name, []).append((time.time() - t0) / len(idx))
                    m = candidate_metrics(x, cf, delta, art.predictor, art.registry, independent=art.independent,
                                          critic=art.critic, extra=art.extra, knn_pool=pool, knn_scale=knn_scale)
                    if getattr(method, "retrieved", None) is not None:
                        m = mask_unretrieved(m, method.retrieved.cpu().numpy())
                    if seed == seeds[0]:
                        cf_store[name] = cf.half().cpu().numpy()
                per_seed.append(m)
                for metric, v in m.items():
                    arrays[f"{name}|{seed}|{metric}"] = v
            summary[name] = {metric: float(np.nanmean([np.nanmean(s[metric]) for s in per_seed])) for metric in per_seed[0]}
            summary[name]["seconds_per_query"] = float(np.mean(timing.get(name, [0.0])))
            sm = summary[name]
            print(f"  delta={delta:g} {name:26s} rVP {sm['robust_vp']:.3f} VP {sm['vp']:.3f} valid {sm['valid']:.3f} "
                  f"g-valid {sm['independent_valid']:.3f} h-valid {sm['critic_valid']:.3f} env {sm['in_envelope']:.3f} prox {sm['proximity']:.3f} "
                  f"knn {sm['knn_ratio']:.2f}")

        # The discriminative realism score is computed afterwards from the stored
        # candidates against RUL-matched real windows (realism_matched.py).
        real = b.test.x[idx]
        np.savez_compressed(os.path.join(out_dir, f"{tag}_metrics.npz"), **arrays)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_cf_seed{seeds[0]}.npz"),
                            **{name: cf for name, cf in cf_store.items()}, query=real)
        save_json({"delta": delta, "seeds": seeds, "K": K, "params": params, "summary": summary},
                  os.path.join(out_dir, f"{tag}_summary.json"))


if __name__ == "__main__":
    main()
