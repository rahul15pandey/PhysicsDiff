"""Controlled wall-clock comparison of the counterfactual methods.

The benchmark runs record times as well, but methods added later were benchmarked
in separate processes under different GPU load, so their times are not comparable.
Here every method explains the same benchmark queries of one experiment in one
process on an otherwise idle GPU: one untimed warm-up call per method, then the
mean of two timed calls (one generation seed each), synchronizing the GPU.
All queries of an experiment are explained in one batch, as in the benchmark,
because the optimizers run a fixed number of iterations per batch.

Usage: python time_methods.py [--experiments FD001,Battery-B0005,Paris,Wind] [--n_queries 300] [--merge]
Writes results_v2/timing.json; with --merge only the listed experiments are replaced and the
other experiments keep their stored times (wall-clock times do not reproduce exactly).
"""

import argparse
import os
import time
import warnings

import numpy as np
import torch

from configs.experiments import RESULTS_ROOT, get_config, load_bundle
from pipeline import MAIN_METHODS, Artifacts, build_method, device, load_json, params_path, save_json

REPEATS = 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="FD001,Battery-B0005,Paris,Wind")
    parser.add_argument("--n_queries", type=int, default=300)
    parser.add_argument("--merge", action="store_true", help="keep the stored times of the other experiments")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    dev = device()
    out = {"n_queries": args.n_queries, "repeats": REPEATS,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "experiments": {}}
    for name in args.experiments.split(","):
        cfg = get_config(name)
        b = load_bundle(cfg)
        art = Artifacts(cfg, b, dev)
        delta = min(cfg["targets"])
        params = load_json(params_path(cfg))[str(delta)]
        idx = load_json(os.path.join(cfg["out_dir"], "benchmark", "queries.json"))["index"][:args.n_queries]
        x = torch.as_tensor(b.test.x[idx], device=dev)
        K = cfg["num_cf_samples"]
        times = {}
        for method_name in MAIN_METHODS:
            method = build_method(method_name, art, params.get(method_name, {}))
            method.generate(x[:8], delta, K, seed=99)  # warm-up (CUDA kernels, caches)
            runs = []
            for seed in range(REPEATS):
                torch.cuda.synchronize()
                t0 = time.time()
                method.generate(x, delta, K, seed)
                torch.cuda.synchronize()
                runs.append((time.time() - t0) / len(idx))
            times[method_name] = {"seconds_per_query": float(np.mean(runs)), "sd": float(np.std(runs))}
            print(f"{name} delta={delta:g} {method_name:18s} {np.mean(runs):.4f} s/query", flush=True)
        out["experiments"][name] = {"delta": delta, "n_queries": len(idx), "methods": times}
    path = os.path.join(RESULTS_ROOT, "timing.json")
    if args.merge and os.path.exists(path):
        stored = load_json(path)
        if stored.get("n_queries") != out["n_queries"] or stored.get("repeats") != out["repeats"]:
            raise SystemExit("--merge needs the same --n_queries and repeats as the stored timing run")
        stored["experiments"].update(out["experiments"])
        out = stored
    save_json(out, path)


if __name__ == "__main__":
    main()
