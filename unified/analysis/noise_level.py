"""High-frequency noise of counterfactuals relative to real windows of the same health level.

Diffusion candidates are posterior means of the reverse process and may carry less
measurement noise than real data, a cue a sequence classifier can exploit. For each
method, the noise of a channel is measured as the standard deviation of the second
differences over time; it is compared with that of the real test windows matched on
true RUL to the target f(x) + Delta, drawn exactly as for the discriminative score
(realism_matched.py).

Usage: python analysis/noise_level.py [--experiment Paris]
Writes results_v2/<experiment>/noise_level.json: per extension, method and channel,
the ratio of candidate noise to matched real noise (1 = as noisy as real data).
"""

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.experiments import get_config, load_bundle  # noqa: E402
from pipeline import Artifacts, device, load_json, save_json  # noqa: E402
from realism_matched import match_by_rul, predict_explained  # noqa: E402


def roughness(x):
    """x: (N, T, F) -> (F,) mean over windows of the std of second differences over time."""
    return np.diff(x, n=2, axis=1).std(axis=1).mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="Paris")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    f = Artifacts(cfg, b, dev).predictor
    bench = os.path.join(cfg["out_dir"], "benchmark")
    idx = np.asarray(load_json(os.path.join(bench, "queries.json"))["index"])
    pool = np.flatnonzero(np.isfinite(b.test.y) & ~b.test.censored)
    own = np.searchsorted(pool, idx)
    f_query = predict_explained(f, b.test.x[idx], dev)
    out = {}
    for delta in cfg["targets"]:
        store = np.load(os.path.join(bench, f"delta_{delta:g}_cf_seed0.npz"))
        rng = np.random.default_rng(0)  # same draws as realism_matched.py
        match = match_by_rul(b.test.y[pool], f_query + delta, rng, exclude=own, slack=cfg.get("match_slack", 1.0))
        real = roughness(b.test.x[pool[match]])
        res = {}
        for method in [k for k in store.files if k != "query"]:
            cf = store[method].astype(np.float32)
            ratio = roughness(cf.reshape(-1, *cf.shape[2:])) / real
            res[method] = dict(zip(b.feature_names, map(float, ratio)))
        out[f"{delta:g}"] = res
        print(f"delta={delta:g} PhysDiffCF noise / real: " +
              ", ".join(f"{k} {v:.2f}" for k, v in res["PhysDiffCF"].items()), flush=True)
    save_json(out, os.path.join(cfg["out_dir"], "noise_level.json"))


if __name__ == "__main__":
    main()
