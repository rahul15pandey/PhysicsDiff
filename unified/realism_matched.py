"""Target-matched (for RUL: RUL-matched) discriminative score of the stored counterfactuals.

A classifier that separates counterfactuals from their own query windows
mostly detects the intended change of health level, since every valid
counterfactual describes a healthier state than its query. Instead, each
counterfactual (one random candidate per query, generation seed 0, the same
candidate index for every method) is paired with a real held-out test window
whose true RUL is closest to the counterfactual's target f(x) + delta; the
query window itself is excluded. The classifier must then separate the two
sets by something other than the health level.

Windows are matched without replacement while an unused window within a slack
of the best match exists (one cycle for RUL, cfg["match_slack"] otherwise, e.g.
10 kW for wind power), and reused otherwise (small battery cells); identical
windows are kept in one cross-validation fold.

As a reference for the score's floor, real windows of the training units
matched in the same way are scored against the matched test windows
("Real (training units)").

Writes results_v2/<exp>/benchmark/delta_<d>_realism.json.

Usage: python realism_matched.py [--experiments all] [--force]
"""

import argparse
import os

import numpy as np
import torch

from configs.experiments import ALL_EXPERIMENTS, EXPERIMENTS, get_config, load_bundle
from pipeline import Artifacts, device, load_json, save_json
from utils.realism import discriminative_score

CONTROL = "Real (training units)"


@torch.no_grad()
def predict_explained(f, x, dev, batch=2048):
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.cat([f(x[i:i + batch].to(dev)).float().cpu() for i in range(0, len(x), batch)]).numpy()


def match_by_rul(pool_rul, targets, rng, exclude=None, slack=1.0):
    """Pool index for each target: nearest true RUL, preferring unused windows."""
    used = np.zeros(len(pool_rul), dtype=bool)
    out = np.empty(len(targets), dtype=int)
    for i in rng.permutation(len(targets)):
        dist = np.abs(pool_rul - targets[i])
        if exclude is not None:
            dist[exclude[i]] = np.inf
        best = dist.min()
        free = np.flatnonzero(~used & (dist <= best + slack))
        out[i] = rng.choice(free if len(free) else np.flatnonzero(dist == best))
        used[out[i]] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="all", help="comma-separated, or 'all'")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--methods", default=None,
                        help="score only these methods and merge them into the existing realism files")
    args = parser.parse_args()
    names = EXPERIMENTS if args.experiments == "all" else ALL_EXPERIMENTS if args.experiments == "every" else args.experiments.split(",")
    dev = device()

    for name in names:
        cfg = get_config(name)
        bench = os.path.join(cfg["out_dir"], "benchmark")
        todo = [d for d in cfg["targets"]
                if os.path.exists(os.path.join(bench, f"delta_{d:g}_summary.json"))
                and (args.force or args.methods or not os.path.exists(os.path.join(bench, f"delta_{d:g}_realism.json")))]
        if not todo:
            print(f"{name}: nothing to do")
            continue
        b = load_bundle(cfg)
        f = Artifacts(cfg, b, dev).predictor
        idx = np.asarray(load_json(os.path.join(bench, "queries.json"))["index"])
        pool = np.flatnonzero(np.isfinite(b.test.y) & ~b.test.censored)
        own = np.searchsorted(pool, idx)
        assert np.array_equal(pool[own], idx), "every query must be a labeled test window"
        train = b.train.labeled()
        f_query = predict_explained(f, b.test.x[idx], dev)

        for delta in todo:
            store = np.load(os.path.join(bench, f"delta_{delta:g}_cf_seed0.npz"))
            assert np.allclose(store["query"], b.test.x[idx]), "stored queries differ from the bundle"
            target = f_query + delta
            rng = np.random.default_rng(0)
            match = match_by_rul(b.test.y[pool], target, rng, exclude=own, slack=cfg.get("match_slack", 1.0))
            real = b.test.x[pool[match]]
            gap = np.abs(b.test.y[pool[match]] - target)
            result = {"delta": delta, "n_queries": int(len(idx)), "unique_real": int(len(np.unique(match))),
                      "rul_gap_mean": float(gap.mean()), "rul_gap_max": float(gap.max()), "methods": {}}

            ctrl = match_by_rul(train.y, target, rng, slack=cfg.get("match_slack", 1.0))
            path = os.path.join(bench, f"delta_{delta:g}_realism.json")
            merge = args.methods and os.path.exists(path)
            if merge:  # same real windows and candidate picks as before; earlier scores are kept
                result["methods"] = load_json(path)["methods"]
            else:
                result["methods"][CONTROL] = discriminative_score(real, train.x[ctrl], dev)
            pick = rng.integers(0, store[[k for k in store.files if k != "query"][0]].shape[1], len(idx))
            for method in [k for k in store.files if k != "query"]:
                if merge and method not in args.methods.split(","):
                    continue
                cf = store[method]
                fake = cf[np.arange(len(cf)), pick].astype(np.float32)
                result["methods"][method] = discriminative_score(real, fake, dev)
            print(f"{name} delta={delta:g}: {len(idx)} queries, {result['unique_real']} distinct real windows, "
                  f"mean RUL gap {result['rul_gap_mean']:.2f}")
            for method, r in result["methods"].items():
                print(f"  {method:26s} score {r['score']:.3f} (acc {r['accuracy']:.3f})")
            save_json(result, path)


if __name__ == "__main__":
    main()
