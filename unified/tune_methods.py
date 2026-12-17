"""Select the hyperparameters of PhysDiffCF and of every baseline on validation windows.

Minimal edits can be adversarial: in a pilot on FD001, input-space
optimization reached the target with a mean change of 0.01 standardized units
and was never valid for an independently trained predictor. Selection
therefore rewards robustness to model multiplicity. One rule for all methods:

    maximize the robust VP rate, i.e. the fraction of candidates that are valid
    for the explained predictor f AND for a validation critic h (by default a 1D-CNN
    trained independently; see pipeline.ROLES) AND inside the calibrated constraint envelope,
    subject to mean proximity <= B,

where B is the median distance from a query to its nearest unlike neighbour
(a real training window that already meets the target), taken over the queries
that have one (queries are selected so that every query has one at the largest
target: pipeline.actionable_queries, reach_limit). Ties are broken by
lower proximity; if no setting meets the budget, the closest one is taken.
Every method can trade proximity for robustness through the target margin m.
The critic h is never used to generate counterfactuals; the test-time
robustness check uses a model of a different family (gradient-boosted trees on
window statistics) that plays no part in generation or tuning.

Weights selected at an end of these grids are extended afterwards by
extend_grids.py, which applies the same rule.

Usage: python tune_methods.py --experiment FD001 [--quick]
"""

import argparse
import itertools
import os
import time
import warnings

import torch

from configs.experiments import ALL_EXPERIMENTS, get_config, load_bundle
from pipeline import (Artifacts, actionable_queries, build_method, device, load_json, methods_for, params_path, save_json,
                      unreachable_count)
from utils.evaluation import candidate_metrics

MARGINS = (0.1, 0.5, 1.0)
GRIDS = {
    "PhysDiffCF": [dict(rho=r, lam_rul=a, lam_phys=p, margin_frac=m)
                   for r, a, p, m in itertools.product((0.1, 0.2, 0.3, 0.5, 0.7), (0.03, 0.1), (0.03, 0.1), MARGINS)],
    "Wachter-CF": [dict(lr=0.01, lam0=l0, margin_frac=m) for l0, m in itertools.product((0.1, 1.0), MARGINS)],
    "DiCE": [dict(lam_prox=p, lam_div=0.1, lr=0.01, margin_frac=m) for p, m in itertools.product((0.1, 0.5), MARGINS)],
    "VAE-CF": [dict(lam_latent=l, latent_temp=t, lr=0.01, margin_frac=m)
               for l, t, m in itertools.product((0.1, 1.0), (0.5, 1.0), MARGINS)],
    # anchored diffusion with target guidance only: the PhysDiffCF grid without the registry weight
    "Target-only (tuned)": [dict(rho=r, lam_rul=a, margin_frac=m)
                            for r, a, m in itertools.product((0.1, 0.2, 0.3, 0.5, 0.7), (0.03, 0.1), MARGINS)],
}
# The constrained optimizers are their tuned unconstrained counterparts plus the registry: they
# inherit the counterpart's settings for the same experiment and extension and tune only the
# constraint weight and the margin. Registry-CF inherits Wachter-CF's initial target weight
# lam0 (the balance of target and proximity); PhysVAE-CF inherits VAE-CF's latent settings.
REGISTRY_WEIGHTS = (0.1, 1.0, 10.0)
PHYS_WEIGHTS = (1.0, 10.0, 100.0)


def registrycf_grid(wachter_params):
    return [dict(lam_phys=p, lr=0.01, lam0=wachter_params["lam0"], margin_frac=m)
            for p, m in itertools.product(REGISTRY_WEIGHTS, MARGINS)]


def physvae_grid(vae_params):
    latent = {k: v for k, v in vae_params.items() if k != "margin_frac"}
    return [dict(latent, lam_phys=p, margin_frac=m) for p, m in itertools.product(PHYS_WEIGHTS, MARGINS)]


INHERITED = {"Registry-CF": ("Wachter-CF", registrycf_grid), "PhysVAE-CF": ("VAE-CF", physvae_grid)}


def evaluate(method, art, x, delta, K, seed):
    t0 = time.time()
    cf = method.generate(x, delta, K, seed)
    m = candidate_metrics(x, cf, delta, art.predictor, art.registry, critic=art.critic)
    return {"robust_vp_critic": float(m["robust_vp_critic"].mean()), "vp": float(m["vp"].mean()),
            "valid": float(m["valid"].mean()), "critic_valid": float(m["critic_valid"].mean()),
            "in_envelope": float(m["in_envelope"].mean()), "proximity": float(m["proximity"].mean()),
            "seconds": time.time() - t0}


def choose(rows, budget):
    within = [r for r in rows if r["proximity"] <= budget]
    if within:
        return max(within, key=lambda r: (r["robust_vp_critic"], -r["proximity"]))
    return min(rows, key=lambda r: r["proximity"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=ALL_EXPERIMENTS)
    parser.add_argument("--n_queries", type=int, default=100)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", default=None, help="comma-separated subset of methods to tune")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    art = Artifacts(cfg, b, dev)
    K = cfg["num_cf_samples"]
    n_queries = 10 if args.quick else args.n_queries
    reach = art.nun.reach_limit
    idx = actionable_queries(b, "val", art.predictor, max(cfg["targets"]), n_queries, cfg["split_seed"], dev,
                             reach_limit=reach)
    x = torch.as_tensor(b.val.x[idx], device=dev)
    excluded, eligible = unreachable_count(b, "val", art.predictor, max(cfg["targets"]), dev, reach)
    print(f"{args.experiment}: tuning on {len(idx)} validation windows "
          f"({excluded} of {eligible} eligible windows excluded as unreachable)")

    report_path = os.path.join(cfg["out_dir"], "tuning_report.json")
    selected, report = {}, {"n_queries": int(len(idx)), "query_index": idx.tolist(), "rule": __doc__, "targets": {},
                            "reach_limit": reach, "unreachable_excluded": excluded, "eligible": eligible}
    if args.methods and os.path.exists(params_path(cfg)) and os.path.exists(report_path):
        # tune only the listed methods and keep every other method's selection
        selected, report = load_json(params_path(cfg)), load_json(report_path)
        assert report["query_index"] == idx.tolist(), "validation queries differ from the earlier tuning run"
        report.update(reach_limit=reach, unreachable_excluded=excluded, eligible=eligible)
    for delta in cfg["targets"]:
        budget = art.nun.median_distance(x, delta)
        stored = report["targets"].get(str(delta), {}).get("proximity_budget")
        if stored is not None:  # partial re-tuning: keep the stored budget (identical up to float rounding)
            assert abs(stored - budget) <= 1e-4 * abs(stored), f"proximity budget differs: {stored} vs {budget}"
            budget = stored
        coverage = art.nun.coverage(x, delta)
        rows_all = report["targets"].get(str(delta), {}).get("methods", {})
        selected.setdefault(str(delta), {})["NUN (retrieval)"] = {}
        # the constrained optimizers come last: their grids are built from the settings selected above
        for name in list(GRIDS) + list(INHERITED):
            if args.methods and name not in args.methods.split(","):
                continue
            if name not in methods_for(cfg):
                continue
            if name in INHERITED:
                base, make_grid = INHERITED[name]
                assert base in selected[str(delta)], f"tune {base} before {name}"
                grid = make_grid(selected[str(delta)][base])
            else:
                grid = GRIDS[name]
            grid = grid[:2] if args.quick else grid
            rows = []
            for params in grid:
                res = evaluate(build_method(name, art, params), art, x, delta, K, seed=0)
                rows.append({"params": params, **res})
                print(f"  delta={delta:g} {name:11s} {params} -> rVP(h) {res['robust_vp_critic']:.3f} VP {res['vp']:.3f} "
                      f"valid {res['valid']:.3f} h-valid {res['critic_valid']:.3f} env {res['in_envelope']:.3f} "
                      f"prox {res['proximity']:.3f} ({res['seconds']:.1f}s)")
            best = choose(rows, budget)
            selected[str(delta)][name] = best["params"]
            rows_all[name] = {"rows": rows, "selected": best["params"], "within_budget": best["proximity"] <= budget}
            print(f"  -> {name} selected {best['params']} (rVP(h) {best['robust_vp_critic']:.3f}, "
                  f"prox {best['proximity']:.3f}, budget {budget:.3f})")
        report["targets"][str(delta)] = {"proximity_budget": budget, "nun_coverage": coverage, "methods": rows_all}

    save_json(selected, params_path(cfg))
    save_json(report, report_path)


if __name__ == "__main__":
    main()
