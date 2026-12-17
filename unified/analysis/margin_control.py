"""Control for the effect of the registry on latent search where the margins differ.

PhysVAE-CF inherits VAE-CF's latent settings but selects its own margin. Where the
selected margins differ (only on the synthetic fleet), a gain of PhysVAE-CF over
VAE-CF could come from the margin rather than from the registry. This script runs
VAE-CF with PhysVAE-CF's margin (everything else unchanged) on the same test queries
and seeds as the benchmark and reports the metrics that the comparison uses.

Usage: python analysis/margin_control.py [--experiment Paris]
Writes results_v2/<experiment>/margin_control.json.
"""

import argparse
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.experiments import get_config, load_bundle  # noqa: E402
from pipeline import Artifacts, build_method, device, load_json, params_path, save_json  # noqa: E402
from utils.evaluation import candidate_metrics  # noqa: E402

METRICS = ("robust_vp", "valid", "independent_valid", "in_envelope", "physics_ok", "valid_oracle", "proximity",
           "valid_physics")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="Paris")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    art = Artifacts(cfg, b, dev)
    selected = load_json(params_path(cfg))
    idx = load_json(os.path.join(cfg["out_dir"], "benchmark", "queries.json"))["index"]
    x = torch.as_tensor(b.test.x[idx], device=dev)
    out = {}
    for delta in cfg["targets"]:
        vae, phys = selected[str(delta)]["VAE-CF"], selected[str(delta)]["PhysVAE-CF"]
        if vae["margin_frac"] == phys["margin_frac"]:
            print(f"delta={delta:g}: same margin, nothing to control")
            continue
        params = {**vae, "margin_frac": phys["margin_frac"]}
        method = build_method("VAE-CF", art, params)
        per_seed = []
        for seed in cfg["generation_seeds"]:
            cf = method.generate(x, delta, cfg["num_cf_samples"], seed)
            m = candidate_metrics(x, cf, delta, art.predictor, art.registry, independent=art.independent,
                                  critic=art.critic, extra=art.extra)
            per_seed.append({k: float(np.asarray(m[k], dtype=float).mean()) for k in METRICS if k in m})
        res = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
        out[str(delta)] = {"params": params, "metrics": res}
        print(f"delta={delta:g} VAE-CF with margin {phys['margin_frac']:g}: " +
              ", ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)
    save_json(out, os.path.join(cfg["out_dir"], "margin_control.json"))


if __name__ == "__main__":
    main()
