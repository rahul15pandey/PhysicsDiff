"""Dataset-independent PhysDiffCF settings by leave-one-domain-out transfer.

For a target experiment, every setting of a method's tuning grid is scored
on the validation windows of the experiments of the *other* data domains
(C-MAPSS, batteries, synthetic crack growth, wind power; for the wind farm the
sources are the three RUL domains, i.e. the transfer crosses tasks): its score in one experiment and
extension is the critic-robust VP rate if it meets that experiment's proximity
budget and 0 otherwise. The setting with the best mean score is used, without
any tuning on the target domain, as "PhysDiffCF (transferred)". The smaller
and the larger extension of each experiment are matched by rank, since the
extensions are expressed in different units (cycles, blocks, kW). Only the grid
shared by all experiments is used (rows added by extend_grids.py are skipped).

A transferred_params.json is rewritten only when its settings change, and
results_v2/transfer_report.json records the sources, the settings and which
targets changed. --dry-run reports without writing any transferred_params.json.

Usage: python transfer_params.py [--dry-run]
"""

import argparse
import os

import numpy as np

from configs.experiments import EXPERIMENTS, RESULTS_ROOT, get_config
from pipeline import TRANSFERRED_OF, load_json, save_json, transfer_path


# PhysVAE-CF inherits the per-experiment VAE-CF latent settings, so only PhysDiffCF is transferred
METHODS = ("PhysDiffCF",)


def domain(cfg):
    return cfg["dataset"]


def stored_settings(path):
    """Stored settings as {method: {delta: params}}; the first format held PhysDiffCF settings only."""
    if not os.path.exists(path):
        return None
    raw = load_json(path)
    return raw if all(k in TRANSFERRED_OF.values() for k in raw) else {"PhysDiffCF": raw}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="report only; write no transferred_params.json")
    args = parser.parse_args()
    reports = {}
    for name in EXPERIMENTS:
        path = os.path.join(get_config(name)["out_dir"], "tuning_report.json")
        if os.path.exists(path):
            reports[name] = load_json(path)
    summary = {}
    for target in EXPERIMENTS:
        out = {}
        for method in METHODS:
            chosen = choose_transferred(target, method, reports)
            if chosen:
                out[method] = chosen
        if not out:
            continue
        path = transfer_path(get_config(target))
        changed = stored_settings(path) != out
        summary[target] = {"settings": out, "changed": changed,
                           "sources": sorted(n for n in reports if domain(get_config(n)) != domain(get_config(target)))}
        print(f"{target}: {'CHANGED' if changed else 'unchanged'}")
        if changed and not args.dry_run:
            save_json(out, path)
    save_json(summary, os.path.join(RESULTS_ROOT, "transfer_report_dry.json" if args.dry_run else "transfer_report.json"))


def choose_transferred(target, method, reports):
    cfg = get_config(target)
    sources = [n for n in reports if domain(get_config(n)) != domain(cfg)
               and all(method in reports[n]["targets"][t]["methods"] for t in reports[n]["targets"])]
    if not sources:
        print(f"{target} {method}: no source domains tuned yet")
        return None
    chosen = {}
    for rank, delta in enumerate(sorted(cfg["targets"])):
        scores = {}
        for src in sources:
            src_delta = sorted(get_config(src)["targets"])[rank]
            entry = reports[src]["targets"][str(src_delta)]
            budget = entry["proximity_budget"]
            for row in entry["methods"][method]["rows"]:
                if row.get("extension"):  # extend_grids.py: not evaluated in every experiment
                    continue
                key = tuple(sorted(row["params"].items()))
                ok = row["proximity"] <= budget
                scores.setdefault(key, []).append(row["robust_vp_critic"] if ok else 0.0)
        # ties: the more conservative setting (smaller edit strength / larger latent penalty)
        best = max(scores, key=lambda k: (np.mean(scores[k]), -dict(k).get("rho", 0), dict(k).get("lam_latent", 0)))
        chosen[str(delta)] = dict(best)
        print(f"{target} {method} delta={delta:g}: {dict(best)} (mean source score {np.mean(scores[best]):.3f}, "
              f"{len(sources)} source experiments)")
    return chosen


if __name__ == "__main__":
    main()
