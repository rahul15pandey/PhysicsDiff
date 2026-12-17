"""Build the calibrated constraint registry of an experiment (data-derived
families, SINDy dynamics and first-principles physics relations) and record
it in the training report. Called by train_models.py; can also be run on its
own to rebuild the registry of an experiment whose models are already trained.

Usage: python build_registry.py --experiments FD001,Battery-B0005 | all
"""

import argparse
import os

import torch

from configs.experiments import EXPERIMENTS, get_config, load_bundle
from physics.constraints import ConstraintRegistry
from physics.first_principles import build_relations
from physics.sindy import fit_sindy_selected
from pipeline import load_json, model_dir, save_json

SINDY_TARGETS = {"cmapss": ["Sensor4", "Sensor11", "Sensor12"], "battery": ["Capacity"], "paris": [],
                 "wind": ["RotorSpeed", "Power"]}


def build_registry(b, mdir):
    """-> (registry, report entries {sindy, physics, registry})."""
    kind = b.meta["dataset"]
    sindy = [fit_sindy_selected(b.df_train, b.df_val, b.feature_names, t, b.seq_length) for t in SINDY_TARGETS[kind]]
    relations = build_relations(b)
    registry = ConstraintRegistry.build(b.df_train, b.val.x, b.feature_names, sindy, relations,
                                        range_margin=b.meta.get("range_margin", 0.0))
    registry.save(os.path.join(mdir, "registry.json"))
    with torch.no_grad():
        envelope = {split: float(registry.in_envelope(torch.as_tensor(getattr(b, split).x)).float().mean())
                    for split in ("train", "val", "test")}
        test_x = torch.as_tensor(b.test.x)
        per_family = {f: float(v.float().mean()) for f, v in registry.family_flags(test_x).items()}
    entries = {
        "sindy": [{"target": m.target, "window": m.window, "threshold": m.threshold, "heldout_r2": m.heldout_r2,
                   "n_active": m.n_active, "library_size": len(m.terms), "enabled": m.report["enabled"],
                   "equation": m.equation(), "window_candidates": m.report["window_candidates"]} for m in sindy],
        "physics": [{"family": r.family, **r.report} for r in relations],
        "registry": {"families": registry.families, "tau": registry.tau, "spread": registry.spread,
                     "trend_features": {b.feature_names[i]: d for i, d in registry.trend.items()},
                     "real_in_envelope": envelope, "real_test_in_family": per_family},
    }
    if kind == "wind":
        # how strict is the knowledge base? real validation windows under synthetic single-channel edits
        from physics.wind_physics import edit_sensitivity
        entries["edit_sensitivity"] = edit_sensitivity(registry, b.val.x, b.feature_names, b.meta["feature_mean"],
                                                       b.meta["feature_std"], b.meta["deltas"], b.meta["horizon"])
    return registry, entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", required=True)
    args = parser.parse_args()
    names = EXPERIMENTS if args.experiments == "all" else args.experiments.split(",")
    for name in names:
        cfg = get_config(name)
        b = load_bundle(cfg)
        mdir = model_dir(cfg)
        _, entries = build_registry(b, mdir)
        path = os.path.join(mdir, "training_report.json")
        if os.path.exists(path):
            report = load_json(path)
            report.update(entries)
            save_json(report, path)
        print(f"{name}: families {entries['registry']['families']}")
        print(f"  physics: {entries['physics']}")
        print(f"  real windows in envelope: {entries['registry']['real_in_envelope']}")
        print(f"  real test windows per family: {entries['registry']['real_test_in_family']}")


if __name__ == "__main__":
    main()
