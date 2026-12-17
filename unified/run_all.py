"""Run the whole pipeline, or some of its stages, in order. Completed steps are skipped.

Every step checks for its output before it runs, so the driver can be stopped and restarted.
Logs go to results_v2/<experiment>/logs/<stage>.log (results_v2/logs/ for steps that cover all
experiments). Selection (train, tune, extend, transfer) uses training and validation data only;
the test windows enter at the benchmark stage.

Stages, in order:
  wind_audit  analysis/wind_audit.py           data audit of the wind farm (training/validation periods)
  train       train_models.py                  predictors, validators, generative priors, physics registry
  tune        tune_methods.py                  hyperparameters of every method on validation windows
  extend      extend_grids.py                  extend every grid whose selected value lies at an end
  transfer    transfer_params.py               leave-one-domain-out PhysDiffCF settings
  benchmark   run_benchmark.py                 all methods and ablations on the test queries
  allq        run_benchmark.py --all-eligible  battery folds on every eligible query (supplement)
  realism     realism_matched.py               target-matched discriminative score
  margin      analysis/margin_control.py       VAE-CF with PhysVAE-CF's margin where the two differ
  noise       analysis/noise_level.py          high-frequency noise of the synthetic fleet
  channels    analysis/wind_channel_changes.py last-hour channel changes of the wind counterfactuals
  timing      time_methods.py                  controlled timing run
  clusters    analysis/query_clusters.py       cluster labels of the queries (engine, plate, day, block)
  ai4i        analysis/ai4i_negative_control.py  AI4I 2020 negative control
  outputs     aggregate_results.py, analysis/extension_summary.py, make_numbers.py, make_tables.py,
              make_supplement.py, make_figures.py  (always run; they take a few minutes on the CPU)

Usage:
  python run_all.py                                   # everything
  python run_all.py --dry-run                         # list the steps and whether they are done
  python run_all.py --stages outputs                  # statistics, tables and figures only
  python run_all.py --experiments FD001,FD001@cnn --stages train,tune,extend
"""

import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from configs.experiments import ALL_EXPERIMENTS, RESULTS_ROOT, get_config
from pipeline import MAIN_METHODS, load_json, methods_for, model_dir, params_path

ROOT = os.path.dirname(os.path.abspath(__file__))
PREREGISTRATION = os.path.join(ROOT, "docs", "wind_preregistration.md")
WIND_MANIFEST = os.path.join(ROOT, "data", "wind", "MANIFEST.json")
TIMED = ["FD001", "Battery-B0005", "Paris", "Wind"]  # time_methods.py default
OUTPUT_SCRIPTS = ["aggregate_results.py", "analysis/extension_summary.py", "make_numbers.py", "make_tables.py",
                  "make_supplement.py", "make_figures.py"]
STAGES = ["wind_audit", "train", "tune", "extend", "transfer", "benchmark", "allq", "realism", "margin", "noise",
          "channels", "timing", "clusters", "ai4i", "outputs"]


@dataclass
class Step:
    stage: str
    args: List[str]
    experiment: Optional[str] = None
    done: Callable[[], bool] = field(default=lambda: False)  # evaluated just before the step runs

    @property
    def log(self):
        folder = get_config(self.experiment)["out_dir"] if self.experiment else RESULTS_ROOT
        name = os.path.splitext(os.path.basename(self.args[0]))[0] if self.stage == "outputs" else self.stage
        return os.path.join(folder, "logs", f"{name}.log")


def result(*parts):
    return os.path.join(RESULTS_ROOT, *parts)


def benchmark_done(name, folder="benchmark"):
    cfg = get_config(name)
    return all(os.path.exists(os.path.join(cfg["out_dir"], folder, f"delta_{d:g}_summary.json"))
               for d in cfg["targets"])


def realism_done(name):
    cfg = get_config(name)
    return all(os.path.exists(os.path.join(cfg["out_dir"], "benchmark", f"delta_{d:g}_realism.json"))
               for d in cfg["targets"])


def extension_done(name):
    """Every method of every requested change has been through extend_grids.py."""
    cfg = get_config(name)
    path = os.path.join(cfg["out_dir"], "tuning_report.json")
    if not os.path.exists(path):
        return False
    from extend_grids import ORDER
    tuned = [m for m in ORDER if m in methods_for(cfg)]
    return all("at_end_after_extension" in target["methods"].get(m, {})
               for target in load_json(path)["targets"].values() for m in tuned)


def margins_differ(name):
    path = params_path(get_config(name))
    return os.path.exists(path) and any(s["VAE-CF"]["margin_frac"] != s["PhysVAE-CF"]["margin_frac"]
                                        for s in load_json(path).values())


def clusters_done():
    queries = glob.glob(result("*", "benchmark*", "queries.json"))
    return bool(queries) and all(os.path.exists(os.path.join(os.path.dirname(q), "clusters.json")) for q in queries)


def timing_done():
    path = result("timing.json")
    return os.path.exists(path) and set(TIMED) <= set(load_json(path)["experiments"])


def check_wind_data():
    """The prepared wind data must be those pinned by the pre-registration (MANIFEST.json hash)."""
    with open(PREREGISTRATION, encoding="utf-8") as f:
        pinned = re.search(r"MANIFEST\.json SHA-256:\s*`?([0-9a-f]{64})", f.read())
    with open(WIND_MANIFEST, "rb") as f:
        actual = hashlib.sha256(f.read()).hexdigest()
    if not pinned or actual != pinned.group(1):
        sys.exit("the prepared wind data differ from the pre-registered MANIFEST.json "
                 "(run datasets/prepare_wind.py on the Zenodo files; see README.md)")


def plan(names):
    base = [n for n in names if "@" not in n]
    steps = []
    if "Wind" in names:
        steps.append(Step("wind_audit", ["analysis/wind_audit.py"], done=lambda: os.path.exists(result("wind_audit.json"))))
    for n in base:
        report = os.path.join(model_dir(get_config(n)), "training_report.json")
        steps.append(Step("train", ["train_models.py", "--experiment", n], n, lambda p=report: os.path.exists(p)))
    for n in names:
        report = os.path.join(get_config(n)["out_dir"], "tuning_report.json")
        steps.append(Step("tune", ["tune_methods.py", "--experiment", n], n, lambda p=report: os.path.exists(p)))
    for n in names:
        steps.append(Step("extend", ["extend_grids.py", "--experiment", n], n, lambda n=n: extension_done(n)))
    steps.append(Step("transfer", ["transfer_params.py"], done=lambda: os.path.exists(result("transfer_report.json"))))
    for n in names:
        steps.append(Step("benchmark", ["run_benchmark.py", "--experiment", n], n, lambda n=n: benchmark_done(n)))
    for n in [n for n in base if get_config(n)["dataset"] == "battery"]:
        steps.append(Step("allq", ["run_benchmark.py", "--experiment", n, "--all-eligible", "--tag", "allq",
                                   "--methods", ",".join(MAIN_METHODS)], n,
                          lambda n=n: benchmark_done(n, "benchmark_allq")))
    for n in base:
        steps.append(Step("realism", ["realism_matched.py", "--experiments", n], n, lambda n=n: realism_done(n)))
    for n in names:
        path = os.path.join(get_config(n)["out_dir"], "margin_control.json")
        steps.append(Step("margin", ["analysis/margin_control.py", "--experiment", n], n,
                          lambda n=n, p=path: not margins_differ(n) or os.path.exists(p)))
    if "Paris" in names:
        steps.append(Step("noise", ["analysis/noise_level.py", "--experiment", "Paris"], "Paris",
                          lambda: os.path.exists(result("Paris", "noise_level.json"))))
    if "Wind" in names:
        steps.append(Step("channels", ["analysis/wind_channel_changes.py"],
                          done=lambda: os.path.exists(result("Wind", "channel_changes.json"))))
    steps.append(Step("timing", ["time_methods.py"], done=timing_done))
    steps.append(Step("clusters", ["analysis/query_clusters.py"], done=clusters_done))
    steps.append(Step("ai4i", ["analysis/ai4i_negative_control.py"],
                      done=lambda: os.path.exists(result("ai4i_negative_control.json"))))
    steps += [Step("outputs", [script]) for script in OUTPUT_SCRIPTS]
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiments", default="every",
                        help="comma-separated names, or 'every' (all experiments and explained-model variants)")
    parser.add_argument("--stages", default=",".join(STAGES), help=f"comma-separated subset of {STAGES}")
    parser.add_argument("--force", action="store_true", help="run the selected steps even if they are done")
    parser.add_argument("--dry-run", action="store_true", help="only list the steps")
    args = parser.parse_args()
    names = ALL_EXPERIMENTS if args.experiments == "every" else args.experiments.split(",")
    stages = args.stages.split(",")
    unknown = [s for s in stages if s not in STAGES] + [n for n in names if n not in ALL_EXPERIMENTS]
    if unknown:
        parser.error(f"unknown stages or experiments: {unknown}")

    for step in [s for s in plan(names) if s.stage in stages]:
        label = f"{step.stage:10s} {step.experiment or 'all':14s} {' '.join(step.args)}"
        if step.done() and not args.force:
            print(f"done     {label}", flush=True)
            continue
        if args.dry_run:
            print(f"to do    {label}", flush=True)
            continue
        if step.stage == "train" and step.experiment == "Wind":
            check_wind_data()
        os.makedirs(os.path.dirname(step.log), exist_ok=True)
        t0 = time.time()
        with open(step.log, "w", encoding="utf-8") as log:
            code = subprocess.call([sys.executable, "-u"] + step.args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"{'ran' if code == 0 else 'FAILED':8s} {label} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if code != 0:
            sys.exit(f"see {step.log}")


if __name__ == "__main__":
    main()
