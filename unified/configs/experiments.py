"""Experiment configurations for the revised PhysDiffCF pipeline.

Experiments of two tasks:
* remaining-useful-life prediction: the four C-MAPSS subsets, three
  leave-one-cell-out battery folds and a synthetic fatigue-crack fleet with
  known physics (Paris);
* hour-ahead power forecasting of the Kelmarsh wind farm (Wind).
All outputs of an experiment live under results_v2/<name>/.
"""

import copy
import os

try:  # the wind loader reads parquet files: pyarrow must load before CUDA initializes (DLL conflict on Windows)
    import pyarrow.dataset  # noqa: F401
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.path.join(ROOT, "results_v2")
PAPER_OUT = os.path.join(ROOT, "paper_out")  # generated tables/ and figures/ of the paper

CMAPSS_SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
BATTERY_FOLDS = ["B0005", "B0006", "B0018"]
SYNTHETIC = ["Paris"]
WIND_FARMS = ["Wind"]
RUL_EXPERIMENTS = CMAPSS_SUBSETS + [f"Battery-{cell}" for cell in BATTERY_FOLDS] + SYNTHETIC
EXPERIMENTS = RUL_EXPERIMENTS + WIND_FARMS
# Model-agnostic study: explain another predictor of the same experiment ("<base>@<model>").
# These reuse the trained models of <base>; outputs go to results_v2/<base>@<model>/.
EXPLAINED_MODELS = ("lstm", "cnn", "tree")
RUL_VARIANTS = ["FD001@cnn", "FD001@tree", "FD003@tree", "Paris@cnn", "Paris@tree"]
VARIANTS = RUL_VARIANTS + ["Wind@tree"]
ALL_EXPERIMENTS = EXPERIMENTS + VARIANTS

COMMON = {
    "split_seed": 0,
    "val_fraction": 0.2,
    "min_true_rul": 15.0,
    "num_cf_samples": 3,
    "generation_seeds": [0, 1, 2, 3, 4],
    "eval_windows": 300,
    "eval_window_seed": 2024,
    "diffusion": {
        "num_steps": 100,
        "schedule": "cosine",
        "time_emb_dim": 64,
    },
}

CMAPSS = {
    "dataset": "cmapss",
    "data_dir": os.path.join(ROOT, "data", "CMaps"),
    "rul_cap": 125.0,
    "targets": [10.0, 20.0],
}

PARIS = {
    "dataset": "paris",
    "seq_length": 30,
    "rul_cap": 125.0,
    "targets": [10.0, 20.0],
}

BATTERY = {
    "dataset": "battery",
    "data_dir": os.path.join(ROOT, "data", "battery"),
    "seq_length": 20,
    "targets": [5.0, 10.0],
}

# Hour-ahead power forecasting (pre-registered in docs/wind_preregistration.md).
# "rul_cap" is the upper end of the target range (rated power), used as output scale and query headroom.
WIND = {
    "dataset": "wind",
    "data_dir": os.path.join(ROOT, "data", "wind"),
    "seq_length": 36,
    "horizon": 6,
    "rul_cap": 2050.0,
    "targets": [150.0, 300.0],
    "match_slack": 10.0,
    "unit": "kW",
    "wind_speed": "sensor_mean",
    "periods": {"train": ("2017-10-01", "2019-07-01"), "val": ("2019-07-01", "2020-07-01"),
                "test": ("2020-07-01", "2021-07-01")},
    "status_cols": {"start": "Timestamp start", "end": "Timestamp end", "kind": "Status"},
    "f6": {"pitch_deg": 3.0, "wind_min_ms": 4.5, "wind_ms": 10.0, "power_frac": 0.85},
    "max_train_windows": 40000,
    "max_val_windows": 10000,
    # amendment 1 of the pre-registration: the training range of each channel is widened by 1 % of its width
    # (SCADA channels saturate at physical stops, so real windows lie exactly on the bound)
    "range_margin": 0.01,
}


def get_config(name):
    if "@" in name:
        base, explained = name.split("@", 1)
        if explained not in EXPLAINED_MODELS:
            raise ValueError(f"Unknown explained model {explained!r}")
        cfg = get_config(base)
        cfg.update(name=name, explained=explained, models_from=base, out_dir=os.path.join(RESULTS_ROOT, name))
        cfg["generation_seeds"] = [0, 1, 2]
        return cfg
    if name in CMAPSS_SUBSETS:
        cfg = {**copy.deepcopy(COMMON), **copy.deepcopy(CMAPSS), "subset": name}
    elif name.startswith("Battery-") and name.split("-", 1)[1] in BATTERY_FOLDS:
        cfg = {**copy.deepcopy(COMMON), **copy.deepcopy(BATTERY), "test_cell": name.split("-", 1)[1]}
    elif name in SYNTHETIC:
        cfg = {**copy.deepcopy(COMMON), **copy.deepcopy(PARIS)}
    elif name in WIND_FARMS:
        cfg = {**copy.deepcopy(COMMON), **copy.deepcopy(WIND)}
    else:
        raise ValueError(f"Unknown experiment {name!r}; expected one of {EXPERIMENTS}")
    cfg["name"] = name
    cfg["explained"] = "lstm"
    cfg["models_from"] = name
    cfg["out_dir"] = os.path.join(RESULTS_ROOT, name)
    return cfg


def load_bundle(cfg):
    if cfg["dataset"] == "cmapss":
        from datasets.cmapss_loader import load_cmapss
        return load_cmapss(cfg)
    if cfg["dataset"] == "paris":
        from datasets.paris_loader import load_paris
        return load_paris(cfg)
    if cfg["dataset"] == "battery":
        from datasets.battery_loader import load_battery
        return load_battery(cfg)
    if cfg["dataset"] == "wind":
        from datasets.wind_loader import load_wind
        return load_wind(cfg)
    raise ValueError(f"Unknown dataset kind {cfg['dataset']!r}")


def target_unit(cfg):
    """Unit of the regression target (and of Delta) for captions."""
    return cfg.get("unit") or {"cmapss": "cycles", "battery": "cycles", "paris": "load blocks"}[cfg["dataset"]]
