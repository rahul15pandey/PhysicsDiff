"""NASA PCoE Li-ion battery loader (B0005, B0006, B0007, B0018).

Each row is one *discharge* cycle k = 1..N of a cell, with three features:

* Capacity  Q_k [Ah]  - the discharge capacity recorded by NASA,
* Avg_Temperature [deg C] - mean cell temperature during the discharge,
* Re [Ohm] - electrolyte/ohmic resistance from the most recent impedance
  (EIS) measurement before discharge k (forward filled; back filled before the
  first measurement).

End of life is the first discharge cycle with Q_k < 1.4 Ah (30 % fade of the
2 Ah rating) and RUL_k = k_EOL - k for k <= k_EOL. B0007 never falls below
1.4 Ah, so it is right-censored: it is never used as a labeled training or
test cell. It serves as the validation cell (diffusion validation loss,
constraint calibration, SINDy model selection and counterfactual tuning),
because those steps do not need failure labels.

Evaluation is leave-one-cell-out over the three labeled cells; the fold is
selected with config["test_cell"].
"""

import os

import numpy as np
import pandas as pd
import scipy.io

from datasets.common import DatasetBundle, make_windows

FEATURES = ["Capacity", "Avg_Temperature", "Re"]
LABELED_CELLS = ["B0005", "B0006", "B0018"]
CENSORED_CELLS = ["B0007"]
EOL_CAPACITY_AH = 1.4


def _scalar(value):
    arr = np.asarray(value).squeeze()
    return float(np.real(arr)) if arr.size else np.nan


def read_cell(path):
    """One row per discharge cycle, in measurement order."""
    mat = scipy.io.loadmat(path)
    key = [k for k in mat.keys() if not k.startswith("__")][-1]
    records = mat[key][0, 0]["cycle"][0]

    rows, last_re, k = [], np.nan, 0
    for rec in records:
        kind = rec["type"][0]
        data = rec["data"][0, 0]
        if kind == "impedance" and "Re" in data.dtype.names:
            re_val = _scalar(data["Re"])
            if np.isfinite(re_val) and 0.0 < re_val < 1.0:
                last_re = re_val
        elif kind == "discharge":
            k += 1
            if "Capacity" in data.dtype.names and np.asarray(data["Capacity"]).size:
                capacity = _scalar(data["Capacity"])
            else:
                current = np.asarray(data["Current_measured"]).ravel()
                time = np.asarray(data["Time"]).ravel()
                capacity = abs(np.trapezoid(current, time)) / 3600.0
            rows.append({
                "Cycle": k,
                "Capacity": capacity,
                "Avg_Temperature": float(np.mean(np.asarray(data["Temperature_measured"]).ravel())),
                "Re": last_re,
            })

    df = pd.DataFrame(rows)
    df["Re"] = df["Re"].ffill().bfill()
    return df


def add_rul(df, threshold=EOL_CAPACITY_AH):
    """Adds EOL, RUL (NaN after EOL) and a censoring flag."""
    df = df.copy()
    below = df.index[df["Capacity"] < threshold]
    if len(below):
        eol = int(df.loc[below[0], "Cycle"])
        df["RUL"] = np.where(df["Cycle"] <= eol, eol - df["Cycle"], np.nan).astype(np.float32)
        df["Censored"] = False
    else:
        # Never failed: RUL is only known to exceed the remaining observed cycles.
        eol = None
        df["RUL"] = (df["Cycle"].max() + 1 - df["Cycle"]).astype(np.float32)
        df["Censored"] = True
    df.attrs["eol"] = eol
    return df


def load_cells(data_dir):
    cells = {}
    for name in LABELED_CELLS + CENSORED_CELLS:
        df = add_rul(read_cell(os.path.join(data_dir, f"{name}.mat")))
        df.insert(0, "Unit", int(name[1:]))
        cells[name] = df
    return cells


def load_battery(config):
    test_cell = config["test_cell"]
    if test_cell not in LABELED_CELLS:
        raise ValueError(f"test_cell must be one of {LABELED_CELLS}, got {test_cell}")
    seq_length = int(config.get("seq_length", 20))
    cells = load_cells(config["data_dir"])

    train_cells = [c for c in LABELED_CELLS if c != test_cell]
    val_cells = list(CENSORED_CELLS)

    df_fit = pd.concat([cells[c] for c in train_cells], ignore_index=True)
    mean = df_fit[FEATURES].mean()
    std = df_fit[FEATURES].std().replace(0.0, 1.0)

    def norm(df):
        out = df.copy()
        out[FEATURES] = ((df[FEATURES] - mean) / std).astype(np.float32)
        return out

    df_fit_n = norm(df_fit)
    df_val_n = norm(pd.concat([cells[c] for c in val_cells], ignore_index=True))
    df_test_n = norm(cells[test_cell])

    prior = make_windows(df_fit_n, FEATURES, seq_length, censored_col="Censored")
    train = prior.subset(np.flatnonzero(np.isfinite(prior.y)))  # windows ending at or before EOL
    val = make_windows(df_val_n, FEATURES, seq_length, censored_col="Censored")
    test_all = make_windows(df_test_n, FEATURES, seq_length, censored_col="Censored")
    test = test_all.subset(np.flatnonzero(np.isfinite(test_all.y)))

    return DatasetBundle(
        name=f"Battery-{test_cell}",
        feature_names=list(FEATURES),
        seq_length=seq_length,
        rul_cap=float(np.nanmax(train.y)),
        train=train,
        val=val,
        test=test,
        prior=prior,
        prior_val=val,
        df_train=df_fit_n.reset_index(drop=True),
        df_val=df_val_n.reset_index(drop=True),
        meta={
            "dataset": "battery",
            "test_cell": test_cell,
            "train_cells": train_cells,
            "val_cells": val_cells,
            "eol": {name: df.attrs["eol"] for name, df in cells.items()},
            "n_cycles": {name: int(len(df)) for name, df in cells.items()},
            "feature_mean": mean.to_dict(),
            "feature_std": std.to_dict(),
        },
    )
