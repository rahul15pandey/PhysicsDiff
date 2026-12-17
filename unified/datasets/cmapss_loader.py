"""NASA C-MAPSS turbofan loader (FD001-FD004) following the standard protocol.

* 14 informative sensors (constant/near-constant channels and the operating
  settings are not model inputs).
* Piecewise-linear RUL target capped at 125 cycles (train and test labels).
* Per-operating-condition z-scoring for the multi-condition subsets FD002 and
  FD004 (6 regimes clustered on the operating settings); global z-scoring for
  FD001 and FD003. All statistics come from the training units only.
* Window lengths 30/20/30/15 for FD001-FD004, so no test unit needs padding.
* Test labels are known for every row of a test unit (RUL at the last row comes
  from RUL_FD00x.txt), so all sliding windows of the test units are labeled.
  The official benchmark set is the last window of each test unit (is_last).
"""

import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from datasets.common import DatasetBundle, make_windows, split_units

SETTING_COLS = ["Setting1", "Setting2", "Setting3"]
SENSOR_COLS = [f"Sensor{i}" for i in range(1, 22)]
RAW_COLS = ["Unit", "Cycle"] + SETTING_COLS + SENSOR_COLS
SENSORS_14 = [f"Sensor{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
DEFAULT_WINDOW = {"FD001": 30, "FD002": 20, "FD003": 30, "FD004": 15}
MULTI_CONDITION = {"FD002", "FD004"}


def read_cmapss_file(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    df = df.iloc[:, : len(RAW_COLS)]
    df.columns = RAW_COLS
    return df


def add_train_rul(df, cap):
    last = df.groupby("Unit")["Cycle"].transform("max")
    df = df.copy()
    df["RUL"] = np.minimum(last - df["Cycle"], cap).astype(np.float32)
    return df


def add_test_rul(df, rul_at_end, cap):
    """RUL of every test row: RUL at the unit's last row plus the cycles still to run."""
    df = df.copy()
    last = df.groupby("Unit")["Cycle"].transform("max")
    end_rul = df["Unit"].map(rul_at_end)
    df["RUL"] = np.minimum(end_rul + (last - df["Cycle"]), cap).astype(np.float32)
    return df


class ConditionNormalizer:
    """Z-scores sensors per operating regime (one regime for FD001/FD003)."""

    def __init__(self, n_conditions, seed=0):
        self.n_conditions = n_conditions
        self.seed = seed
        self.kmeans = None
        self.mean = None
        self.std = None

    def _assign(self, df):
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[SETTING_COLS].to_numpy(np.float64))

    def fit(self, df, sensors):
        if self.n_conditions > 1:
            self.kmeans = KMeans(n_clusters=self.n_conditions, n_init=10, random_state=self.seed)
            self.kmeans.fit(df[SETTING_COLS].to_numpy(np.float64))
        regime = self._assign(df)
        values = df[sensors].to_numpy(np.float64)
        self.mean = np.stack([values[regime == r].mean(axis=0) for r in range(self.n_conditions)])
        std = np.stack([values[regime == r].std(axis=0) for r in range(self.n_conditions)])
        self.std = np.where(std < 1e-8, 1.0, std)
        self.sensors = list(sensors)
        return self

    def transform(self, df):
        regime = self._assign(df)
        out = df.copy()
        values = df[self.sensors].to_numpy(np.float64)
        out[self.sensors] = ((values - self.mean[regime]) / self.std[regime]).astype(np.float32)
        out["Regime"] = regime
        return out

    def inverse(self, x_norm, regime):
        """x_norm: (..., F) normalized values; regime: matching integer array."""
        regime = np.asarray(regime)
        return x_norm * self.std[regime] + self.mean[regime]


def load_cmapss(config):
    subset = config["subset"].upper()
    data_dir = config["data_dir"]
    cap = float(config.get("rul_cap", 125.0))
    seq_length = int(config.get("seq_length", DEFAULT_WINDOW[subset]))
    split_seed = int(config.get("split_seed", 0))
    sensors = list(config.get("sensors", SENSORS_14))

    df_train = read_cmapss_file(os.path.join(data_dir, f"train_{subset}.txt"))
    df_test = read_cmapss_file(os.path.join(data_dir, f"test_{subset}.txt"))
    rul_end = pd.read_csv(os.path.join(data_dir, f"RUL_{subset}.txt"), sep=r"\s+", header=None)
    rul_end = {i + 1: float(v) for i, v in enumerate(rul_end.iloc[:, 0].to_numpy())}

    df_train = add_train_rul(df_train, cap)
    df_test = add_test_rul(df_test, rul_end, cap)

    train_units, val_units = split_units(df_train["Unit"].unique(), config.get("val_fraction", 0.2), split_seed)
    df_fit = df_train[df_train["Unit"].isin(train_units)]
    df_hold = df_train[df_train["Unit"].isin(val_units)]

    normalizer = ConditionNormalizer(6 if subset in MULTI_CONDITION else 1, seed=split_seed).fit(df_fit, sensors)
    df_fit_n = normalizer.transform(df_fit)
    df_hold_n = normalizer.transform(df_hold)
    df_test_n = normalizer.transform(df_test)

    train = make_windows(df_fit_n, sensors, seq_length)
    val = make_windows(df_hold_n, sensors, seq_length)
    test = make_windows(df_test_n, sensors, seq_length)

    short_units = [u for u, n in df_test.groupby("Unit").size().items() if n < seq_length]
    if short_units:
        raise ValueError(f"{subset}: test units shorter than T={seq_length}: {short_units}")

    return DatasetBundle(
        name=subset,
        feature_names=sensors,
        seq_length=seq_length,
        rul_cap=cap,
        train=train,
        val=val,
        test=test,
        prior=train,
        prior_val=val,
        df_train=df_fit_n.reset_index(drop=True),
        df_val=df_hold_n.reset_index(drop=True),
        meta={
            "dataset": "cmapss",
            "subset": subset,
            "train_units": train_units,
            "val_units": val_units,
            "n_test_units": int(df_test["Unit"].nunique()),
            "n_conditions": normalizer.n_conditions,
            "normalizer": normalizer,
        },
    )
