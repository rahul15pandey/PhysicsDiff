"""Shared containers and windowing utilities for the PHM datasets.

Every loader returns a :class:`DatasetBundle` whose windows are already
normalized (features) and whose RUL labels are in raw cycles. Downstream code
never sees normalized RUL, so target extensions are always expressed in cycles.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class WindowSet:
    """Sliding windows of one split.

    x        : (N, T, F) float32 normalized features
    y        : (N,) float32 RUL in cycles at the window's last row (NaN if unknown)
    unit     : (N,) unit identifier of each window
    end      : (N,) cycle index of the window's last row
    is_last  : (N,) True for the last window of each unit
    censored : (N,) True when y is only a lower bound (unit never failed)
    """

    x: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    end: np.ndarray
    is_last: np.ndarray
    censored: np.ndarray

    def __len__(self):
        return int(self.x.shape[0])

    def subset(self, index):
        index = np.asarray(index)
        return WindowSet(
            x=self.x[index],
            y=self.y[index],
            unit=self.unit[index],
            end=self.end[index],
            is_last=self.is_last[index],
            censored=self.censored[index],
        )

    def labeled(self):
        return self.subset(np.flatnonzero(np.isfinite(self.y) & ~self.censored))

    def loader(self, batch_size, shuffle, device=None, drop_last=False):
        x = torch.as_tensor(self.x, dtype=torch.float32)
        y = torch.as_tensor(np.nan_to_num(self.y, nan=0.0), dtype=torch.float32)
        if device is not None:
            x, y = x.to(device), y.to(device)
        return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


@dataclass
class DatasetBundle:
    """Everything a pipeline stage needs about one dataset (or one CV fold)."""

    name: str
    feature_names: list
    seq_length: int
    rul_cap: float
    train: WindowSet
    val: WindowSet
    test: WindowSet
    prior: WindowSet
    prior_val: WindowSet
    df_train: pd.DataFrame
    df_val: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def num_features(self):
        return len(self.feature_names)

    def summary(self):
        def _n(ws):
            return f"{len(ws)} windows / {len(np.unique(ws.unit))} units"

        return (
            f"{self.name}: F={self.num_features}, T={self.seq_length}, RUL cap={self.rul_cap:g} | "
            f"train {_n(self.train)} | val {_n(self.val)} | test {_n(self.test)} | prior {_n(self.prior)}"
        )


def make_windows(df, feature_names, seq_length, label_col="RUL", censored_col=None,
                 unit_col="Unit", cycle_col="Cycle"):
    """Cut every unit into all full-length sliding windows (no padding)."""
    xs, ys, units, ends, last, cens = [], [], [], [], [], []
    for unit_id, group in df.groupby(unit_col, sort=True):
        group = group.sort_values(cycle_col)
        n = len(group)
        if n < seq_length:
            continue
        values = group[feature_names].to_numpy(np.float32)
        windows = sliding_window_view(values, seq_length, axis=0)  # (n-T+1, F, T)
        xs.append(np.ascontiguousarray(windows.transpose(0, 2, 1)))
        end_rows = np.arange(seq_length - 1, n)
        labels = (
            group[label_col].to_numpy(np.float32)[end_rows]
            if label_col in group.columns
            else np.full(len(end_rows), np.nan, np.float32)
        )
        ys.append(labels)
        units.append(np.full(len(end_rows), unit_id))
        ends.append(group[cycle_col].to_numpy()[end_rows])
        last.append(end_rows == n - 1)
        if censored_col is not None and censored_col in group.columns:
            cens.append(group[censored_col].to_numpy(bool)[end_rows])
        else:
            cens.append(np.zeros(len(end_rows), dtype=bool))

    if not xs:
        empty = np.empty((0, seq_length, len(feature_names)), np.float32)
        return WindowSet(empty, np.empty(0, np.float32), np.empty(0), np.empty(0),
                         np.empty(0, bool), np.empty(0, bool))
    return WindowSet(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        unit=np.concatenate(units),
        end=np.concatenate(ends),
        is_last=np.concatenate(last),
        censored=np.concatenate(cens),
    )


def split_units(unit_ids, val_fraction, seed):
    """Deterministic unit-level split so no unit contributes windows to both sides."""
    units = np.array(sorted(set(unit_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * val_fraction)))
    return sorted(units[n_val:].tolist()), sorted(units[:n_val].tolist())
