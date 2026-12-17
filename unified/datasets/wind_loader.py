"""Kelmarsh wind farm: hour-ahead power forecasting from 10-minute SCADA records.

Data: six Senvion MM92 turbines (2050 kW, rotor diameter 92 m), Plumley (2022),
doi:10.5281/zenodo.5841834, CC BY 4.0, converted by datasets/prepare_wind.py.

Channels (F = 6): wind speed, its 10-minute standard deviation, rotor speed, the
mean pitch angle of the three blades, active power and the nacelle ambient
temperature. Target: the mean active power of the next hour, i.e. of the six
records after the window, in kW. Windows have T = 36 records (6 h) and end at
the last record of a clock hour. All 42 records of a window and its target must
pass the quality filters: the task is forecasting under normal operation.

Split by time, with all turbines in every split (turbines share the weather, so
a split by turbine would put near-duplicates of training windows in the test
set): training, validation and test periods from the config. A unit is a
contiguous run of valid records of one turbine inside one period, so no window
crosses a gap or a period boundary.

Quality filters, applied in this order (counts are reported in meta):
  F1 missing record or missing value in a channel;
  F2 a status event of type Stop or Communication overlapping the record, a
     curtailment loss above zero, or power held at a reduced set point (set
     point below 95 % of rated power and power within 5 % of rated power of
     it; the set point otherwise tracks the available power and is no flag);
  F3 values outside physical ranges;
  F4 stuck anemometer: wind-speed standard deviation 0 for >= 3 records;
  F5 stopped although windy: rotor speed < 1 rpm at wind speed > 4 m/s;
  F6 control-signature derating (config "f6"; the curtailment-loss columns of
     this release are zero throughout): blades pitched above `pitch_deg` while
     the wind speed lies in [`wind_min_ms`, `wind_ms`) and power is below
     `power_frac` of rated power, i.e. pitch action in partial load.
Power-curve residuals are never used for filtering, so the power-conversion
family is not true by construction.
"""

import os

import numpy as np
import pandas as pd

from datasets.common import DatasetBundle, WindowSet

FEATURES = ["WindSpeed", "WindSpeedStd", "RotorSpeed", "Pitch", "Power", "AmbientTemp"]
STEP = pd.Timedelta(minutes=10)
RANGES = {"WindSpeed": (0.0, 40.0), "WindSpeedStd": (0.0, 15.0), "RotorSpeed": (0.0, 20.0), "Pitch": (-10.0, 95.0),
          "Power": (-100.0, 2300.0), "AmbientTemp": (-30.0, 45.0)}


def channel_frame(df, wind_speed):
    """Map the prepared SCADA columns to the six channels (physical units)."""
    pitch_cols = [c for c in df.columns if c.startswith("Blade angle (pitch position) ") and "," not in c]
    if wind_speed == "sensor_mean":
        ws = df[["Wind speed Sensor 1 (m/s)", "Wind speed Sensor 2 (m/s)"]].mean(axis=1, skipna=False)
    else:
        ws = df["Wind speed (m/s)"]
    out = pd.DataFrame({
        "turbine": df["turbine"].to_numpy(),
        "time": df["time"].to_numpy(),
        "WindSpeed": ws.to_numpy(np.float64),
        "WindSpeedStd": df["Wind speed, Standard deviation (m/s)"].to_numpy(np.float64),
        "RotorSpeed": df["Rotor speed (RPM)"].to_numpy(np.float64),
        "Pitch": df[pitch_cols].mean(axis=1, skipna=False).to_numpy(np.float64),
        "Power": df["Power (kW)"].to_numpy(np.float64),
        "AmbientTemp": df["Nacelle ambient temperature (°C)"].to_numpy(np.float64),
    })
    curtail = [c for c in df.columns if c.startswith("Lost Production to Curtailment")]
    out["curtail_kwh"] = df[curtail].fillna(0.0).abs().sum(axis=1).to_numpy() if curtail else 0.0
    setpoint = "Turbine Power setpoint (kW)"
    out["setpoint"] = df[setpoint].to_numpy(np.float64) if setpoint in df.columns else np.nan
    return out


def complete_grid(df, start, end):
    """One row per turbine and 10-minute step in [start, end); missing records become NaN rows."""
    grid = pd.date_range(start, end, freq=STEP, inclusive="left")
    frames = []
    for t, g in df.groupby("turbine", sort=True):
        g = g.drop_duplicates("time").set_index("time").reindex(grid)
        g["turbine"] = t
        frames.append(g.rename_axis("time").reset_index())
    return pd.concat(frames, ignore_index=True)


def event_mask(df, events, kinds):
    """True where a status event of one of `kinds` overlaps the record interval [time, time + 10 min)."""
    mask = np.zeros(len(df), bool)
    if events is None or not len(events):
        return mask
    for t, g in df.groupby("turbine", sort=True):
        ev = events[(events["turbine"] == t) & events["kind"].isin(kinds)]
        if not len(ev):
            continue
        times = g["time"].to_numpy()
        starts, ends = ev["start"].to_numpy(), ev["end"].to_numpy()
        # sweep: a record overlaps an event if start < time + step and end > time
        order = np.argsort(starts)
        starts, ends = starts[order], np.maximum.accumulate(ends[order])
        k = np.searchsorted(starts, times + STEP.to_timedelta64(), side="left") - 1
        hit = (k >= 0) & (ends[np.clip(k, 0, None)] > times)
        mask[g.index.to_numpy()[hit]] = True
    return mask


def prepare_events(events):
    """Event start/end as timestamps; events without an end ('-') last one record."""
    events = events.copy()
    events["start"] = pd.to_datetime(events["start"], errors="coerce")
    events["end"] = pd.to_datetime(events["end"], errors="coerce").fillna(events["start"] + STEP)
    return events.dropna(subset=["start"])


def apply_filters(df, events, rated, f6):
    """-> boolean valid mask and the number of records removed by each filter (in order)."""
    counts = {"records": int(len(df))}
    valid = np.ones(len(df), bool)

    def drop(name, bad):
        nonlocal valid
        bad = np.asarray(bad, bool) & valid
        counts[name] = int(bad.sum())
        valid &= ~bad

    drop("F1_missing", df[FEATURES].isna().any(axis=1).to_numpy())
    f2 = event_mask(df, events, ("Stop", "Communication"))
    f2 |= df["curtail_kwh"].to_numpy() > 0
    sp, power = np.nan_to_num(df["setpoint"].to_numpy(), nan=rated), df["Power"].to_numpy()
    f2 |= (sp < 0.95 * rated) & (power > sp - 0.05 * rated) & (power > 0.05 * rated)
    drop("F2_status_curtailment", f2)
    f3 = np.zeros(len(df), bool)
    for c, (lo, hi) in RANGES.items():
        v = df[c].to_numpy()
        f3 |= (v < lo) | (v > hi)
    drop("F3_range", f3)
    stuck = np.zeros(len(df), bool)
    for _, g in df.groupby("turbine", sort=True):
        zero = (g["WindSpeedStd"].to_numpy() == 0).astype(int)
        run = pd.Series(zero).groupby((zero == 0).cumsum()).transform("sum").to_numpy()
        stuck[g.index.to_numpy()] = (zero == 1) & (run >= 3)
    drop("F4_stuck", stuck)
    drop("F5_stopped_windy", (df["RotorSpeed"].to_numpy() < 1.0) & (df["WindSpeed"].to_numpy() > 4.0))
    if f6:
        v = df["WindSpeed"].to_numpy()
        drop("F6_control_derating", (df["Pitch"].to_numpy() > f6["pitch_deg"]) & (v >= f6["wind_min_ms"])
             & (v < f6["wind_ms"]) & (df["Power"].to_numpy() < f6["power_frac"] * rated))
    counts["valid"] = int(valid.sum())
    return valid, counts


def segments(df, valid):
    """Segment id per valid record (-1 for invalid): runs of consecutive valid 10-minute records of a turbine."""
    seg = np.full(len(df), -1, np.int64)
    new = np.ones(len(df), bool)
    new[1:] = ~(valid[:-1] & (df["turbine"].to_numpy()[1:] == df["turbine"].to_numpy()[:-1])
                & (np.diff(df["time"].to_numpy()) == STEP.to_timedelta64()))
    ids = np.cumsum(new) - 1
    seg[valid] = ids[valid]
    return seg


def windows_of(df, values, seg, seq_length, horizon):
    """End rows of all windows ending at the last record of a clock hour, and their targets."""
    power = df["Power"].to_numpy()
    ok_end = df["time"].dt.minute.to_numpy() == 50
    ends, targets = [], []
    for s in np.unique(seg[seg >= 0]):
        rows = np.flatnonzero(seg == s)
        n = len(rows)
        if n < seq_length + horizon:
            continue
        pos = np.arange(seq_length - 1, n - horizon)
        e = rows[pos]
        e = e[ok_end[e]]
        if not len(e):
            continue
        csum = np.concatenate([[0.0], np.cumsum(power[rows])])
        local = e - rows[0]
        targets.append((csum[local + 1 + horizon] - csum[local + 1]) / horizon)
        ends.append(e)
    if not ends:
        return np.empty(0, np.int64), np.empty(0)
    return np.concatenate(ends), np.concatenate(targets)


def make_set(values, df, seg, ends, targets, seq_length):
    idx = ends[:, None] + np.arange(-seq_length + 1, 1)[None, :]
    x = values[idx].astype(np.float32)
    step_index = (df["time"].to_numpy()[ends].astype("datetime64[m]").astype(np.int64) // 10)
    return WindowSet(x=x, y=targets.astype(np.float32), unit=seg[ends], end=step_index,
                     is_last=np.zeros(len(ends), bool), censored=np.zeros(len(ends), bool))


def subsample(ws, n_max, seed):
    if n_max is None or len(ws) <= n_max:
        return ws
    rng = np.random.default_rng(seed)
    return ws.subset(np.sort(rng.choice(len(ws), size=n_max, replace=False)))


def turbine_constants(static_csv):
    st = pd.read_csv(static_csv, encoding="utf-8-sig")
    from physics.wind_physics import hub_pressure
    z = float((st["Elevation (m)"] + st["Hub Height (m)"]).mean())
    return {"rated_power": float(st["Rated power (kW)"].iloc[0]), "rotor_diameter": float(st["Rotor Diameter (m)"].iloc[0]),
            "hub_elevation_m": z, "p_hub": float(hub_pressure(z)), "n_turbines": int(len(st)),
            "model": f"{st['Manufacturer'].iloc[0]} {st['Model'].iloc[0]}"}


def load_wind(config):
    seq_length, horizon = int(config["seq_length"]), int(config["horizon"])
    data_dir = config["data_dir"]
    consts = turbine_constants(os.path.join(data_dir, "raw", "Kelmarsh_WT_static.csv"))
    rated = consts["rated_power"]
    raw = pd.read_parquet(os.path.join(data_dir, "kelmarsh_10min.parquet"))
    events = pd.read_parquet(os.path.join(data_dir, "kelmarsh_status.parquet"))
    events = events.rename(columns={config["status_cols"]["start"]: "start", config["status_cols"]["end"]: "end",
                                    config["status_cols"]["kind"]: "kind"})
    events = prepare_events(events)

    periods = config["periods"]  # {"train": (start, end), "val": ..., "test": ...}
    channels = channel_frame(raw, config["wind_speed"])
    parts, counts = {}, {}
    for split, (start, end) in periods.items():
        df = channels[(channels["time"] >= start) & (channels["time"] < end)]
        df = complete_grid(df, start, end)
        valid, counts[split] = apply_filters(df, events, rated, config.get("f6"))
        seg = segments(df, valid)
        parts[split] = (df, valid, seg)

    df_tr, valid_tr, _ = parts["train"]
    mean = df_tr.loc[valid_tr, FEATURES].mean()
    std = df_tr.loc[valid_tr, FEATURES].std()

    sets, frames, offset = {}, {}, 0
    for split, (df, valid, seg) in parts.items():
        seg = np.where(seg >= 0, seg + offset, -1)          # unit ids unique across periods
        offset = int(seg.max()) + 1 if (seg >= 0).any() else offset
        values = ((df[FEATURES] - mean) / std).to_numpy(np.float32)
        ends, targets = windows_of(df, values, seg, seq_length, horizon)
        sets[split] = make_set(values, df, seg, ends, targets, seq_length)
        counts[split]["windows"] = int(len(ends))
        rows = df[valid].copy()
        rows[FEATURES] = values[valid]
        rows["Unit"] = seg[valid]
        rows["Cycle"] = rows["time"].to_numpy().astype("datetime64[m]").astype(np.int64) // 10
        frames[split] = rows[["Unit", "Cycle", "turbine", "time"] + FEATURES].reset_index(drop=True)

    train = subsample(sets["train"], config.get("max_train_windows"), seed=config.get("split_seed", 0))
    val = subsample(sets["val"], config.get("max_val_windows"), seed=config.get("split_seed", 0) + 1)
    test = sets["test"]
    return DatasetBundle(
        name=config["name"], feature_names=list(FEATURES), seq_length=seq_length, rul_cap=rated,
        train=train, val=val, test=test, prior=train, prior_val=val,
        df_train=frames["train"], df_val=frames["val"],
        meta={"dataset": "wind", "farm": "Kelmarsh", "turbine": consts, "horizon": horizon,
              "deltas": [float(d) for d in config["targets"]],
              "range_margin": float(config.get("range_margin", 0.0)),
              "periods": {k: [str(a), str(b)] for k, (a, b) in periods.items()},
              "wind_speed": config["wind_speed"], "filters": counts, "min_target": float("-inf"),
              "windows_before_subsampling": {k: int(len(v)) for k, v in sets.items()},
              "feature_mean": {f: float(mean[f]) for f in FEATURES}, "feature_std": {f: float(std[f]) for f in FEATURES},
              "target_unit": "kW"},
    )
