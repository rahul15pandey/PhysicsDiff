"""Data audit of the Kelmarsh SCADA data before the pre-registration (training and validation periods only).

Nothing after AUDIT_END (the start of the test period) is read. The audit fixes the choices that the
pre-registration records: the definition of the wind-speed channel, the start of the training period,
whether the control-signature curtailment rule F6 is needed, and how strict the physics registry is.

Reports:
  * monthly availability of the signals (share of records with a value);
  * monthly median difference between the main wind-speed column and the mean of the two anemometers;
  * filter counts and window counts per period for both wind-speed definitions;
  * the share of valid records per month and the distribution of the target;
  * the power-conversion and rotor-control fits (training period) with held-out fits (validation period);
  * the edit sensitivity of a registry built from the training and validation periods (no SINDy).

Usage: python analysis/wind_audit.py
Writes results_v2/wind_audit.json.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.experiments import RESULTS_ROOT, get_config  # noqa: E402
from datasets import wind_loader as W  # noqa: E402
from physics.constraints import ConstraintRegistry  # noqa: E402
from physics.wind_physics import build_wind_relations, edit_sensitivity  # noqa: E402
from pipeline import save_json  # noqa: E402

AUDIT_END = pd.Timestamp("2020-07-01")
SIGNALS = ["Wind speed (m/s)", "Wind speed Sensor 1 (m/s)", "Wind speed Sensor 2 (m/s)", "Power (kW)",
           "Rotor speed (RPM)", "Blade angle (pitch position) A (°)", "Nacelle ambient temperature (°C)",
           "Turbine Power setpoint (kW)", "Lost Production to Curtailment (Total) (kWh)"]


def prepared(cfg, wind_speed, periods):
    raw = pd.read_parquet(os.path.join(cfg["data_dir"], "kelmarsh_10min.parquet"), filters=[("time", "<", AUDIT_END)])
    raw = raw.reset_index(drop=True)
    events = pd.read_parquet(os.path.join(cfg["data_dir"], "kelmarsh_status.parquet"))
    events = events.rename(columns={cfg["status_cols"]["start"]: "start", cfg["status_cols"]["end"]: "end",
                                    cfg["status_cols"]["kind"]: "kind"})
    events = W.prepare_events(events)
    events = events[events["start"] < AUDIT_END]
    channels = W.channel_frame(raw, wind_speed)
    return raw, events, channels


def main():
    cfg = get_config("Wind")
    periods = {k: v for k, v in cfg["periods"].items() if k != "test"}
    assert pd.Timestamp(periods["val"][1]) <= AUDIT_END
    consts = W.turbine_constants(os.path.join(cfg["data_dir"], "raw", "Kelmarsh_WT_static.csv"))
    rated = consts["rated_power"]
    out = {"audit_end": str(AUDIT_END), "turbine": consts}

    raw, events, _ = prepared(cfg, "main", periods)
    month = raw["time"].dt.to_period("M").astype(str)
    out["availability"] = {s: raw.groupby(month)[s].apply(lambda v: float(v.notna().mean())).to_dict()
                           for s in SIGNALS if s in raw.columns}
    diff = raw["Wind speed (m/s)"] - raw[["Wind speed Sensor 1 (m/s)", "Wind speed Sensor 2 (m/s)"]].mean(axis=1)
    out["main_minus_sensor_mean"] = diff.groupby(month).median().round(4).to_dict()
    out["main_vs_sensor_mean_corr"] = {
        m: float(np.corrcoef(g["Wind speed (m/s)"], g[["Wind speed Sensor 1 (m/s)", "Wind speed Sensor 2 (m/s)"]].mean(axis=1))[0, 1])
        for m, g in raw.dropna(subset=["Wind speed (m/s)", "Wind speed Sensor 1 (m/s)", "Wind speed Sensor 2 (m/s)"]).groupby(month)
        if len(g) > 100}

    out["filters"], parts = {}, {}
    for ws in ("sensor_mean", "main"):
        _, events_ws, channels = prepared(cfg, ws, periods)
        out["filters"][ws] = {}
        for split, (start, end) in periods.items():
            df = W.complete_grid(channels[(channels["time"] >= start) & (channels["time"] < end)], start, end)
            valid, counts = W.apply_filters(df, events_ws, rated, cfg["f6"])
            seg = W.segments(df, valid)
            ends, targets = W.windows_of(df, df[W.FEATURES].to_numpy(), seg, cfg["seq_length"], cfg["horizon"])
            counts["windows"] = int(len(ends))
            counts["target_quantiles_kw"] = np.quantile(targets, [0.1, 0.25, 0.5, 0.75, 0.9]).round(0).tolist()
            counts["valid_by_month"] = pd.Series(valid).groupby(df["time"].dt.to_period("M").astype(str).to_numpy()).mean().round(3).to_dict()
            out["filters"][ws][split] = counts
            if ws == cfg["wind_speed"]:
                parts[split] = (df, valid, seg)

    # physics fits and registry strictness with the pre-registered channel definition (train / validation only)
    df_tr, valid_tr, seg_tr = parts["train"]
    mean, std = df_tr.loc[valid_tr, W.FEATURES].mean(), df_tr.loc[valid_tr, W.FEATURES].std()
    frames, windows = {}, {}
    for split, (df, valid, seg) in parts.items():
        values = ((df[W.FEATURES] - mean) / std).to_numpy(np.float32)
        rows = df[valid].copy()
        rows[W.FEATURES] = values[valid]
        rows["Unit"], rows["Cycle"] = seg[valid], rows["time"].to_numpy().astype("datetime64[m]").astype(np.int64) // 10
        frames[split] = rows.reset_index(drop=True)
        ends, _ = W.windows_of(df, values, seg, cfg["seq_length"], cfg["horizon"])
        idx = ends[:, None] + np.arange(-cfg["seq_length"] + 1, 1)[None, :]
        windows[split] = values[idx]
    meta = {"feature_mean": {f: float(mean[f]) for f in W.FEATURES}, "feature_std": {f: float(std[f]) for f in W.FEATURES},
            "turbine": consts}
    bundle = SimpleNamespace(feature_names=list(W.FEATURES), meta=meta, df_train=frames["train"], df_val=frames["val"])
    relations = build_wind_relations(bundle)
    out["physics"] = [{"family": r.family, **r.report} for r in relations]
    rng = np.random.default_rng(1)
    val_x = windows["val"][np.sort(rng.choice(len(windows["val"]), size=min(10000, len(windows["val"])), replace=False))]
    reg = ConstraintRegistry.build(frames["train"], val_x, list(W.FEATURES), (), relations)
    out["registry_families"] = reg.families
    out["registry_trend"] = {W.FEATURES[i]: d for i, d in reg.trend.items()}
    with torch.no_grad():
        out["val_in_envelope"] = float(reg.in_envelope(torch.as_tensor(val_x)).float().mean())
    out["edit_sensitivity"] = edit_sensitivity(reg, val_x, list(W.FEATURES), meta["feature_mean"], meta["feature_std"],
                                               cfg["targets"], cfg["horizon"])
    save_json(out, os.path.join(RESULTS_ROOT, "wind_audit.json"))
    for ws, f in out["filters"].items():
        for split, c in f.items():
            print(ws, split, {k: v for k, v in c.items() if k != "valid_by_month"})
    print("physics:", out["physics"])
    print("families:", out["registry_families"], "trend:", out["registry_trend"], "val in envelope:", out["val_in_envelope"])
    for k, v in out["edit_sensitivity"].items():
        print(" ", k, v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
