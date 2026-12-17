"""Synthetic fatigue-crack-growth fleet with known physics (Paris law).

Each unit is a cracked plate loaded in blocks of DN = 1000 cycles. Its crack
grows by the Paris law (Paris and Erdogan, 1963)

    da/dN = C (dK)^m,    dK = Y * dsigma * sqrt(pi * a),

with m = 3 (an aluminium-like exponent) and a unit-specific coefficient C
(material scatter). For constant load within a block the law integrates in
closed form: with u = a^(1 - m/2),

    u_{k+1} = u_k - (m/2 - 1) * C * (Y * dsigma_k * sqrt(pi))^m * DN.

A unit fails when a reaches a_c = 20 mm; RUL is counted in blocks and capped
at 125 as for C-MAPSS. Four channels are observed with noise:

    Load    stress range dsigma_k [MPa] (unit level times mission variability)
    Crack   crack length a [mm] (inspection / crack gauge)
    Strain  strain range [microstrain] = dsigma / E * (1 + beta (a / W)^2)
            (compliance grows with the crack)
    AE      acoustic-emission counts per block, proportional to the growth
            in the block, plus background

Because the generating physics is known, counterfactuals can be checked
against it (physics/paris_oracle.py) without any learned model.
"""

import numpy as np
import pandas as pd

from datasets.common import DatasetBundle, make_windows, split_units

FEATURES = ["Load", "Crack", "Strain", "AE"]
PHYSICS = {
    "m": 3.0, "Y": 1.12, "C0": 2.5e-11, "C_logsd": 0.2, "a_c_mm": 20.0, "DN": 1000.0,
    "E_mpa": 70e3, "W_m": 0.05, "beta": 2.0,
    "load_range": (90.0, 115.0), "load_cv": 0.08, "a0_range_mm": (0.5, 1.5),
    "noise": {"load": 0.005, "crack_rel": 0.03, "crack_abs_mm": 0.05, "strain": 0.005,
              "ae_rel": 0.1, "ae_abs": 2.0, "ae_gain_per_mm": 1e4},
}
N_TRAIN_UNITS, N_TEST_UNITS = 100, 100


def simulate_unit(rng, unit, p=PHYSICS, max_blocks=2000):
    m, Y, DN = p["m"], p["Y"], p["DN"]
    C = p["C0"] * np.exp(p["C_logsd"] * rng.standard_normal())
    level = rng.uniform(*p["load_range"])
    a = rng.uniform(*p["a0_range_mm"]) / 1000.0
    a_c = p["a_c_mm"] / 1000.0
    u_c = a_c ** (1 - m / 2)
    rows = []
    for k in range(max_blocks):
        ds = level * max(1.0 + p["load_cv"] * rng.standard_normal(), 0.5)
        u = a ** (1 - m / 2) - (m / 2 - 1) * C * (Y * ds * np.sqrt(np.pi)) ** m * DN
        a_next = u ** (1 / (1 - m / 2)) if u > u_c else a_c
        rows.append((k + 1, ds, a, a_next - a))
        a = a_next
        if a >= a_c:
            break
    n = p["noise"]
    cyc, ds, a_start, da = map(np.asarray, zip(*rows))
    a_end = a_start + da
    load = ds * (1 + n["load"] * rng.standard_normal(len(ds)))
    crack = a_end * 1000 * (1 + n["crack_rel"] * rng.standard_normal(len(ds))) + n["crack_abs_mm"] * rng.standard_normal(len(ds))
    strain = ds / p["E_mpa"] * (1 + p["beta"] * (a_end / p["W_m"]) ** 2) * 1e6 * (1 + n["strain"] * rng.standard_normal(len(ds)))
    ae = n["ae_gain_per_mm"] * da * 1000 * (1 + n["ae_rel"] * rng.standard_normal(len(ds))) + n["ae_abs"] * np.abs(rng.standard_normal(len(ds)))
    df = pd.DataFrame({"Unit": unit, "Cycle": cyc.astype(int), "Load": load, "Crack": crack, "Strain": strain, "AE": ae})
    df["RUL"] = (len(df) - df["Cycle"]).astype(np.float32)
    df.attrs["C"] = C
    df.attrs["level"] = level
    return df


def simulate_fleet(n_units, seed, first_unit=1):
    rng = np.random.default_rng(seed)
    frames, truth = [], {}
    for i in range(n_units):
        df = simulate_unit(rng, first_unit + i)
        truth[first_unit + i] = {"C": float(df.attrs["C"]), "level": float(df.attrs["level"]), "life_blocks": int(len(df))}
        frames.append(df)
    return pd.concat(frames, ignore_index=True), truth


def load_paris(config):
    cap = float(config.get("rul_cap", 125.0))
    seq_length = int(config.get("seq_length", 30))
    split_seed = int(config.get("split_seed", 0))
    df_train, truth_train = simulate_fleet(N_TRAIN_UNITS, seed=11)
    df_test, truth_test = simulate_fleet(N_TEST_UNITS, seed=22, first_unit=1001)
    for df in (df_train, df_test):
        df["RUL"] = np.minimum(df["RUL"], cap).astype(np.float32)

    train_units, val_units = split_units(df_train["Unit"].unique(), config.get("val_fraction", 0.2), split_seed)
    df_fit = df_train[df_train["Unit"].isin(train_units)]
    df_hold = df_train[df_train["Unit"].isin(val_units)]
    mean = df_fit[FEATURES].mean()
    std = df_fit[FEATURES].std()

    def norm(df):
        out = df.copy()
        out[FEATURES] = ((df[FEATURES] - mean) / std).astype(np.float32)
        return out

    df_fit_n, df_hold_n, df_test_n = norm(df_fit), norm(df_hold), norm(df_test)
    train = make_windows(df_fit_n, FEATURES, seq_length)
    val = make_windows(df_hold_n, FEATURES, seq_length)
    test = make_windows(df_test_n, FEATURES, seq_length)
    return DatasetBundle(
        name="Paris", feature_names=list(FEATURES), seq_length=seq_length, rul_cap=cap,
        train=train, val=val, test=test, prior=train, prior_val=val,
        df_train=df_fit_n.reset_index(drop=True), df_val=df_hold_n.reset_index(drop=True),
        meta={"dataset": "paris", "train_units": train_units, "val_units": val_units,
              "feature_mean": {f: float(mean[f]) for f in FEATURES}, "feature_std": {f: float(std[f]) for f in FEATURES},
              "physics": PHYSICS, "truth_test": truth_test,
              "life_blocks": {"train_mean": float(np.mean([t["life_blocks"] for t in truth_train.values()])),
                              "test_mean": float(np.mean([t["life_blocks"] for t in truth_test.values()]))}},
    )
