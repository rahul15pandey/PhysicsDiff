"""How do the counterfactuals of each method raise the forecast power? (descriptive, pre-registered)

For the stored candidates of generation seed 0 (results_v2/<exp>/benchmark/delta_<d>_cf_seed0.npz),
the change of every channel over the last hour of the window (the six records before the
forecast hour), in physical units, averaged over queries and candidates, and the share of
candidates whose last-hour wind speed rises by more than 0.1 m/s. A forecast gain carried by the
physical driver shows up as a rise of wind speed with the rotor speed, pitch and power the turbine's
characteristics imply; a gain carried by a proxy channel (recent power or pitch) does not.

Usage: python analysis/wind_channel_changes.py [--experiments Wind,Wind@tree]
Writes results_v2/<exp>/channel_changes.json.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.experiments import get_config, load_bundle  # noqa: E402
from pipeline import save_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="Wind,Wind@tree")
    args = parser.parse_args()
    for name in args.experiments.split(","):
        cfg = get_config(name)
        b = load_bundle(get_config(cfg["models_from"]))
        std, names = b.meta["feature_std"], b.feature_names
        scale = np.asarray([std[n] for n in names])
        last = slice(-b.meta["horizon"], None)
        out = {}
        for delta in cfg["targets"]:
            path = os.path.join(cfg["out_dir"], "benchmark", f"delta_{delta:g}_cf_seed0.npz")
            if not os.path.exists(path):
                print(f"{name}: {path} missing")
                continue
            store = np.load(path)
            q = store["query"].astype(np.float64)                      # (B, T, F)
            out[str(delta)] = {}
            for method in [k for k in store.files if k != "query"]:
                cf = store[method].astype(np.float64)                  # (B, K, T, F)
                d = (cf[:, :, last, :] - q[:, None, last, :]).mean(axis=2) * scale  # (B, K, F) physical units
                res = {f"d_{n}": float(d[..., i].mean()) for i, n in enumerate(names)}
                res["share_wind_up"] = float((d[..., names.index("WindSpeed")] > 0.1).mean())
                res["share_power_up_wind_flat"] = float(((d[..., names.index("Power")] > 0.5 * delta)
                                                         & (np.abs(d[..., names.index("WindSpeed")]) <= 0.1)).mean())
                out[str(delta)][method] = res
                print(f"{name} delta={delta:g} {method:26s} dv {res['d_WindSpeed']:+.2f} m/s, dP {res['d_Power']:+.0f} kW, "
                      f"domega {res['d_RotorSpeed']:+.2f} rpm, dpitch {res['d_Pitch']:+.2f} deg, wind up {res['share_wind_up']:.2f}")
        save_json(out, os.path.join(cfg["out_dir"], "channel_changes.json"))


if __name__ == "__main__":
    main()
