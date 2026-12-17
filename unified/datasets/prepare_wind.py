"""Convert the Kelmarsh wind farm SCADA release into compact parquet files.

Source: Plumley, C. (2022). Kelmarsh wind farm data (v0.0.3). Zenodo.
doi:10.5281/zenodo.5841834, CC BY 4.0. Six Senvion MM92 turbines (2050 kW,
rotor diameter 92 m), 10-minute SCADA records 2016-2021.

The yearly zips are read in place (members are never extracted). Each turbine
data CSV has a block of '#' comment lines whose last one is the column header
('# Date and time, ...'); missing values are 'NaN'; the text is UTF-8. Only the columns needed by
the loader and the data audit are kept. The status (event) logs are kept
whole. A manifest records the SHA-256 of every input file, the rows per
turbine and year and the columns found, so the pre-registration can pin the
exact data.

This script imports nothing from the project; run it isolated, e.g.
    python -I datasets/prepare_wind.py --raw data/wind/raw --out data/wind --years 2017 2018 2019 2020 2021
"""

import argparse
import hashlib
import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

KEEP_PREFIXES = ("Wind speed", "Power", "Rotor speed", "Generator RPM", "Blade angle", "Nacelle ambient temperature",
                 "Turbine Power setpoint", "Potential power", "Lost Production", "Nacelle position", "Wind direction",
                 "Vane position", "Time-based", "Production-based", "Data Availability", "Available")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_member(zf, name):
    """Greenbyte CSV export: '#'-prefixed preamble, header line starting with '# Date and time' (or similar)."""
    data = zf.read(name)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    lines = text.splitlines()
    # data files: the header is the comment line '# Date and time,...'; status files: the first plain line
    header = next(i for i, line in enumerate(lines[:60])
                  if line.startswith("# Date and time") or (not line.startswith("#") and "," in line))
    preamble = lines[:header]
    df = pd.read_csv(io.StringIO("\n".join(lines[header:])), na_values=["NaN", "nan", ""], low_memory=False)
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    return df, preamble


def turbine_of(name):
    m = re.search(r"Kelmarsh_(\d)", os.path.basename(name))
    return int(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--years", nargs="+", type=int, required=True)
    args = p.parse_args()

    data, status, manifest = [], [], {"source": "doi:10.5281/zenodo.5841834 (v0.0.3), CC BY 4.0", "files": {},
                                      "members": {}, "columns": {}}
    for extra in ("Kelmarsh_WT_static.csv", "Kelmarsh_WT_dataSignalMapping.csv"):
        path = os.path.join(args.raw, extra)
        manifest["files"][extra] = {"sha256": sha256(path), "bytes": os.path.getsize(path)}
    for year in args.years:
        zips = [f for f in os.listdir(args.raw) if f.startswith(f"Kelmarsh_SCADA_{year}_") and f.endswith(".zip")]
        if len(zips) != 1:
            raise SystemExit(f"expected one SCADA zip for {year}, found {zips}")
        zpath = os.path.join(args.raw, zips[0])
        manifest["files"][zips[0]] = {"sha256": sha256(zpath), "bytes": os.path.getsize(zpath)}
        with zipfile.ZipFile(zpath) as zf:
            for name in sorted(zf.namelist()):
                base = os.path.basename(name)
                turbine = turbine_of(base)
                if not base.lower().endswith(".csv") or turbine is None:
                    continue
                df, preamble = read_member(zf, name)
                if base.startswith("Turbine_Data"):
                    time_col = df.columns[0]
                    keep = [c for c in df.columns[1:] if c.startswith(KEEP_PREFIXES)]
                    out = pd.DataFrame({"turbine": np.full(len(df), turbine, np.int8),
                                        "time": pd.to_datetime(df[time_col]),
                                        **{c: pd.to_numeric(df[c], errors="coerce").astype(np.float32) for c in keep}})
                    data.append(out)
                    manifest["columns"][f"{year}|{turbine}"] = list(df.columns)
                    kind, n, rng = "data", len(out), [str(out["time"].min()), str(out["time"].max())]
                elif base.startswith("Status"):
                    df.insert(0, "turbine", np.int8(turbine))
                    status.append(df.astype({c: str for c in df.columns if df[c].dtype == object}))
                    kind, n, rng = "status", len(df), None
                else:
                    continue
                manifest["members"][f"{zips[0]}/{name}"] = {"kind": kind, "turbine": turbine, "rows": int(n),
                                                            "time_range": rng, "preamble": preamble[:12]}
                print(f"{year} {kind} turbine {turbine}: {n} rows")

    os.makedirs(args.out, exist_ok=True)
    frame = pd.concat(data, ignore_index=True).sort_values(["turbine", "time"]).reset_index(drop=True)
    frame.to_parquet(os.path.join(args.out, "kelmarsh_10min.parquet"), index=False)
    events = pd.concat(status, ignore_index=True)
    events.to_parquet(os.path.join(args.out, "kelmarsh_status.parquet"), index=False)
    manifest["output"] = {
        "kelmarsh_10min.parquet": {"rows": int(len(frame)), "columns": list(frame.columns),
                                   "sha256": sha256(os.path.join(args.out, "kelmarsh_10min.parquet"))},
        "kelmarsh_status.parquet": {"rows": int(len(events)), "columns": list(events.columns),
                                    "sha256": sha256(os.path.join(args.out, "kelmarsh_status.parquet"))},
    }
    with open(os.path.join(args.out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=str)
    print(f"wrote {len(frame)} records and {len(events)} status events to {args.out}")


if __name__ == "__main__":
    main()
