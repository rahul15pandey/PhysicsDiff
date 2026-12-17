"""Evidence that AI4I 2020 carries no temporal degradation signal.

AI4I 2020 (Matzka, 2020) is synthetic: every row is drawn independently except
for the slowly drifting temperatures and the tool-wear counter. This script
quantifies that for the manuscript's negative-control note:

* lag-1 autocorrelation of each input within tool-life segments,
* correlation of each input with tool wear (which defines the RUL label),
* RMSE of a constant (training-mean) RUL predictor on held-out segments,
  for comparison with the LSTM used in the earlier submission (39.70 min).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

INPUTS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]"]
WEAR = "Tool wear [min]"


def segments(df):
    """Tool-life segments delimited by tool-wear resets."""
    reset = np.r_[0, (np.diff(df[WEAR].to_numpy()) < 0).cumsum()]
    return df.assign(Segment=reset)


def lag1(x):
    x = np.asarray(x, float)
    if len(x) < 3 or np.std(x[:-1]) == 0 or np.std(x[1:]) == 0:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join("data", "milling", "ai4i2020.csv"))
    parser.add_argument("--threshold", type=float, default=200.0)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--out", default=os.path.join("results_v2", "ai4i_negative_control.json"))
    args = parser.parse_args()

    df = segments(pd.read_csv(args.csv))
    df["RUL"] = np.maximum(0.0, args.threshold - df[WEAR])

    result = {"n_rows": int(len(df)), "n_segments": int(df["Segment"].nunique())}
    result["wear_increment_counts"] = {
        str(int(k)): int(v) for k, v in pd.Series(np.diff(df[WEAR])).value_counts().items() if k >= 0
    }
    result["lag1_autocorrelation_within_segments"] = {
        col: float(np.nanmedian([lag1(g[col]) for _, g in df.groupby("Segment") if len(g) > 10]))
        for col in INPUTS
    }
    result["correlation_with_tool_wear"] = {col: float(df[col].corr(df[WEAR])) for col in INPUTS}

    # Same construction as the earlier submission: 30-row windows inside a
    # tool-life segment, labeled with the RUL of the window's last row, and a
    # 75/25 split by segment. A constant predictor sets the chance level.
    seg_ids = np.array(sorted(df["Segment"].unique()))
    rng = np.random.default_rng(0)
    rng.shuffle(seg_ids)
    n_test = int(round(0.25 * len(seg_ids)))

    def window_labels(segment_ids):
        labels = []
        for _, g in df[df["Segment"].isin(segment_ids)].groupby("Segment"):
            labels.extend(g["RUL"].to_numpy()[args.window - 1:])
        return np.asarray(labels, float)

    train_y, test_y = window_labels(seg_ids[n_test:]), window_labels(seg_ids[:n_test])
    result["window_length"] = args.window
    result["n_test_windows"] = int(len(test_y))
    result["constant_predictor_test_rmse_min"] = float(np.sqrt(np.mean((test_y - train_y.mean()) ** 2)))
    result["previous_lstm_test_rmse_min"] = 39.70

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
