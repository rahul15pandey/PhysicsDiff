"""Calibrated, differentiable constraint registry.

Four constraint families are discovered from the *training* units:

* range    - per-feature training min/max, checked at every time step;
* rate     - per-feature 99.5th percentile of |x_{t+1} - x_t|;
* trend    - degradation direction d_m in {-1, +1} for features whose
             per-unit OLS slope has the same sign in >= 85 % of units;
             checked through the OLS slope of the whole window (step-wise
             monotonicity is violated by real, noisy sensor data);
* dynamics - SINDy models that passed held-out selection (physics/sindy.py);
* physics  - first-principles relations (physics/first_principles.py), one
             family each: gas-path consistency and irreversible health
             degradation (C-MAPSS), SEI coupling of capacity fade and
             resistance growth (batteries), Paris law and compliance
             (synthetic crack growth).

Each family value c_f(x) >= 0 is calibrated on *validation* windows: the
tolerance tau_f is its q-quantile (default 0.99) and s_f its spread, so real
held-out windows lie inside the envelope by construction. The violation is

    phi(x) = sum_f ReLU(c_f(x) - tau_f) / s_f,

which is zero inside the envelope, so guidance never pushes realistic
trajectories toward over-smooth ones. All methods take windows as (B, T, F).
"""

import json

import numpy as np
import torch

from physics.first_principles import relation_from_dict
from physics.sindy import SindyModel

FAMILIES = ("range", "rate", "trend", "dynamics")


class ConstraintRegistry:
    def __init__(self, feature_names):
        self.feature_names = list(feature_names)
        self.lo = self.hi = self.max_rate = None
        self.trend = {}            # feature index -> direction (+1 / -1)
        self.sindy = []            # list of SindyModel
        self.relations = []        # first-principles relations
        self.tau = {}
        self.spread = {}
        self.families = []
        self.calibration = {}

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, df_train, val_windows, feature_names, sindy_models=(), relations=(), quantile=0.99,
              trend_consistency=0.85, rate_percentile=99.5, range_margin=0.0):
        reg = cls(feature_names)
        reg._discover(df_train, trend_consistency, rate_percentile)
        # channels that saturate at a physical stop (SCADA: pitch at fine pitch, rotor at rest) put real windows
        # exactly on the training bound; widening the range by a fraction of its width keeps excursions within
        # sensor accuracy inside (0 for every RUL data set)
        width = reg.hi - reg.lo
        reg.lo, reg.hi = reg.lo - np.float32(range_margin) * width, reg.hi + np.float32(range_margin) * width
        reg.sindy = [m for m in sindy_models if m.report.get("enabled", False)]
        reg.relations = list(relations)
        reg.families = [f for f in FAMILIES if f != "trend" or reg.trend]
        reg.families = [f for f in reg.families if f != "dynamics" or reg.sindy]
        reg.families += [r.family for r in reg.relations]
        reg._calibrate(val_windows, quantile)
        return reg

    def _discover(self, df, trend_consistency, rate_percentile):
        names = self.feature_names
        self.lo = df[names].min().to_numpy(np.float32)
        self.hi = df[names].max().to_numpy(np.float32)
        diffs = df.sort_values(["Unit", "Cycle"]).groupby("Unit")[names].diff().abs().dropna()
        self.max_rate = np.percentile(diffs.to_numpy(), rate_percentile, axis=0).astype(np.float32)

        slopes = []
        for _, g in df.groupby("Unit"):
            g = g.sort_values("Cycle")
            if len(g) < 15:
                continue
            t = np.arange(len(g), dtype=np.float64)
            t -= t.mean()
            slopes.append((t[:, None] * (g[names].to_numpy(np.float64) - g[names].mean().to_numpy())).sum(0) / (t ** 2).sum())
        slopes = np.asarray(slopes)
        pos, neg = (slopes > 1e-4).mean(axis=0), (slopes < -1e-4).mean(axis=0)
        self.trend = {i: (1 if pos[i] >= trend_consistency else -1)
                      for i in range(len(names)) if pos[i] >= trend_consistency or neg[i] >= trend_consistency}

    def _calibrate(self, val_windows, quantile):
        with torch.no_grad():
            values = self.family_values(torch.as_tensor(val_windows, dtype=torch.float32))
        for fam, v in values.items():
            v = v.numpy()
            self.tau[fam] = float(np.quantile(v, quantile))
            self.spread[fam] = float(max(np.std(v), 1e-3))
        self.calibration = {"quantile": quantile, "n_windows": int(len(val_windows))}

    # ------------------------------------------------------------- evaluation
    def family_values(self, x):
        """x: (B, T, F) tensor -> {family: (B,) tensor}."""
        xf = x.transpose(1, 2)  # (B, F, T)
        dev, dt = x.device, x.dtype
        out = {}
        lo = torch.as_tensor(self.lo, device=dev, dtype=dt).view(1, -1, 1)
        hi = torch.as_tensor(self.hi, device=dev, dtype=dt).view(1, -1, 1)
        out["range"] = (torch.relu(lo - xf) ** 2 + torch.relu(xf - hi) ** 2).mean(dim=(1, 2))

        step = (xf[..., 1:] - xf[..., :-1]).abs()
        rate = torch.as_tensor(self.max_rate, device=dev, dtype=dt).view(1, -1, 1)
        out["rate"] = (torch.relu(step - rate) ** 2).mean(dim=(1, 2))

        if self.trend:
            idx = torch.as_tensor(list(self.trend.keys()), device=dev)
            sign = torch.as_tensor(list(self.trend.values()), device=dev, dtype=dt)
            t = torch.arange(xf.shape[-1], device=dev, dtype=dt)
            t = t - t.mean()
            sel = xf[:, idx, :]
            slope = ((sel - sel.mean(dim=-1, keepdim=True)) * t).sum(-1) / (t ** 2).sum()
            out["trend"] = (torch.relu(-sign * slope) ** 2).mean(dim=1)

        if self.sindy:
            out["dynamics"] = sum((m.residual(xf) ** 2).mean(dim=1) for m in self.sindy)
        for r in self.relations:
            out[r.family] = r.value(xf)
        return out

    @property
    def physics_families(self):
        return [r.family for r in self.relations]

    def violation(self, x, per_family=False):
        values = self.family_values(x)
        parts = {f: torch.relu(values[f] - self.tau[f]) / self.spread[f] for f in self.families}
        total = sum(parts.values())
        return (total, parts) if per_family else total

    def family_flags(self, x):
        values = self.family_values(x)
        return {f: values[f] <= self.tau[f] for f in self.families}

    def in_envelope(self, x):
        flags = self.family_flags(x)
        return torch.stack(list(flags.values())).all(dim=0)

    # ---------------------------------------------------------------- persist
    def to_dict(self):
        return {
            "feature_names": self.feature_names,
            "lo": self.lo.tolist(), "hi": self.hi.tolist(), "max_rate": self.max_rate.tolist(),
            "trend": {self.feature_names[i]: d for i, d in self.trend.items()},
            "sindy": [m.to_dict() for m in self.sindy],
            "relations": [r.to_dict() for r in self.relations],
            "tau": self.tau, "spread": self.spread, "families": self.families,
            "calibration": self.calibration,
        }

    @classmethod
    def from_dict(cls, d):
        reg = cls(d["feature_names"])
        reg.lo = np.asarray(d["lo"], np.float32)
        reg.hi = np.asarray(d["hi"], np.float32)
        reg.max_rate = np.asarray(d["max_rate"], np.float32)
        reg.trend = {reg.feature_names.index(k): int(v) for k, v in d["trend"].items()}
        reg.sindy = [SindyModel.from_dict(m) for m in d["sindy"]]
        reg.relations = [relation_from_dict(r) for r in d.get("relations", [])]
        reg.tau, reg.spread = dict(d["tau"]), dict(d["spread"])
        reg.families, reg.calibration = list(d["families"]), dict(d.get("calibration", {}))
        return reg

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
