"""First-principles constraint families.

Each relation encodes a physical law whose *functional form* is fixed by
physics and whose few coefficients are estimated on the training units; the
held-out fit on the validation units is reported. A relation returns a
non-negative value per window, which the registry calibrates like every other
family (physics/constraints.py).

gaspath  (C-MAPSS)  Linearized gas-path analysis (Urban, 1972). Sensor
         deviations are driven by the health parameters (flow capacity and
         efficiency) of the degraded components, dy = H dh, so they lie in a
         subspace whose dimension is 2 x (number of degraded components):
         2 for FD001/FD002 (HPC), 4 for FD003/FD004 (HPC and fan) (Saxena et
         al., 2008). The span of H is estimated by least squares (principal
         directions of the training units). Value: mean over time of the
         squared deviation outside that subspace, per channel.
health   (C-MAPSS)  Degradation of the health parameters is irreversible in a
         run-to-failure fleet: the health index (leading gas-path direction,
         oriented to increase toward failure) may not decrease over a window.
         Value: ReLU(-slope)^2.
sei      (battery)  Capacity fade and resistance growth share one cause,
         solid-electrolyte-interphase growth (loss of cyclable lithium and film
         resistance), so dRe = -k dQ with k > 0. Offset-free within a window:
         mean_t (Re_t - mean(Re) + k (Q_t - mean(Q)))^2.
paris    (synthetic) Integrated Paris law: u = a^(1 - m/2) is linear in the
         cumulative load term S_t = sum_k dsigma_k^m with a non-positive
         slope. Value: noise-normalized residual of that line fitted per
         window, plus a penalty on a positive slope (a crack cannot shrink).
compliance (synthetic) Strain = dsigma / E * (1 + beta (a/W)^2); E and beta
         fitted. Value: mean squared relative residual.
aero, control (wind turbines) Power conversion and rotor control; see
         physics/wind_physics.py.
"""

import numpy as np
import torch

DEGRADED_COMPONENTS = {"FD001": 1, "FD002": 1, "FD003": 2, "FD004": 2}


def _r2(y, yhat):
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else float("nan")


def _slope(series):
    """OLS slope along the last axis of a (..., T) tensor."""
    t = torch.arange(series.shape[-1], device=series.device, dtype=series.dtype)
    t = t - t.mean()
    return ((series - series.mean(dim=-1, keepdim=True)) * t).sum(-1) / (t ** 2).sum()


class GasPath:
    family = "gaspath"

    def __init__(self, mu, basis, rank, report=None):
        self.mu = np.asarray(mu, np.float32)
        self.basis = np.asarray(basis, np.float32)  # (rank, F) orthonormal rows
        self.rank = int(rank)
        self.report = report or {}

    @classmethod
    def fit(cls, train_rows, val_rows, rank):
        mu = train_rows.mean(axis=0)
        _, s, vt = np.linalg.svd(train_rows - mu, full_matrices=False)
        basis = vt[:rank]
        z = val_rows - mu
        recon = z @ basis.T @ basis
        report = {"rank": rank, "train_explained": float((s[:rank] ** 2).sum() / (s ** 2).sum()),
                  "heldout_r2": 1.0 - float(((z - recon) ** 2).sum() / (z ** 2).sum())}
        return cls(mu, basis, rank, report)

    def value(self, xf):
        """xf: (B, F, T)."""
        mu = torch.as_tensor(self.mu, device=xf.device, dtype=xf.dtype).view(1, -1, 1)
        V = torch.as_tensor(self.basis, device=xf.device, dtype=xf.dtype)
        z = xf - mu
        proj = torch.einsum("rf,bft->brt", V, z)
        resid = z - torch.einsum("rf,brt->bft", V, proj)
        return (resid ** 2).mean(dim=(1, 2))

    def to_dict(self):
        return {"type": "gaspath", "mu": self.mu.tolist(), "basis": self.basis.tolist(), "rank": self.rank,
                "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mu"], d["basis"], d["rank"], d.get("report"))


class HealthTrend:
    family = "health"

    def __init__(self, mu, direction, report=None):
        self.mu = np.asarray(mu, np.float32)
        self.direction = np.asarray(direction, np.float32)
        self.report = report or {}

    @classmethod
    def fit(cls, df_train, df_val, names, gaspath):
        v = gaspath.basis[0].astype(np.float64)

        def unit_slopes(df):
            out = []
            for _, g in df.groupby("Unit"):
                h = (g.sort_values("Cycle")[names].to_numpy() - gaspath.mu) @ v
                t = np.arange(len(h)) - (len(h) - 1) / 2
                out.append(float((t * (h - h.mean())).sum() / (t ** 2).sum()))
            return np.asarray(out)

        s = unit_slopes(df_train)
        sign = 1.0 if np.median(s) >= 0 else -1.0
        report = {"train_units_increasing": float((sign * s > 0).mean()),
                  "val_units_increasing": float((sign * unit_slopes(df_val) > 0).mean())}
        return cls(gaspath.mu, sign * v, report)

    def value(self, xf):
        mu = torch.as_tensor(self.mu, device=xf.device, dtype=xf.dtype).view(1, -1, 1)
        v = torch.as_tensor(self.direction, device=xf.device, dtype=xf.dtype)
        h = torch.einsum("f,bft->bt", v, xf - mu)
        return torch.relu(-_slope(h)) ** 2

    def to_dict(self):
        return {"type": "health", "mu": self.mu.tolist(), "direction": self.direction.tolist(), "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mu"], d["direction"], d.get("report"))


class SEICoupling:
    family = "sei"

    def __init__(self, i_q, i_r, k, report=None):
        self.i_q, self.i_r, self.k = int(i_q), int(i_r), float(k)
        self.report = report or {}

    @staticmethod
    def _centered(df, names, col):
        out = []
        for _, g in df.groupby("Unit"):
            v = g.sort_values("Cycle")[col].to_numpy(np.float64)
            out.append(v)
        return out

    @classmethod
    def fit(cls, df_train, df_val, names, window):
        i_q, i_r = names.index("Capacity"), names.index("Re")

        def pairs(df):
            dq, dr = [], []
            for _, g in df.groupby("Unit"):
                g = g.sort_values("Cycle")
                q, r = g["Capacity"].to_numpy(np.float64), g["Re"].to_numpy(np.float64)
                for s in range(0, len(q) - window + 1):
                    dq.append(q[s:s + window] - q[s:s + window].mean())
                    dr.append(r[s:s + window] - r[s:s + window].mean())
            return np.concatenate(dq), np.concatenate(dr)

        dq, dr = pairs(df_train)
        k = -float((dq * dr).sum() / (dq * dq).sum())
        if k <= 0:
            raise ValueError("SEI coupling has the wrong sign on the training cells")
        vq, vr = pairs(df_val)
        report = {"k_normalized": k, "train_r2": _r2(dr, -k * dq), "heldout_r2": _r2(vr, -k * vq)}
        return cls(i_q, i_r, k, report)

    def value(self, xf):
        q, r = xf[:, self.i_q, :], xf[:, self.i_r, :]
        res = (r - r.mean(dim=-1, keepdim=True)) + self.k * (q - q.mean(dim=-1, keepdim=True))
        return (res ** 2).mean(dim=-1)

    def to_dict(self):
        return {"type": "sei", "i_q": self.i_q, "i_r": self.i_r, "k": self.k, "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["i_q"], d["i_r"], d["k"], d.get("report"))


class _PhysicalUnits:
    """Differentiable map from normalized windows back to physical units (global z-score)."""

    def __init__(self, names, mean, std):
        self.names = list(names)
        self.mean = np.asarray([mean[n] for n in names], np.float32)
        self.std = np.asarray([std[n] for n in names], np.float32)

    def __call__(self, xf, name):
        i = self.names.index(name)
        return xf[:, i, :] * float(self.std[i]) + float(self.mean[i])


def paris_line(load, crack_mm, physics):
    """Per-window OLS of u = a^(1-m/2) on S_t = cumsum(load^m) (scaled). Returns (u, fit, slope, intercept)."""
    m = physics["m"]
    a = torch.clamp(crack_mm, min=0.05) / 1000.0
    u = a ** (1 - m / 2)
    s = torch.cumsum(torch.clamp(load, min=1.0) ** m, dim=-1) / 1e6
    s_c = s - s.mean(dim=-1, keepdim=True)
    u_c = u - u.mean(dim=-1, keepdim=True)
    slope = (s_c * u_c).sum(-1) / (s_c ** 2).sum(-1).clamp_min(1e-12)
    intercept = u.mean(-1) - slope * s.mean(-1)
    fit = intercept.unsqueeze(-1) + slope.unsqueeze(-1) * s
    return u, fit, slope, intercept, s


class ParisLaw:
    family = "paris"

    def __init__(self, names, mean, std, physics, slope_scale, report=None):
        self.names, self.physics = list(names), dict(physics)
        self.mean, self.std = dict(mean), dict(std)
        self.units = _PhysicalUnits(names, mean, std)
        self.slope_scale = float(slope_scale)
        self.report = report or {}

    def _parts(self, xf):
        load, crack = self.units(xf, "Load"), self.units(xf, "Crack")
        u, fit, slope, _, _ = paris_line(load, crack, self.physics)
        n = self.physics["noise"]
        a = torch.clamp(crack, min=0.05) / 1000.0
        m = self.physics["m"]
        sigma_a = (n["crack_rel"] * crack.abs() + n["crack_abs_mm"]) / 1000.0
        sigma_u = abs(1 - m / 2) * a ** (-m / 2) * sigma_a      # propagated measurement noise of u
        chi2 = (((u - fit) / sigma_u) ** 2).mean(-1)
        return chi2, slope

    @classmethod
    def fit(cls, names, mean, std, physics, val_windows):
        obj = cls(names, mean, std, physics, 1.0)
        with torch.no_grad():
            chi2, slope = obj._parts(torch.as_tensor(val_windows).transpose(1, 2))
        obj.slope_scale = float(max(slope.abs().median(), 1e-12))
        obj.report = {"val_chi2_median": float(chi2.median()), "val_frac_slope_nonpositive": float((slope <= 0).float().mean())}
        return obj

    def value(self, xf):
        chi2, slope = self._parts(xf)
        return chi2 + torch.relu(slope / self.slope_scale) ** 2

    def to_dict(self):
        return {"type": "paris", "names": self.names, "mean": self.mean, "std": self.std, "physics": self.physics,
                "slope_scale": self.slope_scale, "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["names"], d["mean"], d["std"], d["physics"], d["slope_scale"], d.get("report"))


class Compliance:
    family = "compliance"

    def __init__(self, names, mean, std, physics, inv_e, beta, report=None):
        self.names, self.physics = list(names), dict(physics)
        self.mean, self.std = dict(mean), dict(std)
        self.units = _PhysicalUnits(names, mean, std)
        self.inv_e, self.beta = float(inv_e), float(beta)
        self.report = report or {}

    @staticmethod
    def _design(df, physics):
        load, crack, strain = df["Load"].to_numpy(), df["Crack"].to_numpy(), df["Strain"].to_numpy()
        x1 = load * 1e6
        x2 = load * (crack / 1000.0 / physics["W_m"]) ** 2 * 1e6
        return np.stack([x1, x2], 1), strain

    @classmethod
    def fit(cls, names, mean, std, physics, df_train_raw, df_val_raw):
        X, y = cls._design(df_train_raw, physics)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)          # strain = (1/E) load + (beta/E) load (a/W)^2
        inv_e, beta = float(coef[0]), float(coef[1] / coef[0])
        Xv, yv = cls._design(df_val_raw, physics)
        report = {"E_mpa": 1.0 / inv_e, "beta": beta, "heldout_r2": _r2(yv, Xv @ coef)}
        return cls(names, mean, std, physics, inv_e, beta, report)

    def value(self, xf):
        load, crack, strain = self.units(xf, "Load"), self.units(xf, "Crack"), self.units(xf, "Strain")
        pred = self.inv_e * load * (1 + self.beta * (crack / 1000.0 / self.physics["W_m"]) ** 2) * 1e6
        return (((strain - pred) / pred.abs().clamp_min(1.0)) ** 2).mean(-1)

    def to_dict(self):
        return {"type": "compliance", "names": self.names, "mean": self.mean, "std": self.std, "physics": self.physics,
                "inv_e": self.inv_e, "beta": self.beta, "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["names"], d["mean"], d["std"], d["physics"], d["inv_e"], d["beta"], d.get("report"))


TYPES = {"gaspath": GasPath, "health": HealthTrend, "sei": SEICoupling, "paris": ParisLaw, "compliance": Compliance}


def relation_from_dict(d):
    if d["type"] in ("aero", "control"):
        from physics.wind_physics import TYPES as WIND_TYPES
        return WIND_TYPES[d["type"]].from_dict(d)
    return TYPES[d["type"]].from_dict(d)


def build_relations(bundle):
    """Physics relations for a data set (fitted on training units, checked on validation units)."""
    kind = bundle.meta["dataset"]
    names = bundle.feature_names
    if kind == "cmapss":
        rank = 2 * DEGRADED_COMPONENTS[bundle.meta["subset"]]
        gp = GasPath.fit(bundle.df_train[names].to_numpy(np.float64), bundle.df_val[names].to_numpy(np.float64), rank)
        return [gp, HealthTrend.fit(bundle.df_train, bundle.df_val, names, gp)]
    if kind == "battery":
        return [SEICoupling.fit(bundle.df_train, bundle.df_val, names, bundle.seq_length)]
    if kind == "paris":
        mean, std, phys = bundle.meta["feature_mean"], bundle.meta["feature_std"], bundle.meta["physics"]

        def raw(df):
            out = df.copy()
            for n in names:
                out[n] = df[n] * std[n] + mean[n]
            return out

        return [ParisLaw.fit(names, mean, std, phys, bundle.val.x),
                Compliance.fit(names, mean, std, phys, raw(bundle.df_train), raw(bundle.df_val))]
    if kind == "wind":
        from physics.wind_physics import build_wind_relations
        return build_wind_relations(bundle)
    return []
