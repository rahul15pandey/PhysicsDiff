"""First-principles families for wind turbines (Kelmarsh, Senvion MM92).

Physics fixes the structure of each relation; its characteristic curve is
estimated on the training period and checked on the validation period.

aero     Power conversion. A rotor of swept area A extracts P = 1/2 rho A Cp v^3
         from wind of speed v and air density rho, with Cp <= 16/27 (Betz).
         Under the turbine's controller Cp depends on the operating point only,
         so power is a function of the density-normalized wind speed
         v_n = v (rho / rho_0)^(1/3) (IEC 61400-12-1), capped at rated power.
         rho follows from the ideal-gas law with the nacelle ambient temperature
         and the standard-atmosphere pressure at hub elevation. The
         characteristic P*(v_n) is estimated by the method of bins (0.5 m/s) and
         made monotone (isotonic regression); its scale sigma_P(v_n) is the binned
         robust deviation (1.4826 MAD), floored at 1 % of rated power.
control  Rotor speed and pitch. While the turbine produces power, the controller
         tracks the optimal tip-speed ratio lambda* = omega R / v below rated
         rotor speed and pitches the blades to shed power above rated power, so
         rotor speed is a function of wind speed and pitch a function of v_n.
         The characteristics omega*(v) and beta*(v_n) are estimated by the method
         of bins on records with power above 2 % of rated power (scales floored
         at 0.2 rpm and 0.5 deg); idling records carry no control law and are
         weighted out smoothly.

Both families score a record by the robust (Cauchy) loss log(1 + r^2) of its
standardized residual r, and a window by the largest hourly trimmed mean: the
mean of the four smallest of the six record losses of an hour, maximized over
the hours of the window. Ten-minute records contain transients (start-ups,
gusts, short derating) in which a characteristic fails for one or two records,
so a law must hold in at least four of the six records of every hour; an hour
in which it fails throughout leaves the envelope. These choices were made on the
training and validation periods before any counterfactual was generated
(docs/wind_preregistration.md).

Also defined here: the physics reference forecaster used as a diagnostic
validator (persistence of the last 30 minutes of wind mapped through P*), and
the edit-sensitivity check of a registry (share of real validation windows
that leave the envelope under synthetic single-channel edits).
"""

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from physics.first_principles import _PhysicalUnits, _r2

R_D = 287.05            # specific gas constant of dry air, J/(kg K)
RHO0 = 1.225            # reference air density, kg/m^3
BETZ = 16.0 / 27.0
BIN = 0.5               # m/s
V_MAX = 26.0            # m/s
MIN_COUNT = 50          # records per bin
HOUR, KEEP = 6, 4       # records per hour; records of an hour that must obey the law
OPERATING = 0.02        # power above this fraction of rated power: the controller is active
FLOORS = {"power_frac": 0.01, "rotor_rpm": 0.2, "pitch_deg": 0.5}


def hub_pressure(z_m):
    """International Standard Atmosphere pressure (Pa) at altitude z_m."""
    return 101325.0 * (1.0 - 2.25577e-5 * z_m) ** 5.25588


def density(temp_c, p_hub):
    return p_hub / (R_D * (temp_c + 273.15))


def interp(x, xp, fp):
    """Piecewise-linear interpolation in torch, differentiable in x, constant beyond the end points."""
    xp = torch.as_tensor(xp, device=x.device, dtype=x.dtype)
    fp = torch.as_tensor(fp, device=x.device, dtype=x.dtype)
    xc = torch.maximum(torch.minimum(x, xp[-1]), xp[0])
    idx = torch.searchsorted(xp, xc.detach().contiguous(), right=True).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[idx - 1], xp[idx], fp[idx - 1], fp[idx]
    return y0 + (xc - x0) / (x1 - x0) * (y1 - y0)


def hourly_trimmed_max(loss):
    """(B, T) record losses -> (B,) largest over hours of the mean of the KEEP smallest of HOUR losses."""
    hours = loss.unfold(-1, HOUR, 1).sort(dim=-1).values[..., :KEEP]
    return hours.mean(-1).amax(-1)


def binned(x, y, edges=None, min_count=MIN_COUNT):
    """Method of bins: per bin the median x, the median y, the robust scale of y and the count."""
    edges = np.arange(0.0, V_MAX + BIN, BIN) if edges is None else edges
    idx = np.digitize(x, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        sel = idx == i
        if sel.sum() < min_count:
            continue
        yy = y[sel]
        m = float(np.median(yy))
        rows.append((float(np.median(x[sel])), m, 1.4826 * float(np.median(np.abs(yy - m))), int(sel.sum())))
    c, m, s, n = map(np.asarray, zip(*rows))
    return c, m, s, n


def _raw(df, names, mean, std):
    return {n: df[n].to_numpy(np.float64) * std[n] + mean[n] for n in names}


class PowerConversion:
    family = "aero"

    def __init__(self, names, mean, std, consts, centers, curve, scale, report=None):
        self.names, self.mean, self.std, self.consts = list(names), dict(mean), dict(std), dict(consts)
        self.units = _PhysicalUnits(names, mean, std)
        self.centers, self.curve, self.scale = (np.asarray(a, np.float64) for a in (centers, curve, scale))
        self.report = report or {}

    def normalized_speed(self, v, temp):
        rho = density(temp, self.consts["p_hub"])
        return v * (rho / RHO0) ** (1.0 / 3.0)

    @classmethod
    def fit(cls, names, mean, std, consts, df_train, df_val):
        tr, va = _raw(df_train, names, mean, std), _raw(df_val, names, mean, std)
        rated, area = consts["rated_power"], np.pi * (consts["rotor_diameter"] / 2) ** 2
        obj = cls(names, mean, std, consts, [0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
        vn_tr = obj.normalized_speed(tr["WindSpeed"], tr["AmbientTemp"])
        c, m, s, n = binned(vn_tr, tr["Power"])
        curve = np.minimum(IsotonicRegression(increasing=True).fit(c, m, sample_weight=n).predict(c), rated)
        scale = np.maximum(s, FLOORS["power_frac"] * rated)
        obj.centers, obj.curve, obj.scale = c, curve, scale

        vn_va = obj.normalized_speed(va["WindSpeed"], va["AmbientTemp"])
        kinetic = 0.5 * RHO0 * area * c ** 3 / 1000.0          # kW
        cp = np.where(c >= 4.0, curve / kinetic, np.nan)
        # constant-Cp law, reported only: P = min(rated, Cp 1/2 rho0 A v_n^3) above cut-in
        cut_in = float(c[np.argmax(curve > 0.01 * rated)])
        sel = (vn_tr >= cut_in) & (vn_tr <= 10.0)
        k = 0.5 * RHO0 * area * vn_tr[sel] ** 3 / 1000.0
        cp_const = float((k * tr["Power"][sel]).sum() / (k * k).sum())

        def const_law(vn):
            return np.where(vn >= cut_in, np.minimum(rated, cp_const * 0.5 * RHO0 * area * vn ** 3 / 1000.0), 0.0)

        obj.report = {
            "n_bins": int(len(c)), "train_r2": _r2(tr["Power"], np.interp(vn_tr, c, curve)),
            "heldout_r2": _r2(va["Power"], np.interp(vn_va, c, curve)), "cp_eff_max": float(np.nanmax(cp)),
            "betz_limit": BETZ, "cut_in_ms": cut_in, "rated_reached_ms": float(c[np.argmax(curve >= 0.99 * rated)]),
            "const_cp": cp_const, "const_cp_heldout_r2": _r2(va["Power"], const_law(vn_va)),
            "scale_median_kw": float(np.median(scale)), "p_hub_pa": consts["p_hub"],
        }
        return obj

    def expected(self, xf):
        """P*(v_n) per time step, (B, T) in kW, from normalized (B, F, T) windows."""
        v, temp = self.units(xf, "WindSpeed"), self.units(xf, "AmbientTemp")
        return interp(self.normalized_speed(v, temp), self.centers, self.curve)

    def value(self, xf):
        v, temp, power = self.units(xf, "WindSpeed"), self.units(xf, "AmbientTemp"), self.units(xf, "Power")
        vn = self.normalized_speed(v, temp)
        r = (power - interp(vn, self.centers, self.curve)) / interp(vn, self.centers, self.scale)
        return hourly_trimmed_max(torch.log1p(r ** 2))

    def to_dict(self):
        return {"type": "aero", "names": self.names, "mean": self.mean, "std": self.std, "consts": self.consts,
                "centers": self.centers.tolist(), "curve": self.curve.tolist(), "scale": self.scale.tolist(),
                "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["names"], d["mean"], d["std"], d["consts"], d["centers"], d["curve"], d["scale"], d.get("report"))


class RotorControl:
    family = "control"

    def __init__(self, names, mean, std, consts, omega, beta, report=None):
        self.names, self.mean, self.std, self.consts = list(names), dict(mean), dict(std), dict(consts)
        self.units = _PhysicalUnits(names, mean, std)
        self.omega = {k: np.asarray(v, np.float64) for k, v in omega.items()}   # centers (v), curve, scale
        self.beta = {k: np.asarray(v, np.float64) for k, v in beta.items()}     # centers (v_n), curve, scale
        self.report = report or {}

    @classmethod
    def fit(cls, names, mean, std, consts, df_train, df_val, aero):
        tr, va = _raw(df_train, names, mean, std), _raw(df_val, names, mean, std)
        rated = consts["rated_power"]
        op_tr, op_va = tr["Power"] > OPERATING * rated, va["Power"] > OPERATING * rated
        vn_tr = aero.normalized_speed(tr["WindSpeed"], tr["AmbientTemp"])
        vn_va = aero.normalized_speed(va["WindSpeed"], va["AmbientTemp"])
        co, mo, so, _ = binned(tr["WindSpeed"][op_tr], tr["RotorSpeed"][op_tr])
        cb, mb, sb, _ = binned(vn_tr[op_tr], tr["Pitch"][op_tr])
        omega = {"centers": co, "curve": mo, "scale": np.maximum(so, FLOORS["rotor_rpm"])}
        beta = {"centers": cb, "curve": mb, "scale": np.maximum(sb, FLOORS["pitch_deg"])}
        obj = cls(names, mean, std, consts, omega, beta)

        radius = consts["rotor_diameter"] / 2
        w_lo, w_hi = float(mo.min()), float(mo.max())
        track = (mo > w_lo + 0.5) & (mo < w_hi - 0.5) & (co >= 3.0)
        lam = mo[track] * 2 * np.pi / 60 * radius / co[track]
        lam_star = float(np.median(lam)) if track.any() else float("nan")

        def tsr_law(v):
            return np.clip(lam_star * v / radius * 60 / (2 * np.pi), w_lo, w_hi)

        v_op = va["WindSpeed"][op_va]
        obj.report = {
            "operating_share_val": float(op_va.mean()),
            "rotor_heldout_r2": _r2(va["RotorSpeed"][op_va], np.interp(v_op, co, mo)),
            "pitch_heldout_r2": _r2(va["Pitch"][op_va], np.interp(vn_va[op_va], cb, mb)),
            "lambda_star": lam_star, "rotor_min_rpm": w_lo, "rotor_max_rpm": w_hi,
            "tsr_law_heldout_r2": _r2(va["RotorSpeed"][op_va], tsr_law(v_op)),
        }
        return obj

    def expected(self, xf, aero):
        v, temp = self.units(xf, "WindSpeed"), self.units(xf, "AmbientTemp")
        vn = aero.normalized_speed(v, temp)
        return (interp(v, self.omega["centers"], self.omega["curve"]),
                interp(vn, self.beta["centers"], self.beta["curve"]))

    def value(self, xf):
        v, temp, power = self.units(xf, "WindSpeed"), self.units(xf, "AmbientTemp"), self.units(xf, "Power")
        omega, beta = self.units(xf, "RotorSpeed"), self.units(xf, "Pitch")
        vn = v * (density(temp, self.consts["p_hub"]) / RHO0) ** (1.0 / 3.0)
        r_o = (omega - interp(v, self.omega["centers"], self.omega["curve"])) / interp(v, self.omega["centers"], self.omega["scale"])
        r_b = (beta - interp(vn, self.beta["centers"], self.beta["curve"])) / interp(vn, self.beta["centers"], self.beta["scale"])
        rated = self.consts["rated_power"]
        active = torch.sigmoid((power - OPERATING * rated) / (0.005 * rated))
        return hourly_trimmed_max(active * 0.5 * (torch.log1p(r_o ** 2) + torch.log1p(r_b ** 2)))

    def to_dict(self):
        return {"type": "control", "names": self.names, "mean": self.mean, "std": self.std, "consts": self.consts,
                "omega": {k: v.tolist() for k, v in self.omega.items()},
                "beta": {k: v.tolist() for k, v in self.beta.items()}, "report": self.report}

    @classmethod
    def from_dict(cls, d):
        return cls(d["names"], d["mean"], d["std"], d["consts"], d["omega"], d["beta"], d.get("report"))


TYPES = {"aero": PowerConversion, "control": RotorControl}


def build_wind_relations(bundle):
    names, meta = bundle.feature_names, bundle.meta
    mean, std, consts = meta["feature_mean"], meta["feature_std"], meta["turbine"]
    aero = PowerConversion.fit(names, mean, std, consts, bundle.df_train, bundle.df_val)
    control = RotorControl.fit(names, mean, std, consts, bundle.df_train, bundle.df_val, aero)
    return [aero, control]


class WindReferenceForecaster:
    """Physics reference forecast of the next-hour mean power (kW): the power characteristic P*(v_n)
    applied to the last `last` records (persistence of the recent wind). Not a learned model; it shares
    the power-conversion law with the registry and serves only as a diagnostic validator."""

    def __init__(self, aero, last=3):
        self.aero, self.last = aero, int(last)

    def __call__(self, x):
        with torch.no_grad():
            return self.aero.expected(x.transpose(1, 2))[:, -self.last:].mean(-1)


def _invert(curve, centers, target):
    """Smallest v_n with P*(v_n) = target on the monotone characteristic (NaN where unreachable)."""
    keep = np.concatenate([[True], np.diff(curve) > 1e-9])
    c, p = curve[keep], centers[keep]
    out = np.interp(target, c, p)
    return np.where(target <= c.max(), out, np.nan)


def edit_sensitivity(registry, windows, names, mean, std, deltas, horizon=6, pitch_deg=5.0, rotor_rpm=1.5, n=2000,
                     seed=0):
    """Share of real windows that leave the envelope under synthetic edits of the last `horizon` records.

    Only windows whose last hour is in partial load (wind between cut-in + 1 m/s and the speed at which
    rated power is reached - 1 m/s, power below 90 % of rated) are edited: there, every law has room to move.
    Edits: power + delta (last hour; whole window), wind speed raised by what the power characteristic
    implies for + delta with power unchanged ("wind only"), wind, power, rotor speed and pitch moved
    together along the characteristics and kept within the training range of each channel ("consistent"),
    pitch + pitch_deg, rotor speed + rotor_rpm.
    """
    aero = next(r for r in registry.relations if r.family == "aero")
    control = next(r for r in registry.relations if r.family == "control")
    j = {k: names.index(k) for k in names}
    rated = aero.consts["rated_power"]

    def phys(x, k):
        return x[..., j[k]] * std[k] + mean[k]

    def bounds(k):
        return registry.lo[j[k]] * std[k] + mean[k], registry.hi[j[k]] * std[k] + mean[k]

    v_last, p_last = phys(windows[:, -horizon:], "WindSpeed"), phys(windows[:, -horizon:], "Power")
    partial = ((v_last >= aero.report["cut_in_ms"] + 1.0) & (v_last <= aero.report["rated_reached_ms"] - 1.0)
               & (p_last < 0.9 * rated)).all(axis=1)
    pool = np.flatnonzero(partial)
    rng = np.random.default_rng(seed)
    x0 = windows[np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))].astype(np.float64)

    def setp(x, k, value, sl):
        x[:, sl, j[k]] = (value[:, sl] - mean[k]) / std[k]

    def leave(x, mask):
        with torch.no_grad():
            flags = registry.family_flags(torch.as_tensor(x[mask], dtype=torch.float32))
        inside = torch.stack(list(flags.values())).all(dim=0)
        return {"n": int(mask.sum()), "leave_envelope": float(1 - inside.float().mean()) if mask.any() else None,
                **{f"leave_{f}": float(1 - v.float().mean()) for f, v in flags.items()}}

    out = {"n_windows": int(len(x0)), "partial_load_share": float(partial.mean()),
           "base": leave(x0, np.ones(len(x0), bool))}
    last = slice(x0.shape[1] - horizon, None)
    for delta in deltas:
        p = phys(x0, "Power")
        ok_last = (p[:, last] + delta <= rated).all(axis=1)
        ok_all = (p + delta <= rated).all(axis=1)
        x = x0.copy(); setp(x, "Power", p + delta, last); out[f"power_last|{delta:g}"] = leave(x, ok_last)
        x = x0.copy(); setp(x, "Power", p + delta, slice(None)); out[f"power_all|{delta:g}"] = leave(x, ok_all)

        v, temp = phys(x0, "WindSpeed"), phys(x0, "AmbientTemp")
        factor = (density(temp, aero.consts["p_hub"]) / RHO0) ** (1.0 / 3.0)
        vn = v * factor
        p_star = np.interp(vn, aero.centers, aero.curve)
        vn_new = _invert(aero.curve, aero.centers, p_star + delta)
        reach = np.isfinite(vn_new[:, last]).all(axis=1) & ok_last
        v_new = np.where(np.isfinite(vn_new), vn_new / factor, v)
        x = x0.copy(); setp(x, "WindSpeed", v_new, last); out[f"wind_only|{delta:g}"] = leave(x, reach)
        # consistent edit: wind, power, rotor speed and pitch moved together along the characteristics
        x = x0.copy()
        vn_c = np.where(np.isfinite(vn_new), vn_new, vn)
        changes = {
            "WindSpeed": v_new,
            "Power": p + np.interp(vn_c, aero.centers, aero.curve) - p_star,
            "RotorSpeed": phys(x0, "RotorSpeed") + np.interp(v_new, control.omega["centers"], control.omega["curve"])
            - np.interp(v, control.omega["centers"], control.omega["curve"]),
            "Pitch": phys(x0, "Pitch") + np.interp(vn_c, control.beta["centers"], control.beta["curve"])
            - np.interp(vn, control.beta["centers"], control.beta["curve"]),
        }
        for k, value in changes.items():
            setp(x, k, np.clip(value, *bounds(k)), last)
        out[f"consistent|{delta:g}"] = leave(x, reach)
    x = x0.copy(); setp(x, "Pitch", phys(x0, "Pitch") + pitch_deg, last)
    out[f"pitch|{pitch_deg:g}"] = leave(x, np.ones(len(x0), bool))
    x = x0.copy(); setp(x, "RotorSpeed", phys(x0, "RotorSpeed") + rotor_rpm, last)
    out[f"rotor|{rotor_rpm:g}"] = leave(x, np.ones(len(x0), bool))
    return out
