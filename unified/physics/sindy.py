"""Sparse identification of degradation dynamics (SINDy) with held-out selection.

For each target sensor s the model is ds/dt = Theta(z) xi, where z holds the
target and its most correlated sensors and Theta is a degree-2 polynomial
library. Derivatives come from a Savitzky-Golay filter; the *same* filter is
used inside the differentiable residual, so fitting and checking agree.

The STLSQ threshold is selected on validation units: the sparsest model whose
pooled held-out R^2 is within one standard error of the best. A model is only
used as a constraint if that held-out R^2 clears a pre-declared minimum.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import savgol_coeffs

THRESHOLDS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def sg_kernel(window, polyorder):
    """Coefficients c such that sum_i c_i * x[t-h+i] estimates dx/dt at t (dt = 1)."""
    return savgol_coeffs(window, polyorder, deriv=1, use="dot").astype(np.float64)


def sg_derivative_np(series, kernel):
    """Valid-region derivative of a 1-D series; length len(series) - len(kernel) + 1."""
    w = len(kernel)
    return np.array([np.dot(kernel, series[i:i + w]) for i in range(len(series) - w + 1)])


def library_terms(names):
    terms = [("1", ())]
    terms += [(n, (i,)) for i, n in enumerate(names)]
    for i in range(len(names)):
        for j in range(i, len(names)):
            label = f"{names[i]}^2" if i == j else f"{names[i]}*{names[j]}"
            terms.append((label, (i, j)))
    return terms


def library_np(z, terms):
    cols = [np.prod(z[:, list(idx)], axis=1) if idx else np.ones(len(z)) for _, idx in terms]
    return np.stack(cols, axis=1)


def stlsq(theta, y, threshold, ridge=1e-3, max_iter=25):
    """Sequentially thresholded ridge regression on column-standardized Theta."""
    scale = theta.std(axis=0)
    scale[scale < 1e-12] = 1.0
    a = theta / scale
    thr = threshold * max(float(np.std(y)), 1e-12)

    def solve(cols):
        sub = a[:, cols]
        return np.linalg.solve(sub.T @ sub + ridge * np.eye(sub.shape[1]), sub.T @ y)

    active = np.ones(a.shape[1], dtype=bool)
    coef = np.zeros(a.shape[1])
    for _ in range(max_iter):
        coef[:] = 0.0
        if not active.any():
            break
        coef[active] = solve(np.flatnonzero(active))
        new_active = np.abs(coef) >= thr
        if np.array_equal(new_active, active):
            break
        active = new_active
    coef[~active] = 0.0
    return coef / scale


def r2(y, yhat):
    ss = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else float("nan")


@dataclass
class SindyModel:
    target: str
    target_idx: int
    inputs: list
    input_idx: list
    terms: list
    coef: np.ndarray
    window: int
    polyorder: int
    threshold: float
    heldout_r2: float
    report: dict = field(default_factory=dict)

    @property
    def n_active(self):
        return int(np.count_nonzero(self.coef))

    def equation(self, digits=3):
        parts = [f"{c:+.{digits}f}*{name}" if name != "1" else f"{c:+.{digits}f}"
                 for (name, _), c in zip(self.terms, self.coef) if c != 0]
        return f"d{self.target}/dt = " + (" ".join(parts) if parts else "0")

    def residual(self, x):
        """x: (B, F, T) tensor -> (B, T - window + 1) residual of the SG derivative."""
        kernel = torch.as_tensor(sg_kernel(self.window, self.polyorder), dtype=x.dtype, device=x.device)
        target = x[:, self.target_idx:self.target_idx + 1, :]
        deriv = F.conv1d(target, kernel.view(1, 1, -1)).squeeze(1)
        h = self.window // 2
        z = x[:, self.input_idx, h:x.shape[-1] - h]  # (B, p, T')
        rhs = torch.zeros_like(deriv)
        for (_, idx), c in zip(self.terms, self.coef):
            if c == 0:
                continue
            term = torch.ones_like(deriv) if not idx else torch.prod(z[:, list(idx), :], dim=1)
            rhs = rhs + float(c) * term
        return deriv - rhs

    def to_dict(self):
        return {
            "target": self.target, "target_idx": self.target_idx, "inputs": self.inputs,
            "input_idx": self.input_idx, "terms": [[n, list(i)] for n, i in self.terms],
            "coef": self.coef.tolist(), "window": self.window, "polyorder": self.polyorder,
            "threshold": self.threshold, "heldout_r2": self.heldout_r2, "report": self.report,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["target"], d["target_idx"], d["inputs"], d["input_idx"],
                   [(n, tuple(i)) for n, i in d["terms"]], np.asarray(d["coef"], float),
                   d["window"], d["polyorder"], d["threshold"], d["heldout_r2"], d.get("report", {}))


def _design(df, feature_names, target, inputs, terms, kernel, unit_col="Unit", cycle_col="Cycle"):
    """Per-unit (Theta, dy/dt) pairs on the valid SG region."""
    t_idx = feature_names.index(target)
    in_idx = [feature_names.index(n) for n in inputs]
    h = len(kernel) // 2
    blocks = []
    for _, g in df.groupby(unit_col, sort=True):
        values = g.sort_values(cycle_col)[feature_names].to_numpy(np.float64)
        if len(values) < len(kernel) + 2:
            continue
        dy = sg_derivative_np(values[:, t_idx], kernel)
        z = values[h:len(values) - h][:, in_idx]
        blocks.append((library_np(z, terms), dy))
    return blocks


def fit_sindy(df_train, df_val, feature_names, target, n_inputs=5, window=7, polyorder=2,
              thresholds=THRESHOLDS, ridge=1e-3, min_r2=0.05):
    corr = df_train[feature_names].corr()[target].abs().drop(target).sort_values(ascending=False)
    inputs = [target] + corr.index[: max(0, n_inputs - 1)].tolist()
    terms = library_terms(inputs)
    kernel = sg_kernel(window, polyorder)

    train_blocks = _design(df_train, feature_names, target, inputs, terms, kernel)
    val_blocks = _design(df_val, feature_names, target, inputs, terms, kernel)
    theta = np.concatenate([b[0] for b in train_blocks])
    dy = np.concatenate([b[1] for b in train_blocks])
    val_theta = np.concatenate([b[0] for b in val_blocks])
    val_dy = np.concatenate([b[1] for b in val_blocks])

    rows = []
    for thr in thresholds:
        coef = stlsq(theta, dy, thr, ridge)
        per_unit = [r2(b[1], b[0] @ coef) for b in val_blocks if len(b[1]) > 2]
        rows.append({
            "threshold": thr,
            "n_active": int(np.count_nonzero(coef)),
            "train_r2": r2(dy, theta @ coef),
            "heldout_r2": r2(val_dy, val_theta @ coef),
            "heldout_r2_se": float(np.nanstd(per_unit) / np.sqrt(max(len(per_unit), 1))),
            "coef": coef,
        })

    best = max(rows, key=lambda r: r["heldout_r2"])
    eligible = [r for r in rows if r["heldout_r2"] >= best["heldout_r2"] - best["heldout_r2_se"]]
    chosen = max(eligible, key=lambda r: r["threshold"])
    model = SindyModel(
        target=target,
        target_idx=feature_names.index(target),
        inputs=inputs,
        input_idx=[feature_names.index(n) for n in inputs],
        terms=terms,
        coef=chosen["coef"],
        window=window,
        polyorder=polyorder,
        threshold=chosen["threshold"],
        heldout_r2=chosen["heldout_r2"],
        report={
            "library_size": len(terms),
            "candidates": [{k: v for k, v in r.items() if k != "coef"} for r in rows],
            "enabled": bool(chosen["heldout_r2"] >= min_r2),
            "min_r2": min_r2,
        },
    )
    return model


def fit_sindy_selected(df_train, df_val, feature_names, target, seq_length,
                       windows=(7, 11, 15, 21, 25), min_points=5, **kwargs):
    """Also select the Savitzky-Golay window on held-out units.

    Only windows that leave at least `min_points` residual points inside a
    length-`seq_length` counterfactual window are considered.
    """
    fits = [fit_sindy(df_train, df_val, feature_names, target, window=w, **kwargs)
            for w in windows if seq_length - w + 1 >= min_points]
    best = max(fits, key=lambda m: m.heldout_r2)
    best.report["window_candidates"] = {m.window: m.heldout_r2 for m in fits}
    return best
