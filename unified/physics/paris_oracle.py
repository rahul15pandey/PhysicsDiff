"""Physics oracle for the synthetic crack-growth fleet.

Given a window (normalized as in the data set), the integrated Paris law
u_t = u_0 - c * S_t (u = a^(1-m/2), S_t = cumulative load^m) is fitted by
least squares; the remaining life in blocks is the load needed to bring u from
its fitted end value to the critical value u_c = a_c^(1-m/2), divided by the
window's mean load term per block:

    RUL = (u_T - u_c) / (c * mean_t load_t^m),   capped at the RUL cap.

The oracle uses only the generating physics (m, a_c) and the window itself; it
shares no parameters with any learned model. A counterfactual is valid for the
oracle if it extends this physics-based RUL by at least delta, i.e. if the
edited window describes a crack that would really last longer under the
edited loading.
"""

import torch

from physics.first_principles import paris_line


class ParisOracle:
    def __init__(self, feature_names, mean, std, physics, cap):
        self.i_load = feature_names.index("Load")
        self.i_crack = feature_names.index("Crack")
        self.mean, self.std = mean, std
        self.physics, self.cap = physics, float(cap)

    def _raw(self, x, i, name):
        return x[..., i] * float(self.std[name]) + float(self.mean[name])

    @torch.no_grad()
    def __call__(self, x):
        """x: (N, T, F) normalized windows -> (N,) physics-based RUL in blocks."""
        load = self._raw(x, self.i_load, "Load")
        crack = self._raw(x, self.i_crack, "Crack")
        u, fit, slope, intercept, s = paris_line(load, crack, self.physics)
        m = self.physics["m"]
        u_c = (self.physics["a_c_mm"] / 1000.0) ** (1 - m / 2)
        u_end = fit[:, -1]
        rate = -slope * (torch.clamp(load, min=1.0) ** m).mean(-1) / 1e6   # decrease of u per block
        rul = (u_end - u_c) / rate.clamp_min(1e-12)
        rul = torch.where(rate > 0, rul, torch.full_like(rul, self.cap))
        return rul.clamp(0.0, self.cap)


def build_oracle(bundle):
    m = bundle.meta
    return ParisOracle(bundle.feature_names, m["feature_mean"], m["feature_std"], m["physics"], bundle.rul_cap)
