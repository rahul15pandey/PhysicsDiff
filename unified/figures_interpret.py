"""Interpretation figures (used by make_figures.py): what the counterfactuals change, and whether the
change they describe is physical.

fig_edit_maps     mean absolute edit |x' - x| per channel and time step (standardized units), i.e. where
                  in the window each method places its explanation, with the share of the edit carried by
                  the top tenth of the cells (a concentration measure: high = a few sensitive cells)
fig_power_shift   last-hour change of the recorded power of the wind counterfactuals against the change
                  that their edited wind implies through the power characteristic P*(v_n) of the
                  registry: a physical explanation lies on the diagonal (the power follows the wind),
                  a proxy edit on the vertical axis (more recorded power, same wind)
fig_faithfulness  gain claimed by the explained model against the gain of a physics-only check (the
                  reference forecaster on the wind farm, the Paris-law oracle on the synthetic fleet)

All use the stored candidates of generation seed 0 (results_v2/<exp>/benchmark/delta_<d>_cf_seed0.npz)
and the gains of the explained model stored with them; nothing is regenerated.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm

from configs.experiments import get_config, load_bundle
from figstyle import (AXIS, COLOR, INK, INK2, MARKER, METHODS, MUTED, OURS, SEQ_CMAP, SHADE, SHORT, TEXTW,
                      method_legend, method_title, row_label, save)
from physics.constraints import ConstraintRegistry
from physics.paris_oracle import build_oracle
from physics.wind_physics import WindReferenceForecaster

SHOWN = ["PhysDiffCF", "PhysVAE-CF", "Wachter-CF", "DiCE"]
CHANNEL_LABELS = {
    "Wind": ["wind speed", "wind s.d.", "rotor speed", "pitch", "power", "temperature"],
    # standard C-MAPSS sensor names
    "FD001": ["T24", "T30", "T50", "P30", "Nf", "Nc", "Ps30", "phi", "NRf", "NRc", "BPR", "htBleed", "W31", "W32"],
    "Paris": ["load $\\Delta\\sigma$", "crack", "strain", "AE"],
}
ROW_TITLE = {"Wind": "Wind farm\n$\\Delta=150$ kW", "FD001": "C-MAPSS FD001\n$\\Delta=20$ cycles",
             "Paris": "Synthetic fleet\n$\\Delta=20$ blocks"}
TIME_LABEL = {"Wind": "10-min step", "FD001": "cycle", "Paris": "load block"}


def _store(name, delta):
    cfg = get_config(name)
    bench = os.path.join(cfg["out_dir"], "benchmark")
    return (cfg, np.load(os.path.join(bench, f"delta_{delta:g}_cf_seed0.npz")),
            np.load(os.path.join(bench, f"delta_{delta:g}_metrics.npz")))


def _note(ax, text, x, y, ha="left", va="bottom"):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=7.0, color=INK, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))


# --------------------------------------------------------------------------- where the edits act
def fig_edit_maps(out):
    rows = [("Wind", 150.0), ("FD001", 20.0), ("Paris", 20.0)]
    fig = plt.figure(figsize=(TEXTW, 5.7))
    gs = fig.add_gridspec(len(rows), len(SHOWN) + 1, width_ratios=[1] * len(SHOWN) + [0.05],
                          height_ratios=[max(len(CHANNEL_LABELS[n]), 5) for n, _ in rows],
                          left=0.22, right=0.92, top=0.95, bottom=0.07, hspace=0.5, wspace=0.08)
    for r, (name, delta) in enumerate(rows):
        _, store, _ = _store(name, delta)
        q = store["query"].astype(np.float32)
        maps = {m: np.abs(store[m].astype(np.float32) - q[:, None]).mean(axis=(0, 1)).T for m in SHOWN}  # (F, T)
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=max(float(np.percentile(a, 99.5)) for a in maps.values()))
        for c, method in enumerate(SHOWN):
            ax = fig.add_subplot(gs[r, c])
            a = maps[method]
            im = ax.imshow(a, aspect="auto", cmap=SEQ_CMAP, norm=norm, interpolation="nearest")
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(AXIS)
                sp.set_linewidth(0.6)
            ax.set_yticks(range(a.shape[0]))
            ax.set_yticklabels(CHANNEL_LABELS[name] if c == 0 else [])
            ax.tick_params(axis="y", length=0 if c else 2)
            ax.set_xlabel(TIME_LABEL[name], labelpad=1.5)
            flat = np.sort(a.ravel())[::-1]
            top = flat[: max(1, flat.size // 10)].sum() / max(flat.sum(), 1e-12)
            _note(ax, f"top 10 %: {100 * top:.0f} %", 0.03, 0.04)
            if name == "Wind":  # the forecast is made at the end of the window; mark its last hour
                ax.axvline(a.shape[1] - 6.5, color=INK, lw=0.7, ls=(0, (2.5, 1.5)))
            if r == 0:
                method_title(ax, method)
            if c == 0:
                row_label(ax, ROW_TITLE[name], x=-0.95)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, -1]))
        cb.ax.tick_params(length=2, width=0.5)
        cb.outline.set_edgecolor(AXIS)
        cb.outline.set_linewidth(0.6)
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
        if r == 1:
            cb.set_label("mean $|x'-x|$ (std. units)", color=INK2)
    save(fig, out, "fig_edit_maps")


# --------------------------------------------------------------------------- wind: power explained by the wind
def fig_power_shift(agg, out, delta=150.0):
    """Last-hour change of the recorded power against the change that the edited wind implies through the
    power characteristic P*(v_n) of the registry, for every seed-0 candidate."""
    cfg, store, _ = _store("Wind", delta)
    bundle = load_bundle(cfg)
    names = bundle.feature_names
    mean = np.array([bundle.meta["feature_mean"][f] for f in names])
    std = np.array([bundle.meta["feature_std"][f] for f in names])
    reg = ConstraintRegistry.load(os.path.join(cfg["out_dir"], "models", "registry.json"))
    aero = next(r for r in reg.relations if r.family == "aero")
    iv, it, ip = names.index("WindSpeed"), names.index("AmbientTemp"), names.index("Power")

    def last_hour(x):
        """Mean over the last hour of P*(v_n) and of the recorded power, in kW."""
        raw = x[..., -6:, :].astype(np.float64) * std + mean
        vn = aero.normalized_speed(raw[..., iv], raw[..., it])
        return np.interp(vn, aero.centers, aero.curve).mean(-1), raw[..., ip].mean(-1)

    eq, pq = last_hour(store["query"])
    entry = agg["blocks"].get(f"Wind|{delta:g}", {}).get("methods", {})
    lim = (-200, 800)
    fig, axes = plt.subplots(1, len(SHOWN), figsize=(TEXTW, 2.05), sharey=True, sharex=True)
    for ax, method in zip(axes, SHOWN):
        e, p = last_hour(store[method])
        de, dp = (e - eq[:, None]).ravel(), (p - pq[:, None]).ravel()
        ax.plot(lim, lim, color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axvline(0.0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.scatter(np.clip(de, *lim), np.clip(dp, *lim), s=2.5, color=COLOR[method], alpha=0.5, lw=0, zorder=3,
                   rasterized=True)
        method_title(ax, method)
        if method in entry and "valid_physics" in entry[method]:
            _note(ax, f"reference-valid\n{100 * entry[method]['valid_physics']['mean']:.0f} %", 0.97, 0.04, ha="right")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xticks([0, 250, 500, 750])
        ax.set_yticks([0, 250, 500, 750])
    last = axes[-1]  # name the two signatures once, in the panel with free space
    last.text(780, 520, "power follows\nthe wind", ha="right", va="top", fontsize=7.0, color=INK2, fontstyle="italic")
    last.text(35, 780, "power at\nunchanged wind", ha="left", va="top", fontsize=7.0, color=INK2, fontstyle="italic")
    fig.supxlabel("Last-hour power change implied by the edited wind, $\\Delta P^*(v_n)$ [kW]", fontsize=7.5,
                  color=INK2, y=-0.07)
    axes[0].set_ylabel("Recorded last-hour\npower change $\\Delta P$ [kW]")
    fig.subplots_adjust(wspace=0.07)
    save(fig, out, "fig_power_shift")


# --------------------------------------------------------------------------- faithfulness to the physics
def _physical_gain(name, delta):
    """Model gain (stored) and physics-only gain of every seed-0 candidate, per method."""
    cfg, store, metrics = _store(name, delta)
    if name == "Wind":
        reg = ConstraintRegistry.load(os.path.join(cfg["out_dir"], "models", "registry.json"))
        check = WindReferenceForecaster(next(r for r in reg.relations if r.family == "aero"))
    else:
        check = build_oracle(load_bundle(cfg))
    base = check(torch.tensor(store["query"].astype(np.float32))).numpy()
    out = {}
    for method in METHODS:
        cf = store[method].astype(np.float32)                                  # (B, K, T, F)
        phys = np.stack([check(torch.tensor(cf[:, k])).numpy() - base for k in range(cf.shape[1])], axis=1)
        out[method] = (metrics[f"{method}|0|gain"].ravel(), phys.ravel())
    return out


def fig_faithfulness(out):
    panels = [("Wind", 150.0, "Forecast gain of the LSTM [kW]", "Gain of the physics reference\nforecaster [kW]",
               "Wind farm, $\\Delta=150$ kW"),
              ("Paris", 20.0, "Predicted RUL gain of the LSTM [blocks]", "RUL gain under the Paris-law\noracle [blocks]",
               "Synthetic fleet, $\\Delta=20$ blocks")]
    order = [m for m in METHODS if m not in OURS] + OURS                       # the framework's instances on top
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXTW, 2.95))
    for ax, (name, delta, xl, yl, title) in zip(axes, panels):
        gains = _physical_gain(name, delta)
        hi = 1.12 * max(np.percentile(np.concatenate(gains[m]), 90) for m in order)
        lo = -0.08 * hi
        ax.fill_between([delta, hi], delta, hi, color=SHADE, lw=0, zorder=0)
        ax.text(hi * 0.97, hi * 0.97, "valid for the model\nand for the physics", ha="right", va="top",
                fontsize=7.0, color=INK2, fontstyle="italic")
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(delta, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axvline(delta, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for method in order:
            g, p = gains[method]
            gx, px = np.median(g), np.median(p)
            ours = method in OURS
            ax.errorbar(gx, px, xerr=[[gx - np.percentile(g, 25)], [np.percentile(g, 75) - gx]],
                        yerr=[[px - np.percentile(p, 25)], [np.percentile(p, 75) - px]],
                        fmt=MARKER[method], ms=6.2 if ours else 5.0, color=COLOR[method], ecolor=COLOR[method],
                        elinewidth=0.8, capsize=0, mec="white", mew=0.6, zorder=5 if ours else 4,
                        label=SHORT[method])
        # the three input-space optimizers coincide near zero physical gain; name them once
        opt = [m for m in ("Wachter-CF", "DiCE", "Registry-CF") if m in gains]
        ox = max(np.median(gains[m][0]) for m in opt)
        ax.annotate("input-space\noptimizers", xy=(ox + 0.02 * hi, 0.03 * hi), xytext=(ox + 0.12 * hi, 0.12 * hi),
                    fontsize=7.0, color=INK2, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
    method_legend(fig, axes[0], loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.03), handletextpad=0.2,
                  columnspacing=0.9)
    fig.subplots_adjust(wspace=0.38, top=0.86)
    save(fig, out, "fig_faithfulness")

