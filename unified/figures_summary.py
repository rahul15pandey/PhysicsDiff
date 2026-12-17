"""Summary figures of the benchmark (used by make_figures.py).

fig_tradeoff              robust VP against proximity at the larger requested change of every data set,
                          with 95 % cluster-bootstrap intervals
fig_registry_contribution each generator without and with the physics registry: robust VP, in-envelope rate
                          and the physics check that uses no learned model (oracle / reference forecaster)
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from configs.experiments import CMAPSS_SUBSETS, SYNTHETIC, WIND_FARMS, get_config
from figstyle import COLOR, MARKER, METHODS, MUTED, OURS, SHORT, TEXTW, save

DATASETS = WIND_FARMS + CMAPSS_SUBSETS + ["Battery"] + SYNTHETIC
NAME = {"Wind": "Wind farm", "Paris": "Synthetic fleet", "Battery": "Batteries"}


def _targets(block):
    return get_config(block if block != "Battery" else "Battery-B0005")["targets"]


def _unit(block):
    return " kW" if block in WIND_FARMS else ""


def fig_tradeoff(agg, out):
    blocks = [(b, max(_targets(b))) for b in DATASETS if f"{b}|{max(_targets(b)):g}" in agg["blocks"]]
    ncol = 4
    nrow = int(np.ceil((len(blocks) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXTW, 1.85 * nrow + 0.2), sharey=True)
    axes = axes.ravel()
    for ax, (block, delta) in zip(axes, blocks):
        entry = agg["blocks"][f"{block}|{delta:g}"]
        for m in METHODS[::-1]:
            r = entry["methods"][m]
            xv, yv = r["proximity"]["mean"], r["robust_vp"]["mean"]
            lo, hi = r["robust_vp"]["ci_lo"], r["robust_vp"]["ci_hi"]
            ours = m in OURS
            ax.errorbar(xv, yv, yerr=[[max(yv - lo, 0)], [max(hi - yv, 0)]], fmt=MARKER[m], ms=5.0 if ours else 4.0,
                        color=COLOR[m], ecolor=COLOR[m], elinewidth=0.8, capsize=0, mec="white", mew=0.5,
                        zorder=3 if ours else 2, label=SHORT[m])
        ax.set_title(f"{NAME.get(block, block)}\n$\\Delta$ = {delta:g}{_unit(block)}", fontweight="normal",
                     linespacing=1.15)
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0, 0.5, 1])
        ax.margins(x=0.15)
    for ax in axes[len(blocks):]:
        ax.axis("off")
    for i in range(0, len(axes), ncol):
        axes[i].set_ylabel("Robust VP")
    for ax in axes[:len(blocks)]:
        ax.set_xlabel("Proximity", labelpad=1)
    handles = [Line2D([], [], ls="none", marker=MARKER[m], color=COLOR[m], mec="white", mew=0.5,
                      ms=5.0 if m in OURS else 4.0, label=SHORT[m]) for m in METHODS]
    leg = axes[len(blocks)].legend(handles=handles, loc="center", ncol=1, handletextpad=0.3, labelspacing=0.35)
    for t in leg.get_texts():
        t.set_fontweight("bold" if t.get_text() in [SHORT[m] for m in OURS] else "normal")
    fig.subplots_adjust(hspace=0.85, wspace=0.12)
    save(fig, out, "fig_tradeoff")


PAIRS = [("Target-only (tuned)", "PhysDiffCF", "Diffusion"), ("VAE-CF", "PhysVAE-CF", "Latent search")]
DUMBBELL = {"Diffusion": "o", "Latent search": "s"}


def fig_registry_contribution(agg, out):
    rows = [(b, d) for b in DATASETS for d in sorted(_targets(b)) if f"{b}|{d:g}" in agg["blocks"]]
    panels = [("robust_vp", "Robust VP"), ("in_envelope", "In envelope"), ("physical", "Physics check")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 0.215 * len(rows) + 0.85), sharey=True)
    y0 = np.arange(len(rows))[::-1].astype(float)
    off = {"Diffusion": 0.17, "Latent search": -0.17}
    for ax, (metric, title) in zip(axes, panels):
        for i, (block, delta) in enumerate(rows):
            entry = agg["blocks"][f"{block}|{delta:g}"]["methods"]
            met = metric
            if metric == "physical":
                met = "valid_oracle" if block in SYNTHETIC else "valid_physics" if block in WIND_FARMS else None
                if met is None:
                    continue
            for base, full, gen in PAIRS:
                if full not in entry or met not in entry[full]:
                    continue
                y, b = y0[i] + off[gen], entry[full][met]["mean"]
                matched = "Target-only (DiME-style)"  # the ablation: PhysDiffCF's settings without the registry
                if gen == "Diffusion" and met in entry.get(matched, {}):
                    a = entry[matched][met]["mean"]
                    ax.plot([a, b], [y, y], color=COLOR[full], lw=0.7, ls=":", zorder=1)
                    ax.plot(a, y, marker="^", ms=4.0, mfc="white", mec=COLOR[full], mew=0.8, ls="none", zorder=3)
                if base in entry and met in entry[base]:
                    a = entry[base][met]["mean"]
                    ax.plot([a, b], [y, y], color=COLOR[full], lw=1.0, alpha=0.8, zorder=2)
                    ax.plot(a, y, marker=DUMBBELL[gen], ms=4.2, mfc="white", mec=COLOR[full], mew=0.9, ls="none", zorder=3)
                ax.plot(b, y, marker=DUMBBELL[gen], ms=4.2, color=COLOR[full], mec="white", mew=0.4, ls="none", zorder=4)
        ax.set_title(title, fontweight="normal")
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        for i in range(1, len(rows)):
            if rows[i][0] != rows[i - 1][0]:
                ax.axhline(y0[i] + 0.5, color=MUTED, lw=0.4, zorder=1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y0)
    axes[0].set_yticklabels([f"{NAME.get(b, b)}, $\\Delta$={d:g}{_unit(b)}" for b, d in rows])
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="none", marker="^", mfc="white", mec=COLOR["PhysDiffCF"], label="Target-only (matched)"),
               Line2D([], [], ls="none", marker="o", mfc="white", mec=COLOR["PhysDiffCF"], label="Target-only (tuned)"),
               Line2D([], [], ls="none", marker="o", color=COLOR["PhysDiffCF"], label="PhysDiffCF"),
               Line2D([], [], ls="none", marker="s", mfc="white", mec=COLOR["PhysVAE-CF"], label="VAE-CF"),
               Line2D([], [], ls="none", marker="s", color=COLOR["PhysVAE-CF"], label="PhysVAE-CF")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handletextpad=0.2,
               columnspacing=1.0)
    fig.subplots_adjust(wspace=0.12, top=1 - 0.52 / (0.215 * len(rows) + 0.85))
    save(fig, out, "fig_registry_contribution")
