"""Figures of the paper, generated from results_v2.

Style (figstyle.py): drawn at print width, one colour and marker per method in every figure,
text in ink colours, hairline grid, thin marks.

Usage: python make_figures.py [--out paper_out]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs.experiments import PAPER_OUT, RESULTS_ROOT, get_config, load_bundle
import figures_interpret
import figures_summary
from figstyle import COLOR, INK, METHODS, MUTED, ORDINAL4, SHORT, TEXTW, bold_ours, row_label, save, style
from pipeline import load_json

FAMILY_PREFIX = {"Wind": "Wind", "C-MAPSS": "FD", "Battery": "Battery"}
FAMILY_TITLE = {"Wind": "Wind farm", "C-MAPSS": "C-MAPSS", "Battery": "Batteries"}


def family_mean(agg, family, metric, method):
    """Mean over the main blocks of a family; the explained-model variants ('@') are excluded."""
    keys = [k for k in agg["blocks"] if k.startswith(FAMILY_PREFIX[family]) and "@" not in k]
    vals = [agg["blocks"][k]["methods"][method][metric]["mean"] for k in keys
            if method in agg["blocks"][k]["methods"] and metric in agg["blocks"][k]["methods"][method]]
    return float(np.mean(vals)) if vals else np.nan


# --------------------------------------------------------------------------- validators
def fig_validators(agg, out):
    # ordered from the explained model to the least related validator: an ordinal ramp, light to dark
    validators = [("valid", "LSTM $f$ (explained)"), ("valid_gru", "GRU (same family)"),
                  ("critic_valid", "CNN $h$ (tuning critic)"), ("independent_valid", "Trees $g$ (independent)")]
    families = [f for f in ("Wind", "C-MAPSS", "Battery") if any(k.startswith(FAMILY_PREFIX[f]) for k in agg["blocks"])]
    fig, axes = plt.subplots(1, len(families), figsize=(TEXTW, 2.25), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(METHODS))
    width = 0.2
    for ax, family in zip(axes, families):
        for j, (metric, label) in enumerate(validators):
            vals = [family_mean(agg, family, metric, m) for m in METHODS]
            ax.bar(x + (j - 1.5) * width, vals, width, color=ORDINAL4[j], label=label, edgecolor="white",
                   linewidth=0.35, zorder=3)
        ax.axvline(1.5, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=2)   # framework | baselines
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=40, ha="right", rotation_mode="anchor")
        bold_ours(ax.get_xticklabels())
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="x", visible=False)
        ax.set_title(FAMILY_TITLE[family])
    axes[0].set_ylabel("Validity rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), handlelength=1.0)
    fig.subplots_adjust(wspace=0.08, top=0.84)
    save(fig, out, "fig_validators")


# --------------------------------------------------------------------------- trajectories
def _physical(cfg, bundle, x):
    """Back to physical units: per-regime for C-MAPSS (single regime for FD001/FD003), global otherwise."""
    if cfg["dataset"] == "cmapss":
        norm = bundle.meta["normalizer"]
        return norm.inverse(x, np.zeros(x.shape[:-1], dtype=int))
    mean = np.array([bundle.meta["feature_mean"][f] for f in bundle.feature_names])
    std = np.array([bundle.meta["feature_std"][f] for f in bundle.feature_names])
    return x * std + mean


def fig_trajectories(out, seed=0):
    rows = [("Wind", 300.0, "Wind farm\n$\\Delta=300$ kW",
             [("WindSpeed", "wind speed [m/s]"), ("RotorSpeed", "rotor speed [rpm]"), ("Pitch", "pitch [°]"),
              ("Power", "power [kW]")]),
            ("FD001", 20.0, "C-MAPSS FD001\n$\\Delta=20$ cycles",
             [("Sensor4", "T50 [°R]"), ("Sensor11", "Ps30 [psia]"), ("Sensor12", "phi [pps/psi]")]),
            ("Battery-B0018", 10.0, "Battery B0018\n$\\Delta=10$ cycles",
             [("Capacity", "capacity [Ah]"), ("Re", "$R_e$ [mΩ]")]),
            ("Paris", 20.0, "Synthetic fleet\n$\\Delta=20$ blocks",
             [("Load", "load $\\Delta\\sigma$ [MPa]"), ("Crack", "crack length [mm]"), ("Strain", "strain [µε]")])]
    xlabel = {"Wind": "10-min step", "Paris": "load block"}
    shown = [("PhysDiffCF", "-"), ("PhysVAE-CF", "-"), ("Wachter-CF", "-"), ("NUN (retrieval)", (0, (3, 1.5)))]
    fig, axes = plt.subplots(len(rows), 4, figsize=(TEXTW, 5.9))
    for r, (name, delta, rlabel, channels) in enumerate(rows):
        cfg = get_config(name)
        path = os.path.join(cfg["out_dir"], "benchmark", f"delta_{delta:g}_cf_seed0.npz")
        for ax in axes[r, len(channels):]:
            ax.set_visible(False)
        if not os.path.exists(path):
            continue
        data = np.load(path)
        bundle = load_bundle(cfg)
        q = np.random.default_rng(seed).integers(len(data["query"]))  # chosen at random, not by outcome
        query = _physical(cfg, bundle, data["query"][q])
        t = np.arange(query.shape[0])
        for c, (channel, label) in enumerate(channels):
            ax = axes[r, c]
            j = bundle.feature_names.index(channel)
            scale = 1000.0 if channel == "Re" else 1.0          # resistance in milliohm keeps the tick labels short
            for method, ls in shown:
                cf = _physical(cfg, bundle, data[method][q, 0].astype(np.float32))
                ax.plot(t, scale * cf[:, j], color=COLOR[method], lw=0.95, ls=ls, label=SHORT[method], zorder=3)
            ax.plot(t, scale * query[:, j], color=INK, lw=1.4, label="Query", zorder=2)
            ax.set_title(label, fontweight="normal", fontsize=7.4)
            ax.set_xlabel(xlabel.get(name, "cycle"), fontsize=7.0, labelpad=1)
            ax.margins(x=0.02)
            ax.locator_params(axis="y", nbins=4)
        row_label(axes[r, 0], rlabel, x=-0.60)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = ["Query"] + [SHORT[m] for m, _ in shown]
    by = dict(zip(labels, handles))
    spare = axes[2, 2]                                   # the battery row has two free cells: the legend goes there
    spare.set_visible(True)
    spare.axis("off")
    leg = spare.legend([by[n] for n in order], order, loc="center left", ncol=1, bbox_to_anchor=(0.05, 0.5),
                       handlelength=2.2, labelspacing=0.7)
    for txt in leg.get_texts():
        txt.set_fontweight("bold" if txt.get_text() in ("PhysDiffCF", "PhysVAE-CF") else "normal")
    fig.subplots_adjust(left=0.15, wspace=0.45, hspace=0.72, top=0.97)
    save(fig, out, "fig_trajectories")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=PAPER_OUT, help="output folder; the figures go to <out>/figures")
    out = os.path.join(parser.parse_args().out, "figures")
    style()
    agg = load_json(os.path.join(RESULTS_ROOT, "aggregate.json"))
    figures_summary.fig_tradeoff(agg, out)
    figures_summary.fig_registry_contribution(agg, out)
    fig_validators(agg, out)
    fig_trajectories(out)
    figures_interpret.fig_edit_maps(out)
    figures_interpret.fig_power_shift(agg, out)
    figures_interpret.fig_faithfulness(out)


if __name__ == "__main__":
    main()
