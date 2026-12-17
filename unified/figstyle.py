"""Shared style of the paper's figures (make_figures.py, figures_interpret.py).

Every figure is drawn at the width at which it is printed (TEXTW, the text width of Springer's
sn-jnl class, 372 pt), so a 7.5 pt label prints at 7.5 pt; no text is smaller than 7 pt. One colour and one marker per method, used by every figure:
the framework's two instances and the two other generative/retrieval methods take the first four
slots of a categorical palette validated for colour-vision deficiency (blue, orange, aqua, yellow);
the three input-space optimizers are greys of different lightness. Markers carry identity as well,
so no figure relies on colour alone. Text is set in ink colours, never in a series colour.
"""

import os

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TEXTW = 372.0 / 72.27  # \linewidth of the manuscript in inches (sn-jnl, sn-basic): 5.15 in

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SHADE = "#e1e0d9", "#c3c2b7", "#f1f0ec"

OURS = ["PhysDiffCF", "PhysVAE-CF"]
METHODS = ["PhysDiffCF", "PhysVAE-CF", "VAE-CF", "NUN (retrieval)", "Registry-CF", "Wachter-CF", "DiCE"]
COLOR = {
    "PhysDiffCF": "#2a78d6",
    "PhysVAE-CF": "#eb6834",
    "VAE-CF": "#1baf7a",
    "NUN (retrieval)": "#eda100",
    "Registry-CF": "#3d3c39",
    "Wachter-CF": "#77766f",
    "DiCE": "#a9a8a1",
}
MARKER = {"PhysDiffCF": "o", "PhysVAE-CF": "X", "VAE-CF": "D", "NUN (retrieval)": "P",
          "Registry-CF": "s", "Wachter-CF": "v", "DiCE": "^"}
SHORT = {m: m for m in METHODS}
SHORT["NUN (retrieval)"] = "NUN"

# sequential (magnitude) and ordinal ramps: one hue, light to dark
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
ORDINAL4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.8, "axes.titleweight": "bold",
        "axes.titlepad": 4.0, "axes.labelsize": 7.5, "legend.fontsize": 7.2, "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0, "mathtext.fontset": "dejavusans",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.45,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "lines.linewidth": 1.1, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 100,
    })


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(out, f"{name}.pdf"))


def method_title(ax, method, **kw):
    """Panel title naming a method; the framework's instances in bold, all in ink."""
    ax.set_title(SHORT.get(method, method), fontweight="bold" if method in OURS else "normal", color=INK, **kw)


def bold_ours(labels):
    for t in labels:
        t.set_fontweight("bold" if t.get_text() in [SHORT[m] for m in OURS] else "normal")
        t.set_color(INK if t.get_text() in [SHORT[m] for m in OURS] else INK2)


def method_legend(target, axes_with_handles, **kw):
    """Legend of the methods in the shared order, on a figure or an axis."""
    handles, labels = axes_with_handles.get_legend_handles_labels()
    by = dict(zip(labels, handles))
    names = [SHORT[m] for m in METHODS if SHORT[m] in by]
    leg = target.legend([by[n] for n in names], names, **kw)
    for t in leg.get_texts():
        t.set_fontweight("bold" if t.get_text() in [SHORT[m] for m in OURS] else "normal")
    return leg


def row_label(ax, text, x=-0.30):
    ax.text(x, 0.5, text, transform=ax.transAxes, rotation=90, ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)
