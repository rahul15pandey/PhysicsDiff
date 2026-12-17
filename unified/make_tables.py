"""Write the LaTeX tables of the paper from results_v2 (no number is typed by hand).

Usage: python make_tables.py [--out paper_out]
"""

import argparse
import os

import numpy as np

from configs.experiments import BATTERY_FOLDS, CMAPSS_SUBSETS, PAPER_OUT, RESULTS_ROOT, SYNTHETIC, VARIANTS, WIND_FARMS, get_config
from pipeline import (ABLATIONS, MAIN_METHODS, OURS, TARGET_ONLY_TUNED, TRANSFERRED, VARIANT_METHODS, load_json, model_dir,
                      params_path)
from make_numbers import sci
from tune_methods import GRIDS, PHYS_WEIGHTS, REGISTRY_WEIGHTS

# wind power forecasting first, then the RUL data sets
BLOCKS = WIND_FARMS + CMAPSS_SUBSETS + ["Battery"] + SYNTHETIC
RUL_BLOCKS = CMAPSS_SUBSETS + ["Battery"] + SYNTHETIC
SHORT = {"PhysDiffCF": "PhysDiffCF", "Wachter-CF": "Wachter-CF", "DiCE": "DiCE", "Registry-CF": "Registry-CF",
         "VAE-CF": "VAE-CF", "PhysVAE-CF": "PhysVAE-CF", "NUN (retrieval)": "NUN", "SDEdit (no guidance)": "No guidance",
         "Target-only (DiME-style)": "Target-only (matched)", "Constraint-only": "Constraint-only",
         "Symmetric MSE target": "Symmetric target loss", "Unanchored (rho=1)": r"Unanchored ($\rho=1$)",
         TRANSFERRED: r"\quad PhysDiffCF, transferred settings", TARGET_ONLY_TUNED: "Target-only (tuned)"}
# display order: the two instances of the framework first, then the baselines
DISPLAY = OURS + [m for m in MAIN_METHODS if m not in OURS]
VARIANT_DISPLAY = [m for m in DISPLAY if m in VARIANT_METHODS]


def fmt(x, digits=2):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{digits}f}"


def write(path, text):
    # shrink a table only when it is wider than the text block
    text = text.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}")
    text = text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", path)


def targets(block):
    return get_config("Battery-B0005" if block == "Battery" else block)["targets"]


def short_block(block):
    return block.replace("Battery", "Bat.")


def task_header(blocks):
    """Two-level header: task groups over the block columns (wind power forecasting, then RUL)."""
    wind = sum(1 for b, _ in blocks if b in WIND_FARMS)
    rul = len(blocks) - wind
    cells, rules, col = [], [], 2
    if wind:
        cells.append(rf"\multicolumn{{{wind}}}{{c}}{{Wind power (kW)}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + wind - 1}}}")
        col += wind
    if rul:
        cells.append(rf"\multicolumn{{{rul}}}{{c}}{{Remaining useful life (cycles; load blocks for Paris)}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + rul - 1}}}")
    return " & " + " & ".join(cells) + r" \\" + "\n" + "".join(rules)


# ------------------------------------------------------------------ predictors
def table_predictors(out):
    rows, ref_note = [], ""
    for name in WIND_FARMS:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        report = load_json(path)
        rep = report["predictor"]
        cells = ["Wind farm (kW)"]
        for model in ("lstm", "cnn", "tree", "gru"):
            t = rep[model]["test"]["all_windows"]
            cells += [fmt(t["rmse"], 0), "--"] if model == "lstm" else [fmt(t["rmse"], 0)]
        rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\midrule")
        ref = report.get("reference", {})
        if ref:
            ref_note = (f" For reference, persistence of the last hour's mean power attains "
                        f"{ref['persistence']['rmse']:.0f}\\,kW and the physics reference forecaster "
                        f"{ref['physics_reference']['rmse']:.0f}\\,kW.")
    for name in CMAPSS_SUBSETS:
        rep = load_json(os.path.join(model_dir(get_config(name)), "training_report.json"))["predictor"]
        cells = [name]
        for model in ("lstm", "cnn", "tree", "gru"):
            t = rep[model]["test"]["last_window"]
            cells += [fmt(t["rmse"]), fmt(t["score"], 0)] if model == "lstm" else [fmt(t["rmse"])]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for cell in BATTERY_FOLDS:
        rep = load_json(os.path.join(model_dir(get_config(f"Battery-{cell}")), "training_report.json"))["predictor"]
        cells = [f"Battery, test {cell}"]
        for model in ("lstm", "cnn", "tree", "gru"):
            t = rep[model]["test"]["all_windows"]
            cells += [fmt(t["rmse"]), "--"] if model == "lstm" else [fmt(t["rmse"])]
        rows.append(" & ".join(cells) + r" \\")
    for name in SYNTHETIC:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        rows.append(r"\midrule")
        rep = load_json(path)["predictor"]
        cells = ["Synthetic fleet"]
        for model in ("lstm", "cnn", "tree", "gru"):
            t = rep[model]["test"]["all_windows"]
            cells += [fmt(t["rmse"]), "--"] if model == "lstm" else [fmt(t["rmse"])]
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    write(os.path.join(out, "predictors.tex"), rf"""\begin{{table}}[!tbp]
\centering
\caption{{Test error of the explained predictor $f$ and of the three validators. Wind farm: all hourly test windows of the test period (RMSE of the next-hour mean power in kW).{ref_note} C-MAPSS: official last window of each test unit (RMSE in cycles and PHM08 score); batteries: all test windows of the held-out cell (RMSE in discharge cycles); synthetic fleet: all test windows (RMSE in load blocks).}}
\label{{tab:predictors}}
\small
\begin{{tabular}}{{lccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{LSTM $f$ (explained)}} & CNN $h$ (critic) & Trees $g$ (validator) & GRU (diagnostic) \\
\cmidrule(lr){{2-3}}
Data set & RMSE & Score & RMSE & RMSE & RMSE \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ registry
def physics_cell(physics):
    parts = []
    for p in physics:
        f = p["family"]
        if f == "gaspath":
            parts.append(f"gas path, $r={p['rank']}$ ($R^2={p['heldout_r2']:.2f}$)")
        elif f == "health":
            parts.append(f"health index rising in {100 * p['val_units_increasing']:.0f}\\,\\% of units")
        elif f == "sei":
            parts.append(f"SEI coupling ($R^2={p['heldout_r2']:.2f}$)")
        elif f == "paris":
            parts.append(f"Paris law (median $\\chi^2={p['val_chi2_median']:.2f}$)")
        elif f == "compliance":
            parts.append(f"compliance ($R^2={p['heldout_r2']:.3f}$; $E={p['E_mpa'] / 1000:.1f}$\\,GPa)")
        elif f == "aero":
            parts.append(f"power conversion ($R^2={p['heldout_r2']:.2f}$; $C_{{p,\\max}}={p['cp_eff_max']:.2f}$)")
        elif f == "control":
            parts.append(f"rotor speed and pitch ($R^2={p['rotor_heldout_r2']:.2f}$, ${p['pitch_heldout_r2']:.2f}$; "
                         f"$\\lambda^*={p['lambda_star']:.1f}$)")
    return "; ".join(parts) or "--"


def table_registry(out):
    rows = []
    for name in WIND_FARMS + CMAPSS_SUBSETS + [f"Battery-{c}" for c in BATTERY_FOLDS] + SYNTHETIC:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        rep = load_json(path)
        reg = rep["registry"]
        sindy = [s for s in rep["sindy"] if s["enabled"]]
        dyn = ", ".join(f"{s['target'].replace('Sensor', 'S')} ({s['heldout_r2']:.2f}; {s['n_active']} terms)" for s in sindy) or "none"
        best_rejected = max((s["heldout_r2"] for s in rep["sindy"] if not s["enabled"]), default=None)
        if not sindy and best_rejected is not None:
            dyn = f"none (best $R^2={best_rejected:.2f}$)"
        rows.append(f"{name} & {len(reg['trend_features'])} & {dyn} & {physics_cell(rep.get('physics', []))} & "
                    f"{100 * reg['real_in_envelope']['test']:.1f} \\\\")
    body = "\n".join(rows)
    write(os.path.join(out, "registry.tex"), rf"""\begin{{table}}[!tbp]
\centering
\caption{{Physics registry per data set: number of channels with a consistent trend; SINDy models that passed held-out validation (target channel, held-out $R^2$, active library terms out of 21); physics-motivated families with their fit on the validation units (wind farm: validation period); and the share of real test windows inside the calibrated envelope. In C-MAPSS, S4 is the total temperature at the low-pressure turbine outlet (T50), S11 the static pressure at the high-pressure compressor outlet (Ps30), and S12 the ratio of fuel flow to Ps30. ``None'' means that no SINDy model reached the held-out criterion $R^2\ge0.05$; SINDy was not fitted for the crack fleet, whose dynamics the Paris-law family already represents.}}
\label{{tab:registry}}
\footnotesize
\begin{{tabular}}{{lcp{{3.4cm}}p{{4.6cm}}c}}
\toprule
Data set & Trend channels & SINDy dynamics (held-out $R^2$; terms) & First-principles families (held-out fit) & Real windows in envelope (\%) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ main comparison
MAIN_METRICS = (("robust_vp", "Robust VP"), ("independent_valid", "Independent validity"),
                ("physics_ok", "Physics consistency"), ("valid_physics", "Reference validity"), ("proximity", "Proximity"))


def _best_cell(agg, key, metric, m, digits=2):
    """Formatted value, bold if it is the best of the main methods in this block (lowest for proximity)."""
    v = agg["blocks"][key]["methods"][m].get(metric, {}).get("mean")
    col = [agg["blocks"][key]["methods"][mm].get(metric, {}).get("mean") for mm in MAIN_METHODS]
    col = [c for c in col if c is not None]
    best = (min(col) if metric == "proximity" else max(col)) if col else None
    is_best = v is not None and m in MAIN_METHODS and fmt(v, digits) == fmt(best, digits)
    return (r"\textbf{" + fmt(v, digits) + "}") if is_best else fmt(v, digits)


def table_main(out, agg):
    """Panel (a): the wind farm, metrics x Delta as columns; panel (b): the RUL blocks as columns."""
    wind = [(b, d) for b in WIND_FARMS for d in targets(b) if f"{b}|{d:g}" in agg["blocks"]]
    rul = [(b, d) for b in RUL_BLOCKS for d in targets(b) if f"{b}|{d:g}" in agg["blocks"]]
    keys = [f"{b}|{d:g}" for b, d in wind + rul]
    shown = DISPLAY + ([TRANSFERRED] if all(TRANSFERRED in agg["blocks"][k]["methods"] for k in keys) else [])

    panels = []
    if wind:
        metrics = [m for m in MAIN_METRICS if any(m[0] in agg["blocks"][f"{b}|{d:g}"]["methods"]["PhysDiffCF"] for b, d in wind)]
        n = len(wind)
        groups = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{lbl}}}" for _, lbl in metrics)
        rules = "".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(metrics)))
        head = " & ".join([" & ".join(f"+{d:g}" for _, d in wind)] * len(metrics))
        rows = [f"{SHORT[m]} & " + " & ".join(_best_cell(agg, f"{b}|{d:g}", met, m) for met, _ in metrics for b, d in wind)
                + r" \\" for m in shown]
        panels.append(rf"""\textit{{(a) Wind farm: hour-ahead power forecasting, $\Delta$ in kW}}\\[2pt]
\begin{{tabular}}{{l{'c' * (n * len(metrics))}}}
\toprule
 & {groups} \\
{rules}
Method & {head} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}""")
    if rul:
        groups, rules, col = [], [], 2
        for blk in dict.fromkeys(b for b, _ in rul):  # dataset names over their Delta columns
            n = sum(1 for bb, _ in rul if bb == blk)
            groups.append(rf"\multicolumn{{{n}}}{{c}}{{{short_block(blk)}}}")
            rules.append(rf"\cmidrule(lr){{{col}-{col + n - 1}}}")
            col += n
        header = (" & " + " & ".join(groups) + r" \\" + "\n" + "".join(rules) + "\n"
                  + "Method & " + " & ".join(f"+{d:g}" for _, d in rul))
        rows = []
        for metric, label in [m for m in MAIN_METRICS if m[0] != "valid_physics"]:
            rows.append(rf"\multicolumn{{{len(rul) + 1}}}{{l}}{{\textit{{{label}}}}} \\")
            rows += [f"{SHORT[m]} & " + " & ".join(_best_cell(agg, f"{b}|{d:g}", metric, m) for b, d in rul) + r" \\"
                     for m in shown]
            rows.append(r"\midrule")
        panels.append(rf"""\textit{{(b) Remaining-useful-life prediction, $\Delta$ in cycles (load blocks for the synthetic fleet, Paris)}}\\[2pt]
\begin{{tabular}}{{l{'c' * len(rul)}}}
\toprule
{header} \\
\midrule
{chr(10).join(rows[:-1])}
\bottomrule
\end{{tabular}}""")

    ranks = agg["ranks"].get("robust_vp_by_dataset")
    rank_note = ""
    if ranks:
        rank_note = (f" Average robust-VP ranks over the {ranks['n_blocks']} datasets (scores averaged over $\\Delta$): "
                     + ", ".join(f"{SHORT[m]} {dict(zip(ranks['methods'], ranks['avg_rank']))[m]:.2f}" for m in DISPLAY)
                     + f" (Friedman $p={sci(ranks['friedman_p'])}$, Nemenyi CD $={ranks['nemenyi_cd']:.2f}$).")
    body = "\n\n\\medskip\n".join(panels)
    write(os.path.join(out, "main_results.tex"), rf"""\begin{{table*}}[!tbp]
\centering
\caption{{Test results for every dataset and requested change $\Delta$: rates over all candidates ($K=3$ per query, five seeds). Robust VP: valid for the explained LSTM and for the independent tree validator, and inside the calibrated envelope. Physics consistency: within the tolerance of every physics-motivated family. Reference validity (wind farm): the aerodynamic reference forecaster, which uses no learned model, predicts at least $\Delta$ more power. Battery: pooled over the three held-out cells, reachable queries only. NUN: an empty retrieval slot counts as invalid and is excluded from proximity. The transferred row uses PhysDiffCF settings selected on the other domains only. Best value per column in bold (lowest for proximity).{rank_note} Cluster-bootstrap intervals and paired tests are given in Online Resource~1.}}
\label{{tab:main}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
{body}
\end{{table*}}
""")


# ------------------------------------------------------------------ ablations
def table_ablation_compact(out, agg):
    """Paper version of the ablation table: robust VP per dataset (mean over Delta) and, averaged over the
    datasets, the in-envelope rate, independent validity and proximity."""
    variants = ["PhysDiffCF"] + ABLATIONS + [TARGET_ONLY_TUNED]
    blocks = [b for b in BLOCKS if any(f"{b}|{d:g}" in agg["blocks"] for d in targets(b))]
    keys = {b: [f"{b}|{d:g}" for d in targets(b) if f"{b}|{d:g}" in agg["blocks"]] for b in blocks}

    def mean(v, b, metric):
        return np.mean([agg["blocks"][k]["methods"][v][metric]["mean"] for k in keys[b]])

    rows = []
    for v in variants:
        if any(v not in agg["blocks"][k]["methods"] for b in blocks for k in keys[b]):
            continue
        per = [mean(v, b, "robust_vp") for b in blocks]
        avg = [np.mean([mean(v, b, m) for b in blocks]) for m in ("in_envelope", "independent_valid", "proximity")]
        if v == TARGET_ONLY_TUNED:
            rows.append(r"\midrule")  # the tuned baseline is set apart from the ablations
        rows.append(f"{SHORT[v]} & " + " & ".join(fmt(x) for x in per + avg) + r" \\")
        if v == "PhysDiffCF":
            rows.append(r"\midrule")
    head = " & ".join(short_block(b) for b in blocks)
    n = len(blocks)
    write(os.path.join(out, "ablation_compact.tex"), rf"""\begin{{table}}[!tbp]
\centering
\caption{{Ablations of PhysDiffCF. Each variant changes one component of the tuned method; the last row is target-guided diffusion tuned on its own grid, a baseline rather than an ablation. Robust VP per dataset and, averaged over the datasets, the in-envelope rate, independent validity and proximity; all values are means over both values of $\Delta$. Per-block values are given in Online Resource~1.}}
\label{{tab:ablation}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l{'c' * n}ccc}}
\toprule
 & \multicolumn{{{n}}}{{c}}{{Robust VP}} & \multicolumn{{3}}{{c}}{{Mean over datasets}} \\
\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{n + 4}}}
Variant & {head} & In env. & Indep. & Prox. \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_ablation(out, agg):
    variants = ["PhysDiffCF"] + ABLATIONS + [TARGET_ONLY_TUNED]
    metrics = (("robust_vp", "Robust VP"), ("vp", "VP"), ("valid", "Validity"), ("in_envelope", "In envelope"),
               ("independent_valid", "Indep. validity"), ("proximity", "Proximity"))
    rows = []
    for block in BLOCKS:
        keys = [f"{block}|{d:g}" for d in targets(block) if f"{block}|{d:g}" in agg["blocks"]]
        if not keys:
            continue
        rows.append(rf"\multicolumn{{{len(metrics) + 1}}}{{l}}{{\textit{{{block} (mean over $\Delta$)}}}} \\")
        for v in variants:
            if any(v not in agg["blocks"][k]["methods"] for k in keys):
                continue
            vals = [np.mean([agg["blocks"][k]["methods"][v][m]["mean"] for k in keys]) for m, _ in metrics]
            rows.append(f"{SHORT[v]} & " + " & ".join(fmt(x) for x in vals) + r" \\")
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    head = " & ".join(lbl for _, lbl in metrics)
    write(os.path.join(out, "ablation.tex"), rf"""\begin{{table}}[!tbp]
\centering
\caption{{Ablations: each variant changes one component of the tuned PhysDiffCF. The last row is target-guided diffusion tuned on its own grid (an independent baseline, not an ablation). Means over query windows, candidates, seeds and both values of $\Delta$.}}
\label{{tab:ablation_full}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l{'c' * len(metrics)}}}
\toprule
Variant & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ selected hyperparameters
def grid_values(method, key):
    """Values of one weight in the initial grid of tune_methods.py (before extend_grids.py)."""
    if method == "Registry-CF" and key == "lam_phys":
        return set(REGISTRY_WEIGHTS)
    if method == "PhysVAE-CF" and key == "lam_phys":
        return set(PHYS_WEIGHTS)
    return {g[key] for g in GRIDS[method]}


def cell(method, params, keys):
    """'a / b / mu' with a dagger on values reached only by the grid extension."""
    out = []
    for k in keys:
        mark = r"$^\dagger$" if k != "margin_frac" and params[k] not in grid_values(method, k) else ""
        out.append(f"{params[k]:g}{mark}")
    return " / ".join(out)


def table_selected(out):
    rows = []
    for name in WIND_FARMS + CMAPSS_SUBSETS + [f"Battery-{c}" for c in BATTERY_FOLDS] + SYNTHETIC:
        if not os.path.exists(params_path(get_config(name))):
            continue
        sel = load_json(params_path(get_config(name)))
        for d, m in sel.items():
            rows.append(f"{name} & {float(d):g}"
                        f" & {cell('PhysDiffCF', m['PhysDiffCF'], ('rho', 'lam_rul', 'lam_phys', 'margin_frac'))}"
                        f" & {cell('PhysVAE-CF', m['PhysVAE-CF'], ('lam_phys', 'margin_frac'))}"
                        f" & {cell('Wachter-CF', m['Wachter-CF'], ('lam0', 'margin_frac'))}"
                        f" & {cell('DiCE', m['DiCE'], ('lam_prox', 'margin_frac'))}"
                        f" & {cell('Registry-CF', m['Registry-CF'], ('lam_phys', 'margin_frac'))}"
                        f" & {cell('VAE-CF', m['VAE-CF'], ('lam_latent', 'latent_temp', 'margin_frac'))}"
                        f" & {cell(TARGET_ONLY_TUNED, m[TARGET_ONLY_TUNED], ('rho', 'lam_rul', 'margin_frac')) if TARGET_ONLY_TUNED in m else '--'} \\\\")
    body = "\n".join(rows)
    write(os.path.join(out, "selected_params.tex"), rf"""\begin{{table}}[!htbp]
\centering
\caption{{Hyperparameters selected on validation windows. PhysDiffCF: $\rho/\lambda_{{\text{{tgt}}}}/\lambda_{{\text{{con}}}}/\mu$; PhysVAE-CF: initial constraint weight$/\mu$ (latent settings inherited from VAE-CF); Wachter-CF: $\lambda_0/\mu$; DiCE: proximity weight$/\mu$; Registry-CF: constraint weight$/\mu$ ($\lambda_0$ inherited from Wachter-CF); VAE-CF: latent penalty$/$posterior temperature$/\mu$; target-guided diffusion tuned on its own grid: $\rho/\lambda_{{\text{{tgt}}}}/\mu$. $^\dagger$: value outside the initial grid, reached by the grid extension.}}
\label{{tab:selected}}
\scriptsize
\begin{{tabular}}{{lcccccccc}}
\toprule
Data set & $\Delta$ & PhysDiffCF & PhysVAE-CF & Wachter-CF & DiCE & Registry-CF & VAE-CF & Target only \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_extension(out):
    summary = load_json(os.path.join(RESULTS_ROOT, "extension_summary.json"))["validation"]
    rows = []
    n_rul = sum(len(targets(b)) for b in RUL_BLOCKS)
    for m in [m for m in DISPLAY if m in summary]:
        v = summary[m]
        test = v.get("test_mean_change_main")
        rows.append(f"{SHORT[m]} & {v['changed']} of {v['settings']} & {v['at_end']} & {100 * v['mean_gain']:.1f} & "
                    f"{100 * v['max_gain']:.1f} & {'--' if test is None else f'{100 * test:+.1f}'} \\\\")
    body = "\n".join(rows)
    write(os.path.join(out, "extension.tex"), rf"""\begin{{table}}[!htbp]
\centering
\caption{{Effect of extending the grids where a selected weight lay at an end (experiment--$\Delta$ settings of every method, including the explained-model variants). Gain: change of the critic-robust VP rate of the selected setting on validation windows [percentage points]; test change: mean change of the robust VP rate over the {n_rul} main RUL blocks, which were benchmarked before and after the extension [percentage points]; the wind experiments were benchmarked once, after the extension.}}
\label{{tab:extension}}
\footnotesize
\begin{{tabular}}{{lccccc}}
\toprule
Method & Selection changed & Still at an end & Mean gain & Max.\ gain & Test change \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ realism (C-MAPSS and synthetic fleet)
def table_realism(out, agg):
    blocks = [(b, d) for b in WIND_FARMS + CMAPSS_SUBSETS + SYNTHETIC for d in targets(b) if f"{b}|{d:g}" in agg["blocks"]]
    if not blocks:
        return
    header = " & ".join(f"{b} +{d:g}" for b, d in blocks)
    groups = task_header(blocks)
    rows = []
    for metric, label in (("discriminative", "Discriminative score (target-matched)"), ("knn_ratio", "Nearest-neighbour ratio")):
        rows.append(rf"\multicolumn{{{len(blocks) + 1}}}{{l}}{{\textit{{{label}}}}} \\")
        for m in DISPLAY:
            vals = []
            for b, d in blocks:
                v = agg["blocks"][f"{b}|{d:g}"]["methods"][m][metric]
                vals.append(fmt(v["mean"] if isinstance(v, dict) else v))
            rows.append(f"{SHORT[m]} & " + " & ".join(vals) + r" \\")
        if metric == "discriminative":
            ctrl = [fmt(agg["blocks"][f"{b}|{d:g}"].get("real_control_discriminative")) for b, d in blocks]
            rows.append(r"\textit{Real windows (training units)} & " + " & ".join(ctrl) + r" \\")
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    write(os.path.join(out, "realism.tex"), rf"""\begin{{table*}}[!tbp]
\centering
\caption{{Realism of the counterfactuals on the wind farm, C-MAPSS and the synthetic fleet. Discriminative score: $|a-0.5|$ for the balanced accuracy $a$ of a GRU classifier separating candidates from real test windows whose true target (next-hour power or RUL) is matched to the target $f(\vect{{x}})+\Delta$ (0: indistinguishable; 0.5: perfectly separable); the last row scores real windows of the training units (wind: training period) in the same way. Nearest-neighbour ratio: distance to the closest training window relative to that of real query windows (1: as close as real held-out data; 0 for NUN by construction, since its candidates are training windows).}}
\label{{tab:realism}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{l{'c' * len(blocks)}}}
\toprule
{groups}
Method & {header} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


# ------------------------------------------------------------------ synthetic fleet (physics oracle)
def table_oracle(out, agg):
    """Physical validity: the physics oracle of the synthetic fleet and the reference forecaster of the wind farm.

    One column group per block (physical validity, validity for g, robust VP), methods and ablations as rows."""
    keys = [f"{n}|{d:g}" for n in SYNTHETIC + WIND_FARMS for d in targets(n) if f"{n}|{d:g}" in agg["blocks"]]
    if not keys:
        return
    cols = (("phys", "Phys."), ("independent_valid", "Val.\\ $g$"), ("robust_vp", "Rob.\\ VP"))
    rows = []
    for m in DISPLAY + [TARGET_ONLY_TUNED] + ABLATIONS:
        if any(m not in agg["blocks"][k]["methods"] for k in keys):
            continue
        cells = []
        for k in keys:
            r = agg["blocks"][k]["methods"].get(m, {})
            phys = "valid_physics" if k.split("|")[0] in WIND_FARMS else "valid_oracle"
            cells += [fmt(r[phys if c == "phys" else c]["mean"]) if (phys if c == "phys" else c) in r else "--"
                      for c, _ in cols]
        rows.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
        if m == DISPLAY[-1]:
            rows.append(r"\midrule")
    n = len(cols)
    groups = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{'Wind' if k.startswith(tuple(WIND_FARMS)) else 'Fleet'}, $\Delta={k.split('|')[1]}$}}"
                        for k in keys)
    rules = "".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(keys)))
    head = " & ".join([" & ".join(lbl for _, lbl in cols)] * len(keys))
    body = "\n".join(rows)
    write(os.path.join(out, "oracle.tex"), rf"""\begin{{table*}}[!tbp]
\centering
\caption{{Physical validity (Phys.), checked without a learned model. Synthetic crack-growth fleet: the physics oracle, which uses only the Paris law, confirms that the edited window lasts at least $\Delta$ load blocks longer than the query (ground truth). Wind farm: the physics reference forecaster (the power characteristic applied to the wind of the last 30 minutes) forecasts at least $\Delta$\,kW more power for the edited window than for the query (a physics-based check, not ground truth). Val.\ $g$: validity for the independent tree validator; Rob.\ VP: robust VP. Methods above the line; below it, target-guided diffusion tuned on its own grid and the diffusion ablations.}}
\label{{tab:oracle}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l{'c' * (n * len(keys))}}}
\toprule
 & {groups} \\
{rules}
Method & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


# ------------------------------------------------------------------ model-agnostic study
def table_agnostic(out, agg):
    """Both extensions side by side, one block per data set and explained model."""
    cols = (("robust_vp", "Rob.\\ VP"), ("valid", "Val.\\ $f$"), ("independent_valid", "Val.\\ $g$"),
            ("physics_ok", "Phys."), ("proximity", "Prox."))
    names = {"cnn": "1D-CNN", "tree": "trees (black box)"}
    rows = []
    deltas_seen = None
    for v in VARIANTS:
        deltas = [d for d in get_config(v)["targets"] if f"{v}|{d:g}" in agg["blocks"]]
        if not deltas:
            continue
        deltas_seen = deltas
        base, model = v.split("@")
        ncol = 1 + len(cols) * len(deltas)
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{base}, explained model: {names[model]}}}}} \\")
        for m in VARIANT_DISPLAY:
            cells = []
            for d in deltas:
                r = agg["blocks"][f"{v}|{d:g}"]["methods"].get(m, {})
                cells += [fmt(r[c]["mean"]) if c in r else "--" for c, _ in cols]
            rows.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    if not rows:
        return
    body = "\n".join(rows[:-1])
    n = len(cols)
    groups = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{$\Delta={d:g}$}}" for d in deltas_seen)
    rules = "".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(deltas_seen)))
    head = " & ".join([" & ".join(lbl for _, lbl in cols)] * len(deltas_seen))
    write(os.path.join(out, "agnostic.tex"), rf"""\begin{{table}}[!tbp]
\centering
\caption{{Explaining other predictors with the same pipeline ($\Delta$ in cycles for C-MAPSS, load blocks for the synthetic fleet, kW for the wind farm). When the CNN is explained, the independent validator $g$ is the tree ensemble; when the tree ensemble is explained as a black box, gradients are replaced by the zeroth-order estimate of Eq.~(\mainref{{eq:zo}}) of the paper and $g$ is the LSTM. Rob.\ VP: robust VP; Val.\ $f$/$g$: validity for the explained model and for $g$; Phys.: physics consistency; Prox.: proximity.}}
\label{{tab:agnostic}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l{'c' * (n * len(deltas_seen))}}}
\toprule
 & {groups} \\
{rules}
Method & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ controlled timing run
def table_timing(out):
    path = os.path.join(RESULTS_ROOT, "timing.json")
    if not os.path.exists(path):
        return
    t = load_json(path)
    names = list(t["experiments"])
    label = {"Battery-B0005": "Battery (test B0005)", "Paris": "Synthetic fleet", "Wind": "Wind farm"}
    head = " & ".join(f"{label.get(n, n)}, $\\Delta={t['experiments'][n]['delta']:g}$" for n in names)
    rows = []
    for m in DISPLAY:
        secs = [t["experiments"][n]["methods"][m]["seconds_per_query"] for n in names]
        cells = ["$<$0.001" if v < 0.001 else f"{v:.3f}" for v in secs]
        rows.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
    queries = ", ".join(f"{t['experiments'][n]['n_queries']}" for n in names)
    body = "\n".join(rows)
    write(os.path.join(out, "timing.tex"), rf"""\begin{{table}}[!htbp]
\centering
\caption{{Wall-clock time per query in seconds on one {t['gpu']}. All methods were run in one process on the same queries ({queries} per data set, explained in one batch), after a warm-up call; means of {t['repeats']} runs with $K=3$ candidates.}}
\label{{tab:timing}}
\small
\begin{{tabular}}{{l{'c' * len(names)}}}
\toprule
Method & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------ effect of the registry per generator
REGISTRY_PAIRS = (("VAE-CF", "PhysVAE-CF"), (TARGET_ONLY_TUNED, "PhysDiffCF"))


def _p_holm(entry, ref, other, metric):
    for t in entry["tests"]:
        if t.get("reference", "PhysDiffCF") == ref and t["other"] == other and t["metric"] == metric:
            return t["p_holm"]
    return None


def table_registry_effect(out, agg):
    """The same generator without -> with the physics registry, per data set and extension."""
    metrics = (("robust_vp", "Robust VP"), ("in_envelope", "Envelope"), ("phys", "Phys.\\ valid."))
    keys = [f"{b}|{d:g}" for b in BLOCKS for d in targets(b) if f"{b}|{d:g}" in agg["blocks"]]
    rows = []
    for k in keys:
        entry = agg["blocks"][k]
        block, d = k.split("|")
        cells = [f"{short_block(block)} +{d}"]
        for base, ours in REGISTRY_PAIRS:
            for metric, _ in metrics:
                if metric == "phys":
                    metric = "valid_physics" if block in WIND_FARMS else "valid_oracle"
                a = entry["methods"].get(base, {}).get(metric, {}).get("mean")
                b = entry["methods"].get(ours, {}).get(metric, {}).get("mean")
                if a is None or b is None:
                    cells.append("--")
                    continue
                p = _p_holm(entry, ours, base, metric)
                star = "$^{*}$" if p is not None and p < 0.05 else ""
                cells.append(f"{fmt(a)} $\\to$ {fmt(b)}{star}")
        rows.append(" & ".join(cells) + r" \\")
    sub = " & ".join(lbl for _, lbl in metrics)
    body = "\n".join(rows)
    differ = []
    for b in BLOCKS:
        cfg = get_config("Battery-B0005" if b == "Battery" else b)
        names = [f"Battery-{c}" for c in BATTERY_FOLDS] if b == "Battery" else [b]
        selected = [load_json(params_path(get_config(n))) for n in names if os.path.exists(params_path(get_config(n)))]
        for d in targets(b):
            margins = [s[k] for s in selected for k in s if float(k) == d]
            if any(s["VAE-CF"]["margin_frac"] != s["PhysVAE-CF"]["margin_frac"] for s in margins):
                unit = {"wind": "\\,kW", "paris": " load blocks"}.get(cfg["dataset"], "")
                differ.append(f"{'the synthetic fleet' if b in SYNTHETIC else b} at $\\Delta={d:g}${unit}")
    margin_note = ""
    if differ:
        listing = differ[0] if len(differ) == 1 else ", ".join(differ[:-1]) + " and " + differ[-1]
        margin_note = (f" For {listing}, the two latent methods selected different margins; "
                       "Section~\\mainref{sec:res_registry_effect} of the paper compares them at equal margin.")
    write(os.path.join(out, "registry_effect.tex"), rf"""\begin{{table*}}[!tbp]
\centering
\caption{{Effect of the physics registry on each generator: the same generator without $\to$ with the registry (means over query windows, candidates and seeds). For diffusion, the comparison is target-guided diffusion tuned on its own grid. Envelope: in-envelope rate; Phys.\ valid.: validity under the physics oracle (synthetic fleet) or the physics reference forecaster (wind farm). $^{{*}}$: Holm-corrected $p<0.05$ in a paired sign-flip permutation test over clusters of query windows.{margin_note}}}
\label{{tab:registry_effect}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lcccccc}}
\toprule
 & \multicolumn{{3}}{{c}}{{Latent search: VAE-CF $\to$ PhysVAE-CF}} & \multicolumn{{3}}{{c}}{{Diffusion: target guidance only (tuned) $\to$ PhysDiffCF}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Data set, $\Delta$ & {sub} & {sub} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def table_edit_sensitivity(out):
    """Strictness of the wind registry: real validation windows leaving the envelope under synthetic edits."""
    for name in WIND_FARMS:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        es = load_json(path).get("edit_sensitivity")
        if not es:
            continue
        deltas = get_config(name)["targets"]
        families = [k[6:] for k in es["base"] if k.startswith("leave_") and k != "leave_envelope"]
        labels = [("power_last", "Power $+\\Delta$, last hour"), ("power_all", "Power $+\\Delta$, whole window"),
                  ("wind_only", "Wind speed alone, $\\Delta$ equivalent"),
                  ("consistent", "Wind, power, rotor speed, pitch together")]
        rows = [f"None (real windows) & -- & {100 * es['base']['leave_envelope']:.1f} & "
                + " & ".join(f"{100 * es['base']['leave_' + f]:.1f}" for f in families) + r" \\"]
        for key, label in labels:
            for d in deltas:
                e = es.get(f"{key}|{d:g}")
                if e and e.get("leave_envelope") is not None:
                    rows.append(f"{label} & {d:g} & {100 * e['leave_envelope']:.1f} & "
                                + " & ".join(f"{100 * e['leave_' + f]:.1f}" for f in families) + r" \\")
        for key, label in (("pitch", "Pitch $+5^\\circ$"), ("rotor", "Rotor speed $+1.5$\\,rpm")):
            k = next((k for k in es if k.startswith(key + "|")), None)
            if k:
                e = es[k]
                rows.append(f"{label} & -- & {100 * e['leave_envelope']:.1f} & "
                            + " & ".join(f"{100 * e['leave_' + f]:.1f}" for f in families) + r" \\")
        names = {"range": "Range", "rate": "Rate", "trend": "Trend", "dynamics": "Dynamics", "aero": "Power conv.",
                 "control": "Rotor control"}
        head = " & ".join(names.get(f, f) for f in families)
        body = "\n".join(rows)
        write(os.path.join(out, "edit_sensitivity.tex"), rf"""\begin{{table}}[!htbp]
\centering
\caption{{Strictness of the wind-farm registry: share of real validation windows (in \%) that leave the envelope, and each family, when the last hour of the window is edited. Only windows whose last hour is in partial load are edited ({es['n_windows']} windows, {100 * es['partial_load_share']:.0f}\,\% of all). $\Delta$ in kW.}}
\label{{tab:edits}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lcc{'c' * len(families)}}}
\toprule
Edit of the last hour & $\Delta$ & Envelope & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=PAPER_OUT, help="output folder; the tables go to <out>/tables")
    out = os.path.join(parser.parse_args().out, "tables")
    agg = load_json(os.path.join(RESULTS_ROOT, "aggregate.json"))
    for fn in (table_predictors, table_registry, table_selected, table_timing, table_extension, table_edit_sensitivity):
        try:
            fn(out)
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e}")
    table_main(out, agg)
    table_ablation(out, agg)
    table_ablation_compact(out, agg)
    table_realism(out, agg)
    table_oracle(out, agg)
    table_agnostic(out, agg)
    table_registry_effect(out, agg)


if __name__ == "__main__":
    main()
