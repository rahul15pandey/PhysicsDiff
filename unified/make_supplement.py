"""Supplementary tables: every method and ablation per data set and requested change, paired tests,
the SINDy models and the per-fold battery breakdown. Writes paper_out/tables/supp_*.tex.

Usage: python make_supplement.py [--out paper_out]
"""

import argparse
import os

from configs.experiments import BATTERY_FOLDS, PAPER_OUT, RESULTS_ROOT, WIND_FARMS, get_config, target_unit
from make_numbers import sci
from make_tables import SHORT
from pipeline import ABLATIONS, MAIN_METHODS, OURS, TRANSFERRED, TUNED_BASELINES, load_json

CLUSTERS = {"cmapss": "engines", "paris": "plates", "wind": "calendar days", "battery": "20-cycle blocks of the test cells"}

COLS = [("robust_vp", "rVP", True), ("robust_vp_seed_sd", "SD$_s$", False), ("vp", "VP", False), ("valid", "Val.", False), ("independent_valid", "Val.$_g$", False),
        ("critic_valid", "Val.$_h$", False), ("extra_valid", "Val.$_e$", False), ("phys_valid", "Val.$_p$", False),
        ("in_envelope", "Env.", False), ("proximity", "Prox.", False), ("knn_ratio", "kNN", False),
        ("discriminative", "Disc.", False), ("diversity", "Div.", False)]
# roles per explained model (pipeline.ROLES): explained f, independent validator g, critic h, extra validator e
ROLES = {"lstm": ("LSTM", "tree validator", "CNN critic", "GRU", "valid_gru"),
         "cnn": ("1D-CNN", "tree validator", "GRU critic", "LSTM", "valid_lstm"),
         "tree": ("tree ensemble (black box)", "LSTM validator", "CNN critic", "GRU", "valid_gru")}


def cell(stats, with_ci):
    if stats is None:
        return "--"
    if isinstance(stats, dict):
        txt = f"{stats['mean']:.2f}"
        return txt + (f" [{stats['ci_lo']:.2f}, {stats['ci_hi']:.2f}]" if with_ci else "")
    return f"{stats:.3f}" if stats < 0.1 else f"{stats:.2f}"


def block_table(key, entry):
    block, delta = key.split("|")
    base, _, explained = block.partition("@")
    f_name, g_name, h_name, e_name, e_metric = ROLES[explained or "lstm"]
    order = OURS + [m for m in MAIN_METHODS if m not in OURS] + ["midrule"] + TUNED_BASELINES + ABLATIONS + [TRANSFERRED]
    rows = []
    for m in order:
        if m == "midrule":
            rows.append(r"\midrule")
            continue
        if m not in entry["methods"]:
            continue
        r = dict(entry["methods"][m])
        r["extra_valid"] = r.get(e_metric)
        r["phys_valid"] = r.get("valid_oracle", r.get("valid_physics"))
        r["robust_vp_seed_sd"] = r["robust_vp"].get("seed_sd") if isinstance(r.get("robust_vp"), dict) else None
        rows.append(SHORT[m] + " & " + " & ".join(cell(r.get(c), ci) for c, _, ci in COLS) + r" \\")
    if rows and rows[-1] == r"\midrule":
        rows.pop()
    head = " & ".join(lbl for _, lbl, _ in COLS)
    ctrl = entry.get("real_control_discriminative")
    floor = f" (real training-unit windows: {ctrl:.2f})" if ctrl is not None else ""
    unit = target_unit(get_config("Battery-B0005" if base == "Battery" else base))
    seeds = "three seeds" if explained else "five seeds"
    kind = CLUSTERS[get_config("Battery-B0005" if base == "Battery" else base)["dataset"]]
    clusters = f"{entry.get('n_clusters', '?')} {kind}"
    name = {"Paris": "Synthetic fleet", "Wind": "Wind farm"}.get(base, base)
    title = f"{name}, explained model: {f_name}" if explained else name
    phys = (" Val.$_p$: validity under the physics oracle;" if base == "Paris"
            else " Val.$_p$: validity under the physics reference forecaster (a diagnostic, not ground truth);"
            if base in WIND_FARMS else "")
    return rf"""\begin{{table}}[h]
\centering
\caption{{{title}, $\Delta={delta}$ {unit} ({entry['n_windows']} query windows from {clusters}, {seeds}). rVP: robust VP with 95\,\% cluster-bootstrap interval (resampling {kind}); SD$_s$: standard deviation of the per-seed means of rVP; Val.: validity for the explained {f_name} $f$; Val.$_g$/Val.$_h$/Val.$_e$: validity for the {g_name}, the {h_name} and the {e_name};{phys} Env.: in-envelope rate; Prox.: proximity; kNN: nearest-neighbour ratio; Disc.: target-matched discriminative score{floor}; Div.: diversity. Wall-clock times are compared in a separate controlled run (Table~\ref{{tab:timing}}).}}
\scriptsize
\setlength{{\tabcolsep}}{{2.2pt}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{l{'c' * len(COLS)}}}
\toprule
Method & {head} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def tests_table(key, entry, ref):
    block, delta = key.split("|")
    block = {"Paris": "Synthetic fleet", "Wind": "Wind farm"}.get(block, block)
    rows = []
    for t in entry["tests"]:
        if t.get("reference", "PhysDiffCF") != ref:
            continue
        if t["metric"] not in ("robust_vp", "independent_valid", "physics_ok", "proximity", "diversity", "valid_oracle",
                               "valid_physics"):
            continue
        pw = t.get("p_holm_window")
        rows.append(f"{SHORT[t['other']]} & {t['metric'].replace('_', ' ')} & {t['mean_diff']:+.3f} "
                    f"[{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}] & {t['p_holm']:.1e} & "
                    f"{'--' if pw is None else f'{pw:.1e}'} \\\\")
    if not rows:
        return ""
    return rf"""\begin{{table}}[h]
\centering
\caption{{{block}, $\Delta={delta}$: {SHORT[ref]} minus each method (mean difference over query windows, 95\,\% cluster-bootstrap interval) with Holm-corrected $p$-values of a paired sign-flip permutation test over clusters of windows (corrected within the comparisons of {SHORT[ref]}); $p_{{\mathrm{{w}}}}$: Holm-corrected window-level Wilcoxon signed-rank test, for comparison.}}
\scriptsize
\begin{{tabular}}{{llccc}}
\toprule
Compared with & Metric & Difference [95\,\% CI] & $p_{{\mathrm{{Holm}}}}$ & $p_{{\mathrm{{w}}}}$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def battery_folds_table():
    rows = []
    for cell_name in BATTERY_FOLDS:
        bench = os.path.join(get_config(f"Battery-{cell_name}")["out_dir"], "benchmark")
        for delta in get_config(f"Battery-{cell_name}")["targets"]:
            path = os.path.join(bench, f"delta_{delta:g}_summary.json")
            if not os.path.exists(path):
                continue
            s = load_json(path)["summary"]
            rows.append(f"{cell_name} & {delta:g} & " + " & ".join(f"{s[m]['robust_vp']:.2f}" for m in MAIN_METHODS) + r" \\")
    head = " & ".join(SHORT[m] for m in MAIN_METHODS)
    return rf"""\begin{{table}}[h]
\centering
\caption{{Robust VP per held-out battery cell (means over query windows, candidates and seeds; reachable queries).}}
\label{{tab:battery_folds}}
\small
\begin{{tabular}}{{lc{'c' * len(MAIN_METHODS)}}}
\toprule
Test cell & $\Delta$ & {head} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def battery_coverage_table(agg):
    """Reachability of the requested change and NUN coverage per battery fold; results on every eligible query."""
    rows = []
    for cell_name in BATTERY_FOLDS:
        cfg = get_config(f"Battery-{cell_name}")
        q = load_json(os.path.join(cfg["out_dir"], "benchmark", "queries.json"))
        if "eligible" not in q:  # queries saved before the reachability rule
            continue
        filled = []
        for delta in cfg["targets"]:  # share of NUN's K slots with a qualifying training window
            path = os.path.join(cfg["out_dir"], "benchmark", f"delta_{delta:g}_summary.json")
            r = load_json(path)["summary"].get("NUN (retrieval)", {}).get("retrieved") if os.path.exists(path) else None
            filled.append("--" if r is None else f"{r:.2f}")
        rows.append(f"{cell_name} & {q['eligible']} & {q['unreachable_excluded']} & {len(q['index'])} & "
                    f"{q['reach_limit']:.1f} & {' / '.join(filled)} \\\\")
    first = rf"""\begin{{table}}[h]
\centering
\caption{{Battery folds: test windows eligible under the task rules (true RUL $\ge 15$ cycles, headroom below the RUL cap), windows excluded because the requested change is unreachable ($f(x)+\Delta_{{\max}}$ exceeds the largest prediction of the explained LSTM over the training windows, so no real training window attains it), and the resulting query windows. $\max f$: largest prediction over the training windows (cycles). NUN slots: share of the $K=3$ retrieval slots filled with a qualifying training window, for $\Delta=5$ / $10$. The other data sets lose no window to this rule.}}
\label{{tab:battery_coverage}}
\small
\begin{{tabular}}{{lccccc}}
\toprule
Test cell & Eligible & Unreachable & Queries & $\max f$ & NUN slots \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    allq = agg.get("battery_all_eligible", {})
    rows = []
    for delta, folds in allq.items():
        for cell_name, r in folds.items():
            cells = []
            for m in MAIN_METHODS:
                v = r.get(m, {}).get("robust_vp", {})
                fmtv = lambda x: "--" if x is None else f"{x:.2f}"
                cells.append(f"{fmtv(v.get('reachable'))} / {fmtv(v.get('unreachable'))}")
            rows.append(f"{cell_name.split('-')[1]} & {float(delta):g} & {r['n_reachable']}/{r['n'] - r['n_reachable']} & "
                        + " & ".join(cells) + r" \\")
    second = "" if not rows else rf"""\begin{{table}}[h]
\centering
\caption{{Battery folds evaluated on every eligible query (no reachability rule; the same tuned settings): robust VP over the reachable / the unreachable queries (unreachable: $f(\vect{{x}})+\Delta_{{\max}}$ exceeds the largest prediction of the explained LSTM over the training windows). This is a separate run, so the values on the reachable queries differ slightly from Table~\ref{{tab:battery_folds}}.}}
\label{{tab:battery_allq}}
\scriptsize
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lcc{'c' * len(MAIN_METHODS)}}}
\toprule
Cell & $\Delta$ & Reach./unreach. & {' & '.join(SHORT[m] for m in MAIN_METHODS)} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    return first + second


def inference_table(agg):
    """Cluster-level against window-level inference: clusters per block and significant comparisons."""
    rows = []
    for key, e in agg["blocks"].items():
        if "@" in key:
            continue
        block, delta = key.split("|")
        tests = [t for t in e["tests"] if t["reference"] == "PhysDiffCF" and t["other"] in MAIN_METHODS
                 and t["metric"] == "robust_vp"]
        n_c = sum(t["p_holm"] < 0.05 for t in tests)
        n_w = sum(t.get("p_holm_window", 1) < 0.05 for t in tests)
        n_s = sum(t.get("p_holm_sens", 1) < 0.05 for t in tests) if e.get("n_clusters_sens") else None
        ci = e["methods"]["PhysDiffCF"]["robust_vp"]
        name = {"Paris": "Synthetic fleet", "Wind": "Wind farm"}.get(block, block)
        rows.append(f"{name} & {delta} & {e['n_windows']} & {e['n_clusters']} & "
                    f"[{ci['ci_lo_window']:.2f}, {ci['ci_hi_window']:.2f}] & [{ci['ci_lo']:.2f}, {ci['ci_hi']:.2f}] & "
                    f"{n_w} & {n_c}{'' if n_s is None else f' ({n_s})'} \\\\")
    return rf"""\begin{{table}}[h]
\centering
\caption{{Window-level against cluster-level inference. Clusters: engines (C-MAPSS), plates (synthetic fleet), calendar days (wind farm, all turbines) and 20-cycle blocks of the test cells (batteries). Interval: 95\,\% interval of the robust VP of PhysDiffCF from resampling windows and from resampling clusters. Significant: comparisons of PhysDiffCF with the six other benchmark methods on robust VP with Holm-corrected $p<0.05$, window-level Wilcoxon and cluster sign-flip test (wind farm in parentheses: seven-day blocks as clusters).}}
\label{{tab:inference}}
\scriptsize
\begin{{tabular}}{{lcccccc c}}
\toprule
Data set & $\Delta$ & Windows & Clusters & Interval (windows) & Interval (clusters) & Signif.\ (windows) & Signif.\ (clusters) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def ranks_table(agg):
    """Average robust-VP ranks over the seven data sets and over the four application domains, with
    Bonferroni-Dunn comparisons against Wachter-CF."""
    ds, dom = agg["ranks"]["robust_vp_by_dataset"], agg["ranks"].get("robust_vp_by_domain")
    rows = []
    for j, m in enumerate(ds["methods"]):
        bd = ds["bonferroni_dunn"]["comparisons"].get(m)
        bdtxt = "control" if bd is None else f"{bd['p_one_sided_adj']:.3f} & {bd['p_two_sided_adj']:.3f}"
        if bd is None:
            bdtxt = r"\multicolumn{2}{c}{control}"
        rows.append(f"{SHORT[m]} & {ds['avg_rank'][j]:.2f} & {dom['avg_rank'][j]:.2f} & {bdtxt} \\\\" if dom else
                    f"{SHORT[m]} & {ds['avg_rank'][j]:.2f} & -- & {bdtxt} \\\\")
    dom_note = "" if not dom else (f" (Friedman $p={dom['friedman_p']:.2f}$, Nemenyi CD $={dom['nemenyi_cd']:.2f}$;"
                                   " with four blocks the test has little power, so these ranks are descriptive)")
    return rf"""\begin{{table}}[h]
\centering
\caption{{Average robust-VP ranks (lower is better; scores averaged over the two values of $\Delta$). Seven data sets: Friedman $p={sci(ds['friedman_p'])}$, Nemenyi CD $={ds['nemenyi_cd']:.2f}$. Four domains: the four C-MAPSS subsets, which come from one simulator, are averaged into one domain before ranking{dom_note}. Bonferroni--Dunn: each method against Wachter-CF over the seven data sets, $p$-values adjusted over the six comparisons; one-sided (the method ranks better than Wachter-CF) and two-sided.}}
\label{{tab:ranks}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
Method & Seven data sets & Four domains & $p_{{\mathrm{{BD}}}}$ one-sided & $p_{{\mathrm{{BD}}}}$ two-sided \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def sindy_table():
    from configs.experiments import CMAPSS_SUBSETS
    from pipeline import model_dir

    rows = []
    for name in WIND_FARMS + CMAPSS_SUBSETS + [f"Battery-{c}" for c in BATTERY_FOLDS]:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        for s in load_json(path)["sindy"]:
            eq = s["equation"].replace("Sensor", "S").replace("_", r"\_").replace("*", r"$\cdot$").replace("^2", r"$^2$")
            status = "used" if s["enabled"] else "rejected"
            rows.append(f"{name} & {s['target'].replace('Sensor', 'S')} & {s['window']} & {s['heldout_r2']:.3f} & "
                        f"{s['n_active']}/{s['library_size']} & {status} & \\texttt{{\\scriptsize {eq}}} \\\\")
    return rf"""\begin{{table}}[h]
\centering
\caption{{SINDy models: Savitzky--Golay window, held-out $R^2$ on the validation units (wind farm: validation period), active library terms, whether the model enters the registry ($R^2\ge0.05$), and the identified equation in standardized units.}}
\label{{tab:sindy}}
\scriptsize
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llccccl}}
\toprule
Data set & Target & $w$ & Held-out $R^2$ & Terms & Status & Equation \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def channel_table():
    """Wind: mean change of every channel over the last hour of the window (analysis/wind_channel_changes.py)."""
    parts = []
    for name in WIND_FARMS + [v for v in ("Wind@tree",)]:
        path = os.path.join(get_config(name)["out_dir"], "channel_changes.json")
        if not os.path.exists(path):
            continue
        rows = []
        for d, methods in load_json(path).items():
            for m in OURS + [m for m in MAIN_METHODS if m not in OURS] + ABLATIONS + [TRANSFERRED]:
                r = methods.get(m)
                if r is None:
                    continue
                rows.append(f"{float(d):g} & {SHORT[m]} & {r['d_WindSpeed']:+.2f} & {r['d_RotorSpeed']:+.2f} & {r['d_Pitch']:+.2f} & "
                            f"{r['d_Power']:+.0f} & {r['d_WindSpeedStd']:+.2f} & {r['d_AmbientTemp']:+.2f} & "
                            f"{100 * r['share_wind_up']:.0f} & {100 * r['share_power_up_wind_flat']:.0f} \\\\")
            rows.append(r"\midrule")
        rows = rows[:-1]
        title = "Wind farm" if name == "Wind" else "Wind farm, explained model: tree ensemble (black box)"
        label = "tab:channels" if name == "Wind" else "tab:channels_tree"
        parts.append(rf"""\begin{{table}}[h]
\centering
\caption{{{title}: mean change of each channel over the last hour of the window (counterfactual minus query, physical units, generation seed 0): wind speed [m/s], rotor speed [rpm], pitch [$^\circ$], power [kW], wind-speed standard deviation [m/s], temperature [$^\circ$C]; share of candidates whose wind speed rises by more than 0.1\,m/s, and share whose power rises by more than $\Delta/2$ with the wind speed within $\pm0.1$\,m/s (\%).}}
\label{{{label}}}
\scriptsize
\begin{{tabular}}{{llcccccccc}}
\toprule
$\Delta$ [kW] & Method & $\Delta v$ & $\Delta\omega$ & $\Delta\beta$ & $\Delta P$ & $\Delta\sigma_v$ & $\Delta T$ & Wind up & Power only \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=PAPER_OUT, help="output folder; the tables go to <out>/tables")
    out = os.path.join(parser.parse_args().out, "tables")
    agg = load_json(os.path.join(RESULTS_ROOT, "aggregate.json"))
    os.makedirs(out, exist_ok=True)

    def order(k):  # the wind farm first, then the RUL data sets
        b = k.split("|")[0]
        return (not b.startswith(tuple(WIND_FARMS)), b, float(k.split("|")[1]))

    blocks = []
    for key in sorted(agg["blocks"], key=order):
        entry = agg["blocks"][key]
        blocks.append(block_table(key, entry))
        for ref in OURS:
            blocks.append(tests_table(key, entry, ref))
        blocks.append(r"\clearpage")
    # one file per part, so the supplement can place them in its sections
    files = {"supp_ranks": ranks_table(agg), "supp_inference": inference_table(agg),
             "supp_battery": battery_coverage_table(agg) + "\n" + battery_folds_table(),
             "supp_sindy": sindy_table(), "supp_channels": channel_table(), "supp_blocks": "\n".join(blocks)}
    for name, text in files.items():
        with open(os.path.join(out, f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(text)
    with open(os.path.join(out, "supp_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(files.values()))
    print("wrote", ", ".join(files), "and supp_tables.tex to", out)


if __name__ == "__main__":
    main()
