"""Generate paper_out/tables/numbers.tex: LaTeX lookup macros for every number quoted in the text.

The prose uses \\res{<key>}, e.g. \\res{FD001|10|PhysDiffCF|robust_vp}, so a number in the
text can never drift from the results. Undefined keys print a bold "??".

Keys:
  <block>|<delta>|<method>|<metric>      block-level means (blocks: FD001..FD004, Battery)
  <block>|<delta>|<method>|<metric>|lo   and |hi for 95 % bootstrap bounds
  <block>|<delta>|control|discriminative  realism floor of RUL-matched training windows
  CMAPSS|all|<method>|<metric>            mean over the four subsets and both extensions
  Battery|all|<method>|<metric>           mean over both battery extensions
  pred|<experiment>|<model>|rmse/score    test error of the predictors (C-MAPSS: last window)
  sindy|<experiment>|<target>|r2/terms    held-out R^2 and active terms of SINDy models
  env|<experiment>                        % of real test windows inside the envelope
  rank|robust_vp|<method>                 average rank over blocks; rank|robust_vp|cd, |p
  rankds|robust_vp|<method>               the same with one block per data set
  oraclecorr|<synthetic>|<delta>          Spearman correlation of oracle and tree validity over methods
  time|<experiment>|<method>              seconds per query in the controlled timing run
  marginctrl|<experiment>|<delta>|<metric> VAE-CF run with PhysVAE-CF's margin
  ext|<method>|changed/settings/atend/gain selections changed by the grid extension (validation)
  count|blocks / datasets / blocks|rul / domains (and |word)   counts used in the prose
  rankrul|robust_vp|<method>              average rank over the RUL blocks alone (continuity check)
  rankdom|robust_vp|<method> (|p, |cd)    average rank over the four application domains (C-MAPSS averaged)
  bd|<method>|p1 / p2 (|z)                Bonferroni-Dunn against Wachter-CF over the data sets, adjusted
                                          one- and two-sided p (raw: |p1raw, |p2raw)
  nclust|<block>|<delta> / nclust|<block>  clusters of query windows (engines, plates, days, cycle blocks)
  cov|<experiment>|eligible/excluded/queries/reach   reachability rule of the query selection (batteries)
  allq|<delta>|<fold>|<method>|reach/unreach        robust VP on every eligible battery query, split by reachability
  ptest|<block>|<delta>|<ref>|<other>|<metric>  Holm-adjusted p of the cluster test (|w: window-level, |diff)
  signchange|<metric>|window/cluster       significant PhysDiffCF-vs-benchmark comparisons, window- vs cluster-level
  sig|<family>|<A>><B>|<metric> (and |n)   blocks in which A is significantly better than B (Holm, 0.05)
  regeff|<generator>|<metric>|up/down/n   blocks in which the registry raises / lowers a metric significantly
  minphys|<method> (and |block)           smallest physics-consistency rate over the main blocks
  transfer|<experiment>|<delta>|<param>   transferred PhysDiffCF settings
  physcorr|<wind>|<delta>                 Spearman correlation of reference-forecaster and tree validity
  chan|<wind>|<delta>|<method>|<key>      last-hour channel changes of the counterfactuals
  wind|...                                wind data: periods, records, filters, windows
  edit|<wind>|<edit>|<delta>              % of real validation windows leaving the envelope under an edit

Usage: python make_numbers.py [--out paper_out]
"""

import argparse
import os

import numpy as np
from scipy.stats import spearmanr

from configs.experiments import (ALL_EXPERIMENTS, BATTERY_FOLDS, CMAPSS_SUBSETS, PAPER_OUT, RESULTS_ROOT, SYNTHETIC,
                                 WIND_FARMS, get_config)
from pipeline import MAIN_METHODS, load_json, model_dir

PCT_METRICS = {"robust_vp", "vp", "valid", "in_envelope", "independent_valid", "critic_valid", "valid_gru",
               "valid_lstm", "valid_oracle", "physics_ok", "valid_physics", "retrieved"}
WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen"}
FAMILIES = {"CMAPSS": lambda b: b.startswith("FD"), "Battery": lambda b: b == "Battery",
            "Paris": lambda b: b in SYNTHETIC, "Wind": lambda b: b in WIND_FARMS,
            "rul": lambda b: b not in WIND_FARMS, "all": lambda b: True}


def significance(entry, a, b, metric="robust_vp"):
    """+1 if a is significantly better than b in this block (Holm-adjusted Wilcoxon), -1 if worse, 0 otherwise."""
    lower = metric in ("proximity", "phi", "knn_ratio")
    for t in entry["tests"]:
        if t["metric"] != metric or t["p_holm"] >= 0.05:
            continue
        if (t["reference"], t["other"]) == (a, b):
            diff = t["mean_diff"]
        elif (t["reference"], t["other"]) == (b, a):
            diff = -t["mean_diff"]
        else:
            continue
        better = diff < 0 if lower else diff > 0
        return 1 if better else -1
    return 0


def word(n):
    return WORDS.get(n, str(n))


def fmt(metric, value):
    if value is None or not np.isfinite(value):
        return "--"
    if metric in PCT_METRICS:
        return f"{100 * value:.1f}"  # percentages in the text
    if metric == "seconds_per_query":
        return f"{value:.3f}"
    return f"{value:.2f}"


def sci(p):
    """p-value as LaTeX math body, e.g. 1.6\\times10^{-9}."""
    mant, exp = f"{p:.1e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


PTEST_METRICS = {"robust_vp", "in_envelope", "physics_ok", "independent_valid", "valid_physics", "valid_oracle",
                 "proximity"}


def pval(p):
    """Adjusted p-value for the prose: three decimals, or <0.001."""
    if p is None or not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def scalar(stats):
    """Block-level value of a metric entry: dict with a bootstrap mean, or a plain number (None if absent)."""
    if stats is None:
        return None
    return stats["mean"] if isinstance(stats, dict) else stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=PAPER_OUT, help="output folder; numbers.tex goes to <out>/tables")
    args = parser.parse_args()
    out = os.path.join(args.out, "tables", "numbers.tex")
    agg = load_json(os.path.join(RESULTS_ROOT, "aggregate.json"))
    defs = {}
    family = {"CMAPSS": [], "Battery": []}
    for key, entry in agg["blocks"].items():
        block, delta = key.split("|")
        if block.startswith("FD") and "@" not in block:
            family["CMAPSS"].append(entry)
        elif block == "Battery":
            family["Battery"].append(entry)
        for method, metrics in entry["methods"].items():
            for metric, stats in metrics.items():
                defs[f"{block}|{delta}|{method}|{metric}"] = fmt(metric, scalar(stats))
                if isinstance(stats, dict):
                    defs[f"{block}|{delta}|{method}|{metric}|lo"] = fmt(metric, stats["ci_lo"])
                    defs[f"{block}|{delta}|{method}|{metric}|hi"] = fmt(metric, stats["ci_hi"])
        defs[f"{block}|{delta}|control|discriminative"] = fmt("discriminative", entry.get("real_control_discriminative"))
    for fam, entries in family.items():
        if not entries:
            continue
        for method in entries[0]["methods"]:
            for metric in entries[0]["methods"][method]:
                vals = [scalar(e["methods"][method].get(metric)) if isinstance(e["methods"].get(method), dict) else None
                        for e in entries]
                ok = len(vals) == len(entries) and all(v is not None for v in vals)
                defs[f"{fam}|all|{method}|{metric}"] = fmt(metric, float(np.mean(vals)) if ok else None)
        ctrl = [e.get("real_control_discriminative") for e in entries]
        ok = all(c is not None for c in ctrl)
        defs[f"{fam}|all|control|discriminative"] = fmt("discriminative", float(np.mean(ctrl)) if ok else None)

    for name in CMAPSS_SUBSETS + [f"Battery-{c}" for c in BATTERY_FOLDS] + SYNTHETIC + WIND_FARMS:
        path = os.path.join(model_dir(get_config(name)), "training_report.json")
        if not os.path.exists(path):
            continue
        rep = load_json(path)
        wind = name in WIND_FARMS
        for model, info in rep["predictor"].items():
            test = info["test"].get("last_window", info["test"]["all_windows"])
            defs[f"pred|{name}|{model}|rmse"] = f"{test['rmse']:.0f}" if wind else f"{test['rmse']:.2f}"
            defs[f"pred|{name}|{model}|score"] = f"{test['score']:.0f}" if "score" in test else "--"
            if wind:
                defs[f"pred|{name}|{model}|mae"] = f"{test['mae']:.0f}"
        for ref, info in rep.get("reference", {}).items():
            defs[f"pred|{name}|{ref}|rmse"] = f"{info['rmse']:.0f}"
        if "reference" in rep:
            lstm = rep["predictor"]["lstm"]["test"]["all_windows"]["rmse"]
            defs[f"pred|{name}|lstm|skill"] = f"{100 * (1 - lstm / rep['reference']['persistence']['rmse']):.0f}"
        if wind:
            wind_numbers(defs, name, rep)
        for s in rep["sindy"]:
            defs[f"sindy|{name}|{s['target']}|r2"] = f"{s['heldout_r2']:.2f}"
            defs[f"sindy|{name}|{s['target']}|terms"] = str(s["n_active"])
        defs[f"env|{name}"] = f"{100 * rep['registry']['real_in_envelope']['test']:.1f}"
        for p in rep.get("physics", []):
            for key, val in p.items():
                if key != "family" and isinstance(val, (int, float)):
                    defs[f"physics|{name}|{p['family']}|{'r2' if key == 'heldout_r2' else key}"] = f"{val:.2f}"

    ranks = agg.get("ranks", {}).get("robust_vp")
    if ranks:
        for m, r in zip(ranks["methods"], ranks["avg_rank"]):
            defs[f"rank|robust_vp|{m}"] = f"{r:.2f}"
        defs["rank|robust_vp|cd"] = f"{ranks['nemenyi_cd']:.2f}"
        defs["rank|robust_vp|p"] = sci(ranks["friedman_p"])
    ranks = agg.get("ranks", {}).get("robust_vp_by_dataset")
    if ranks:
        for m, r in zip(ranks["methods"], ranks["avg_rank"]):
            defs[f"rankds|robust_vp|{m}"] = f"{r:.2f}"
        defs["rankds|robust_vp|cd"] = f"{ranks['nemenyi_cd']:.2f}"
        defs["rankds|robust_vp|p"] = sci(ranks["friedman_p"])
        defs["rankds|robust_vp|n"] = str(ranks["n_blocks"])
    ranks = agg.get("ranks", {}).get("robust_vp_by_dataset")
    if ranks and "bonferroni_dunn" in ranks:
        for m, v in ranks["bonferroni_dunn"]["comparisons"].items():
            defs[f"bd|{m}|p1"], defs[f"bd|{m}|p2"] = f"{v['p_one_sided_adj']:.3f}", f"{v['p_two_sided_adj']:.3f}"
            defs[f"bd|{m}|p1raw"], defs[f"bd|{m}|p2raw"] = f"{v['p_one_sided']:.4f}", f"{v['p_two_sided']:.4f}"
            defs[f"bd|{m}|z"] = f"{v['z']:.2f}"
    ranks = agg.get("ranks", {}).get("robust_vp_by_domain")
    if ranks:
        for m, r in zip(ranks["methods"], ranks["avg_rank"]):
            defs[f"rankdom|robust_vp|{m}"] = f"{r:.2f}"
        defs["rankdom|robust_vp|cd"] = f"{ranks['nemenyi_cd']:.2f}"
        defs["rankdom|robust_vp|p"] = f"{ranks['friedman_p']:.2f}"
    for key, entry in agg["blocks"].items():
        if "n_clusters" in entry:
            defs[f"nclust|{key}"] = str(entry["n_clusters"])
            defs[f"nclust|{key.split('|')[0]}"] = str(entry["n_clusters"])
        if entry.get("n_clusters_sens"):
            defs[f"nclust|{key.split('|')[0]}|sens"] = str(entry["n_clusters_sens"])
    # paired tests quoted in the prose: Holm-adjusted p of the cluster test (|w: window-level Wilcoxon)
    for key, entry in agg["blocks"].items():
        for t in entry["tests"]:
            if t["metric"] not in PTEST_METRICS:
                continue
            k = f"ptest|{key}|{t['reference']}|{t['other']}|{t['metric']}"
            defs[k] = pval(t["p_holm"])
            if "p_holm_window" in t:
                defs[k + "|w"] = pval(t["p_holm_window"])
            defs[k + "|diff"] = fmt(t["metric"], t["mean_diff"])
    n_w = n_c = 0
    for key, entry in agg["blocks"].items():
        if "@" in key:
            continue
        for t in entry["tests"]:
            if t["reference"] == "PhysDiffCF" and t["other"] in MAIN_METHODS and t["metric"] == "robust_vp":
                n_w += t.get("p_holm_window", 1.0) < 0.05
                n_c += t["p_holm"] < 0.05
    defs["signchange|robust_vp|window"], defs["signchange|robust_vp|cluster"] = str(n_w), str(n_c)
    for cell in BATTERY_FOLDS:
        name = f"Battery-{cell}"
        q = os.path.join(get_config(name)["out_dir"], "benchmark", "queries.json")
        if os.path.exists(q):
            q = load_json(q)
            if "eligible" in q:
                defs[f"cov|{name}|eligible"], defs[f"cov|{name}|excluded"] = str(q["eligible"]), str(q["unreachable_excluded"])
                defs[f"cov|{name}|queries"], defs[f"cov|{name}|reach"] = str(len(q["index"])), f"{q['reach_limit']:.1f}"
        t = os.path.join(get_config(name)["out_dir"], "tuning_report.json")
        if os.path.exists(t):
            t = load_json(t)
            if "eligible" in t:
                defs[f"cov|{name}|val|eligible"] = str(t["eligible"])
                defs[f"cov|{name}|val|excluded"] = str(t["unreachable_excluded"])
            for d, entry in t.get("targets", {}).items():
                if entry.get("nun_coverage") is not None:
                    defs[f"cov|{name}|{float(d):g}|nuncov"] = f"{100 * entry['nun_coverage']:.1f}"
    for d, folds in agg.get("battery_all_eligible", {}).items():
        for fold, r in folds.items():
            defs[f"allq|{d}|{fold}|n"], defs[f"allq|{d}|{fold}|nreach"] = str(r["n"]), str(r["n_reachable"])
            for m in MAIN_METHODS:
                v = r.get(m, {}).get("robust_vp", {})
                for part, key in (("reachable", "reach"), ("unreachable", "unreach"), ("all", "all")):
                    if v.get(part) is not None:
                        defs[f"allq|{d}|{fold}|{m}|{key}"] = fmt("robust_vp", v[part])
    ranks = agg.get("ranks", {}).get("robust_vp_rul")
    if ranks:
        for m, r in zip(ranks["methods"], ranks["avg_rank"]):
            defs[f"rankrul|robust_vp|{m}"] = f"{r:.2f}"
        defs["rankrul|robust_vp|cd"] = f"{ranks['nemenyi_cd']:.2f}"
        defs["rankrul|robust_vp|p"] = sci(ranks["friedman_p"])
    prose_counts(defs, agg)

    # agreement of the independent validator with the physics oracle across the main methods
    for name in SYNTHETIC:
        for d in get_config(name)["targets"]:
            entry = agg["blocks"].get(f"{name}|{d:g}")
            if not entry:
                continue
            ms = [m for m in MAIN_METHODS if "valid_oracle" in entry["methods"].get(m, {})]
            oracle = [entry["methods"][m]["valid_oracle"]["mean"] for m in ms]
            trees = [entry["methods"][m]["independent_valid"]["mean"] for m in ms]
            defs[f"oraclecorr|{name}|{d:g}"] = f"{spearmanr(oracle, trees)[0]:.2f}"
            defs[f"oraclecorr|{name}|{d:g}|n"] = str(len(ms))

    wind_validation(defs, agg)

    # diversity of PhysDiffCF relative to PhysVAE-CF over the main blocks
    ratios = []
    for key, entry in agg["blocks"].items():
        if "@" in key:
            continue
        a = entry["methods"].get("PhysDiffCF", {}).get("diversity")
        b = entry["methods"].get("PhysVAE-CF", {}).get("diversity")
        if a and b and b["mean"] > 0:
            ratios.append(a["mean"] / b["mean"])
    if ratios:
        defs["divratio|min"] = f"{min(ratios):.0f}"
        defs["divratio|max"] = f"{max(ratios):.0f}"

    # controlled timing run (time_methods.py)
    timing_path = os.path.join(RESULTS_ROOT, "timing.json")
    if os.path.exists(timing_path):
        timing = load_json(timing_path)["experiments"]
        speed = [e["methods"]["PhysVAE-CF"]["seconds_per_query"] / e["methods"]["PhysDiffCF"]["seconds_per_query"]
                 for e in timing.values()]
        defs["speedratio|min"] = f"{min(speed):.0f}"
        defs["speedratio|max"] = f"{max(speed):.0f}"
        for name, entry in timing.items():
            for m, t in entry["methods"].items():
                v = t["seconds_per_query"]
                defs[f"time|{name}|{m}"] = "$<$0.001" if v < 0.001 else f"{v:.3f}"

    # high-frequency noise relative to RUL-matched real windows (analysis/noise_level.py), in percent
    for name in ALL_EXPERIMENTS:
        path = os.path.join(get_config(name)["out_dir"], "noise_level.json")
        if os.path.exists(path):
            for d, methods in load_json(path).items():
                for m, channels in methods.items():
                    for ch, ratio in channels.items():
                        defs[f"noise|{name}|{float(d):g}|{m}|{ch}"] = f"{100 * ratio:.0f}"

    # grid extension (extend_grids.py, analysis/extension_summary.py)
    path = os.path.join(RESULTS_ROOT, "extension_summary.json")
    if os.path.exists(path):
        validation = load_json(path)["validation"]
        for m, v in validation.items():
            defs[f"ext|{m}|changed"] = str(v["changed"])
            defs[f"ext|{m}|settings"] = str(v["settings"])
            defs[f"ext|{m}|atend"] = str(v["at_end"])
            defs[f"ext|{m}|gain"] = f"{100 * v['mean_gain']:.1f}"
            defs[f"ext|{m}|maxgain"] = f"{100 * v['max_gain']:.1f}"
            if "test_mean_change_main" in v:
                defs[f"ext|{m}|testchange"] = f"{100 * v['test_mean_change_main']:+.1f}"
        defs["ext|all|changed"] = str(sum(v["changed"] for v in validation.values()))
        defs["ext|all|settings"] = str(sum(v["settings"] for v in validation.values()))
        defs["ext|all|atend"] = str(sum(v["at_end"] for v in validation.values()))

    # VAE-CF run with PhysVAE-CF's margin (analysis/margin_control.py)
    for name in ALL_EXPERIMENTS:
        path = os.path.join(get_config(name)["out_dir"], "margin_control.json")
        if os.path.exists(path):
            for d, entry in load_json(path).items():
                for k, v in entry["metrics"].items():
                    defs[f"marginctrl|{name}|{float(d):g}|{k}"] = fmt(k, v)

    lines = ["% Generated by Code/unified/make_numbers.py -- do not edit by hand.",
             r"\makeatletter",
             r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\textbf{??}\fi}"]
    for k, v in sorted(defs.items()):
        lines.append(rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}")
    lines.append(r"\makeatother")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(defs)} values)")


def wind_numbers(defs, name, rep):
    """Wind data description (periods, records, filters, windows) and the registry's edit sensitivity."""
    meta, cfg = rep["meta"], get_config(name)
    defs[f"wind|{name}|turbines"] = str(meta["turbine"]["n_turbines"])
    defs[f"wind|{name}|rated"] = f"{meta['turbine']['rated_power']:.0f}"
    defs[f"wind|{name}|diameter"] = f"{meta['turbine']['rotor_diameter']:.0f}"
    defs[f"wind|{name}|phub"] = f"{meta['turbine']['p_hub'] / 1000:.1f}"
    for split, (a, b) in meta["periods"].items():
        defs[f"wind|{name}|{split}|start"], defs[f"wind|{name}|{split}|end"] = a, b
        f = meta["filters"][split]
        defs[f"wind|{name}|{split}|records"] = f"{f['records']:,}".replace(",", "\\,")
        defs[f"wind|{name}|{split}|valid"] = f"{100 * f['valid'] / f['records']:.1f}"
        defs[f"wind|{name}|{split}|windows"] = f"{meta['windows_before_subsampling'][split]:,}".replace(",", "\\,")
        for k, v in f.items():
            if k.startswith("F"):
                defs[f"wind|{name}|{split}|{k.split('_')[0]}"] = f"{100 * v / f['records']:.1f}"
    for split, key in (("train", "max_train_windows"), ("val", "max_val_windows")):
        n = min(cfg[key], meta["windows_before_subsampling"][split])
        defs[f"wind|{name}|{split}|used"] = f"{n:,}".replace(",", "\\,")
    for k, v in rep.get("edit_sensitivity", {}).items():
        if isinstance(v, dict) and v.get("leave_envelope") is not None:
            defs[f"edit|{name}|{k}"] = f"{100 * v['leave_envelope']:.1f}"
            defs[f"edit|{name}|{k}|n"] = str(v["n"])
            for kk, vv in v.items():
                if kk.startswith("leave_") and kk != "leave_envelope":
                    defs[f"edit|{name}|{k}|{kk[6:]}"] = f"{100 * vv:.1f}"


def prose_counts(defs, agg):
    """Counts of blocks, data sets and significant differences, so the prose never types them by hand."""
    main_blocks = [k for k in agg["blocks"] if "@" not in k]
    counts = {"blocks": len(main_blocks), "datasets": len({k.split("|")[0] for k in main_blocks}),
              "blocks|rul": len([k for k in main_blocks if k.split("|")[0] not in WIND_FARMS]),
              "datasets|rul": len({k.split("|")[0] for k in main_blocks if k.split("|")[0] not in WIND_FARMS}),
              "domains": len({get_config(n)["dataset"] for n in ALL_EXPERIMENTS if "@" not in n}),
              "variants": len({k.split("|")[0] for k in agg["blocks"] if "@" in k})}
    for k, v in counts.items():
        defs[f"count|{k}"], defs[f"count|{k}|word"] = str(v), word(v)
    pairs = [("PhysVAE-CF", "PhysDiffCF"), ("PhysDiffCF", "PhysVAE-CF"), ("NUN (retrieval)", "PhysDiffCF"),
             ("NUN (retrieval)", "PhysVAE-CF"), ("PhysVAE-CF", "VAE-CF"), ("PhysDiffCF", "VAE-CF")]
    pairs += [(a, b) for a in ("PhysDiffCF", "PhysVAE-CF") for b in ("Wachter-CF", "DiCE", "Registry-CF")]
    for fam, member in FAMILIES.items():
        blocks = [agg["blocks"][k] for k in main_blocks if member(k.split("|")[0])]
        for a, b in pairs:
            n_better = sum(significance(e, a, b) == 1 for e in blocks)
            defs[f"sig|{fam}|{a}>{b}|robust_vp"], defs[f"sig|{fam}|{a}>{b}|robust_vp|word"] = str(n_better), word(n_better)
        defs[f"sig|{fam}|n"], defs[f"sig|{fam}|n|word"] = str(len(blocks)), word(len(blocks))
    # effect of the registry on each generator over the main blocks
    for gen, base in (("PhysVAE-CF", "VAE-CF"), ("PhysDiffCF", "Target-only (DiME-style)"),
                      ("PhysDiffCF", "Target-only (tuned)")):
        tag = gen if base != "Target-only (tuned)" else "PhysDiffCF|tuned"
        for metric in ("robust_vp", "physics_ok", "in_envelope", "independent_valid", "valid_oracle", "valid_physics"):
            s = [significance(agg["blocks"][k], gen, base, metric) for k in main_blocks
                 if metric in agg["blocks"][k]["methods"].get(gen, {}) and base in agg["blocks"][k]["methods"]]
            for k, v in (("up", s.count(1)), ("down", s.count(-1)), ("n", len(s))):
                defs[f"regeff|{tag}|{metric}|{k}"], defs[f"regeff|{tag}|{metric}|{k}|word"] = str(v), word(v)
    # smallest physics-consistency rate over the main blocks
    for m in MAIN_METHODS:
        vals = [(agg["blocks"][k]["methods"][m]["physics_ok"]["mean"], k) for k in main_blocks
                if "physics_ok" in agg["blocks"][k]["methods"].get(m, {})]
        if vals:
            v, k = min(vals)
            defs[f"minphys|{m}"], defs[f"minphys|{m}|block"] = fmt("physics_ok", v), k.replace("|", " ")
    # transferred PhysDiffCF settings
    for name in ALL_EXPERIMENTS:
        path = os.path.join(get_config(name)["out_dir"], "transferred_params.json")
        if "@" in name or not os.path.exists(path):
            continue
        raw = load_json(path)
        for d, params in raw.get("PhysDiffCF", raw).items():
            for k, v in params.items():
                defs[f"transfer|{name}|{float(d):g}|{k}"] = f"{v:g}"


def wind_validation(defs, agg):
    """Reference-forecaster agreement and channel changes of the counterfactuals (wind)."""
    for name in WIND_FARMS:
        for d in get_config(name)["targets"]:
            entry = agg["blocks"].get(f"{name}|{d:g}")
            if not entry:
                continue
            ms = [m for m in MAIN_METHODS if "valid_physics" in entry["methods"].get(m, {})]
            ref = [entry["methods"][m]["valid_physics"]["mean"] for m in ms]
            trees = [entry["methods"][m]["independent_valid"]["mean"] for m in ms]
            defs[f"physcorr|{name}|{d:g}"] = f"{spearmanr(ref, trees)[0]:.2f}"
            defs[f"physcorr|{name}|{d:g}|n"] = str(len(ms))
        for exp in [name] + [v for v in ALL_EXPERIMENTS if v.startswith(name + "@")]:
            path = os.path.join(get_config(exp)["out_dir"], "channel_changes.json")
            if not os.path.exists(path):
                continue
            for d, methods in load_json(path).items():
                for m, res in methods.items():
                    for k, v in res.items():
                        val = f"{100 * v:.0f}" if k.startswith("share") else f"{v:+.0f}" if k == "d_Power" else f"{v:+.2f}"
                        defs[f"chan|{exp}|{float(d):g}|{m}|{k}"] = val


if __name__ == "__main__":
    main()
