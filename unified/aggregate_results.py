"""Aggregate benchmark outputs into the statistics reported in the paper.

For each method, metric values are averaged over the K candidates and the
generation seeds of a query window. Windows of one asset or period are
correlated, so 95 % confidence intervals come from a bootstrap over clusters of
windows (analysis/query_clusters.py: engines, plates, 20-cycle battery blocks,
wind calendar days), and PhysDiffCF (and PhysVAE-CF) is compared with every
other method by a paired sign-flip permutation test over clusters, with Holm
correction over all comparisons of a reference in a dataset-target block. The
window-level bootstrap and Wilcoxon results are kept (fields *_window) for
comparison; for the wind farm, calendar weeks give a sensitivity check (*_sens).
Seed stability is reported separately as the standard deviation of the per-seed
means. Average ranks are tested with Friedman's test and Nemenyi's critical
difference; Bonferroni-Dunn compares every method with Wachter-CF (one- and
two-sided, adjusted over the six comparisons).

The three battery folds are pooled into one "Battery" block per target. Besides the ranks over
all blocks (both tasks), the ranks over the RUL blocks alone are kept as a continuity check.

Usage: python aggregate_results.py
"""

import os
import warnings

import numpy as np

from configs.experiments import BATTERY_FOLDS, CMAPSS_SUBSETS, RESULTS_ROOT, SYNTHETIC, VARIANTS, WIND_FARMS, get_config
from pipeline import ABLATIONS, MAIN_METHODS, OURS, TRANSFERRED, TUNED_BASELINES, load_json, save_json
from utils.stats import (bonferroni_dunn, bootstrap_ci, cluster_bootstrap_ci, friedman_nemenyi, holm,
                         paired_cluster_test, paired_test)

BD_CONTROL = "Wachter-CF"
DOMAINS = {"C-MAPSS": CMAPSS_SUBSETS, "Battery": ["Battery"], "Paris": SYNTHETIC, "Wind": WIND_FARMS}

METRICS = ["robust_vp", "vp", "valid", "in_envelope", "physics_ok", "proximity", "phi", "independent_valid",
           "critic_valid", "valid_gru", "valid_lstm", "valid_oracle", "knn_ratio", "diversity",
           "env_range", "env_rate", "env_trend", "env_dynamics", "env_gaspath", "env_health", "env_sei",
           "env_paris", "env_compliance", "valid_physics", "env_aero", "env_control", "retrieved"]
TESTED = ["robust_vp", "vp", "valid", "in_envelope", "physics_ok", "proximity", "independent_valid", "valid_oracle",
          "diversity", "valid_physics"]
LOWER_IS_BETTER = {"proximity", "phi", "knn_ratio"}
BLOCKS = {name: [name] for name in CMAPSS_SUBSETS}
BLOCKS["Battery"] = [f"Battery-{c}" for c in BATTERY_FOLDS]
for name in SYNTHETIC:
    BLOCKS[name] = [name]
for name in WIND_FARMS:
    BLOCKS[name] = [name]
RUL_BLOCKS = [name for name in BLOCKS if name not in WIND_FARMS]
VARIANT_BLOCKS = {name: [name] for name in VARIANTS}


def load_block(experiments, delta, bench_dir="benchmark"):
    """-> {method: {metric: (n_windows,) seed-averaged}}, {method: {metric: [per-seed means]}}, summaries, realism,
    clusters {"primary": labels, "sensitivity": labels} aligned with the windows."""
    per_window, per_seed, summaries, realism = {}, {}, [], []
    clusters = {"primary": [], "sensitivity": []}
    for exp in experiments:
        bench = os.path.join(get_config(exp)["out_dir"], bench_dir)
        path = os.path.join(bench, f"delta_{delta:g}_metrics.npz")
        if not os.path.exists(path):
            return None, None, None, None, None
        cpath = os.path.join(bench, "clusters.json")
        if not os.path.exists(cpath):
            raise FileNotFoundError(f"{cpath} missing: run analysis/query_clusters.py")
        c = load_json(cpath)
        clusters["primary"] += c["primary"]
        clusters["sensitivity"] += c["sensitivity"]
        data = np.load(path)
        summaries.append(load_json(os.path.join(bench, f"delta_{delta:g}_summary.json")))
        rpath = os.path.join(bench, f"delta_{delta:g}_realism.json")
        if os.path.exists(rpath):
            realism.append(load_json(rpath))
        else:
            print(f"  warning: {rpath} missing (run realism_matched.py)")
        keys = [k.split("|") for k in data.files]
        for method in sorted({k[0] for k in keys}):
            seeds = sorted({k[1] for k in keys if k[0] == method}, key=int)
            for metric in METRICS:
                if f"{method}|{seeds[0]}|{metric}" not in data.files:
                    continue
                stack = np.stack([data[f"{method}|{s}|{metric}"] for s in seeds])  # (S, B, K) or (S, B)
                with warnings.catch_warnings():  # NaN: candidates a retrieval method could not produce
                    warnings.simplefilter("ignore", RuntimeWarning)
                    window = np.nanmean(stack, axis=tuple(range(2, stack.ndim))) if stack.ndim > 2 else stack
                    per_window.setdefault(method, {}).setdefault(metric, []).append(np.nanmean(window, axis=0))
                    per_seed.setdefault(method, {}).setdefault(metric, []).append(np.nanmean(window, axis=1))
    for method in per_window:
        for metric in per_window[method]:
            per_window[method][metric] = np.concatenate(per_window[method][metric])
            per_seed[method][metric] = np.mean(np.stack(per_seed[method][metric]), axis=0)
    clusters = {k: np.asarray(v) for k, v in clusters.items()}
    return per_window, per_seed, summaries, realism, clusters


def block_ranks(table, higher_is_better):
    from scipy.stats import rankdata
    s = np.asarray(table, float)
    return rankdata(-s if higher_is_better else s, axis=1).tolist()


def significant_pairs(avg_rank, cd):
    """Pairs (better, worse) whose average ranks differ by more than the Nemenyi critical difference."""
    return [[MAIN_METHODS[i], MAIN_METHODS[j]] for i in range(len(MAIN_METHODS)) for j in range(len(MAIN_METHODS))
            if avg_rank[j] - avg_rank[i] > cd]


def block_entry(experiments, delta, bench_dir="benchmark", with_tests=True):
    """Statistics of one dataset-target block (None if results are missing)."""
    per_window, per_seed, summaries, realism, clusters = load_block(experiments, delta, bench_dir)
    if per_window is None:
        return None
    prim, sens = clusters["primary"], clusters["sensitivity"]
    has_sens = len(set(sens)) != len(set(prim))
    entry = {"n_windows": int(len(per_window["PhysDiffCF"]["robust_vp"])), "n_clusters": int(len(set(prim))),
             "n_clusters_sens": int(len(set(sens))) if has_sens else None, "methods": {}, "tests": []}
    for method, metrics in per_window.items():
        entry["methods"][method] = {}
        for metric, values in metrics.items():
            mean, lo, hi = cluster_bootstrap_ci(values, prim)
            _, lo_w, hi_w = bootstrap_ci(values)
            seed_means = per_seed[method][metric]
            entry["methods"][method][metric] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "ci_lo_window": lo_w,
                                                "ci_hi_window": hi_w, "seed_sd": float(np.nanstd(seed_means))}
            if has_sens:
                _, lo_s, hi_s = cluster_bootstrap_ci(values, sens)
                entry["methods"][method][metric].update(ci_lo_sens=lo_s, ci_hi_sens=hi_s)
        # RUL-matched discriminative score; complete only when every fold has it
        disc = [r["methods"][method]["score"] for r in realism if method in r["methods"]]
        complete = len(disc) == len(experiments)
        entry["methods"][method]["discriminative"] = float(np.mean(disc)) if complete else None
        secs = [s["summary"][method].get("seconds_per_query") for s in summaries if method in s["summary"]]
        entry["methods"][method]["seconds_per_query"] = float(np.mean(secs)) if secs else None

    control = [r["methods"]["Real (training units)"]["score"] for r in realism]
    entry["real_control_discriminative"] = float(np.mean(control)) if len(control) == len(experiments) else None
    if not with_tests:
        return entry

    # paired tests for each instance of the framework; Holm correction within each reference.
    # Primary: cluster sign-flip test; kept for comparison: window-level Wilcoxon (p_window, p_holm_window)
    # and, for the wind farm, seven-day blocks (p_sens, p_holm_sens).
    for ref in [r for r in OURS if r in per_window]:
        others = MAIN_METHODS + (ABLATIONS + TUNED_BASELINES + [TRANSFERRED] if ref == "PhysDiffCF" else [])
        tests = []
        for other in [m for m in others if m != ref and m in per_window]:
            if ref != "PhysDiffCF" and other == "PhysDiffCF":
                continue  # already tested with PhysDiffCF as reference
            for metric in TESTED:
                if metric not in per_window[other]:
                    continue
                a, b = per_window[ref][metric], per_window[other][metric]
                t = paired_cluster_test(a, b, prim)
                keep = np.isfinite(a) & np.isfinite(b)
                t["p_window"] = paired_test(a[keep], b[keep])["p"] if keep.any() else float("nan")
                if has_sens:
                    t["p_sens"] = paired_cluster_test(a, b, sens)["p"]
                tests.append({"reference": ref, "other": other, "metric": metric, **t})
        for field, holm_field in (("p", "p_holm"), ("p_window", "p_holm_window"), ("p_sens", "p_holm_sens")):
            if tests and field in tests[0]:
                pv = np.nan_to_num(np.asarray([t[field] for t in tests], float), nan=1.0)
                for t, p_adj in zip(tests, holm(pv)):
                    t[holm_field] = float(p_adj)
        entry["tests"] += tests
    return entry


def rank_summary(table, labels, higher_is_better=True):
    res = friedman_nemenyi(np.asarray(table), higher_is_better=higher_is_better)
    out = {"methods": MAIN_METHODS, "blocks": labels, **res,
           "block_ranks": block_ranks(table, higher_is_better),
           "significant_pairs": significant_pairs(res["avg_rank"], res["nemenyi_cd"])}
    bd = bonferroni_dunn(res["avg_rank"], res["n_blocks"], MAIN_METHODS.index(BD_CONTROL))
    out["bonferroni_dunn"] = {"control": BD_CONTROL, "comparisons": {MAIN_METHODS[j]: v for j, v in bd.items()}}
    return out


def battery_all_eligible():
    """Battery folds evaluated on every eligible query (no reachability rule): rates over all queries and
    separately over the reachable and the unreachable ones (benchmark_allq/, run_benchmark --all-eligible)."""
    out = {}
    for delta in get_config(BLOCKS["Battery"][0])["targets"]:
        for exp in BLOCKS["Battery"]:
            bench = os.path.join(get_config(exp)["out_dir"], "benchmark_allq")
            path = os.path.join(bench, f"delta_{delta:g}_metrics.npz")
            if not os.path.exists(path):
                continue
            reach = np.asarray(load_json(os.path.join(bench, "queries.json"))["reachable"], bool)
            data = np.load(path)
            res = {"n": int(len(reach)), "n_reachable": int(reach.sum())}
            for method in MAIN_METHODS:
                seeds = sorted({k.split("|")[1] for k in data.files if k.startswith(method + "|")}, key=int)
                if not seeds:
                    continue
                res[method] = {}
                for metric in ("robust_vp", "valid", "proximity"):
                    stack = np.stack([data[f"{method}|{s}|{metric}"] for s in seeds])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        w = np.nanmean(np.nanmean(stack, axis=2), axis=0)
                        res[method][metric] = {"all": float(np.nanmean(w)),
                                               "reachable": float(np.nanmean(w[reach])) if reach.any() else None,
                                               "unreachable": float(np.nanmean(w[~reach])) if (~reach).any() else None}
            out.setdefault(f"{delta:g}", {})[exp] = res
    return out


def main():
    out = {"blocks": {}, "ranks": {}}
    rank_table = {m: [] for m in ("robust_vp", "vp", "proximity", "independent_valid")}
    block_labels = []
    for block, experiments in {**BLOCKS, **VARIANT_BLOCKS}.items():
        is_variant = block in VARIANT_BLOCKS
        for delta in get_config(experiments[0])["targets"]:
            entry = block_entry(experiments, delta)
            if entry is None:
                print(f"skip {block} delta={delta:g}: results missing")
                continue
            out["blocks"][f"{block}|{delta:g}"] = entry
            print(f"  {block}|{delta:g}: {entry['n_windows']} windows, {entry['n_clusters']} clusters", flush=True)
            if is_variant:
                continue
            block_labels.append(f"{block}|{delta:g}")
            for metric in rank_table:
                rank_table[metric].append([entry["methods"][m][metric]["mean"] for m in MAIN_METHODS])

    for metric, table in rank_table.items():
        if len(table) >= 2:
            out["ranks"][metric] = rank_summary(table, block_labels, higher_is_better=metric not in LOWER_IS_BETTER)

    # continuity check: the RUL blocks alone (the comparison before the wind data set was added)
    rul = [i for i, b in enumerate(block_labels) if b.split("|")[0] in RUL_BLOCKS]
    if 2 <= len(rul) < len(block_labels):
        res = friedman_nemenyi(np.asarray(rank_table["robust_vp"])[rul], higher_is_better=True)
        out["ranks"]["robust_vp_rul"] = {"methods": MAIN_METHODS, "blocks": [block_labels[i] for i in rul], **res}

    # The two extensions of a data set share their query windows, so the blocks above are not
    # independent. Primary across-dataset inference: average over extensions and rank per data set.
    datasets = sorted({b.split("|")[0] for b in block_labels}, key=[b.split("|")[0] for b in block_labels].index)
    table = np.asarray(rank_table["robust_vp"])
    per_dataset = {ds: table[[i for i, b in enumerate(block_labels) if b.split("|")[0] == ds]].mean(axis=0)
                   for ds in datasets}
    if len(per_dataset) >= 2:
        out["ranks"]["robust_vp_by_dataset"] = rank_summary([per_dataset[d] for d in datasets], datasets)
        out["ranks"]["robust_vp_by_dataset"]["scores"] = {d: per_dataset[d].tolist() for d in datasets}

    # Sensitivity (descriptive, low power): the four C-MAPSS subsets come from one simulator, so
    # average their scores and rank the four application domains.
    domains = {d: [ds for ds in members if ds in per_dataset] for d, members in DOMAINS.items()}
    domains = {d: m for d, m in domains.items() if m}
    if len(domains) >= 2:
        dom_table = [np.mean([per_dataset[ds] for ds in m], axis=0) for m in domains.values()]
        out["ranks"]["robust_vp_by_domain"] = rank_summary(dom_table, list(domains))
        out["ranks"]["robust_vp_by_domain"]["scores"] = {d: t.tolist() for d, t in zip(domains, dom_table)}

    out["battery_all_eligible"] = battery_all_eligible()
    path = os.path.join(RESULTS_ROOT, "aggregate.json")
    save_json(out, path)
    print(f"saved {path} ({len(out['blocks'])} blocks)")


if __name__ == "__main__":
    main()
