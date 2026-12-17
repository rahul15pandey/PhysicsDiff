"""Statistics for the benchmark: bootstrap CIs, paired tests with Holm correction,
Friedman / Nemenyi average ranks across data sets, and Bonferroni-Dunn comparisons
with a control method.

Metrics are first averaged over the K candidates and over generation seeds within a
query window, so repeated evaluations of one window are never treated as independent
observations. Windows of one asset (engine, plate, battery cell) or of one period
(wind: a calendar day, all turbines) are correlated, so the primary intervals and
tests resample whole clusters of windows (cluster_bootstrap_ci, paired_cluster_test).
The window-level versions (bootstrap_ci, paired_test) are kept for comparison.
"""

import numpy as np
from scipy import stats

# Critical values of the studentized range statistic / sqrt(2) for alpha = 0.05 (Demsar, 2006).
_NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
                11: 3.219, 12: 3.268, 13: 3.313}


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _cluster_sums(values, clusters):
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    keep = np.isfinite(values)
    values, clusters = values[keep], clusters[keep]
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(float)
    return values, sums, counts


def cluster_bootstrap_ci(values, clusters, n_boot=10000, alpha=0.05, seed=0):
    """Mean over windows with a percentile interval from resampling whole clusters (with replacement)."""
    values, sums, counts = _cluster_sums(values, clusters)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_cluster_test(a, b, clusters, n_perm=10000, seed=0):
    """Paired comparison with clusters of windows as the unit of resampling.

    The statistic is the mean window-level difference a - b. Its two-sided p-value comes from
    a sign-flip permutation test that flips the summed difference of each cluster (valid when
    the differences of a cluster are exchangeable in sign under the null); the interval is a
    cluster bootstrap of the mean difference. Pairs with a missing value are dropped.
    """
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    keep = np.isfinite(a) & np.isfinite(b)
    diff, clusters = a[keep] - b[keep], clusters[keep]
    if len(diff) == 0:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p": float("nan"),
                "n": 0, "n_clusters": 0}
    _, sums, counts = _cluster_sums(diff, clusters)
    n = counts.sum()
    observed = sums.sum() / n
    if np.allclose(sums, 0):
        p = 1.0
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(sums)))
        null = np.abs(signs @ sums) / n
        p = float((1 + np.sum(null >= abs(observed) - 1e-12)) / (n_perm + 1))
    mean, lo, hi = cluster_bootstrap_ci(diff, clusters, seed=seed)
    return {"mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "p": p, "n": int(len(diff)), "n_clusters": int(len(sums))}


def bonferroni_dunn(avg_rank, n_blocks, control, n_comparisons=None):
    """Comparison of every method with a control on average ranks (Demsar, 2006).

    z = (R_j - R_control) / sqrt(k(k+1)/(6N)); positive z means the method ranks better
    (lower average rank) than the control. Returns per method: z, one-sided p (method better
    than the control) and two-sided p, each also Bonferroni-adjusted over n_comparisons
    (default k - 1, every other method against the control).
    """
    r = np.asarray(avg_rank, float)
    k = len(r)
    m = n_comparisons or (k - 1)
    se = np.sqrt(k * (k + 1) / (6.0 * n_blocks))
    out = {}
    for j in range(k):
        if j == control:
            continue
        z = (r[control] - r[j]) / se
        p1, p2 = float(stats.norm.sf(z)), float(2 * stats.norm.sf(abs(z)))
        out[j] = {"z": float(z), "p_one_sided": p1, "p_two_sided": p2,
                  "p_one_sided_adj": min(1.0, m * p1), "p_two_sided_adj": min(1.0, m * p2), "n_comparisons": m}
    return out


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def paired_test(a, b):
    """Two-sided Wilcoxon signed-rank on per-window values plus a bootstrap CI of the mean difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
    mean, lo, hi = bootstrap_ci(diff)
    return {"mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "p": p, "n": int(len(diff))}


def friedman_nemenyi(score_table, higher_is_better=True):
    """score_table: (n_blocks, n_methods). Returns average ranks, Friedman p and Nemenyi CD."""
    s = np.asarray(score_table, float)
    ranks = stats.rankdata(-s if higher_is_better else s, axis=1)
    n_blocks, k = s.shape
    chi2, p = stats.friedmanchisquare(*[s[:, j] for j in range(k)]) if k > 2 else (float("nan"), float("nan"))
    q = _NEMENYI_Q05.get(k, float("nan"))
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n_blocks))
    return {"avg_rank": ranks.mean(axis=0).tolist(), "friedman_chi2": float(chi2), "friedman_p": float(p),
            "nemenyi_cd": float(cd), "n_blocks": int(n_blocks)}
