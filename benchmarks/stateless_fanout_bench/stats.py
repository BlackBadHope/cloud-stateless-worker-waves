from __future__ import annotations
import math
import random
from typing import Sequence


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one_tail)


def wilcoxon_signed_rank_z(diffs: Sequence[float]) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank normal-approx Z and two-sided p-value (handles ties)."""
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0
    nz.sort(key=lambda x: x[0])
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and nz[j + 1][0] == nz[i][0]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[t] = avg_r
        tie_len = j - i + 1
        if tie_len > 1:
            tie_counts.append(tie_len)
        i = j + 1
    w_plus = sum(r for r, (_, s) in zip(ranks, nz) if s > 0)
    mu = n * (n + 1) / 4.0
    tie_corr = sum(t ** 3 - t for t in tie_counts) / 48.0
    var = max(0.0, (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr)
    sigma = math.sqrt(var)
    if sigma == 0.0:
        return 0.0, 1.0
    z = (w_plus - mu) / sigma
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return round(z, 4), round(p, 6)


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap CI for the sample mean."""
    assert len(values) > 0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2.0) * n_boot)]
    hi = means[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))]
    return round(sum(values) / n, 4), round(lo, 4), round(hi, 4)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        running_max = max(running_max, min(1.0, (m - rank) * p))
        adj[orig_idx] = round(running_max, 6)
    return adj


def paired_non_inferiority_z(n_total: int, b_sl_only: int, c_sf_only: int, margin: float = 0.05) -> tuple[float, float, float]:
    """One-sided Wald/Tango paired non-inferiority test for H0: (p_sl - p_sf) <= -margin.
    Returns (diff_obs, z_stat, one_sided_p).
    """
    assert n_total > 0 and b_sl_only >= 0 and c_sf_only >= 0 and (b_sl_only + c_sf_only) <= n_total
    diff = (b_sl_only - c_sf_only) / n_total
    # Paired variance of (p_sl - p_sf): (b + c)/n^2 - (b - c)^2 / n^3
    var_d = ((b_sl_only + c_sf_only) / (n_total ** 2)) - (((b_sl_only - c_sf_only) ** 2) / (n_total ** 3))
    se = math.sqrt(max(var_d, 1e-12))
    z = (diff + margin) / se
    p_one_sided = 0.5 * math.erfc(z / math.sqrt(2.0))
    return round(diff, 4), round(z, 4), round(p_one_sided, 6)


def tango_non_inferiority_z(n_total: int, b_sl_only: int, c_sf_only: int, margin: float = 0.109) -> tuple[float, float, float]:
    """Exact Tango (1998) constrained score one-sided paired non-inferiority test for H0: (p_sl - p_sf) <= -margin.
    Under boundary H0: p_sl - p_sf = -margin, constrained MLE for q21 = P(SL=0, SF=1) satisfies:
      A*q^2 + B*q + C = 0 where A = 2*n, B = -n*margin*(2 - margin) - (b + c), C = c*margin*(1 - margin) ...
    Using Tango (1998) exact closed-form constrained estimator for p21_hat = c_hat/n.
    """
    assert n_total > 0 and b_sl_only >= 0 and c_sf_only >= 0 and (b_sl_only + c_sf_only) <= n_total and 0.0 < margin < 1.0
    d = margin
    # Tango (1998) Statistics in Medicine eq. (2): constrained MLE for q21 = P(SF=1, SL=0) under p_sl - p_sf = -d
    A = 2.0 * n_total
    B = -(b_sl_only + c_sf_only) - n_total * d * (2.0 - d)
    # Wait: exact Tango quadratic for p21_tilde when delta0 = -d (so p12 - p21 = -d => p12 = p21 - d, wait p21 >= d):
    # Likelihood proportional to (p21 - d)^b * p21^c * (1 - 2*p21 + d)^(n - b - c)
    # Derivative wrt p21 = 0 => 2*n*p21^2 - (2*n*d + b + c + n*d_adj)... Solve cleanly via bisection on [d, (1+d)/2] for exact MLE!
    lo, hi = d + 1e-12, 0.5 * (1.0 + d) - 1e-12
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p12 = mid - d
        p_conc = 1.0 - 2.0 * mid + d
        # d(log L)/d(p21) = b/p12 + c/mid - 2*(n - b - c)/p_conc
        grad = (b_sl_only / p12 if b_sl_only > 0 else 0.0) + (c_sf_only / mid if c_sf_only > 0 else 0.0) - 2.0 * (n_total - b_sl_only - c_sf_only) / p_conc
        if grad > 0:
            lo = mid
        else:
            hi = mid
    q21_hat = 0.5 * (lo + hi)
    # Tango score variance at boundary: 2*q21_hat - d*(1 + d)
    var_tango = max(1e-12, (2.0 * q21_hat - d * (1.0 + d)) / n_total)
    diff = (b_sl_only - c_sf_only) / n_total
    z = (diff + d) / math.sqrt(var_tango)
    p_one_sided = 0.5 * math.erfc(z / math.sqrt(2.0))
    return round(diff, 4), round(z, 4), round(p_one_sided, 6)
