"""Shared statistics: bootstrap, Wilson, Fisher exact, Holm, AUROC."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats


def bootstrap_ci(
    x: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    statistic=np.mean,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (point, lo, hi)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(statistic(x))
    boots = np.empty(n_boot)
    n = len(x)
    for i in range(n_boot):
        boots[i] = float(statistic(x[rng.integers(0, n, size=n)]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def bootstrap_bca_ci(
    x: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """BCa CI for the mean via scipy.stats.bootstrap when available."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return bootstrap_ci(x, n_boot=n_boot, alpha=alpha, seed=seed)
    res = scipy_stats.bootstrap(
        (x,),
        np.mean,
        n_resamples=n_boot,
        confidence_level=1 - alpha,
        method="BCa",
        random_state=seed,
    )
    point = float(np.mean(x))
    return point, float(res.confidence_interval.low), float(res.confidence_interval.high)


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Wilson score interval for binomial proportion. Returns (p, lo, hi)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z = float(scipy_stats.norm.ppf(1 - alpha / 2))
    den = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / den
    half = (z / den) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return float(p), float(center - half), float(center + half)


def fisher_exact(table: np.ndarray) -> Tuple[float, float]:
    """Two-sided Fisher exact test. Returns (odds_ratio, pvalue)."""
    table = np.asarray(table, dtype=int)
    oddsratio, p = scipy_stats.fisher_exact(table)
    return float(oddsratio), float(p)


def holm_correct(pvalues: Sequence[float]) -> List[float]:
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        rank = m - i
        val = min(1.0, p[idx] * rank)
        running = max(running, val)
        adj[idx] = running
    # enforce monotonicity in sorted order
    sorted_adj = adj[order]
    for i in range(1, m):
        sorted_adj[i] = max(sorted_adj[i], sorted_adj[i - 1])
    out = np.empty(m)
    out[order] = sorted_adj
    return [float(v) for v in out]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann–Whitney AUROC with midranks for ties."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        # midrank for ties (1-indexed average)
        mid = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = mid
        i = j
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auroc_ci(
    pos: Iterable[float],
    neg: Iterable[float],
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    pos = np.asarray(list(pos), dtype=float)
    neg = np.asarray(list(neg), dtype=float)
    a0 = auroc(pos, neg)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        p = pos[rng.integers(0, len(pos), size=len(pos))]
        n = neg[rng.integers(0, len(neg), size=len(neg))]
        boots.append(auroc(p, n))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return float(a0), float(lo), float(hi)
