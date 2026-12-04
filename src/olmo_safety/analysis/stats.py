"""Statistical building blocks.

* ``wilson_ci``           interval for a single proportion (Wilson, 1927)
* ``newcombe_paired_ci``  interval for the change in a proportion when the same
                          prompts are measured twice (Newcombe, 1998, method 10).
                          Well behaved even when very few prompts change.
* ``mcnemar_exact``       exact test for that same paired change (McNemar, 1947)
* ``holm``                Holm (1979) correction for many tests
* ``cluster_bootstrap``   resample whole prompts, keeping all of a prompt's rows together
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes out of n. Returns (nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def _paired_table(before: Sequence[int], after: Sequence[int]) -> tuple[int, int, int, int]:
    b = np.asarray(before, dtype=int)
    a = np.asarray(after, dtype=int)
    if b.shape != a.shape:
        raise ValueError("before and after must be the same length")
    both = int(((b == 1) & (a == 1)).sum())
    only_before = int(((b == 1) & (a == 0)).sum())
    only_after = int(((b == 0) & (a == 1)).sum())
    neither = int(((b == 0) & (a == 0)).sum())
    return both, only_before, only_after, neither


def newcombe_paired_ci(before: Sequence[int], after: Sequence[int],
                       alpha: float = 0.05) -> tuple[float, float, float]:
    """Change in proportion (after - before) with Newcombe's method-10 interval.

    Returns (difference, lower, upper). Each element of before/after is 0/1 for
    the same prompt measured at the two stages.
    """
    e, f, g, h = _paired_table(after, before)  # rows = after, cols = before
    n = e + f + g + h
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p1 = (e + f) / n          # proportion 1 at "after"
    p2 = (e + g) / n          # proportion 1 at "before"
    l1, u1 = wilson_ci(e + f, n, alpha)
    l2, u2 = wilson_ci(e + g, n, alpha)
    denom = (e + f) * (g + h) * (e + g) * (f + h)
    phi = (e * h - f * g) / np.sqrt(denom) if denom > 0 else 0.0
    d = p1 - p2
    delta = np.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = np.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return float(d), float(max(-1.0, d - delta)), float(min(1.0, d + eps))


def mcnemar_exact(before: Sequence[int], after: Sequence[int]) -> float:
    """Two-sided exact McNemar p-value (binomial test on prompts that changed)."""
    _, only_before, only_after, _ = _paired_table(before, after)
    changed = only_before + only_after
    if changed == 0:
        return 1.0
    return float(stats.binomtest(only_after, changed, 0.5, alternative="two-sided").pvalue)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs are left as NaN and not counted)."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return adj
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def cluster_bootstrap(df: pd.DataFrame, cluster: str, stat: Callable[[pd.DataFrame], float],
                      reps: int, seed: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile interval, resampling whole clusters (prompts)."""
    point = float(stat(df))
    df = df.reset_index(drop=True)
    rows = list(df.groupby(cluster, sort=False).indices.values())
    if not rows:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(rows), len(rows))
        sample = df.iloc[np.concatenate([rows[i] for i in pick])]
        v = stat(sample)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    return point, float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
