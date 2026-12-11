"""Statistics helpers: paired Wilcoxon tests and cluster bootstrap for difference-in-differences."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank test on paired per-day values. Returns n, median difference (a - b) and p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return {"n": len(d), "median_diff": float(np.median(d)), "mean_diff": float(d.mean()), "p_value": p}


def bootstrap_ci(sample_fn, n_pre: int, n_post: int, reps: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap a statistic that depends on pre and post day indices.

    ``sample_fn(pre_idx, post_idx)`` returns the statistic for resampled day indices (drawn with replacement
    within each period; the same indices are used for all regions, so regions stay paired by day).
    Returns (point estimate on all days, 2.5% quantile, 97.5% quantile).
    """
    rng = np.random.default_rng(seed)
    point = sample_fn(np.arange(n_pre), np.arange(n_post))
    vals = [sample_fn(rng.integers(0, n_pre, n_pre), rng.integers(0, n_post, n_post)) for _ in range(reps)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def did(pre_a: np.ndarray, post_a: np.ndarray, pre_b: np.ndarray, post_b: np.ndarray) -> float:
    """Difference-in-differences of means: (post_a - pre_a) - (post_b - pre_b)."""
    return (post_a.mean() - pre_a.mean()) - (post_b.mean() - pre_b.mean())


def spearman(x, y) -> dict:
    """Spearman rank correlation with its p-value (descriptive when n is small)."""
    r = stats.spearmanr(x, y)
    return {"n": len(x), "rho": float(r.statistic), "p_value": float(r.pvalue)}


def mean_sd_over_seeds(df: pd.DataFrame, group: list[str], value: str) -> pd.DataFrame:
    """Per-seed mean over days first, then mean and sd over seeds (sd is NaN with a single seed)."""
    per_seed = df.groupby(group + ["seed"])[value].mean().reset_index()
    return per_seed.groupby(group)[value].agg(["mean", "std"]).rename(columns={"mean": f"{value}_mean", "std": f"{value}_seed_sd"}).reset_index()
