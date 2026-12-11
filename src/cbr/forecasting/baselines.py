"""Forecast baselines. All return unscaled predictions of shape (n, 4, Z, 2)."""
from __future__ import annotations

import numpy as np

from cbr.forecasting.datasets import H


def seasonal_naive(counts: np.ndarray, ts: np.ndarray, lag: int = 336) -> np.ndarray:
    """y_hat[t+h] = counts[t+h-lag] (same slot one week earlier). counts: (T, 40) unscaled."""
    idx = ts[:, None] + np.arange(H)[None, :] - lag
    return counts[idx].reshape(len(ts), H, -1, 2)


def fit_hist_avg(counts: np.ndarray, slot_of_day: np.ndarray, weekend_hol: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Training mean of counts by (weekend-or-holiday, slot_of_day): table of shape (2, 48, 40)."""
    table = np.zeros((2, 48, counts.shape[1]), dtype=np.float32)
    for wk in (0, 1):
        for s in range(48):
            m = train_mask & (weekend_hol == wk) & (slot_of_day == s)
            table[wk, s] = counts[m].mean(axis=0)
    return table


def hist_avg(table: np.ndarray, slot_of_day: np.ndarray, weekend_hol: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Look up the historical average for each target slot t+h."""
    idx = ts[:, None] + np.arange(H)[None, :]
    return table[weekend_hol[idx].astype(int), slot_of_day[idx]].reshape(len(ts), H, -1, 2)
