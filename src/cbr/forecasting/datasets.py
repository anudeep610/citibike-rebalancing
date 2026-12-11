"""Forecasting datasets.

Every function takes the timeline arrays as arguments, so the same code serves the main
(2024) timeline and the stress-test timeline. For an issue slot ``t`` the model predicts
the flows of slots t..t+3 and may only use information from slots < t, plus calendar and
weather of the *target* slots (an assumption: a perfect short-range weather forecast).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # keras is only needed for the PyDataset wrapper
    import keras
except ImportError:  # pragma: no cover
    keras = None

H = 4
COV_NAMES = ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday", "temp_z", "log1p_precip", "wind_z"]
MIN_ISSUE = 336  # the longest lag (one week) must exist


def flatten_counts(flows: np.ndarray) -> np.ndarray:
    """(T, Z, 2) -> (T, 2Z) in zone*2 + direction order."""
    return flows.reshape(flows.shape[0], -1).astype(np.float32)


def fit_stats(slots: pd.DataFrame, flows: np.ndarray, grid: np.ndarray | None, train_mask: np.ndarray) -> dict:
    """Scaling statistics from the forecast-train slots ONLY (never refit on val/test/stress data).

    Returns a JSON-serialisable dict: ``scale`` (40,), temperature and wind mean/std, grid max ``g``.
    """
    counts = flatten_counts(flows)
    stats = {
        "scale": (counts[train_mask].mean(axis=0) + 1.0).tolist(),
        "temp_mean": float(slots.loc[train_mask, "temp_c"].mean()), "temp_std": float(slots.loc[train_mask, "temp_c"].std()),
        "wind_mean": float(slots.loc[train_mask, "wind_kmh"].mean()), "wind_std": float(slots.loc[train_mask, "wind_kmh"].std()),
    }
    if grid is not None:
        stats["g"] = float(np.log1p(grid[train_mask].astype(np.float32)).max())
    return stats


def save_stats(stats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats))


def load_stats(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def build_cov(slots: pd.DataFrame, stats: dict) -> np.ndarray:
    """Per-slot covariates (T, 9) in ``COV_NAMES`` order; z-scores use the saved train statistics."""
    return np.column_stack([
        slots["tod_sin"], slots["tod_cos"], slots["dow_sin"], slots["dow_cos"],
        slots["is_weekend"].astype(float), slots["is_holiday"].astype(float),
        (slots["temp_c"] - stats["temp_mean"]) / stats["temp_std"],
        np.log1p(slots["precip_mm"]),
        (slots["wind_kmh"] - stats["wind_mean"]) / stats["wind_std"],
    ]).astype(np.float32)


class Windows:
    """Builds model inputs for arrays of issue slots, slicing the base arrays on demand.

    Args:
        counts_s: (T, 40) scaled counts.   cov: (T, 9) covariates.
        grid: optional (T, 48, 16, 2) uint16 raw grid frames;  g: grid normaliser.
    """

    def __init__(self, counts_s: np.ndarray, cov: np.ndarray, grid: np.ndarray | None = None, g: float = 1.0):
        self.counts_s, self.cov, self.grid, self.g = counts_s, cov, grid, g
        self.T = counts_s.shape[0]

    def valid_slots(self, t_lo: int = MIN_ISSUE, t_hi: int | None = None) -> np.ndarray:
        """All issue slots t with t >= 336 and t + 4 <= T (optionally limited to [t_lo, t_hi))."""
        hi = self.T - H + 1 if t_hi is None else min(t_hi, self.T - H + 1)
        return np.arange(max(t_lo, MIN_ISSUE), hi)

    def past_seq(self, ts: np.ndarray, L: int) -> np.ndarray:
        """(n, L, 49): counts and covariates of slots t-L .. t-1."""
        idx = ts[:, None] + np.arange(-L, 0)[None, :]
        return np.concatenate([self.counts_s[idx], self.cov[idx]], axis=2)

    def past_flat(self, ts: np.ndarray, L: int = 8) -> np.ndarray:
        """(n, 40*L): counts of slots t-L .. t-1, flattened."""
        idx = ts[:, None] + np.arange(-L, 0)[None, :]
        return self.counts_s[idx].reshape(len(ts), -1)

    def known(self, ts: np.ndarray, daily_lag: int = 48, seasonal_lag: int = 336) -> np.ndarray:
        """(n, 356): for h=0..3 concat(cov[t+h], counts[t+h-48], counts[t+h-336]); all lags are < t."""
        parts = []
        for h in range(H):
            parts += [self.cov[ts + h], self.counts_s[ts + h - daily_lag], self.counts_s[ts + h - seasonal_lag]]
        return np.concatenate(parts, axis=1)

    def grid_seq(self, ts: np.ndarray, L: int = 24) -> np.ndarray:
        """(n, L, 48, 16, 2): log1p(frames of slots t-L..t-1) / g."""
        idx = ts[:, None] + np.arange(-L, 0)[None, :]
        return np.log1p(self.grid[idx].astype(np.float32)) / self.g

    def y(self, ts: np.ndarray) -> np.ndarray:
        """(n, 160): scaled counts of slots t..t+3 flattened (h major, then zone*2+dir)."""
        idx = ts[:, None] + np.arange(H)[None, :]
        return self.counts_s[idx].reshape(len(ts), -1)

    def inputs(self, ts: np.ndarray, kind: str, lookback: int) -> dict[str, np.ndarray]:
        """Input dict for a model family: 'dense' (past_flat+known), 'rnn' (past_seq+known), 'cnn' (grid_seq+known)."""
        known = self.known(ts)
        if kind == "dense":
            return {"x": np.concatenate([self.past_flat(ts, lookback), known], axis=1)}
        if kind == "rnn":
            return {"past_seq": self.past_seq(ts, lookback), "known": known}
        if kind == "cnn":
            return {"grid_seq": self.grid_seq(ts, lookback), "known": known}
        raise ValueError(kind)


if keras is not None:
    class ForecastSequence(keras.utils.PyDataset):
        """Keras batch generator: windows are built per batch, never materialised all at once."""

        def __init__(self, windows: Windows, ts: np.ndarray, kind: str, lookback: int, batch_size: int,
                     shuffle: bool = False, seed: int = 0, **kw):
            super().__init__(**kw)
            self.w, self.ts, self.kind, self.lookback, self.bs = windows, np.asarray(ts), kind, lookback, batch_size
            self.shuffle, self.rng = shuffle, np.random.default_rng(seed)
            self.order = np.arange(len(self.ts))
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self) -> int:
            return int(np.ceil(len(self.ts) / self.bs))

        def __getitem__(self, i: int):
            ts = self.ts[self.order[i * self.bs:(i + 1) * self.bs]]
            return self.w.inputs(ts, self.kind, self.lookback), self.w.y(ts)

        def on_epoch_end(self) -> None:
            if self.shuffle:
                self.rng.shuffle(self.order)
