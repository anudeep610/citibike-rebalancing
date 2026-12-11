"""Model-free forecast sources: none, perfect, seasonal_naive."""
from __future__ import annotations

import numpy as np

H = 4  # forecast horizon in slots


def export_basic(flows: np.ndarray, day_indices: list[int], episode_start: int, steps: int, seasonal_lag: int) -> dict[str, np.ndarray]:
    """Build forecasts for each (day, step) issue slot ``t = day*48 + episode_start + k``.

    Args:
        flows: (T, Z, 2) trips per slot on the timeline the days belong to.
        day_indices: day index (on that timeline) of each day to forecast.
    Returns {source: array (n_days, steps, H, Z, 2) float32}; ``perfect`` is 0 beyond the timeline end;
    ``seasonal_naive`` uses the flow at slot t+h-seasonal_lag (0 if before the timeline start).
    """
    T, Z = flows.shape[0], flows.shape[1]
    out = {k: np.zeros((len(day_indices), steps, H, Z, 2), dtype=np.float32) for k in ("none", "perfect", "seasonal_naive")}
    for i, d in enumerate(day_indices):
        for k in range(steps):
            t = d * 48 + episode_start + k
            for h in range(H):
                if t + h < T:
                    out["perfect"][i, k, h] = flows[t + h]
                if 0 <= t + h - seasonal_lag < T:
                    out["seasonal_naive"][i, k, h] = flows[t + h - seasonal_lag]
    return out
