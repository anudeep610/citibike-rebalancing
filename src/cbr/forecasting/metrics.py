"""Forecast metrics on unscaled trip counts.

Arrays are (n, H, Z, 2): n issue slots, horizon, zone, direction (0 pickups, 1 dropoffs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def basic(y: np.ndarray, p: np.ndarray) -> dict:
    """MAE, RMSE and WAPE = sum|e| / sum y."""
    e = p - y
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WAPE": float(np.abs(e).sum() / max(y.sum(), 1e-9))}


def decision_error(y: np.ndarray, p: np.ndarray) -> float:
    """MAE of the next-hour (h = 0, 1) net inflow per zone: sum_h (dropoffs - pickups).

    This is the quantity the RL agent actually looks at.
    """
    net = lambda a: (a[:, :2, :, 1] - a[:, :2, :, 0]).sum(axis=1)  # (n, Z)
    return float(np.abs(net(p) - net(y)).mean())


def summarize(y: np.ndarray, p: np.ndarray, naive: np.ndarray) -> dict:
    """All headline metrics, with skill = 1 - MAE / MAE(seasonal naive)."""
    out = basic(y, p)
    out["skill"] = 1.0 - out["MAE"] / np.abs(naive - y).mean()
    out["decision_MAE"] = decision_error(y, p)
    return out


def breakdown(y: np.ndarray, p: np.ndarray, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """MAE per label for several groupings.

    ``groups`` maps a name to labels of length n (per issue slot) or shape (n, H) (per target slot),
    or (Z,) for the groups named 'zone' and 'region' (broadcast over n).
    """
    ae = np.abs(p - y)  # (n, H, Z, 2)
    rows = []
    for name, lab in groups.items():
        lab = np.asarray(lab)
        for v in np.unique(lab):
            if name in ("zone", "region"):  # per-zone labels, length Z
                m = np.abs(ae[:, :, lab == v, :]).mean()
            elif lab.ndim == 1 and len(lab) == len(y):
                m = ae[lab == v].mean()
            else:  # (n, H)
                sel = lab == v
                m = ae.mean(axis=(2, 3))[sel].mean()
            rows.append({"group": name, "value": v, "MAE": float(m)})
    return pd.DataFrame(rows)
