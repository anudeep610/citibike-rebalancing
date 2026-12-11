"""Forecast errors at RL decision times (E1): standard MAE and the decision error of next-hour net inflow."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbr.sim.data import load_forecast


def errors_for_source(cfg: dict, source: str, dates: list[str], shift: bool = False) -> dict:
    """Errors of a forecast file against the true flows, over the given dates and all 36 decision steps.

    Returns {"MAE": mean |pred - true| over horizon, zone, direction;
             "decision_MAE": mean |net_pred - net_true| of the next-hour (h=0,1) net inflow per zone}.
    """
    proc = cfg["paths"]["processed"] / ("shift" if shift else "")
    flows = np.load(proc / "zone_flows.npy", mmap_mode="r")
    idx, pred = load_forecast(cfg, source, shift)
    day0 = pd.Timestamp(cfg["shift"]["timeline"][0] if shift else f"{cfg['data']['year']}-01-01")
    start, steps = cfg["time"]["episode_start_slot"], cfg["time"]["episode_steps"]
    abs_err, dec_err, n = 0.0, 0.0, 0
    for d in dates:
        base = (pd.Timestamp(d) - day0).days * 48 + start
        p = pred[idx[d]]                                   # (36, 4, 20, 2)
        t = np.stack([np.stack([flows[base + k + h] if base + k + h < len(flows) else np.zeros_like(flows[0]) for h in range(4)]) for k in range(steps)])
        abs_err += np.abs(p - t).mean(axis=(1, 2, 3)).sum()
        net = lambda a: (a[:, :2, :, 1] - a[:, :2, :, 0]).sum(axis=1)   # (36, Z)
        dec_err += np.abs(net(p) - net(t)).mean(axis=1).sum()
        n += steps
    return {"MAE": abs_err / n, "decision_MAE": dec_err / n}


def daily_precip(cfg: dict, dates: list[str], shift: bool = False) -> pd.Series:
    """Daily precipitation in mm for the given dates (hourly values appear twice per hour in the slot table, so halve)."""
    s = pd.read_parquet(cfg["paths"]["processed"] / ("shift" if shift else "") / "slots.parquet", columns=["date", "precip_mm"])
    daily = s.groupby("date")["precip_mm"].sum() / 2
    return daily.reindex(pd.to_datetime(dates))
