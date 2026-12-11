"""Loaders for simulator inputs: static arrays, per-day trip files and forecast files."""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

PICKUP, DROPOFF = 1, 0


def load_static(cfg: dict) -> dict[str, np.ndarray]:
    """Static arrays from ``sim_static.npz``."""
    with np.load(cfg["paths"]["processed"] / "sim_static.npz") as z:
        return {k: z[k] for k in z.files}


def load_day(cfg: dict, day, shift: bool = False) -> dict[str, np.ndarray]:
    """Trips of one date: start_idx, end_idx, start_min, end_min (int32)."""
    folder = cfg["paths"]["processed"] / ("shift" if shift else "") / "sim_days"
    with np.load(folder / f"{day}.npz") as z:
        return {k: z[k] for k in z.files}


def load_forecast(cfg: dict, source: str, shift: bool = False) -> tuple[dict[str, int], np.ndarray]:
    """Forecast file -> ({date string: row}, pred (n_days, 36, 4, 20, 2) float32 in trips)."""
    folder = cfg["paths"]["artifacts"] / "forecasts" / ("shift" if shift else "")
    with np.load(folder / f"{source}.npz") as z:
        dates, pred = [str(d) for d in z["dates"]], z["pred"]
    return {d: i for i, d in enumerate(dates)}, pred


@lru_cache(maxsize=4)
def calendar_flags(slots_path: str) -> dict[str, bool]:
    """date string -> True if weekend or holiday (from slots.parquet)."""
    s = pd.read_parquet(slots_path, columns=["date", "is_weekend", "is_holiday"]).drop_duplicates("date")
    return {str(d.date()): bool(w or h) for d, w, h in zip(s["date"], s["is_weekend"], s["is_holiday"])}


def build_events(day: dict[str, np.ndarray], start_min: int = 360, end_min: int = 1440) -> dict[str, np.ndarray]:
    """Sorted event arrays for one day.

    One PICKUP event (time = start_min) per ``sim_pickup`` trip and one DROPOFF event
    (time = end_min) per ``sim_dropoff`` trip, sorted by (time, type) with dropoffs (0) first.
    """
    si, ei, sm, em = day["start_idx"], day["end_idx"], day["start_min"], day["end_min"]
    j = np.arange(len(si), dtype=np.int32)
    pk = (si >= 0) & (sm >= start_min) & (sm < end_min)
    dp = (ei >= 0) & (em >= start_min) & (em < end_min)
    time = np.concatenate([sm[pk], em[dp]]).astype(np.int32)
    typ = np.concatenate([np.full(pk.sum(), PICKUP), np.full(dp.sum(), DROPOFF)]).astype(np.int32)
    stn = np.concatenate([si[pk], ei[dp]]).astype(np.int32)
    trip = np.concatenate([j[pk], j[dp]]).astype(np.int32)
    order = np.lexsort((typ, time))  # last key is primary: time, then type
    return {"time": time[order], "type": typ[order], "station": stn[order], "trip": trip[order], "n_trips": len(si)}
