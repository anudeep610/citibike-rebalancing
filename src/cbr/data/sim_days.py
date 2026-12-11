"""Simulator day files: the trips one RL episode replays."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPISODE_START_MIN = 360    # 06:00
EPISODE_END_MIN = 1440     # 24:00


def build_sim_day(trips: pd.DataFrame, day: pd.Timestamp, sim_index: pd.Series) -> dict[str, np.ndarray]:
    """Arrays for one date.

    Args:
        trips: cleaned trips (any month); only rows with ``started_at`` on ``day`` are used.
        day: midnight timestamp of the date.
        sim_index: station_id -> sim_index (Manhattan stations; others missing -> -1).

    Returns dict with int32 arrays ``start_idx, end_idx, start_min, end_min``. ``end_min`` may be >= 1440.
    A trip is kept if its pickup or its dropoff falls inside 06:00-24:00 at a Manhattan station.
    """
    t = trips[(trips["started_at"] >= day) & (trips["started_at"] < day + pd.Timedelta(days=1))]
    start_min = ((t["started_at"] - day).dt.total_seconds() // 60).to_numpy().astype(np.int32)
    end_min = ((t["ended_at"] - day).dt.total_seconds() // 60).to_numpy().astype(np.int32)
    si = t["start_station_id"].map(sim_index).fillna(-1).to_numpy().astype(np.int32)
    ei = t["end_station_id"].map(sim_index).fillna(-1).to_numpy().astype(np.int32)
    pick = (si >= 0) & (start_min >= EPISODE_START_MIN) & (start_min < EPISODE_END_MIN)
    drop = (ei >= 0) & (end_min >= EPISODE_START_MIN) & (end_min < EPISODE_END_MIN)
    keep = pick | drop
    order = np.argsort(start_min[keep], kind="stable")  # replay in order of start time
    return {"start_idx": si[keep][order], "end_idx": ei[keep][order],
            "start_min": start_min[keep][order], "end_min": end_min[keep][order]}
