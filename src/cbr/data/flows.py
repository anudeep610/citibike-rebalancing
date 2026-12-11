"""Zone flows and grid frames: trips counted per 30-minute slot."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_grid_cells(st: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add ``grid_row`` / ``grid_col`` to the station table (row 0 = north).

    The grid covers the bounding box of Manhattan stations padded by ``grid.pad_m``.
    Non-Manhattan stations get -1.
    """
    g = cfg["grid"]
    man = st["is_manhattan"].to_numpy()
    lat, lon = st.loc[man, "lat"], st.loc[man, "lon"]
    pad_lat = g["pad_m"] / 110_570
    pad_lon = g["pad_m"] / (111_320 * np.cos(np.radians(lat.mean())))
    lat_min, lat_max = lat.min() - pad_lat, lat.max() + pad_lat
    lon_min, lon_max = lon.min() - pad_lon, lon.max() + pad_lon
    st = st.copy()
    st["grid_row"], st["grid_col"] = -1, -1
    row = np.floor((lat_max - lat) / (lat_max - lat_min) * g["rows"]).astype(int).clip(0, g["rows"] - 1)
    col = np.floor((lon - lon_min) / (lon_max - lon_min) * g["cols"]).astype(int).clip(0, g["cols"] - 1)
    st.loc[man, "grid_row"], st.loc[man, "grid_col"] = row.to_numpy(), col.to_numpy()
    return st


def slot_index(times: pd.Series, t0: pd.Timestamp, n_slots: int, slot_minutes: int = 30) -> np.ndarray:
    """Slot number of each timestamp relative to ``t0``; values outside [0, n_slots) become -1."""
    minutes = (times - t0).dt.total_seconds().to_numpy() // 60
    t = (minutes // slot_minutes).astype(np.int64)
    t[(t < 0) | (t >= n_slots)] = -1
    return t


def accumulate(trips: pd.DataFrame, lookup: pd.DataFrame, t0: pd.Timestamp, flows: np.ndarray,
               grid: np.ndarray, slot_minutes: int = 30) -> None:
    """Add one batch of trips into ``flows`` (T, Z, 2) and ``grid`` (T, rows, cols, 2), in place.

    Args:
        trips: cleaned trips (needs started_at, ended_at, start_station_id, end_station_id).
        lookup: DataFrame indexed by station_id with columns zone, grid_row, grid_col
            (zone = -1 for stations that are not in Manhattan or are unknown).
        t0: timestamp of slot 0.
    Pickups count at the start time of the start station, dropoffs at the end time of the end station.
    """
    n_slots = flows.shape[0]
    for d, (tcol, scol) in enumerate([("started_at", "start_station_id"), ("ended_at", "end_station_id")]):
        t = slot_index(trips[tcol], t0, n_slots, slot_minutes)
        z = trips[scol].map(lookup["zone"]).fillna(-1).to_numpy().astype(np.int64)
        ok = (t >= 0) & (z >= 0)
        np.add.at(flows, (t[ok], z[ok], d), 1)
        r = trips[scol].map(lookup["grid_row"]).fillna(-1).to_numpy().astype(np.int64)
        c = trips[scol].map(lookup["grid_col"]).fillna(-1).to_numpy().astype(np.int64)
        np.add.at(grid, (t[ok], r[ok], c[ok], d), 1)
