"""Stress-test (RQ2) data: map 2025 stations that did not exist in 2024."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from cbr.data.stations import _weighted_median


def _xy(lat, lon, lat0):
    """Local planar metres (x east, y north)."""
    return np.c_[np.asarray(lon) * 111_320 * np.cos(np.radians(lat0)), np.asarray(lat) * 110_570]


def new_station_table(trips: pd.DataFrame, known_ids: set[str]) -> pd.DataFrame:
    """Median coordinates and trip counts of station ids in ``trips`` that are not in ``known_ids``.

    Same rule as Phase 2: median start coordinates of classic-bike starts (>= 10 trips),
    otherwise the median over all starts and ends.
    """
    s = trips[["start_station_id", "start_lat", "start_lng", "rideable_type"]].set_axis(["station_id", "lat", "lon", "rt"], axis=1)
    e = trips[["end_station_id", "end_lat", "end_lng"]].set_axis(["station_id", "lat", "lon"], axis=1)
    s, e = s[~s["station_id"].isin(known_ids)], e[~e["station_id"].isin(known_ids)]
    both = pd.concat([s.drop(columns="rt"), e]).dropna()
    allm = both.groupby("station_id").agg(lat=("lat", "median"), lon=("lon", "median"), n_trips=("lat", "size"))
    classic = s[s["rt"] == "classic_bike"].dropna().groupby("station_id").agg(clat=("lat", "median"), clon=("lon", "median"), cn=("lat", "size"))
    out = allm.join(classic)
    use = out["cn"].fillna(0) >= 10
    out.loc[use, "lat"], out.loc[use, "lon"] = out.loc[use, "clat"], out.loc[use, "clon"]
    return out[["lat", "lon", "n_trips"]].reset_index()


def map_new_stations(new: pd.DataFrame, st: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign each new station to the nearest kept Manhattan station.

    ``mapped_sim_station_id`` is set when the nearest one is within ``new_station_sim_max_m``;
    ``mapped_zone`` when within ``new_station_flow_max_m`` (else -1). ``nearest_id`` and
    ``dist_m`` always describe the nearest kept Manhattan station.
    """
    sh = cfg["shift"]
    man = st[st["is_manhattan"]].reset_index(drop=True)
    lat0 = man["lat"].mean()
    tree = cKDTree(_xy(man["lat"], man["lon"], lat0))
    dist, idx = tree.query(_xy(new["lat"], new["lon"], lat0))
    out = new.copy()
    out["dist_m"] = dist
    out["nearest_id"] = man["station_id"].to_numpy()[idx]
    out["mapped_sim_station_id"] = np.where(dist <= sh["new_station_sim_max_m"], out["nearest_id"], "")
    out["mapped_zone"] = np.where(dist <= sh["new_station_flow_max_m"], man["zone"].to_numpy()[idx], -1)
    out["grid_row"] = np.where(dist <= sh["new_station_flow_max_m"], man["grid_row"].to_numpy()[idx], -1)
    out["grid_col"] = np.where(dist <= sh["new_station_flow_max_m"], man["grid_col"].to_numpy()[idx], -1)
    return out


def unmapped_share(new_map: pd.DataFrame, trips: pd.DataFrame, st: pd.DataFrame) -> float:
    """Share of 2025 Manhattan-area trips that have an endpoint at an unmappable new station.

    Our reading of the plan's wording. A new station is "Manhattan" if it lies in the Manhattan
    borough polygon (column ``is_manhattan`` of ``new_map``). Numerator: trips with a start or end
    at such a station whose ``mapped_zone`` is -1. Denominator: trips with a start or end at a kept
    Manhattan station or at a Manhattan-borough new station.
    """
    man_known = set(st.loc[st["is_manhattan"], "station_id"])
    man_new = set(new_map.loc[new_map["is_manhattan"], "station_id"])
    bad_new = set(new_map.loc[new_map["is_manhattan"] & (new_map["mapped_zone"] < 0), "station_id"])
    s, e = trips["start_station_id"], trips["end_station_id"]
    area = s.isin(man_known | man_new) | e.isin(man_known | man_new)
    bad = s.isin(bad_new) | e.isin(bad_new)
    return float(bad.sum() / max(area.sum(), 1))


def lookup_with_new(st: pd.DataFrame, new_map: pd.DataFrame) -> pd.DataFrame:
    """Station lookup (zone, grid cell, sim_index) for known stations plus mapped new stations."""
    known = st.set_index("station_id")[["zone", "grid_row", "grid_col", "sim_index"]]
    sim_of = st.set_index("station_id")["sim_index"]
    nm = new_map.set_index("station_id")
    new = pd.DataFrame({"zone": nm["mapped_zone"], "grid_row": nm["grid_row"], "grid_col": nm["grid_col"],
                        "sim_index": nm["mapped_sim_station_id"].map(sim_of).fillna(-1).astype(int)})
    return pd.concat([known, new])
