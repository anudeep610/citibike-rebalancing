"""Build the station table from 2024 trips.

Memory note: trips are read one month at a time. For the coordinate medians we keep,
per month, value counts of the (lat, lon) pairs of classic-bike starts (classic bikes
report the dock location, so few distinct pairs exist) and a per-month median of all
trips as the fallback. The final median is a weighted median over those counts.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from cbr.utils import get_logger, haversine_m

log = get_logger("stations")


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` where each value counts ``weights`` times."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2.0)])


def month_station_stats(trips: pd.DataFrame) -> dict:
    """Per-month ingredients: trip counts, classic-start coordinate counts, all-trip medians."""
    starts = trips["start_station_id"].value_counts()
    ends = trips["end_station_id"].value_counts()
    classic = trips[trips["rideable_type"] == "classic_bike"]
    cc = (classic.groupby(["start_station_id", "start_lat", "start_lng"], observed=True).size()
          .rename("n").reset_index().rename(columns={"start_station_id": "station_id", "start_lat": "lat", "start_lng": "lon"}))
    s = trips[["start_station_id", "start_lat", "start_lng"]].set_axis(["station_id", "lat", "lon"], axis=1)
    e = trips[["end_station_id", "end_lat", "end_lng"]].set_axis(["station_id", "lat", "lon"], axis=1)
    both = pd.concat([s, e]).dropna()
    allm = both.groupby("station_id").agg(lat=("lat", "median"), lon=("lon", "median"), n=("lat", "size")).reset_index()
    return {"starts": starts, "ends": ends, "classic": cc, "all": allm}


def combine(stats: list[dict], names: pd.DataFrame, min_trips: int) -> tuple[pd.DataFrame, dict]:
    """Merge monthly ingredients into one table (before capacity/borough). Returns (table, drop_info)."""
    # add month by month with fill_value=0 so a station missing in one month does not become NaN
    n_trips = pd.Series(dtype=float)
    for st_ in stats:
        n_trips = n_trips.add(st_["starts"].add(st_["ends"], fill_value=0), fill_value=0)
    classic = pd.concat([st["classic"] for st in stats]).groupby(["station_id", "lat", "lon"], as_index=False)["n"].sum()
    allm = pd.concat([st["all"] for st in stats])
    rows = []
    class_groups = {k: g for k, g in classic.groupby("station_id")}
    all_groups = {k: g for k, g in allm.groupby("station_id")}
    best_name = names.groupby(["station_id", "name"])["n"].sum().reset_index().sort_values("n", ascending=False).drop_duplicates("station_id").set_index("station_id")["name"]
    for sid, n in n_trips.items():
        g = class_groups.get(sid)
        if g is not None and g["n"].sum() >= 10:
            lat, lon = _weighted_median(g["lat"].to_numpy(), g["n"].to_numpy()), _weighted_median(g["lon"].to_numpy(), g["n"].to_numpy())
        else:
            a = all_groups[sid]
            lat, lon = _weighted_median(a["lat"].to_numpy(), a["n"].to_numpy()), _weighted_median(a["lon"].to_numpy(), a["n"].to_numpy())
        rows.append((sid, best_name.get(sid, ""), int(n), lat, lon))
    df = pd.DataFrame(rows, columns=["station_id", "name", "n_trips", "lat", "lon"])
    total = df["n_trips"].sum()
    keep = df["n_trips"] >= min_trips
    info = {"stations_seen": len(df), "dropped": int((~keep).sum()), "dropped_trip_share": float(df.loc[~keep, "n_trips"].sum() / total)}
    return df[keep].sort_values("station_id").reset_index(drop=True), info


def add_capacity(st: pd.DataFrame, gbfs: pd.DataFrame, max_dist_m: float) -> pd.DataFrame:
    """Attach capacity: 1) GBFS short_name == station_id, 2) nearest GBFS station within max_dist_m, 3) median."""
    st = st.copy()
    # A GBFS capacity of 0 (docks out of service in the snapshot) is not usable: a station that can
    # hold no bikes would make the simulator reject every drop-off. Treat it as missing, so such
    # stations fall through to the nearest-match / imputed rules.
    g = gbfs[gbfs["capacity"].fillna(0) > 0].copy()
    g["short_name"] = g["short_name"].astype(str).str.strip()
    by_short = g.drop_duplicates("short_name").set_index("short_name")
    st["capacity"] = np.nan
    st["capacity_source"] = ""
    st["gbfs_dist_m"] = np.nan
    m = st["station_id"].isin(by_short.index)
    hit = by_short.loc[st.loc[m, "station_id"]]
    st.loc[m, "capacity"] = hit["capacity"].to_numpy()
    st.loc[m, "capacity_source"] = "gbfs_id"
    st.loc[m, "gbfs_dist_m"] = haversine_m(st.loc[m, "lat"].to_numpy(), st.loc[m, "lon"].to_numpy(), hit["lat"].to_numpy(), hit["lon"].to_numpy())
    # nearest GBFS station for the rest, in a local metre grid
    lat0 = st["lat"].mean()
    def xy(lat, lon):
        return np.c_[np.asarray(lon) * 111_320 * np.cos(np.radians(lat0)), np.asarray(lat) * 110_570]
    tree = cKDTree(xy(g["lat"], g["lon"]))
    rest = ~m
    if rest.any():
        dist, idx = tree.query(xy(st.loc[rest, "lat"], st.loc[rest, "lon"]))
        ok = dist <= max_dist_m
        rest_idx = st.index[rest]
        st.loc[rest_idx[ok], "capacity"] = g["capacity"].to_numpy()[idx[ok]]
        st.loc[rest_idx[ok], "capacity_source"] = "gbfs_nearest"
        st.loc[rest_idx[ok], "gbfs_dist_m"] = dist[ok]
    matched_median = float(st.loc[st["capacity_source"] != "", "capacity"].median())
    imp = st["capacity_source"] == ""
    st.loc[imp, "capacity"] = matched_median
    st.loc[imp, "capacity_source"] = "imputed"
    st["capacity"] = st["capacity"].round().astype(int)
    return st


def add_borough(st: pd.DataFrame, nybb_path: Path, max_dist_m: float) -> pd.DataFrame:
    """Label each station with the nearest borough polygon ('outside' if farther than max_dist_m)."""
    boroughs = gpd.read_file(nybb_path)
    name_col = next(c for c in boroughs.columns if c.lower() in ("boroname", "boro_name", "name"))
    pts = gpd.GeoDataFrame(st[["station_id"]].copy(), geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs="EPSG:4326").to_crs(boroughs.crs)
    # distance unit follows the CRS; EPSG:2263 is in US survey feet
    unit_m = 0.3048006096 if "foot" in str(boroughs.crs.axis_info[0].unit_name).lower() else 1.0
    dists = np.column_stack([pts.geometry.distance(poly) * unit_m for poly in boroughs.geometry])
    nearest = dists.argmin(axis=1)
    mind = dists.min(axis=1)
    names = boroughs[name_col].to_numpy()[nearest].astype(object)
    names[mind > max_dist_m] = "outside"
    st = st.copy()
    st["borough"] = names
    st["is_manhattan"] = st["borough"] == "Manhattan"
    return st
