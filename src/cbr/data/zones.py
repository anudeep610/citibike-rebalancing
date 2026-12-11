"""Zones (K-means on Manhattan stations), simulator static arrays and congestion-zone labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from cbr.utils import haversine_m


def to_local_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Convert degrees to local planar km, shape (n, 2) as (x east, y north)."""
    x = (lon - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110.57
    return np.c_[x, y]


def build_zones(stations: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster Manhattan stations into zones labelled 0..Z-1 from south to north.

    Returns (stations with ``zone`` and ``sim_index``, zones table). Non-Manhattan
    stations get zone = -1 and sim_index = -1. ``sim_index`` orders Manhattan stations
    by (zone, station_id), so each zone is a contiguous index range.
    """
    zc = cfg["zones"]
    st = stations.copy()
    man = st["is_manhattan"].to_numpy()
    lat, lon = st.loc[man, "lat"].to_numpy(), st.loc[man, "lon"].to_numpy()
    lat0, lon0 = lat.mean(), lon.mean()
    xy = to_local_km(lat, lon, lat0, lon0)
    km = KMeans(n_clusters=zc["n_zones"], n_init=zc["kmeans_n_init"], random_state=zc["random_state"]).fit(xy)
    # relabel south -> north by centroid latitude (mean latitude of members)
    cent_lat = np.array([lat[km.labels_ == k].mean() for k in range(zc["n_zones"])])
    relabel = np.empty(zc["n_zones"], dtype=int)
    relabel[np.argsort(cent_lat)] = np.arange(zc["n_zones"])
    st["zone"] = -1
    st.loc[man, "zone"] = relabel[km.labels_]
    st["sim_index"] = -1
    order = st[man].sort_values(["zone", "station_id"]).index
    st.loc[order, "sim_index"] = np.arange(len(order))
    m = st[man]
    zones = m.groupby("zone").agg(centroid_lat=("lat", "mean"), centroid_lon=("lon", "mean"),
                                  n_stations=("station_id", "size"), capacity=("capacity", "sum"),
                                  n_trips=("n_trips", "sum")).reset_index()
    return st, zones


def build_sim_static(st: pd.DataFrame, zones: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    """Static simulator arrays. Stations are in sim_index order."""
    s, z = cfg["sim"], cfg["zones"]["n_zones"]
    m = st[st["sim_index"] >= 0].sort_values("sim_index")
    n = len(m)
    lat, lon = m["lat"].to_numpy(), m["lon"].to_numpy()
    dist = haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])  # (N, N) metres
    np.fill_diagonal(dist, np.inf)
    all_sorted = np.argsort(dist, axis=1)[:, : n - 1].astype(np.int32)
    walk = np.full((n, s["max_walk_neighbors"]), -1, dtype=np.int32)
    for i in range(n):
        near = all_sorted[i, : s["max_walk_neighbors"]]
        near = near[dist[i, near] <= s["walk_radius_m"]]
        walk[i, : len(near)] = near
    zone_of = m["zone"].to_numpy().astype(np.int32)
    zone_ptr = np.zeros(z + 1, dtype=np.int32)
    zone_ptr[1:] = np.cumsum(np.bincount(zone_of, minlength=z))
    zone_cap = np.bincount(zone_of, weights=m["capacity"].to_numpy(), minlength=z).astype(np.int32)
    zl, zo = zones["centroid_lat"].to_numpy(), zones["centroid_lon"].to_numpy()
    zdist = (haversine_m(zl[:, None], zo[:, None], zl[None, :], zo[None, :]) / 1000.0 * s["detour_factor"]).astype(np.float32)
    return {"cap": m["capacity"].to_numpy().astype(np.int32), "zone_of": zone_of, "zone_ptr": zone_ptr,
            "zone_cap": zone_cap, "walk_nbrs": walk, "all_sorted": all_sorted, "zone_dist_km": zdist}


def crz_labels(st: pd.DataFrame, zones: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label Manhattan stations ``in_crz`` / ``crz_border`` and zones ``crz_share`` / ``region``.

    The congestion-zone boundary is approximated by the straight line through
    ``shift.crz_line`` (about 60th Street). A station is in the zone if it lies south
    of the line (its latitude is below the line's latitude at the station's longitude).
    """
    sh = cfg["shift"]
    (la1, lo1), (la2, lo2) = sh["crz_line"]
    st = st.copy()
    line_lat = la1 + (st["lon"] - lo1) * (la2 - la1) / (lo2 - lo1)
    st["in_crz"] = (st["lat"] < line_lat) & st["is_manhattan"]
    # perpendicular distance in metres: vertical gap scaled by cos of the line's slope angle
    lat0 = st["lat"].mean()
    slope = ((la2 - la1) * 110_570) / ((lo2 - lo1) * 111_320 * np.cos(np.radians(lat0)))
    st["crz_border"] = ((st["lat"] - line_lat).abs() * 110_570 / np.sqrt(1 + slope ** 2) < sh["crz_border_m"]) & st["is_manhattan"]
    nb = st[st["is_manhattan"] & ~st["crz_border"]]
    share = nb.groupby("zone")["in_crz"].mean()
    zones = zones.copy()
    zones["crz_share"] = zones["zone"].map(share).fillna(0.0)
    zones["region"] = np.where(zones["crz_share"] >= sh["crz_zone_min_share"], "crz",
                               np.where(zones["crz_share"] <= sh["outside_zone_max_share"], "outside", "mixed"))
    return st, zones
