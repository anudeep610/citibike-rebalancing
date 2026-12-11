"""Phase 3, task 4: zone_flows.npy (T,Z,2) and grid_frames.npy (T,48,16,2) from the 2024 monthly parquets."""
import numpy as np
import pandas as pd
from tqdm import tqdm

from cbr.config import load_config
from cbr.data.flows import accumulate, add_grid_cells

cfg = load_config()
proc, interim = cfg["paths"]["processed"], cfg["paths"]["interim"]
st = pd.read_parquet(proc / "stations.parquet").drop(columns=["grid_row", "grid_col"], errors="ignore")
st = add_grid_cells(st, cfg)
st.to_parquet(proc / "stations.parquet", index=False)
lookup = st.set_index("station_id")[["zone", "grid_row", "grid_col"]]

y = cfg["data"]["year"]
T, Z = 17568, cfg["zones"]["n_zones"]
flows = np.zeros((T, Z, 2), dtype=np.int32)
grid = np.zeros((T, cfg["grid"]["rows"], cfg["grid"]["cols"], 2), dtype=np.int64)  # int64 while summing, cast later
n_start_man = 0
t0 = pd.Timestamp(f"{y}-01-01")
for m in tqdm(range(1, 13)):
    trips = pd.read_parquet(interim / f"trips_{y}-{m:02d}.parquet", columns=["started_at", "ended_at", "start_station_id", "end_station_id"])
    accumulate(trips, lookup, t0, flows, grid)
    # trips that start in this month but whose pickup slot lies inside the timeline are all counted
    n_start_man += int(trips["start_station_id"].map(lookup["zone"]).fillna(-1).ge(0).sum())
assert grid.max() < 65535, "grid_frames would overflow uint16"
np.save(proc / "zone_flows.npy", flows)
np.save(proc / "grid_frames.npy", grid.astype(np.uint16))
print("pickups", int(flows[..., 0].sum()), "expected", n_start_man, "dropoffs", int(flows[..., 1].sum()))
assert int(flows[..., 0].sum()) == n_start_man
