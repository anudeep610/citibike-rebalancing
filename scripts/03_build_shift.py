"""Phase 3, task 6: stress-test data on the 2024-10-01 .. 2025-02-28 timeline."""
import numpy as np
import pandas as pd

from cbr.config import load_config
from cbr.data.flows import accumulate
from cbr.data.stations import add_borough
from cbr.data.shift import lookup_with_new, map_new_stations, new_station_table, unmapped_share
from cbr.data.sim_days import build_sim_day
from cbr.data.slots import build_slots, load_weather
from cbr.data.splits import dates_in_split

cfg = load_config()
proc, interim, ext = cfg["paths"]["processed"], cfg["paths"]["interim"], cfg["paths"]["external"]
shift_dir = proc / "shift"
(shift_dir / "sim_days").mkdir(parents=True, exist_ok=True)
st = pd.read_parquet(proc / "stations.parquet")
cols = ["started_at", "ended_at", "start_station_id", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng", "rideable_type"]
trips25 = {m: pd.read_parquet(interim / f"trips_{m}.parquet", columns=cols) for m in cfg["data"]["shift_months"]}

# 1) map 2025 stations that did not exist in 2024
all25 = pd.concat(trips25.values())
new = new_station_table(all25, set(st["station_id"]))
nmap = map_new_stations(new, st, cfg)
nmap = nmap.merge(add_borough(nmap, ext / "nybb.gpkg", cfg["data"]["borough_max_distance_m"])[["station_id", "borough", "is_manhattan"]], on="station_id")
nmap[["station_id", "lat", "lon", "n_trips", "mapped_sim_station_id", "mapped_zone", "dist_m", "borough"]].to_csv(shift_dir / "station_map_2025.csv", index=False)
share = unmapped_share(nmap, all25, st)
print(f"{len(nmap)} new stations; unmapped share of Manhattan-area new-station trips = {share:.4f}")
pd.Series({"n_new_stations": len(nmap), "unmapped_share": share}).to_csv(cfg["paths"]["reports"] / "tables" / "shift_station_mapping.csv", header=["value"])
assert share <= cfg["shift"]["max_unmapped_trip_share"], "too many unmapped 2025 trips: hard stop"
lookup = lookup_with_new(st, nmap)

# 2) slots on the stress-test timeline (weather from both files)
w = load_weather([ext / "weather_2024_hourly_utc.csv", ext / "weather_2025_hourly_utc.csv"], cfg["data"]["local_timezone"])
tl0, tl1 = cfg["shift"]["timeline"]
slots = build_slots(tl0, tl1, w, cfg["time"]["slot_minutes"])
assert len(slots) == 7248, len(slots)
assert not slots[["temp_c", "precip_mm", "wind_kmh"]].isna().any().any()
slots.to_parquet(shift_dir / "slots.parquet", index=False)

# 3) flows + grid: 2024 part sliced from the main arrays, 2025 part from the 2025 trips
main_flows, main_grid = np.load(proc / "zone_flows.npy"), np.load(proc / "grid_frames.npy")
oct1 = (pd.Timestamp(tl0) - pd.Timestamp(f"{cfg['data']['year']}-01-01")).days * 48
n25 = 7248 - (main_flows.shape[0] - oct1)
flows25 = np.zeros((n25, main_flows.shape[1], 2), dtype=np.int32)
grid25 = np.zeros((n25,) + main_grid.shape[1:], dtype=np.int64)
for m, tr in trips25.items():
    accumulate(tr, lookup, pd.Timestamp("2025-01-01"), flows25, grid25)
np.save(shift_dir / "zone_flows.npy", np.concatenate([main_flows[oct1:], flows25]))
np.save(shift_dir / "grid_frames.npy", np.concatenate([main_grid[oct1:], grid25.astype(np.uint16)]))

# 4) simulator day files for the 54 post-period days
sim_index = lookup["sim_index"]
sim_index = sim_index[sim_index >= 0]
rows = []
for d in dates_in_split("shift_post", cfg):
    arr = build_sim_day(trips25[f"{d.year}-{d.month:02d}"], pd.Timestamp(d), sim_index)
    np.savez(shift_dir / "sim_days" / f"{d}.npz", **arr)
    rows.append({"date": str(d), "n_trips": len(arr["start_idx"])})
pd.DataFrame(rows).to_csv(cfg["paths"]["reports"] / "tables" / "shift_sim_days_summary.csv", index=False)
print("shift data written")
