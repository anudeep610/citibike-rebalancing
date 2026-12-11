"""Phase 2: build data/processed/stations.parquet from the cleaned 2024 trips + GBFS + borough layer."""
import argparse
import glob

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.data.stations import add_borough, add_capacity, combine, month_station_stats

ap = argparse.ArgumentParser()
ap.add_argument("--months", nargs="*", default=None, help="subset of 2024 months (smoke test)")
args = ap.parse_args()
cfg = load_config()
d = cfg["data"]
interim, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
proc.mkdir(parents=True, exist_ok=True)
months = args.months or [f"{d['year']}-{m:02d}" for m in range(1, 13)]

stats, names = [], []
for m in months:
    trips = pd.read_parquet(interim / f"trips_{m}.parquet")
    stats.append(month_station_stats(trips))
    names.append(pd.read_parquet(interim / "names" / f"{m}.parquet"))
names = pd.concat(names)
st, info = combine(stats, names, d["min_station_trips_per_year"])
print("dropped:", info)
gbfs = pd.read_csv(sorted(glob.glob(str(cfg["paths"]["external"] / "gbfs_station_information_*.csv")))[-1], dtype={"short_name": str, "station_id": str})
st = add_capacity(st, gbfs, d["capacity_match_max_distance_m"])
st = add_borough(st, cfg["paths"]["external"] / "nybb.gpkg", d["borough_max_distance_m"])
out = proc / "stations.parquet"
st.to_parquet(out, index=False)

man = st[st["is_manhattan"]]
matched = man["capacity_source"].isin(["gbfs_id", "gbfs_nearest"]).mean()
id_med = st.loc[st["capacity_source"] == "gbfs_id", "gbfs_dist_m"].median()
summary = {**info, "n_stations": len(st), "n_manhattan": len(man), "manhattan_matched_share": matched, "median_gbfs_dist_m_id": id_med}
print(summary)
pd.Series(summary).to_csv(cfg["paths"]["reports"] / "tables" / "stations_summary.csv", header=["value"])

fig, ax = plt.subplots(figsize=(7, 8))
for b, g in st.groupby("borough"):
    ax.scatter(g["lon"], g["lat"], s=4, label=f"{b} ({len(g)})")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title("Kept stations by borough"); ax.legend(markerscale=3)
fig.savefig(cfg["paths"]["reports"] / "figures" / "stations_by_borough.png", dpi=130, bbox_inches="tight")
