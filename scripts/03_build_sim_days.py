"""Phase 3, task 5: data/processed/sim_days/YYYY-MM-DD.npz for all 122 RL-period days."""
import numpy as np
import pandas as pd

from cbr.config import load_config
from cbr.data.sim_days import build_sim_day
from cbr.data.splits import dates_in_split, rl_split_of

cfg = load_config()
proc, interim = cfg["paths"]["processed"], cfg["paths"]["interim"]
out_dir = proc / "sim_days"
out_dir.mkdir(parents=True, exist_ok=True)
st = pd.read_parquet(proc / "stations.parquet")
sim_index = st[st["sim_index"] >= 0].set_index("station_id")["sim_index"]
days = [d for s in ("rl_train", "rl_val", "rl_test") for d in dates_in_split(s, cfg)]
days = sorted(days)
rows = []
for month in sorted({(d.year, d.month) for d in days}):
    trips = pd.read_parquet(interim / f"trips_{month[0]}-{month[1]:02d}.parquet",
                            columns=["started_at", "ended_at", "start_station_id", "end_station_id"])
    for d in [d for d in days if (d.year, d.month) == month]:
        arrays = build_sim_day(trips, pd.Timestamp(d), sim_index)
        np.savez(out_dir / f"{d}.npz", **arrays)
        rows.append({"date": str(d), "split": rl_split_of(d, cfg), "n_trips": len(arrays["start_idx"]),
                     "n_pickups": int(((arrays["start_idx"] >= 0) & (arrays["start_min"] >= 360)).sum()),
                     "n_dropoffs": int(((arrays["end_idx"] >= 0) & (arrays["end_min"] < 1440)).sum())})
summary = pd.DataFrame(rows)
summary.to_csv(cfg["paths"]["reports"] / "tables" / "sim_days_summary.csv", index=False)
print(len(summary), "day files;", summary.groupby("split")["n_trips"].mean().round(0).to_dict())
