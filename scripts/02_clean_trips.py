"""Phase 2: clean trips. Usage: python scripts/02_clean_trips.py --pass a|b [--months 2024-09 ...] [--force]"""
import argparse
import json

import pandas as pd

from cbr.config import load_config
from cbr.data.clean import OFFICIAL_TRIPS, clean_month, pass_a, station_names

ap = argparse.ArgumentParser()
ap.add_argument("--pass", dest="which", choices=["a", "b"], required=True)
ap.add_argument("--months", nargs="*", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
cfg = load_config()
raw = cfg["paths"]["raw"] / "tripdata"
interim = cfg["paths"]["interim"]
keys = json.loads((raw / "keys.json").read_text())
months = args.months or list(keys)

if args.which == "a":
    archives = sorted({raw / keys[m]["key"] for m in months})
    pass_a(archives, interim / "parts", cfg["paths"]["artifacts"] / "tmp" / "extract", args.force)
else:
    tables = cfg["paths"]["reports"] / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    log_path = tables / "cleaning_log.csv"
    old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["month"])
    rows, names = [], []
    for m in months:
        out = interim / f"trips_{m}.parquet"
        if out.exists() and not args.force:
            continue
        df, row = clean_month(interim / "parts", m, cfg)
        # keep (id, name) counts for the station table, then drop the name columns (not in the contract)
        (interim / "names").mkdir(parents=True, exist_ok=True)
        station_names(df).to_parquet(interim / "names" / f"{m}.parquet", index=False)
        df = df.drop(columns=["start_station_name", "end_station_name"])
        df.to_parquet(out, index=False)
        row["official"] = OFFICIAL_TRIPS[m]
        row["ratio"] = row["after_dedupe"] / OFFICIAL_TRIPS[m]
        row["volume_ok"] = abs(row["ratio"] - 1) <= cfg["data"]["monthly_volume_tolerance"]
        rows.append(row)
        print(row, flush=True)
    if rows:
        new = pd.concat([old[~old["month"].isin([r["month"] for r in rows])], pd.DataFrame(rows)]).sort_values("month")
        new.to_csv(log_path, index=False)
