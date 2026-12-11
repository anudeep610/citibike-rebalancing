"""Phase 1: download Citi Bike trip archives. Usage: python scripts/01_download_trips.py [--months 2024-09 ...]"""
import argparse

from cbr.config import load_config
from cbr.data.download import download_trips

ap = argparse.ArgumentParser()
ap.add_argument("--months", nargs="*", default=None, help="only these months, e.g. 2024-09")
args = ap.parse_args()
chosen = download_trips(load_config(), args.months)
total = sum(v["size"] for v in {v["key"]: v for v in chosen.values()}.values())
print(f"selected {len(chosen)} months, {len({v['key'] for v in chosen.values()})} archives, {total/1e9:.2f} GB")
for m, v in chosen.items():
    print(m, v["key"], v["size"])
