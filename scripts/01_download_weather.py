"""Phase 1: download hourly weather (UTC) for 2024 and Jan-Feb 2025."""
from cbr.config import load_config
from cbr.data.download import download_weather

for p in download_weather(load_config()):
    print(p)
