"""Phase 1: save GBFS station information (JSON + CSV)."""
from datetime import date

from cbr.config import load_config
from cbr.data.download import download_gbfs

print(download_gbfs(load_config(), date.today().strftime("%Y%m%d")))
