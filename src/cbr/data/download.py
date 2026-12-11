"""Download raw data: Citi Bike trip archives, GBFS station info, weather, borough polygons.

All functions are idempotent: existing complete files are skipped.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from cbr.utils import get_logger

log = get_logger("download")


def _retry(fn, tries: int = 4, wait_s: float = 5.0):
    """Call ``fn()``; on a network error wait and try again (connection resets happen)."""
    for i in range(tries):
        try:
            return fn()
        except requests.RequestException as e:
            log.warning("network error (%s), attempt %d/%d", e, i + 1, tries)
            if i == tries - 1:
                raise
            time.sleep(wait_s * (i + 1))


def list_s3_keys(listing_url: str) -> list[tuple[str, int]]:
    """Return every (key, size_bytes) in the public S3 bucket, following pagination.

    S3 ListBucket returns at most 1000 keys per request. If ``IsTruncated`` is true
    we request again with ``?marker=<last key>``.
    """
    out: list[tuple[str, int]] = []
    marker = ""
    while True:
        url = listing_url + (f"?marker={marker}" if marker else "")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        xml = r.text
        keys = re.findall(r"<Key>([^<]+)</Key>\s*<LastModified>[^<]*</LastModified>\s*<ETag>[^<]*</ETag>\s*<Size>(\d+)</Size>", xml)
        out += [(k, int(s)) for k, s in keys]
        if "<IsTruncated>true</IsTruncated>" not in xml:
            return out
        marker = re.findall(r"<Key>([^<]+)</Key>", xml)[-1]


def select_keys(all_keys: list[tuple[str, int]], year: int, shift_months: list[str]) -> dict[str, dict]:
    """Choose the archive for each wanted month, never a Jersey City (JC) file.

    Returns {"2024-01": {"key": ..., "size": ...}, ...}. If a 2024 month has no
    monthly file, the yearly archive ``2024-citibike-tripdata*.zip`` is used for it.
    """
    usable = [(k, s) for k, s in all_keys if not k.startswith("JC")]
    months = [f"{year}-{m:02d}" for m in range(1, 13)] + list(shift_months)
    chosen: dict[str, dict] = {}
    for month in months:
        yyyymm = month.replace("-", "")
        hits = [(k, s) for k, s in usable if re.match(rf"^{yyyymm}-citibike-tripdata.*\.zip$", k)]
        if not hits and month.startswith(str(year)):
            hits = [(k, s) for k, s in usable if re.match(rf"^{year}-citibike-tripdata.*\.zip$", k)]
        if hits:
            chosen[month] = {"key": hits[0][0], "size": hits[0][1]}
    return chosen


def probe_missing_months(base_url: str, chosen: dict, wanted: list[str]) -> dict:
    """Fill in months the S3 listing does not show by sending HEAD requests.

    Observed on 2026-12-09: the bucket listing stops at the 2022 yearly archives and the
    JC files, yet ``YYYYMM-citibike-tripdata.zip`` URLs for 2024/2025 exist. We therefore
    probe the conventional name directly and take the size from Content-Length.
    """
    for month in wanted:
        if month in chosen:
            continue
        key = f"{month.replace('-', '')}-citibike-tripdata.zip"
        r = _retry(lambda: requests.head(f"{base_url}/{key}", timeout=(10, 30)))
        if r.status_code == 200:
            chosen[month] = {"key": key, "size": int(r.headers["Content-Length"])}
    return chosen


def download_file(url: str, dest: Path, expected_size: int | None = None) -> bool:
    """Stream a file to ``dest``, resuming a partial ``.part`` file after network errors.

    Skips if ``dest`` exists with the expected size. Returns True if downloaded.
    """
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")

    def attempt() -> None:
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(url, stream=True, timeout=(15, 60), headers=headers) as r:
            if r.status_code == 416:  # already complete
                return
            r.raise_for_status()
            mode = "ab" if r.status_code == 206 else "wb"
            total = int(r.headers.get("Content-Length", 0)) + (have if r.status_code == 206 else 0)
            with open(tmp, mode) as f, tqdm(total=total, initial=have if mode == "ab" else 0, unit="B",
                                            unit_scale=True, desc=dest.name, mininterval=5) as bar:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))

    _retry(attempt, tries=30, wait_s=3.0)
    tmp.rename(dest)
    return True


def download_trips(cfg: dict, months: list[str] | None = None) -> dict:
    """Select and download trip archives into ``data/raw/tripdata``; write ``keys.json``."""
    d = cfg["data"]
    raw = cfg["paths"]["raw"] / "tripdata"
    raw.mkdir(parents=True, exist_ok=True)
    chosen = select_keys(list_s3_keys(d["s3_listing_url"]), d["year"], d["shift_months"])
    wanted = [f"{d['year']}-{m:02d}" for m in range(1, 13)] + list(d["shift_months"])
    chosen = probe_missing_months(d["s3_listing_url"], chosen, wanted)
    (raw / "keys.json").write_text(json.dumps(chosen, indent=2))
    # a yearly archive may serve several months; download each distinct key once
    todo = {v["key"]: v["size"] for m, v in chosen.items() if months is None or m in months}
    for key, size in todo.items():
        download_file(f"{d['s3_listing_url']}/{key}", raw / key, size)
    return chosen


def download_gbfs(cfg: dict, today: str) -> Path:
    """Save the raw GBFS station_information JSON and a flat CSV; return the CSV path.

    Handles the GBFS v2 layout (``data.en.feeds[]``) and v3 (``data.feeds[]``);
    falls back to the configured direct URL.
    """
    d = cfg["data"]
    ext = cfg["paths"]["external"]
    ext.mkdir(parents=True, exist_ok=True)
    url = d["gbfs_station_information_fallback"]
    try:
        root = requests.get(d["gbfs_root"], timeout=60).json()["data"]
        feeds = root["en"]["feeds"] if "en" in root else root["feeds"]
        url = next(f["url"] for f in feeds if f["name"] == "station_information")
    except Exception as e:  # noqa: BLE001 - any failure -> fallback URL
        log.warning("GBFS root lookup failed (%s); using fallback URL", e)
    data = requests.get(url, timeout=60).json()
    (ext / f"gbfs_station_information_{today}.json").write_text(json.dumps(data))
    df = pd.DataFrame(data["data"]["stations"])
    flat = pd.DataFrame({
        "station_id": df["station_id"].astype(str),
        "short_name": df.get("short_name"),
        "name": df["name"],
        "lat": df["lat"], "lon": df["lon"],
        "capacity": df.get("capacity"),
    })
    out = ext / f"gbfs_station_information_{today}.csv"
    flat.to_csv(out, index=False)
    return out


def download_weather(cfg: dict) -> list[Path]:
    """Fetch hourly weather (UTC) from Open-Meteo for 2024 and Jan-Feb 2025."""
    d = cfg["data"]
    ext = cfg["paths"]["external"]
    ext.mkdir(parents=True, exist_ok=True)
    periods = {
        "weather_2024_hourly_utc.csv": (f"{d['year']}-01-01", f"{d['year']}-12-31"),
        "weather_2025_hourly_utc.csv": ("2025-01-01", "2025-02-28"),
    }
    paths = []
    for name, (start, end) in periods.items():
        out = ext / name
        paths.append(out)
        if out.exists():
            continue
        params = {
            "latitude": d["weather_lat"], "longitude": d["weather_lon"],
            "start_date": start, "end_date": end,
            "hourly": ",".join(d["weather_hourly"]), "timezone": d["weather_timezone_request"],
        }
        r = requests.get(d["weather_url"], params=params, timeout=120)
        r.raise_for_status()
        h = r.json()["hourly"]
        pd.DataFrame(h).to_csv(out, index=False)
    return paths
