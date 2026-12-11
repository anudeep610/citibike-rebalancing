"""Clean raw Citi Bike trips in two passes.

Pass A: every CSV in every archive -> one typed parquet "part" (raw rows, no filtering).
Pass B: per month, gather rows whose ``started_at`` falls in that month, then
        dedupe -> drop missing stations -> filter trip duration.
Station ids are always strings (``6140.10`` must never become ``6140.1``).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from cbr.data.extract import extract_csvs
from cbr.utils import get_logger

log = get_logger("clean")

# Name columns are read in addition to the plan's list: the station table needs the most frequent name.
RAW_COLS = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_name", "start_station_id",
            "end_station_name", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]
STR_COLS = {"ride_id": str, "start_station_id": str, "end_station_id": str,
            "start_station_name": str, "end_station_name": str}

# Official NYC DOT trips per month, for the volume check.
OFFICIAL_TRIPS = {
    "2024-01": 1_887_535, "2024-02": 2_119_602, "2024-03": 2_660_550, "2024-04": 3_214_378,
    "2024-05": 4_133_310, "2024-06": 4_781_020, "2024-07": 4_719_791, "2024-08": 4_600_528,
    "2024-09": 5_014_178, "2024-10": 5_145_740, "2024-11": 3_706_568, "2024-12": 2_309_751,
    "2025-01": 2_123_801, "2025-02": 2_030_550,
}


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read one raw CSV with ids as strings and times parsed. Whitespace is stripped from ids."""
    df = pd.read_csv(path, engine="pyarrow", dtype=STR_COLS, usecols=RAW_COLS)
    for c in ("ride_id", "start_station_id", "end_station_id"):
        df[c] = df[c].str.strip()
    for c in ("started_at", "ended_at"):
        df[c] = pd.to_datetime(df[c], format="ISO8601")
    return df


def pass_a(archives: list[Path], parts_dir: Path, tmp_dir: Path, force: bool = False) -> list[Path]:
    """Convert each CSV in each archive to ``parts_dir/<archive>__<csv>.parquet``.

    Skips parts that exist unless ``force``. The extracted CSV is deleted right after use.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for arc in archives:
        work = tmp_dir / arc.stem
        for csv in extract_csvs(arc, work):
            dest = parts_dir / f"{arc.stem}__{csv.stem}.parquet"
            out.append(dest)
            if not dest.exists() or force:
                df = read_raw_csv(csv)
                df.to_parquet(dest, index=False)
                log.info("%s: %d rows", dest.name, len(df))
            csv.unlink()
        shutil.rmtree(work, ignore_errors=True)
    return out


def clean_month(parts_dir: Path, month: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Pass B for one month ('YYYY-MM'). Returns (cleaned trips, row counts after each step)."""
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    d = cfg["data"]
    dataset = ds.dataset(str(parts_dir), format="parquet")
    # pyarrow filter pushes the month restriction down so we never load other months' rows
    table = dataset.to_table(filter=(ds.field("started_at") >= pa.scalar(start.to_pydatetime(), pa.timestamp("ns")))
                             & (ds.field("started_at") < pa.scalar(end.to_pydatetime(), pa.timestamp("ns"))))
    df = table.to_pandas()
    log_row = {"month": month, "raw_rows": len(df)}
    df = df.drop_duplicates("ride_id", keep="first")
    log_row["after_dedupe"] = len(df)
    # pyarrow's CSV reader with dtype=str turns missing ids into the text "None" (or "nan"), so test for those too
    missing = {"", "None", "nan", "NaN", "null"}
    df = df[df["start_station_id"].notna() & df["end_station_id"].notna()
            & ~df["start_station_id"].isin(missing) & ~df["end_station_id"].isin(missing)]
    log_row["after_station_filter"] = len(df)
    minutes = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60
    df = df[(minutes >= d["min_trip_minutes"]) & (minutes <= d["max_trip_minutes"])]
    log_row["after_duration"] = len(df)
    for c in ("start_lat", "start_lng", "end_lat", "end_lng"):
        df[c] = df[c].astype("float32")
    for c in ("rideable_type", "member_casual"):
        df[c] = df[c].astype("category")
    return df.reset_index(drop=True), log_row


def station_names(df: pd.DataFrame) -> pd.DataFrame:
    """Count (station_id, name) pairs in one month of raw trips (for the most-frequent-name rule)."""
    s = df[["start_station_id", "start_station_name"]].set_axis(["station_id", "name"], axis=1)
    e = df[["end_station_id", "end_station_name"]].set_axis(["station_id", "name"], axis=1)
    return pd.concat([s, e]).dropna().value_counts().rename("n").reset_index()
