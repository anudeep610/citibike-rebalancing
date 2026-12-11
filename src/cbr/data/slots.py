"""30-minute slot timeline: calendar features, holidays and weather."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbr.utils import get_logger

log = get_logger("slots")

# The expected US federal holidays.
HOLIDAYS_2024 = ["2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04",
                 "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25"]
HOLIDAYS_2025_JF = ["2025-01-01", "2025-01-20", "2025-02-17"]


def holiday_dates(years: list[int]) -> set[pd.Timestamp]:
    """Federal holidays for the given years; falls back to Appendix B if the library disagrees."""
    expected = {pd.Timestamp(d) for d in HOLIDAYS_2024 + HOLIDAYS_2025_JF if int(d[:4]) in years}
    try:
        import holidays
        got = {pd.Timestamp(d) for d in holidays.US(years=years)}
        # the library may list extra days outside Jan-Feb 2025; compare only inside our horizon
        got = {d for d in got if d.year == 2024 or d <= pd.Timestamp("2025-02-28")}
        if got == expected:
            return got
        log.warning("holidays.US differs from Appendix B (extra=%s, missing=%s); using Appendix B",
                    sorted(got - expected), sorted(expected - got))
    except ImportError:
        log.warning("holidays package missing; using Appendix B")
    return expected


def load_weather(csv_paths: list, local_tz: str) -> pd.DataFrame:
    """Read hourly UTC weather and return it indexed by naive *local* hour start."""
    w = pd.concat([pd.read_csv(p) for p in csv_paths])
    t = pd.to_datetime(w["time"]).dt.tz_localize("UTC").dt.tz_convert(local_tz).dt.tz_localize(None)
    w = w.drop(columns="time").set_index(t).sort_index()
    return w[~w.index.duplicated(keep="first")]


def build_slots(start: str, end: str, weather: pd.DataFrame, slot_minutes: int = 30) -> pd.DataFrame:
    """Build the slot table for dates start..end (inclusive), t = day_index * 48 + slot_of_day.

    Weather (hourly) is floored to the slot, group-meaned, reindexed to every slot and then
    forward-filled (back-filled for leading gaps). Trip times are naive local times, so no
    timezone is attached to ``timestamp``.
    """
    ts = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), freq=f"{slot_minutes}min", inclusive="left")
    spd = 24 * 60 // slot_minutes
    df = pd.DataFrame({"t": np.arange(len(ts)), "timestamp": ts})
    df["date"] = ts.normalize()
    df["slot_of_day"] = (ts.hour * 60 + ts.minute) // slot_minutes
    df["dow"] = ts.dayofweek
    df["is_weekend"] = df["dow"] >= 5
    hol = holiday_dates(sorted(set(ts.year)))
    df["is_holiday"] = df["date"].isin(hol)
    df["tod_sin"] = np.sin(2 * np.pi * df["slot_of_day"] / spd)
    df["tod_cos"] = np.cos(2 * np.pi * df["slot_of_day"] / spd)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    # an hourly value applies to both half-hour slots of that hour; so reindex hourly values to slots
    w = weather.copy()
    w.index = w.index.floor(f"{slot_minutes}min")
    w = w.groupby(level=0).mean().reindex(ts).ffill().bfill()
    df["temp_c"] = w["temperature_2m"].to_numpy()
    df["precip_mm"] = w["precipitation"].to_numpy()
    df["wind_kmh"] = w["wind_speed_10m"].to_numpy()
    return df
