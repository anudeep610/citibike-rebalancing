"""Date splits for forecasting, RL and the policy-shift stress test.

Every split is defined by dates only, never at random, so nothing leaks from the future.
"""
from __future__ import annotations

from datetime import date, timedelta

from cbr.config import load_config

FORECAST_SPLITS = ("forecast_train", "forecast_val", "forecast_test")
RL_SPLITS = ("rl_train", "rl_val", "rl_test")
SHIFT_SPLITS = ("shift_pre", "shift_post", "shift_forecast_pre", "shift_forecast_post")


def _d(x) -> date:
    """Convert an ISO string or date to ``datetime.date``."""
    return x if isinstance(x, date) else date.fromisoformat(str(x))


def _range(start, end) -> list[date]:
    """All dates from start to end, both inclusive."""
    start, end = _d(start), _d(end)
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def forecast_split_of(day, cfg: dict | None = None) -> str | None:
    """Return 'forecast_train' / 'forecast_val' / 'forecast_test' for a date, or None if outside 2024 splits."""
    cfg = cfg or load_config()
    day = _d(day)
    for name in FORECAST_SPLITS:
        lo, hi = cfg["splits"][name]
        if _d(lo) <= day <= _d(hi):
            return name
    return None


def rl_split_of(day, cfg: dict | None = None) -> str | None:
    """Return 'rl_train' / 'rl_val' / 'rl_test' for a date in the RL period, else None.

    Days are grouped into whole 7-day blocks counted from ``rl_block_anchor`` (a Monday);
    block index mod 4 decides the split (1 -> val, 3 -> test, else train).
    """
    cfg = cfg or load_config()
    s = cfg["splits"]
    day = _d(day)
    lo, hi = _d(s["rl_period"][0]), _d(s["rl_period"][1])
    if not lo <= day <= hi:
        return None
    anchor = _d(s["rl_block_anchor"])
    # The explicit branch is required: in Python (-1) // 7 % 4 == 3, which would
    # wrongly put the single day before the anchor (2024-09-01) into test.
    if day < anchor:
        return "rl_train"
    block = (day - anchor).days // s["rl_block_days"]
    r = block % s["rl_block_modulus"]
    if r == s["rl_val_remainder"]:
        return "rl_val"
    if r == s["rl_test_remainder"]:
        return "rl_test"
    return "rl_train"


def _shift_forecast_pre(cfg: dict) -> list[date]:
    sh = cfg["shift"]
    ex = set(_range(*sh["pre_exclude"]))
    return [d for d in _range(*sh["pre_window"]) if d not in ex]


def dates_in_split(name: str, cfg: dict | None = None) -> list[date]:
    """Sorted list of dates in a named split.

    Names: forecast_train/val/test, rl_train/val/test, shift_pre, shift_post,
    shift_forecast_pre, shift_forecast_post.
    """
    cfg = cfg or load_config()
    if name in FORECAST_SPLITS:
        return _range(*cfg["splits"][name])
    if name in RL_SPLITS:
        return [d for d in _range(*cfg["splits"]["rl_period"]) if rl_split_of(d, cfg) == name]
    if name == "shift_forecast_pre":
        return _shift_forecast_pre(cfg)
    if name in ("shift_forecast_post", "shift_post"):
        return _range(*cfg["shift"]["post_window"])
    if name == "shift_pre":  # forecasting pre-days that are also RL val/test days
        return [d for d in _shift_forecast_pre(cfg) if rl_split_of(d, cfg) in ("rl_val", "rl_test")]
    raise ValueError(f"unknown split: {name}")
