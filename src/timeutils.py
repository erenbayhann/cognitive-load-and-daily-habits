"""Shared time handling: every source is mapped to the same local "analysis day".

A calendar day that starts at midnight splits a late-night work session in two.
Instead, an analysis day starts at DAY_START_HOUR local time: a message sent at
02:30 on Tuesday belongs to Monday's day.

The default of 05:00 is the quietest hour in my ChatGPT activity (05:00–06:59
hold ~0.5% of messages, while 00:00–03:59 hold ~15%). It is a parameter so the
robustness analysis can vary it.
"""
from __future__ import annotations

import pandas as pd

from src.paths import TIMEZONE

DAY_START_HOUR = 5


def to_local(ts: pd.Series, tz: str = TIMEZONE) -> pd.Series:
    """Convert timestamps to local time. Naive timestamps are treated as UTC."""
    ts = pd.to_datetime(ts)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(tz)


def analysis_day(local_ts: pd.Series, day_start_hour: int = DAY_START_HOUR) -> pd.Series:
    """Map local timestamps to the analysis day (a tz-naive date at midnight)."""
    if not 0 <= day_start_hour < 24:
        raise ValueError("day_start_hour must be between 0 and 23")
    shifted = local_ts - pd.Timedelta(hours=day_start_hour)
    return shifted.dt.tz_localize(None).dt.normalize()
