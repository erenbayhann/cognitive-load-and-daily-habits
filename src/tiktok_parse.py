"""Daily TikTok use from the TikTok data export.

Only two lists in the export are read, and from each only the timestamp:

  Your Activity / Login History   every time the app logged a session start
  Your Activity / Watch History   every video shown to me

IP addresses, devices, video links, messages, comments and everything else in
the file are never read into the tables.

Two daily measures:

  tiktok_logins   app sessions that day (exact duplicate timestamps counted once).
                  The login list covers the whole main window, so this is the
                  main TikTok measure.
  tiktok_videos   videos watched that day. The watch list only covers the last
                  six months (the detail window), where it shows real use.

Several videos can share the same second (the app logs a batch of videos at
once); they are different videos, so each one counts.

Times in the export are UTC and are converted to Istanbul time, then mapped to
the same 05:00 analysis day as ChatGPT. Days outside a list's coverage are
missing, not zero.

Usage:
    python -m src.tiktok_parse
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.paths import INTERIM, RAW_TIKTOK, ensure_dirs
from src.timeutils import analysis_day, to_local

DAILY = INTERIM / "tiktok_daily.parquet"

LISTS = {
    "tiktok_logins": ("Login History", "LoginHistoryList"),
    "tiktok_videos": ("Watch History", "VideoList"),
}


def read_export(path: Path = RAW_TIKTOK) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def event_times(export: dict, section: str, key: str) -> pd.Series:
    """Local timestamps of one activity list; nothing but the `Date` field is kept."""
    items = export.get("Your Activity", {}).get(section, {}).get(key) or []
    dates = pd.Series([item["Date"] for item in items if item.get("Date")], dtype="object")
    return to_local(pd.to_datetime(dates, format="%Y-%m-%d %H:%M:%S"))


def daily_counts(times: pd.Series, name: str) -> pd.Series:
    """Events per analysis day, with zeros on days inside the list's coverage."""
    days = analysis_day(times)
    counts = days.value_counts()
    full = pd.date_range(days.min(), days.max(), freq="D", name="day")
    return counts.reindex(full, fill_value=0).rename(name)


def build_daily(export: dict) -> pd.DataFrame:
    """One row per day covered by either list; NaN where a list does not cover the day."""
    columns = []
    for name, (section, key) in LISTS.items():
        times = event_times(export, section, key)
        if name == "tiktok_logins":
            times = times.drop_duplicates()
        columns.append(daily_counts(times, name))
    return pd.concat(columns, axis=1).rename_axis("day")


def main() -> None:
    ensure_dirs()
    daily = build_daily(read_export())
    daily.to_parquet(DAILY)
    print(f"Wrote {len(daily):,} days to {DAILY}")
    for name in LISTS:
        col = daily[name].dropna()
        print(f"{name}: {col.index.min():%Y-%m-%d} -> {col.index.max():%Y-%m-%d}, "
              f"{len(col)} days, total {int(col.sum()):,}, median {col.median():.0f}/day, "
              f"days with zero {int((col == 0).sum())}")


if __name__ == "__main__":
    main()
