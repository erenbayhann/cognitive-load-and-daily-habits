"""Daily TikTok use from the TikTok data export.

Only two lists in the export are read, and from each only the timestamp:

  Your Activity / Login History   every time the app logged a session start
  Your Activity / Watch History   every video shown to me

IP addresses, devices, video links, messages, comments and everything else in
the file are never read into the tables.

Daily measures:

  tiktok_logins   app sessions that day (exact duplicate timestamps counted once).
                  The login list covers the whole main window, so this is the
                  main TikTok measure.
  tiktok_videos   videos watched that day. The watch list only covers the last
                  six months (the detail window), where it shows real use.

  tiktok_night_login_share   share of the day's logins between 00:00 and 04:59
  tiktok_night_video_share   share of the day's videos between 00:00 and 04:59
                             (the night after the day, since a day ends at 05:00)

Several videos can share the same second (the app logs a batch of videos at
once); they are different videos, so each one counts.

Time zone
---------
The export gives no time zone. `timezone_check` decides it from the data: it
shifts the TikTok times by 0, 1, 2, ... hours and measures how well the hours
in which I used TikTok overlap with the hours in which I wrote to ChatGPT, whose
times are exact (Unix timestamps). The overlap is clearly higher at +3 hours (Istanbul,
no daylight saving since 2016) than at 0, so the export is in UTC. The times
are converted to Istanbul time and mapped to the same 05:00 analysis day as
ChatGPT. Days outside a list's coverage are missing, not zero.

Usage:
    python -m src.tiktok_parse
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.chatgpt_features import NIGHT_END_HOUR
from src.chatgpt_parse import OUTPUT as CHATGPT_MESSAGES
from src.paths import INTERIM, RAW_TIKTOK, ensure_dirs
from src.timeutils import analysis_day, to_local

DAILY = INTERIM / "tiktok_daily.parquet"

LISTS = {
    "tiktok_logins": ("Login History", "LoginHistoryList"),
    "tiktok_videos": ("Watch History", "VideoList"),
}
NIGHT_SHARES = {
    "tiktok_logins": "tiktok_night_login_share",
    "tiktok_videos": "tiktok_night_video_share",
}


def read_export(path: Path = RAW_TIKTOK) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def raw_times(export: dict, section: str, key: str) -> pd.Series:
    """Timestamps of one activity list as written in the export (no time zone)."""
    items = export.get("Your Activity", {}).get(section, {}).get(key) or []
    dates = pd.Series([item["Date"] for item in items if item.get("Date")], dtype="object")
    return pd.to_datetime(dates, format="%Y-%m-%d %H:%M:%S")


def event_times(export: dict, section: str, key: str) -> pd.Series:
    """Local timestamps of one activity list; nothing but the `Date` field is kept."""
    return to_local(raw_times(export, section, key))


def active_hours(times: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """1 for every clock hour in [start, end) with at least one event, else 0."""
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    used = times[(times >= start) & (times < end)].dt.floor("h").unique()
    return pd.Series(hours.isin(used).astype(int), index=hours)


def timezone_check(naive: pd.Series, reference_local: pd.Series, shifts=range(-3, 8)) -> pd.Series:
    """Overlap (correlation of active hours) with the reference for each shift in hours.

    `naive` are export times without a zone; `reference_local` are tz-naive local times
    of another source. The shift with the highest overlap converts the export to local time.
    """
    start = max(naive.min(), reference_local.min()).floor("D")
    end = min(naive.max(), reference_local.max()).floor("D")
    ref = active_hours(reference_local, start, end)
    return pd.Series({
        s: active_hours(naive + pd.Timedelta(hours=s), start, end).corr(ref) for s in shifts
    }, name="overlap").rename_axis("shift_hours")


def night_share(times: pd.Series, name: str, night_end_hour: int = NIGHT_END_HOUR) -> pd.Series:
    """Per analysis day, the share of events between midnight and `night_end_hour`."""
    night = pd.Series(times.dt.hour < night_end_hour, index=times.index)
    return night.groupby(analysis_day(times).values).mean().rename(name)


def daily_counts(times: pd.Series, name: str) -> pd.Series:
    """Events per analysis day, with zeros on days inside the list's coverage."""
    if times.empty:
        return pd.Series(dtype="int64", name=name, index=pd.DatetimeIndex([], name="day"))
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
        columns.append(night_share(times, NIGHT_SHARES[name]))
    return pd.concat(columns, axis=1).rename_axis("day")


def print_timezone_check(export: dict) -> None:
    if not CHATGPT_MESSAGES.exists():
        print("Time zone check skipped: run python -m src.chatgpt_parse first")
        return
    gpt = pd.read_parquet(CHATGPT_MESSAGES, columns=["role", "local_time"])
    reference = gpt.loc[gpt.role == "user", "local_time"].dt.tz_localize(None)
    print("Time zone check: overlap with my ChatGPT hours, by shift of the TikTok times")
    for name, (section, key) in LISTS.items():
        overlap = timezone_check(raw_times(export, section, key), reference)
        print(f"  {name}: " + "  ".join(f"{s:+d}h {v:.2f}" for s, v in overlap.items()))
        print(f"    as written (0h): {overlap[0]:.2f}   as UTC (+3h): {overlap[3]:.2f}")


def main() -> None:
    ensure_dirs()
    export = read_export()
    print_timezone_check(export)
    daily = build_daily(export)
    daily.to_parquet(DAILY)
    print(f"Wrote {len(daily):,} days to {DAILY}")
    for name in LISTS:
        col = daily[name].dropna()
        print(f"{name}: {col.index.min():%Y-%m-%d} -> {col.index.max():%Y-%m-%d}, "
              f"{len(col)} days, total {int(col.sum()):,}, median {col.median():.0f}/day, "
              f"days with zero {int((col == 0).sum())}")
    for share in NIGHT_SHARES.values():
        col = daily[share].dropna()
        print(f"{share}: mean {col.mean():.1%}, median {col.median():.1%}, "
              f"days with any night use {(col > 0).mean():.0%}")


if __name__ == "__main__":
    main()
