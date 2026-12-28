"""Daily coffee from the Starbucks app history.

The export is one sheet of events (date, time, event type, store, stars). Only
rows of type "Kahve" (a coffee bought) are counted; star events ("Kazanılan /
Harcanan / Süresi Dolan Yıldız") are points, not purchases, and are ignored.

Daily measures:

  coffees              coffees bought that day
  campus_coffees       of those, at the store on the Sabancı University campus
  first_coffee_hour    local time of the day's first coffee, in hours (13.5 = 13:30);
                       empty on days without coffee

Campus matters because on days I am on campus I both study more and walk past
the store, so the analysis controls for it. Store names are only used to set
this flag; they are not stored.

Times in the sheet are local: every coffee falls between 08:00 and 22:59, the
stores' opening hours (in UTC they would run until 01:00). Days are the same
05:00 analysis days as for the other sources. Days between the first and last
event of any type are covered, so a day without coffee there is a real zero.

Usage:
    python -m src.starbucks_parse
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.paths import INTERIM, RAW_STARBUCKS, TIMEZONE, ensure_dirs
from src.timeutils import DAY_START_HOUR, analysis_day

DAILY = INTERIM / "starbucks_daily.parquet"

COFFEE_EVENT = "Kahve"
CAMPUS_STORE = "SABANCI UNIVERSITESI"


def read_events(path: Path = RAW_STARBUCKS) -> pd.DataFrame:
    """All events with a local timestamp, event type and campus flag (no store names)."""
    raw = pd.read_excel(path)
    raw.columns = ["date", "time", "event", "store", "stars"]
    stamp = pd.to_datetime(raw.date.dt.strftime("%Y-%m-%d") + " " + raw.time.astype(str),
                           format="%Y-%m-%d %H:%M:%S")
    return pd.DataFrame({
        "local_time": stamp.dt.tz_localize(TIMEZONE),
        "event": raw.event,
        "campus": raw.store.fillna("").str.upper().str.contains(CAMPUS_STORE, regex=False),
    })


def build_daily(events: pd.DataFrame, day_start_hour: int = DAY_START_HOUR) -> pd.DataFrame:
    """One row per covered day: coffees, campus coffees and first-coffee hour."""
    events = events.assign(day=analysis_day(events.local_time, day_start_hour))
    coffee = events[events.event == COFFEE_EVENT]
    hour = coffee.local_time.dt.hour + coffee.local_time.dt.minute / 60
    daily = pd.DataFrame({
        "coffees": coffee.groupby("day").size(),
        "campus_coffees": coffee.groupby("day").campus.sum(),
        "first_coffee_hour": hour.groupby(coffee.day).min(),
    })
    days = pd.date_range(events.day.min(), events.day.max(), freq="D", name="day")
    daily = daily.reindex(days)
    counts = ["coffees", "campus_coffees"]
    daily[counts] = daily[counts].fillna(0).astype(int)
    return daily


def main() -> None:
    ensure_dirs()
    daily = build_daily(read_events())
    daily.to_parquet(DAILY)
    with_coffee = daily[daily.coffees > 0]
    print(f"Wrote {len(daily):,} days ({daily.index.min():%Y-%m-%d} -> {daily.index.max():%Y-%m-%d}) to {DAILY}")
    print(f"Coffees: {daily.coffees.sum():,} on {len(with_coffee):,} days; "
          f"{daily.campus_coffees.sum() / daily.coffees.sum():.0%} on campus; "
          f"max {daily.coffees.max()} in a day")
    print(f"First coffee of the day: median {with_coffee.first_coffee_hour.median():.1f} h")


if __name__ == "__main__":
    main()
