"""Steps and headphone audio from the Apple Health export.

`export.xml` is a 200+ MB file, so it is read as a stream (`iterparse`) and
each element is discarded as soon as it has been looked at. Only two record
types are kept:

  StepCount                 steps counted over a short interval
  HeadphoneAudioExposure    sound level (dBA) at the headphones over an interval

From each record only the type, start and end time, value and its source are
kept. Source names are device names, which can contain people's names, so they
are never stored: each source is replaced by a neutral label (`source_1`,
`source_2`, ...) in order of first appearance in the file.

Steps from more than one device
-------------------------------
When two devices (say a phone and a watch, or an old and a new phone during a
switch) both record steps in the same hour, a plain sum counts those steps
twice. Apple Health avoids this by counting one source at a time (by a device
priority set in the app); here, for every clock hour, only the source with the
most steps in that hour is kept. Exact duplicate records (same source, times
and value) are dropped first. In the main window every day has a single source,
so the only change there is one duplicate record; the rule matters for a few
older days and protects against future exports.

Headphone audio
---------------
Each headphone record is an interval with one average sound level (dBA). The
phone writes these whenever Apple-compatible headphones play audio, so:

  headphone_minutes   length of the union of the day's intervals (records
                      overlap, so a plain sum would count some minutes twice)
  headphone_db        energy-averaged level of the day: decibels are
                      logarithmic, so levels are averaged as sound energy
                      10^(dB/10), weighted by each interval's length, and turned
                      back into dB. A plain mean of dB values would understate
                      loud periods. Empty on days without headphone use.

A day without any headphone record counts as 0 minutes. That is not the same as
"no audio": on such days I still listened to some Spotify on the phone (median
18 minutes, against 63 on days with records), presumably through the speaker or
headphones that do not report to Health. The measure is "time with headphones
that report to Health".

Times carry their own UTC offset in the export; they are converted to Istanbul
time and mapped to the same 05:00 analysis day as the other sources, by the
record's start time.

Usage:
    python -m src.health_parse
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import INTERIM, RAW_HEALTH, TIMEZONE, ensure_dirs
from src.timeutils import analysis_day

RECORDS = INTERIM / "health_records.parquet"
DAILY = INTERIM / "health_daily.parquet"

TYPES = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierHeadphoneAudioExposure": "headphone_db",
}
TIME_FORMAT = "%Y-%m-%d %H:%M:%S %z"


def iter_records(path: Path = RAW_HEALTH):
    """Yield (kind, source name, start, end, value) for the wanted record types."""
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "Record":
            kind = TYPES.get(el.get("type"))
            if kind is not None:
                yield kind, el.get("sourceName"), el.get("startDate"), el.get("endDate"), el.get("value")
        el.clear()


def parse_records(rows) -> pd.DataFrame:
    """Record table with anonymous source labels, local times and analysis day."""
    df = pd.DataFrame(list(rows), columns=["kind", "source", "start", "end", "value"])
    labels = {name: f"source_{i}" for i, name in enumerate(dict.fromkeys(df.source), start=1)}
    df["source"] = df.source.map(labels)
    for col in ("start", "end"):
        df[col] = pd.to_datetime(df[col], format=TIME_FORMAT, utc=True).dt.tz_convert(TIMEZONE)
    df["value"] = pd.to_numeric(df.value)
    df["day"] = analysis_day(df.start)
    return df


def hourly_steps(records: pd.DataFrame) -> pd.DataFrame:
    """Steps per clock hour, keeping one source per hour (the one with the most steps)."""
    steps = records[records.kind == "steps"].drop_duplicates(["source", "start", "end", "value"])
    per_source = (steps.assign(hour=steps.start.dt.floor("h"))
                  .groupby(["hour", "source"], as_index=False)
                  .agg(steps=("value", "sum"), day=("day", "first")))
    best = per_source.sort_values(["hour", "steps"], ascending=[True, False]).drop_duplicates("hour")
    return best.reset_index(drop=True)


def daily_steps(records: pd.DataFrame) -> pd.Series:
    """Steps per analysis day without counting the same hour twice across devices."""
    return hourly_steps(records).groupby("day").steps.sum().rename("steps")


def raw_daily_steps(records: pd.DataFrame) -> pd.Series:
    """Plain sum of all step records per day, kept only to show what deduplication removed."""
    return records[records.kind == "steps"].groupby("day").value.sum().rename("steps_raw")


def union_minutes(starts: pd.Series, ends: pd.Series) -> float:
    """Total minutes covered by a set of possibly overlapping intervals."""
    total, cur_start, cur_end = pd.Timedelta(0), None, None
    for start, end in sorted(zip(starts, ends)):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total.total_seconds() / 60


def energy_mean_db(db: pd.Series, seconds: pd.Series) -> float:
    """Duration-weighted mean of sound energy, in dB; NaN if no time is covered."""
    if seconds.sum() <= 0:
        return np.nan
    return 10 * np.log10(np.average(10 ** (db / 10), weights=seconds))


def daily_headphones(records: pd.DataFrame) -> pd.DataFrame:
    """Headphone minutes and energy-averaged dB per day; 0 minutes on days without records."""
    hp = records[records.kind == "headphone_db"].drop_duplicates(["source", "start", "end", "value"])
    hp = hp.assign(seconds=(hp.end - hp.start).dt.total_seconds())
    daily = hp.groupby("day").apply(lambda g: pd.Series({
        "headphone_minutes": union_minutes(g.start, g.end),
        "headphone_db": energy_mean_db(g.value, g.seconds),
    }), include_groups=False)
    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="day")
    daily = daily.reindex(days)
    daily["headphone_minutes"] = daily.headphone_minutes.fillna(0)
    return daily


def build_daily(records: pd.DataFrame) -> pd.DataFrame:
    """Steps and headphone measures, one row per day covered by either."""
    return daily_steps(records).to_frame().join(daily_headphones(records), how="outer").rename_axis("day")


def main() -> None:
    ensure_dirs()
    records = parse_records(iter_records())
    records.to_parquet(RECORDS, index=False)
    daily = build_daily(records)
    daily.to_parquet(DAILY)
    steps = daily.steps.dropna()
    print(f"Wrote {len(records):,} records to {RECORDS}")
    summary = records.groupby(["kind", "source"]).agg(
        records=("value", "size"), first_day=("day", "min"), last_day=("day", "max"))
    print(summary.to_string())
    print(f"Wrote {len(daily):,} days to {DAILY}; steps median {steps.median():,.0f}/day")
    raw = raw_daily_steps(records)
    removed = (raw - steps).loc[lambda d: d > 0]
    print(f"Deduplication removed {removed.sum():,.0f} steps on {len(removed)} days "
          f"({removed.sum() / raw.sum():.2%} of all steps)")
    hp = daily.loc[daily.headphone_db.notna()]
    print(f"Headphones: {len(hp):,} days with use, median {hp.headphone_minutes.median():.0f} min/day, "
          f"median level {hp.headphone_db.median():.1f} dBA; "
          f"{int((daily.headphone_minutes == 0).sum()):,} days without use")


if __name__ == "__main__":
    main()
