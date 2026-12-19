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

Times carry their own UTC offset in the export; they are converted to Istanbul
time and mapped to the same 05:00 analysis day as the other sources, by the
record's start time.

Usage:
    python -m src.health_parse
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from src.paths import INTERIM, RAW_HEALTH, TIMEZONE, ensure_dirs
from src.timeutils import analysis_day

RECORDS = INTERIM / "health_records.parquet"
DAILY_STEPS = INTERIM / "health_daily_steps.parquet"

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


def daily_steps(records: pd.DataFrame) -> pd.Series:
    """Raw sum of step records per analysis day, over all sources."""
    steps = records[records.kind == "steps"]
    return steps.groupby("day").value.sum().rename("steps")


def main() -> None:
    ensure_dirs()
    records = parse_records(iter_records())
    records.to_parquet(RECORDS, index=False)
    steps = daily_steps(records)
    steps.to_frame().to_parquet(DAILY_STEPS)
    print(f"Wrote {len(records):,} records to {RECORDS}")
    summary = records.groupby(["kind", "source"]).agg(
        records=("value", "size"), first_day=("day", "min"), last_day=("day", "max"))
    print(summary.to_string())
    print(f"Wrote {len(steps):,} days of steps to {DAILY_STEPS} (median {steps.median():,.0f}/day)")


if __name__ == "__main__":
    main()
