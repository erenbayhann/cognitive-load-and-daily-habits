"""Unit tests for the Apple Health parser, on hand-made records and a tiny XML file."""
import pandas as pd
import pytest

from src.health_parse import daily_steps, iter_records, parse_records

XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
 <Me HKCharacteristicTypeIdentifierBiologicalSex="HKBiologicalSexNotSet"/>
 <Record type="HKQuantityTypeIdentifierStepCount" sourceName="Phone A" unit="count"
   startDate="2026-01-01 10:00:00 +0300" endDate="2026-01-01 10:05:00 +0300" value="120"/>
 <Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Watch" unit="count/min"
   startDate="2026-01-01 10:00:00 +0300" endDate="2026-01-01 10:00:00 +0300" value="70"/>
 <Record type="HKQuantityTypeIdentifierHeadphoneAudioExposure" sourceName="Phone A" unit="dBASPL"
   startDate="2026-01-01 11:00:00 +0300" endDate="2026-01-01 11:30:00 +0300" value="72.5"/>
</HealthData>"""


def row(kind="steps", source="Phone A", start="2026-01-01 10:00:00 +0300", value="100"):
    return kind, source, start, start, value


def test_only_wanted_types_are_read(tmp_path):
    path = tmp_path / "export.xml"
    path.write_text(XML, encoding="utf-8")
    kinds = [r[0] for r in iter_records(path)]
    assert kinds == ["steps", "headphone_db"]


def test_source_names_are_replaced_by_labels():
    df = parse_records([row(source="Device X"), row(source="Other"), row(source="Device X")])
    assert df.source.tolist() == ["source_1", "source_2", "source_1"]


def test_times_use_their_offset_and_the_analysis_day():
    # 01:30 UTC = 04:30 Istanbul, before 05:00, so it belongs to the previous day
    df = parse_records([row(start="2026-01-02 01:30:00 +0000")])
    assert df.start.iloc[0].hour == 4
    assert df.day.iloc[0] == pd.Timestamp("2026-01-01")


def test_daily_steps_sum_records_and_ignore_headphones():
    df = parse_records([row(value="100"), row(value="50"), row(kind="headphone_db", value="70")])
    assert daily_steps(df).to_dict() == {pd.Timestamp("2026-01-01"): 150}


def test_same_hour_on_two_devices_counts_once():
    df = parse_records([
        row(source="Old phone", start="2026-01-01 10:10:00 +0300", value="300"),
        row(source="New phone", start="2026-01-01 10:20:00 +0300", value="250"),
        row(source="New phone", start="2026-01-01 11:00:00 +0300", value="40"),
    ])
    # 10:00-11:00 keeps only the device with more steps (300); 11:00 has one device
    assert daily_steps(df).iloc[0] == 340


def test_exact_duplicate_records_count_once():
    df = parse_records([row(value="100"), row(value="100")])
    assert daily_steps(df).iloc[0] == 100


def test_overlapping_intervals_are_counted_once():
    from src.health_parse import union_minutes
    t = lambda m: pd.Timestamp("2026-01-01 10:00") + pd.Timedelta(minutes=m)
    starts = pd.Series([t(0), t(5), t(30)])
    ends = pd.Series([t(10), t(15), t(40)])
    assert union_minutes(starts, ends) == 25  # 10:00-10:15 and 10:30-10:40


def test_decibels_are_averaged_as_energy():
    import numpy as np
    from src.health_parse import energy_mean_db
    # equal time at 60 and 70 dB: energy mean is 67.4 dB, not the plain mean of 65
    assert energy_mean_db(pd.Series([60.0, 70.0]), pd.Series([1.0, 1.0])) == pytest.approx(67.40, abs=0.01)
    assert np.isnan(energy_mean_db(pd.Series([70.0]), pd.Series([0.0])))


def test_days_without_headphone_records_are_zero_minutes():
    from src.health_parse import daily_headphones
    hp = lambda start, end: ("headphone_db", "A", start, end, "70")
    df = parse_records([
        hp("2026-01-01 10:00:00 +0300", "2026-01-01 10:30:00 +0300"),
        hp("2026-01-03 10:00:00 +0300", "2026-01-03 10:10:00 +0300"),
    ])
    daily = daily_headphones(df)
    assert daily.headphone_minutes.tolist() == [30, 0, 10]
    assert pd.isna(daily.loc["2026-01-02", "headphone_db"])
    assert daily.loc["2026-01-01", "headphone_db"] == pytest.approx(70)
