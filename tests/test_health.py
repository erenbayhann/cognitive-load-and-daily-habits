"""Unit tests for the Apple Health parser, on hand-made records and a tiny XML file."""
import pandas as pd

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
