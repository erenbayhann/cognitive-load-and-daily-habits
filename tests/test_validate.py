"""Unit tests for the daily-table checks, on a small hand-made table."""
import pandas as pd

from src import validate


def table(days=pd.date_range("2026-01-01", "2026-01-03", name="day")):
    n = len(days)
    d = pd.DataFrame(index=days)
    for column, (low, _) in validate.RANGES.items():
        d[column] = float(low)
    for column in validate.COMPLETE:
        d[column] = 1.0
    d["campus_coffees"] = 0
    d["spotify_phone_minutes"] = d["spotify_pc_minutes"] = 0.0
    for flag in validate.FLAG_COLUMNS:
        d[flag] = True
    for label in validate.LABELS:
        d[label] = "x"
    d["period"] = "classes"
    d["weekday"] = days.dayofweek
    return d


def run(d, monkeypatch):
    monkeypatch.setattr(validate, "MAIN_START", d.index.min())
    monkeypatch.setattr(validate, "MAIN_END", d.index.max())
    return validate.run(d)


def test_clean_table_passes(monkeypatch):
    assert run(table(), monkeypatch)


def test_out_of_range_value_fails(monkeypatch):
    d = table()
    d.loc[d.index[0], "coffees"] = 25
    assert not run(d, monkeypatch)


def test_flag_must_match_values(monkeypatch):
    d = table()
    d["tiktok_videos"] = float("nan")  # flag still says covered
    assert not run(d, monkeypatch)


def test_missing_day_fails(monkeypatch):
    d = table()
    monkeypatch.setattr(validate, "MAIN_START", d.index.min())
    monkeypatch.setattr(validate, "MAIN_END", d.index.max() + pd.Timedelta(days=1))
    assert not validate.run(d)
