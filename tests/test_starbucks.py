"""Unit tests for the Starbucks parser, on a tiny hand-made Excel file."""
import pandas as pd
import pytest

from src.starbucks_parse import build_daily, read_events


def sheet(tmp_path, rows):
    path = tmp_path / "starbucks.xlsx"
    df = pd.DataFrame(rows, columns=["Tarih", "Saat", "Olay", "Mağaza", "Yıldız"])
    df["Tarih"] = pd.to_datetime(df.Tarih)
    df.to_excel(path, index=False)
    return path


@pytest.fixture
def daily(tmp_path):
    path = sheet(tmp_path, [
        ("2026-01-01", "09:30:00", "Kahve", "SABANCI UNIVERSITESI ORHANLI", 1),
        ("2026-01-01", "15:00:00", "Kahve", "Some Other Store", 1),
        ("2026-01-01", "16:00:00", "Kazanılan Yıldız", "Some Other Store", 1),
        ("2026-01-03", "08:15:00", "Harcanan Yıldız", "Some Other Store", 5),
        ("2026-01-04", "12:00:00", "Kahve", "Some Other Store", 1),
    ])
    return build_daily(read_events(path))


def test_only_coffee_events_are_counted(daily):
    assert daily.loc["2026-01-01", "coffees"] == 2
    assert daily.coffees.sum() == 3


def test_campus_flag(daily):
    assert daily.loc["2026-01-01", "campus_coffees"] == 1
    assert daily.loc["2026-01-04", "campus_coffees"] == 0


def test_first_coffee_hour(daily):
    assert daily.loc["2026-01-01", "first_coffee_hour"] == pytest.approx(9.5)
    assert pd.isna(daily.loc["2026-01-02", "first_coffee_hour"])


def test_covered_days_without_coffee_are_zero(daily):
    assert list(daily.index) == list(pd.date_range("2026-01-01", "2026-01-04", name="day"))
    assert daily.loc["2026-01-02", "coffees"] == 0
    assert daily.loc["2026-01-03", "coffees"] == 0  # star event only


def test_store_names_are_not_kept(tmp_path):
    events = read_events(sheet(tmp_path, [("2026-01-01", "10:00:00", "Kahve", "Some Other Store", 1)]))
    assert list(events.columns) == ["local_time", "event", "campus"]
