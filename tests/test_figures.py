"""Unit tests for the figure helpers, on hand-made daily tables."""
import pandas as pd
import pytest

from src.figures import monthly_use


def test_monthly_use_averages_and_drops_partial_months():
    days = pd.date_range("2026-01-01", "2026-02-05", name="day")
    daily = pd.DataFrame({"active_minutes": 0.0, "user_messages": 0}, index=days)
    daily.loc["2026-01-01":"2026-01-10", ["active_minutes", "user_messages"]] = [31.0, 2]
    out = monthly_use(daily)
    assert list(out.index.astype(str)) == ["2026-01"]  # February has only 5 days
    assert out.loc["2026-01", "share_of_days"] == pytest.approx(10 / 31)
    assert out.loc["2026-01", "minutes_per_day"] == pytest.approx(10)


def test_weekday_profile_mean_and_interval():
    from src.figures import weekday_profile
    days = pd.date_range("2026-01-05", periods=14, name="day")  # two weeks from a Monday
    daily = pd.DataFrame({"weekday": days.dayofweek, "coffees": [1, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0]}, index=days)
    prof = weekday_profile(daily, "coffees")
    assert list(prof.index) == list(range(7))
    assert prof.loc[0, "mean"] == 2  # Mondays: 1 and 3
    assert prof.loc[0, "low"] < 2 < prof.loc[0, "high"]
    assert prof.loc[1, "low"] == prof.loc[1, "high"] == 0  # no spread on Tuesdays


def test_load_levels_are_equal_fifths():
    from src.figures import load_levels
    levels = load_levels(pd.Series(range(100), dtype=float))
    assert levels.value_counts().sort_index().tolist() == [20] * 5
    assert levels.iloc[0] == 0 and levels.iloc[-1] == 4
