"""Checks on the hand-written academic calendar (a committed file, not personal data)."""
import pandas as pd
import pytest

from src.load_index import MAIN_END, MAIN_START
from src.paths import CALENDAR


@pytest.fixture(scope="module")
def calendar():
    return pd.read_csv(CALENDAR, comment="#", parse_dates=["start", "end"])


def test_periods_cover_every_day_once(calendar):
    periods = calendar[calendar.type == "period"].sort_values("start")
    assert (periods.end >= periods.start).all()
    gaps = periods.start.iloc[1:].to_numpy() - periods.end.iloc[:-1].to_numpy()
    assert (gaps == pd.Timedelta(days=1)).all()  # next period starts the day after
    assert periods.start.min() <= MAIN_START and periods.end.max() >= MAIN_END


def test_known_names_and_holidays_inside_the_range(calendar):
    periods = calendar[calendar.type == "period"]
    assert set(periods.name) <= {"pre_term", "classes", "finals", "break", "summer"}
    holidays = calendar[calendar.type == "holiday"]
    assert (holidays.start >= periods.start.min()).all() and (holidays.end <= periods.end.max()).all()
