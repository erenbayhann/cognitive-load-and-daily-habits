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
