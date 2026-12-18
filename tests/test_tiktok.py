"""Unit tests for the TikTok parser, on a hand-made export only."""
import pandas as pd

from src.tiktok_parse import build_daily, event_times


def export(logins, videos):
    return {"Your Activity": {
        "Login History": {"LoginHistoryList": [{"Date": d, "IP": "0.0.0.0"} for d in logins]},
        "Watch History": {"VideoList": [{"Date": d, "Link": "x"} for d in videos]},
    }}


def test_times_are_converted_from_utc():
    t = event_times(export(["2026-01-01 21:30:00"], []), "Login History", "LoginHistoryList")
    assert t.iloc[0].hour == 0 and t.iloc[0].day == 2  # 21:30 UTC = 00:30 Istanbul


def test_late_night_counts_for_previous_day():
    # 23:00 UTC = 02:00 Istanbul on 2 Jan, which belongs to the 1 Jan analysis day
    daily = build_daily(export(["2026-01-01 23:00:00"], ["2026-01-01 23:00:00"]))
    assert list(daily.index) == [pd.Timestamp("2026-01-01")]


def test_duplicate_logins_count_once_but_videos_in_same_second_all_count():
    same = "2026-01-01 12:00:00"
    daily = build_daily(export([same, same], [same, same, same]))
    assert daily.loc["2026-01-01", "tiktok_logins"] == 1
    assert daily.loc["2026-01-01", "tiktok_videos"] == 3


def test_zero_inside_coverage_missing_outside():
    daily = build_daily(export(
        ["2026-01-01 12:00:00", "2026-01-04 12:00:00"],
        ["2026-01-03 12:00:00", "2026-01-04 12:00:00"],
    ))
    assert daily.loc["2026-01-02", "tiktok_logins"] == 0
    assert pd.isna(daily.loc["2026-01-02", "tiktok_videos"])
    assert daily.loc["2026-01-03", "tiktok_videos"] == 1


def test_only_counts_are_kept():
    daily = build_daily(export(["2026-01-01 12:00:00"], ["2026-01-01 12:00:00"]))
    assert list(daily.columns) == ["tiktok_logins", "tiktok_videos"]
