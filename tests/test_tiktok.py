"""Unit tests for the TikTok parser, on a hand-made export only."""
import pandas as pd

import numpy as np

from src.tiktok_parse import build_daily, event_times, timezone_check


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


def test_only_counts_and_shares_are_kept():
    daily = build_daily(export(["2026-01-01 12:00:00"], ["2026-01-01 12:00:00"]))
    assert list(daily.columns) == [
        "tiktok_logins", "tiktok_night_login_share", "tiktok_videos", "tiktok_night_video_share"]


def test_night_share_belongs_to_the_evening_before():
    # Istanbul times: 1 Jan 20:00 and 2 Jan 02:00 (night) are both the 1 Jan analysis day
    daily = build_daily(export([], ["2026-01-01 17:00:00", "2026-01-01 23:00:00"]))
    assert daily.loc["2026-01-01", "tiktok_night_video_share"] == 0.5


def test_timezone_check_finds_a_known_shift():
    rng = np.random.default_rng(0)
    local = pd.Series(pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 30 * 24, 400), unit="h"))
    written_in_utc = local - pd.Timedelta(hours=3)
    overlap = timezone_check(written_in_utc, local)
    assert overlap.idxmax() == 3


def test_month_and_weekday_means_are_removed():
    from src.validate_tiktok import remove_month_weekday_means
    days = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    month_level = pd.Series(days.month * 10.0, index=days)
    weekday_rhythm = pd.Series((days.dayofweek >= 5) * 5.0, index=days)
    out = remove_month_weekday_means(month_level + weekday_rhythm)
    assert out.abs().max() < 1.0  # only small leftovers from months with uneven weekdays


def test_proxy_check_fails_when_logins_do_not_track_videos():
    from src.validate_tiktok import proxy_checks
    days = pd.date_range("2026-06-01", periods=60, freq="D")
    rng = np.random.default_rng(1)
    daily = pd.DataFrame({
        "tiktok_logins": rng.integers(10, 50, 60), "tiktok_videos": rng.integers(100, 500, 60),
        "tiktok_night_login_share": rng.random(60), "tiktok_night_video_share": rng.random(60)}, index=days)
    rho_check = proxy_checks(daily)[1]
    assert rho_check.level == "FAIL" and not rho_check.ok
