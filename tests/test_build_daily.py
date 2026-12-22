"""Unit tests for the merged daily table, on hand-made source tables."""
import pandas as pd

from src.build_daily import SOURCES, coverage, merge

DAYS = pd.date_range("2026-01-01", "2026-01-04", name="day")


def table(columns, days=DAYS, value=1.0):
    return pd.DataFrame({c: value for c in columns}, index=days)


def sources(videos_from="2026-01-03", chatgpt_days=DAYS[:2]):
    cols = {
        "load_index": ["load_index"], "chatgpt_features": ["user_messages"],
        "difficulty": ["mean_difficulty", "code_messages", "debug_messages", "math_messages", "academic_messages"],
        "music": ["chatgpt_music_minutes", "chatgpt_music_share"],
        "tiktok": ["tiktok_logins", "tiktok_videos"], "health": ["steps"],
        "starbucks": ["coffees"], "spotify": ["spotify_minutes"],
    }
    tables = {}
    for name, _, path, _ in SOURCES:
        key = "load_index" if name == "chatgpt" else "tiktok" if name.startswith("tiktok") else name
        days = chatgpt_days if key in ("difficulty", "music") else DAYS
        tables[path] = table(cols[key], days)
    tiktok = next(p for n, _, p, _ in SOURCES if n == "tiktok_videos")
    tables[tiktok].loc[tables[tiktok].index < videos_from, "tiktok_videos"] = float("nan")
    return tables


def test_one_row_per_day_and_each_column_once():
    daily = merge(sources(), DAYS[0], DAYS[-1])
    assert list(daily.index) == list(DAYS)
    assert daily.columns.is_unique


def test_coverage_flags_follow_the_sources():
    daily = merge(sources(), DAYS[0], DAYS[-1])
    assert daily.has_tiktok_videos.tolist() == [False, False, True, True]
    assert daily.has_spotify.all()
    assert coverage(daily).loc["tiktok_videos", "days"] == 2


def test_days_without_chatgpt_have_zero_counts_but_missing_averages():
    daily = merge(sources(), DAYS[0], DAYS[-1])
    assert daily.loc["2026-01-04", "code_messages"] == 0
    assert daily.loc["2026-01-04", "chatgpt_music_minutes"] == 0
    assert pd.isna(daily.loc["2026-01-04", "mean_difficulty"])
    assert pd.isna(daily.loc["2026-01-04", "chatgpt_music_share"])


def test_days_outside_a_source_stay_missing():
    daily = merge(sources(), "2025-12-31", DAYS[-1])
    assert pd.isna(daily.loc["2025-12-31", "coffees"])
    assert not daily.loc["2025-12-31", "has_starbucks"]


def test_day_labels_from_calendar_window_and_phone():
    from src.build_daily import label_days
    days = pd.date_range("2026-05-21", "2026-05-26", name="day")
    calendar = pd.DataFrame({
        "type": ["period", "period", "holiday"],
        "start": pd.to_datetime(["2026-05-01", "2026-05-23", "2026-05-25"]),
        "end": pd.to_datetime(["2026-05-22", "2026-05-31", "2026-05-26"]),
        "name": ["classes", "break", "Sacrifice Holiday"], "term": ["spring_2026"] * 3,
    })
    out = label_days(pd.DataFrame(index=days), calendar, switch=pd.Timestamp("2026-05-24"))
    assert out.period.tolist() == ["classes", "classes", "break", "break", "break", "break"]
    assert out.holiday.notna().tolist() == [False, False, False, False, True, True]
    assert out.window.tolist() == ["main", "main", "detail", "detail", "detail", "detail"]
    assert out.phone.tolist() == ["old", "old", "old", "new", "new", "new"]
    assert out.weekend.tolist() == [False, False, True, True, False, False]  # 23-24 May 2026 is a weekend


def test_phone_switch_is_first_day_of_the_latest_source():
    from src.build_daily import phone_switch_day
    records = pd.DataFrame({
        "kind": ["steps", "steps", "steps", "headphone_db"],
        "source": ["source_2", "source_1", "source_1", "source_3"],
        "start": pd.to_datetime(["2026-01-01", "2026-02-10", "2026-03-01", "2026-04-01"]),
        "day": pd.to_datetime(["2026-01-01", "2026-02-10", "2026-03-01", "2026-04-01"]),
    })
    assert phone_switch_day(records) == pd.Timestamp("2026-02-10")
