"""Unit tests for music during ChatGPT sessions, on hand-made intervals only."""
import pandas as pd
import pytest

from src.chatgpt_music import covered_minutes, merge_intervals, session_music

T = lambda hm: pd.Timestamp(f"2026-01-01 {hm}", tz="Europe/Istanbul")


def test_merge_and_cover():
    merged = merge_intervals(pd.Series([T("10:00"), T("10:05"), T("11:00")]),
                             pd.Series([T("10:10"), T("10:20"), T("11:30")]))
    assert len(merged[0]) == 2  # 10:00-10:20 and 11:00-11:30
    assert covered_minutes(merged, T("10:15"), T("11:10")) == pytest.approx(15)  # 5 + 10
    assert covered_minutes(merged, T("12:00"), T("13:00")) == 0


def test_session_music_by_device():
    sessions = pd.DataFrame({
        "session_id": [1], "day": [pd.Timestamp("2026-01-01")],
        "start": [T("10:00").tz_convert("UTC")], "end": [T("10:29").tz_convert("UTC")],
    })
    plays = pd.DataFrame({
        "start": [T("09:50"), T("10:20")], "end": [T("10:10"), T("10:40")],
        "minutes": [20.0, 20.0], "device": ["phone", "pc"],
    })
    out = session_music(sessions, plays, tail_minutes=1).iloc[0]
    assert out.minutes == pytest.approx(30)
    assert out.music_minutes == pytest.approx(20)  # 10:00-10:10 and 10:20-10:30
    assert out.music_pc_minutes == pytest.approx(10)
