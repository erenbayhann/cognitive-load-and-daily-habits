"""Unit tests for the ChatGPT pipeline.

All inputs are small hand-made examples: the tests never read personal data,
so they run on any machine with `python -m pytest`.
"""
import pandas as pd
import pytest

from src.chatgpt_features import daily_message_features, sessionize
from src.chatgpt_parse import extract_text, main_path_ids
from src.difficulty import message_signals
from src.timeutils import analysis_day, to_local


def messages(*rows, day="2026-01-01"):
    """Build a message table from (time, role) pairs given in local Istanbul time."""
    times = pd.to_datetime([t for t, _ in rows]).tz_localize("Europe/Istanbul").tz_convert("UTC")
    return pd.DataFrame({
        "create_time": times,
        "role": [r for _, r in rows],
        "is_reasoning": False,
        "day": pd.Timestamp(day),
    })


# --- time handling ---------------------------------------------------------

def test_naive_timestamps_are_treated_as_utc():
    local = to_local(pd.Series(pd.to_datetime(["2026-03-02 21:00"])))
    assert local.iloc[0].hour == 0 and str(local.iloc[0].tz) == "Europe/Istanbul"


@pytest.mark.parametrize("local_time, expected_day", [
    ("2026-03-03 02:30", "2026-03-02"),  # late night belongs to the previous day
    ("2026-03-03 04:59", "2026-03-02"),
    ("2026-03-03 05:00", "2026-03-03"),  # the day starts at 05:00
    ("2026-03-03 23:59", "2026-03-03"),
])
def test_analysis_day_starts_at_five(local_time, expected_day):
    ts = pd.Series(pd.to_datetime([local_time])).dt.tz_localize("Europe/Istanbul")
    assert analysis_day(ts).iloc[0] == pd.Timestamp(expected_day)


def test_analysis_day_rejects_invalid_hour():
    ts = pd.Series(pd.to_datetime(["2026-03-03 10:00"])).dt.tz_localize("Europe/Istanbul")
    with pytest.raises(ValueError):
        analysis_day(ts, day_start_hour=24)


# --- parsing ---------------------------------------------------------------

def test_extract_text_counts_attachments():
    text, attachments = extract_text({"parts": ["hello", {"asset_pointer": "x"}, "world"]})
    assert text == "hello\nworld" and attachments == 1


def test_main_path_follows_parents_from_current_node():
    mapping = {
        "root": {"parent": None},
        "q": {"parent": "root"},
        "old_answer": {"parent": "q"},    # regenerated, not shown at the end
        "new_answer": {"parent": "q"},
    }
    assert main_path_ids(mapping, "new_answer") == {"root", "q", "new_answer"}


def test_main_path_survives_a_cycle():
    mapping = {"a": {"parent": "b"}, "b": {"parent": "a"}}
    assert main_path_ids(mapping, "a") == {"a", "b"}


# --- sessions --------------------------------------------------------------

def test_gap_longer_than_threshold_starts_new_session():
    m = messages(("2026-01-01 10:00", "user"), ("2026-01-01 10:01", "assistant"),
                 ("2026-01-01 10:30", "user"), ("2026-01-01 10:32", "assistant"))
    s = sessionize(m, gap_minutes=15, tail_minutes=1)
    assert s.active_minutes.tolist() == [2.0, 3.0]


def test_gap_equal_to_threshold_stays_in_session():
    m = messages(("2026-01-01 10:00", "user"), ("2026-01-01 10:15", "user"))
    assert len(sessionize(m, gap_minutes=15)) == 1


def test_reasoning_messages_do_not_extend_sessions():
    m = messages(("2026-01-01 10:00", "user"), ("2026-01-01 10:10", "assistant"))
    m.loc[1, "is_reasoning"] = True
    s = sessionize(m, tail_minutes=1)
    assert s.active_minutes.tolist() == [1.0]


def test_sessions_never_cross_days():
    m = pd.concat([
        messages(("2026-01-01 04:50", "user"), day="2025-12-31"),
        messages(("2026-01-01 05:05", "user"), day="2026-01-01"),
    ], ignore_index=True)
    assert len(sessionize(m, gap_minutes=60)) == 2


# --- daily features --------------------------------------------------------

def test_pastes_are_capped_in_typed_characters():
    m = pd.DataFrame({
        "role": "user", "day": pd.Timestamp("2026-01-01"), "conversation_id": "c1",
        "message_id": ["m1", "m2"], "n_chars": [100, 50_000], "n_attachments": 0, "n_code_blocks": 0,
        "local_time": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 11:00"]).tz_localize("Europe/Istanbul"),
        "is_reasoning": False,
    })
    row = daily_message_features(m, paste_chars=2_000).iloc[0]
    assert row.user_chars_raw == 50_100
    assert row.user_chars_typed == 2_100
    assert row.pastes == 1


# --- difficulty ------------------------------------------------------------

@pytest.mark.parametrize("text, signal", [
    ("```python\nprint(1)\n```", "code"),
    ("I get a TypeError when I run it", "debug"),
    ("kod çalışmıyor neden", "debug"),
    ("solve $x^2 = 4$", "math"),
    ("bu matrisin özdeğerleri", "math"),
    ("CS 300 ödev sorusu", "academic"),
])
def test_signals_detect_examples(text, signal):
    blocks = text.count("```") // 2
    flags = message_signals(pd.Series([text]), pd.Series([blocks])).iloc[0]
    assert flags[signal]


@pytest.mark.parametrize("text", [
    "ödevimi bitirdim",          # Turkish suffixes must still match
    "sınavları ne zaman",
    "matematik dersinde",
])
def test_turkish_suffixes_match(text):
    assert message_signals(pd.Series([text]), pd.Series([0])).iloc[0].academic


@pytest.mark.parametrize("text", [
    "tamam teşekkürler",
    "bugün hava güzel",          # "bug" must not match "bugün" (today)
    "for example this one",      # "exam" must not match "example"
    "ne dersen o olsun",         # "ders" must not match "dersen" (if you say)
])
def test_plain_chat_scores_zero(text):
    assert message_signals(pd.Series([text]), pd.Series([0])).iloc[0].difficulty == 0


def test_difficulty_counts_signals():
    text = "homework: my code gives an error\n```\nx = 1\n```"
    flags = message_signals(pd.Series([text]), pd.Series([1])).iloc[0]
    assert flags.difficulty == 3  # code, debug, academic
