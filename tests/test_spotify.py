"""Unit tests for the Spotify parser, on a tiny hand-made export folder."""
import json

import pandas as pd
import pytest

from src.spotify_parse import parse_plays, read_records


def record(ts="2026-01-01T12:10:00Z", ms=600_000, platform="ios", **extra):
    r = {"ts": ts, "ms_played": ms, "platform": platform, "ip_addr": "10.0.0.1", "conn_country": "TR",
         "master_metadata_track_name": "Some Song", "spotify_track_uri": "spotify:track:x",
         "spotify_episode_uri": None, "audiobook_uri": None, "skipped": False, "reason_start": "trackdone",
         "reason_end": "trackdone", "shuffle": False, "offline": False}
    r.update(extra)
    return r


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "Streaming_History_Audio_2026.json").write_text(json.dumps([
        record(),
        record(ts="2026-01-02T01:30:00Z", platform="windows 10 (10.0.19045; x64)", skipped=True),
        record(spotify_episode_uri="spotify:episode:y", spotify_track_uri=None),
    ]), encoding="utf-8")
    (tmp_path / "Streaming_History_Video_2026.json").write_text(json.dumps([record()]), encoding="utf-8")
    return tmp_path


def test_only_audio_files_and_selected_fields_are_read(folder):
    records = read_records(folder)
    assert len(records) == 3
    assert all("ip_addr" not in r and "master_metadata_track_name" not in r for r in records)


def test_play_table_has_no_identifying_columns(folder):
    plays = parse_plays(read_records(folder))
    assert not {"ip_addr", "conn_country", "master_metadata_track_name"} & set(plays.columns)


def test_start_is_end_minus_play_time_in_local_time(folder):
    plays = parse_plays(read_records(folder))
    first = plays.iloc[0]
    assert first.end.hour == 15 and first.start.hour == 15 and first.start.minute == 0  # 12:10 UTC = 15:10
    assert first.minutes == pytest.approx(10)


def test_device_kind_and_day(folder):
    plays = parse_plays(read_records(folder))
    assert sorted(plays.device) == ["pc", "phone", "phone"]
    assert sorted(plays.kind) == ["podcast", "song", "song"]
    pc = plays[plays.device == "pc"].iloc[0]
    assert pc.day == pd.Timestamp("2026-01-01")  # 04:20 Istanbul on 2 Jan belongs to 1 Jan
    assert pc.skipped


def plays_table(rows):
    """rows: (day, device, minutes, kind, reason_end)."""
    return pd.DataFrame(rows, columns=["day", "device", "minutes", "kind", "reason_end"]).assign(
        day=lambda d: pd.to_datetime(d.day))


def test_daily_minutes_by_device_and_zero_days():
    from src.spotify_parse import build_daily
    daily = build_daily(plays_table([
        ("2026-01-01", "phone", 10.0, "song", "trackdone"),
        ("2026-01-01", "pc", 5.0, "podcast", "endplay"),
        ("2026-01-03", "pc", 2.0, "song", "trackdone"),
    ]))
    assert daily.loc["2026-01-01", ["spotify_minutes", "spotify_phone_minutes", "spotify_pc_minutes"]].tolist() == [15, 10, 5]
    assert daily.loc["2026-01-02", "spotify_minutes"] == 0
    assert daily.loc["2026-01-01", "spotify_songs"] == 1  # the podcast is not a song


def test_skip_rate_counts_next_button_and_needs_enough_songs():
    from src.spotify_parse import build_daily
    rows = [("2026-01-01", "phone", 1.0, "song", "fwdbtn")] * 3 + [("2026-01-01", "phone", 3.0, "song", "trackdone")] * 7
    rows += [("2026-01-02", "phone", 1.0, "song", "endplay")] * 2 + [("2026-01-02", "phone", 1.0, "song", "fwdbtn")]
    daily = build_daily(plays_table(rows), min_songs=10)
    assert daily.loc["2026-01-01", "spotify_skip_rate"] == pytest.approx(0.3)
    assert pd.isna(daily.loc["2026-01-02", "spotify_skip_rate"])  # only 3 songs


def daily_pair(phone, headphones):
    import numpy as np
    days = pd.date_range("2026-01-01", periods=len(phone), freq="D", name="day")
    spotify = pd.DataFrame({"spotify_phone_minutes": phone, "spotify_pc_minutes": np.random.default_rng(9).uniform(0, 60, len(phone))}, index=days)
    return spotify, pd.DataFrame({"headphone_minutes": headphones}, index=days)


def test_agreement_check_passes_when_phone_listening_tracks_headphones():
    import numpy as np
    from src.validate_spotify import agreement_checks
    rng = np.random.default_rng(2)
    phone = rng.uniform(0, 120, 60)
    check = agreement_checks(*daily_pair(phone, phone * 0.9 + rng.normal(0, 5, 60)))[1]
    assert check.level == "FAIL" and check.ok


def test_agreement_check_fails_when_they_are_unrelated():
    import numpy as np
    from src.validate_spotify import agreement_checks
    rng = np.random.default_rng(3)
    check = agreement_checks(*daily_pair(rng.uniform(0, 120, 60), rng.uniform(0, 120, 60)))[1]
    assert not check.ok
