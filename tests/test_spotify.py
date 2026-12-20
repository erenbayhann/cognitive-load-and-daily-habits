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
