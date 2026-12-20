"""Spotify listening history as a table of plays.

The Extended Streaming History has one record per play. From each record only
these fields are read:

  ts             when the play ended (UTC)
  ms_played      how long it played
  platform       which app: "ios" (phone) or "windows" (computer)
  spotify_*_uri  only to tell a song from a podcast episode; not stored
  skipped, reason_start, reason_end, shuffle, offline

Everything else is never read: IP address, country, and the names of songs,
artists, albums, podcasts and audiobooks.

Only the audio files (`Streaming_History_Audio_*.json`) are used; the video
files hold a few hundred video-podcast plays.

A play starts `ms_played` before `ts`. Times are converted to Istanbul time and
each play is given the 05:00 analysis day of its start.

Usage:
    python -m src.spotify_parse
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.paths import INTERIM, RAW_SPOTIFY, ensure_dirs
from src.timeutils import analysis_day, to_local

PLAYS = INTERIM / "spotify_plays.parquet"

FIELDS = ["ts", "ms_played", "platform", "skipped", "reason_start", "reason_end", "shuffle", "offline"]
DEVICES = {"ios": "phone", "android": "phone", "windows": "pc", "osx": "pc", "web_player": "pc"}


def read_records(folder: Path = RAW_SPOTIFY) -> list[dict]:
    """Selected fields of every audio play; nothing else is kept in memory."""
    rows = []
    for path in sorted(folder.glob("Streaming_History_Audio_*.json")):
        with open(path, encoding="utf-8") as f:
            for r in json.load(f):
                row = {k: r.get(k) for k in FIELDS}
                row["kind"] = ("podcast" if r.get("spotify_episode_uri") else
                               "audiobook" if r.get("audiobook_uri") else "song")
                rows.append(row)
    return rows


def device(platform: pd.Series) -> pd.Series:
    """'phone' or 'pc' from Spotify's platform string; 'other' if unknown."""
    key = platform.fillna("").str.lower().str.extract(r"^(ios|android|windows|osx|web_player)", expand=False)
    return key.map(DEVICES).fillna("other")


def parse_plays(records: list[dict]) -> pd.DataFrame:
    """Play table: local start and end, analysis day, minutes, device and play flags."""
    df = pd.DataFrame(records, columns=FIELDS + ["kind"])
    end = to_local(pd.to_datetime(df.ts, utc=True))
    start = end - pd.to_timedelta(df.ms_played, unit="ms")
    plays = pd.DataFrame({
        "start": start,
        "end": end,
        "day": analysis_day(start),
        "minutes": df.ms_played / 60_000,
        "device": device(df.platform),
        "kind": df.kind,
        "skipped": df.skipped.fillna(False).astype(bool),
        "reason_start": df.reason_start,
        "reason_end": df.reason_end,
        "shuffle": df.shuffle.fillna(False).astype(bool),
        "offline": df.offline.fillna(False).astype(bool),
    })
    return plays.sort_values("start", kind="stable").reset_index(drop=True)


def main() -> None:
    ensure_dirs()
    plays = parse_plays(read_records())
    plays.to_parquet(PLAYS, index=False)
    print(f"Wrote {len(plays):,} plays ({plays.start.min():%Y-%m-%d} -> {plays.start.max():%Y-%m-%d}) to {PLAYS}")
    print(plays.groupby("device").minutes.agg(plays="size", hours=lambda m: round(m.sum() / 60)).to_string())
    print(plays.kind.value_counts().to_string())


if __name__ == "__main__":
    main()
