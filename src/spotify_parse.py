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

Daily measures
--------------
  spotify_minutes        minutes listened (songs and podcasts)
  spotify_phone_minutes  of those, on the phone
  spotify_pc_minutes     of those, on the computer, which is where I study
  spotify_songs          songs started
  spotify_skip_rate      share of songs ended with the "next" button; empty on
                         days with fewer than MIN_SONGS_FOR_SKIP_RATE songs

Spotify's own `skipped` flag is not used for the skip rate: it is also set
when I stop playback, go back or pick another song (57% of songs), while
"next" (18%) is the clear case of "I did not want this song now".

Days between the first and last play are covered; a day without plays is a
real zero.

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
DAILY = INTERIM / "spotify_daily.parquet"

MIN_SONGS_FOR_SKIP_RATE = 10  # a rate over a handful of songs is mostly noise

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


def build_daily(plays: pd.DataFrame, min_songs: int = MIN_SONGS_FOR_SKIP_RATE) -> pd.DataFrame:
    """Daily listening minutes by device, songs started and skip rate."""
    minutes = plays.pivot_table(index="day", columns="device", values="minutes", aggfunc="sum", fill_value=0)
    songs = plays[plays.kind == "song"]
    daily = pd.DataFrame({
        "spotify_minutes": plays.groupby("day").minutes.sum(),
        "spotify_phone_minutes": minutes.get("phone"),
        "spotify_pc_minutes": minutes.get("pc"),
        "spotify_songs": songs.groupby("day").size(),
        "spotify_skip_rate": (songs.reason_end == "fwdbtn").groupby(songs.day).mean(),
    })
    days = pd.date_range(plays.day.min(), plays.day.max(), freq="D", name="day")
    daily = daily.reindex(days)
    amounts = ["spotify_minutes", "spotify_phone_minutes", "spotify_pc_minutes", "spotify_songs"]
    daily[amounts] = daily[amounts].fillna(0)
    daily["spotify_songs"] = daily.spotify_songs.astype(int)
    daily.loc[daily.spotify_songs < min_songs, "spotify_skip_rate"] = float("nan")
    return daily


def main() -> None:
    ensure_dirs()
    plays = parse_plays(read_records())
    plays.to_parquet(PLAYS, index=False)
    print(f"Wrote {len(plays):,} plays ({plays.start.min():%Y-%m-%d} -> {plays.start.max():%Y-%m-%d}) to {PLAYS}")
    print(plays.groupby("device").minutes.agg(plays="size", hours=lambda m: round(m.sum() / 60)).to_string())
    print(plays.kind.value_counts().to_string())
    daily = build_daily(plays)
    daily.to_parquet(DAILY)
    listened = daily[daily.spotify_minutes > 0]
    print(f"Wrote {len(daily):,} days to {DAILY}; {len(listened):,} with listening, "
          f"median {listened.spotify_minutes.median():.0f} min/day, "
          f"computer share {daily.spotify_pc_minutes.sum() / daily.spotify_minutes.sum():.0%}")
    rate = daily.spotify_skip_rate.dropna()
    print(f"Skip rate on {len(rate):,} days with >= {MIN_SONGS_FOR_SKIP_RATE} songs: median {rate.median():.0%}")


if __name__ == "__main__":
    main()
