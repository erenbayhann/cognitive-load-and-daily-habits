"""How much of my ChatGPT time has music playing?

Each ChatGPT session (from its first to its last message, plus the tail used
for active minutes) is compared with the Spotify plays: the music minutes of a
session are the part of it covered by at least one play. Plays on the phone
and on the computer are measured separately, since the computer is where I work.

A share on its own says little, so it is compared with a baseline: the share
of the rest of the same days with music playing, over waking hours
(BASELINE_START_HOUR to BASELINE_END_HOUR local, ChatGPT sessions excluded).
If ChatGPT time had clearly less music than the baseline, I would be working
in silence; if the two are similar, ChatGPT time is not special.

Daily outputs:
  chatgpt_music_minutes   minutes of ChatGPT sessions with music playing
  chatgpt_music_share     those minutes / ChatGPT session minutes (empty on days
                          without ChatGPT)

Usage:
    python -m src.chatgpt_features
    python -m src.spotify_parse
    python -m src.chatgpt_music
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.chatgpt_features import SESSIONS, TAIL_MINUTES
from src.load_index import MAIN_END, MAIN_START
from src.paths import INTERIM, TIMEZONE, ensure_dirs
from src.spotify_parse import PLAYS

DAILY = INTERIM / "chatgpt_music_daily.parquet"

BASELINE_START_HOUR = 9   # waking hours used for the baseline: 09:00 ...
BASELINE_END_HOUR = 26    # ... to 02:00 the next night (26 = 24 + 2)


def merge_intervals(starts: pd.Series, ends: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Union of intervals as sorted, non-overlapping (start, end) arrays in ns."""
    s_all = pd.DatetimeIndex(starts).as_unit("ns").asi8
    e_all = pd.DatetimeIndex(ends).as_unit("ns").asi8
    order = np.argsort(s_all, kind="stable")
    s, e = s_all[order], e_all[order]
    merged_s, merged_e = [], []
    for a, b in zip(s, e):
        if merged_e and a <= merged_e[-1]:
            merged_e[-1] = max(merged_e[-1], b)
        else:
            merged_s.append(a)
            merged_e.append(b)
    return np.array(merged_s, dtype="int64"), np.array(merged_e, dtype="int64")


def covered_minutes(merged: tuple[np.ndarray, np.ndarray], start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Minutes of [start, end) covered by the merged intervals."""
    s, e = merged
    lo, hi = start.value, end.value
    i, j = np.searchsorted(e, lo, side="right"), np.searchsorted(s, hi, side="left")
    overlap = np.minimum(e[i:j], hi) - np.maximum(s[i:j], lo)
    return float(overlap[overlap > 0].sum()) / 60e9


def session_music(sessions: pd.DataFrame, plays: pd.DataFrame, tail_minutes: float = TAIL_MINUTES) -> pd.DataFrame:
    """Sessions with their length and music minutes (all devices, and computer only)."""
    plays = plays[plays.minutes > 0]
    every = merge_intervals(plays.start, plays.end)
    pc = merge_intervals(plays[plays.device == "pc"].start, plays[plays.device == "pc"].end)
    out = sessions[["session_id", "day"]].copy()
    out["start"] = sessions.start.dt.tz_convert(TIMEZONE)
    out["end"] = sessions.end.dt.tz_convert(TIMEZONE) + pd.Timedelta(minutes=tail_minutes)
    out["minutes"] = (out.end - out.start).dt.total_seconds() / 60
    out["music_minutes"] = [covered_minutes(every, a, b) for a, b in zip(out.start, out.end)]
    out["music_pc_minutes"] = [covered_minutes(pc, a, b) for a, b in zip(out.start, out.end)]
    return out


def baseline_share(sessions: pd.DataFrame, plays: pd.DataFrame) -> float:
    """Share of waking time outside ChatGPT sessions with music, on the sessions' days."""
    plays = plays[plays.minutes > 0]
    every = merge_intervals(plays.start, plays.end)
    window_total = music_total = 0.0
    for day, group in sessions.groupby("day"):
        a = pd.Timestamp(day).tz_localize(TIMEZONE) + pd.Timedelta(hours=BASELINE_START_HOUR)
        b = pd.Timestamp(day).tz_localize(TIMEZONE) + pd.Timedelta(hours=BASELINE_END_HOUR)
        inside = [(max(s, a), min(e, b)) for s, e in zip(group.start, group.end) if s < b and e > a]
        window_total += (b - a).total_seconds() / 60 - sum((e - s).total_seconds() / 60 for s, e in inside)
        music_total += covered_minutes(every, a, b) - sum(covered_minutes(every, s, e) for s, e in inside)
    return music_total / window_total


def build_daily(music: pd.DataFrame) -> pd.DataFrame:
    daily = music.groupby("day")[["minutes", "music_minutes"]].sum()
    return pd.DataFrame({
        "chatgpt_music_minutes": daily.music_minutes,
        "chatgpt_music_share": daily.music_minutes / daily.minutes,
    })


def main() -> None:
    ensure_dirs()
    sessions = pd.read_parquet(SESSIONS)
    sessions = sessions[(sessions.day >= MAIN_START) & (sessions.day <= MAIN_END)]
    plays = pd.read_parquet(PLAYS)
    music = session_music(sessions, plays)
    daily = build_daily(music)
    daily.to_parquet(DAILY)

    total, with_music = music.minutes.sum(), music.music_minutes.sum()
    print(f"Main window: {len(music):,} ChatGPT sessions, {total / 60:,.0f} h; "
          f"music playing during {with_music / 60:,.0f} h ({with_music / total:.1%})")
    print(f"Sessions with any music: {(music.music_minutes > 0).mean():.0%}; "
          f"computer share of that music: {music.music_pc_minutes.sum() / with_music:.0%}")
    print(f"Daily share: mean {daily.chatgpt_music_share.mean():.1%}, median {daily.chatgpt_music_share.median():.1%}")
    print(f"Baseline, rest of the same days {BASELINE_START_HOUR:02d}:00-{BASELINE_END_HOUR - 24:02d}:00: "
          f"{baseline_share(music, plays):.1%} with music")
    window = plays[plays.day.between(MAIN_START, MAIN_END)]
    pc_share = window.loc[window.device == "pc", "minutes"].sum() / window.minutes.sum()
    print(f"Computer share of all listening in the window: {pc_share:.0%}")
    print(f"Wrote {len(daily):,} days to {DAILY}")


if __name__ == "__main__":
    main()
