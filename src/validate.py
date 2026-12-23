"""Checks for the merged daily table before any analysis uses it.

  structure   one row per day, no gaps, exactly the main window
  ranges      every measure inside physically possible limits
  coverage    `has_<source>` flags agree with which values are present
  labels      every day has a window, period, term, phone and correct weekday

Levels as in validate_chatgpt: FAIL stops later steps (exit code 1), WARN needs
a decision, INFO is a number worth knowing. Only counts are printed.

Usage:
    python -m src.build_daily
    python -m src.validate
"""
from __future__ import annotations

import sys

import pandas as pd

from src.build_daily import DAILY
from src.load_index import MAIN_END, MAIN_START
from src.validate_chatgpt import Check, report

MINUTES_PER_DAY = 24 * 60

# column -> (lowest, highest) possible value; NaN is allowed where a source is missing
RANGES = {
    "active_minutes": (0, MINUTES_PER_DAY),
    "difficulty_weighted_minutes": (0, 5 * MINUTES_PER_DAY),  # weight is 1 + difficulty (0-4)
    "user_messages": (0, 2_000),
    "conversations_active": (0, 500),
    "mean_difficulty": (0, 4),
    "hard_message_share": (0, 1),
    "chatgpt_music_share": (0, 1),
    "tiktok_logins": (0, 2_000),
    "tiktok_videos": (0, 5_000),
    "tiktok_night_login_share": (0, 1),
    "tiktok_night_video_share": (0, 1),
    "steps": (0, 80_000),
    "headphone_minutes": (0, MINUTES_PER_DAY),
    "headphone_db": (0, 110),  # very quiet days are real: one day had all its records at 20-31 dB
    "coffees": (0, 10),
    "first_coffee_hour": (5, 29),  # an analysis day runs 05:00-04:59
    "spotify_minutes": (0, MINUTES_PER_DAY),
    "spotify_skip_rate": (0, 1),
}
# columns that must never be missing in the main window
COMPLETE = ["load_index", "load_pca", "load_time", "load_rank", "tiktok_logins", "steps",
            "headphone_minutes", "coffees", "campus_coffees", "spotify_minutes"]
LABELS = ["window", "period", "term", "phone"]
# flag -> column that must be present exactly when the flag is True
FLAG_COLUMNS = {"has_tiktok_videos": "tiktok_videos", "has_health": "steps",
                "has_starbucks": "coffees", "has_spotify": "spotify_minutes", "has_chatgpt": "load_index"}


def structure_checks(daily: pd.DataFrame) -> list[Check]:
    expected = pd.date_range(MAIN_START, MAIN_END, freq="D")
    dup = int(daily.index.duplicated().sum())
    missing = len(expected.difference(daily.index))
    extra = len(daily.index.difference(expected))
    return [
        Check("FAIL", "duplicate days", dup, ok=dup == 0),
        Check("FAIL", "main-window days missing", missing, ok=missing == 0),
        Check("FAIL", "days outside the main window", extra, ok=extra == 0),
        Check("INFO", "days x columns", f"{len(daily)} x {daily.shape[1]}"),
    ]


def range_checks(daily: pd.DataFrame) -> list[Check]:
    checks = []
    for column, (low, high) in RANGES.items():
        values = daily[column].dropna()
        bad = int(((values < low) | (values > high)).sum())
        checks.append(Check("FAIL", f"{column} outside {low}-{high}", bad, ok=bad == 0))
    parts = daily.campus_coffees > daily.coffees
    checks.append(Check("FAIL", "campus coffees above all coffees", int(parts.sum()), ok=not parts.any()))
    by_device = daily.spotify_phone_minutes + daily.spotify_pc_minutes > daily.spotify_minutes + 1e-6
    checks.append(Check("FAIL", "Spotify phone + computer above total", int(by_device.sum()), ok=not by_device.any()))
    incomplete = {c: int(daily[c].isna().sum()) for c in COMPLETE if daily[c].isna().any()}
    checks.append(Check("FAIL", "missing values in always-covered columns", incomplete or 0, ok=not incomplete))
    return checks


def coverage_checks(daily: pd.DataFrame) -> list[Check]:
    checks = []
    for flag, column in FLAG_COLUMNS.items():
        mismatch = int((daily[flag] != daily[column].notna()).sum())
        checks.append(Check("FAIL", f"{flag} disagrees with {column}", mismatch, ok=mismatch == 0))
    checks.append(Check("INFO", "days with TikTok watch history", int(daily.has_tiktok_videos.sum())))
    return checks


def label_checks(daily: pd.DataFrame) -> list[Check]:
    unlabeled = {c: int(daily[c].isna().sum()) for c in LABELS if daily[c].isna().any()}
    wrong_weekday = int((daily.weekday != daily.index.dayofweek).sum())
    return [
        Check("FAIL", "days without a label", unlabeled or 0, ok=not unlabeled),
        Check("FAIL", "weekday label wrong", wrong_weekday, ok=wrong_weekday == 0),
        Check("INFO", "days per period", daily.period.value_counts().to_dict()),
    ]


def run(daily: pd.DataFrame) -> bool:
    return report(structure_checks(daily) + range_checks(daily) + coverage_checks(daily) + label_checks(daily))


def main() -> None:
    if not DAILY.exists():
        sys.exit(f"{DAILY} not found. Run `python -m src.build_daily` first.")
    sys.exit(0 if run(pd.read_parquet(DAILY)) else 1)


if __name__ == "__main__":
    main()
