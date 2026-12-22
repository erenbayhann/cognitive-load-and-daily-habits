"""One daily table with everything, for the main analysis window.

Each source module writes its own daily table to data/interim. This module
joins them on the analysis day, for every day from MAIN_START to MAIN_END, and
adds a coverage flag per source: `has_<source>` is True when that source
covers the day. A covered day with no activity is a real zero; an uncovered
day is missing (NaN), never zero.

In the main window every source covers every day except the TikTok watch
history, which only starts in May 2026 (the detail window).

Usage (after the source modules):
    python -m src.build_daily
"""
from __future__ import annotations

import sys

import pandas as pd

from src import chatgpt_features, chatgpt_music, difficulty, health_parse, load_index, spotify_parse, \
    starbucks_parse, tiktok_parse
from src.load_index import MAIN_END, MAIN_START
from src.paths import PROCESSED, ensure_dirs

DAILY = PROCESSED / "daily.parquet"

# (flag name, module that writes the table, its output file, column that tells coverage)
SOURCES = [
    ("chatgpt", "src.load_index", load_index.LOAD_INDEX, "load_index"),
    ("chatgpt_features", "src.chatgpt_features", chatgpt_features.DAILY, "user_messages"),
    ("difficulty", "src.difficulty", difficulty.DAILY_DIFFICULTY, None),
    ("music", "src.chatgpt_music", chatgpt_music.DAILY, None),
    ("tiktok_logins", "src.tiktok_parse", tiktok_parse.DAILY, "tiktok_logins"),
    ("tiktok_videos", "src.tiktok_parse", tiktok_parse.DAILY, "tiktok_videos"),
    ("health", "src.health_parse", health_parse.DAILY, "steps"),
    ("starbucks", "src.starbucks_parse", starbucks_parse.DAILY, "coffees"),
    ("spotify", "src.spotify_parse", spotify_parse.DAILY, "spotify_minutes"),
]
FLAGGED = ["chatgpt", "tiktok_logins", "tiktok_videos", "health", "starbucks", "spotify"]


def read_sources() -> dict[str, pd.DataFrame]:
    tables = {}
    for name, module, path, _ in SOURCES:
        if not path.exists():
            sys.exit(f"{path} not found. Run `python -m {module}` first.")
        tables[path] = pd.read_parquet(path)
    return tables


def merge(tables: dict, start=MAIN_START, end=MAIN_END) -> pd.DataFrame:
    """Join all source tables on the day; each column appears once, first source wins."""
    days = pd.date_range(start, end, freq="D", name="day")
    daily = pd.DataFrame(index=days)
    for _, _, path, _ in SOURCES:
        table = tables[path].reindex(days)
        new = table.columns.difference(daily.columns, sort=False)
        daily = daily.join(table[new])

    # ChatGPT-derived tables leave days without ChatGPT out; there the counts are zero.
    chatgpt_counts = [f"{s}_messages" for s in difficulty.SIGNAL_NAMES] + ["chatgpt_music_minutes"]
    daily[chatgpt_counts] = daily[chatgpt_counts].fillna(0)

    for name, _, path, column in SOURCES:
        if name in FLAGGED:
            daily[f"has_{name}"] = tables[path][column].reindex(days).notna()
    return daily


def coverage(daily: pd.DataFrame) -> pd.DataFrame:
    """First and last covered day and number of covered days per source."""
    rows = {}
    for name in FLAGGED:
        covered = daily.index[daily[f"has_{name}"]]
        rows[name] = {
            "first": covered.min().date() if len(covered) else None,
            "last": covered.max().date() if len(covered) else None,
            "days": len(covered),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ensure_dirs()
    daily = merge(read_sources())
    daily.to_parquet(DAILY)
    print(f"Wrote {len(daily):,} days x {daily.shape[1]} columns to {DAILY}")
    print(coverage(daily).to_string())


if __name__ == "__main__":
    main()
