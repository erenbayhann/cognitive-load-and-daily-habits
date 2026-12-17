"""The daily cognitive load index.

One number per day that says how much thinking work I did with ChatGPT. It
combines five daily components, each covering a different side of "load":

  active_minutes               how long I worked (sessions, see chatgpt_features)
  user_messages                how many times I asked something
  user_chars_typed             how much I wrote (pastes capped)
  conversations_active         how many different problems I worked on
  difficulty_weighted_minutes  how hard the work was (see difficulty)

All components are heavily right-skewed (a few very long days), so each is
log-transformed with log1p, which keeps zero days at zero. Each is then
standardized to a z-score over the main analysis window, and the index is the
mean of the five z-scores. A value of +1 means a day about one standard
deviation busier than my average day in that window.

Days without any ChatGPT use are real zeros, not missing data, so they stay in
and get the lowest index value.

Usage:
    python -m src.load_index
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.chatgpt_features import DAILY as DAILY_FEATURES
from src.difficulty import DAILY_DIFFICULTY
from src.paths import INTERIM, ensure_dirs

LOAD_INDEX = INTERIM / "load_index.parquet"

# Main analysis window (docs/PLAN.md): regular ChatGPT use starts in autumn 2025,
# and the habit exports end on 2026-11-20.
MAIN_START = pd.Timestamp("2025-09-22")
MAIN_END = pd.Timestamp("2026-11-20")

COMPONENTS = [
    "active_minutes",
    "user_messages",
    "user_chars_typed",
    "conversations_active",
    "difficulty_weighted_minutes",
]


def load_components(features: pd.DataFrame, difficulty: pd.DataFrame) -> pd.DataFrame:
    """The five raw components, one row per day, zeros on days without use."""
    daily = features.join(difficulty[["difficulty_weighted_minutes"]], how="left")
    return daily[COMPONENTS].fillna(0)


def standardize(components: pd.DataFrame) -> pd.DataFrame:
    """log1p, then z-score each column over the rows given."""
    logged = np.log1p(components)
    return (logged - logged.mean()) / logged.std()


def build_index(components: pd.DataFrame, start=MAIN_START, end=MAIN_END) -> pd.DataFrame:
    """Z-scored components and `load_index` (their mean) for days in [start, end]."""
    window = components.loc[start:end]
    if window.empty:
        raise ValueError(f"no days between {start:%Y-%m-%d} and {end:%Y-%m-%d}")
    z = standardize(window).add_prefix("z_")
    z["load_index"] = z.mean(axis=1)
    return window.join(z)


def main() -> None:
    ensure_dirs()
    components = load_components(pd.read_parquet(DAILY_FEATURES), pd.read_parquet(DAILY_DIFFICULTY))
    index = build_index(components)
    index.to_parquet(LOAD_INDEX)

    used = (index.user_messages > 0).sum()
    print(f"Wrote {len(index):,} days ({used:,} with ChatGPT use) to {LOAD_INDEX}")
    print("Correlation between components (Spearman):")
    print(index[COMPONENTS].corr(method="spearman").round(2).to_string())
    print("Correlation of each component with the index (Spearman):")
    print(index[COMPONENTS].corrwith(index.load_index, method="spearman").round(2).to_string())
    print(index.load_index.describe().round(2).to_string())


if __name__ == "__main__":
    main()
