"""Can my habits help tell a busy day from a calm one? (H5)

Features
--------
Every feature for day t uses only what is known on day t or earlier, never a
later day, so a model could have made the same prediction on that evening:

  calendar         weekday, weekend, academic period, official holiday and days
                   until the next finals. The calendar is published in advance,
                   so looking ahead in it is not a leak.
  load history     the load index yesterday, and its mean over the previous 7
                   and 28 days (all ending yesterday).
  habits today     coffee, first-coffee time, steps, headphone time, TikTok
                   logins and night share, Spotify on phone and computer, skip
                   rate, all from day t.
  habits yesterday the same habits on day t - 1.

Nothing derived from ChatGPT is a feature apart from past load: the load index
is built from ChatGPT, so today's ChatGPT activity would give the answer away.
Missing values have a fixed meaning and are filled with constants (no first
coffee = 24:00, too few songs for a skip rate = 0 with a flag), never with
statistics computed over the whole period.

Target
------
A day is **busy** (1) when its load index is above the median of the previous
TARGET_WINDOW days, and calm (0) otherwise. The threshold uses only the past,
and comparing each day with its own recent weeks removes the long-run rise of
ChatGPT use without looking ahead. Days without enough history are dropped.

Validation
----------
Time-series cross-validation: the days are split in time order into N_FOLDS
consecutive test blocks; every model is trained only on the days before its
test block (an expanding window) and never sees the future. A fold whose test
block holds a single class is skipped, because AUC needs both.

Usage:
    python -m src.ml
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.build_daily import DAILY, read_calendar

LOAD = "load_index"
HABITS = ["coffees", "campus_coffees", "first_coffee_hour", "steps", "headphone_minutes", "tiktok_logins",
          "tiktok_night_login_share", "spotify_phone_minutes", "spotify_pc_minutes", "spotify_skip_rate"]
PERIODS = ["pre_term", "classes", "finals", "break", "summer"]
NO_COFFEE_HOUR = 24.0  # "first coffee at midnight" = no coffee that day
TARGET_WINDOW = 28
MIN_HISTORY = 7
N_FOLDS = 5
MIN_TRAIN_DAYS = 120


def calendar_features(daily: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    days = daily.index
    out = pd.DataFrame(index=days)
    for d in range(7):
        out[f"weekday_{d}"] = (days.dayofweek == d).astype(int)
    out["weekend"] = (days.dayofweek >= 5).astype(int)
    for p in PERIODS:
        out[f"period_{p}"] = (daily.period == p).astype(int)
    out["holiday"] = daily.holiday.notna().astype(int)
    finals = calendar.loc[(calendar.type == "period") & (calendar.name == "finals"), "start"].sort_values()
    nxt = finals.searchsorted(days)  # first finals start on or after each day
    days_to = [(finals.iloc[i] - day).days if i < len(finals) else np.nan for i, day in zip(nxt, days)]
    out["days_to_finals"] = np.clip(days_to, 0, 120)
    return out


def load_history(daily: pd.DataFrame, load: str = LOAD) -> pd.DataFrame:
    past = daily[load].shift(1)  # yesterday and before only
    return pd.DataFrame({
        "load_yesterday": past,
        "load_mean_7d": past.rolling(7, min_periods=1).mean(),
        "load_mean_28d": past.rolling(28, min_periods=1).mean(),
    })


def habit_values(daily: pd.DataFrame) -> pd.DataFrame:
    """Habits of the same day, with missing values replaced by their fixed meaning."""
    h = daily[HABITS].copy()
    h["first_coffee_hour"] = h.first_coffee_hour.fillna(NO_COFFEE_HOUR)
    h["skip_rate_missing"] = h.spotify_skip_rate.isna().astype(int)
    h["spotify_skip_rate"] = h.spotify_skip_rate.fillna(0.0)
    return h


def build_features(daily: pd.DataFrame, calendar: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Feature groups, each one row per day, using only day t and earlier."""
    today = habit_values(daily)
    return {
        "calendar": calendar_features(daily, calendar),
        "load history": load_history(daily),
        "habits today": today.add_suffix("_today"),
        "habits yesterday": today.shift(1).add_suffix("_yesterday"),
    }


def busy_target(daily: pd.DataFrame, load: str = LOAD, window: int = TARGET_WINDOW,
                min_history: int = MIN_HISTORY) -> pd.Series:
    """1 if load is above the median of the previous `window` days, 0 if not, NaN without history."""
    threshold = daily[load].shift(1).rolling(window, min_periods=min_history).median()
    return (daily[load] > threshold).astype(float).where(threshold.notna())


def time_series_folds(n: int, n_folds: int = N_FOLDS, min_train: int = MIN_TRAIN_DAYS) -> list[tuple]:
    """(train, test) index arrays: test blocks in time order after `min_train` days, train = all earlier days."""
    edges = np.linspace(min_train, n, n_folds + 1).astype(int)
    return [(np.arange(0, a), np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def model_data(daily: pd.DataFrame, calendar: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Feature groups and target on the days that have a target and complete features."""
    groups = build_features(daily, calendar)
    y = busy_target(daily)
    keep = y.notna() & pd.concat(groups.values(), axis=1).notna().all(axis=1)
    return {name: frame[keep] for name, frame in groups.items()}, y[keep].astype(int)


def main() -> None:
    daily = pd.read_parquet(DAILY)
    groups, y = model_data(daily, read_calendar())
    for name, frame in groups.items():
        print(f"{name:17s} {frame.shape[1]:3d} features")
    print(f"Target: {len(y)} days, {y.mean():.0%} busy (load above the median of the previous {TARGET_WINDOW} days)")
    for k, (train, test) in enumerate(time_series_folds(len(y)), start=1):
        print(f"fold {k}: train {y.index[train[0]]:%Y-%m-%d} - {y.index[train[-1]]:%Y-%m-%d} ({len(train)} days), "
              f"test {y.index[test[0]]:%Y-%m-%d} - {y.index[test[-1]]:%Y-%m-%d} ({len(test)} days, "
              f"{y.iloc[test].mean():.0%} busy)")


if __name__ == "__main__":
    main()
