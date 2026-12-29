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


def main() -> None:
    daily = pd.read_parquet(DAILY)
    groups = build_features(daily, read_calendar())
    for name, frame in groups.items():
        print(f"{name:17s} {frame.shape[1]:3d} features, {int(frame.isna().any(axis=1).sum())} days with a gap "
              f"(first days of the window)")


if __name__ == "__main__":
    main()
