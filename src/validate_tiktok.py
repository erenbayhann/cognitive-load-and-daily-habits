"""Checks for the daily TikTok table, and whether login count can stand in for watching.

Over the main window only the login list exists, so the main analysis uses
`tiktok_logins`. That is only fair if days with more logins are also days with
more videos watched. The watch list covers the last six months (the detail
window), so the two can be compared there:

  - rank correlation of logins and videos per day,
  - the same after removing month and weekday means (a shared trend or a
    weekend rhythm alone could make them agree),
  - average videos per day for each quarter of login days.

Levels as in validate_chatgpt: FAIL stops later steps, WARN needs a decision,
INFO is a number worth knowing. Only daily counts are used.

Usage:
    python -m src.tiktok_parse     # build the table first
    python -m src.validate_tiktok
"""
from __future__ import annotations

import sys

import pandas as pd

from src.load_index import MAIN_END, MAIN_START
from src.tiktok_parse import DAILY
from src.validate_chatgpt import Check, report

# Below this, login count would be too weak a stand-in for watching to carry H2.
MIN_PROXY_RHO = 0.3


def remove_month_weekday_means(s: pd.Series) -> pd.Series:
    """Subtract the mean of each calendar month, then of each weekday."""
    month = s.index.to_period("M")
    r = s - s.groupby(month).transform("mean")
    return r - r.groupby(s.index.dayofweek).transform("mean")


def coverage_checks(daily: pd.DataFrame) -> list[Check]:
    main_days = pd.date_range(MAIN_START, MAIN_END, freq="D")
    logins = daily.tiktok_logins.reindex(main_days)
    missing = int(logins.isna().sum())
    shares = daily[["tiktok_night_login_share", "tiktok_night_video_share"]].stack().dropna()
    counts = daily[["tiktok_logins", "tiktok_videos"]].stack().dropna()
    videos = daily.tiktok_videos.dropna()
    return [
        Check("FAIL", "main-window days without login data", missing, ok=missing == 0),
        Check("FAIL", "negative counts", int((counts < 0).sum()), ok=bool((counts >= 0).all())),
        Check("FAIL", "night shares outside 0-1", int(((shares < 0) | (shares > 1)).sum()),
              ok=bool(shares.between(0, 1).all())),
        Check("WARN", "main-window days with zero logins", int((logins == 0).sum())),
        Check("INFO", "watch history covers", f"{videos.index.min():%Y-%m-%d} -> {videos.index.max():%Y-%m-%d} "
                                              f"({len(videos)} days)"),
    ]


def proxy_checks(daily: pd.DataFrame) -> list[Check]:
    window = daily.loc[MAIN_START:MAIN_END]
    both = window[["tiktok_logins", "tiktok_videos"]].dropna()
    nights = window[["tiktok_night_login_share", "tiktok_night_video_share"]].dropna()
    rho = both.tiktok_logins.corr(both.tiktok_videos, method="spearman")
    rho_detrended = remove_month_weekday_means(both.tiktok_logins).corr(
        remove_month_weekday_means(both.tiktok_videos), method="spearman")
    rho_night = nights.tiktok_night_login_share.corr(nights.tiktok_night_video_share, method="spearman")
    quarter = pd.qcut(both.tiktok_logins.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    by_quarter = both.tiktok_videos.groupby(quarter, observed=True).mean().round().astype(int).to_dict()
    return [
        Check("INFO", "detail-window days with both lists", len(both)),
        Check("FAIL", f"logins vs videos, Spearman (need >= {MIN_PROXY_RHO})", round(rho, 3),
              ok=rho >= MIN_PROXY_RHO),
        Check("INFO", "logins vs videos, month and weekday removed", round(rho_detrended, 3)),
        Check("INFO", "night login share vs night video share", round(rho_night, 3)),
        Check("INFO", "mean videos per day by login quarter (fewest -> most)", by_quarter),
    ]


def main() -> None:
    if not DAILY.exists():
        sys.exit(f"{DAILY} not found. Run `python -m src.tiktok_parse` first.")
    daily = pd.read_parquet(DAILY)
    ok = report(coverage_checks(daily) + proxy_checks(daily))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
