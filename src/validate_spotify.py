"""Checks for the daily Spotify table, and its agreement with Health headphone time.

Two independent recorders measure overlapping things: Spotify logs what played
on each device, and the phone logs to Apple Health whenever headphones play
audio. If both are right, days with more Spotify on the phone should be days
with more headphone time, while Spotify on the computer should not track the
phone's headphones. This checks both data sources at once, and tells how far
the headphone measure (which misses headphones that do not report to Health)
can be trusted.

Levels as in validate_chatgpt: FAIL stops later steps, WARN needs a decision,
INFO is a number worth knowing. Only daily totals are used.

Usage:
    python -m src.spotify_parse
    python -m src.health_parse
    python -m src.validate_spotify
"""
from __future__ import annotations

import sys

import pandas as pd

from src.health_parse import DAILY as HEALTH_DAILY
from src.load_index import MAIN_END, MAIN_START
from src.spotify_parse import DAILY
from src.validate_chatgpt import Check, report
from src.validate_tiktok import remove_month_weekday_means

# Below this, phone listening and headphone time would disagree too much to
# treat either as a measure of "listening with headphones".
MIN_AGREEMENT_RHO = 0.3


def coverage_checks(daily: pd.DataFrame) -> list[Check]:
    main_days = pd.date_range(MAIN_START, MAIN_END, freq="D")
    window = daily.reindex(main_days)
    missing = int(window.spotify_minutes.isna().sum())
    amounts = daily[["spotify_minutes", "spotify_phone_minutes", "spotify_pc_minutes"]]
    by_device = daily.spotify_phone_minutes + daily.spotify_pc_minutes
    over = int((by_device > daily.spotify_minutes + 1e-6).sum())
    rate = daily.spotify_skip_rate.dropna()
    return [
        Check("FAIL", "main-window days outside Spotify coverage", missing, ok=missing == 0),
        Check("FAIL", "negative minutes", int((amounts < 0).sum().sum()), ok=bool((amounts >= 0).all().all())),
        Check("FAIL", "phone + computer minutes above the total", over, ok=over == 0),
        Check("FAIL", "skip rates outside 0-1", int((~rate.between(0, 1)).sum()), ok=bool(rate.between(0, 1).all())),
        Check("WARN", "main-window days without listening", int((window.spotify_minutes == 0).sum())),
        Check("WARN", "main-window days without a skip rate (too few songs)", int(window.spotify_skip_rate.isna().sum())),
        Check("INFO", "Spotify covers", f"{daily.index.min():%Y-%m-%d} -> {daily.index.max():%Y-%m-%d}"),
    ]


def agreement_checks(daily: pd.DataFrame, health: pd.DataFrame) -> list[Check]:
    both = daily.join(health[["headphone_minutes"]], how="inner").loc[MAIN_START:MAIN_END].dropna(
        subset=["headphone_minutes"])
    hp = both.headphone_minutes
    rho = lambda col, rows=both: rows[col].corr(rows.headphone_minutes, method="spearman")
    phone = rho("spotify_phone_minutes")
    detrended = remove_month_weekday_means(both.spotify_phone_minutes).corr(
        remove_month_weekday_means(hp), method="spearman")
    used = both[hp > 0]
    return [
        Check("INFO", "main-window days with both sources", len(both)),
        Check("FAIL", f"phone listening vs headphone minutes, Spearman (need >= {MIN_AGREEMENT_RHO})",
              round(phone, 3), ok=phone >= MIN_AGREEMENT_RHO),
        Check("INFO", "same, month and weekday removed", round(detrended, 3)),
        Check("INFO", "same, only days with headphone records", round(rho("spotify_phone_minutes", used), 3)),
        Check("INFO", "computer listening vs headphone minutes (expected ~0)", round(rho("spotify_pc_minutes"), 3)),
        Check("INFO", "headphone days with some phone listening", f"{(used.spotify_phone_minutes > 0).mean():.0%}"),
        Check("INFO", "phone listening / headphone minutes, median on headphone days",
              round((used.spotify_phone_minutes / used.headphone_minutes).median(), 2)),
    ]


def main() -> None:
    for path, module in [(DAILY, "src.spotify_parse"), (HEALTH_DAILY, "src.health_parse")]:
        if not path.exists():
            sys.exit(f"{path} not found. Run `python -m {module}` first.")
    daily = pd.read_parquet(DAILY)
    ok = report(coverage_checks(daily) + agreement_checks(daily, pd.read_parquet(HEALTH_DAILY)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
