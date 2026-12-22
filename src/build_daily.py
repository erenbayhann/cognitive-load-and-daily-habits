"""One daily table with everything, for the main analysis window.

Each source module writes its own daily table to data/interim. This module
joins them on the analysis day, for every day from MAIN_START to MAIN_END, and
adds a coverage flag per source: `has_<source>` is True when that source
covers the day. A covered day with no activity is a real zero; an uncovered
day is missing (NaN), never zero.

In the main window every source covers every day except the TikTok watch
history, which only starts in May 2026 (the detail window).

Day labels
----------
  window        "main" before the detail window, "detail" from DETAIL_START
  period        pre_term / classes / finals / break / summer (data/calendar.csv)
  term          e.g. fall_2025, spring_2026, summer_2026
  holiday       official holiday that day (calendar), else empty
  weekday       0 = Monday ... 6 = Sunday; `weekend` for Saturday and Sunday
  phone         "old" / "new": which phone recorded Health that day. The new
                phone took over on the first day it recorded steps; device
                names are never stored, only this switch.

`figures/coverage.png` shows, month by month and for every source, the share
of days with any activity (darker = more days), grey where a source has no
data, with the main and detail windows marked. Only monthly shares are drawn.

Usage (after the source modules):
    python -m src.build_daily
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from src import chatgpt_features, chatgpt_music, difficulty, health_parse, load_index, spotify_parse, \
    starbucks_parse, tiktok_parse
from src.load_index import MAIN_END, MAIN_START
from src.paths import CALENDAR, FIGURES, PROCESSED, ensure_dirs

DAILY = PROCESSED / "daily.parquet"
COVERAGE_FIGURE = FIGURES / "coverage.png"
DETAIL_START = pd.Timestamp("2026-05-23")  # first day of the TikTok watch history
FIGURE_START = pd.Timestamp("2023-01-01")
MIN_COVERED_DAYS = 10  # a month with fewer covered days (a source's first or last days) is drawn grey

# Rows of the coverage chart: label, file, column, test for "active that day"
ACTIVITY = [
    ("ChatGPT", chatgpt_features.DAILY, "user_messages", lambda v: v > 0),
    ("TikTok logins", tiktok_parse.DAILY, "tiktok_logins", lambda v: v > 0),
    ("TikTok watch history", tiktok_parse.DAILY, "tiktok_videos", lambda v: v > 0),
    ("Steps (Health)", health_parse.DAILY, "steps", lambda v: v > 0),
    ("Headphones (Health)", health_parse.DAILY, "headphone_minutes", lambda v: v > 0),
    ("Starbucks coffee", starbucks_parse.DAILY, "coffees", lambda v: v > 0),
    ("Spotify", spotify_parse.DAILY, "spotify_minutes", lambda v: v > 0),
]
# Sequential blue (light -> dark) for the share of active days; grey = no data
SHARE_BINS = [0, 0.01, 0.25, 0.5, 0.75, 1.0001]
SHARE_COLORS = ["#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
NO_DATA = "#efefef"
INK, INK_2 = "#191919", "#666666"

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


def read_calendar(path=CALENDAR) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", parse_dates=["start", "end"])


def phone_switch_day(records: pd.DataFrame) -> pd.Timestamp:
    """First day of steps from the source that recorded the most recent steps."""
    steps = records[records.kind == "steps"]
    current = steps.loc[steps.start.idxmax(), "source"]
    return steps.loc[steps.source == current, "day"].min()


def label_days(daily: pd.DataFrame, calendar: pd.DataFrame, switch: pd.Timestamp) -> pd.DataFrame:
    """Add window, calendar period, term, holiday, weekday and phone labels."""
    out = daily.copy()
    days = out.index
    out["window"] = pd.Series("main", index=days).where(days < DETAIL_START, "detail")
    out["period"] = pd.Series(pd.NA, index=days, dtype="string")
    out["term"] = pd.Series(pd.NA, index=days, dtype="string")
    out["holiday"] = pd.Series(pd.NA, index=days, dtype="string")
    for row in calendar.itertuples():
        inside = (days >= row.start) & (days <= row.end)
        if row.type == "period":
            out.loc[inside, "period"] = row.name
            out.loc[inside, "term"] = row.term
        elif row.type == "holiday":
            out.loc[inside, "holiday"] = row.name
    out["weekday"] = days.dayofweek
    out["weekend"] = days.dayofweek >= 5
    out["phone"] = pd.Series("old", index=days).where(days < switch, "new")
    return out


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


def monthly_activity(start=FIGURE_START, end=None) -> pd.DataFrame:
    """Share of covered days with activity, per source (rows) and month (columns); NaN = no data."""
    rows = {}
    for label, path, column, active in ACTIVITY:
        values = pd.read_parquet(path)[column].dropna()
        values = values.loc[start:end] if end is not None else values.loc[start:]
        by_month = active(values).groupby(values.index.to_period("M"))
        share = by_month.mean()
        rows[label] = share.where(by_month.size() >= MIN_COVERED_DAYS)
    table = pd.DataFrame(rows).T
    months = pd.period_range(start, table.columns.max(), freq="M")
    return table.reindex(columns=months)


def plot_coverage(activity: pd.DataFrame, path=COVERAGE_FIGURE) -> None:
    months = activity.columns
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=150)
    cmap = ListedColormap(SHARE_COLORS)
    cmap.set_bad(NO_DATA)
    mesh = ax.pcolormesh(np.ma.masked_invalid(activity.to_numpy(dtype=float)), cmap=cmap,
                         norm=BoundaryNorm(SHARE_BINS, cmap.N), edgecolors="white", linewidth=1.5)

    def x(day):  # position of a day on the month axis
        p = pd.Period(day, "M")
        return months.get_loc(p) + (day.day - 1) / p.days_in_month

    for start, end, name in [(MAIN_START, MAIN_END, "main window"), (DETAIL_START, MAIN_END, "detail window")]:
        rows = [0, len(activity)] if name == "main window" else [2, 3]
        ax.add_patch(plt.Rectangle((x(start), rows[0]), x(end) - x(start), rows[1] - rows[0],
                                   fill=False, edgecolor=INK, linewidth=1.5 if name == "main window" else 1))
    ax.annotate("main analysis window (425 days)", (x(MAIN_START), 0), xytext=(0, 4),
                textcoords="offset points", va="bottom", fontsize=8, color=INK, annotation_clip=False)

    ax.set_yticks(np.arange(len(activity)) + 0.5, activity.index, fontsize=9, color=INK)
    years = [i for i, m in enumerate(months) if m.month == 1]
    ax.set_xticks(years, [str(months[i].year) for i in years], fontsize=9, color=INK_2)
    ax.set_xlim(0, len(months))
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Which data covers which months: share of days with any activity",
                 loc="left", fontsize=11, color=INK, pad=18)

    bar = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.01, ticks=[0.005, 0.13, 0.375, 0.625, 0.875])
    bar.ax.set_yticklabels(["0%", "1-25%", "25-50%", "50-75%", "75-100%"], fontsize=8, color=INK_2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.text(0.01, 0.01, "Grey: no data from that source (or under 10 days that month). "
             "Small box: detail window, from 23 May 2026, with TikTok watch history.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    switch = phone_switch_day(pd.read_parquet(health_parse.RECORDS))
    daily = label_days(merge(read_sources()), read_calendar(), switch)
    daily.to_parquet(DAILY)
    print(f"Wrote {len(daily):,} days x {daily.shape[1]} columns to {DAILY}")
    print(coverage(daily).to_string())
    print(f"Phone switch: {switch:%Y-%m-%d}")
    print("Days per period:", daily.period.value_counts().to_dict())
    print("Holidays:", int(daily.holiday.notna().sum()), "days; window:", daily.window.value_counts().to_dict())
    plot_coverage(monthly_activity())
    print(f"Wrote {COVERAGE_FIGURE}")


if __name__ == "__main__":
    main()
