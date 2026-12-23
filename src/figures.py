"""Figures for the README and the presentation, written to figures/.

Each figure is drawn from tables built by the pipeline and shows only monthly
or other aggregated values, never single days of personal data.

  adoption.png   how ChatGPT went from occasional to daily use (2024-2026)
  weekday.png    load and habits by day of the week (mean and 95% interval)

Usage:
    python -m src.figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.build_daily import DAILY
from src.chatgpt_features import DAILY as CHATGPT_DAILY
from src.load_index import MAIN_START
from src.paths import FIGURES, ensure_dirs

BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"
MIN_DAYS_IN_MONTH = 10  # leave out the export's partial first and last months


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def monthly_use(daily: pd.DataFrame) -> pd.DataFrame:
    """Per month: average ChatGPT active minutes per day and share of days with use."""
    by_month = daily.groupby(daily.index.to_period("M"))
    out = pd.DataFrame({
        "days": by_month.size(),
        "minutes_per_day": by_month.active_minutes.mean(),
        "share_of_days": by_month.user_messages.apply(lambda m: (m > 0).mean()),
    })
    return out[out.days >= MIN_DAYS_IN_MONTH]


def adoption(daily: pd.DataFrame, path=FIGURES / "adoption.png") -> None:
    months = monthly_use(daily)
    x = months.index.to_timestamp()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.6), dpi=150, sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    top.bar(x, months.minutes_per_day, width=26, align="edge", color=BLUE)
    top.set_ylabel("ChatGPT minutes per day\n(monthly average)", fontsize=9, color=INK)
    bottom.bar(x, months.share_of_days * 100, width=26, align="edge", color=BLUE)
    bottom.set_ylabel("days with use (%)", fontsize=9, color=INK)
    bottom.set_ylim(0, 100)
    for ax in (top, bottom):
        style(ax)
        ax.axvline(MAIN_START, color=INK, linewidth=1, linestyle="--")
    top.annotate("main analysis window starts\n(near-daily use from here on)", (MAIN_START, 1),
                 xycoords=("data", "axes fraction"), xytext=(-6, -2), textcoords="offset points",
                 ha="right", va="top", fontsize=8, color=INK)
    top.set_title("From occasional to daily: my ChatGPT use by month", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKDAY_MEASURES = {
    "load_index": "cognitive load index (z)",
    "coffees": "coffees",
    "steps": "steps",
    "tiktok_logins": "TikTok logins",
    "spotify_minutes": "Spotify minutes",
    "headphone_minutes": "headphone minutes",
}


def weekday_profile(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean and 95% interval (mean +- 1.96 standard errors) per weekday, Monday first."""
    g = daily.groupby("weekday")[column]
    out = pd.DataFrame({"mean": g.mean(), "se": g.std() / g.count() ** 0.5})
    out["low"], out["high"] = out["mean"] - 1.96 * out.se, out["mean"] + 1.96 * out.se
    return out.reindex(range(7))


def weekday(daily: pd.DataFrame, path=FIGURES / "weekday.png") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), dpi=150, sharex=True)
    for ax, (column, label) in zip(axes.flat, WEEKDAY_MEASURES.items()):
        prof = weekday_profile(daily, column)
        ax.axvspan(4.5, 6.5, color="#f2f2f2", linewidth=0)
        ax.errorbar(prof.index, prof["mean"], yerr=[prof["mean"] - prof.low, prof.high - prof["mean"]],
                    fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=0, markersize=6)
        ax.plot(prof.index, prof["mean"], color=BLUE, linewidth=1, alpha=0.5)
        ax.set_title(label, loc="left", fontsize=9, color=INK)
        style(ax)
        ax.set_xticks(range(7), WEEKDAYS)
    fig.suptitle("By day of the week: mean with 95% interval (grey: weekend), 425 days",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    adoption(pd.read_parquet(CHATGPT_DAILY))
    weekday(pd.read_parquet(DAILY))
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
