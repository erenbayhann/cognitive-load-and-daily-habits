"""Figures for the README and the presentation, written to figures/.

Each figure is drawn from tables built by the pipeline and shows only monthly
or other aggregated values, never single days of personal data.

  adoption.png   how ChatGPT went from occasional to daily use (2024-2026)

Usage:
    python -m src.figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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


def main() -> None:
    ensure_dirs()
    adoption(pd.read_parquet(CHATGPT_DAILY))
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
