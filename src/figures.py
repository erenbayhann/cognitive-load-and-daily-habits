"""Figures for the README and the presentation, written to figures/.

Each figure is drawn from tables built by the pipeline and shows aggregated
values. The one exception is the calendar heatmap, which shows each day only
as one of five load levels (quintiles of the index), never a raw value.

  adoption.png          how ChatGPT went from occasional to daily use (2024-2026)
  weekday.png           load and habits by day of the week (mean and 95% interval)
  calendar_heatmap.png  every day of the main window as a load level, finals outlined
  forest.png            each habit's correlation with load (main specification), 95% interval
  controls.png          how each correlation changes from raw to every added control
  stability.png         the main associations inside each term and in class weeks vs the rest
  auc_ladder.png        how well busy days can be predicted as feature groups are added
  day_types.png         share of each day type per month, and the load of each type
  hero.png              the headline: hardest vs calmest days in coffee, first coffee and desk music

Usage:
    python -m src.figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import BUSY_CALM, CORRELATIONS, MAIN_SPEC, SPECS, STABILITY, TERMS
from src.build_daily import DAILY, read_calendar
from src.day_types import DAY_TYPES, compare_load
from src.ml import LADDER, ML_RESULTS
from src.chatgpt_features import DAILY as CHATGPT_DAILY
from src.load_index import MAIN_START
from src.paths import FIGURES, ensure_dirs
from src.plot_style import BAND, BLUE, DPI, GRID, INK, INK_2, LABEL_SIZE, ORANGE, SEQUENTIAL, SERIES, TICK_SIZE, \
    bare_axes, style_axes, title
MIN_DAYS_IN_MONTH = 10  # leave out the export's partial first and last months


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
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.6), dpi=DPI, sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    top.bar(x, months.minutes_per_day, width=26, align="edge", color=BLUE)
    top.set_ylabel("ChatGPT minutes per day\n(monthly average)", fontsize=LABEL_SIZE, color=INK)
    bottom.bar(x, months.share_of_days * 100, width=26, align="edge", color=BLUE)
    bottom.set_ylabel("days with use (%)", fontsize=LABEL_SIZE, color=INK)
    bottom.set_ylim(0, 100)
    for ax in (top, bottom):
        style_axes(ax)
        ax.axvline(MAIN_START, color=INK, linewidth=1, linestyle="--")
    top.annotate("main analysis window starts\n(near-daily use from here on)", (MAIN_START, 1),
                 xycoords=("data", "axes fraction"), xytext=(-6, -2), textcoords="offset points",
                 ha="right", va="top", fontsize=TICK_SIZE, color=INK)
    title(top, "From occasional to daily: my ChatGPT use by month")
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
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), dpi=DPI, sharex=True)
    for ax, (column, label) in zip(axes.flat, WEEKDAY_MEASURES.items()):
        prof = weekday_profile(daily, column)
        ax.axvspan(4.5, 6.5, color=BAND, linewidth=0)
        ax.errorbar(prof.index, prof["mean"], yerr=[prof["mean"] - prof.low, prof.high - prof["mean"]],
                    fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=0, markersize=6)
        ax.plot(prof.index, prof["mean"], color=BLUE, linewidth=1, alpha=0.5)
        title(ax, label, size=LABEL_SIZE)
        style_axes(ax)
        ax.set_xticks(range(7), WEEKDAYS)
    fig.suptitle("By day of the week: mean with 95% interval (grey: weekend), 425 days",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


LEVEL_COLORS = SEQUENTIAL
LEVEL_NAMES = ["calmest 20%", "", "middle", "", "busiest 20%"]


def load_levels(load: pd.Series) -> pd.Series:
    """Quintile of the load index, 0 (calmest fifth of days) to 4 (busiest fifth)."""
    return pd.qcut(load.rank(method="first"), 5, labels=False).astype(int)


def calendar_heatmap(daily: pd.DataFrame, calendar: pd.DataFrame, path=FIGURES / "calendar_heatmap.png") -> None:
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    levels = load_levels(daily.load_index)
    first_monday = daily.index.min() - pd.Timedelta(days=daily.index.min().dayofweek)
    week = ((daily.index - first_monday).days // 7).to_numpy()
    grid = np.full((7, week.max() + 1), np.nan)
    grid[daily.index.dayofweek, week] = levels.to_numpy()

    fig, ax = plt.subplots(figsize=(13, 3.4), dpi=DPI)
    ax.pcolormesh(np.ma.masked_invalid(grid), cmap=ListedColormap(LEVEL_COLORS), vmin=-0.5, vmax=4.5,
                  edgecolors="white", linewidth=1.2)
    for row in calendar[(calendar.type == "period") & (calendar.name == "finals")].itertuples():
        start, end = max(row.start, daily.index.min()), min(row.end, daily.index.max())
        if start > end:
            continue
        for day in pd.date_range(start, end):
            w = (day - first_monday).days // 7
            ax.add_patch(Rectangle((w, day.dayofweek), 1, 1, fill=False, edgecolor=INK, linewidth=1))
    months = pd.date_range(daily.index.min(), daily.index.max(), freq="MS")
    ax.set_xticks([(m - first_monday).days / 7 for m in months], [m.strftime("%b\n%Y") if m.month == 1 or i == 0
                                                                   else m.strftime("%b") for i, m in enumerate(months)])
    ax.set_yticks(np.arange(7) + 0.5, ["Mon", "", "Wed", "", "Fri", "", "Sun"])
    ax.invert_yaxis()
    ax.set_aspect("equal")
    bare_axes(ax)
    handles = [Patch(color=c, label=n or " ") for c, n in zip(LEVEL_COLORS, LEVEL_NAMES)]
    handles.append(Patch(facecolor="white", edgecolor=INK, label="finals"))
    ax.legend(handles=handles, ncol=6, fontsize=TICK_SIZE, frameon=False, loc="upper left",
              bbox_to_anchor=(0, -0.28), handlelength=1.2, columnspacing=1)
    title(ax, "Every day of the main window by cognitive load level (fifths of all days)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


HYPOTHESIS_NAMES = {"H1": "H1  coffee", "H2": "H2  TikTok", "H3": "H3  steps and music"}


def forest(table: pd.DataFrame, path=FIGURES / "forest.png", subtitle: str = "raw") -> None:
    """One row per habit: rho as a dot, 95% interval as a line; filled = significant after BH."""
    rows, labels, y = [], [], 0.0
    for hyp, group in table.groupby("hypothesis", sort=True):
        labels.append((y, HYPOTHESIS_NAMES.get(hyp, hyp), True))
        y += 1
        for habit in group.itertuples():
            rows.append((y, habit))
            labels.append((y, habit.label, False))
            y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * y + 1.2), dpi=DPI)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    for yi, h in rows:
        color = BLUE if h.significant else INK_2
        ax.plot([h.ci_low, h.ci_high], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([h.rho], [yi], s=46, zorder=3, color=color if h.significant else "white",
                   edgecolors=color, linewidths=1.5)
        ax.annotate(f"{h.rho:+.2f}", (max(h.ci_high, 0), yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=TICK_SIZE, color=INK)
    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    for tick, (_, _, header) in zip(ax.get_yticklabels(), labels):
        tick.set_fontweight("bold" if header else "normal")
        tick.set_color(INK)
    ax.invert_yaxis()
    style_axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.5, 0.6)
    ax.set_xlabel("Spearman correlation with the daily load index", fontsize=LABEL_SIZE, color=INK)
    title(ax, f"How each habit moves with cognitive load ({subtitle})")
    fig.text(0.01, 0.01, "Line: 95% interval, moving-block bootstrap (7-day blocks). "
             "Filled: significant after Benjamini-Hochberg correction (q < 0.05).", fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


SPEC_COLORS = dict(zip(SPECS, [INK_2, *SERIES[:3]]))  # raw is the grey baseline


def controls(tables: pd.DataFrame, path=FIGURES / "controls.png") -> None:
    """Each habit's rho and 95% interval under every specification, dodged on one row per habit."""
    specs = list(SPECS)
    habits = tables[tables.spec == specs[0]]
    order = habits.sort_values(["hypothesis"], kind="stable").index
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(order) + 1.6), dpi=DPI)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    step = 0.17
    for k, spec in enumerate(specs):
        t = tables[tables.spec == spec].reindex(order)
        y = np.arange(len(order)) + (k - (len(specs) - 1) / 2) * step
        color = SPEC_COLORS[spec]
        ax.hlines(y, t.ci_low, t.ci_high, color=color, linewidth=1.6)
        filled = t.significant.astype(bool).to_numpy()
        ax.scatter(t.rho[filled], y[filled], s=26, color=color, zorder=3, label=spec)
        ax.scatter(t.rho[~filled], y[~filled], s=26, color="white", edgecolors=color, linewidths=1.3, zorder=3)
    ax.set_yticks(np.arange(len(order)), habits.loc[order, "label"])
    for i in range(1, len(order)):
        ax.axhline(i - 0.5, color=GRID, linewidth=0.6)
    ax.invert_yaxis()
    style_axes(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Spearman correlation with the daily load index", fontsize=LABEL_SIZE, color=INK)
    ax.legend(frameon=False, fontsize=TICK_SIZE, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.07))
    title(ax, "Which associations survive the controls")
    fig.text(0.01, 0.01, "Each control is added to the previous ones. Filled: significant after "
             "Benjamini-Hochberg correction within that specification (q < 0.05).", fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)
    plt.close(fig)


STABILITY_HABITS = ["coffees", "first_coffee_hour", "spotify_pc_minutes", "tiktok_logins"]


def stability_plot(stab: pd.DataFrame, overall: pd.DataFrame, path=FIGURES / "stability.png") -> None:
    """Small multiples: rho with 95% CI per subset, dashed line at the whole-window rho."""
    order = [*TERMS.values(), "class weeks", "no classes"]
    x = {name: i + (0.6 if i >= len(TERMS) else 0) for i, name in enumerate(order)}  # gap before the class split
    fig, axes = plt.subplots(1, len(STABILITY_HABITS), figsize=(13, 3.9), dpi=DPI, sharey=True)
    for ax, habit in zip(axes, STABILITY_HABITS):
        part = stab[stab.habit == habit].set_index("subset").reindex(order).dropna(subset=["rho"])
        xs = [x[n] for n in part.index]
        clear = ((part.ci_low > 0) | (part.ci_high < 0)).to_numpy()
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.axhline(overall.loc[habit, "rho"], color=BLUE, linewidth=1, linestyle="--")
        ax.vlines(xs, part.ci_low, part.ci_high, color=BLUE, linewidth=1.8)
        ax.scatter(np.array(xs)[clear], part.rho[clear], s=34, color=BLUE, zorder=3)
        ax.scatter(np.array(xs)[~clear], part.rho[~clear], s=34, color="white", edgecolors=BLUE,
                   linewidths=1.4, zorder=3)
        ax.set_xticks(list(x.values()), order, rotation=45, ha="right")
        style_axes(ax)
        title(ax, overall.loc[habit, "label"], size=LABEL_SIZE)
    axes[0].set_ylabel("Spearman correlation with load", fontsize=LABEL_SIZE, color=INK)
    fig.suptitle("Do the associations hold in every term? (month and weekday controlled within each)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Dashed: whole main window. Line: 95% interval. Filled: interval excludes 0.",
             fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


MODEL_COLORS = {"logistic regression": BLUE, "random forest": ORANGE}


def auc_ladder(results: pd.DataFrame, path=FIGURES / "auc_ladder.png") -> None:
    """Test-block AUC per feature set: one dot per fold, mean as a bar mark, for each model."""
    steps = list(LADDER)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=DPI)
    ax.axhline(0.5, color=INK_2, linewidth=0.8, linestyle="--")
    ax.annotate("guessing", (len(steps) - 0.5, 0.5), xytext=(0, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=TICK_SIZE, color=INK_2)
    ax.axvspan(len(steps) - 1.5, len(steps) - 0.5, color=BAND, linewidth=0)
    for k, (model, color) in enumerate(MODEL_COLORS.items()):
        part = results[results.model == model]
        offset = (k - 0.5) * 0.26
        for i, step in enumerate(steps):
            aucs = part[part.features == step].auc
            ax.scatter(np.full(len(aucs), i + offset), aucs, s=14, color=color, alpha=0.45, linewidths=0)
            mean = aucs.mean()
            ax.plot([i + offset - 0.1, i + offset + 0.1], [mean, mean], color=color, linewidth=3,
                    solid_capstyle="round", label=model if i == 0 else None)
            ax.annotate(f"{mean:.2f}", (i + offset, mean), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=TICK_SIZE, color=INK)
    ax.set_xticks(range(len(steps)), steps)
    ax.set_xlim(-0.5, len(steps) - 0.5)
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel("ROC AUC on later, unseen days", fontsize=LABEL_SIZE, color=INK)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=TICK_SIZE, loc="upper left")
    title(ax, "Predicting busy days: each step adds a feature group")
    fig.text(0.01, 0.01, "Dots: the five time-ordered test blocks. Bar: their mean. "
             "Grey column: habits alone, without calendar or load history.", fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


TYPE_ORDER = ["coffee at the desk", "music on the move", "no-coffee day"]


def day_types_plot(daily: pd.DataFrame, types: pd.Series, path=FIGURES / "day_types.png") -> None:
    """Left: monthly share of days per type (stacked). Right: mean load of each type."""
    order = [t for t in TYPE_ORDER if t in set(types)] + sorted(set(types) - set(TYPE_ORDER))
    colors = dict(zip(order, SERIES))
    share = pd.crosstab(types.index.to_period("M"), types, normalize="index").reindex(columns=order, fill_value=0)
    table, p = compare_load(daily, types)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=DPI, gridspec_kw={"width_ratios": [3, 1.1]})
    x = np.arange(len(share))
    bottom = np.zeros(len(share))
    for t in order:
        left.bar(x, share[t] * 100, bottom=bottom * 100, width=0.82, color=colors[t], label=t,
                 edgecolor="white", linewidth=1.5)
        bottom += share[t].to_numpy()
    left.set_xticks(x, [m.strftime("%b\n%Y") if m.month == 1 or i == 0 else m.strftime("%b")
                        for i, m in enumerate(share.index.to_timestamp())])
    left.set_ylim(0, 100)
    left.set_ylabel("share of days in the month (%)", fontsize=LABEL_SIZE, color=INK)
    style_axes(left)
    left.legend(frameon=False, fontsize=TICK_SIZE, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.14))
    title(left, "Three kinds of day, found from my habits alone")

    rows = table.reindex(order)
    y = np.arange(len(rows))
    right.barh(y, rows.load_relative, color=[colors[t] for t in order], height=0.6)
    right.axvline(0, color=INK_2, linewidth=0.8)
    for yi, v in zip(y, rows.load_relative):
        right.annotate(f"{v:+.2f}", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                       ha="left" if v >= 0 else "right", va="center", fontsize=TICK_SIZE, color=INK)
    right.set_yticks(y, order)
    span = rows.load_relative.abs().max()
    right.set_xlim(min(rows.load_relative.min(), 0) - 0.35 * span, max(rows.load_relative.max(), 0) + 0.35 * span)
    right.invert_yaxis()
    style_axes(right, grid="x")
    right.set_xlabel("mean load, month and weekday removed", fontsize=LABEL_SIZE, color=INK)
    title(right, f"Load by day type (p = {p:.0e})", size=LABEL_SIZE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def clock(hour: float) -> str:
    h, m = divmod(round(hour * 60), 60)
    return f"{h:02d}:{m:02d}"


def hero(contrast: pd.DataFrame, path=FIGURES / "hero.png") -> None:
    """Three panels: calmest vs hardest quarter of days (load relative to month and weekday)."""
    busy, calm = BLUE, "#b8b8b8"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=DPI, gridspec_kw={"width_ratios": [1, 1.3, 1]})

    def bars(ax, row, fmt, label):
        values = [contrast.loc[row, "calm_mean"], contrast.loc[row, "busy_mean"]]
        ax.bar([0, 1], values, color=[calm, busy], width=0.62)
        for x, v in zip([0, 1], values):
            ax.annotate(fmt(v), (x, v), xytext=(0, 5), textcoords="offset points", ha="center",
                        fontsize=15, fontweight="bold", color=INK)
        ax.set_xticks([0, 1], ["calmest days", "hardest days"], fontsize=LABEL_SIZE)
        ax.set_ylim(0, max(values) * 1.3)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.set_title(label, loc="left", fontsize=11, color=INK)

    bars(axes[0], "coffees", lambda v: f"{v:.1f}", "coffees a day")
    bars(axes[2], "spotify_pc_minutes", lambda v: f"{v:.0f} min", "music on my computer")

    ax = axes[1]
    calm_h, busy_h = contrast.loc["first_coffee_hour", "calm_mean"], contrast.loc["first_coffee_hour", "busy_mean"]
    ax.hlines(0.5, 11.5, 16, color=GRID, linewidth=2)
    ax.annotate("", xy=(busy_h, 0.5), xytext=(calm_h, 0.5),
                arrowprops=dict(arrowstyle="->", color=INK_2, linewidth=1.5, shrinkA=10, shrinkB=10))
    for h, color, label in [(calm_h, calm, "calmest days"), (busy_h, busy, "hardest days")]:
        ax.scatter([h], [0.5], s=260, color=color, zorder=3)
        ax.annotate(clock(h), (h, 0.5), xytext=(0, 16), textcoords="offset points", ha="center",
                    fontsize=15, fontweight="bold", color=INK)
        ax.annotate(label, (h, 0.5), xytext=(0, -24), textcoords="offset points", ha="center",
                    fontsize=LABEL_SIZE, color=INK)
    minutes = round((calm_h - busy_h) * 60)
    ax.annotate(f"{minutes} min earlier", ((calm_h + busy_h) / 2, 0.5), xytext=(0, 48), textcoords="offset points",
                ha="center", fontsize=LABEL_SIZE, color=INK_2)
    ax.set_xlim(11.5, 16)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("first coffee of the day", loc="left", fontsize=11, color=INK)

    fig.text(0.01, 0.01, "Hardest and calmest quarter of 425 days, each compared with days of the same month "
             "and weekday.", fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    daily = pd.read_parquet(DAILY)
    adoption(pd.read_parquet(CHATGPT_DAILY))
    weekday(daily)
    calendar_heatmap(daily, read_calendar())
    if CORRELATIONS.exists():
        tables = pd.read_csv(CORRELATIONS, index_col="habit")
        forest(tables[tables.spec == MAIN_SPEC], subtitle="month and weekday controlled")
        controls(tables)
        if STABILITY.exists():
            stability_plot(pd.read_csv(STABILITY), tables[tables.spec == MAIN_SPEC])
    else:
        print("Skipped forest.png and controls.png: run `python -m src.analysis` first")
    if DAY_TYPES.exists():
        types = pd.read_csv(DAY_TYPES, index_col=0, parse_dates=True).day_type
        day_types_plot(daily.loc[types.index], types)
    else:
        print("Skipped day_types.png: run `python -m src.day_types` first")
    if BUSY_CALM.exists():
        hero(pd.read_csv(BUSY_CALM, index_col="habit"))
    if ML_RESULTS.exists():
        auc_ladder(pd.read_csv(ML_RESULTS))
    else:
        print("Skipped auc_ladder.png: run `python -m src.ml` first")
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
