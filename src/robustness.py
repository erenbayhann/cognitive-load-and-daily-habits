"""Specification curve: does the coffee finding depend on my method choices?

The headline result (more coffee on days with more cognitive load) rests on
choices that could reasonably have been made differently. This module repeats
the coffee correlation for every combination of:

  day start      when an analysis day begins: 00:00, 04:00, 05:00 (main), 06:00
  session gap    minutes of silence that end a ChatGPT session: 10, 15 (main), 30
  index          load_index (main), load_pca, load_time, load_rank
  controls       raw, month + weekday (main), + period, + campus day

4 x 4 x 3 x 4 = 192 specifications. For each, the ChatGPT pipeline and the
Starbucks days are rebuilt from the parsed tables with that day start and
session gap, the index is rebuilt, and Spearman's rho with a block-bootstrap
95% interval is computed over the main window. The difficulty rules depend on
the text only, so they run once.

Output: data/processed/spec_curve.csv (local) and figures/spec_curve.png.

Usage:
    python -m src.robustness
"""
from __future__ import annotations

from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import chatgpt_features, difficulty, load_index, starbucks_parse
from src.analysis import MAIN_SPEC, SPECS, add_controls, correlate
from src.build_daily import label_days, read_calendar
from src.chatgpt_parse import OUTPUT as MESSAGES
from src.paths import FIGURES, PROCESSED, ensure_dirs
from src.plot_style import BLUE, DPI, GRID, INK, INK_2, LABEL_SIZE, TICK_SIZE, style_axes, title
from src.timeutils import analysis_day

SPEC_CURVE = PROCESSED / "spec_curve.csv"
FIGURE = FIGURES / "spec_curve.png"

DAY_STARTS = [0, 4, 5, 6]
SESSION_GAPS = [10, 15, 30]
INDEXES = ["load_index", "load_pca", "load_time", "load_rank"]
MAIN = {"day_start": 5, "session_gap": 15, "index": "load_index", "controls": MAIN_SPEC}
N_BOOT = 500


def rebuild(messages: pd.DataFrame, signals: pd.DataFrame, events: pd.DataFrame, calendar: pd.DataFrame,
            day_start: int, gap: float) -> pd.DataFrame:
    """Daily load variants, coffee and labels for one day start and session gap."""
    m = messages.assign(day=analysis_day(messages.local_time, day_start))
    sessions = chatgpt_features.sessionize(m, gap)
    features = chatgpt_features.build_daily(m, sessions)
    diff = difficulty.daily_difficulty(m, gap_minutes=gap, signals=signals)
    index = load_index.build_index(load_index.load_components(features, diff))
    coffee = starbucks_parse.build_daily(events, day_start)[["coffees", "campus_coffees"]]
    daily = index[INDEXES].join(coffee)
    return add_controls(label_days(daily, calendar, switch=daily.index.max()))


def curve(messages, signals, events, calendar, n_boot: int = N_BOOT) -> pd.DataFrame:
    rows = []
    for day_start, gap in product(DAY_STARTS, SESSION_GAPS):
        daily = rebuild(messages, signals, events, calendar, day_start, gap)
        for index, (spec, controls) in product(INDEXES, SPECS.items()):
            stats = correlate(daily, "coffees", load=index, controls=controls, n_perm=0, n_boot=n_boot)
            rows.append({"day_start": day_start, "session_gap": gap, "index": index, "controls": spec, **stats})
    out = pd.DataFrame(rows)
    out["main"] = ((out.day_start == MAIN["day_start"]) & (out.session_gap == MAIN["session_gap"])
                   & (out["index"] == MAIN["index"]) & (out.controls == MAIN["controls"]))
    return out


def plot(spec: pd.DataFrame, path=FIGURE) -> None:
    """Top: rho and 95% CI of every specification, sorted. Bottom: which choices each one made."""
    spec = spec.sort_values("rho").reset_index(drop=True)
    x = np.arange(len(spec))
    choices = [("day start", "day_start", [f"{h:02d}:00" for h in DAY_STARTS], DAY_STARTS),
               ("session gap", "session_gap", [f"{g} min" for g in SESSION_GAPS], SESSION_GAPS),
               ("index", "index", ["main", "PCA", "time only", "rank"], INDEXES),
               ("controls", "controls", list(SPECS), list(SPECS))]
    n_rows = sum(len(c[3]) for c in choices)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7.5), dpi=DPI, sharex=True,
                                      gridspec_kw={"height_ratios": [1.3, 1]})
    top.fill_between(x, spec.ci_low, spec.ci_high, color=BLUE, alpha=0.2, linewidth=0)
    top.scatter(x, spec.rho, s=8, color=BLUE, zorder=3)
    main = spec.index[spec.main][0]
    top.scatter([main], [spec.rho[main]], s=60, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=4)
    top.annotate("main analysis", (main, spec.rho[main]), xytext=(0, 14), textcoords="offset points",
                 ha="center", fontsize=TICK_SIZE, color=INK)
    top.axhline(0, color=INK_2, linewidth=0.8)
    top.set_ylabel("Spearman ρ, coffee vs load", fontsize=LABEL_SIZE, color=INK)
    style_axes(top)
    title(top, f"Coffee and cognitive load across all {len(spec)} specifications (sorted by ρ)")

    y, labels, group_y = 0, [], []
    for name, column, names, values in choices:
        group_y.append((y, name))
        for label, value in zip(names, values):
            hit = spec[column] == value
            bottom.scatter(x[hit], np.full(hit.sum(), y), s=4, color=INK, marker="s")
            bottom.scatter(x[~hit], np.full((~hit).sum(), y), s=4, color=GRID, marker="s")
            labels.append((y, label))
            y += 1
        y += 0.6
    bottom.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    bottom.invert_yaxis()
    bottom.tick_params(labelsize=TICK_SIZE - 1, colors=INK_2, length=0)
    for s in bottom.spines.values():
        s.set_visible(False)
    for gy, name in group_y:
        bottom.annotate(name, (0, gy), xycoords=("axes fraction", "data"), xytext=(-70, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=TICK_SIZE,
                        color=INK, fontweight="bold")
    bottom.set_xticks([])
    share_pos = (spec.ci_low > 0).mean()
    fig.text(0.01, 0.01, f"Band: 95% interval (moving-block bootstrap). In {share_pos:.0%} of specifications "
             f"the interval lies above 0. Bottom: dark squares mark the choices of each specification.",
             fontsize=TICK_SIZE, color=INK_2)
    fig.tight_layout(rect=(0.05, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    messages = pd.read_parquet(MESSAGES)
    user = messages[messages.role == "user"]
    signals = difficulty.message_signals(user.text, user.n_code_blocks)
    events = starbucks_parse.read_events()
    spec = curve(messages, signals, events, read_calendar())
    spec.to_csv(SPEC_CURVE, index=False)
    plot(spec)
    print(f"{len(spec)} specifications: rho median {spec.rho.median():+.2f}, "
          f"range {spec.rho.min():+.2f} to {spec.rho.max():+.2f}")
    print(f"Interval above 0 in {(spec.ci_low > 0).mean():.0%}; "
          f"main specification rho {spec.loc[spec.main, 'rho'].iloc[0]:+.2f}")
    print(spec.groupby("controls").rho.agg(["median", "min", "max"]).round(2).to_string())
    print(f"Wrote {SPEC_CURVE} and {FIGURE}")


if __name__ == "__main__":
    main()
