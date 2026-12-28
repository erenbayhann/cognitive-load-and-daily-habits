"""How each habit moves with the daily cognitive load index.

For every habit measure, the Spearman rank correlation with `load_index` over
the days where both exist, with a 95% confidence interval.

Specifications
--------------
Load and several habits drift over the months (ChatGPT use grows, TikTok use
falls) and follow the week. Two series that both drift look related even if
they never move together day to day. Each specification removes a set of fixed
effects from both the load index and the habit before correlating them: every
variable is regressed on dummies for the controls and replaced by its
residual, so only the day-to-day variation within a month and weekday remains.

  raw              no controls
  month + weekday  calendar month and day of the week (the main specification)
  + period         adds the academic period: classes, finals, break, summer
  + campus day     adds whether I was on campus that day

Campus days: on campus I study more and walk past the store, so campus alone
could make load and coffee rise together. The export has no location, so a day
counts as a campus day when I bought a coffee at the campus store. Because that
flag is itself made of coffee, controlling for it is strict for the coffee
result: it can only make the coffee association smaller. As a second check, the
coffee association is also measured on days without any campus coffee.

Timing: lagged cross-correlations compare the load of day t with a habit on
day t + k, for k = -3 ... +3, under the main specification. Both series are
residualized first, then shifted; a lag only uses pairs of days that both
exist. k > 0 asks whether a busy day is followed by a change in the habit
(for example coffee the next day), k < 0 whether the habit changes before a
busy day. If the association is strongest at k = 0, the habit moves on the
same day as the work.

Effect size in plain units: busy and calm days are the top and bottom quarter
of the load index after removing month and weekday means (so each day is busy
or calm compared with days like it). For each habit the mean on busy and calm
days is reported with Cliff's delta, the probability that a random busy day
has a higher value than a random calm day minus the reverse (-1 to +1; |d| <
0.147 negligible, < 0.33 small, < 0.474 medium, otherwise large).

Stability (H4): the main-specification correlation is repeated inside each
term (fall 2025, winter break, spring 2026, summer 2026, fall 2026) and inside
class weeks versus all other days. Month and weekday are controlled within each
subset. An association that keeps its sign in every subset is stable; the
subsets are small, so their intervals are wide and only the overall result is
tested for significance.

TikTok in the detail window: the main window only has logins. On the 182 days
that also have the watch history, logins and videos watched (and their night
shares) are correlated with load side by side, on the same days and under the
same specifications. If both lead to the same conclusion, the login count is a
fair stand-in for TikTok use in the main window.

Confidence intervals: days are not independent (a busy day tends to follow a
busy day), and an ordinary bootstrap would make the intervals too narrow. The
moving-block bootstrap resamples runs of BLOCK_DAYS consecutive days instead,
which keeps that day-to-day dependence inside each block.

Multiple testing: ten habits are tested at once, so some would look
"significant" by chance. The Benjamini-Hochberg procedure turns the p-values
into q-values that control the false discovery rate (the expected share of
false findings among those called significant); a habit counts as an
association when q < ALPHA.

p-values: the usual p-value for Spearman's rho assumes independent days, which
makes it too small here. The block permutation test keeps the habit's own
day-to-day pattern but breaks its link to load: the habit series is cut into
blocks of BLOCK_DAYS days whose order is shuffled N_PERM times, and the p-value
is the share of shuffles with a correlation at least as strong as the real one.
Significance (`q`, `significant`) uses these permutation p-values; the usual
p-value is kept as `p_iid` for comparison.

The habit measures were chosen in the plan (docs/PLAN.md) before testing:
  H1 coffee         coffees, first_coffee_hour
  H2 TikTok         tiktok_logins (main window), tiktok_videos (detail window),
                    tiktok_night_login_share
  H3 body and music steps, headphone_minutes, spotify_phone_minutes,
                    spotify_pc_minutes, spotify_skip_rate

Usage:
    python -m src.build_daily
    python -m src.analysis
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

from src.build_daily import DAILY
from src.paths import PROCESSED, ensure_dirs

CORRELATIONS = PROCESSED / "correlations.csv"
LAGGED = PROCESSED / "lagged_correlations.csv"
BUSY_CALM = PROCESSED / "busy_vs_calm.csv"
STABILITY = PROCESSED / "stability.csv"

LOAD = "load_index"
HABITS = {
    "coffees": ("H1", "coffees"),
    "first_coffee_hour": ("H1", "first coffee time"),
    "tiktok_logins": ("H2", "TikTok logins"),
    "tiktok_videos": ("H2", "TikTok videos (detail window)"),
    "tiktok_night_login_share": ("H2", "TikTok night share"),
    "steps": ("H3", "steps"),
    "headphone_minutes": ("H3", "headphone minutes"),
    "spotify_phone_minutes": ("H3", "Spotify on phone"),
    "spotify_pc_minutes": ("H3", "Spotify on computer"),
    "spotify_skip_rate": ("H3", "Spotify skip rate"),
}
ALPHA = 0.05
BLOCK_DAYS = 7
N_BOOT = 2_000
N_PERM = 2_000
SEED = 210


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def block_bootstrap_ci(x: np.ndarray, y: np.ndarray, block: int = BLOCK_DAYS, n_boot: int = N_BOOT,
                       seed: int = SEED, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of Spearman's rho from a moving-block bootstrap of paired days."""
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    rhos = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:n]
        rhos[b] = _spearman(x[idx], y[idx])
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(rhos, [tail, 100 - tail])
    return float(low), float(high)


MAIN_SPEC = "month + weekday"
SPECS = {
    "raw": [],
    MAIN_SPEC: ["month", "weekday"],
    "+ period": ["month", "weekday", "period"],
    "+ campus day": ["month", "weekday", "period", "campus_day"],
}


def add_controls(daily: pd.DataFrame) -> pd.DataFrame:
    """Columns the specifications can control for."""
    out = daily.assign(month=daily.index.to_period("M").astype(str))
    if "campus_coffees" in out:
        out["campus_day"] = (out.campus_coffees > 0).astype(int)
    return out


def coffee_off_campus(daily: pd.DataFrame, controls: list[str] = SPECS[MAIN_SPEC], **boot) -> dict:
    """Coffee association on days without any campus coffee only (main controls)."""
    days = add_controls(daily)
    return correlate(days[days.campus_day == 0], "coffees", controls=controls, **boot)


def residualize(values: pd.Series, controls: pd.DataFrame) -> pd.Series:
    """Residuals of `values` after least squares on dummies of the control columns (NaN kept)."""
    if controls.shape[1] == 0:
        return values.astype(float)
    ok = values.notna() & controls.notna().all(axis=1)
    X = pd.get_dummies(controls[ok].astype(str), drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
    y = values[ok].astype(float)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
    out = pd.Series(np.nan, index=values.index)
    out[ok] = y.to_numpy() - X.to_numpy() @ beta
    return out


def block_permutation_p(x: np.ndarray, y: np.ndarray, block: int = BLOCK_DAYS, n_perm: int = N_PERM,
                        seed: int = SEED) -> float:
    """Two-sided p-value for Spearman's rho: shuffle the order of `block`-day blocks of y."""
    rx, ry = rankdata(x), rankdata(y)
    observed = abs(np.corrcoef(rx, ry)[0, 1])
    blocks = [ry[i:i + block] for i in range(0, len(ry), block)]
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        shuffled = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        hits += abs(np.corrcoef(rx, shuffled)[0, 1]) >= observed
    return (hits + 1) / (n_perm + 1)


def correlate(daily: pd.DataFrame, habit: str, load: str = LOAD, controls: list[str] = (),
              n_perm: int = N_PERM, **boot) -> dict:
    """Spearman rho, block-bootstrap CI and the usual p-value for one habit, on days with both.

    With controls, both series are first residualized on those fixed effects, fitted on the
    same days.
    """
    pair = daily[[load, habit, *controls]].dropna()
    if controls:
        pair = pd.DataFrame({load: residualize(pair[load], pair[list(controls)]),
                             habit: residualize(pair[habit], pair[list(controls)])})
    x, y = pair[load].to_numpy(), pair[habit].to_numpy()
    rho, p_iid = spearmanr(x, y)
    low, high = block_bootstrap_ci(x, y, **boot)
    p = block_permutation_p(x, y, n_perm=n_perm) if n_perm else float(p_iid)
    return {"rho": float(rho), "ci_low": low, "ci_high": high, "p": float(p), "p_iid": float(p_iid),
            "n": len(pair)}


def bh_qvalues(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (q-values), in the order given."""
    return pd.Series(multipletests(p.to_numpy(), method="fdr_bh")[1], index=p.index)


def correlation_table(daily: pd.DataFrame, habits: dict = HABITS, alpha: float = ALPHA,
                      controls: list[str] = (), **boot) -> pd.DataFrame:
    """One row per habit; BH correction across the habits of this table."""
    rows = []
    for column, (hypothesis, label) in habits.items():
        rows.append({"habit": column, "label": label, "hypothesis": hypothesis,
                     **correlate(daily, column, controls=controls, **boot)})
    table = pd.DataFrame(rows).set_index("habit")
    table["q"] = bh_qvalues(table.p)
    table["significant"] = table.q < alpha
    return table


def all_specs(daily: pd.DataFrame, specs: dict = SPECS, **kwargs) -> pd.DataFrame:
    """Correlation tables for every specification, stacked with a `spec` column."""
    daily = add_controls(daily)
    return pd.concat([correlation_table(daily, controls=controls, **kwargs).assign(spec=name)
                      for name, controls in specs.items()])


LAGS = range(-3, 4)


def lagged(daily: pd.DataFrame, habit: str, lags=LAGS, controls: list[str] = SPECS[MAIN_SPEC],
           load: str = LOAD, **boot) -> pd.DataFrame:
    """Spearman rho between load on day t and the habit on day t + k, for each lag k."""
    days = add_controls(daily)
    load_res = residualize(days[load], days[list(controls)])
    habit_res = residualize(days[habit], days[list(controls)])
    full = pd.date_range(days.index.min(), days.index.max(), freq="D")
    load_res, habit_res = load_res.reindex(full), habit_res.reindex(full)
    rows = []
    for k in lags:
        pair = pd.DataFrame({"load": load_res, "habit": habit_res.shift(-k)}).dropna()
        stats = correlate(pair.rename(columns={"load": load}), "habit", load=load, n_perm=0, **boot)
        rows.append({"habit": habit, "lag": k, **stats})
    return pd.DataFrame(rows)


def lag_table(daily: pd.DataFrame, habits: dict = HABITS, **kwargs) -> pd.DataFrame:
    return pd.concat([lagged(daily, h, **kwargs) for h in habits], ignore_index=True)


def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b) over all pairs of one value from each group."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.sign(a[:, None] - b[None, :]).mean())


def delta_size(d: float) -> str:
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def busy_vs_calm(daily: pd.DataFrame, habits: dict = HABITS, controls: list[str] = SPECS[MAIN_SPEC],
                 load: str = LOAD, share: float = 0.25) -> pd.DataFrame:
    """Habit means on the busiest and calmest `share` of days (load relative to month and weekday)."""
    days = add_controls(daily)
    score = residualize(days[load], days[list(controls)]) if controls else days[load]
    busy, calm = score >= score.quantile(1 - share), score <= score.quantile(share)
    rows = []
    for column, (hypothesis, label) in habits.items():
        a, b = days.loc[busy, column].dropna(), days.loc[calm, column].dropna()
        d = cliffs_delta(a, b)
        rows.append({"habit": column, "label": label, "hypothesis": hypothesis, "busy_mean": a.mean(),
                     "calm_mean": b.mean(), "n_busy": len(a), "n_calm": len(b), "cliffs_delta": d,
                     "size": delta_size(d)})
    return pd.DataFrame(rows).set_index("habit")


TERMS = {"fall_2025": "fall 2025", "winter_2026": "winter break", "spring_2026": "spring 2026",
         "summer_2026": "summer 2026", "fall_2026": "fall 2026"}


def subsets(daily: pd.DataFrame) -> dict[str, pd.Series]:
    """Day masks for the stability check: each term, then class weeks and the rest."""
    masks = {label: daily.term == term for term, label in TERMS.items()}
    masks["class weeks"] = daily.period == "classes"
    masks["no classes"] = daily.period != "classes"
    return masks


def stability(daily: pd.DataFrame, habits: dict = HABITS, controls: list[str] = SPECS[MAIN_SPEC],
              **boot) -> pd.DataFrame:
    """Main-specification rho and 95% CI of each habit inside every subset of days."""
    days = add_controls(daily)
    rows = []
    for subset, mask in subsets(days).items():
        for column, (hypothesis, label) in habits.items():
            part = days[mask]
            if part[column].notna().sum() < 20:  # e.g. TikTok videos before the detail window
                continue
            rows.append({"subset": subset, "habit": column, "label": label, "hypothesis": hypothesis,
                         **correlate(part, column, controls=controls, n_perm=0, **boot)})
    return pd.DataFrame(rows)


def same_sign_share(stab: pd.DataFrame, overall: pd.DataFrame) -> pd.Series:
    """Per habit: share of terms whose rho has the same sign as the overall rho."""
    terms = stab[stab.subset.isin(TERMS.values())]
    sign = np.sign(overall.rho)
    return terms.groupby("habit").apply(lambda g: float((np.sign(g.rho) == sign[g.name]).mean()))


TIKTOK_PAIRS = {
    "tiktok_logins": "logins",
    "tiktok_videos": "videos watched",
    "tiktok_night_login_share": "night share of logins",
    "tiktok_night_video_share": "night share of videos",
}


def tiktok_detail(daily: pd.DataFrame, specs: dict = SPECS, **boot) -> pd.DataFrame:
    """Load vs TikTok logins and videos on the same detail-window days, for each specification."""
    days = add_controls(daily)
    days = days[days.has_tiktok_videos & days.tiktok_night_video_share.notna()]
    rows = []
    for spec, controls in specs.items():
        for column, label in TIKTOK_PAIRS.items():
            rows.append({"spec": spec, "measure": label, **correlate(days, column, controls=controls, **boot)})
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    tables = all_specs(pd.read_parquet(DAILY))
    tables.to_csv(CORRELATIONS)
    print(f"Spearman correlation with {LOAD}, 95% moving-block bootstrap CI "
          f"({BLOCK_DAYS}-day blocks, {N_BOOT:,} resamples); p = block permutation ({N_PERM:,} shuffles), "
          f"p_iid = usual p; Benjamini-Hochberg q within each spec")
    for spec, table in tables.groupby("spec", sort=False):
        shown = table.assign(ci=lambda t: t.apply(lambda r: f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1))
        print(f"\n== {spec} ==")
        print(shown[["hypothesis", "label", "n", "rho", "ci", "p_iid", "p", "q", "significant"]]
              .round({"rho": 2}).to_string(formatters={c: "{:.1e}".format for c in ("p_iid", "p", "q")}))
        print(f"{int(table.significant.sum())} of {len(table)} habits pass q < {ALPHA}")
    off = coffee_off_campus(pd.read_parquet(DAILY))
    print(f"\nCoffee on days without campus coffee ({MAIN_SPEC}): rho {off['rho']:+.2f} "
          f"[{off['ci_low']:+.2f}, {off['ci_high']:+.2f}], p {off['p']:.1e}, n {off['n']}")
    detail = tiktok_detail(pd.read_parquet(DAILY))
    detail["value"] = detail.apply(lambda r: f"{r.rho:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1)
    print(f"\nTikTok on the same {int(detail.n.iloc[0])} detail-window days: rho with load [95% CI]")
    print(detail.pivot(index="spec", columns="measure", values="value").reindex(SPECS)
          [list(TIKTOK_PAIRS.values())].to_string())
    stab = stability(pd.read_parquet(DAILY))
    stab.to_csv(STABILITY, index=False)
    main_table = tables[tables.spec == MAIN_SPEC]
    stab["value"] = stab.apply(lambda r: f"{r.rho:+.2f}{'*' if r.ci_low > 0 or r.ci_high < 0 else ' '}", axis=1)
    print(f"\nStability ({MAIN_SPEC} within each subset); * = 95% CI excludes 0")
    shown = stab.pivot(index="habit", columns="subset", values="value").reindex(list(HABITS))
    shown = shown[[c for c in [*TERMS.values(), "class weeks", "no classes"] if c in shown]]
    shown["same sign in terms"] = same_sign_share(stab, main_table).map("{:.0%}".format)
    print(shown.to_string())

    contrast = busy_vs_calm(pd.read_parquet(DAILY))
    contrast.to_csv(BUSY_CALM)
    print(f"\nBusiest vs calmest quarter of days (load relative to {MAIN_SPEC}): mean and Cliff's delta")
    print(contrast[["label", "n_busy", "n_calm", "busy_mean", "calm_mean", "cliffs_delta", "size"]]
          .round(2).to_string())

    lags = lag_table(pd.read_parquet(DAILY))
    lags.to_csv(LAGGED, index=False)
    lags["value"] = lags.apply(lambda r: f"{r.rho:+.2f}{'*' if r.ci_low > 0 or r.ci_high < 0 else ' '}", axis=1)
    print(f"\nLoad on day t vs habit on day t+k ({MAIN_SPEC}); * = 95% CI excludes 0")
    print(lags.pivot(index="habit", columns="lag", values="value").reindex(list(HABITS)).to_string())
    print(f"Wrote {CORRELATIONS} and {LAGGED}")


if __name__ == "__main__":
    main()
