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

Models
------
Feature sets are added one step at a time (the "AUC ladder"):

  calendar                          weekday, period, holiday, days to finals
  + load history                    yesterday's and recent load
  + habits today                    the same day's coffee, steps, TikTok, music
  + habits yesterday                the previous day's habits
  habits only                       today's habits without calendar or history

Each set is fitted with a logistic regression (standardized inputs) and a
random forest. The score is the ROC AUC on each test block: 0.5 is guessing,
1.0 is perfect ranking of busy above calm days. If habits add to the AUC of
calendar + load history, they carry information about the day's load that the
calendar and recent past do not.

Which features matter
---------------------
For the best feature set (calendar + load history + habits today, logistic
regression):

  permutation importance  on each test block, one feature's values are shuffled
                          across days and the drop in AUC is measured (averaged
                          over N_REPEATS shuffles and over folds). Only test
                          days are shuffled, so it measures what the model
                          learned from the past and uses on new days.
  coefficients            the logistic model fitted on all days, on standardized
                          features: the change in log-odds of a busy day for one
                          standard deviation more of the feature.

Usage:
    python -m src.ml
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.build_daily import DAILY, read_calendar
from src.paths import PROCESSED, ensure_dirs

ML_RESULTS = PROCESSED / "ml_results.csv"
ML_IMPORTANCE = PROCESSED / "ml_importance.csv"

LOAD = "load_index"
HABITS = ["coffees", "campus_coffees", "first_coffee_hour", "steps", "headphone_minutes", "tiktok_logins",
          "tiktok_night_login_share", "spotify_phone_minutes", "spotify_pc_minutes", "spotify_skip_rate"]
PERIODS = ["pre_term", "classes", "finals", "break", "summer"]
NO_COFFEE_HOUR = 24.0  # "first coffee at midnight" = no coffee that day
TARGET_WINDOW = 28
MIN_HISTORY = 7
N_FOLDS = 5
MIN_TRAIN_DAYS = 120
SEED = 210
BEST_SET = "+ habits today"
N_REPEATS = 30

LADDER = {
    "calendar": ["calendar"],
    "+ load history": ["calendar", "load history"],
    "+ habits today": ["calendar", "load history", "habits today"],
    "+ habits yesterday": ["calendar", "load history", "habits today", "habits yesterday"],
    "habits only": ["habits today"],
}


def models() -> dict:
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    }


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


def evaluate(groups: dict[str, pd.DataFrame], y: pd.Series, ladder: dict = LADDER, folds=None) -> pd.DataFrame:
    """Test-block AUC of every model on every feature set, one row per fold."""
    folds = folds if folds is not None else time_series_folds(len(y))
    rows = []
    for set_name, parts in ladder.items():
        X = pd.concat([groups[p] for p in parts], axis=1).to_numpy(dtype=float)
        for model_name, model in models().items():
            for k, (train, test) in enumerate(folds, start=1):
                if y.iloc[test].nunique() < 2 or y.iloc[train].nunique() < 2:
                    continue
                model.fit(X[train], y.iloc[train])
                auc = roc_auc_score(y.iloc[test], model.predict_proba(X[test])[:, 1])
                rows.append({"features": set_name, "model": model_name, "fold": k, "auc": auc,
                             "n_features": X.shape[1]})
    return pd.DataFrame(rows)


def permutation_importance(groups: dict[str, pd.DataFrame], y: pd.Series, parts: list[str],
                           n_repeats: int = N_REPEATS, folds=None, seed: int = SEED) -> pd.DataFrame:
    """Mean drop in test-block AUC when one feature is shuffled, logistic regression."""
    X = pd.concat([groups[p] for p in parts], axis=1)
    folds = folds if folds is not None else time_series_folds(len(y))
    rng = np.random.default_rng(seed)
    drops = {c: [] for c in X.columns}
    for train, test in folds:
        if y.iloc[test].nunique() < 2:
            continue
        model = models()["logistic regression"].fit(X.iloc[train].to_numpy(float), y.iloc[train])
        Xt = X.iloc[test].to_numpy(float)
        base = roc_auc_score(y.iloc[test], model.predict_proba(Xt)[:, 1])
        for j, column in enumerate(X.columns):
            for _ in range(n_repeats):
                shuffled = Xt.copy()
                shuffled[:, j] = rng.permutation(shuffled[:, j])
                drops[column].append(base - roc_auc_score(y.iloc[test], model.predict_proba(shuffled)[:, 1]))
    group_of = {c: p for p in parts for c in groups[p].columns}
    return pd.DataFrame({
        "group": [group_of[c] for c in X.columns],
        "importance": [np.mean(drops[c]) for c in X.columns],
        "importance_sd": [np.std(drops[c]) for c in X.columns],
    }, index=X.columns).sort_values("importance", ascending=False)


def coefficients(groups: dict[str, pd.DataFrame], y: pd.Series, parts: list[str]) -> pd.Series:
    """Standardized logistic-regression coefficients fitted on all days (descriptive)."""
    X = pd.concat([groups[p] for p in parts], axis=1)
    model = models()["logistic regression"].fit(X.to_numpy(float), y)
    return pd.Series(model[-1].coef_[0], index=X.columns, name="coefficient")


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of AUC across folds, ladder order kept."""
    out = results.groupby(["features", "model"], sort=False).auc.agg(["mean", "std", "min", "max", "count"])
    return out.rename(columns={"count": "folds"})


def main() -> None:
    ensure_dirs()
    daily = pd.read_parquet(DAILY)
    groups, y = model_data(daily, read_calendar())
    for name, frame in groups.items():
        print(f"{name:17s} {frame.shape[1]:3d} features")
    print(f"Target: {len(y)} days, {y.mean():.0%} busy (load above the median of the previous {TARGET_WINDOW} days)")
    for k, (train, test) in enumerate(time_series_folds(len(y)), start=1):
        print(f"fold {k}: train {y.index[train[0]]:%Y-%m-%d} - {y.index[train[-1]]:%Y-%m-%d} ({len(train)} days), "
              f"test {y.index[test[0]]:%Y-%m-%d} - {y.index[test[-1]]:%Y-%m-%d} ({len(test)} days, "
              f"{y.iloc[test].mean():.0%} busy)")
    results = evaluate(groups, y)
    results.to_csv(ML_RESULTS, index=False)
    print("\nTest-block ROC AUC across folds (0.5 = guessing)")
    print(summarize(results).round(3).to_string())
    pivot = results.pivot_table(index=["model", "fold"], columns="features", values="auc")
    gain = (pivot["+ habits today"] - pivot["+ load history"]).groupby("model")
    print("\nAUC gain from adding today's habits to calendar + load history, per fold:")
    print(gain.agg(lambda g: " ".join(f"{v:+.3f}" for v in g)).to_string())
    importance = permutation_importance(groups, y, LADDER[BEST_SET])
    importance["coefficient"] = coefficients(groups, y, LADDER[BEST_SET])
    importance.to_csv(ML_IMPORTANCE)
    print(f"\nWhat the best model ({BEST_SET}, logistic regression) relies on: AUC drop when shuffled, "
          f"and standardized coefficient")
    print(importance.head(12).round(3).to_string())
    print("Total importance by group:", importance.groupby("group").importance.sum().round(3).to_dict())
    print(f"Wrote {ML_RESULTS} and {ML_IMPORTANCE}")


if __name__ == "__main__":
    main()
