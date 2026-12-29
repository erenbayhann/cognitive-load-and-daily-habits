"""Unit tests for the ML features, on hand-made daily tables only."""
import numpy as np
import pandas as pd

from src.ml import HABITS, NO_COFFEE_HOUR, build_features


def daily_table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n, name="day")
    d = pd.DataFrame({h: rng.uniform(0, 10, n) for h in HABITS}, index=days)
    d["load_index"] = rng.normal(size=n)
    d["period"] = "classes"
    d["holiday"] = pd.Series(pd.NA, index=days, dtype="string")
    return d


CALENDAR = pd.DataFrame({"type": ["period"], "name": ["finals"], "start": [pd.Timestamp("2026-02-10")]})


def all_features(daily):
    return pd.concat(build_features(daily, CALENDAR).values(), axis=1)


def test_no_feature_looks_into_the_future():
    daily = daily_table()
    before = all_features(daily)
    changed = daily.copy()
    later = changed.index >= "2026-02-01"
    changed.loc[later, HABITS + ["load_index"]] = 999.0  # rewrite every future value
    after = all_features(changed)
    past = before.index < "2026-02-01"
    pd.testing.assert_frame_equal(before[past], after[past])


def test_today_load_is_never_a_feature():
    daily = daily_table()
    features = all_features(daily)
    varying = features.loc[:, features.std() > 0]  # constant columns have no correlation
    corr = varying.corrwith(daily.load_index).abs()
    assert corr.max() < 0.5  # with random data, any copy of today's load would show up as ~1
    assert not any("load" in c and "yesterday" not in c and "mean" not in c for c in features.columns)


def test_load_history_uses_yesterday():
    daily = daily_table()
    hist = build_features(daily, CALENDAR)["load history"]
    assert hist.load_yesterday.iloc[5] == daily.load_index.iloc[4]
    assert hist.load_mean_7d.iloc[7] == daily.load_index.iloc[0:7].mean()


def test_days_to_finals_and_missing_values():
    daily = daily_table()
    daily.loc[daily.index[3], "first_coffee_hour"] = np.nan
    daily.loc[daily.index[4], "spotify_skip_rate"] = np.nan
    groups = build_features(daily, CALENDAR)
    assert groups["calendar"].loc["2026-02-01", "days_to_finals"] == 9
    today = groups["habits today"]
    assert today.first_coffee_hour_today.iloc[3] == NO_COFFEE_HOUR
    assert today.skip_rate_missing_today.iloc[4] == 1 and today.spotify_skip_rate_today.iloc[4] == 0
