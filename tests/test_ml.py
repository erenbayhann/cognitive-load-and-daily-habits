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


def test_busy_target_compares_with_the_past_only():
    from src.ml import busy_target
    days = pd.date_range("2026-01-01", periods=10, name="day")
    daily = pd.DataFrame({"load_index": [1, 2, 3, 4, 5, 6, 7, 0, 9, 9]}, index=days, dtype=float)
    y = busy_target(daily, window=7, min_history=7)
    assert y.iloc[:7].isna().all()  # not enough history yet
    assert y.iloc[7] == 0  # 0 is below the median of days 1-7 (4)
    assert y.iloc[8] == 1
    future = daily.copy()
    future.loc[days[9], "load_index"] = -100.0  # a later day must not move an earlier label
    assert busy_target(future, window=7, min_history=7).iloc[8] == 1


def test_folds_train_only_on_the_past():
    from src.ml import time_series_folds
    folds = time_series_folds(300, n_folds=4, min_train=100)
    assert len(folds) == 4
    tests = np.concatenate([t for _, t in folds])
    assert list(tests) == list(range(100, 300))  # every later day tested exactly once, in order
    for train, test in folds:
        assert train.max() < test.min()


def test_ladder_scores_an_informative_feature_above_guessing():
    from src.ml import evaluate, time_series_folds
    rng = np.random.default_rng(3)
    n = 200
    y = pd.Series(rng.integers(0, 2, n))
    groups = {"noise": pd.DataFrame({"a": rng.normal(size=n)}),
              "signal": pd.DataFrame({"b": y + rng.normal(scale=0.5, size=n)})}
    ladder = {"noise": ["noise"], "signal": ["noise", "signal"]}
    res = evaluate(groups, y, ladder=ladder, folds=time_series_folds(n, n_folds=3, min_train=80))
    mean = res.groupby("features").auc.mean()
    assert mean["signal"] > 0.8 and 0.3 < mean["noise"] < 0.7


def test_folds_with_one_class_are_skipped():
    from src.ml import evaluate
    y = pd.Series([0, 1] * 30 + [1] * 20)
    groups = {"x": pd.DataFrame({"a": np.arange(80, dtype=float)})}
    res = evaluate(groups, y, ladder={"x": ["x"]}, folds=[(np.arange(0, 60), np.arange(60, 80))])
    assert res.empty


def test_importance_ranks_the_informative_feature_first():
    from src.ml import coefficients, permutation_importance, time_series_folds
    rng = np.random.default_rng(4)
    n = 200
    y = pd.Series(rng.integers(0, 2, n))
    groups = {"g": pd.DataFrame({"signal": y + rng.normal(scale=0.7, size=n), "noise": rng.normal(size=n)})}
    imp = permutation_importance(groups, y, ["g"], n_repeats=10, folds=time_series_folds(n, n_folds=2, min_train=100))
    assert imp.index[0] == "signal" and imp.loc["signal", "importance"] > 0.1
    assert abs(imp.loc["noise", "importance"]) < 0.05
    coef = coefficients(groups, y, ["g"])
    assert coef["signal"] > 0 and abs(coef["noise"]) < coef["signal"]
