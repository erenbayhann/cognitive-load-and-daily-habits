"""Unit tests for the correlation analysis, on simulated series only."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import block_bootstrap_ci, correlate, correlation_table


def series(n=200, seed=0, strength=0.6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = strength * x + rng.normal(size=n)
    return x, y


def test_interval_contains_the_estimate_and_is_reproducible():
    x, y = series()
    low, high = block_bootstrap_ci(x, y, n_boot=500)
    rho = correlate(pd.DataFrame({"load_index": x, "h": y}), "h", n_boot=500)["rho"]
    assert low < rho < high
    assert (low, high) == block_bootstrap_ci(x, y, n_boot=500)


def test_unrelated_series_interval_covers_zero():
    rng = np.random.default_rng(5)
    low, high = block_bootstrap_ci(rng.normal(size=300), rng.normal(size=300), n_boot=500)
    assert low < 0 < high


def test_block_interval_is_wider_for_slowly_moving_series():
    # Two smooth random walks: neighbouring days are alike, so there is less information
    rng = np.random.default_rng(1)
    x, y = np.cumsum(rng.normal(size=300)), np.cumsum(rng.normal(size=300))
    iid = block_bootstrap_ci(x, y, block=1, n_boot=500)
    blocks = block_bootstrap_ci(x, y, block=14, n_boot=500)
    assert blocks[1] - blocks[0] > iid[1] - iid[0]


def test_only_days_with_both_values_are_used():
    x, y = series(n=50)
    daily = pd.DataFrame({"load_index": x, "h": y})
    daily.loc[:9, "h"] = np.nan
    assert correlate(daily, "h", n_boot=100)["n"] == 40


def test_table_has_one_row_per_habit():
    x, y = series(n=60)
    daily = pd.DataFrame({"load_index": x, "a": y, "b": -y})
    table = correlation_table(daily, {"a": ("H1", "A"), "b": ("H2", "B")}, n_boot=100)
    assert list(table.index) == ["a", "b"]
    assert table.loc["a", "rho"] == pytest.approx(-table.loc["b", "rho"])


def test_benjamini_hochberg_by_hand():
    from src.analysis import bh_qvalues
    p = pd.Series([0.01, 0.04, 0.03, 0.005], index=list("abcd"))
    # sorted: d .005 (x4/1=.02), a .01 (x4/2=.02), c .03 (x4/3=.04), b .04 (x4/4=.04)
    assert bh_qvalues(p).round(4).to_dict() == {"a": 0.02, "b": 0.04, "c": 0.04, "d": 0.02}


def test_table_flags_significance_after_correction():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    daily = pd.DataFrame({"load_index": x, "strong": x + rng.normal(size=300), "noise": rng.normal(size=300)})
    table = correlation_table(daily, {"strong": ("H1", "S"), "noise": ("H2", "N")}, n_boot=100)
    assert table.loc["strong", "significant"] and not table.loc["noise", "significant"]
    assert (table.q >= table.p).all()


def test_residualize_removes_group_means():
    from src.analysis import residualize
    controls = pd.DataFrame({"month": list("aabb"), "weekday": [0, 1, 0, 1]})
    values = pd.Series([1.0, 3.0, 11.0, 13.0])  # month adds 10, weekday 1 adds 2
    assert residualize(values, controls).abs().max() < 1e-9
    assert residualize(values, controls.iloc[:, :0]).tolist() == values.tolist()


def test_month_effect_alone_does_not_count_as_a_link():
    from src.analysis import correlate
    rng = np.random.default_rng(4)
    days = pd.date_range("2026-01-01", periods=240, name="day")
    trend = days.month.to_numpy() * 1.0  # both series rise month by month, unrelated day to day
    daily = pd.DataFrame({"load_index": trend + rng.normal(size=240), "h": trend + rng.normal(size=240),
                          "month": days.month.astype(str), "weekday": days.dayofweek}, index=days)
    raw = correlate(daily, "h", n_boot=200)
    fixed = correlate(daily, "h", controls=["month", "weekday"], n_boot=200)
    assert raw["ci_low"] > 0.3
    assert fixed["ci_low"] < 0 < fixed["ci_high"]


def test_all_specs_stacks_one_table_per_spec():
    from src.analysis import all_specs
    x, y = series(n=70)
    days = pd.date_range("2026-01-01", periods=70, name="day")
    daily = pd.DataFrame({"load_index": x, "a": y, "weekday": days.dayofweek}, index=days)
    out = all_specs(daily, specs={"raw": [], "fe": ["month", "weekday"]},
                    habits={"a": ("H1", "A")}, n_boot=100)
    assert out.spec.tolist() == ["raw", "fe"]


def test_campus_day_flag_and_off_campus_subset():
    from src.analysis import add_controls, coffee_off_campus
    rng = np.random.default_rng(6)
    days = pd.date_range("2026-01-01", periods=120, name="day")
    campus = (np.arange(120) % 3 == 0).astype(int)
    load = rng.normal(size=120)
    daily = pd.DataFrame({"load_index": load, "coffees": (load > 0).astype(int) + campus,
                          "campus_coffees": campus, "weekday": days.dayofweek}, index=days)
    assert add_controls(daily).campus_day.tolist() == campus.tolist()
    off = coffee_off_campus(daily, n_boot=100)
    assert off["n"] == int((campus == 0).sum())
    assert off["rho"] > 0.5


def test_tiktok_detail_uses_only_days_with_watch_history():
    from src.analysis import TIKTOK_PAIRS, tiktok_detail
    rng = np.random.default_rng(8)
    days = pd.date_range("2026-01-01", periods=90, name="day")
    daily = pd.DataFrame({c: rng.normal(size=90) for c in TIKTOK_PAIRS}, index=days)
    daily["load_index"] = rng.normal(size=90)
    daily["weekday"] = days.dayofweek
    daily["campus_coffees"] = 0
    daily["period"] = "classes"
    daily["has_tiktok_videos"] = days >= "2026-02-01"
    out = tiktok_detail(daily, specs={"raw": [], "fe": ["month", "weekday"]}, n_boot=100)
    assert len(out) == 2 * len(TIKTOK_PAIRS)
    assert (out.n == int(daily.has_tiktok_videos.sum())).all()


def test_lag_peaks_where_the_habit_follows_load():
    from src.analysis import lagged
    rng = np.random.default_rng(9)
    days = pd.date_range("2026-01-01", periods=200, name="day")
    load = pd.Series(rng.normal(size=200), index=days)
    habit = load.shift(1) + 0.3 * rng.normal(size=200)  # the habit reacts one day after load
    daily = pd.DataFrame({"load_index": load, "h": habit, "weekday": days.dayofweek})
    out = lagged(daily, "h", lags=range(-2, 3), n_boot=100).set_index("lag")
    assert out.rho.idxmax() == 1
    assert out.loc[1, "rho"] > 0.8 > out.drop(1).rho.abs().max()


def test_block_permutation_p_values():
    from src.analysis import block_permutation_p
    x, y = series(n=200, strength=1.0)
    assert block_permutation_p(x, y, n_perm=300) == pytest.approx(1 / 301)  # nothing as strong
    rng = np.random.default_rng(11)  # unrelated pairs: about 5% should fall below 0.05
    ps = [block_permutation_p(rng.normal(size=150), rng.normal(size=150), n_perm=200, seed=k) for k in range(40)]
    assert np.mean(np.array(ps) < 0.05) <= 0.15


def test_permutation_is_stricter_than_iid_for_slowly_moving_series():
    from src.analysis import block_permutation_p
    from scipy.stats import spearmanr
    rng = np.random.default_rng(12)
    x, y = np.cumsum(rng.normal(size=300)), np.cumsum(rng.normal(size=300))  # unrelated random walks
    assert block_permutation_p(x, y, block=30, n_perm=500) > spearmanr(x, y).pvalue


def test_cliffs_delta_by_hand():
    from src.analysis import cliffs_delta, delta_size
    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [3, 4]) == -1.0
    assert cliffs_delta([1, 3], [2, 2]) == 0.0  # one pair higher, one lower
    assert [delta_size(d) for d in (0.1, 0.2, 0.4, 0.6)] == ["negligible", "small", "medium", "large"]


def test_busy_vs_calm_uses_top_and_bottom_quarter():
    from src.analysis import busy_vs_calm
    days = pd.date_range("2026-01-05", periods=56, name="day")  # 8 full weeks, one month
    load = np.arange(56, dtype=float)
    daily = pd.DataFrame({"load_index": load, "coffees": (load >= 28).astype(int)}, index=days)
    out = busy_vs_calm(daily, habits={"coffees": ("H1", "coffees")}, controls=[]).loc["coffees"]
    assert out.n_busy == out.n_calm == 14
    assert out.busy_mean == 1 and out.calm_mean == 0 and out.cliffs_delta == 1.0


def test_stability_subsets_and_sign_share():
    from src.analysis import same_sign_share, stability
    rng = np.random.default_rng(13)
    days = pd.date_range("2026-01-01", periods=120, name="day")
    load = rng.normal(size=120)
    daily = pd.DataFrame({"load_index": load, "c": load + rng.normal(size=120), "weekday": days.dayofweek,
                          "campus_coffees": 0, "term": np.repeat(["fall_2025", "spring_2026"], 60),
                          "period": np.tile(["classes", "break"], 60)}, index=days)
    stab = stability(daily, habits={"c": ("H1", "C")}, n_boot=100)
    assert set(stab.subset) == {"fall 2025", "spring 2026", "class weeks", "no classes"}
    assert (stab.rho > 0).all()
    overall = pd.DataFrame({"rho": [0.5]}, index=["c"])
    assert same_sign_share(stab, overall).loc["c"] == 1.0
