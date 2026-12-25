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
