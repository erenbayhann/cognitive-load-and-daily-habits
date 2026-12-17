"""Unit tests for the load index, on hand-made daily tables only."""
import numpy as np
import pandas as pd
import pytest

from src.load_index import COMPONENTS, VARIANTS, build_index, load_components, pca_weights


def components(values):
    """Daily table where every component equals the given value on each day."""
    days = pd.date_range("2026-01-01", periods=len(values), freq="D", name="day")
    return pd.DataFrame({c: values for c in COMPONENTS}, index=days, dtype=float)


def test_index_is_mean_of_log_z_scores():
    out = build_index(components([0, 10, 100]), "2026-01-01", "2026-01-03")
    logged = np.log1p([0, 10, 100])
    z = (logged - logged.mean()) / logged.std(ddof=1)
    assert out.load_index.tolist() == pytest.approx(z.tolist())
    assert out.load_index.mean() == pytest.approx(0)


def test_zero_day_gets_lowest_index():
    out = build_index(components([5, 0, 50, 20]), "2026-01-01", "2026-01-04")
    assert out.load_index.idxmin() == pd.Timestamp("2026-01-02")


def test_window_limits_days():
    out = build_index(components([1, 2, 3, 4]), "2026-01-02", "2026-01-03")
    assert list(out.index) == list(pd.date_range("2026-01-02", "2026-01-03", name="day"))


def test_empty_window_is_an_error():
    with pytest.raises(ValueError):
        build_index(components([1, 2]), "2027-01-01", "2027-01-05")


def test_missing_difficulty_day_counts_as_zero():
    days = pd.date_range("2026-01-01", periods=2, freq="D", name="day")
    features = pd.DataFrame({c: [3.0, 0.0] for c in COMPONENTS if c != "difficulty_weighted_minutes"}, index=days)
    difficulty = pd.DataFrame({"difficulty_weighted_minutes": [4.0]}, index=days[:1])
    out = load_components(features, difficulty)
    assert out.difficulty_weighted_minutes.tolist() == [4.0, 0.0]


def test_pca_weights_are_positive_when_components_agree():
    z = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 1, 4, 3], "c": [1.0, 3, 2, 4]})
    w = pca_weights(z)
    assert (w > 0).all()
    assert (w ** 2).sum() == pytest.approx(1)


def test_variants_are_standardized_and_rank_like_the_index():
    out = build_index(components([0, 3, 10, 40, 200]), "2026-01-01", "2026-01-05")
    for v in VARIANTS:
        assert out[v].mean() == pytest.approx(0)
        assert out[v].std() == pytest.approx(1)
        assert out[v].corr(out.load_index, method="spearman") == pytest.approx(1)
