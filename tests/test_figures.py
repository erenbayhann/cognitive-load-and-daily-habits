"""Unit tests for the figure helpers, on hand-made daily tables."""
import pandas as pd
import pytest

from src.figures import monthly_use


def test_monthly_use_averages_and_drops_partial_months():
    days = pd.date_range("2026-01-01", "2026-02-05", name="day")
    daily = pd.DataFrame({"active_minutes": 0.0, "user_messages": 0}, index=days)
    daily.loc["2026-01-01":"2026-01-10", ["active_minutes", "user_messages"]] = [31.0, 2]
    out = monthly_use(daily)
    assert list(out.index.astype(str)) == ["2026-01"]  # February has only 5 days
    assert out.loc["2026-01", "share_of_days"] == pytest.approx(10 / 31)
    assert out.loc["2026-01", "minutes_per_day"] == pytest.approx(10)


def test_weekday_profile_mean_and_interval():
    from src.figures import weekday_profile
    days = pd.date_range("2026-01-05", periods=14, name="day")  # two weeks from a Monday
    daily = pd.DataFrame({"weekday": days.dayofweek, "coffees": [1, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0]}, index=days)
    prof = weekday_profile(daily, "coffees")
    assert list(prof.index) == list(range(7))
    assert prof.loc[0, "mean"] == 2  # Mondays: 1 and 3
    assert prof.loc[0, "low"] < 2 < prof.loc[0, "high"]
    assert prof.loc[1, "low"] == prof.loc[1, "high"] == 0  # no spread on Tuesdays


def test_load_levels_are_equal_fifths():
    from src.figures import load_levels
    levels = load_levels(pd.Series(range(100), dtype=float))
    assert levels.value_counts().sort_index().tolist() == [20] * 5
    assert levels.iloc[0] == 0 and levels.iloc[-1] == 4


def test_forest_plot_draws_from_a_correlation_table(tmp_path):
    from src.figures import forest
    table = pd.DataFrame({
        "label": ["a", "b", "c"], "hypothesis": ["H1", "H1", "H2"], "rho": [0.3, -0.1, 0.0],
        "ci_low": [0.2, -0.2, -0.1], "ci_high": [0.4, 0.0, 0.1], "significant": [True, False, False],
    }, index=pd.Index(["x", "y", "z"], name="habit"))
    path = tmp_path / "forest.png"
    forest(table, path=path)
    assert path.stat().st_size > 0


def test_controls_plot_draws_every_spec(tmp_path):
    from src.analysis import SPECS
    from src.figures import controls
    rows = []
    for spec in SPECS:
        rows += [{"habit": h, "spec": spec, "label": h, "hypothesis": "H1", "rho": 0.1, "ci_low": 0.0,
                  "ci_high": 0.2, "significant": spec != "raw"} for h in ("a", "b")]
    path = tmp_path / "controls.png"
    controls(pd.DataFrame(rows).set_index("habit"), path=path)
    assert path.stat().st_size > 0


def test_auc_ladder_draws_every_step(tmp_path):
    from src.figures import MODEL_COLORS, auc_ladder
    from src.ml import LADDER
    rows = [{"features": f, "model": m, "fold": k, "auc": 0.6} for f in LADDER for m in MODEL_COLORS for k in (1, 2)]
    path = tmp_path / "ladder.png"
    auc_ladder(pd.DataFrame(rows), path=path)
    assert path.stat().st_size > 0


def test_day_types_plot_draws_monthly_shares(tmp_path):
    import numpy as np
    from src.figures import TYPE_ORDER, day_types_plot
    days = pd.date_range("2026-01-01", periods=90, name="day")
    rng = np.random.default_rng(0)
    daily = pd.DataFrame({"load_index": rng.normal(size=90), "coffees": 1, "steps": 5000,
                          "headphone_minutes": 10.0, "weekday": days.dayofweek}, index=days)
    types = pd.Series(np.tile(TYPE_ORDER, 30), index=days, name="day_type")
    path = tmp_path / "types.png"
    day_types_plot(daily, types, path=path)
    assert path.stat().st_size > 0


def test_hero_plot_and_clock(tmp_path):
    from src.figures import clock, hero
    assert clock(13.6) == "13:36" and clock(9.0) == "09:00"
    contrast = pd.DataFrame({"busy_mean": [1.7, 13.6, 19.0], "calm_mean": [1.0, 14.9, 8.0]},
                            index=pd.Index(["coffees", "first_coffee_hour", "spotify_pc_minutes"], name="habit"))
    path = tmp_path / "hero.png"
    hero(contrast, path=path)
    assert path.stat().st_size > 0
