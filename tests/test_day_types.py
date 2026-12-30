"""Unit tests for day-type clustering, on simulated days only."""
import numpy as np
import pandas as pd

from src.day_types import FEATURES, cluster, compare_load, name_type


def simulated_days(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=150, name="day")
    kind = np.tile([0, 1, 2], 50)  # kinds mixed through time, not one per month
    d = pd.DataFrame(index=days)
    d["coffees"] = np.choose(kind, [3, 2, 0]) + rng.normal(0, 0.2, 150)
    d["first_coffee_hour"] = np.where(kind == 2, np.nan, 10 + rng.normal(0, 0.5, 150))
    d["steps"] = np.choose(kind, [4000, 12000, 7000]) + rng.normal(0, 300, 150)
    d["headphone_minutes"] = np.choose(kind, [0, 120, 30]) + rng.uniform(0, 5, 150)
    d["tiktok_logins"] = 30 + rng.normal(0, 2, 150)
    d["spotify_phone_minutes"] = np.choose(kind, [5, 100, 30]) + rng.uniform(0, 5, 150)
    d["spotify_pc_minutes"] = 10 + rng.uniform(0, 5, 150)
    d["load_index"] = np.choose(kind, [1.0, 0.0, -1.0]) + rng.normal(0, 0.3, 150)
    d["weekday"] = days.dayofweek
    return d, kind


def test_three_clear_kinds_are_found_and_named():
    daily, kind = simulated_days()
    from src.day_types import best_k
    types, profile, selection = cluster(daily)
    assert best_k(selection) == 3
    assert set(profile.index) == {"coffee at the desk", "music on the move", "no-coffee day"}
    assert (types[kind == 2] == "no-coffee day").all()


def test_load_comparison_orders_types():
    daily, _ = simulated_days()
    types, _, _ = cluster(daily, k=3)
    table, p = compare_load(daily, types)
    assert table.index[0] == "coffee at the desk" and table.index[-1] == "no-coffee day"
    assert p < 0.001


def test_naming_rules():
    def profile(**values):
        p = pd.Series(0.0, index=FEATURES)
        for k, v in values.items():
            p[k] = v
        return p
    assert name_type(profile(coffees=-1.0)) == "no-coffee day"
    assert name_type(profile(headphone_minutes=1.0)) == "music on the move"
    assert name_type(profile(coffees=0.6, steps=-0.4)) == "coffee at the desk"
    assert name_type(profile()) == "mixed day"
