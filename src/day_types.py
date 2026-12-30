"""Day types: do my habits fall into a few kinds of day, and do those differ in load?

Days are clustered with KMeans on habits only; the load index is not used, so
it can be compared across the types afterwards.

  features   coffees, first-coffee time (no coffee = 24:00), and log1p of steps,
             headphone minutes, TikTok logins, Spotify on phone and on computer;
             each standardized over the main window
  k          the number of types from K_RANGE whose clustering is most stable:
             KMeans is rerun with several random starts and k with the highest
             agreement between runs (adjusted Rand index) is kept; among k within
             STABILITY_TIE of the best, the one with the highest silhouette wins
  names      each type is named from its profile by simple rules (see `name_type`)

Then the load index is compared across the types, after removing month and
weekday means, with a Kruskal-Wallis test. The clusters describe tendencies,
not sharply separated groups (low silhouette), which the output reports.

Usage:
    python -m src.day_types
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.analysis import MAIN_SPEC, SPECS, add_controls, residualize
from src.build_daily import DAILY
from src.paths import PROCESSED, ensure_dirs

DAY_TYPES = PROCESSED / "day_types.csv"

FEATURES = ["coffees", "first_coffee_hour", "steps", "headphone_minutes", "tiktok_logins",
            "spotify_phone_minutes", "spotify_pc_minutes"]
LOGGED = ["steps", "headphone_minutes", "tiktok_logins", "spotify_phone_minutes", "spotify_pc_minutes"]
NO_COFFEE_HOUR = 24.0
K_RANGE = range(2, 7)
N_STARTS = 5
STABILITY_TIE = 0.01
SEED = 210


def habit_matrix(daily: pd.DataFrame) -> pd.DataFrame:
    """Standardized habit features, one row per day."""
    X = daily[FEATURES].copy()
    X["first_coffee_hour"] = X.first_coffee_hour.fillna(NO_COFFEE_HOUR)
    X[LOGGED] = np.log1p(X[LOGGED])
    return pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=FEATURES)


def choose_k(Z: pd.DataFrame, k_range=K_RANGE, n_starts: int = N_STARTS, seed: int = SEED) -> pd.DataFrame:
    """Stability (mean adjusted Rand index between random starts) and silhouette for each k."""
    rows = []
    for k in k_range:
        runs = [KMeans(k, n_init=10, random_state=seed + s).fit_predict(Z) for s in range(n_starts)]
        stability = np.mean([adjusted_rand_score(runs[0], r) for r in runs[1:]])
        rows.append({"k": k, "stability": stability, "silhouette": silhouette_score(Z, runs[0])})
    return pd.DataFrame(rows).set_index("k")


def best_k(selection: pd.DataFrame, tie: float = STABILITY_TIE) -> int:
    """Most stable k; near-ties go to the better-separated clustering."""
    close = selection[selection.stability >= selection.stability.max() - tie]
    return int(close.silhouette.idxmax())


def name_type(profile: pd.Series) -> str:
    """A short name from a type's mean standardized habits."""
    if profile.coffees < -0.5:
        return "no-coffee day"
    if profile.headphone_minutes > 0.5 or profile.spotify_phone_minutes > 0.5:
        return "music on the move"
    if profile.coffees > 0.3 and profile.steps < 0:
        return "coffee at the desk"
    return "mixed day"


def cluster(daily: pd.DataFrame, k: int | None = None, seed: int = SEED) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Day-type labels, the per-type profile and the k-selection table."""
    Z = habit_matrix(daily)
    selection = choose_k(Z)
    k = k or best_k(selection)
    labels = pd.Series(KMeans(k, n_init=20, random_state=seed).fit_predict(Z), index=Z.index)
    profile = Z.groupby(labels).mean()
    names = {c: name_type(profile.loc[c]) for c in profile.index}
    seen: dict[str, int] = {}
    for c, n in names.items():  # keep names unique if two types get the same rule
        seen[n] = seen.get(n, 0) + 1
        names[c] = n if seen[n] == 1 else f"{n} {seen[n]}"
    profile.index = profile.index.map(names)
    return labels.map(names).rename("day_type"), profile, selection


def compare_load(daily: pd.DataFrame, types: pd.Series) -> tuple[pd.DataFrame, float]:
    """Load per day type (raw and relative to month and weekday) and the Kruskal-Wallis p-value."""
    days = add_controls(daily)
    relative = residualize(days.load_index, days[SPECS[MAIN_SPEC]])
    table = pd.DataFrame({"days": types.value_counts(), "load": daily.load_index.groupby(types).mean(),
                          "load_relative": relative.groupby(types).mean(),
                          "coffees": daily.coffees.groupby(types).mean(),
                          "steps": daily.steps.groupby(types).mean(),
                          "headphone_minutes": daily.headphone_minutes.groupby(types).mean()})
    p = kruskal(*[relative[types == t] for t in table.index]).pvalue
    return table.sort_values("load_relative", ascending=False), float(p)


def main() -> None:
    ensure_dirs()
    daily = pd.read_parquet(DAILY)
    types, profile, selection = cluster(daily)
    types.to_frame().to_csv(DAY_TYPES)
    print("Choosing k (stability = agreement between random starts):")
    print(selection.round(3).to_string())
    print(f"\nProfiles of the {len(profile)} day types (standardized habits):")
    print(profile.round(2).to_string())
    table, p = compare_load(daily, types)
    print("\nLoad by day type (load_relative: month and weekday removed):")
    print(table.round(2).to_string())
    print(f"Kruskal-Wallis on relative load: p = {p:.1e}")
    print(f"Wrote {DAY_TYPES}")


if __name__ == "__main__":
    main()
