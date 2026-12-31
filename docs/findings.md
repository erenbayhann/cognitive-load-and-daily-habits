# Findings: how my habits move with cognitive load

*Statistical results (28 Dec 2026) and machine learning (31 Dec 2026).*

All numbers come from `python -m src.analysis`, `python -m src.robustness`,
`python -m src.ml` and `python -m src.day_types`.
They cover the main window, **22 Sep 2025 – 20 Nov 2026 (425 days)**. The load
index and the daily table are described in [methodology.md](methodology.md) and
[data_dictionary.md](data_dictionary.md). This is an observational study of one
person: the results describe what moves together, not what causes what.

## Summary

On days with more cognitive load, compared with other days of the same month
and weekday:

1. **I drink more coffee**: ρ = +0.28 [+0.19, +0.36]. On the busiest quarter of
   days I buy **1.69 coffees, against 0.99 on the calmest quarter (+70%)**.
2. **My first coffee comes earlier**: ρ = −0.18 [−0.27, −0.09], about
   **13:35 against 14:55**.
3. **I listen to more music on my computer**: ρ = +0.18 [+0.06, +0.29],
   **19 against 8 minutes**, while total listening does not change.

These three are the only associations that pass the multiple-testing correction,
and they pass it under every set of controls. The coffee association also holds
in every term and in all 192 specifications of the robustness check. TikTok use,
steps, headphone time and phone listening show no association once the
long-run trends are removed.

| Hypothesis | Result |
|---|---|
| H1 Load ↑ → coffee ↑ | **Supported.** More coffee, and an earlier first coffee |
| H2 Load ↑ → TikTok ↓ | **Not supported.** The raw link comes from opposite long-run trends |
| H3 Steps, headphones, music | **Partly.** More music on the computer; no link for steps, headphones or phone listening |
| H4 Associations hold across periods | **Supported for coffee:** positive in every term, with and without classes |
| H5 Habits help predict busy days | **Supported, modestly.** Habits alone beat guessing (AUC 0.61), and the model relies on the same three habits |

## 1. Associations with load

Spearman rank correlation between the load index and each habit, on days where
both exist. Habits were chosen in the plan before testing.

- **Interval:** 95% moving-block bootstrap (7-day blocks, 2,000 resamples).
  Busy days come in runs, so blocks keep that dependence instead of treating
  days as independent.
- **p:** block permutation test (2,000 shuffles of 7-day blocks).
- **q:** Benjamini-Hochberg correction across the ten habits.

**Main specification (month and weekday fixed effects removed from both series):**

| | Habit | ρ | 95% interval | q |
|---|---|---|---|---|
| H1 | **coffees** | **+0.28** | [+0.19, +0.36] | **0.005** |
| H1 | **first coffee time** | **−0.18** | [−0.27, −0.09] | **0.005** |
| H2 | TikTok logins | −0.08 | [−0.20, +0.04] | 0.21 |
| H2 | TikTok videos (detail window) | −0.03 | [−0.20, +0.12] | 0.86 |
| H2 | TikTok night share | −0.01 | [−0.12, +0.09] | 0.94 |
| H3 | steps | −0.10 | [−0.22, +0.01] | 0.12 |
| H3 | headphone minutes | +0.00 | [−0.11, +0.12] | 0.97 |
| H3 | Spotify on phone | −0.08 | [−0.19, +0.05] | 0.21 |
| H3 | **Spotify on computer** | **+0.18** | [+0.06, +0.29] | **0.005** |
| H3 | Spotify skip rate | +0.08 | [−0.00, +0.18] | 0.21 |

![Forest plot](../figures/forest.png)

## 2. What the controls change

Each set of controls is added to the previous one:

- **month + weekday:** month and weekday fixed effects.
- **+ period:** the academic period (classes, finals, break, summer).
- **+ campus day:** whether I bought a coffee at the campus store that day.
  The export has no location data, so this stands in for being on campus.

| Habit | raw | month + weekday | + period | + campus day |
|---|---|---|---|---|
| **coffees** | **+0.35** | **+0.28** | **+0.28** | **+0.25** |
| **first coffee time** | **−0.18** | **−0.18** | **−0.17** | **−0.17** |
| **Spotify on computer** | −0.02 | **+0.18** | **+0.17** | **+0.17** |
| TikTok logins | **−0.24** | −0.08 | −0.10 | −0.09 |
| Spotify skip rate | **+0.19** | +0.08 | +0.10 | +0.12 |

Bold: q < 0.05.

- **Coffee does not come from being on campus.** On the 277 days without any
  campus coffee the association is still +0.22 [+0.11, +0.34].
- **The raw TikTok link is a trend.** My ChatGPT use grew over the year while
  my TikTok use fell, and those two opposite trends produce the raw −0.24.
  Within a month, busy and calm days show the same TikTok use.
- **Computer music only appears with controls.** The raw correlation is −0.02
  because two opposite trends hide it.

![Controls](../figures/controls.png)

## 3. Size of the differences

Busy and calm days are the top and bottom quarter of the load index relative to
their month and weekday. Cliff's delta (−1 to +1) measures how often a busy day
exceeds a calm one.

| Habit | Busy days | Calm days | Cliff's δ |
|---|---|---|---|
| **coffees per day** | **1.69** | **0.99** | +0.36 (medium) |
| **first coffee** | **13:35** | **14:55** | −0.21 (small) |
| **Spotify on computer (min)** | **19** | **8** | +0.28 (small) |
| TikTok logins | 39 | 40 | −0.04 (negligible) |
| steps | 7,446 | 9,034 | −0.15 (small) |

Steps are lower on busy days, but the correlation does not pass the correction,
so it is not counted as a finding.

## 4. Timing

Lagged correlations compare load on day *t* with a habit on day *t + k*, for
k from −3 to +3. All three associations are **strongest on the same day**:

| Habit | k = −1 | **k = 0** | k = +1 | k = ±2, ±3 |
|---|---|---|---|---|
| coffees | +0.13 | **+0.28** | +0.12 | ≈ 0 |
| first coffee time | −0.14 | **−0.18** | −0.08 | ≈ 0 |
| Spotify on computer | +0.04 | **+0.18** | +0.03 | ≈ 0 |

The small values at ±1 day are expected, because busy days come in runs: load
on one day correlates +0.33 with load on the next. Coffee moves with the work of
the day itself, not with the day before or after.

## 5. Stability across periods (H4)

The main specification is repeated inside each term, and inside class weeks
versus all other days. Each subset is small, so the question is whether the
direction holds, not whether each subset is significant on its own.

| Habit | fall 2025 | winter break | spring 2026 | summer 2026 | fall 2026 | class weeks | no classes |
|---|---|---|---|---|---|---|---|
| **coffees** | +0.07 | +0.21 | **+0.48** | +0.19 | **+0.42** | **+0.30** | **+0.25** |
| **first coffee time** | −0.07 | −0.46 | −0.19 | −0.14 | −0.26 | −0.12 | −0.23 |
| Spotify on computer | +0.26 | +0.34 | +0.09 | +0.10 | −0.05 | +0.11 | +0.26 |

- **Coffee is positive in all five terms**, and about as strong with classes
  (+0.30) as without (+0.25). It is weakest in fall 2025, when daily ChatGPT use
  was still building up.
- **The first coffee is earlier on busy days in all five terms.**
- **Computer music is positive in four of five terms.**

![Stability](../figures/stability.png)

## 6. Robustness: the specification curve

The coffee result rests on choices that could have been made differently. The
specification curve repeats it for every combination of these choices, rebuilding
the pipeline each time:

| Choice | Options (main in bold) |
|---|---|
| day start | 00:00, 04:00, **05:00**, 06:00 |
| session gap | 10, **15**, 30 min |
| index | **mean of z-scores**, PCA, time only, rank |
| controls | raw, **month + weekday**, + period, + campus day |

That gives 192 specifications. **In all 192 the association is positive, and
its 95% interval lies above zero.** ρ ranges from +0.21 to +0.35 (median
+0.28). The main analysis sits in the middle of that range, so it was not a
lucky choice.

![Specification curve](../figures/spec_curve.png)

## 7. TikTok in the detail window

Before May 2026 the TikTok export has only logins. On the 181 days that also
have the watch history, logins and videos watched lead to the same conclusion:
after controls, neither is related to load (logins −0.05 to −0.06, videos −0.03 to +0.01).

One exploratory pattern stands out. On busy days, a smaller share of the videos
I watch are watched late at night: −0.15 to −0.17, with the interval excluding
0 under every set of controls. It rests on one six-month window and is outside
the corrected family of tests, so it is reported as a lead, not a finding.

## 8. Does the index measure mental work?

Two checks on the index itself:

- **It follows the school year.** After removing the long-run trend, load is
  highest in the weeks before finals and lowest in the winter break. It drops
  sharply in the week after finals: −1.2 in fall, −0.9 in spring (see
  `notebooks/02_eda.ipynb` and the calendar heatmap).
- **It does not depend on how it is built.** PCA, time-only and rank versions
  agree with it at ρ ≥ 0.97.

## 9. Predicting busy days (H5)

Can a model tell a busy day from a calm one from what I did that day? Details
and tables: [notebooks/04_ml.ipynb](../notebooks/04_ml.ipynb).

- **Target:** busy = load above the median of the previous 28 days (past only;
  52% of 418 days).
- **Features:** calendar, yesterday's and recent load, and the day's habits,
  all known by that evening. Today's ChatGPT activity is never used. A unit test
  checks that rewriting every future value changes no past feature.
- **Validation:** five consecutive test blocks; every model is trained only on
  earlier days.

| Features | Logistic regression | Random forest |
|---|---|---|
| calendar | 0.57 | 0.55 |
| + load history | 0.67 | 0.68 |
| **+ habits today** | **0.69** | 0.67 |
| + habits yesterday | 0.66 | 0.65 |
| **habits only** | **0.61** | **0.61** |

ROC AUC on later, unseen days (0.5 = guessing).

- **Habits alone carry information:** AUC 0.61, above guessing in every test
  block.
- **Recent load is the strongest predictor**, because busy days come in runs.
  Today's habits add a little on top of it.
- **The model finds the same three habits.** Shuffling them on the test days
  costs the most AUC among the eleven habits: coffee (0.041, second only to
  yesterday's load), music on the computer (0.012) and the time of the first
  coffee (0.007). These are the same three, with the same directions, as the
  correlations, found by a different method.

![AUC ladder](../figures/auc_ladder.png)

**Day types.** Clustering the days on habits alone (KMeans; k = 3 is the most
stable choice) gives three kinds of day:

| Day type | Days | Coffees | Steps | Headphones (min) | Load (month and weekday removed) |
|---|---|---|---|---|---|
| **coffee at the desk** | 177 | 1.95 | 7,276 | 2 | **+0.16** |
| music on the move | 118 | 1.77 | 9,577 | 91 | +0.03 |
| **no-coffee day** | 130 | 0.24 | 7,514 | 30 | **−0.25** |

Load differs clearly between the types (Kruskal-Wallis p = 6 × 10⁻⁵). The
share of coffee-at-the-desk days grows over the year: about a quarter of days in
autumn 2025, and up to two thirds by summer 2026. The clusters describe
tendencies rather than sharply separated groups (silhouette ≈ 0.19).

![Day types](../figures/day_types.png)

## Limitations

- **One person, one year, observational.** Coffee and load move together, but
  this does not show that either causes the other.
- **The index covers work done with ChatGPT only.** Studying without it does not
  show up.
- **Campus days are inferred from campus coffee.** That makes the campus control
  strict for the coffee result: it can only make the association smaller.
