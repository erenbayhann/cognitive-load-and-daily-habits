# How hard is my mind working today? Ask my coffee.

*Cognitive Load and Daily Habits · DSA210 Introduction to Data Science, Sabancı University*

Until the middle of 2025, ChatGPT was something I opened now and then: on one
day in six, for a few minutes. Then AI made knowledge easy to reach, and I
threw myself into learning: courses, coding, LeetCode, hard problems, my own
projects and apps. From autumn 2025 ChatGPT was part of almost every day, for
about two hours.

![ChatGPT use by month](figures/adoption.png)

**Did this new rhythm show up in the rest of my day?** My ChatGPT history is a
record of that thinking: how long I worked, how much I wrote, and how hard it
was. I turned 14 months of it into a daily **mental workload** score and lined
it up with my coffee receipts, steps, TikTok and Spotify.

### On my hardest days

- ☕ **I drink 70% more coffee**: 1.7 cups instead of 1.0
- ⏰ **My first coffee comes 79 minutes earlier**: 13:36 instead of 14:54
- 🎧 **I put on music at my computer**: 19 minutes instead of 8

![Hardest vs calmest days](figures/hero.png)

This holds in every semester, in exam weeks and in holidays, on campus and off,
and in **all 192 versions of the analysis**. A model that predicts busy days
from eleven habits relies on exactly these three. TikTok, steps and phone
listening show no reliable link with my workload.

*One person, observed for a year: these habits move together with my workload,
and nothing here claims that one causes the other.*

## How do you measure a mind?

ChatGPT is where my thinking work happens, and every message has a timestamp.
From 70,000 messages, five daily measures are built:

1. **Time**: minutes in working sessions (a pause over 15 minutes ends one)
2. **Messages** I sent, and **characters** I typed (pasted text capped)
3. **Conversations**: how many different problems I worked on
4. **Difficulty**: time weighted by code, debugging, math and coursework,
   detected by simple keyword rules in English and Turkish. No text ever leaves
   my machine.

Each measure is log-transformed and standardized; the **mental workload index**
is their mean, one value per day. A day runs from 05:00 to 04:59, because 05:00
is the quietest hour of my ChatGPT use. Full method:
[docs/methodology.md](docs/methodology.md).

**Does it measure what it should?** It knows my academic calendar without being
told: it climbs in the weeks before finals and drops sharply the week they end
(−1.2 in fall, −0.9 in spring). PCA, time-only and rank versions of the index
agree with it at ρ ≥ 0.97.

![Every day of the main window by workload level](figures/calendar_heatmap.png)

## The data

All of it is my own, from six sources, over 425 days (22 Sep 2025 – 20 Nov 2026):

| Source | What I use |
|---|---|
| ChatGPT | message times, lengths and difficulty → the workload index |
| Starbucks app | coffees, campus or not, time of the first coffee |
| Apple Health | steps, headphone (AirPods) listening time |
| Spotify | listening on computer and phone, skips |
| TikTok | app sessions per day; videos watched (last six months) |
| Academic calendar | classes, finals, breaks, holidays ([data/calendar.csv](data/calendar.csv)) |

Every source has its own parser and checks. One check caught a real trap:
TikTok stores its times in UTC, which would have put my late-night scrolling on
the wrong day. Independent sources confirm each other, too: Spotify on my phone
agrees with headphone time from Health (ρ = 0.79 on days with headphones).
Every column of the daily table is described in the
[data dictionary](docs/data_dictionary.md).

![Which data covers which months](figures/coverage.png)

## What moves with my workload, and what doesn't

| Moves with it | Doesn't |
|---|---|
| ☕ more coffee (ρ = +0.28) | 📱 TikTok |
| ⏰ earlier first coffee (ρ = −0.18) | 🚶 steps |
| 🎧 music on the computer (ρ = +0.18) | 🎧 AirPods time, music on the phone |

Every correlation removes month and weekday effects first, and only these three
survive the correction for testing ten habits at once.

**The TikTok trap.** At first sight I use TikTok less on busy days (ρ = −0.24).
But over the year my ChatGPT use went up while my TikTok use went down, from
about 46 sessions a day in autumn 2025 to about 28 a year later. Within the same month, busy and calm days look
the same (ρ = −0.08). The same holds for videos watched.

**Music changes place, not amount.** On hard days I don't listen to more music
overall; it moves from my phone to my computer.

![Which associations survive the controls](figures/controls.png)

## Is it real?

- **In every semester.** Coffee goes up with workload in all five terms, about
  as much with classes (+0.30) as without (+0.25).
- **Not just being on campus.** On days without any campus coffee, the link is
  still there (+0.22).
- **On the same day.** The association is strongest on the day itself, not the
  day before or after.
- **Whatever the method.** 192 combinations of day boundary, session rule,
  index and controls: positive and significant in every one (ρ from +0.21 to
  +0.35).
- **Honest tests.** Busy days come in runs, so intervals and p-values use
  7-day blocks instead of treating days as independent.

![Coffee across all 192 specifications](figures/spec_curve.png)

Numbers, tables and the rest of the figures: [docs/findings.md](docs/findings.md).

## Can a model spot a busy day?

A day counts as **busy** when its workload is above the median of the previous
four weeks. Models are trained only on earlier days and tested on later ones,
and no feature looks into the future (a unit test checks exactly that).

| What the model knows | AUC on unseen days |
|---|---|
| the calendar | 0.57 |
| + my workload of recent days | 0.67 |
| **+ today's habits** | **0.69** |
| **habits only**, nothing else | **0.61** |

0.5 is guessing. Habits alone tell busy from calm days better than chance.
The habits the model relies on most are **coffee, music on the computer and the
time of the first coffee**: the same three as the statistics, found by a
different method.

![AUC ladder](figures/auc_ladder.png)

**Three kinds of day** appear when days are clustered on habits alone:
*coffee at the desk* is the busiest, *music on the move* is average, and the
*no-coffee day* is the calmest. Coffee-at-the-desk days grew from about a
quarter of my days in autumn 2025 to two thirds in July 2026.

![Day types](figures/day_types.png)

Details: [notebooks/04_ml.ipynb](notebooks/04_ml.ipynb).

## Assumptions, ethics and privacy

- **ChatGPT is the only AI assistant I use**, so its history covers my
  AI-assisted thinking work. Work done without it, such as reading on paper,
  does not show up.
- **I hardly drink coffee anywhere but Starbucks**, so the app history stands in
  for my daily coffee.
- **Only my own data**, from my own accounts. Nothing about other people is
  used: TikTok messages and contacts are never read, device names are replaced
  by labels, and store names, song titles and IP addresses are never stored.
- **Nothing leaves my machine.** All processing is local, with no external
  services, and no raw or daily data is in this repository. Figures show
  summaries; the calendar heatmap shows each day only as one of five levels.

## Limitations

- One person and about one year of observation: results describe me, and show
  what moves together, not what causes what.
- The workload index measures work done with ChatGPT; a hard day of thinking
  away from it looks calm.
- Campus days are inferred from campus coffee. That makes the campus check
  strict for the coffee result, because it can only shrink it.

## Repository

```
src/        one module per step: parsers and checks per source, index, analysis, ML, figures
tests/      124 unit tests on made-up data (no personal data needed)
notebooks/  01_index (index check), 02_eda (exploration), 04_ml (prediction, day types)
figures/    every chart in this README
docs/       findings, methodology, data dictionary, plan
data/       calendar.csv only; personal exports stay on my machine
```

**Reproduce** with your own exports in `data/raw/` (paths in `src/paths.py`):

```bash
pip install -r requirements.txt
python -m src.run_all     # 19 steps, about 4 minutes; stops if any check fails
python -m pytest          # runs without any personal data
```
