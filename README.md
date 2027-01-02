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

## Data

All data is my own, exported from the services below. Every source is parsed by
its own module in `src/`. Each source is then checked for consistency, and
independent sources are compared against each other.

| Source | What I use | Coverage |
|---|---|---|
| ChatGPT export | Message times, lengths and difficulty signals; estimated active time | Feb 2024 – Dec 2026 |
| TikTok export | Login history (app sessions per day), watch history (videos per day), night-time shares | logins Sep 2025 – Nov 2026, videos May – Nov 2026 |
| Apple Health | Steps; headphone listening time and sound level | 2018 – Dec 2026 |
| Starbucks app | Coffees bought, on or off campus, time of the first coffee | Sep 2024 – Nov 2026 |
| Spotify extended history | Listening time on phone and computer, skip rate | Mar 2023 – Dec 2026 |
| Academic calendar | Terms, finals, breaks and holidays ([data/calendar.csv](data/calendar.csv)) | Sep 2025 – Jan 2027 |

Only the fields needed are read: no message text leaves the machine, and IP
addresses, device names, store names, song titles and contacts are never stored.
The checks, for example, confirm that TikTok times are in UTC, that the daily
count of TikTok logins tracks the number of videos watched, and that Spotify
listening on the phone agrees with Health headphone time.

![Coverage of each data source by month](figures/coverage.png)

### Analysis windows

A **day** runs from 05:00 to 04:59 Istanbul time, the quietest hour of my
ChatGPT use, so a late night of work counts for the day it belongs to.

| Window | Dates | Days | Use |
|---|---|---|---|
| **Main** | 22 Sep 2025 – 20 Nov 2026 | 425 | All analysis. Every source covers every day; TikTok is measured by daily logins |
| **Detail** | 23 May – 20 Nov 2026 | 182 | TikTok watch history is available: checks that logins stand in for watching |

The main window starts when I began using ChatGPT almost every day. Before
that, use was too sparse to measure a daily load.

![ChatGPT use by month](figures/adoption.png)

All sources are merged into one table with one row per day, plus labels for the
academic period (classes, finals, break, summer), the weekday and the phone
that recorded Health data. Each column is described in the
[data dictionary](docs/data_dictionary.md).

**Privacy:** raw exports and derived daily tables stay on my machine and are not in this repository.
Only code, figures and summary results are published. Figures show monthly, weekly or other
aggregated values; the calendar heatmap shows each day only as one of five load levels.

## Cognitive load index

The index combines five daily measures of my ChatGPT work: active minutes,
messages, characters typed, conversations, and minutes weighted by difficulty
(code, debugging, math and course-related signals). Each is log-transformed and
standardized, and the index is their mean. Alternative constructions (PCA,
time only, ranks) agree with it at ρ ≥ 0.97. The full method is in
[docs/methodology.md](docs/methodology.md).

![Every day of the main window by load level](figures/calendar_heatmap.png)

## Results

*Coming soon.*

## Repository layout

```
src/        reproducible pipeline: one parser and check per source, index, daily table, figures
tests/      unit tests on hand-made examples (no personal data)
notebooks/  01_index (index vs. an earlier export), 02_eda (exploration)
figures/    charts used in this README and the presentation
docs/       methodology, data dictionary, plan
data/       calendar.csv only; personal exports stay local (gitignored)
```

## Reproduce

```bash
pip install -r requirements.txt
# place your own exports under data/raw/ (see src/paths.py), then:
python -m src.chatgpt_parse && python -m src.validate_chatgpt
python -m src.chatgpt_features && python -m src.difficulty && python -m src.load_index
python -m src.tiktok_parse && python -m src.validate_tiktok
python -m src.health_parse && python -m src.starbucks_parse
python -m src.spotify_parse && python -m src.validate_spotify && python -m src.chatgpt_music
python -m src.build_daily && python -m src.validate && python -m src.figures
python -m pytest
```
