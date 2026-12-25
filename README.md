# Cognitive Load and Daily Habits

> Do my daily habits move together with how hard I think?
> A personal-data study of my ChatGPT use, coffee, TikTok, steps and music listening.

*DSA210 Introduction to Data Science, Sabancı University. Work in progress.*

## Idea

Instead of asking *"how much did I use ChatGPT?"*, this project asks
*"how demanding was the work I did through ChatGPT that day?"*
I build a daily **cognitive load index** from my own ChatGPT conversations and
compare it with my everyday habits: coffee, TikTok, walking and music.

## Research questions

1. Which habits change together with my daily cognitive load?
2. Do these relationships hold across periods, such as semester vs. break, or year to year?
3. How much do the answers depend on method choices, such as how the index is built or how a "day" is defined?

This is an observational study of one person (n = 1). **No causal claims are made.**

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
