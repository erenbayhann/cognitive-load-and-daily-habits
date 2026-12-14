# Cognitive Load and Daily Habits

> Do my daily habits move together with how hard I think?
> A personal-data study of my ChatGPT use, coffee, TikTok, steps and headphone listening.

*DSA210 Introduction to Data Science, Sabancı University. Work in progress.*

## Idea

Instead of asking *"how much did I use ChatGPT?"*, this project asks
*"how demanding was the work I did through ChatGPT that day?"*
I build a daily **cognitive load index** from my own ChatGPT conversations and
compare it with four everyday habits.

## Research questions

1. Which habits change together with my daily cognitive load?
2. Do these relationships hold across periods, such as semester vs. break, or year to year?
3. How much do the answers depend on method choices, such as how the index is built or how a "day" is defined?

This is an observational study of one person (n = 1). **No causal claims are made.**

## Data

All data is my own, exported from the services below.

| Source | What I use | Coverage |
|---|---|---|
| ChatGPT export | Conversation timestamps, message lengths, difficulty signals | Feb 2024 – Dec 2026 |
| TikTok export | Watch history (videos watched per day, night-time share) | May – Nov 2026 |
| Apple Health | Step count, headphone listening time and volume | 2018 – Dec 2026 |
| Starbucks app | Coffee purchases (count, time of day) | Sep 2024 – Nov 2026 |

**Privacy:** raw exports and derived daily tables stay on my machine and are not in this repository.
Only code, figures and summary results are published.

## Cognitive load index

*Coming soon.* The index combines conversation difficulty, estimated active time,
characters typed, number of conversations and conversation length.

## Results

*Coming soon.*

## Repository layout

```
src/        reproducible pipeline (parsing, index, daily table)
notebooks/  exploration and analysis
figures/    charts used in this README and the presentation
docs/       plan, methodology, presentation
```

## Reproduce

```bash
pip install -r requirements.txt
# place your own exports under data/raw/ (see src/paths.py)
```
