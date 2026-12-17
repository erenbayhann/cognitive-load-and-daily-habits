# Methodology: the daily cognitive load index

This document explains how one number per day, the **cognitive load index**, is
built from my ChatGPT export. Every step is code in `src/` and can be re-run
from the raw export; no step uses a model, an API or manual labelling.

```
conversations-*.json ─► chatgpt_parse ─► chatgpt_features ─┐
                                        difficulty ────────┴─► load_index
```

## 1. Messages

`src/chatgpt_parse.py` reads every conversation in the export (2,488
conversations, 69,903 messages).

- A conversation is a tree: editing a message or regenerating a reply creates a
  branch. **All branches are kept**, because an edited question was still typed
  and thought about. Each message is flagged with whether it is on the final path.
- Assistant "thinking" messages (reasoning traces) are flagged and never counted
  as my work.
- Timestamps are converted to Istanbul local time.

## 2. The analysis day

A day runs from **05:00 to 04:59** the next morning (`src/timeutils.py`), not
from midnight. 05:00 is the quietest hour in my ChatGPT activity, so a late
night of work stays on the day it belongs to instead of being split in two.

## 3. Daily components

| Component | What it measures | How |
|---|---|---|
| `active_minutes` | how long I worked | messages are grouped into **sessions**: a gap of more than 15 minutes starts a new one; a session lasts from its first to its last message plus 1 minute for reading the reply. Sessions span conversations, since I often work in several chats at once. |
| `user_messages` | how often I asked | count of my messages |
| `user_chars_typed` | how much I wrote | characters of my messages, **each capped at 2,000** so a pasted document cannot dominate a day |
| `conversations_active` | how many separate problems | conversations with at least one of my messages that day |
| `difficulty_weighted_minutes` | how hard the work was | each session's minutes × (1 + mean difficulty of my messages in it) |

Thresholds come from the data, not from guesses:

- **15-minute gap:** 85% of gaps between my consecutive messages are shorter, and
  the gap distribution flattens after that.
- **2,000-character cap:** about the 96th percentile of my message length; half
  of my messages are under 50 characters, but a few pastes reach 100,000+.

### Difficulty

`src/difficulty.py` checks each of my messages for four signals using
keyword and pattern rules in English and Turkish:

| Signal | Examples of what triggers it |
|---|---|
| code | a code block, or three or more code-like lines |
| debug | *error, traceback, not working, hata, çalışmıyor* |
| math | LaTeX, ∫ ∑ √, *integral, matrix, olasılık, denklem* |
| academic | *homework, midterm, ödev, sınav, ders*, course codes such as `CS 300` |

A message's difficulty is the number of signals present (0–4). Turkish words
match with any suffix (*matris → matrisin*), while English words allow only a
plural, which avoids false hits such as *bug* in *bugün* ("today"). The rules,
and the cases they must not match, are tested in `tests/test_chatgpt.py`.

## 4. From components to one index

`src/load_index.py`, for the main analysis window **22 Sep 2025 – 20 Nov 2026**
(425 days, 408 of them with ChatGPT use):

1. **log1p** each component. All five are strongly right-skewed; log1p tames the
   few extreme days and keeps zero at zero.
2. **z-score** each component over the window.
3. **Average** the five z-scores. That average is `load_index`.

A value of +1 means a day about one standard deviation busier than my average
day. A day without any ChatGPT use is a real zero, not missing data: the export
is complete, so it stays in and gets the lowest value.

## 5. Robustness variants

Equal weights are a choice, so three alternatives are built alongside the main
index. A later finding that holds for only one of them is reported as fragile.

| Variant | Idea | Agreement with `load_index` (Spearman ρ) |
|---|---|---|
| `load_pca` | weights chosen by the data (first principal component) | 1.00 |
| `load_rank` | mean percentile rank of the raw components; no log, no z-scores | 1.00 |
| `load_time` | active minutes only; ignores messages, text and difficulty | 0.97 |

The PCA weights come out almost equal (0.41–0.46), so the data itself supports
equal weighting.

## 6. Validation

- **Parse checks** (`src/validate_chatgpt.py`): message and conversation counts,
  duplicate and empty conversations and messages, missing or future timestamps,
  time zone offsets.
- **Unit tests** (`tests/`): day boundary, session splitting, paste cap,
  difficulty rules and index arithmetic, on hand-made examples only.
- **Comparison with an earlier daily table** (`notebooks/01_index.ipynb`): a
  table made earlier from a separate export with an unknown recipe ranks the
  same days in a similar order (ρ = 0.85; components 0.80–0.93), with the same
  busy and quiet periods across the year.

## 7. Limitations

- The index measures **work done with ChatGPT**, not all thinking work. A day
  of studying from a book with no ChatGPT use looks quiet.
- Active minutes are estimated from message times; reading and thinking between
  messages are only covered when the next message comes within 15 minutes.
- The difficulty rules are deliberately simple. They miss hard work described
  in ordinary words and can fire on casual mentions ("ders yok bugün"). They are
  used for weighting, not as a judgment of any single message.
- My use of ChatGPT grows over time, so the index has an upward trend. Later
  analyses remove month and weekday means before relating the index to habits.
