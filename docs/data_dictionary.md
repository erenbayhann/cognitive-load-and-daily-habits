# Data dictionary: the daily table

`data/processed/daily.parquet` is built by `python -m src.build_daily`. It has one row
per **analysis day** (05:00 to 04:59 Istanbul time) for the main window,
**22 Sep 2025 – 20 Nov 2026** (425 rows), and 61 columns. The table itself stays on my
machine. This page describes what each column means.

Values in the **n** column are the number of days with a value. A count of 0 is a
real zero (the source covers that day and nothing happened). An empty value means
the measure does not exist that day. The **Missing when** column says when that
happens.

Each section names the module that computes its columns.

## Cognitive load index (`src/load_index.py`)

| Column | Unit | n | Meaning |
|---|---|---|---|
| `load_index` | z | 425 | **Main index**: mean of the five z-scores below. 0 = my average day in the window |
| `load_pca` | z | 425 | Variant: first principal component of the five z-scores, rescaled to mean 0, SD 1 |
| `load_time` | z | 425 | Variant: active minutes only |
| `load_rank` | z | 425 | Variant: mean percentile rank of the five raw components, rescaled |
| `z_active_minutes` … `z_difficulty_weighted_minutes` | z | 425 | Each component after log1p and standardization over the window |

The five components are `active_minutes`, `user_messages`, `user_chars_typed`,
`conversations_active` and `difficulty_weighted_minutes` (see below). See
[methodology.md](methodology.md) for how they are combined.

## ChatGPT activity (`src/chatgpt_features.py`)

All counts are my own messages, unless the name says assistant. Messages on edited
or regenerated branches are included. Internal reasoning messages are not.

| Column | Unit | n | Meaning |
|---|---|---|---|
| `active_minutes` | minutes | 425 | Time in sessions. A gap over 15 minutes starts a new session; each session runs from its first to its last message, plus 1 minute |
| `n_sessions` | count | 425 | Number of sessions |
| `longest_session_minutes` | minutes | 425 | Length of the longest session (0 on days without use) |
| `user_messages` | count | 425 | Messages I sent |
| `user_chars_typed` | characters | 425 | Characters I wrote, each message capped at 2,000 so pastes do not dominate |
| `user_chars_raw` | characters | 425 | Same, without the cap |
| `pastes` | count | 425 | Messages longer than 2,000 characters |
| `attachments` | count | 425 | Files and images I attached |
| `user_code_blocks` | count | 425 | Code blocks in my messages |
| `night_user_messages` | count | 425 | My messages between 00:00 and 04:59, the night after the day |
| `conversations_active` | count | 425 | Conversations in which I wrote at least once |
| `conversations_started` | count | 425 | Conversations whose first message from me was that day |
| `longest_conversation_turns` | count | 425 | Most messages I sent in one conversation that day |
| `assistant_code_blocks` | count | 425 | Code blocks in the replies I received |
| `assistant_code_replies` | count | 425 | Replies with at least one code block (one long reply can hold many blocks) |

## Difficulty (`src/difficulty.py`)

Each message of mine is checked with keyword and pattern rules (English and Turkish)
for four signals: code, debugging, math and academic. Its difficulty is the number
of signals present, from 0 to 4.

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `difficulty_weighted_minutes` | minutes | 425 | Session minutes × (1 + the session's mean difficulty) | |
| `mean_difficulty` | 0–4 | 408 | Mean difficulty of my messages | no ChatGPT use |
| `hard_message_share` | share | 408 | Share of my messages with at least one signal | no ChatGPT use |
| `code_messages`, `debug_messages`, `math_messages`, `academic_messages` | count | 425 | My messages with that signal | |

## Music during ChatGPT (`src/chatgpt_music.py`)

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `chatgpt_music_minutes` | minutes | 425 | Minutes of ChatGPT sessions with a Spotify play running | |
| `chatgpt_music_share` | share | 408 | Those minutes divided by session minutes | no ChatGPT use |

## TikTok (`src/tiktok_parse.py`)

The export's times are in UTC. The module converts them to Istanbul time, and the
check for this is built in.

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `tiktok_logins` | count | 425 | App sessions (login history), duplicate timestamps counted once | |
| `tiktok_night_login_share` | share | 425 | Share of those between 00:00 and 04:59 | |
| `tiktok_videos` | count | 182 | Videos watched (watch history) | before 23 May 2026 (detail window only) |
| `tiktok_night_video_share` | share | 181 | Share of videos between 00:00 and 04:59 | outside the detail window, or no videos that day |

## Apple Health (`src/health_parse.py`)

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `steps` | count | 425 | Steps. For each hour only one device is counted (the one with the most steps), so a device switch is not counted twice | |
| `headphone_minutes` | minutes | 425 | Time with headphones that report to Health (overlapping records merged). 0 when there is no record | |
| `headphone_db` | dBA | 212 | Sound level, energy-averaged over the day's headphone time | no headphone use |

## Starbucks (`src/starbucks_parse.py`)

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `coffees` | count | 425 | Coffees bought (star events are not counted) | |
| `campus_coffees` | count | 425 | Of those, at the campus store | |
| `first_coffee_hour` | hour | 325 | Time of the first coffee (14.5 = 14:30) | no coffee |

## Spotify (`src/spotify_parse.py`)

| Column | Unit | n | Meaning | Missing when |
|---|---|---|---|---|
| `spotify_minutes` | minutes | 425 | Listening time (songs and podcasts) | |
| `spotify_phone_minutes` | minutes | 425 | Of that, on the phone | |
| `spotify_pc_minutes` | minutes | 425 | Of that, on the computer | |
| `spotify_songs` | count | 425 | Songs started | |
| `spotify_skip_rate` | share | 355 | Share of songs ended with the "next" button | fewer than 10 songs that day |

## Coverage flags (`src/build_daily.py`)

`has_chatgpt`, `has_tiktok_logins`, `has_tiktok_videos`, `has_health`,
`has_starbucks` and `has_spotify` are True when that source covers the day. In the
main window all of them are True on every day, except `has_tiktok_videos`, which
is True on 182 days.

## Day labels (`src/build_daily.py`, `data/calendar.csv`)

| Column | Values | Meaning |
|---|---|---|
| `window` | main / detail | `detail` from 23 May 2026, when the TikTok watch history exists |
| `period` | pre_term / classes / finals / break / summer | Period of the academic year, from the official calendar. Finals include make-up exams |
| `term` | fall_2025, spring_2026, summer_2026, fall_2026 … | Term the day belongs to |
| `holiday` | holiday name, or empty | Official holiday (18 days) |
| `weekday` | 0–6 | 0 = Monday |
| `weekend` | True / False | Saturday or Sunday |
| `phone` | old / new | Which phone recorded Health. `new` from 23 Jun 2026, found from the data. Device names are never stored |

## Checks

`python -m src.validate` checks the table before any analysis: one row per day,
every measure within its possible range, flags that match the data, and a label
on every day.
