"""A transparent, local difficulty score for my ChatGPT messages.

The question is not only "how much did I use ChatGPT?" but "how hard was the
work?". Every user message is checked for four signals with simple keyword and
pattern rules, in English and Turkish:

  code      a code block or several code-like lines
  debug     an error, a traceback or "it does not work"
  math      LaTeX, math symbols or math vocabulary
  academic  homework, exam or course vocabulary, or a course code

`difficulty` is the number of signals present (0–4). No message text leaves
the machine: there is no model or API call, so every score can be traced back
to a rule in this file.

Daily outputs:
  mean_difficulty               average score of my messages that day
  hard_message_share            share of my messages with at least one signal
  difficulty_weighted_minutes   active minutes, each session weighted by
                                (1 + its mean difficulty), so an hour of
                                debugging counts more than an hour of chat

Usage:
    python -m src.difficulty
"""
from __future__ import annotations

import re

import pandas as pd

from src.chatgpt_features import SESSION_GAP_MINUTES, TAIL_MINUTES, assign_sessions
from src.chatgpt_parse import OUTPUT as MESSAGES
from src.paths import INTERIM, ensure_dirs

DAILY_DIFFICULTY = INTERIM / "chatgpt_daily_difficulty.parquet"

FLAGS = re.IGNORECASE | re.MULTILINE

# Lines that look like source code: keywords at line start, or lines ending in ; { }
CODE_LINE = re.compile(
    r"^\s*(def |class |import |from \S+ import|#include|public |private |return\b|"
    r"for\s*\(|while\s*\(|if\s*\(|SELECT |INSERT |CREATE TABLE|const |let |var |function\b)"
    r"|[;{}]\s*$",
    FLAGS,
)
# Turkish adds suffixes to a stem ("matris" -> "matrisin", "ödev" -> "ödevim"), so
# Turkish stems match with any ending (\w*). English words allow only a plural "s",
# because open endings cause false hits ("bug" would match Turkish "bugün" = today,
# "exam" would match "example"). "ders" matches any ending except "dersen"/"dersem" ("if you/I say").
SIGNALS = {
    "debug": re.compile(
        r"\b(?:errors?|\w+error|exceptions?|traceback|stack ?trace|bugs?|debug\w*|segmentation fault|"
        r"undefined|nullpointer\w*|does not work|doesn'?t work|not working|"
        r"hata\w*|çalışmıyor\w*|calismiyor\w*|düzelt\w*|duzelt\w*)\b",
        FLAGS,
    ),
    "math": re.compile(
        r"(?:\$[^$\n]+\$|\\(?:frac|int|sum|sqrt|lim|partial|cdot|begin\{)|[∫∑√∂≤≥≠∞]|"
        r"\b(?:integrals?|derivatives?|limits?|matrix|matrices|eigen\w*|probabilit(?:y|ies)|variance|"
        r"proofs?|theorems?|lemmas?|equations?|regressions?|"
        r"integral\w*|türev\w*|turev\w*|limit\w*|matris\w*|özdeğer\w*|olasılık\w*|olasilik\w*|"
        r"varyans\w*|ispat\w*|teorem\w*|denklem\w*|regresyon\w*)\b)",
        FLAGS,
    ),
    "academic": re.compile(
        r"(?:\b(?:homeworks?|assignments?|hw ?\d|quiz(?:zes)?|midterms?|final exams?|exams?|"
        r"recitations?|lectures?|syllabus|"
        r"ödev\w*|odev\w*|vize\w*|sınav\w*|sinav\w*|ders(?!e[nm]\b)\w*)\b"
        r"|\b[A-Z]{2,4} ?\d{3}\b)",
        re.MULTILINE,
    ),
}
SIGNAL_NAMES = ["code", "debug", "math", "academic"]


def message_signals(text: pd.Series, n_code_blocks: pd.Series) -> pd.DataFrame:
    """One boolean column per signal, plus `difficulty` (0–4)."""
    text = text.fillna("")
    out = pd.DataFrame(index=text.index)
    code_lines = text.map(lambda t: len(CODE_LINE.findall(t)))
    out["code"] = (n_code_blocks > 0) | (code_lines >= 3)
    for name, pattern in SIGNALS.items():
        out[name] = text.str.contains(pattern)
    out["difficulty"] = out[SIGNAL_NAMES].sum(axis=1)
    return out


def score_messages(messages: pd.DataFrame, gap_minutes: float = SESSION_GAP_MINUTES,
                   signals: pd.DataFrame | None = None) -> pd.DataFrame:
    """My messages with signals, difficulty and session id.

    `signals` can hold the output of `message_signals` for these messages (same index), so
    the text rules are not re-run when only the sessions or days change.
    """
    m = assign_sessions(messages, gap_minutes)
    user = m[m.role == "user"].copy()
    if signals is None:
        signals = message_signals(user.text, user.n_code_blocks)
    return user.join(signals)


def daily_difficulty(messages: pd.DataFrame, tail_minutes: float = TAIL_MINUTES,
                     gap_minutes: float = SESSION_GAP_MINUTES, signals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily difficulty features (days without messages are left out; callers reindex)."""
    m = assign_sessions(messages, gap_minutes)
    scored = score_messages(messages, gap_minutes, signals)

    span = m.groupby("session_id").create_time.agg(lambda t: (t.max() - t.min()).total_seconds() / 60)
    sessions = pd.DataFrame({
        "day": m.groupby("session_id").day.first(),
        "minutes": span + tail_minutes,
        "mean_difficulty": scored.groupby("session_id").difficulty.mean(),
    }).fillna({"mean_difficulty": 0})
    sessions["weighted"] = sessions.minutes * (1 + sessions.mean_difficulty)

    daily = scored.groupby("day").agg(
        mean_difficulty=("difficulty", "mean"),
        hard_message_share=("difficulty", lambda d: (d > 0).mean()),
        **{f"{s}_messages": (s, "sum") for s in SIGNAL_NAMES},
    )
    daily["difficulty_weighted_minutes"] = sessions.groupby("day").weighted.sum()
    return daily


def main() -> None:
    ensure_dirs()
    messages = pd.read_parquet(MESSAGES)
    scored = score_messages(messages)
    daily = daily_difficulty(messages)
    daily.to_parquet(DAILY_DIFFICULTY)
    print(f"Scored {len(scored):,} user messages; wrote {len(daily):,} days to {DAILY_DIFFICULTY}")
    print("Share of my messages with each signal:")
    print(scored[SIGNAL_NAMES].mean().map("{:.1%}".format).to_string())
    print("Difficulty distribution:", scored.difficulty.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
