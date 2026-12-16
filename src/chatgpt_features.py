"""Daily ChatGPT features, built from the parsed message table.

Active time
-----------
The export only has message timestamps, not how long I was actually working.
Messages are grouped into sessions: a gap longer than `gap_minutes` between two
consecutive messages (across all conversations, since I often work in several
chats at once) starts a new session. A session lasts from its first to its last
message, plus `tail_minutes` for reading the final reply.

The 15-minute default comes from the data: 85% of gaps between my consecutive
messages are under 15 minutes, and the distribution flattens after that. The
robustness analysis also tries 10 and 30 minutes.

Usage:
    python -m src.chatgpt_features
"""
from __future__ import annotations

import pandas as pd

from src.chatgpt_parse import OUTPUT as MESSAGES
from src.paths import INTERIM, ensure_dirs

SESSIONS = INTERIM / "chatgpt_sessions.parquet"

SESSION_GAP_MINUTES = 15.0
TAIL_MINUTES = 1.0


def session_messages(messages: pd.DataFrame) -> pd.DataFrame:
    """Messages that show real interaction: user and assistant replies, no internal reasoning.

    Messages on edited/regenerated branches are kept: they were sent at real times.
    """
    keep = messages.role.isin(["user", "assistant"]) & ~messages.is_reasoning
    return messages.loc[keep].sort_values("create_time")


def sessionize(
    messages: pd.DataFrame,
    gap_minutes: float = SESSION_GAP_MINUTES,
    tail_minutes: float = TAIL_MINUTES,
) -> pd.DataFrame:
    """Group messages into sessions, one row per session.

    Sessions never cross an analysis-day boundary, so each belongs to exactly one day.
    """
    m = session_messages(messages)[["day", "create_time", "role"]].copy()
    gap = m.groupby("day").create_time.diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=gap_minutes))
    m["session_id"] = new_session.cumsum()

    sessions = m.groupby("session_id").agg(
        day=("day", "first"),
        start=("create_time", "min"),
        end=("create_time", "max"),
        n_messages=("role", "size"),
        n_user_messages=("role", lambda r: int((r == "user").sum())),
    )
    span = (sessions.end - sessions.start).dt.total_seconds() / 60
    sessions["active_minutes"] = span + tail_minutes
    return sessions.reset_index()


def daily_active_minutes(sessions: pd.DataFrame) -> pd.DataFrame:
    """Active minutes, session count and longest session per analysis day."""
    return sessions.groupby("day").agg(
        active_minutes=("active_minutes", "sum"),
        n_sessions=("session_id", "size"),
        longest_session_minutes=("active_minutes", "max"),
    )


def main() -> None:
    ensure_dirs()
    sessions = sessionize(pd.read_parquet(MESSAGES))
    sessions.to_parquet(SESSIONS, index=False)
    daily = daily_active_minutes(sessions)
    print(f"Wrote {len(sessions):,} sessions on {len(daily):,} days to {SESSIONS}")
    print(f"Session length (min): median {sessions.active_minutes.median():.1f}, "
          f"90th pct {sessions.active_minutes.quantile(0.9):.1f}, max {sessions.active_minutes.max():.1f}")
    print(f"Active minutes per active day: median {daily.active_minutes.median():.1f}, "
          f"max {daily.active_minutes.max():.1f}")


if __name__ == "__main__":
    main()
