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

Characters
----------
Half of my messages are under 50 characters and 95% are under ~1,600, but a few
pasted documents or logs reach 100k+. `user_chars_typed` caps each message at
`PASTE_CHARS` so one paste cannot dominate a day; the raw sum is kept too, and
pastes are counted separately.

Daily table
-----------
One row per analysis day from the first to the last day in the export. A day
without messages is a real zero (the export is complete), not missing data.

Usage:
    python -m src.chatgpt_features
"""
from __future__ import annotations

import pandas as pd

from src.chatgpt_parse import OUTPUT as MESSAGES
from src.paths import INTERIM, ensure_dirs

SESSIONS = INTERIM / "chatgpt_sessions.parquet"
DAILY = INTERIM / "chatgpt_daily_features.parquet"

SESSION_GAP_MINUTES = 15.0
TAIL_MINUTES = 1.0
PASTE_CHARS = 2_000  # ~96th percentile of my message length
NIGHT_END_HOUR = 5   # messages sent 00:00–04:59 local count as night


def session_messages(messages: pd.DataFrame) -> pd.DataFrame:
    """Messages that show real interaction: user and assistant replies, no internal reasoning.

    Messages on edited/regenerated branches are kept: they were sent at real times.
    """
    keep = messages.role.isin(["user", "assistant"]) & ~messages.is_reasoning
    return messages.loc[keep].sort_values("create_time")


def assign_sessions(messages: pd.DataFrame, gap_minutes: float = SESSION_GAP_MINUTES) -> pd.DataFrame:
    """Session messages with a `session_id` column.

    Sessions never cross an analysis-day boundary, so each belongs to exactly one day.
    """
    m = session_messages(messages).copy()
    gap = m.groupby("day").create_time.diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=gap_minutes))
    m["session_id"] = new_session.cumsum()
    return m


def sessionize(
    messages: pd.DataFrame,
    gap_minutes: float = SESSION_GAP_MINUTES,
    tail_minutes: float = TAIL_MINUTES,
) -> pd.DataFrame:
    """Group messages into sessions, one row per session."""
    m = assign_sessions(messages, gap_minutes)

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


def daily_message_features(messages: pd.DataFrame, paste_chars: int = PASTE_CHARS) -> pd.DataFrame:
    """Per-day counts from my own messages and from the replies I received."""
    user = messages[messages.role == "user"].copy()
    user["chars_typed"] = user.n_chars.clip(upper=paste_chars)
    user["is_paste"] = user.n_chars > paste_chars
    user["is_night"] = user.local_time.dt.hour < NIGHT_END_HOUR

    per_conv_day = user.groupby(["day", "conversation_id"]).size()
    out = user.groupby("day").agg(
        user_messages=("message_id", "size"),
        user_chars_raw=("n_chars", "sum"),
        user_chars_typed=("chars_typed", "sum"),
        pastes=("is_paste", "sum"),
        attachments=("n_attachments", "sum"),
        user_code_blocks=("n_code_blocks", "sum"),
        night_user_messages=("is_night", "sum"),
        conversations_active=("conversation_id", "nunique"),
    )
    out["longest_conversation_turns"] = per_conv_day.groupby(level="day").max()

    # A conversation counts as started on the day of its first user message.
    first = user.groupby("conversation_id").day.min()
    out["conversations_started"] = first.value_counts()

    replies = messages[(messages.role == "assistant") & ~messages.is_reasoning]
    out["assistant_code_blocks"] = replies.groupby("day").n_code_blocks.sum()
    # Robust version: one long reply can hold 100+ small blocks.
    out["assistant_code_replies"] = (replies.n_code_blocks > 0).groupby(replies.day).sum()
    return out


def build_daily(messages: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per analysis day, zeros on days without ChatGPT use."""
    daily = daily_message_features(messages).join(daily_active_minutes(sessions), how="outer")
    days = pd.date_range(messages.day.min(), messages.day.max(), freq="D", name="day")
    daily = daily.reindex(days).fillna(0)
    counts = daily.columns.difference(["active_minutes", "longest_session_minutes"])
    daily[counts] = daily[counts].astype(int)
    return daily


def main() -> None:
    ensure_dirs()
    messages = pd.read_parquet(MESSAGES)
    sessions = sessionize(messages)
    sessions.to_parquet(SESSIONS, index=False)
    daily = build_daily(messages, sessions)
    daily.to_parquet(DAILY)
    active = daily[daily.user_messages > 0]
    print(f"Wrote {len(sessions):,} sessions to {SESSIONS}")
    print(f"Wrote {len(daily):,} days ({len(active):,} with use) x {daily.shape[1]} features to {DAILY}")
    print(active.describe().T[["mean", "50%", "max"]].round(1).to_string())


if __name__ == "__main__":
    main()
