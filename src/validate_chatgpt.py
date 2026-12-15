"""Data-quality checks for the parsed ChatGPT message table.

Each check has a level:
  FAIL  the table is wrong and later steps must not use it (exit code 1)
  WARN  the data is usable, but a later step has to decide how to treat it
  INFO  a number worth knowing

Only counts are printed, never message text.

Usage:
    python -m src.chatgpt_parse        # build the table first
    python -m src.validate_chatgpt
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import pandas as pd

from src.chatgpt_parse import OUTPUT, iter_conversations

# A pasted document or log, rather than something typed. Matters for the
# "characters typed" component of the load index.
LONG_MESSAGE_CHARS = 20_000
# Gaps smaller than this between a conversation's start and its first message
# are normal client/server clock differences.
EARLY_MESSAGE_TOLERANCE = pd.Timedelta(minutes=10)


@dataclass
class Check:
    level: str
    name: str
    value: object
    ok: bool = True


def raw_checks() -> list[Check]:
    """Checks on the raw export, before flattening."""
    convs = list(iter_conversations())
    ids = pd.Series([c.get("conversation_id") or c.get("id") for c in convs])
    empty = sum(not c.get("mapping") for c in convs)
    dup = int(ids.dropna().duplicated().sum())
    return [
        Check("INFO", "conversations in export", len(convs)),
        Check("WARN", "empty conversations (no mapping), skipped", empty),
        Check("FAIL", "duplicate conversation ids across files", dup, ok=dup == 0),
    ]


def table_checks(df: pd.DataFrame, export_until: pd.Timestamp) -> list[Check]:
    """Checks on the flattened message table."""
    user = df[df.role == "user"]
    checks = [
        Check("INFO", "messages", len(df)),
        Check("INFO", "conversations with messages", df.conversation_id.nunique()),
        Check("INFO", "analysis days with messages", df.day.nunique()),
    ]

    dup_ids = int(df.message_id.duplicated().sum())
    checks.append(Check("FAIL", "duplicate message ids", dup_ids, ok=dup_ids == 0))

    missing = int(df[["create_time", "local_time", "day"]].isna().any(axis=1).sum())
    checks.append(Check("FAIL", "messages without time or day", missing, ok=missing == 0))

    future = int((df.create_time > export_until).sum())
    checks.append(Check("FAIL", "messages after the export date", future, ok=future == 0))

    offsets = sorted(df.local_time.dt.strftime("%z").unique())
    checks.append(Check("FAIL", "local UTC offsets (expected +0300)", offsets, ok=offsets == ["+0300"]))

    roles = set(df.role.unique())
    checks.append(Check("FAIL", "unexpected roles", sorted(roles - {"user", "assistant", "system", "tool"}),
                        ok=roles <= {"user", "assistant", "system", "tool"}))

    no_path = int((~df.groupby("conversation_id").on_main_path.any()).sum())
    checks.append(Check("FAIL", "conversations without a main path", no_path, ok=no_path == 0))

    no_user = int((~df.groupby("conversation_id").role.apply(lambda r: (r == "user").any())).sum())
    checks.append(Check("WARN", "conversations without any user message", no_user))

    exact_dup = int(user.duplicated(["create_time", "text"]).sum())
    checks.append(Check("WARN", "user messages duplicated (same time and text)", exact_dup))

    early = df.conv_create_time - df.create_time > EARLY_MESSAGE_TOLERANCE
    checks.append(Check("WARN", "messages >10 min older than their conversation (forked chats)",
                        f"{int(early.sum())} in {df.loc[early, 'conversation_id'].nunique()} conversations"))

    off_path = int((~user.on_main_path).sum())
    checks.append(Check("INFO", "user messages on edited/regenerated branches", off_path))

    empty_user = int(((user.n_chars == 0) & (user.n_attachments == 0)).sum())
    checks.append(Check("WARN", "empty user messages (no text, no attachment)", empty_user))

    attach_only = int(((user.n_chars == 0) & (user.n_attachments > 0)).sum())
    checks.append(Check("INFO", "attachment-only user messages", attach_only))

    long_msgs = user.n_chars > LONG_MESSAGE_CHARS
    share = user.n_chars[long_msgs].sum() / max(user.n_chars.sum(), 1)
    checks.append(Check("WARN", f"user messages > {LONG_MESSAGE_CHARS:,} chars (pastes)",
                        f"{int(long_msgs.sum())} messages, {share:.0%} of all user characters"))

    reasoning = int(df.is_reasoning.sum())
    checks.append(Check("INFO", "assistant reasoning messages (not counted as user load)", reasoning))
    return checks


def report(checks: list[Check]) -> bool:
    """Print the checks; return True when no FAIL check failed."""
    width = max(len(c.name) for c in checks)
    for c in checks:
        status = c.level if not (c.level == "FAIL" and c.ok) else "ok"
        print(f"[{status:>4}] {c.name:<{width}}  {c.value}")
    failed = [c for c in checks if c.level == "FAIL" and not c.ok]
    print(f"\n{len(failed)} failed check(s)." if failed else "\nAll hard checks passed.")
    return not failed


def main() -> None:
    if not OUTPUT.exists():
        sys.exit(f"{OUTPUT} not found. Run `python -m src.chatgpt_parse` first.")
    df = pd.read_parquet(OUTPUT)
    # The export cannot contain messages from after it was downloaded.
    export_until = pd.Timestamp.now(tz="UTC")
    ok = report(raw_checks() + table_checks(df, export_until))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
