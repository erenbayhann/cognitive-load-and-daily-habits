"""Turn the ChatGPT data export into one flat table of messages.

The export stores each conversation as a tree (`mapping`): every node points to
its parent, and editing a prompt or regenerating an answer creates a new branch.
This module flattens every tree into rows, one per message, and marks which
messages are on the branch that was finally shown (`on_main_path`).

Edited prompts are kept, not dropped: typing them was real effort, which is what
the cognitive load index tries to measure. Later steps decide what to count.

Each message also gets its Istanbul local time and its analysis `day`
(see src/timeutils.py for the day boundary).

Usage:
    python -m src.chatgpt_parse
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.paths import INTERIM, RAW_CHATGPT, ensure_dirs
from src.timeutils import DAY_START_HOUR, analysis_day, to_local

OUTPUT = INTERIM / "chatgpt_messages.parquet"

# Content types that hold the model's internal reasoning, not a visible reply.
REASONING_TYPES = {"thoughts", "reasoning_recap"}

CODE_FENCE = re.compile(r"```")


def iter_conversations(raw_dir: Path = RAW_CHATGPT) -> Iterator[dict]:
    """Yield conversations from every `conversations-*.json` file, in file order."""
    files = sorted(raw_dir.glob("conversations-*.json"))
    if not files:
        raise FileNotFoundError(f"No conversations-*.json files in {raw_dir}")
    for path in files:
        with path.open(encoding="utf-8") as f:
            yield from json.load(f)


def extract_text(content: dict) -> tuple[str, int]:
    """Return (visible text, number of non-text parts such as images or files)."""
    texts, attachments = [], 0
    for part in content.get("parts") or []:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            attachments += 1
    # Some content types (e.g. "code") keep their text outside `parts`.
    if not texts and isinstance(content.get("text"), str):
        texts.append(content["text"])
    return "\n".join(texts), attachments


def main_path_ids(mapping: dict, current_node: str | None) -> set[str]:
    """IDs of the nodes from `current_node` up to the root: the branch the user last saw."""
    ids: set[str] = set()
    node_id = current_node
    while node_id and node_id in mapping and node_id not in ids:
        ids.add(node_id)
        node_id = mapping[node_id].get("parent")
    return ids


def parse_conversation(conv: dict) -> list[dict]:
    """Flatten one conversation tree into message rows."""
    mapping = conv.get("mapping") or {}
    if not mapping:
        return []
    on_path = main_path_ids(mapping, conv.get("current_node"))
    rows = []
    for node_id, node in mapping.items():
        msg = node.get("message")
        if not msg:
            continue  # structural root nodes carry no message
        content = msg.get("content") or {}
        content_type = content.get("content_type")
        text, attachments = extract_text(content)
        metadata = msg.get("metadata") or {}
        rows.append(
            {
                "conversation_id": conv.get("conversation_id") or conv.get("id"),
                "message_id": msg.get("id") or node_id,
                "parent_id": node.get("parent"),
                "role": (msg.get("author") or {}).get("role"),
                "content_type": content_type,
                "is_reasoning": content_type in REASONING_TYPES,
                "on_main_path": node_id in on_path,
                "create_time": msg.get("create_time"),
                "conv_create_time": conv.get("create_time"),
                "model": metadata.get("model_slug") or conv.get("default_model_slug"),
                "n_chars": len(text),
                "n_code_blocks": len(CODE_FENCE.findall(text)) // 2,
                "n_attachments": attachments,
                "text": text,
            }
        )
    return rows


def parse_all(raw_dir: Path = RAW_CHATGPT, day_start_hour: int = DAY_START_HOUR) -> pd.DataFrame:
    """Parse every conversation into a message table sorted by time.

    `create_time` stays in UTC; `local_time` is Istanbul time and `day` is the
    analysis day that starts at `day_start_hour`.
    """
    rows = [row for conv in iter_conversations(raw_dir) for row in parse_conversation(conv)]
    df = pd.DataFrame(rows)
    for col in ("create_time", "conv_create_time"):
        df[col] = pd.to_datetime(df[col], unit="s", utc=True)
    df["local_time"] = to_local(df["create_time"])
    df["day"] = analysis_day(df["local_time"], day_start_hour)
    return df.sort_values(["create_time", "conversation_id"]).reset_index(drop=True)


def main() -> None:
    ensure_dirs()
    df = parse_all()
    df.to_parquet(OUTPUT, index=False)
    print(f"Wrote {len(df):,} messages from {df.conversation_id.nunique():,} conversations to {OUTPUT}")
    print(f"Analysis days: {df.day.min().date()} -> {df.day.max().date()} ({df.day.nunique()} days with messages)")
    print(df.groupby(["role", "content_type"]).size().rename("messages").to_string())


if __name__ == "__main__":
    main()
