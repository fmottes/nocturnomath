"""Restore the scientific record immediately after Claude compacts a chat."""

import json
import os
import sys
from contextlib import suppress
from pathlib import Path

from .notes import (
    DEFAULT_RECORD_CONTEXT,
    RECORD_CONTEXT_MODES,
    ResearchNotes,
    write_text,
)

COMPACTION_SNAPSHOT_ENV = "NOCTURNOMATH_COMPACTION_SNAPSHOT"


def _workspace_record_context_mode(workspace_path: Path) -> str:
    config_path = workspace_path / ".nocturnomath" / "config.json"
    if not config_path.is_file():
        return DEFAULT_RECORD_CONTEXT
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8")).get("record_context")
    except (OSError, json.JSONDecodeError):
        return DEFAULT_RECORD_CONTEXT
    return raw if raw in RECORD_CONTEXT_MODES else DEFAULT_RECORD_CONTEXT


def scientific_record_context(workspace_path: Path) -> str:
    return _scientific_record_snapshot(workspace_path)[0]


def _scientific_record_snapshot(workspace_path: Path) -> tuple[str, int, str]:
    mode = _workspace_record_context_mode(workspace_path)
    notes = ResearchNotes(workspace_path / ".nocturnomath" / "kb", initialize=False)
    body, event_count = notes.context_snapshot(mode=mode)
    if mode == "off":
        heading = (
            "Conversation history was compacted. Automatic scientific record "
            "injection is disabled for this workspace; call read_record when you "
            "need evidence or thoughts.\n\n"
        )
    elif mode == "recent":
        heading = (
            "The recent scientific record below is current after conversation "
            "compaction. Struck IDs are invalid; thoughts are interpretations, "
            "not observations. Call read_record for earlier or struck entries.\n\n"
        )
    else:
        heading = (
            "The scientific record below is the current authoritative copy after "
            "conversation compaction. Active entries only; struck IDs are invalid; "
            "thoughts are interpretations, not observations. Call read_record to "
            "inspect struck history.\n\n"
        )
    return heading + body, event_count, mode


def main() -> None:
    hook = json.load(sys.stdin)
    if hook.get("source") != "compact":
        return
    workspace_path = Path(os.environ["NOCTURNOMATH_WORKSPACE_PATH"])
    context, event_count, mode = _scientific_record_snapshot(workspace_path)
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": context,
                }
            }
        ),
        flush=True,
    )
    if snapshot_path := os.environ.get(COMPACTION_SNAPSHOT_ENV):
        with suppress(OSError):
            write_text(Path(snapshot_path), json.dumps([event_count, mode]))


if __name__ == "__main__":
    main()
