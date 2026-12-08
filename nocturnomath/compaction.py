"""Restore the scientific record immediately after Claude compacts a chat."""

import json
import os
import sys
from pathlib import Path

from .notes import DEFAULT_RECORD_CONTEXT, RECORD_CONTEXT_MODES, ResearchNotes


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
    mode = _workspace_record_context_mode(workspace_path)
    notes = ResearchNotes(workspace_path / ".nocturnomath" / "kb", initialize=False)
    body = notes.format_context(mode=mode)
    if mode == "off":
        return (
            "Conversation history was compacted. Automatic scientific record "
            "injection is disabled for this workspace; call read_record when you "
            "need evidence or thoughts.\n\n" + body
        )
    if mode == "recent":
        return (
            "The recent scientific record below is current after conversation "
            "compaction. Struck entries are omitted; thoughts are interpretations, "
            "not observations. Call read_record for earlier or struck entries.\n\n"
            + body
        )
    return (
        "The scientific record below is the current authoritative copy after "
        "conversation compaction. Active entries only; struck IDs are invalid; "
        "thoughts are interpretations, not observations. Call read_record to "
        "inspect struck history.\n\n" + body
    )


def main() -> None:
    hook = json.load(sys.stdin)
    if hook.get("source") != "compact":
        return
    workspace_path = Path(os.environ["NOCTURNOMATH_WORKSPACE_PATH"])
    context = scientific_record_context(workspace_path)
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": context,
                }
            }
        )
    )


if __name__ == "__main__":
    main()
