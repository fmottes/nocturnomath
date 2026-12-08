"""Structured append-only JSONL scientific record with rendered Markdown views."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENTRY = re.compile(r"^## ([ET]\d+)\r?\n", re.MULTILINE)
_EVIDENCE_ENTRY = re.compile(r"^## (E\d{3,})\n", re.MULTILINE)
_THOUGHT_ENTRY = re.compile(r"^## (T\d{3,})\n", re.MULTILINE)
CITATION = re.compile(r"\[([ET]\d+)\](?!\()")
_RENDERED_LINK = re.compile(r"\[([ET]\d{3,})\]\((?:evidence|thoughts)\.md#\1\)")
_DEL_BLOCK = re.compile(r"<del>\s*(.*?)\s*</del>(.*)", re.DOTALL)
_REPLACED_BY = re.compile(r"Replaced by \[([T]\d{3,})\]")
_THOUGHT_ID = re.compile(r"\bT\d{3,}\b")
_SOURCE_LINK_LABEL = re.compile(r"^\[([^\]]+)\]\([^)]+\)")

RECORD_CONTEXT_MODES = ("all", "recent", "off")
DEFAULT_RECORD_CONTEXT = "all"
RECENT_EVIDENCE_LIMIT = 20
RECENT_THOUGHTS_LIMIT = 10
READ_RECORD_DEFAULT_LIMIT = 40

_LOCKS: dict[Path, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(directory: Path) -> threading.RLock:
    """Return the process-wide lock for one shared scientific record."""
    directory = directory.resolve()
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(directory, threading.RLock())


def write_text(path: Path, text: str):
    """Publish a whole file without exposing a partially written record."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _entry_num(entry_id: str) -> int:
    return int(entry_id[1:])


def _compact_source(source: str) -> str:
    cleaned = source.strip()
    match = _SOURCE_LINK_LABEL.match(cleaned)
    return match.group(1) if match else cleaned


def _id_range(ids: list[str]) -> str:
    if not ids:
        return ""
    if len(ids) == 1:
        return ids[0]
    return f"{ids[0]}–{ids[-1]}"


def _pool_summary(
    label: str, pool: dict[str, EvidenceRecord] | dict[str, ThoughtRecord]
) -> str:
    active = sum(1 for rec in pool.values() if not rec.struck)
    struck = len(pool) - active
    all_ids = list(pool.keys())
    if not all_ids:
        return f"0 {label}"
    parts = [f"{active} active {label}"]
    detail = []
    if struck:
        detail.append(f"{struck} struck")
    detail.append(_id_range(all_ids))
    return f"{parts[0]} ({'; '.join(detail)})"


def _clip_utf8(text: str, max_bytes: int | None) -> str:
    if max_bytes is None:
        return text
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = " [truncated]"
    if max_bytes <= len(suffix):
        return encoded[: max(0, max_bytes)].decode("utf-8", errors="ignore")
    clipped = encoded[: max_bytes - len(suffix)].decode("utf-8", errors="ignore")
    return clipped.rstrip("\r\n") + suffix


@dataclass
class EvidenceRecord:
    id: str
    text: str
    sources: list[str]
    struck: bool = False
    t: float | None = None
    session: str | None = None

    def copy(self) -> EvidenceRecord:
        return EvidenceRecord(
            self.id, self.text, list(self.sources), self.struck, self.t, self.session
        )


@dataclass
class ThoughtRecord:
    id: str
    text: str
    citations: list[str] = field(default_factory=list)
    replaces: list[str] = field(default_factory=list)
    struck: bool = False
    replaced_by: str | None = None
    t: float | None = None
    session: str | None = None

    def copy(self) -> ThoughtRecord:
        return ThoughtRecord(
            self.id,
            self.text,
            list(self.citations),
            list(self.replaces),
            self.struck,
            self.replaced_by,
            self.t,
            self.session,
        )


def _apply_event(
    event: dict[str, Any],
    evidence: dict[str, EvidenceRecord],
    thoughts: dict[str, ThoughtRecord],
) -> None:
    op = event.get("op")
    if op == "add_evidence":
        rec = EvidenceRecord(
            id=event["id"],
            text=event["text"],
            sources=list(event.get("sources") or []),
            t=event.get("t"),
            session=event.get("session"),
        )
        evidence[rec.id] = rec
    elif op == "strike_evidence":
        if target := evidence.get(event["id"]):
            target.struck = True
    elif op == "add_thought":
        replaces = list(event.get("replaces") or [])
        rec = ThoughtRecord(
            id=event["id"],
            text=event["text"],
            citations=list(event.get("citations") or []),
            replaces=replaces,
            t=event.get("t"),
            session=event.get("session"),
        )
        for old_id in replaces:
            if old := thoughts.get(old_id):
                old.struck = True
                old.replaced_by = rec.id
        thoughts[rec.id] = rec
    elif op == "strike_thought" and (target := thoughts.get(event["id"])):
        target.struck = True
        if event.get("replaced_by"):
            target.replaced_by = event["replaced_by"]


def _split_legacy_blocks(path: Path, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    pieces = pattern.split(raw)
    return sorted(zip(pieces[1::2], pieces[2::2]), key=lambda item: _entry_num(item[0]))


def _split_trailing(content: str, label: str) -> tuple[str, str]:
    for sep in (f"\n\n{label}: ", f"\n{label}: "):
        if sep in content:
            head, tail = content.rsplit(sep, 1)
            return head.strip(), tail.strip()
    return content, ""


def _unwrap_legacy_body(raw_body: str) -> tuple[str, bool, str]:
    content = (
        raw_body.split("</a>", 1)[1].strip() if "</a>" in raw_body else raw_body.strip()
    )
    if match := _DEL_BLOCK.match(content):
        return match.group(1).strip(), True, match.group(2).strip()
    return content, False, ""


def _parse_legacy_markdown(
    evidence_path: Path, thoughts_path: Path
) -> list[dict[str, Any]]:
    """Convert legacy Markdown kb files into canonical record.jsonl events."""
    events: list[dict[str, Any]] = []
    struck_evidence: list[str] = []

    for entry_id, raw_body in _split_legacy_blocks(evidence_path, _EVIDENCE_ENTRY):
        content, struck, _ = _unwrap_legacy_body(raw_body)
        content, raw_sources = _split_trailing(content, "Sources")
        sources = [s.strip() for s in raw_sources.split(" · ") if s.strip()]
        events.append(
            {
                "op": "add_evidence",
                "id": entry_id,
                "t": None,
                "session": None,
                "text": content,
                "sources": sources,
            }
        )
        if struck:
            struck_evidence.append(entry_id)

    parsed_thoughts: list[dict[str, Any]] = []
    replaced_links: dict[str, list[str]] = {}
    orphan_struck_thoughts: list[tuple[str, str | None]] = []
    raw_thoughts = _split_legacy_blocks(thoughts_path, _THOUGHT_ENTRY)
    thought_ids = {entry_id for entry_id, _ in raw_thoughts}

    for entry_id, raw_body in raw_thoughts:
        content, struck, tail = _unwrap_legacy_body(raw_body)
        rep_match = _REPLACED_BY.search(tail) if struck else None
        replaced_by = rep_match.group(1) if rep_match else None
        content, raw_replaces = _split_trailing(content, "Replaces")
        replaces = list(dict.fromkeys(_THOUGHT_ID.findall(raw_replaces)))
        normalized = _RENDERED_LINK.sub(r"[\1]", content)
        parsed_thoughts.append(
            {
                "id": entry_id,
                "text": normalized,
                "citations": list(dict.fromkeys(CITATION.findall(normalized))),
                "replaces": replaces,
            }
        )
        if struck:
            if (
                replaced_by
                and replaced_by in thought_ids
                and _entry_num(replaced_by) > _entry_num(entry_id)
            ):
                replaced_links.setdefault(replaced_by, []).append(entry_id)
            else:
                orphan_struck_thoughts.append((entry_id, replaced_by))

    for thought in parsed_thoughts:
        replaces = list(
            dict.fromkeys(thought["replaces"] + replaced_links.get(thought["id"], []))
        )
        events.append(
            {
                "op": "add_thought",
                "id": thought["id"],
                "t": None,
                "session": None,
                "text": thought["text"],
                "citations": thought["citations"],
                "replaces": replaces,
            }
        )

    for entry_id in struck_evidence:
        events.append(
            {"op": "strike_evidence", "id": entry_id, "t": None, "session": None}
        )
    for entry_id, replaced_by in orphan_struck_thoughts:
        event: dict[str, Any] = {
            "op": "strike_thought",
            "id": entry_id,
            "t": None,
            "session": None,
        }
        if replaced_by:
            event["replaced_by"] = replaced_by
        events.append(event)

    return events


class ResearchNotes:
    """Append-only JSONL scientific record with rendered Markdown views."""

    def __init__(self, directory: Path, *, initialize: bool = True):
        """Open the record, optionally leaving all files untouched on open."""
        self._directory = Path(directory)
        self._lock = _lock_for(self._directory)
        self.record_path = self._directory / "record.jsonl"
        self.evidence_path = self._directory / "evidence.md"
        self.thoughts_path = self._directory / "thoughts.md"
        self._cache: (
            tuple[
                int,
                int,
                list[dict[str, Any]],
                dict[str, EvidenceRecord],
                dict[str, ThoughtRecord],
            ]
            | None
        ) = None
        self.migrated = False
        if not initialize:
            return
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            if not self.record_path.exists():
                self.migrated = self._initialize_from_legacy_or_empty()
            else:
                self._sync_markdown()

    def _initialize_from_legacy_or_empty(self) -> bool:
        events = _parse_legacy_markdown(self.evidence_path, self.thoughts_path)
        payload = "".join(
            json.dumps(event, ensure_ascii=False) + "\n" for event in events
        )
        write_text(self.record_path, payload)
        self._cache = None
        self._sync_markdown()
        return bool(events)

    def _sync_markdown(self) -> None:
        evidence, thoughts = self._load()
        for path, rendered in (
            (self.evidence_path, self._render_md("Evidence", evidence)),
            (self.thoughts_path, self._render_md("Thoughts", thoughts)),
        ):
            if not path.exists() or path.read_text(encoding="utf-8") != rendered:
                write_text(path, rendered)

    def _load_state(
        self,
    ) -> tuple[
        list[dict[str, Any]], dict[str, EvidenceRecord], dict[str, ThoughtRecord]
    ]:
        try:
            stat = self.record_path.stat()
        except FileNotFoundError:
            stat = None
        cached = self._cache
        if (
            stat is not None
            and cached is not None
            and cached[0] == stat.st_mtime_ns
            and cached[1] == stat.st_size
        ):
            return cached[2], cached[3], cached[4]

        if stat is None:
            events = _parse_legacy_markdown(self.evidence_path, self.thoughts_path)
        else:
            with self.record_path.open("r", encoding="utf-8") as handle:
                events = [json.loads(line) for line in handle if line.strip()]
        evidence: dict[str, EvidenceRecord] = {}
        thoughts: dict[str, ThoughtRecord] = {}
        for event in events:
            _apply_event(event, evidence, thoughts)
        if stat is not None:
            self._cache = (stat.st_mtime_ns, stat.st_size, events, evidence, thoughts)
        return events, evidence, thoughts

    def _load(self) -> tuple[dict[str, EvidenceRecord], dict[str, ThoughtRecord]]:
        _, evidence, thoughts = self._load_state()
        return evidence, thoughts

    def _append_and_apply(
        self,
        event: dict[str, Any],
        evidence: dict[str, EvidenceRecord],
        thoughts: dict[str, ThoughtRecord],
    ) -> None:
        needs_newline = False
        if self.record_path.stat().st_size > 0:
            with self.record_path.open("rb") as probe:
                probe.seek(-1, os.SEEK_END)
                needs_newline = probe.read(1) != b"\n"
        line = (
            ("\n" if needs_newline else "")
            + json.dumps(event, ensure_ascii=False)
            + "\n"
        )
        prev_events = list(self._cache[2]) if self._cache is not None else None
        self._cache = None
        with self.record_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
        _apply_event(event, evidence, thoughts)
        if prev_events is not None:
            stat = self.record_path.stat()
            self._cache = (
                stat.st_mtime_ns,
                stat.st_size,
                [*prev_events, dict(event)],
                evidence,
                thoughts,
            )

    def _is_evidence_path(self, path: Path) -> bool:
        return Path(path).resolve() == self.evidence_path.resolve()

    def path_for(self, entry_id: str) -> Path:
        if not re.fullmatch(r"[ET]\d{3,}", entry_id):
            raise ValueError("Use an entry ID such as E001 or T001.")
        return self.evidence_path if entry_id.startswith("E") else self.thoughts_path

    @staticmethod
    def _next_entry_id(entries: dict[str, Any], prefix: str) -> str:
        return f"{prefix}{max((_entry_num(k) for k in entries), default=0) + 1:03d}"

    @classmethod
    def _render_body(cls, rec: EvidenceRecord | ThoughtRecord) -> str:
        if isinstance(rec, EvidenceRecord):
            inner = rec.text + (
                "\n\nSources: " + " · ".join(rec.sources) if rec.sources else ""
            )
            tail = ""
        else:
            inner = CITATION.sub(lambda match: cls.link(match[1]), rec.text)
            if rec.replaces:
                inner += "\n\nReplaces: " + " · ".join(
                    cls.link(key) for key in rec.replaces
                )
            tail = (
                f"Replaced by {cls.link(rec.replaced_by)}.\n\n"
                if rec.struck and rec.replaced_by
                else ""
            )
        if rec.struck:
            return f'\n<a id="{rec.id}"></a>\n\n<del>\n\n{inner}\n\n</del>\n\n{tail}'
        return f'\n<a id="{rec.id}"></a>\n\n{inner}\n\n'

    @classmethod
    def _render_md(
        cls,
        title: str,
        pool: dict[str, EvidenceRecord] | dict[str, ThoughtRecord],
        *,
        active_only: bool = False,
    ) -> str:
        return f"# {title}\n\n" + "".join(
            f"## {rec.id}\n{cls._render_body(rec)}"
            for rec in pool.values()
            if not (active_only and rec.struck)
        )

    def records(
        self,
    ) -> tuple[dict[str, EvidenceRecord], dict[str, ThoughtRecord]]:
        """Return defensive copies of structured evidence and thought records."""
        with self._lock:
            evidence, thoughts = self._load()
            return (
                {k: v.copy() for k, v in evidence.items()},
                {k: v.copy() for k, v in thoughts.items()},
            )

    def dependent_thoughts(self, entry_id: str) -> list[str]:
        """Return active thought IDs that cite ``entry_id``."""
        with self._lock:
            _, thoughts = self._load()
            return [
                rec.id
                for rec in thoughts.values()
                if not rec.struck and entry_id in rec.citations
            ]

    def entries(self, path: Path) -> dict[str, str]:
        with self._lock:
            evidence, thoughts = self._load()
            pool = evidence if self._is_evidence_path(path) else thoughts
            return {rec.id: self._render_body(rec) for rec in pool.values()}

    def entry(self, entry_id: str) -> str:
        entries = self.entries(self.path_for(entry_id))
        if entry_id not in entries:
            raise ValueError(f"Unknown entry: {entry_id}.")
        return entries[entry_id]

    def next_id(self, path: Path, prefix: str) -> str:
        with self._lock:
            evidence, thoughts = self._load()
            pool = evidence if self._is_evidence_path(path) else thoughts
            return self._next_entry_id(pool, prefix)

    def add_evidence(
        self, text: str, sources: list[str], *, session: str | None = None
    ) -> str:
        with self._lock:
            text = text.strip()
            if not text or len(text) > 250 or "\n" in text or "\r" in text:
                raise ValueError(
                    "Evidence must be one non-empty line, at most 250 characters excluding sources."
                )
            if re.search(r"\b[ET]\d{3,}\b", text) or re.search(
                r"\[[^\]]*\]\(|<[A-Za-z/!]|~~", text
            ):
                raise ValueError(
                    "Evidence must be plain factual text without citations, HTML, or strike markup."
                )
            if not sources or any(
                not isinstance(s, str) or not s.strip() or "\n" in s or "\r" in s
                for s in sources
            ):
                raise ValueError(
                    "Evidence needs at least one saved probe output or plot."
                )
            evidence, thoughts = self._load()
            entry_id = self._next_entry_id(evidence, "E")
            self._append_and_apply(
                {
                    "op": "add_evidence",
                    "id": entry_id,
                    "t": time.time(),
                    "session": session,
                    "text": text,
                    "sources": [s.strip() for s in sources],
                },
                evidence,
                thoughts,
            )
            write_text(self.evidence_path, self._render_md("Evidence", evidence))
            return entry_id

    def add_thought(
        self, text: str, replaces: list[str], *, session: str | None = None
    ) -> str:
        with self._lock:
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not text or ENTRY.search(text) or re.search(r"</?(?:del|a)\b|~~", text):
                raise ValueError(
                    "Thoughts need text; entry headers, anchors, and strike markup are managed automatically."
                )
            references = list(dict.fromkeys(CITATION.findall(text)))
            if not references:
                raise ValueError(
                    "Cite supporting evidence or thoughts using [E001] or [T001]."
                )
            evidence, thoughts = self._load()
            for reference in references:
                pool = (
                    evidence
                    if self.path_for(reference) == self.evidence_path
                    else thoughts
                )
                if reference not in pool:
                    raise ValueError(f"Unknown entry: {reference}.")
            replaces = list(dict.fromkeys(replaces))
            for old_id in replaces:
                if not old_id.startswith("T"):
                    raise ValueError(
                        "A replacement thought can only supersede thoughts. Use strike_evidence for evidence."
                    )
                self.path_for(old_id)
                if old_id not in thoughts:
                    raise ValueError(f"Unknown entry: {old_id}.")
                if thoughts[old_id].struck:
                    raise ValueError(f"{old_id} is already struck.")
            entry_id = self._next_entry_id(thoughts, "T")
            self._append_and_apply(
                {
                    "op": "add_thought",
                    "id": entry_id,
                    "t": time.time(),
                    "session": session,
                    "text": text,
                    "citations": references,
                    "replaces": replaces,
                },
                evidence,
                thoughts,
            )
            write_text(self.thoughts_path, self._render_md("Thoughts", thoughts))
            return entry_id

    def strike_evidence(self, entry_id: str, *, session: str | None = None):
        with self._lock:
            if not entry_id.startswith("E"):
                raise ValueError(
                    "Only evidence can be struck without a replacement thought."
                )
            self.path_for(entry_id)
            evidence, thoughts = self._load()
            if entry_id not in evidence:
                raise ValueError(f"Unknown entry: {entry_id}.")
            if evidence[entry_id].struck:
                raise ValueError(f"{entry_id} is already struck.")
            self._append_and_apply(
                {
                    "op": "strike_evidence",
                    "id": entry_id,
                    "t": time.time(),
                    "session": session,
                },
                evidence,
                thoughts,
            )
            write_text(self.evidence_path, self._render_md("Evidence", evidence))

    @staticmethod
    def link(entry_id: str) -> str:
        filename = "evidence.md" if entry_id.startswith("E") else "thoughts.md"
        return f"[{entry_id}]({filename}#{entry_id})"

    @classmethod
    def format_entry(cls, rec: EvidenceRecord | ThoughtRecord) -> str:
        """Render one record entry compactly without HTML anchors or Markdown link bloat."""
        if isinstance(rec, EvidenceRecord):
            sources = " · ".join(
                _compact_source(src) for src in rec.sources if src.strip()
            )
            suffix = f" [{sources}]" if sources else ""
            if rec.struck:
                return f"{rec.id} [STRUCK]: {rec.text}{suffix}"
            return f"{rec.id}: {rec.text}{suffix}"
        meta: list[str] = []
        if rec.struck:
            meta.append(
                f"STRUCK, replaced by {rec.replaced_by}"
                if rec.replaced_by
                else "STRUCK"
            )
        if rec.replaces:
            meta.append("replaces " + ", ".join(rec.replaces))
        header = f"### {rec.id}" + (f" ({'; '.join(meta)})" if meta else "")
        return f"{header}\n{rec.text}"

    @classmethod
    def _format_thought_page(
        cls, rec: ThoughtRecord, max_bytes: int | None, *, offset: int = 0
    ) -> str:
        heading = cls.format_entry(rec).split("\n", 1)[0] + "\n"
        remaining = rec.text[offset:]
        page = heading + remaining
        if max_bytes is None or len(page.encode("utf-8")) <= max_bytes:
            return page

        footer = (
            f'\n\n[Call read_record with ids=["{rec.id}"] and offset={{}} '
            "to continue this thought.]"
        )
        available = max_bytes - len(
            (heading + footer.format(len(rec.text))).encode("utf-8")
        )
        if available > 0:
            chunk = remaining.encode("utf-8")[:available].decode(
                "utf-8", errors="ignore"
            )
            if chunk:
                return heading + chunk + footer.format(offset + len(chunk))
        return _clip_utf8(page, max_bytes)

    @classmethod
    def _format_context_section(
        cls,
        title: str,
        pool: dict[str, EvidenceRecord] | dict[str, ThoughtRecord],
        *,
        mode: str,
        recent_limit: int,
        separator: str,
    ) -> str:
        if not pool:
            return f"# {title}\n\n(none)"
        all_ids = list(pool.keys())
        active = [rec for rec in pool.values() if not rec.struck]
        struck = [rec for rec in pool.values() if rec.struck]
        shown = active if mode == "all" else active[-recent_limit:]
        omitted_active = len(active) - len(shown)

        stats = f"{len(active)} active"
        if struck:
            stats += f", {len(struck)} struck"
        stats += f"; {_id_range(all_ids)}"
        if omitted_active > 0:
            missing_desc = "earlier or struck entries" if struck else "earlier entries"
            stats += (
                f"; showing latest {len(shown)} active — "
                f"call read_record for {missing_desc}"
            )
        elif struck:
            stats += " — call read_record to inspect struck entries"

        parts = [f"# {title}\n({stats})"]
        if shown:
            parts.append(separator.join(cls.format_entry(rec) for rec in shown))
        if struck:
            parts.append("Struck (invalid): " + ", ".join(rec.id for rec in struck))
        return "\n\n".join(parts)

    def format_context(
        self,
        mode: str = DEFAULT_RECORD_CONTEXT,
        *,
        recent_evidence: int = RECENT_EVIDENCE_LIMIT,
        recent_thoughts: int = RECENT_THOUGHTS_LIMIT,
    ) -> str:
        """Render the scientific record for model context under ``all``, ``recent``, or ``off``."""
        return self.context_snapshot(
            mode, recent_evidence=recent_evidence, recent_thoughts=recent_thoughts
        )[0]

    def context_snapshot(
        self,
        mode: str = DEFAULT_RECORD_CONTEXT,
        *,
        recent_evidence: int = RECENT_EVIDENCE_LIMIT,
        recent_thoughts: int = RECENT_THOUGHTS_LIMIT,
    ) -> tuple[str, int]:
        """Return model context and the event count from the same record snapshot."""
        if mode not in RECORD_CONTEXT_MODES:
            raise ValueError(
                "Choose 'all', 'recent', or 'off' for scientific record context."
            )
        with self._lock:
            events, evidence, thoughts = self._load_state()
            if mode == "off":
                summary = (
                    "Scientific record (not auto-loaded; call read_record to inspect entries):\n"
                    f"- Evidence: {_pool_summary('evidence', evidence)}\n"
                    f"- Thoughts: {_pool_summary('thoughts', thoughts)}\n"
                )
                return summary, len(events)
            ev_section = self._format_context_section(
                "Evidence",
                evidence,
                mode=mode,
                recent_limit=recent_evidence,
                separator="\n",
            )
            th_section = self._format_context_section(
                "Thoughts",
                thoughts,
                mode=mode,
                recent_limit=recent_thoughts,
                separator="\n\n",
            )
            return f"{ev_section}\n\n{th_section}\n", len(events)

    def query_record(
        self,
        *,
        ids: list[str] | None = None,
        kind: str = "all",
        query: str | None = None,
        from_id: str | None = None,
        to_id: str | None = None,
        cursor: str | None = None,
        tail: int | None = None,
        limit: int | None = None,
        include_struck: bool = False,
        max_bytes: int | None = None,
        offset: int | None = None,
    ) -> str:
        """Read or search scientific record entries with compact formatting and byte bounds."""
        if offset is not None and (ids is None or offset < 0):
            raise ValueError("offset requires one thought ID and must be >= 0.")
        with self._lock:
            evidence, thoughts = self._load()
            summary = (
                f"Scientific record: {_pool_summary('evidence', evidence)}; "
                f"{_pool_summary('thoughts', thoughts)}."
            )
            min_body_bytes = 128
            footer_reserve = 220

            if ids is not None:
                if not ids:
                    raise ValueError(
                        "Provide at least one entry ID in ids, or omit ids to filter."
                    )
                requested: list[str] = []
                for raw_id in ids:
                    cleaned = raw_id.strip()
                    self.path_for(cleaned)
                    if cleaned not in requested:
                        requested.append(cleaned)
                if offset is not None and (
                    len(requested) != 1 or not requested[0].startswith("T")
                ):
                    raise ValueError("offset requires exactly one thought ID in ids.")
                found: list[EvidenceRecord | ThoughtRecord] = []
                missing: list[str] = []
                for entry_id in requested:
                    pool = evidence if entry_id.startswith("E") else thoughts
                    if entry_id in pool:
                        found.append(pool[entry_id])
                    else:
                        missing.append(entry_id)
                header = summary
                if missing:
                    unknown = f"\nUnknown entries: {', '.join(missing)}."
                    if max_bytes is not None:
                        summary_bytes = len(summary.encode("utf-8"))
                        entries_reserve = (
                            min_body_bytes + footer_reserve + 2 if found else 0
                        )
                        if (
                            summary_bytes
                            + len(unknown.encode("utf-8"))
                            + entries_reserve
                            > max_bytes
                        ):
                            unknown = (
                                f"\nUnknown entries: {len(missing)} IDs. "
                                "Request fewer IDs to list them."
                            )
                    header += unknown
                if not found:
                    return _clip_utf8(header, max_bytes)
                header += "\n\n"
                if len(found) == 1 and isinstance(found[0], ThoughtRecord):
                    thought = found[0]
                    if offset is not None and offset >= len(thought.text):
                        raise ValueError(f"offset is past the end of {thought.id}.")
                    budget = (
                        None
                        if max_bytes is None
                        else max_bytes - len(header.encode("utf-8"))
                    )
                    page = self._format_thought_page(
                        thought, budget, offset=offset or 0
                    )
                    return _clip_utf8(header + page, max_bytes)
                rendered_entries = [self.format_entry(rec) for rec in found]
                complete = header + "\n\n".join(rendered_entries)
                if max_bytes is None or len(complete.encode("utf-8")) <= max_bytes:
                    return complete
                header_bytes = len(header.encode("utf-8"))
                body_budget = max(
                    min_body_bytes, max_bytes - header_bytes - footer_reserve
                )
                selected: list[str] = []
                used = 0
                for text in rendered_entries:
                    piece = ("\n\n" if selected else "") + text
                    piece_bytes = len(piece.encode("utf-8"))
                    if selected and used + piece_bytes > body_budget:
                        break
                    if not selected and piece_bytes > body_budget:
                        first = found[0]
                        selected.append(
                            self._format_thought_page(first, body_budget)
                            if isinstance(first, ThoughtRecord)
                            else _clip_utf8(text, body_budget)
                        )
                        break
                    selected.append(text)
                    used += piece_bytes
                body = "\n\n".join(selected)
                footer = ""
                if len(selected) < len(found):
                    remaining = [rec.id for rec in found[len(selected) :]]
                    shown_rem = ", ".join(remaining[:8])
                    if len(remaining) > 8:
                        shown_rem += f" (+{len(remaining) - 8} more)"
                    footer = (
                        f"\n\n[Showing {len(selected)} of {len(found)} requested entries. "
                        f"Remaining IDs: {shown_rem}.]"
                    )
                return _clip_utf8(header + body + footer, max_bytes)

            if kind not in ("all", "evidence", "thoughts"):
                raise ValueError("kind must be 'all', 'evidence', or 'thoughts'.")
            bound_prefix: str | None = None
            from_num: int | None = None
            to_num: int | None = None
            if from_id is not None:
                from_id = from_id.strip()
                self.path_for(from_id)
                bound_prefix = from_id[0]
                from_num = _entry_num(from_id)
            if to_id is not None:
                to_id = to_id.strip()
                self.path_for(to_id)
                if bound_prefix is not None and to_id[0] != bound_prefix:
                    raise ValueError(
                        "from_id and to_id must both be E IDs or both be T IDs."
                    )
                bound_prefix = to_id[0]
                to_num = _entry_num(to_id)
            if from_num is not None and to_num is not None and to_num < from_num:
                raise ValueError("to_id must be >= from_id.")
            if bound_prefix is not None:
                bound_kind = "evidence" if bound_prefix == "E" else "thoughts"
                if kind != "all" and kind != bound_kind:
                    raise ValueError(
                        f"{bound_kind} ID bounds cannot be used with kind='{kind}'."
                    )
                kind = bound_kind
            if tail is not None and tail < 1:
                raise ValueError("tail must be >= 1.")
            if limit is not None and limit < 1:
                raise ValueError("limit must be >= 1.")

            needle = query.strip().lower() if query and query.strip() else None

            def filter_pool(
                pool: dict[str, EvidenceRecord] | dict[str, ThoughtRecord],
            ) -> list[EvidenceRecord | ThoughtRecord]:
                matched: list[EvidenceRecord | ThoughtRecord] = []
                for rec in pool.values():
                    if not include_struck and rec.struck:
                        continue
                    num = _entry_num(rec.id)
                    if from_num is not None and num < from_num:
                        continue
                    if to_num is not None and num > to_num:
                        continue
                    if needle is not None:
                        haystack = f"{rec.id}\n{rec.text}"
                        if isinstance(rec, EvidenceRecord) and rec.sources:
                            haystack += "\n" + " ".join(
                                _compact_source(src) for src in rec.sources
                            )
                        if needle not in haystack.lower():
                            continue
                    matched.append(rec)
                if tail is not None:
                    matched = matched[-tail:]
                return matched

            items: list[tuple[str, EvidenceRecord | ThoughtRecord]] = []
            if kind in ("all", "evidence"):
                items.extend(("Evidence", rec) for rec in filter_pool(evidence))
            if kind in ("all", "thoughts"):
                items.extend(("Thoughts", rec) for rec in filter_pool(thoughts))
            if cursor is not None:
                cursor = cursor.strip()
                self.path_for(cursor)
                start = (cursor[0], _entry_num(cursor))
                items = [
                    (section, rec)
                    for section, rec in items
                    if (rec.id[0], _entry_num(rec.id)) >= start
                ]

            total_matched = len(items)
            if total_matched == 0:
                return _clip_utf8(f"{summary}\n\nNo matching entries.", max_bytes)

            effective_limit = (
                limit
                if limit is not None
                else (READ_RECORD_DEFAULT_LIMIT if tail is None else total_matched)
            )
            candidates = items[:effective_limit]

            header = summary + "\n\n"
            body_budget = (
                max_bytes - len(header.encode("utf-8"))
                if max_bytes is not None
                else None
            )
            output_parts: list[tuple[str, str, int]] = []
            used_bytes = 0
            current_section: str | None = None

            for section, rec in candidates:
                formatted = self.format_entry(rec)
                if section != current_section:
                    prefix = (
                        f"\n\n# {section}\n\n" if output_parts else f"# {section}\n\n"
                    )
                else:
                    prefix = "\n" if section == "Evidence" else "\n\n"
                chunk_bytes = len((prefix + formatted).encode("utf-8"))
                if (
                    body_budget is not None
                    and output_parts
                    and used_bytes + chunk_bytes > body_budget
                ):
                    break
                output_parts.append((prefix, formatted, chunk_bytes))
                used_bytes += chunk_bytes
                current_section = section

            if body_budget is not None:
                if len(output_parts) < total_matched:
                    body_budget = max(min_body_bytes, body_budget - footer_reserve)
                while len(output_parts) > 1 and used_bytes > body_budget:
                    used_bytes -= output_parts.pop()[2]
                if used_bytes > body_budget:
                    prefix, formatted, _ = output_parts[0]
                    rec = candidates[0][1]
                    avail = max(16, body_budget - len(prefix.encode("utf-8")))
                    formatted = (
                        self._format_thought_page(rec, avail)
                        if isinstance(rec, ThoughtRecord)
                        else _clip_utf8(formatted, avail)
                    )
                    output_parts[0] = (
                        prefix,
                        formatted,
                        len((prefix + formatted).encode("utf-8")),
                    )

            body = "".join(prefix + text for prefix, text, _ in output_parts)
            shown_count = len(output_parts)
            footer = ""
            if shown_count < total_matched:
                next_rec = items[shown_count][1]
                continuation = (
                    f'Call read_record again with the same filters and cursor="{next_rec.id}"'
                    if kind == "all"
                    else f'Call read_record with from_id="{next_rec.id}" and the same filters'
                )
                footer = (
                    f"\n\n[Showing {shown_count} of {total_matched} matching entries. "
                    f"{continuation} to continue.]"
                )
            return _clip_utf8(header + body + footer, max_bytes)

    def read(self, *, active_only: bool = False) -> str:
        with self._lock:
            evidence, thoughts = self._load()
            return (
                self._render_md("Evidence", evidence, active_only=active_only)
                + "\n"
                + self._render_md("Thoughts", thoughts, active_only=active_only)
            )

    def event_count(self) -> int:
        with self._lock:
            return len(self._load_state()[0])

    def read_since(self, event_offset: int) -> tuple[str, bool]:
        """Render entries added or struck at/after ``event_offset``; ``is_full`` when falling back."""
        with self._lock:
            events, evidence, thoughts = self._load_state()
            if event_offset < 0 or event_offset > len(events):
                return (
                    self._render_md("Evidence", evidence)
                    + "\n"
                    + self._render_md("Thoughts", thoughts),
                    True,
                )
            if event_offset == len(events):
                return "", False
            touched_evidence: set[str] = set()
            touched_thoughts: set[str] = set()
            for event in events[event_offset:]:
                op = event.get("op")
                entry_id = event.get("id")
                if op in ("add_evidence", "strike_evidence") and isinstance(
                    entry_id, str
                ):
                    touched_evidence.add(entry_id)
                elif op == "add_thought" and isinstance(entry_id, str):
                    touched_thoughts.add(entry_id)
                    for old_id in event.get("replaces") or []:
                        if isinstance(old_id, str):
                            touched_thoughts.add(old_id)
                elif op == "strike_thought" and isinstance(entry_id, str):
                    touched_thoughts.add(entry_id)
            sections: list[str] = []
            if touched_evidence:
                sub_ev = {k: v for k, v in evidence.items() if k in touched_evidence}
                if sub_ev:
                    sections.append(self._render_md("Evidence", sub_ev))
            if touched_thoughts:
                sub_th = {k: v for k, v in thoughts.items() if k in touched_thoughts}
                if sub_th:
                    sections.append(self._render_md("Thoughts", sub_th))
            return ("\n".join(sections), False) if sections else ("", False)


def migrate_workspace_notes(workspace_or_kb: Path) -> bool:
    """Migrate an existing workspace (or kb directory) from Markdown-only notes to record.jsonl."""
    path = Path(workspace_or_kb)
    kb_dir = (
        path / ".nocturnomath" / "kb" if (path / ".nocturnomath").is_dir() else path
    )
    if not kb_dir.is_dir():
        return False
    return ResearchNotes(kb_dir).migrated
