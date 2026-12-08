import json

import pytest

from nocturnomath.compaction import scientific_record_context
from nocturnomath.notes import ResearchNotes, migrate_workspace_notes


@pytest.fixture
def notes(tmp_path):
    return ResearchNotes(tmp_path)


@pytest.mark.parametrize("has_record", [True, False])
def test_compaction_reads_notes_without_publishing_markdown(tmp_path, has_record):
    notes = ResearchNotes(tmp_path / ".nocturnomath" / "kb")
    notes.add_evidence("Initial measurement.", ["S001/P001/output.txt"])
    before = notes.evidence_path.read_bytes()
    if has_record:
        notes.strike_evidence("E001")
        notes.evidence_path.write_bytes(before)
    else:
        notes.record_path.unlink()

    context = scientific_record_context(tmp_path)

    assert ("Struck (invalid): E001" in context) == has_record
    assert ("Initial measurement." in context) != has_record
    assert notes.evidence_path.read_bytes() == before
    assert notes.record_path.exists() == has_record


def test_evidence_strike_preserves_original_and_numbering(notes):
    sources = ["[output](../sessions/S001/probes/P001/output.txt)"]
    notes.add_evidence("At x < 5, measured y = 3.", sources)
    original = notes.entry("E001")
    notes.strike_evidence("E001")
    struck = notes.entry("E001")
    assert "<del>" in struck and "</del>" in struck
    assert "At x < 5, measured y = 3." in struck
    assert sources[0] in struck
    assert "Replaced" not in struck
    assert notes.add_evidence("At x < 5, corrected y = 4.", sources) == "E002"
    assert original.strip().split("</a>")[1].strip() in struck
    reopened = ResearchNotes(notes.evidence_path.parent)
    assert reopened.add_evidence("At x = 6, y = 5.", sources) == "E003"


def test_thought_replacement_is_atomic_preserves_equations_and_links(notes):
    notes.add_evidence("The value is 3.", ["[output](output.txt)"])
    thought = "A linear relation could explain [E001].\n\n$$y = ax + b$$"
    assert notes.add_thought(thought, []) == "T001"
    before = notes.thoughts_path.read_text()
    with pytest.raises(ValueError):
        notes.add_thought("A correction to [T001].", ["T001", "T999"])
    assert notes.thoughts_path.read_text() == before
    assert (
        notes.add_thought(
            "[T001] assumed zero offset; [E001] does not establish that.", ["T001"]
        )
        == "T002"
    )
    old = notes.entry("T001")
    assert "<del>" in old and "$$y = ax + b$$" in old
    assert "[E001](evidence.md#E001)" in old
    assert "Replaced by [T002](thoughts.md#T002)" in old
    assert "Replaces: [T001](thoughts.md#T001)" in notes.entry("T002")
    assert "<del>" not in notes.entry("T002")
    # Historical references remain legal when discussing invalid evidence.
    notes.strike_evidence("E001")
    notes.add_thought("[E001] was invalid; [T002] therefore lacks support.", ["T002"])


def test_record_constraints_do_not_consume_ids(notes):
    for text, sources in [
        ("a" * 251, ["source"]),
        ("", ["source"]),
        ("See [T001].", ["source"]),
        ("Value = 3.", []),
    ]:
        with pytest.raises(ValueError):
            notes.add_evidence(text, sources)
    assert notes.add_evidence("a" * 250, ["source"]) == "E001"
    with pytest.raises(ValueError, match="Unknown entry"):
        notes.add_thought("Explains [E999].", [])
    assert notes.add_thought("[E001] needs interpretation.", []) == "T001"


def test_jsonl_is_append_only_tracks_provenance_citations_and_heals_markdown(notes):
    notes.add_evidence("Variance = 1.0.", ["[out](out.txt)"], session="S001")
    notes.add_thought("Consistent with unit noise [E001].", [], session="S001")
    lines_before = notes.record_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == 2

    notes.strike_evidence("E001", session="S002")
    lines_after = notes.record_path.read_text(encoding="utf-8").splitlines()
    assert lines_after[:2] == lines_before
    assert json.loads(lines_after[2])["op"] == "strike_evidence"
    assert json.loads(lines_after[2])["session"] == "S002"

    assert notes.dependent_thoughts("E001") == ["T001"]
    notes.add_thought(
        "Supersedes [T001] after [E001] was struck.", ["T001"], session="S002"
    )
    assert notes.dependent_thoughts("E001") == ["T002"]

    evidence, thoughts = notes.records()
    assert evidence["E001"].struck is True
    assert evidence["E001"].session == "S001"
    assert isinstance(evidence["E001"].t, float)
    assert thoughts["T001"].struck is True
    assert thoughts["T001"].replaced_by == "T002"
    assert thoughts["T002"].citations == ["T001", "E001"]
    assert thoughts["T002"].replaces == ["T001"]

    active_view = notes.read(active_only=True)
    assert "## E001" not in active_view
    assert "## T001" not in active_view
    assert "## T002" in active_view

    # Deleting rendered Markdown self-heals from record.jsonl on reopen.
    expected_evidence = notes.evidence_path.read_text(encoding="utf-8")
    expected_thoughts = notes.thoughts_path.read_text(encoding="utf-8")
    notes.evidence_path.unlink()
    notes.thoughts_path.unlink()
    reopened = ResearchNotes(notes.record_path.parent)
    assert reopened.evidence_path.read_text(encoding="utf-8") == expected_evidence
    assert reopened.thoughts_path.read_text(encoding="utf-8") == expected_thoughts


def test_legacy_markdown_workspace_migrates_losslessly_and_idempotently(tmp_path):
    kb = tmp_path / ".nocturnomath" / "kb"
    kb.mkdir(parents=True)

    legacy_evidence = (
        "# Evidence\n\n"
        "## E001\n\n"
        '<a id="E001"></a>\n\n'
        "<del>\n\n"
        "At x < 5, measured y = 3.\n\n"
        "Sources: [output](../sessions/S001/probes/P001/output.txt) · "
        "[plot](../sessions/S001/probes/P001/plot-1.png)\n\n"
        "</del>\n\n"
        "## E002\n\n"
        '<a id="E002"></a>\n\n'
        "At x < 5, corrected y = 4.\n\n"
        "Sources: [output](../sessions/S001/probes/P002/output.txt)\n\n"
    )
    legacy_thoughts = (
        "# Thoughts\n\n"
        "## T001\n\n"
        '<a id="T001"></a>\n\n'
        "<del>\n\n"
        "A linear relation explains [E001](evidence.md#E001).\n\n"
        "$$y = ax + b$$\n\n"
        "</del>\n\n"
        "Replaced by [T002](thoughts.md#T002).\n\n"
        "## T002\n\n"
        '<a id="T002"></a>\n\n'
        "<del>\n\n"
        "Revised using [E002](evidence.md#E002) after [T001](thoughts.md#T001).\n\n"
        "Replaces: [T001](thoughts.md#T001)\n\n"
        "</del>\n\n"
        "Replaced by [T003](thoughts.md#T003).\n\n"
        "## T003\n\n"
        '<a id="T003"></a>\n\n'
        "Final model grounded in [E002](evidence.md#E002).\n\n"
        "Replaces: [T002](thoughts.md#T002)\n\n"
    )
    (kb / "evidence.md").write_text(legacy_evidence, encoding="utf-8")
    (kb / "thoughts.md").write_text(legacy_thoughts, encoding="utf-8")

    assert migrate_workspace_notes(tmp_path) is True
    # Second call is a no-op because record.jsonl already exists.
    assert migrate_workspace_notes(tmp_path) is False

    migrated = ResearchNotes(kb)
    assert migrated.migrated is False
    assert migrated.record_path.is_file()
    # Rendered Markdown round-trips byte-for-byte.
    assert migrated.evidence_path.read_text(encoding="utf-8") == legacy_evidence
    assert migrated.thoughts_path.read_text(encoding="utf-8") == legacy_thoughts

    evidence, thoughts = migrated.records()
    assert evidence["E001"].struck is True
    assert len(evidence["E001"].sources) == 2
    assert evidence["E002"].struck is False
    assert thoughts["T001"].struck is True and thoughts["T001"].replaced_by == "T002"
    assert thoughts["T002"].struck is True and thoughts["T002"].replaced_by == "T003"
    assert thoughts["T003"].struck is False and thoughts["T003"].replaces == ["T002"]
    assert migrated.dependent_thoughts("E002") == ["T003"]
    assert migrated.dependent_thoughts("E001") == []

    # Numbering continues cleanly after migration.
    assert migrated.add_evidence("New measurement.", ["[out](out.txt)"]) == "E003"
    assert migrated.add_thought("Follow-up on [E003].", []) == "T004"


def test_edge_cases_defensive_copies_crlf_orphan_strike_and_missing_newline(tmp_path):
    # Non-existent target does not create directories.
    missing = tmp_path / "does-not-exist"
    assert migrate_workspace_notes(missing) is False
    assert not missing.exists()

    # CRLF legacy files + struck thought referencing a missing replacer stay struck.
    kb = tmp_path / "crlf_kb"
    kb.mkdir()
    (kb / "evidence.md").write_bytes(
        b'# Evidence\r\n\r\n## E001\r\n\r\n<a id="E001"></a>\r\n\r\n'
        b"Measured 7.\r\n\r\nSources: [out](out.txt)\r\n\r\n"
    )
    (kb / "thoughts.md").write_bytes(
        b'# Thoughts\r\n\r\n## T001\r\n\r\n<a id="T001"></a>\r\n\r\n'
        b"<del>\r\n\r\nEarly guess [E001](evidence.md#E001).\r\n\r\n</del>\r\n\r\n"
        b"Replaced by [T999](thoughts.md#T999).\r\n\r\n"
    )
    notes = ResearchNotes(kb)
    assert notes.migrated is True
    evidence, thoughts = notes.records()
    assert evidence["E001"].text == "Measured 7."
    assert thoughts["T001"].struck is True
    assert thoughts["T001"].replaced_by == "T999"

    # Mutating returned records does not corrupt internal cache.
    evidence["E001"].sources.append("MUTATED")
    thoughts["T001"].citations.append("MUTATED")
    fresh_evidence, fresh_thoughts = notes.records()
    assert "MUTATED" not in fresh_evidence["E001"].sources
    assert "MUTATED" not in fresh_thoughts["T001"].citations

    # Appending when record.jsonl lacks a trailing newline stays valid JSONL.
    raw = notes.record_path.read_text(encoding="utf-8").rstrip("\n")
    notes.record_path.write_text(raw, encoding="utf-8")
    assert notes.add_evidence("Second measurement.", ["[out](out.txt)"]) == "E002"
    lines = notes.record_path.read_text(encoding="utf-8").splitlines()
    assert all(json.loads(line)["op"] for line in lines)

    # CRLF fake headings in thoughts and blank/multiline sources in evidence are rejected.
    with pytest.raises(ValueError):
        notes.add_thought("Look at [E001]\r\n## T099\r\nFake header", [])
    with pytest.raises(ValueError):
        notes.add_evidence("Valid line.", ["ok", "bad\nline"])

    # Stale .md content heals on reopen even when mtime >= record.jsonl mtime.
    notes.evidence_path.write_text("# Evidence\n\ncorrupted\n", encoding="utf-8")
    reopened = ResearchNotes(kb)
    assert "## E002" in reopened.evidence_path.read_text(encoding="utf-8")


def test_notes_event_count_and_incremental_read_since(tmp_path):
    notes = ResearchNotes(tmp_path / "kb")
    assert notes.event_count() == 0
    assert notes.read_since(0) == ("", False)

    notes.add_evidence("First observation.", ["[s1](s1)"])
    assert "First observation." in notes.read_since(0)[0]
    assert notes.read_since(0)[1] is False
    notes.add_evidence("Second observation.", ["[s2](s2)"])
    notes.add_thought("Initial model [E001].", [])
    baseline = notes.event_count()
    assert baseline == 3
    assert notes.read_since(baseline) == ("", False)

    # Strike E001 and replace T001 with T002; E002 is untouched and must be omitted from delta.
    notes.strike_evidence("E001")
    notes.add_thought("Revised model [E002].", ["T001"])
    delta, is_full = notes.read_since(baseline)
    assert is_full is False
    assert "## E001" in delta and "<del>" in delta
    assert "## E002" not in delta
    assert "## T001" in delta and "Replaced by [T002]" in delta
    assert "## T002" in delta and "Revised model" in delta

    # Out-of-bounds offset falls back to full record safely.
    full_text, fallback_full = notes.read_since(999)
    assert fallback_full is True
    assert "## E002" in full_text


def test_format_context_modes_strip_boilerplate_and_bound_recent_and_off(tmp_path):
    notes = ResearchNotes(tmp_path / "kb")
    for idx in range(1, 26):
        notes.add_evidence(
            f"Observation {idx}.",
            [
                (
                    f"[S001/P{idx:03d}/output.txt](../sessions/S001/probes/P{idx:03d}/output.txt) "
                    f"([code](../sessions/S001/probes/P{idx:03d}/code.py), "
                    f"[run](../sessions/S001/probes/P{idx:03d}/probe.json))"
                )
            ],
        )
    notes.strike_evidence("E002")
    notes.strike_evidence("E024")
    for idx in range(1, 14):
        replaces = ["T001"] if idx == 2 else []
        notes.add_thought(f"Interpretation {idx} citing [E{idx:03d}].", replaces)

    full = notes.format_context("all")
    assert "<a id=" not in full
    assert "../sessions/" not in full
    assert "<del>" not in full
    assert "E001: Observation 1. [S001/P001/output.txt]" in full
    assert "Observation 2." not in full
    assert "Struck (invalid): E002, E024" in full
    assert "Interpretation 1 citing" not in full
    assert "### T002 (replaces T001)\nInterpretation 2 citing [E002]." in full
    assert "Struck (invalid): T001" in full

    recent = notes.format_context("recent", recent_evidence=5, recent_thoughts=3)
    assert "23 active, 2 struck; E001–E025; showing latest 5 active" in recent
    assert "Observation 1." not in recent
    assert "E019: Observation 19." not in recent
    assert "E020: Observation 20." in recent
    assert "E025: Observation 25." in recent
    assert "Observation 24." not in recent
    assert "Struck (invalid): E002, E024" in recent
    assert "12 active, 1 struck; T001–T013; showing latest 3 active" in recent
    assert "Interpretation 10 citing" not in recent
    assert "### T011\nInterpretation 11" in recent
    assert "### T013\nInterpretation 13" in recent
    assert "Struck (invalid): T001" in recent

    off = notes.format_context("off")
    assert "23 active evidence (2 struck; E001–E025)" in off
    assert "12 active thoughts (1 struck; T001–T013)" in off
    assert "Observation 25." not in off
    assert "Interpretation 13" not in off

    with pytest.raises(ValueError, match="all"):
        notes.format_context("bogus")


def test_query_record_lookup_search_ranges_tail_and_byte_pagination(tmp_path):
    notes = ResearchNotes(tmp_path / "kb")
    notes.add_evidence("Alpha temperature 4 K.", ["[S001/P001/output.txt](x)"])
    notes.add_evidence("Beta pressure 2 bar.", ["[S001/P002/output.txt](x)"])
    notes.add_evidence("Gamma temperature 8 K.", ["[S001/P003/output.txt](x)"])
    notes.strike_evidence("E001")
    notes.add_thought("Early alpha conjecture [E001].", [])
    notes.add_thought("Updated temperature model [E003].", ["T001"])

    # Exact lookup returns struck entries clearly marked and reports missing IDs.
    by_ids = notes.query_record(ids=["E001", "T001", "E999"])
    assert "Unknown entries: E999." in by_ids
    assert "E001 [STRUCK]: Alpha temperature 4 K. [S001/P001/output.txt]" in by_ids
    assert (
        "### T001 (STRUCK, replaced by T002)\nEarly alpha conjecture [E001]." in by_ids
    )

    # Case-insensitive query omits struck by default and includes when requested.
    active_search = notes.query_record(query="TEMPERATURE")
    assert "E001" not in active_search.split("\n\n", 1)[1]
    assert "E003: Gamma temperature 8 K." in active_search
    assert "### T002 (replaces T001)" in active_search

    with_struck = notes.query_record(query="alpha", include_struck=True)
    assert "E001 [STRUCK]: Alpha temperature 4 K." in with_struck
    assert "### T001 (STRUCK, replaced by T002)" in with_struck

    # ID bounds infer kind automatically and reject invalid combinations.
    bounded = notes.query_record(from_id="E002", to_id="E003")
    assert "E002: Beta pressure 2 bar." in bounded
    assert "E003: Gamma temperature 8 K." in bounded
    assert "# Thoughts" not in bounded

    with pytest.raises(ValueError, match="both be E IDs or both be T IDs"):
        notes.query_record(from_id="E001", to_id="T002")
    with pytest.raises(ValueError, match="to_id must be >= from_id"):
        notes.query_record(from_id="E003", to_id="E002")
    with pytest.raises(ValueError, match="cannot be used with kind='thoughts'"):
        notes.query_record(kind="thoughts", from_id="E001")

    # tail and byte pagination.
    tailed = notes.query_record(kind="evidence", tail=1)
    assert "E002" not in tailed.split("\n\n", 1)[1]
    assert "E003: Gamma temperature 8 K." in tailed

    for idx in range(4, 16):
        notes.add_evidence(
            f"Measurement {idx:02d} with extra padding details.", ["src"]
        )
    paged = notes.query_record(kind="evidence", max_bytes=450)
    assert len(paged.encode("utf-8")) <= 450
    assert 'Call read_record with from_id="' in paged
