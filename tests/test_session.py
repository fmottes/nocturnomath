import asyncio
import json
from dataclasses import dataclass
from typing import Any

import pytest
from conftest import FakeEnvironment, FakeKernel

from nocturnomath.auth import AuthStore
from nocturnomath.backends import (
    CompactionNotice,
    CompactResult,
    MessageUsage,
    ModelSpec,
    SessionResumeError,
    SessionStarted,
    TextBlockDone,
    TextDelta,
    TurnResult,
    TurnStarted,
)
from nocturnomath.session import ExplorationSession


@dataclass
class TurnCall:
    prompt: str
    system_prompt: str
    model: str
    effort: str | None
    auth: Any
    resume_session_id: str | None
    workspace_path: Any


class FakeBackend:
    def __init__(
        self,
        provider="anthropic",
        *,
        uses_compact_hook=True,
        session_id="sdk-session",
        events=None,
        compact_result=None,
        fail_turn=None,
        fail_compact=None,
    ):
        self.provider = provider
        self.uses_compact_hook = uses_compact_hook
        self.session_id = session_id
        self.custom_events = events
        self.compact_result = compact_result
        self.fail_turn = fail_turn
        self.fail_compact = fail_compact
        self.calls: list[TurnCall] = []
        self.compact_calls: list[dict[str, Any]] = []

    async def discover_models(self, auth):
        return [
            ModelSpec(id="test", raw_id="test", provider=self.provider, label="test")
        ]

    async def discover_models_staged(self, auth):
        return await self.discover_models(auth), lambda: None

    async def run_turn(
        self,
        prompt,
        *,
        system_prompt,
        tools,
        workspace_path,
        model,
        effort,
        auth,
        resume_session_id=None,
        tool_timeout_s=660,
    ):
        self.tool_timeout_s = tool_timeout_s
        self.calls.append(
            TurnCall(
                prompt=prompt,
                system_prompt=system_prompt,
                model=model,
                effort=effort,
                auth=auth,
                resume_session_id=resume_session_id,
                workspace_path=workspace_path,
            )
        )
        if self.fail_turn is not None:
            raise self.fail_turn
        if self.custom_events is not None:
            for item in self.custom_events:
                yield item
            return
        yield SessionStarted(self.session_id)
        yield TextDelta("ans")
        yield TextDelta("wer")
        yield TextBlockDone("answer")
        yield TurnResult()

    async def compact(
        self,
        *,
        system_prompt,
        tools,
        workspace_path,
        model,
        effort,
        auth,
        resume_session_id,
    ):
        self.compact_calls.append(
            {
                "system_prompt": system_prompt,
                "model": model,
                "effort": effort,
                "auth": auth,
                "resume_session_id": resume_session_id,
            }
        )
        if self.fail_compact is not None:
            raise self.fail_compact
        return self.compact_result or CompactResult(
            session_id=resume_session_id,
            context_usage={
                "used_tokens": 4200,
                "window_tokens": 200000,
                "model": "test",
            },
        )


def attach_backend(session, backend: FakeBackend, provider="anthropic"):
    session.backends[provider] = backend
    return backend


@pytest.mark.asyncio
async def test_compaction_is_recorded_and_reloads_scientific_record_when_needed(
    session,
):
    events = []
    session.subscribe(lambda event_type, payload: events.append(event_type))
    anthropic = attach_backend(
        session,
        FakeBackend(
            uses_compact_hook=True,
            events=[
                SessionStarted("sdk-session"),
                CompactionNotice(),
                TextBlockDone("continued"),
                TurnResult(),
            ],
        ),
        "anthropic",
    )
    await session.query("question")

    assert "context_compacted" in events
    assert any(
        record["kind"] == "compaction" for record in session.workspace.current_records()
    )
    assert not session._record_dirty
    assert anthropic.calls[-1].workspace_path == session.workspace_path

    # Non-hook providers (OpenAI / Google) mark the record dirty so the next turn
    # reloads evidence.md and thoughts.md explicitly.
    session.model = "gpt-5.6-sol"
    attach_backend(
        session,
        FakeBackend(
            provider="openai",
            uses_compact_hook=False,
            session_id="thr-1",
            events=[
                SessionStarted("thr-1"),
                CompactionNotice(),
                TextBlockDone("ok"),
                TurnResult(),
            ],
        ),
        "openai",
    )
    await session.query("next")
    assert session._record_dirty is True


@pytest.mark.asyncio
async def test_concurrent_updates_use_delivered_record_baseline_without_system_context(
    session,
):
    backend = attach_backend(session, FakeBackend(uses_compact_hook=False))
    notes = session.workspace.notes
    notes.add_evidence("Saved before the chat started.", ["source"])
    assert await session.query("First turn")
    assert "Saved before the chat started." in backend.calls[-1].prompt

    notes.add_evidence("New measurement from another explorer.", ["source"])
    session.mark_record_dirty()
    assert await session.query("Second turn")
    assert "New measurement from another explorer." in backend.calls[-1].prompt
    assert "Saved before the chat started." not in backend.calls[-1].prompt

    notes.strike_evidence("E001")
    session.mark_record_dirty()
    assert await session.query("Third turn")
    prompt = backend.calls[-1].prompt
    assert "## E001" in prompt and "<del>" in prompt
    assert "New measurement from another explorer." not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("automatic", [False, True])
async def test_claude_compaction_acknowledges_only_the_hook_snapshot(
    session, automatic
):
    notes = session.workspace.notes

    def shared_edit(text):
        notes.add_evidence(text, ["source"])
        session.mark_record_dirty()

    class HookBackend(FakeBackend):
        async def run_turn(self, prompt, **kwargs):
            if prompt == "Compact during turn":
                yield TurnStarted()
                shared_edit("Included by the hook.")
                snapshot = notes.event_count(), "all"
                shared_edit("Written after the hook snapshot.")
                yield CompactionNotice(record_reloaded=True, record_snapshot=snapshot)
                yield TurnResult()
            else:
                async for event in super().run_turn(prompt, **kwargs):
                    yield event

    backend = attach_backend(session, HookBackend())
    notes.add_evidence("Already known to the explorer.", ["source"])
    assert await session.query("First turn")
    if automatic:
        assert await session.query("Compact during turn")
        assert session._record_dirty
    else:
        shared_edit("Included by the hook.")
        backend.compact_result = CompactResult(
            session_id=backend.session_id,
            context_usage=None,
            record_reloaded=True,
            record_snapshot=(notes.event_count(), "all"),
        )
        await session.compact()
        assert not session._record_dirty

    assert await session.query("After compaction")
    prompt = backend.calls[-1].prompt
    assert "Already known to the explorer." not in prompt
    assert "Included by the hook." not in prompt
    assert ("Written after the hook snapshot." in prompt) == automatic


@pytest.mark.asyncio
async def test_manual_compaction_keeps_transcript_and_kernel_and_refreshes_usage(
    session,
):
    events = []
    session.subscribe(lambda event_type, payload: events.append((event_type, payload)))
    backend = attach_backend(session, FakeBackend())
    await session.query("original question")
    kernel = session.kernel
    await session.compact()

    assert backend.compact_calls[-1]["resume_session_id"] == "sdk-session"
    assert session.kernel is kernel
    assert session._sdk_session_id == "sdk-session"
    assert session.context_usage == {
        "used_tokens": 4200,
        "window_tokens": 200000,
        "model": "test",
    }
    records = session.workspace.current_records()
    assert [record["text"] for record in records if record["kind"] == "user"] == [
        "original question"
    ]
    assert any(record["kind"] == "compaction" for record in records)
    assert any(kind == "context_compacted" for kind, _ in events)
    assert events[-1][1]["status"] == "idle"


@pytest.mark.asyncio
async def test_manual_compaction_requires_context_and_confirmation(session):
    with pytest.raises(RuntimeError, match="no conversation context"):
        await session.compact()
    attach_backend(
        session,
        FakeBackend(fail_compact=RuntimeError("Claude did not confirm")),
    )
    await session.query("original question")
    with pytest.raises(RuntimeError, match="did not confirm"):
        await session.compact()
    assert not session.has_active_query()
    assert not any(
        record["kind"] == "compaction" for record in session.workspace.current_records()
    )


@pytest.mark.asyncio
async def test_manual_compaction_on_non_hook_backend_marks_record_dirty(session):
    session.model = "gpt-5.6-sol"
    openai = attach_backend(
        session,
        FakeBackend(
            provider="openai",
            uses_compact_hook=False,
            session_id="thr-1",
            compact_result=CompactResult(session_id="thr-1", context_usage=None),
        ),
        "openai",
    )
    await session.query("original question")
    await session.compact()

    assert session.context_usage is None
    assert session._record_dirty is True
    assert not session.has_active_query()
    assert any(
        record["kind"] == "compaction" for record in session.workspace.current_records()
    )
    session.workspace.notes.add_evidence("Temp = 4 K.", ["source"])
    await session.query("follow up")
    assert "Temp = 4 K." in openai.calls[-1].prompt


@pytest.mark.asyncio
async def test_context_usage_is_reported_and_restored_from_history(session):
    events = []
    session.subscribe(lambda event_type, payload: events.append((event_type, payload)))
    expected = {"used_tokens": 13500, "window_tokens": 200000, "model": "test"}
    attach_backend(
        session,
        FakeBackend(
            events=[
                SessionStarted("sdk-session"),
                TextBlockDone("answer"),
                TurnResult(context_usage=expected),
            ]
        ),
    )
    await session.query("question")

    assert session.context_usage == expected
    assert (
        next(
            payload["context_usage"]
            for event_type, payload in events
            if event_type == "context_usage_changed"
        )
        == expected
    )
    records = session.workspace.current_records()
    assert records[-1]["context_usage"] == expected

    session.start_new_transcript()
    assert session.context_usage is None
    resumed = session.resume_session("S001")
    assert resumed["context_usage"] == expected
    assert session.context_usage == expected


@pytest.mark.asyncio
async def test_query_streams_text_tracks_context_and_logs(session):
    events = []
    session.subscribe(lambda event_type, payload: events.append((event_type, payload)))
    backend = attach_backend(session, FakeBackend())
    await session.query("question")

    assert session._sdk_session_id == "sdk-session"
    call = backend.calls[-1]
    assert call.effort == "high"
    assert call.workspace_path == session.workspace_path
    assert [event_type for event_type, _ in events] == [
        "status_change",
        "assistant_delta",
        "assistant_delta",
        "assistant_text",
        "turn_complete",
        "status_change",
    ]
    payloads = dict(events)
    deltas = [
        payload["text"]
        for event_type, payload in events
        if event_type == "assistant_delta"
    ]
    assert deltas == ["ans", "wer"]
    assert payloads["assistant_text"]["text"] == "answer"
    assert payloads["turn_complete"]["full_text"] == "answer"
    records = session.workspace.read_transcript(session.transcript_path)
    assert [record["kind"] for record in records] == [
        "kernel_started",
        "user",
        "meta",
        "agent",
    ]
    assert [record["text"] for record in records if record["kind"] == "agent"] == [
        "answer"
    ]


@pytest.mark.asyncio
async def test_pending_probe_verdict_survives_next_message_and_resume(session):
    tools = {tool.name: tool for tool in session.tools}
    await tools["run"].handler({"code": "print(42)", "expected": "prints 42"})
    assert session._pending_verdict_probe_id == "S001/P001"

    backend = attach_backend(session, FakeBackend())
    await session.query("Continue")
    assert "S001/P001 still needs a verdict" in backend.calls[-1].prompt
    assert session._pending_verdict_probe_id == "S001/P001"
    blocked = await tools["run"].handler({"code": "print(43)", "expected": "prints 43"})
    assert blocked["is_error"]

    session.start_new_transcript()
    session.resume_session("S001")
    assert session._pending_verdict_probe_id == "S001/P001"
    await tools["verdict"].handler({"text": "The result matched."})
    session.start_new_transcript()
    session.resume_session("S001")
    assert session._pending_verdict is None


@pytest.mark.asyncio
async def test_batch_review_is_an_internal_turn_and_preserves_next_message_documents(
    session,
):
    session.log_transcript("user", text="Original question")
    session._track_session_id("original-sdk-session", "anthropic")
    session.workspace.save_document("input.md", "Selected for the next message", False)
    session.refresh_document_settings()
    session.set_document_included("input.md", True)
    events = []
    session.subscribe(lambda kind, payload: events.append((kind, payload)))

    backend = attach_backend(session, FakeBackend())
    await session.review_slurm("S001/P001")

    assert backend.calls[-1].resume_session_id == "original-sdk-session"
    assert "S001/P001" in backend.calls[-1].prompt
    assert "Selected for the next message" not in backend.calls[-1].prompt
    assert session._sent_documents == {}
    records = session.workspace.current_records()
    assert [record["text"] for record in records if record["kind"] == "user"] == [
        "Original question"
    ]
    assert any(
        record["kind"] == "slurm_review" and record["probe_id"] == "S001/P001"
        for record in records
    )
    assert any(kind == "slurm_review" for kind, _ in events)

    await session.query("Next user message")
    assert "Selected for the next message" in backend.calls[-1].prompt


@pytest.mark.asyncio
async def test_query_passes_selected_effort_to_backend(session):
    session.effort = "xhigh"
    backend = attach_backend(session, FakeBackend())
    await session.query("question")

    assert backend.calls[-1].effort == "xhigh"


@pytest.mark.asyncio
async def test_query_passes_selected_authentication_only_to_backend(session):
    session.auth = AuthStore()
    session.auth.set("anthropic", "api_key", "top-secret-key")
    backend = attach_backend(session, FakeBackend())
    await session.query("question")

    env = backend.calls[-1].auth.sdk_env()
    assert env["ANTHROPIC_API_KEY"] == "top-secret-key"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
    assert env["ANTHROPIC_AUTH_TOKEN"] == ""
    transcript = session.transcript_path.read_text()
    assert "top-secret-key" not in transcript


@pytest.mark.asyncio
async def test_switching_providers_mid_chat_keeps_kernel_and_recaps_history(session):
    anthropic = attach_backend(
        session, FakeBackend(provider="anthropic", session_id="ant-1"), "anthropic"
    )
    openai = attach_backend(
        session,
        FakeBackend(provider="openai", uses_compact_hook=False, session_id="oai-1"),
        "openai",
    )
    (session.workspace.documents_path / "notes.md").write_text("# Notes\nalpha = 1\n")

    restarts_before = session.kernel.restarts
    await session.query("first question")
    assert anthropic.calls[-1].resume_session_id is None
    assert "### notes.md" in anthropic.calls[-1].prompt

    # Same provider switches model while preserving the native session ID.
    session.model = "claude-sonnet-5-5"
    await session.query("same provider follow up")
    assert anthropic.calls[-1].model == "claude-sonnet-5-5"
    assert anthropic.calls[-1].resume_session_id == "ant-1"
    assert "first question" not in anthropic.calls[-1].prompt

    observation = "A later-invalidated measurement was 10 cm."
    entry_id = session.workspace.notes.add_evidence(
        observation, ["S001/P001/output.txt"]
    )
    session.log_transcript("evidence", entry_id=entry_id, text=observation)
    session.workspace.notes.strike_evidence(entry_id)
    session.set_record_context("off")

    # Switching to OpenAI mid-session keeps the live kernel, resets native session,
    # prepends a recap of earlier turns without duplicating the new message, and
    # re-sends active documents to the new provider.
    session.model = "gpt-5.6-sol"
    await session.query("cross provider question")
    assert session.kernel.restarts == restarts_before
    oai_call = openai.calls[-1]
    assert oai_call.resume_session_id is None
    assert (
        "live Jupyter kernel and its in-memory variables are still intact"
        in oai_call.prompt
    )
    assert "Me: first question" in oai_call.prompt
    assert "Me: same provider follow up" in oai_call.prompt
    assert oai_call.prompt.count("cross provider question") == 1
    assert "### notes.md" in oai_call.prompt
    assert "Recorded evidence E001 (current status: struck)." in oai_call.prompt
    assert observation not in oai_call.prompt

    # Subsequent turn on OpenAI resumes the OpenAI thread natively.
    await session.query("openai follow up")
    assert openai.calls[-1].resume_session_id == "oai-1"

    # Resuming S001 while an Anthropic model is selected still retains the saved
    # native OpenAI thread until the next message actually picks a backend.
    session.start_new_transcript()
    session.model = "claude-opus-5-5"
    resumed = session.resume_session("S001")
    assert resumed["context_restored"] is True
    assert session._sdk_session_id == "oai-1"
    assert session._resume_prefix is None

    # Switching back to OpenAI before sending uses that preserved native thread.
    session.model = "gpt-5.6-sol"
    await session.query("still native on openai")
    assert openai.calls[-1].resume_session_id == "oai-1"

    # Switching to Anthropic after resuming converts the preserved thread into a recap.
    session.start_new_transcript()
    session.model = "claude-opus-5-5"
    resumed_then_switch = session.resume_session("S001")
    assert resumed_then_switch["context_restored"] is True
    await session.query("switch after resume")
    assert anthropic.calls[-1].resume_session_id is None
    assert "Me: still native on openai" in anthropic.calls[-1].prompt


@pytest.mark.asyncio
async def test_active_query_guards_state_and_interrupts(session):
    blocker = asyncio.Event()
    task = asyncio.create_task(blocker.wait())
    session._current_task = task

    with pytest.raises(RuntimeError):
        session.reset_client_session()
    with pytest.raises(RuntimeError):
        session.set_workspace(session.workspace_path / "other")

    await session.interrupt()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_resume_reads_current_records_and_reuses_session_probe_folder(session):
    session.log_transcript("user", text="original investigation")
    session.log_transcript("meta", provider="anthropic", sdk_session_id="sdk-session")
    session.workspace.start_probe("print(3)", "3", "test")
    session.workspace.notes.add_evidence("Value = 3.", ["source"])
    session.reset_client_session()
    session.workspace.notes.strike_evidence("E001")
    resumed = session.resume_session("S001")
    assert resumed["id"] == "S001"
    assert session.workspace.start_probe("print(4)", "4", "test").name == "P002"
    backend = attach_backend(session, FakeBackend())
    await session.query("continue")
    assert "Struck (invalid): E001" in backend.calls[-1].prompt
    assert "Value = 3." not in backend.calls[-1].prompt


def test_resume_with_kernel_replays_recorded_probe_code_in_order(session):
    session.log_transcript("user", text="original investigation")
    session.log_transcript("probe_started", probe_id="S001/P001", code="x = 1")
    session.log_transcript("run", probe_id="S001/P001", code="x = 1")
    session.log_transcript("probe_started", probe_id="S001/P002", code="y = x + 1")
    session.reset_client_session()

    resumed = session.resume_session("S001", restore_kernel=True)

    assert session.kernel.executed_codes == ["x = 1", "y = x + 1"]
    assert resumed["kernel_restored"] is True
    assert resumed["probes_replayed"] == 2
    assert "replaying 2 stored probes" in session._kernel_notice
    records = session.workspace.read_transcript(session.transcript_path)
    assert sum(record["kind"] == "run" for record in records) == 1


@pytest.mark.asyncio
async def test_included_documents_are_sent_when_new_or_changed(session):
    documents = session.workspace.documents_path
    (documents / "inputs.md").write_text("# Inputs\n\nN = 10\n")
    (documents / "draft.md").write_text("# Draft\n")
    session.set_document_included("draft.md", False)

    backend = attach_backend(session, FakeBackend())
    await session.query("first")
    first = backend.calls[-1].prompt
    assert "### inputs.md\n\n# Inputs\n\nN = 10\n" in first
    assert "draft.md" not in first
    assert (
        first.index("# Evidence") < first.index("### inputs.md") < first.index("first")
    )

    await session.query("second")
    assert "inputs.md" not in backend.calls[-1].prompt
    (documents / "inputs.md").write_text("# Inputs\n\nN = 20\n")
    await session.query("third")
    third = backend.calls[-1].prompt
    assert "N = 20" in third and "N = 10" not in third

    session.set_documents_default(False)
    await session.query("fourth")
    assert "inputs.md" not in backend.calls[-1].prompt
    assert session.list_documents() == [
        {**item, "included": False} for item in session.workspace.list_documents()
    ]

    session.set_document_included("inputs.md", True)
    (documents / "inputs.md").write_text("# Inputs\n\nN = 30\n")
    await session.query("fifth")
    assert "N = 30" in backend.calls[-1].prompt
    await session.query("sixth")
    assert "inputs.md" not in backend.calls[-1].prompt


def test_document_selections_persist_per_workspace(session, tmp_path):
    from unittest.mock import patch

    session.workspace.save_document("inputs.md", "# Inputs")
    session.workspace.save_document("draft.md", "# Draft")
    session.set_document_included("draft.md", False)

    with (
        patch("nocturnomath.session.Kernel", FakeKernel),
        patch("nocturnomath.session.ResearchEnvironment", FakeEnvironment),
    ):
        another_session = ExplorationSession(session.workspace_path, model="test")
    assert {
        item["name"]: item["included"] for item in another_session.list_documents()
    } == {
        "draft.md": False,
        "inputs.md": True,
    }

    another_session.set_document_included("inputs.md", False)
    assert all(not item["included"] for item in session.list_documents())

    other_workspace = tmp_path / "other"
    session.set_workspace(other_workspace)
    session.workspace.save_document("draft.md", "# Other draft")
    assert session.list_documents()[0]["included"] is True
    session.set_workspace(another_session.workspace_path)
    assert all(not item["included"] for item in session.list_documents())

    session.delete_document("draft.md")
    assert "draft.md" not in session.workspace.read_config()["document_choices"]
    session.set_documents_default(True)
    assert session.workspace.read_config()["document_choices"] == {}
    assert session.list_documents()[0]["included"] is True


@pytest.mark.asyncio
async def test_nested_document_saved_by_tool_enters_next_message_context(session):
    save = next(tool for tool in session.tools if tool.name == "save_document")
    await save.handler(
        {"path": "reports/summary.md", "text": "# Summary", "replace_existing": False}
    )
    backend = attach_backend(session, FakeBackend())
    await session.query("Read the report")
    assert "### reports/summary.md\n\n# Summary\n" in backend.calls[-1].prompt
    await session.query("Continue")
    assert "### reports/summary.md" not in backend.calls[-1].prompt

    await save.handler(
        {
            "path": "reports/summary.md",
            "text": "# Updated",
            "replace_existing": True,
        }
    )
    await session.query("Continue again")
    assert "### reports/summary.md\n\n# Updated\n" in backend.calls[-1].prompt


@pytest.mark.asyncio
async def test_project_prompt_applies_to_next_query_without_resetting_context(session):
    backend = attach_backend(session, FakeBackend())
    await session.query("first")
    session_id = session._sdk_session_id
    session.set_exploration_prompt("Explore this project's data carefully.")
    await session.query("second")

    call = backend.calls[-1]
    assert call.resume_session_id == session_id
    assert call.system_prompt.startswith("Explore this project's data carefully.\n\n")
    assert "# Nocturnomath runtime contract" in call.system_prompt
    assert session.workspace.read_config()["exploration_prompt"] == (
        "Explore this project's data carefully."
    )


@pytest.mark.asyncio
async def test_document_context_is_retried_when_submission_fails(session):
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")

    attach_backend(session, FakeBackend(fail_turn=RuntimeError("send failed")))
    await session.query("first")
    assert session._sent_documents == {}

    backend = attach_backend(session, FakeBackend())
    await session.query("second")
    assert "### inputs.md\n\n# Inputs\n" in backend.calls[-1].prompt
    assert "# Evidence" in backend.calls[-1].prompt


@pytest.mark.asyncio
async def test_query_logs_usage_records(session):
    attach_backend(
        session,
        FakeBackend(
            events=[
                SessionStarted("sdk-session"),
                MessageUsage(
                    message_id="msg_1",
                    model="m",
                    usage={"input_tokens": 10, "output_tokens": 5},
                ),
                TextBlockDone("hi"),
                TurnResult(
                    total_cost_usd=0.01,
                    usage={"input_tokens": 10, "output_tokens": 5},
                    num_turns=1,
                ),
            ]
        ),
    )
    await session.query("hello")
    records = [
        json.loads(line) for line in session.transcript_path.read_text().splitlines()
    ]
    msg = [r for r in records if r["kind"] == "message_usage"]
    total = [r for r in records if r["kind"] == "usage"]
    assert len(msg) == 1 and msg[0]["message_id"] == "msg_1"
    assert msg[0]["usage"]["output_tokens"] == 5
    assert len(total) == 1 and total[0]["total_cost_usd"] == 0.01
    assert total[0]["num_turns"] == 1


@pytest.mark.asyncio
async def test_failed_turn_after_session_started_does_not_commit_prompt_state(session):
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")

    class EmitStartThenFailBackend(FakeBackend):
        async def run_turn(self, *args, **kwargs):
            yield SessionStarted("ephemeral-thread")
            raise RuntimeError("invalid model")

    attach_backend(session, EmitStartThenFailBackend())
    assert await session.query("first") is False
    assert session._sdk_session_id is None
    assert session._active_provider is None
    assert session._session_initialized is False
    assert session._sent_documents == {}
    assert session._kernel_notice != ""

    backend = attach_backend(session, FakeBackend(session_id="real-thread"))
    assert await session.query("second") is True
    assert session._sdk_session_id == "real-thread"
    assert "# Evidence" in backend.calls[-1].prompt
    assert "### inputs.md\n\n# Inputs\n" in backend.calls[-1].prompt


@pytest.mark.asyncio
async def test_stale_native_session_falls_back_to_recap_and_recovers(session):
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")
    session.model = "gpt-5.6-sol"

    class RecoveringBackend(FakeBackend):
        def __init__(self):
            super().__init__(provider="openai", uses_compact_hook=False)
            self.turn_num = 0

        async def run_turn(self, prompt, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            self.turn_num += 1
            if self.turn_num == 1:
                yield SessionStarted("stale-thread")
                yield TextBlockDone("first answer")
                yield TurnResult()
                return
            if kwargs.get("resume_session_id") == "stale-thread":
                raise SessionResumeError("Thread not found")
            yield SessionStarted("fresh-thread")
            yield TextBlockDone("recovered answer")
            yield TurnResult()

    backend = attach_backend(session, RecoveringBackend(), "openai")
    events: list[tuple[str, dict[str, Any]]] = []
    session.subscribe(lambda et, payload: events.append((et, payload)))
    assert await session.query("first question") is True
    assert session._sdk_session_id == "stale-thread"

    assert await session.query("follow up") is True
    assert len(backend.calls) == 3
    assert backend.calls[1].resume_session_id == "stale-thread"
    assert backend.calls[2].resume_session_id is None
    assert (
        "live Jupyter kernel and its in-memory variables are still intact"
        in backend.calls[2].prompt
    )
    assert "Me: first question" in backend.calls[2].prompt
    assert backend.calls[2].prompt.count("follow up") == 1
    assert "### inputs.md\n\n# Inputs\n" in backend.calls[2].prompt
    assert session._sdk_session_id == "fresh-thread"
    assert any(
        et == "system_message"
        and "rebuilt context from the saved transcript" in payload["text"]
        for et, payload in events
    )
    records = [
        json.loads(line) for line in session.transcript_path.read_text().splitlines()
    ]
    assert any(
        r.get("kind") == "meta"
        and r.get("context_rebuilt") is True
        and r.get("stale_sdk_session_id") == "stale-thread"
        for r in records
    )


@pytest.mark.asyncio
async def test_compact_omits_model_when_selected_model_belongs_to_another_provider(
    session,
):
    anthropic = attach_backend(
        session, FakeBackend(provider="anthropic", session_id="ant-1"), "anthropic"
    )
    await session.query("first")
    session.model = "gpt-5.6-sol"

    await session.compact()
    assert anthropic.compact_calls[-1]["model"] is None
    assert anthropic.compact_calls[-1]["effort"] is None


@pytest.mark.asyncio
async def test_tool_run_or_turn_started_before_failure_commits_thread_and_docs(
    session,
):
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")

    class ToolThenFailBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            yield SessionStarted("thread-via-tool")
            by_name = {spec.name: spec for spec in tools}
            await by_name["list_documents"].handler({})
            raise RuntimeError("interrupted mid-probe")

    backend = attach_backend(session, ToolThenFailBackend(provider="openai"), "openai")
    session.model = "gpt-5.6-sol"
    assert await session.query("run a tool first") is False
    assert session._sdk_session_id == "thread-via-tool"
    assert session._active_provider == "openai"
    assert "inputs.md" in session._sent_documents

    # Next turn resumes the committed thread without resending unchanged inputs.md.
    class TurnStartedThenFailBackend(FakeBackend):
        async def run_turn(self, prompt, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            yield TurnStarted()
            raise RuntimeError("aborted during reasoning")

    turn_started_backend = attach_backend(
        session, TurnStartedThenFailBackend(provider="openai"), "openai"
    )
    session._session_initialized = False
    assert await session.query("follow up") is False
    assert session._session_initialized is True
    assert turn_started_backend.calls[-1].resume_session_id == "thread-via-tool"
    assert "### inputs.md" not in turn_started_backend.calls[-1].prompt
    assert backend.calls[-1].resume_session_id is None


@pytest.mark.asyncio
async def test_concurrent_record_dirty_and_non_hook_compaction_reload_labels(session):
    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(FakeBackend):
        async def run_turn(self, prompt, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            started.set()
            await release.wait()
            yield SessionStarted("oai-1")
            yield TextBlockDone("ok")
            yield TurnResult()

    attach_backend(
        session, PausedBackend(provider="openai", uses_compact_hook=False), "openai"
    )
    session.model = "gpt-5.6-sol"
    task = asyncio.create_task(session.query("first turn"))
    await started.wait()
    # Another explorer modifies the shared record after first turn's prompt was built
    # but before the turn makes progress.
    session.workspace.notes.add_evidence("Observed later.", ["source"])
    session.mark_record_dirty()
    release.set()
    assert await task is True
    assert session._record_dirty is True

    backend2 = attach_backend(
        session, FakeBackend(provider="openai", uses_compact_hook=False), "openai"
    )
    session.timeout_s = 900
    await session.query("second turn")
    assert backend2.tool_timeout_s == 960
    assert (
        "The shared scientific record changed in another exploration."
        in backend2.calls[-1].prompt
    )
    assert "Observed later." in backend2.calls[-1].prompt

    events: list[tuple[str, dict[str, Any]]] = []
    session.subscribe(lambda et, payload: events.append((et, payload)))
    compacting_backend = attach_backend(
        session,
        FakeBackend(
            provider="openai",
            uses_compact_hook=False,
            events=[
                SessionStarted("oai-1"),
                CompactionNotice(),
                TextBlockDone("after compaction"),
                TurnResult(),
            ],
        ),
        "openai",
    )
    await session.query("trigger auto compact")
    compacted = [payload for et, payload in events if et == "context_compacted"]
    assert compacted and compacted[-1]["record_reloaded"] is False
    assert session._record_dirty is True

    await session.query("post compaction turn")
    assert "Conversation history was compacted." in compacting_backend.calls[-1].prompt
    assert (
        "The shared scientific record changed in another exploration."
        not in compacting_backend.calls[-1].prompt
    )


@pytest.mark.asyncio
async def test_steer_during_active_turn_delivers_before_second_probe_without_resending_initial_docs(
    session,
):
    (session.workspace.documents_path / "initial.md").write_text("# Initial\n")
    steered_texts = []

    class SteeredTurnBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            yield SessionStarted("sdk-session")
            by_name = {spec.name: spec for spec in tools}
            first_run = await by_name["run"].handler(
                {"code": "x = 1", "expected": "sets x"}
            )
            assert not first_run.get("is_error")
            verdict = await by_name["verdict"].handler({"text": "x was set"})
            assert not verdict.get("is_error")

            session.enqueue_prompt("Now multiply x by 2", mode="steer")
            session.workspace.create_document("Added", "Factor is 2")

            steered = await by_name["run"].handler(
                {"code": "print(x)", "expected": "1"}
            )
            assert not steered.get("is_error")
            steered_texts.append(steered["content"][0]["text"])

            third_run = await by_name["run"].handler(
                {"code": "print(x * 2)", "expected": "2"}
            )
            assert not third_run.get("is_error")
            assert "Probe S001/P002" in third_run["content"][0]["text"]
            await by_name["verdict"].handler({"text": "x * 2 was computed"})

            yield TextBlockDone("Done.")
            yield TurnResult()

    attach_backend(session, SteeredTurnBackend())
    assert await session.query("Start") is True
    assert len(steered_texts) == 1
    assert "Now multiply x by 2" in steered_texts[0]
    assert "Factor is 2" in steered_texts[0]
    assert "# Initial" not in steered_texts[0]
    assert session.kernel.executed_codes == ["x = 1", "print(x * 2)"]


@pytest.mark.asyncio
async def test_session_status_tracks_kernel_probing(session):
    session._is_busy = True
    await session.emit("status_change", status="thinking")
    assert session.status == "thinking"

    await session.emit("probe_start", probe_id="S001/P001", kernel_alive=True)
    assert session.status == "probing"

    await session.emit("probe_finish", probe_id="S001/P001", status="completed")
    assert session.status == "thinking"

    await session.emit("probe_start", probe_id="S001/P002", backend="slurm")
    assert session.status == "thinking"

    session._is_busy = False
    await session.emit("status_change", status="idle")
    assert session.status == "idle"


@pytest.mark.asyncio
async def test_query_snapshots_turn_model_effort_and_auth_across_concurrent_refresh(
    session,
):
    openai = attach_backend(session, FakeBackend(provider="openai"), "openai")
    anthropic = attach_backend(session, FakeBackend(provider="anthropic"), "anthropic")
    session.model_providers = {"gpt-5.6-sol": "openai", "claude-sonnet-5": "anthropic"}
    session.model_raw_ids = {
        "gpt-5.6-sol": "gpt-5.6-sol",
        "claude-sonnet-5": "claude-sonnet-5",
    }
    session.model = "gpt-5.6-sol"
    session.effort = "high"

    async def mutate_on_thinking(event_type, payload):
        if event_type == "status_change" and payload.get("status") == "thinking":
            session.auth.set("openai", "api_key", "sk-later")
            session.model = "claude-sonnet-5"
            session.effort = "low"
            session.model_providers = {"claude-sonnet-5": "anthropic"}
            session.model_raw_ids = {"claude-sonnet-5": "claude-sonnet-5"}

    session.subscribe(mutate_on_thinking)
    assert await session.query("run with snapshotted turn config") is True
    assert anthropic.calls == []
    assert len(openai.calls) == 1
    call = openai.calls[0]
    assert call.model == "gpt-5.6-sol"
    assert call.effort == "high"
    assert call.auth.method == "cli"


@pytest.mark.asyncio
async def test_recap_kernel_preserved_reflects_kernel_notice_and_provider_switch(
    session,
):
    anthropic = attach_backend(
        session,
        FakeBackend(provider="anthropic", session_id="ant-1"),
        "anthropic",
    )
    openai = attach_backend(
        session,
        FakeBackend(provider="openai", session_id="oai-1"),
        "openai",
    )
    session.model_providers = {"claude-sonnet-5": "anthropic", "gpt-5.6-sol": "openai"}
    session.model_raw_ids = {
        "claude-sonnet-5": "claude-sonnet-5",
        "gpt-5.6-sol": "gpt-5.6-sol",
    }
    session.model = "claude-sonnet-5"
    assert await session.query("first question") is True
    assert session._kernel_notice == ""

    # Switching providers while the kernel stayed live marks the kernel preserved.
    session.model = "gpt-5.6-sol"
    assert await session.query("switch while kernel live") is True
    assert (
        "The live Jupyter kernel and its in-memory variables are still intact"
        in openai.calls[-1].prompt
    )

    # After restarting the kernel, switching providers must NOT claim the kernel is intact.
    session.kernel.restart("manual restart")
    assert session._kernel_notice
    session.model = "claude-sonnet-5"
    assert await session.query("switch after restart") is True
    rebuild_prompt = anthropic.calls[-1].prompt
    assert (
        "The live Jupyter kernel and its in-memory variables are still intact"
        not in rebuild_prompt
    )
    assert "The kernel may no longer hold the state it had then" in rebuild_prompt


@pytest.mark.asyncio
async def test_failed_cross_provider_switch_preserves_thread_and_threadless_turn_rebuilds_context(
    session,
):
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")
    attach_backend(
        session,
        FakeBackend(provider="anthropic", session_id="ant-1"),
        "anthropic",
    )
    assert await session.query("first") is True
    assert session._sdk_session_id == "ant-1"
    assert session._active_provider == "anthropic"
    assert "inputs.md" in session._sent_documents

    # A switch that fails before the new provider accepts the turn leaves the
    # existing native thread, active provider, and sent documents intact.
    session.model = "gpt-5.6-sol"
    attach_backend(
        session,
        FakeBackend(provider="openai", fail_turn=RuntimeError("Codex unavailable")),
        "openai",
    )
    assert await session.query("unaccepted switch") is False
    assert session._sdk_session_id == "ant-1"
    assert session._active_provider == "anthropic"
    assert "inputs.md" in session._sent_documents

    # A switch that executes a tool before crashing without SessionStarted has no
    # native thread ID; the next turn rebuilds full context and documents.
    class ToolThenDisconnectBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            by_name = {spec.name: spec for spec in tools}
            await by_name["list_documents"].handler({})
            raise RuntimeError("disconnected before SessionStarted")
            yield TurnStarted()

    attach_backend(session, ToolThenDisconnectBackend(provider="openai"), "openai")
    assert await session.query("partial switch") is False
    assert session._sdk_session_id is None
    assert session._active_provider == "openai"

    working_openai = attach_backend(
        session,
        FakeBackend(provider="openai", session_id="oai-2"),
        "openai",
    )
    assert await session.query("follow up in memory") is True
    assert session._sdk_session_id == "oai-2"
    rebuilt_prompt = working_openai.calls[-1].prompt
    assert "# Evidence" in rebuilt_prompt
    assert "Me: first" in rebuilt_prompt
    assert "### inputs.md" in rebuilt_prompt


@pytest.mark.asyncio
async def test_mid_emit_cancellation_closes_backend_turn_generator(session):
    closed = False
    inside_emit = asyncio.Event()

    class GeneratorBackend(FakeBackend):
        async def run_turn(self, prompt, **kwargs):
            nonlocal closed
            try:
                yield SessionStarted("ant-gen")
                yield TextDelta("streaming")
                await asyncio.Event().wait()
            finally:
                closed = True

    attach_backend(session, GeneratorBackend(provider="anthropic"), "anthropic")

    async def block_on_delta(event_type, _payload):
        if event_type == "assistant_delta":
            inside_emit.set()
            await asyncio.Event().wait()

    session.subscribe(block_on_delta)
    task = asyncio.create_task(session.query("cancel inside emit"))
    session._current_task = task
    await asyncio.wait_for(inside_emit.wait(), timeout=2)
    await session.interrupt()
    assert closed is True


@pytest.mark.asyncio
async def test_resume_session_onto_pending_explorer_initializes_environment_record(
    tmp_path,
):
    from unittest.mock import patch

    from conftest import FakeEnvironment, FakeKernel

    with (
        patch("nocturnomath.session.Kernel", FakeKernel),
        patch("nocturnomath.session.ResearchEnvironment", FakeEnvironment),
    ):
        first = ExplorationSession(tmp_path, model="claude-sonnet-5")
        second = ExplorationSession(tmp_path, model="claude-sonnet-5")
        try:
            attach_backend(
                first, FakeBackend(provider="anthropic", session_id="s1"), "anthropic"
            )
            assert await first.query("create S001") is True
            assert first.workspace.session_id == "S001"

            # `second` still has tentative S001 (`session_pending=True`) and no environment_record.
            assert second.workspace.session_pending is True
            second.resume_session("S001", restore_kernel=False)
            assert hasattr(second, "environment_record")
            by_name = {spec.name: spec for spec in second.tools}
            res = await by_name["run"].handler(
                {"code": "print(1 + 1)", "expected": "prints 2"}
            )
            assert not res.get("is_error")
        finally:
            first.shutdown()
            second.shutdown()


@pytest.mark.asyncio
async def test_user_interrupt_during_kernel_probe_records_interrupted_status(session):
    import threading

    entered = threading.Event()
    interrupted = threading.Event()

    def slow_execute(_code, _timeout_s):
        session.kernel.busy = True
        entered.set()
        interrupted.wait(timeout=5)
        session.kernel.busy = False
        session.kernel.errored = True
        return "KeyboardInterrupt", [], None

    def mark_interrupt():
        interrupted.set()

    session.kernel.execute = slow_execute
    session.kernel.interrupt = mark_interrupt

    class SlowRunBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            yield SessionStarted("ant-int")
            by_name = {spec.name: spec for spec in tools}
            # Simulate a backend subprocess whose MCP call completes on kernel SIGINT
            # slightly before task cancellation reaches the tool handler.
            await by_name["run"].handler(
                {"code": "import time; time.sleep(10)", "expected": "finishes"}
            )
            await asyncio.Event().wait()

    attach_backend(session, SlowRunBackend(provider="anthropic"), "anthropic")
    task = asyncio.create_task(session.query("run slow probe"))
    session._current_task = task
    await asyncio.to_thread(entered.wait, 5)
    await session.interrupt()

    probe_meta = (
        session.workspace.sessions_path / "S001" / "probes" / "P001" / "probe.json"
    )
    assert '"status": "interrupted"' in probe_meta.read_text()


def test_install_packages_rejects_bare_string_argument(session):
    with pytest.raises(ValueError, match="package requirements"):
        session.install_packages("scipy")


@pytest.mark.asyncio
async def test_mid_turn_restart_kernel_tool_preserves_provider_switch_status(session):
    class RestartingBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            yield SessionStarted("ant-restart")
            by_name = {spec.name: spec for spec in tools}
            res = await by_name["restart_kernel"].handler({"reason": "fresh state"})
            assert not res.get("is_error")
            yield TextBlockDone("Kernel restarted cleanly.")
            yield TurnResult()

    attach_backend(session, RestartingBackend(provider="anthropic"), "anthropic")
    openai = attach_backend(
        session, FakeBackend(provider="openai", session_id="oai-2"), "openai"
    )
    session.model_providers = {"claude-test": "anthropic", "gpt-5.4": "openai"}
    session.model_raw_ids = {"claude-test": "claude-test", "gpt-5.4": "gpt-5.4"}

    session.model = "claude-test"
    await session.query("Restart the kernel and verify")
    assert session._kernel_notice == ""

    session.model = "gpt-5.4"
    await session.query("Continue on OpenAI")
    assert (
        "The live Jupyter kernel and its in-memory variables are still intact"
        in openai.calls[-1].prompt
    )


@pytest.mark.asyncio
async def test_interrupted_probe_not_resurrected_and_unsolicited_tool_cancel_spares_kernel(
    session,
):
    import threading

    from nocturnomath.backends import SessionResumeError

    entered = threading.Event()
    finish_exec = threading.Event()
    interrupts_called = 0

    def mark_interrupt():
        nonlocal interrupts_called
        interrupts_called += 1
        finish_exec.set()

    # 1. Interrupted probe with kernel.errored=False neither sets _pending_verdict
    # nor resurrects after a later probe's verdict or session resume.
    def race_execute(_code, _timeout_s):
        session.kernel.busy = True
        entered.set()
        finish_exec.wait(timeout=5)
        session.kernel.busy = False
        session.kernel.errored = False
        return "partial output", [], None

    session.kernel.execute = race_execute
    session.kernel.interrupt = mark_interrupt

    class InterruptRaceBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            yield SessionStarted("ant-1")
            by_name = {spec.name: spec for spec in tools}
            await by_name["run"].handler({"code": "x = 1", "expected": "x is 1"})
            await asyncio.Event().wait()

    attach_backend(session, InterruptRaceBackend(provider="anthropic"), "anthropic")
    task = asyncio.create_task(session.query("run interrupted"))
    session._current_task = task
    await asyncio.to_thread(entered.wait, 5)
    await session.interrupt()
    session._current_task = None
    assert session._pending_verdict is None

    # Complete a second probe and record its verdict; P001 must not come back.
    session.kernel.execute = lambda _c, _t: ("2\n", [], None)
    by_name = {spec.name: spec for spec in session.tools}
    await by_name["run"].handler({"code": "print(2)", "expected": "2"})
    assert session._pending_verdict_probe_id == "S001/P002"
    verdict_res = await by_name["verdict"].handler({"text": "Matched 2."})
    assert not verdict_res.get("is_error")
    assert session._pending_verdict is None
    resumed = session.resume_session("S001")
    assert resumed["context_restored"] is True
    assert session._pending_verdict is None

    # 2. Unsolicited MCP tool cancellation mid-turn (e.g. client 180s RPC timeout)
    # must NOT interrupt the kernel, and must save completed artifacts + pending verdict.
    entered.clear()
    finish_exec.clear()
    interrupts_called = 0

    def long_execute(_code, _timeout_s):
        session.kernel.busy = True
        entered.set()
        finish_exec.wait(timeout=5)
        session.kernel.busy = False
        session.kernel.errored = False
        return "49\n", [], None

    session.kernel.execute = long_execute

    class ClientTimeoutBackend(FakeBackend):
        async def run_turn(self, prompt, *, tools, **kwargs):
            yield SessionStarted("ant-1")
            tool_map = {spec.name: spec for spec in tools}
            tool_task = asyncio.create_task(
                tool_map["run"].handler({"code": "7**2", "expected": "49"})
            )
            await asyncio.to_thread(entered.wait, 5)
            tool_task.cancel()
            await asyncio.sleep(0.02)
            assert interrupts_called == 0
            finish_exec.set()
            with pytest.raises(asyncio.CancelledError):
                await tool_task
            yield TextBlockDone("Tool call timed out in client wrapper.")
            yield TurnResult()

    attach_backend(session, ClientTimeoutBackend(provider="anthropic"), "anthropic")
    busy_states = {}
    session.subscribe(
        lambda kind, payload: (
            busy_states.__setitem__("turn_complete", session.has_active_query())
            if kind == "turn_complete"
            else busy_states.__setitem__("idle", session.has_active_query())
            if kind == "status_change" and payload.get("status") == "idle"
            else None
        )
    )
    assert await session.query("run 4m probe") is True
    assert interrupts_called == 0
    assert busy_states == {"turn_complete": True, "idle": False}
    assert session._pending_verdict_probe_id == "S001/P003"
    p3_meta = json.loads(
        (
            session.workspace.sessions_path / "S001" / "probes" / "P003" / "probe.json"
        ).read_text()
    )
    assert p3_meta["status"] == "completed"

    # 3. Stale session during compact() persists context_rebuilt=True on disk.
    class StaleCompactBackend(FakeBackend):
        async def compact(self, **kwargs):
            raise SessionResumeError("missing session")

    attach_backend(session, StaleCompactBackend(provider="anthropic"), "anthropic")
    with pytest.raises(RuntimeError, match="no longer available"):
        await session.compact()
    resumed_after_stale = session.resume_session("S001")
    assert resumed_after_stale["context_restored"] is False
    assert session.can_compact is False


@pytest.mark.asyncio
async def test_session_splits_context_prefix_for_context_prefix_backend(session):
    session.workspace.notes.add_evidence("Temp = 4 K.", ["S000/P001/output.txt"])
    (session.workspace.documents_path / "inputs.md").write_text("# Inputs\n")

    class ContextPrefixBackend:
        provider = "google"
        uses_compact_hook = False
        accepts_context_prefix = True

        def __init__(self):
            self.calls: list[dict[str, Any]] = []

        async def discover_models(self, auth):
            return []

        async def discover_models_staged(self, auth):
            return [], lambda: None

        async def run_turn(
            self,
            prompt,
            *,
            system_prompt,
            tools,
            workspace_path,
            model,
            effort,
            auth,
            resume_session_id=None,
            tool_timeout_s=660,
            context_prefix="",
        ):
            self.calls.append(
                {
                    "prompt": prompt,
                    "context_prefix": context_prefix,
                    "resume_session_id": resume_session_id,
                    "system_prompt": system_prompt,
                }
            )
            if resume_session_id == "stale-agy":
                raise SessionResumeError("Session not found")
            yield SessionStarted("agy-live")
            yield TextBlockDone("ok")
            yield TurnResult()

    backend = ContextPrefixBackend()
    session.backends["google"] = backend
    session.model_providers = {"gemini-4-carbon": "google"}
    session.model_raw_ids = {"gemini-4-carbon": "gemini-4-carbon"}
    session.model = "gemini-4-carbon"

    # Turn 1: opening_notes + document go in context_prefix; prompt holds kernel notice + user_text.
    assert await session.query("first question") is True
    first = backend.calls[-1]
    assert "# Evidence" in first["context_prefix"]
    assert "Temp = 4 K." in first["context_prefix"]
    assert "### inputs.md\n\n# Inputs\n" in first["context_prefix"]
    assert "# Evidence" not in first["prompt"]
    assert "### inputs.md" not in first["prompt"]
    assert first["prompt"].endswith("first question")
    assert "Kernel " in first["prompt"]

    # Turn 2: simulate stale resume ID triggering SessionResumeError rebuild.
    session._sdk_session_id = "stale-agy"
    assert await session.query("second question") is True
    assert len(backend.calls) == 3
    rebuilt = backend.calls[-1]
    assert rebuilt["resume_session_id"] is None
    assert "# Evidence" in rebuilt["context_prefix"]
    assert "Me: first question" in rebuilt["context_prefix"]
    assert "### inputs.md\n\n# Inputs\n" in rebuilt["context_prefix"]
    assert rebuilt["prompt"] == "second question"


@pytest.mark.asyncio
async def test_google_acp_preserves_session_with_deltas_and_rebuilds_only_on_oversized_delta(
    session, tmp_path, monkeypatch
):
    import os
    import sys

    from nocturnomath.backends import GoogleBackend

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("nocturnomath.backends.google.AGY_PROMPT_MAX_BYTES", 600)

    log_path = tmp_path / "agy_session_flow.json"
    count_path = tmp_path / "agy_session_count.txt"
    fake_agy = tmp_path / "agy_flow"
    fake_agy.write_text(
        f"#!{sys.executable}\n"
        f"""
import json, os, sys
log_file = {str(log_path)!r}
count_file = {str(count_path)!r}
records = json.loads(open(log_file).read()) if os.path.exists(log_file) else []
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {{}}
    if method == "initialize":
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"protocolVersion": 1}}}}), flush=True)
    elif method == "session/new":
        idx = int(open(count_file).read()) + 1 if os.path.exists(count_file) else 1
        open(count_file, "w").write(str(idx))
        sid = f"agy-{{idx}}"
        records.append({{"method": method, "sessionId": sid, "meta": params.get("_meta")}})
        open(log_file, "w").write(json.dumps(records))
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": sid}}}}), flush=True)
    elif method == "session/resume":
        sid = params["sessionId"]
        records.append({{"method": method, "sessionId": sid, "meta": params.get("_meta")}})
        open(log_file, "w").write(json.dumps(records))
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": sid}}}}), flush=True)
    elif method == "session/set_model":
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}}), flush=True)
    elif method == "session/prompt":
        records.append({{"method": method, "sessionId": params["sessionId"], "text": params["prompt"][0]["text"]}})
        open(log_file, "w").write(json.dumps(records))
        print(json.dumps({{"jsonrpc": "2.0", "method": "session/update", "params": {{"sessionId": params["sessionId"], "update": {{"sessionUpdate": "agent_message_chunk", "content": {{"type": "text", "text": "ok"}}}}}}}}), flush=True)
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn", "usage": {{"inputTokens": 50}}}}}}), flush=True)
""",
        encoding="utf-8",
    )
    os.chmod(fake_agy, 0o755)

    session.workspace.notes.add_evidence("Temp = 4 K.", ["S000/P001/output.txt"])
    session.workspace.notes.add_evidence("Pressure = 1 bar.", ["S000/P002/output.txt"])
    (session.workspace.documents_path / "inputs.md").write_text(
        "# Inputs\n" + ("param = 1\n" * 80)
    )

    session.backends["google"] = GoogleBackend(cli_path=fake_agy)
    session.auth.set("google", "cli", None)
    session.model_providers = {"gemini-4-carbon": "google"}
    session.model_raw_ids = {"gemini-4-carbon": "gemini-4-carbon"}
    session.model = "gemini-4-carbon"

    system_messages: list[str] = []
    session.subscribe(
        lambda kind, payload: (
            system_messages.append(payload["text"])
            if kind == "system_message"
            else None
        )
    )

    # 1. Turn 1: fresh session/new carries >600B opening record + inputs.md in systemPrompt.append.
    assert await session.query("first") is True
    assert session._sdk_session_id == "agy-1"

    # 2. History resume with unchanged record + doc stays on agy-1 without resending either.
    resumed = session.resume_session(session.workspace.session_id)
    assert resumed["context_restored"] is True
    assert await session.query("after clean resume") is True
    assert session._sdk_session_id == "agy-1"
    assert system_messages == []

    # 3. Strike E001 then History resume: stays on agy-1, sends only E001 delta inline.
    session.workspace.notes.strike_evidence("E001")
    session.resume_session(session.workspace.session_id)
    assert await session.query("after strike resume") is True
    assert session._sdk_session_id == "agy-1"

    # 4. Add E003 then compact reload: stays on agy-1, sends only E001+E003 delta (not E002 or inputs.md).
    session.workspace.notes.add_evidence("Field = 2 T.", ["S000/P003/output.txt"])
    session.mark_record_dirty(reason="compaction")
    assert await session.query("after compact") is True
    assert session._sdk_session_id == "agy-1"
    assert system_messages == []

    # 5. Add oversized new document (>600B): triggers clean rebuild onto agy-2 via session/new.
    (session.workspace.documents_path / "huge.md").write_text("# Huge\n" + ("y" * 700))
    assert await session.query("with huge doc") is True
    assert session._sdk_session_id == "agy-2"
    assert any("input size limits" in msg for msg in system_messages)

    records = json.loads(log_path.read_text())
    resumes = [r for r in records if r["method"] == "session/resume"]
    assert [r["sessionId"] for r in resumes] == ["agy-1", "agy-1", "agy-1"]
    assert all("antigravity" not in r["meta"] for r in resumes)

    prompts = [r for r in records if r["method"] == "session/prompt"]
    assert [r["sessionId"] for r in prompts] == [
        "agy-1",
        "agy-1",
        "agy-1",
        "agy-1",
        "agy-2",
    ]
    assert "# Evidence" not in prompts[1]["text"]
    assert "inputs.md" not in prompts[1]["text"]
    assert "## E001" in prompts[2]["text"] and "<del>" in prompts[2]["text"]
    assert "## E002" not in prompts[2]["text"]
    assert "inputs.md" not in prompts[2]["text"]
    assert "## E003" in prompts[3]["text"] and "Field = 2 T." in prompts[3]["text"]
    assert "## E002" not in prompts[3]["text"]
    assert "inputs.md" not in prompts[3]["text"]
    assert prompts[4]["text"].endswith("with huge doc")

    news = [r for r in records if r["method"] == "session/new"]
    assert [r["sessionId"] for r in news] == ["agy-1", "agy-2"]
    rebuilt_sys = news[1]["meta"]["antigravity"]["systemPrompt"]["append"]
    assert "Field = 2 T." in rebuilt_sys
    assert "### huge.md" in rebuilt_sys
    assert "### inputs.md" in rebuilt_sys
    assert "Me: first" in rebuilt_sys


@pytest.mark.asyncio
async def test_steer_defers_oversized_updates_when_tool_output_capped(session):
    steered_texts: list[str] = []

    class CappedSteerBackend(FakeBackend):
        def tool_output_max_bytes(self, _auth):
            return 450

        async def run_turn(self, prompt, *, tools, **kwargs):
            self.calls.append(
                TurnCall(
                    prompt=prompt,
                    system_prompt=kwargs["system_prompt"],
                    model=kwargs["model"],
                    effort=kwargs["effort"],
                    auth=kwargs["auth"],
                    resume_session_id=kwargs.get("resume_session_id"),
                    workspace_path=kwargs["workspace_path"],
                )
            )
            yield SessionStarted("sdk-capped")
            if len(self.calls) == 1:
                by_name = {spec.name: spec for spec in tools}
                session.enqueue_prompt("Focus on the new report", mode="steer")
                session.workspace.create_document("BigReport", "B" * 800)
                steered = await by_name["run"].handler(
                    {"code": "x = 1", "expected": "1"}
                )
                assert not steered.get("is_error")
                steered_texts.append(steered["content"][0]["text"])
            yield TextBlockDone("ok")
            yield TurnResult()

    backend = attach_backend(session, CappedSteerBackend())
    assert await session.query("Start") is True
    assert len(steered_texts) == 1
    assert len(steered_texts[0].encode("utf-8")) <= 450
    assert "BigReport.md" in steered_texts[0]
    assert "read_document" in steered_texts[0]
    assert "BBBBBBBB" not in steered_texts[0]
    assert "Focus on the new report" in steered_texts[0]
    assert "BigReport.md" not in session._sent_documents

    # Next turn delivers the deferred document automatically in full.
    assert await session.query("Next turn") is True
    assert "### BigReport.md" in backend.calls[-1].prompt
    assert "B" * 800 in backend.calls[-1].prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_mode", "next_mode", "before_turn"),
    [
        ("all", "off", "compact"),
        ("all", "recent", "query"),
        ("recent", "off", "resume"),
    ],
)
async def test_google_rebuilds_persisted_context_when_record_loading_narrows(
    session, start_mode, next_mode, before_turn
):
    backend = attach_backend(
        session,
        FakeBackend(
            provider="google",
            uses_compact_hook=False,
            events=[
                SessionStarted("original", system_context_persisted=True),
                TurnResult(),
            ],
        ),
        "google",
    )
    session.auth.set("google", "cli", None)
    session.model_providers = {"test": "google"}
    session.set_record_context(start_mode)
    notes = session.workspace.notes
    for idx in range(1, 23):
        notes.add_evidence(
            f"Observation number {idx}.", [f"S001/P{idx:03d}/output.txt"]
        )

    assert await session.query("First turn")
    assert "Observation number 22." in backend.calls[-1].prompt
    session_id = session.workspace.session_id
    kernel_id = session.kernel_id
    restarts = session.kernel.restarts
    session.log_transcript("evidence", entry_id="E022", text="Observation number 22.")
    notes.strike_evidence("E022")
    session.set_record_context(next_mode)
    if before_turn == "compact":
        await session.compact()
        assert not backend.compact_calls
    elif before_turn == "resume":
        session.resume_session(session_id)

    backend.custom_events = [
        SessionStarted("rebuilt", system_context_persisted=True),
        TurnResult(),
    ]
    assert await session.query("Turn after narrowing")
    call = backend.calls[-1]
    assert call.resume_session_id is None
    assert (
        "live Jupyter kernel and its in-memory variables are still intact"
        in call.prompt
    )
    assert "Recorded evidence E022 (current status: struck)." in call.prompt
    assert "Observation number 22." not in call.prompt
    assert "Observation number 1." not in call.prompt
    assert ("Observation number 21." in call.prompt) == (next_mode == "recent")
    assert session.workspace.session_id == session_id
    assert session.kernel_id == kernel_id
    assert session.kernel.restarts == restarts

    backend.custom_events = [SessionStarted("rebuilt"), TurnResult()]
    assert await session.query("Turn with the same setting")
    assert backend.calls[-1].resume_session_id == "rebuilt"


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["after_compaction", "steer", "no_reload"])
async def test_google_remembers_record_loading_after_the_opening_turn(
    session, delivery
):
    class ReloadBackend(FakeBackend):
        steer_record = False
        steered_text = ""

        async def run_turn(self, prompt, **kwargs):
            async for event in super().run_turn(prompt, **kwargs):
                yield event
                if self.steer_record and isinstance(event, SessionStarted):
                    session.mark_record_dirty()
                    session.enqueue_prompt("Continue with the new record.")
                    result = await session.consume_steer_message()
                    self.steered_text = result["content"][0]["text"]

    backend = attach_backend(
        session,
        ReloadBackend(
            provider="google",
            uses_compact_hook=False,
            events=[
                SessionStarted("original", system_context_persisted=True),
                TurnResult(),
            ],
        ),
        "google",
    )
    session.auth.set("google", "cli", None)
    session.model_providers = {"test": "google"}
    session.set_record_context("off")
    observation = "The observation subject to revision."
    session.workspace.notes.add_evidence(observation, ["S001/P001/output.txt"])
    assert await session.query("Opening turn")
    assert observation not in backend.calls[-1].prompt
    kernel_id = session.kernel_id
    session_id = session.workspace.session_id

    session.set_record_context("all")
    backend.custom_events = [SessionStarted("original"), TurnResult()]
    if delivery == "after_compaction":
        await session.compact()
    backend.steer_record = delivery == "steer"
    assert await session.query("Turn with the wider setting")
    backend.steer_record = False
    assert backend.calls[-1].resume_session_id == "original"
    assert (observation in backend.calls[-1].prompt) == (delivery == "after_compaction")
    assert (observation in backend.steered_text) == (delivery == "steer")

    session.set_record_context("off")
    session.workspace.notes.strike_evidence("E001")
    session.resume_session(session_id)
    if delivery != "no_reload":
        backend.custom_events = [
            SessionStarted("rebuilt", system_context_persisted=True),
            TurnResult(),
        ]
    assert await session.query("Turn with the narrower setting")
    assert backend.calls[-1].resume_session_id == (
        "original" if delivery == "no_reload" else None
    )
    assert observation not in backend.calls[-1].prompt
    assert session.kernel_id == kernel_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["recent", "off"])
async def test_google_resume_only_resends_changed_documents_in_partial_modes(
    session, mode
):
    backend = attach_backend(
        session,
        FakeBackend(
            provider="google",
            events=[
                SessionStarted("native", system_context_persisted=True),
                TurnResult(),
            ],
        ),
        "google",
    )
    session.auth.set("google", "cli", None)
    session.model_providers = {"test": "google"}
    session.set_record_context(mode)
    documents = session.workspace.documents_path
    (documents / "Stable.md").write_text("Original document.")
    (documents / "Edited.md").write_text("Before editing.")

    assert await session.query("First turn")
    assert "Original document." in backend.calls[-1].prompt
    assert "Before editing." in backend.calls[-1].prompt
    (documents / "Edited.md").write_text("After editing.")
    session.resume_session(session.workspace.session_id)
    backend.custom_events = [SessionStarted("native"), TurnResult()]

    assert await session.query("Resumed turn")
    assert backend.calls[-1].resume_session_id == "native"
    assert "Original document." not in backend.calls[-1].prompt
    assert "After editing." in backend.calls[-1].prompt


@pytest.mark.asyncio
async def test_record_context_modes_apply_at_start_and_after_compaction(session):
    from nocturnomath.compaction import scientific_record_context

    for idx in range(1, 26):
        session.workspace.notes.add_evidence(
            f"Evidence item {idx:02d}.", [f"S001/P{idx:03d}/output.txt"]
        )
    session.workspace.notes.strike_evidence("E001")
    for idx in range(1, 14):
        replaces = ["T001"] if idx == 2 else []
        session.workspace.notes.add_thought(
            f"Thought item {idx:02d} citing [E{idx:03d}].", replaces
        )

    # Recent mode bounds both opening context and post-compaction reloads (hook and non-hook).
    assert session.set_record_context("recent") == "recent"
    assert session.workspace.read_config()["record_context"] == "recent"

    backend = attach_backend(
        session, FakeBackend(provider="openai", uses_compact_hook=False), "openai"
    )
    session.model = "gpt-5.6-sol"
    assert await session.query("first question") is True
    opening = backend.calls[-1].prompt
    assert "Evidence item 01." not in opening
    assert "Evidence item 05." not in opening
    assert "E006: Evidence item 06." in opening
    assert "E025: Evidence item 25." in opening
    assert "Thought item 01 citing" not in opening
    assert "Thought item 03 citing" not in opening
    assert "### T004\nThought item 04" in opening
    assert "### T013\nThought item 13" in opening

    session.workspace.notes.add_evidence("A new measurement.", ["S001/P026/output.txt"])
    session.workspace.notes.strike_evidence("E006")
    session.mark_record_dirty()
    assert await session.query("after the shared record changed") is True
    shared_update = backend.calls[-1].prompt
    assert "A new measurement." in shared_update
    assert "Struck (invalid): E001, E006" in shared_update
    assert "Evidence item 06." not in shared_update

    session.mark_record_dirty(reason="compaction")
    assert await session.query("after non-hook compact") is True
    reloaded = backend.calls[-1].prompt
    assert "Conversation history was compacted." in reloaded
    assert "Evidence item 05." not in reloaded
    assert "E025: Evidence item 25." in reloaded
    assert "Struck (invalid): E001, E006" in reloaded
    assert "Struck (invalid): T001" in reloaded
    assert "Thought item 03 citing" not in reloaded
    assert "### T013\nThought item 13" in reloaded

    hook_recent = scientific_record_context(session.workspace_path)
    assert "Evidence item 05." not in hook_recent
    assert "E025: Evidence item 25." in hook_recent
    assert "Struck (invalid): E001, E006" in hook_recent
    assert "Struck (invalid): T001" in hook_recent
    assert "Thought item 03 citing" not in hook_recent
    assert "### T013\nThought item 13" in hook_recent

    # Off mode omits all entry bodies at session start and after compaction.
    assert session.set_record_context("off") == "off"
    session.reset_client_session()
    session.model = "gpt-5.6-sol"
    assert await session.query("fresh in off mode") is True
    off_opening = backend.calls[-1].prompt
    assert "24 active evidence (2 struck; E001–E026)" in off_opening
    assert "12 active thoughts (1 struck; T001–T013)" in off_opening
    assert "Evidence item 25." not in off_opening
    assert "Thought item 13" not in off_opening

    session.mark_record_dirty(reason="compaction")
    assert await session.query("after compact in off mode") is True
    off_reloaded = backend.calls[-1].prompt
    assert "Conversation history was compacted." in off_reloaded
    assert "24 active evidence (2 struck; E001–E026)" in off_reloaded
    assert "Evidence item 25." not in off_reloaded

    hook_off = scientific_record_context(session.workspace_path)
    assert "24 active evidence (2 struck; E001–E026)" in hook_off
    assert "Evidence item 25." not in hook_off
    assert "Thought item 13" not in hook_off
