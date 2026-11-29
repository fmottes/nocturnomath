"""Google backend supporting direct Gemini HTTP API and local ``agy`` CLI."""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import tempfile
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from ..auth import ProviderAuth, ProviderId
from ..mcp_bridge import McpToolBridge
from ..tools import ToolSpec
from .base import (
    DEFAULT_TOOL_TIMEOUT_S,
    EFFORT_LEVELS,
    CompactResult,
    JsonMessageStream,
    JsonRpcClient,
    ModelSpec,
    SessionResumeError,
    SessionStarted,
    StderrCollector,
    TextBlockDone,
    TextDelta,
    TurnEvent,
    TurnResult,
    TurnStarted,
    context_usage_payload,
    find_cli_executables,
    is_int,
    managed_subprocess,
    resolve_cli_binary,
    rpc_error_message,
    write_json_line,
)
from .http import (
    compact_google_http,
    discover_google_http_models,
    reject_http_session_for_cli,
    run_google_http_turn,
)

logger = logging.getLogger("nocturnomath.backends.google")

AGY_CLI_NAME = "agy.exe" if sys.platform == "win32" else "agy"
DISCOVERY_TIMEOUT_S = 15.0
COMPACT_TIMEOUT_S = 600.0
AGY_PROMPT_MAX_BYTES = 160_000
AGY_TOOL_OUTPUT_MAX_BYTES = 8_000
_EFFORT_SUFFIX_RE = re.compile(rf"^(gemini-.+)-({'|'.join(EFFORT_LEVELS)})$")
_EFFORT_LABEL_RE = re.compile(r"\s*\((Low|Medium|High|XHigh|Max|Ultra)\)\s*$")
_AGY_EXECUTOR_ERROR_PREFIXES = (
    "⚠ agent executor error:",
    "⚠ failed to construct executor:",
)


def _is_missing_session_error(text: str) -> bool:
    lowered = text.lower()
    if any(
        marker in lowered
        for marker in (
            "failed to read session",
            "session not found",
            "unknown session",
            "no session found",
            "no such session",
        )
    ):
        return True
    return "does not exist" in lowered and "session" in lowered


def _extract_agy_executor_error(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if stripped.lower().startswith(_AGY_EXECUTOR_ERROR_PREFIXES):
        return stripped.removeprefix("⚠").strip()
    return None


def _usage_to_context(usage: Any, model: str | None) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    inp = usage.get("inputTokens")
    cached = usage.get("cachedReadTokens", 0)
    if is_int(inp) and inp >= 0:
        total = inp + (cached if is_int(cached) else 0)
        return context_usage_payload(total, None, model)
    return None


def _parse_available_commands(update: dict[str, Any]) -> set[str]:
    return {
        str(cmd.get("name"))
        for cmd in (update.get("availableCommands") or [])
        if isinstance(cmd, dict) and cmd.get("name")
    }


def _extract_message_chunk(update: dict[str, Any]) -> str | None:
    content = update.get("content") or {}
    chunk = content.get("text") if isinstance(content, dict) else None
    if not isinstance(chunk, str) or not chunk:
        return None
    err_text = _extract_agy_executor_error(chunk)
    if err_text is not None:
        raise RuntimeError(err_text)
    return chunk


def agy_cli_candidates() -> list[Path]:
    """Locate an installed Antigravity CLI (``agy``) on PATH."""
    return find_cli_executables(AGY_CLI_NAME)


def _parse_gemini_models(
    available_models: list[Any],
    *,
    current_model_id: str | None = None,
) -> tuple[list[ModelSpec], dict[tuple[str, str], str]]:
    grouped: dict[str, dict[str, Any]] = {}
    slug_map: dict[tuple[str, str], str] = {}
    for item in available_models:
        if not isinstance(item, dict):
            continue
        model_id = item.get("modelId")
        name = item.get("name") or model_id
        if not isinstance(model_id, str) or not model_id.startswith("gemini-"):
            continue
        match = _EFFORT_SUFFIX_RE.fullmatch(model_id)
        if match:
            base_id, effort = match.group(1), match.group(2)
            base_label = _EFFORT_LABEL_RE.sub("", str(name)).strip() or base_id
            slug_map[(base_id, effort)] = model_id
        else:
            base_id, effort = model_id, None
            base_label = str(name).strip() or base_id

        entry = grouped.setdefault(base_id, {"label": base_label, "efforts": []})
        if effort and effort in EFFORT_LEVELS and effort not in entry["efforts"]:
            entry["efforts"].append(effort)

    default_base: str | None = None
    if isinstance(current_model_id, str) and current_model_id.startswith("gemini-"):
        match = _EFFORT_SUFFIX_RE.fullmatch(current_model_id)
        default_base = match.group(1) if match else current_model_id
    if default_base not in grouped:
        default_base = None

    specs: list[ModelSpec] = []
    for index, (base_id, entry) in enumerate(grouped.items()):
        ordered_efforts = [e for e in EFFORT_LEVELS if e in entry["efforts"]]
        specs.append(
            ModelSpec(
                id=base_id,
                raw_id=base_id,
                provider="google",
                label=entry["label"],
                efforts=ordered_efforts,
                is_default=(
                    (base_id == default_base) if default_base else (index == 0)
                ),
            )
        )
    return specs, slug_map


def _mcp_server_entry(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "explore",
        "command": cfg["command"],
        "args": list(cfg.get("args") or ()),
        "env": [
            {"name": str(key), "value": str(value)}
            for key, value in (cfg.get("env") or {}).items()
        ],
    }


def _combine_system_prompt(base: str | None, extra: str | None = None) -> str | None:
    base_text = base if base and base.strip() else None
    extra_text = extra.strip() if extra and extra.strip() else None
    if base_text and extra_text:
        return f"{base_text.rstrip()}\n\n{extra_text}"
    return base_text or extra_text


class GoogleBackend:
    """Drive Google Gemini via direct HTTP REST API or the local ``agy acp`` server."""

    provider: ProviderId = "google"
    uses_compact_hook: bool = False
    accepts_context_prefix: bool = True

    def __init__(
        self,
        cli_path: Path | None = None,
        *,
        http_client_factory: Callable[..., Any] | None = None,
    ):
        self.cli_path = cli_path
        self._http_client_factory = http_client_factory
        self._http_model_info: dict[str, dict[str, Any]] = {}
        self.last_discovery_error: str | None = None
        self._slug_map: dict[tuple[str, str], str] = {}

    def _resolve_cli(self) -> Path:
        self.cli_path = resolve_cli_binary(
            self.cli_path,
            agy_cli_candidates,
            "Antigravity CLI (`agy`) was not found on PATH. Install agy or configure a Google Gemini API key.",
        )
        return self.cli_path

    def tool_output_max_bytes(self, auth: ProviderAuth) -> int | None:
        return None if auth.direct_api_key() is not None else AGY_TOOL_OUTPUT_MAX_BYTES

    @staticmethod
    async def _send(proc: asyncio.subprocess.Process, payload: dict[str, Any]) -> None:
        await write_json_line(proc, payload, "Antigravity ACP")

    def _rpc_client(
        self,
        proc: asyncio.subprocess.Process,
        messages: JsonMessageStream,
        stderr: StderrCollector | None = None,
        allowed_tools: set[str] | frozenset[str] = frozenset(),
    ) -> JsonRpcClient:
        return JsonRpcClient(
            proc,
            messages,
            stderr,
            label="Antigravity ACP",
            on_request=lambda msg: self._handle_request(proc, msg, allowed_tools),
        )

    def _discovery_commit(
        self,
        *,
        cli_path: Path | None = None,
        http_model_info: dict[str, dict[str, Any]] | None = None,
        slug_map: dict[tuple[str, str], str] | None = None,
        error: str | None = None,
    ) -> Callable[[], None]:
        info_copy = dict(http_model_info) if http_model_info else {}
        slugs_copy = dict(slug_map) if slug_map else {}

        def commit() -> None:
            self._http_model_info = dict(info_copy)
            self._slug_map = dict(slugs_copy)
            self.last_discovery_error = error
            if cli_path is not None:
                self.cli_path = cli_path

        return commit

    @asynccontextmanager
    async def _acp_session(
        self,
        cli_path: Path,
        auth: ProviderAuth,
        *,
        allowed_tools: set[str] | frozenset[str] = frozenset(),
    ) -> AsyncIterator[
        tuple[
            str,
            asyncio.subprocess.Process,
            StderrCollector,
            JsonMessageStream,
            JsonRpcClient,
        ]
    ]:
        with tempfile.TemporaryDirectory(
            prefix="nocturnomath-agy-cwd-", ignore_cleanup_errors=True
        ) as isolated_cwd:
            async with managed_subprocess(
                str(cli_path),
                "acp",
                "--include-default-customizations=false",
                cwd=isolated_cwd,
                env=auth.process_env(),
            ) as (proc, stderr):
                messages = JsonMessageStream(proc.stdout)
                client = self._rpc_client(proc, messages, stderr, allowed_tools)
                yield isolated_cwd, proc, stderr, messages, client

    async def _handle_request(
        self,
        proc: asyncio.subprocess.Process,
        msg: dict[str, Any],
        allowed_tools: set[str] | frozenset[str],
    ) -> None:
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "session/request_permission":
            tool_call = params.get("toolCall") or {}
            tool_name = str(tool_call.get("name") or "")
            options = params.get("options") or []
            allowed = tool_name in allowed_tools
            target_kinds = (
                ("allow_once", "allow_always")
                if allowed
                else ("reject_once", "reject_always")
            )
            chosen = next(
                (
                    opt.get("optionId")
                    for opt in options
                    if isinstance(opt, dict)
                    and opt.get("kind") in target_kinds
                    and isinstance(opt.get("optionId"), str)
                    and opt.get("optionId")
                ),
                None,
            )
            outcome = (
                {"outcome": "selected", "optionId": chosen}
                if chosen is not None
                else {"outcome": "cancelled"}
            )
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": outcome},
                },
            )
            return
        await self._send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unsupported method: {method}"},
            },
        )

    async def _initialize_acp(self, client: JsonRpcClient) -> None:
        await client.rpc("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    async def _open_session(
        self,
        client: JsonRpcClient,
        *,
        cwd: str,
        system_prompt: str | None,
        mcp_servers: list[dict[str, Any]],
        resume_session_id: str | None = None,
    ) -> str:
        meta: dict[str, Any] = {"disableBuiltInTools": True}
        if system_prompt:
            meta["antigravity"] = {"systemPrompt": {"append": system_prompt}}
        session_params: dict[str, Any] = {
            "cwd": cwd,
            "mcpServers": mcp_servers,
            "_meta": meta,
        }
        if resume_session_id:
            try:
                started = await client.rpc(
                    "session/resume",
                    {"sessionId": resume_session_id, **session_params},
                )
            except RuntimeError as exc:
                if _is_missing_session_error(str(exc)):
                    raise SessionResumeError(str(exc)) from exc
                raise
        else:
            started = await client.rpc("session/new", session_params)
        session_id = started.get("sessionId") or resume_session_id
        if not isinstance(session_id, str) or not session_id:
            raise RuntimeError("Antigravity ACP did not return a sessionId.")
        return session_id

    async def discover_models_staged(
        self, auth: ProviderAuth
    ) -> tuple[list[ModelSpec], Callable[[], None]]:
        api_key = auth.direct_api_key()
        if api_key is not None:
            specs, info, err = await discover_google_http_models(
                api_key, http_client_factory=self._http_client_factory
            )
            return specs, self._discovery_commit(http_model_info=info, error=err)

        candidates = agy_cli_candidates()
        if not candidates:
            return [], self._discovery_commit()
        for candidate in candidates:
            try:
                async with self._acp_session(candidate, auth) as (
                    isolated_cwd,
                    _proc,
                    _stderr,
                    _messages,
                    client,
                ):
                    async with asyncio.timeout(DISCOVERY_TIMEOUT_S):
                        await self._initialize_acp(client)
                        session_info = await client.rpc(
                            "session/new",
                            {
                                "cwd": isolated_cwd,
                                "mcpServers": [],
                                "_meta": {"disableBuiltInTools": True},
                            },
                        )
                        models_state = session_info.get("models") or {}
                        available = models_state.get("availableModels") or []
                        current_model_id = models_state.get("currentModelId")
                        specs, slug_map = _parse_gemini_models(
                            available, current_model_id=current_model_id
                        )
                        if specs:
                            return specs, self._discovery_commit(
                                cli_path=candidate, slug_map=slug_map
                            )
            except Exception as exc:
                logger.warning(
                    "Google Antigravity model discovery with %s failed: %s",
                    candidate,
                    exc,
                )
        return [], self._discovery_commit()

    async def discover_models(self, auth: ProviderAuth) -> list[ModelSpec]:
        specs, commit = await self.discover_models_staged(auth)
        commit()
        return specs

    async def _configure_model(
        self,
        client: JsonRpcClient,
        session_id: str,
        model: str,
        effort: str | None,
    ) -> None:
        slug = self._slug_map.get((model, effort or "")) or (
            f"{model}-{effort}" if effort else model
        )
        try:
            await client.rpc(
                "session/set_model",
                {"sessionId": session_id, "modelId": slug},
            )
            return
        except RuntimeError:
            pass
        await client.rpc(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": model},
        )
        if effort:
            await client.rpc(
                "session/set_config_option",
                {
                    "sessionId": session_id,
                    "configId": "thought_level",
                    "value": effort,
                },
            )

    async def _drain_setup_updates(
        self,
        proc: asyncio.subprocess.Process,
        messages: JsonMessageStream,
        allowed_tools: set[str] | frozenset[str] = frozenset(),
    ) -> set[str] | None:
        available_commands: set[str] | None = None

        def inspect(msg: dict[str, Any]) -> None:
            nonlocal available_commands
            if msg.get("method") != "session/update":
                return
            update = (msg.get("params") or {}).get("update") or {}
            if update.get("sessionUpdate") == "available_commands_update":
                available_commands = _parse_available_commands(update)

        for buffered in messages.drain_buffered():
            inspect(buffered)
        while True:
            try:
                msg = await messages.next_wire(timeout=0.02)
            except TimeoutError:
                break
            if msg is None:
                break
            if msg.get("id") is not None and "method" in msg:
                await self._handle_request(proc, msg, allowed_tools)
                continue
            inspect(msg)
        return available_commands

    async def run_turn(
        self,
        prompt: str,
        *,
        system_prompt: str,
        tools: Sequence[ToolSpec],
        workspace_path: Path,
        model: str,
        effort: str | None,
        auth: ProviderAuth,
        resume_session_id: str | None = None,
        tool_timeout_s: int = DEFAULT_TOOL_TIMEOUT_S,
        context_prefix: str = "",
    ) -> AsyncIterator[TurnEvent]:
        api_key = auth.direct_api_key()
        if api_key is not None:
            full_prompt = f"{context_prefix}{prompt}" if context_prefix else prompt
            async with aclosing(
                run_google_http_turn(
                    full_prompt,
                    api_key=api_key,
                    system_prompt=system_prompt,
                    tools=tools,
                    workspace_path=workspace_path,
                    model=model,
                    effort=effort,
                    resume_session_id=resume_session_id,
                    tool_timeout_s=tool_timeout_s,
                    model_info=self._http_model_info.get(model),
                    http_client_factory=self._http_client_factory,
                )
            ) as events:
                async for event in events:
                    yield event
            return
        reject_http_session_for_cli(resume_session_id)
        del tool_timeout_s
        cli_path = self._resolve_cli()
        allowed_tools = {
            name
            for spec in tools
            for name in (spec.name, f"mcp_explore_{spec.name}", f"explore/{spec.name}")
        }
        if resume_session_id is None:
            session_system_prompt = _combine_system_prompt(
                system_prompt, context_prefix
            )
            turn_prompt = prompt
        else:
            combined_prompt = f"{context_prefix}{prompt}" if context_prefix else prompt
            if (
                context_prefix.strip()
                and len(combined_prompt.encode("utf-8")) > AGY_PROMPT_MAX_BYTES
            ):
                raise SessionResumeError(
                    "Resumed Antigravity session context exceeds the prompt byte limit and must rebuild.",
                    user_message=(
                        "Rebuilt Antigravity session with the updated record and "
                        "transcript recap to stay within input size limits."
                    ),
                )
            session_system_prompt = None
            turn_prompt = combined_prompt
        async with McpToolBridge(tools) as bridge:
            mcp_servers = [_mcp_server_entry(bridge.stdio_server_config())]
            async with self._acp_session(
                cli_path, auth, allowed_tools=allowed_tools
            ) as (isolated_cwd, proc, stderr, messages, client):
                session_id = resume_session_id
                try:
                    await self._initialize_acp(client)
                    session_id = await self._open_session(
                        client,
                        cwd=isolated_cwd,
                        system_prompt=session_system_prompt,
                        mcp_servers=mcp_servers,
                        resume_session_id=resume_session_id,
                    )

                    await self._configure_model(client, session_id, model, effort)
                    await self._drain_setup_updates(proc, messages, allowed_tools)

                    prompt_req_id = await client.send_request(
                        "session/prompt",
                        {
                            "sessionId": session_id,
                            "prompt": [{"type": "text", "text": turn_prompt}],
                        },
                        disconnect_message="Antigravity ACP disconnected before receiving prompt.",
                    )
                    yield SessionStarted(
                        session_id,
                        system_context_persisted=(resume_session_id is None),
                    )

                    current_block: list[str] = []
                    last_context_usage: dict[str, Any] | None = None
                    prompt_done = False
                    emitted_turn_started = False

                    async for msg in messages:
                        if msg.get("id") is not None and "method" in msg:
                            await self._handle_request(proc, msg, allowed_tools)
                            continue
                        if msg.get("method") == "session/update":
                            update = (msg.get("params") or {}).get("update") or {}
                            kind = update.get("sessionUpdate")
                            if kind == "agent_thought_chunk":
                                if not emitted_turn_started:
                                    emitted_turn_started = True
                                    yield TurnStarted()
                            elif kind == "agent_message_chunk":
                                chunk = _extract_message_chunk(update)
                                if chunk:
                                    current_block.append(chunk)
                                    yield TextDelta(chunk)
                            elif kind == "tool_call":
                                if not emitted_turn_started:
                                    emitted_turn_started = True
                                    yield TurnStarted()
                                if current_block:
                                    yield TextBlockDone("".join(current_block))
                                    current_block.clear()
                            elif kind == "usage_update":
                                payload = context_usage_payload(
                                    update.get("used"),
                                    update.get("size"),
                                    model,
                                    min_used=1,
                                )
                                if payload is not None:
                                    last_context_usage = payload
                        elif msg.get("id") == prompt_req_id:
                            prompt_done = True
                            if "error" in msg and msg["error"] is not None:
                                raise RuntimeError(
                                    rpc_error_message(
                                        msg["error"],
                                        "Google Antigravity could not finish this turn.",
                                    )
                                )
                            if current_block:
                                yield TextBlockDone("".join(current_block))
                                current_block.clear()
                            result = msg.get("result") or {}
                            if result.get("stopReason") == "cancelled":
                                raise asyncio.CancelledError(
                                    "Google Antigravity turn was cancelled."
                                )
                            usage = result.get("usage")
                            if last_context_usage is None:
                                last_context_usage = _usage_to_context(usage, model)
                            yield TurnResult(
                                usage=usage if isinstance(usage, dict) else None,
                                context_usage=last_context_usage,
                                num_turns=1,
                            )
                            break

                    if not prompt_done:
                        detail = await stderr.text()
                        raise RuntimeError(
                            detail
                            or "Antigravity ACP disconnected before completing the turn."
                        )
                except (asyncio.CancelledError, GeneratorExit):
                    if session_id:
                        with suppress(Exception, TimeoutError):
                            await asyncio.wait_for(
                                self._send(
                                    proc,
                                    {
                                        "jsonrpc": "2.0",
                                        "method": "session/cancel",
                                        "params": {"sessionId": session_id},
                                    },
                                ),
                                timeout=0.5,
                            )
                    await bridge.cancel_in_flight()
                    raise

    async def compact(
        self,
        *,
        system_prompt: str,
        tools: Sequence[ToolSpec],
        workspace_path: Path,
        model: str | None,
        effort: str | None,
        auth: ProviderAuth,
        resume_session_id: str,
    ) -> CompactResult:
        api_key = auth.direct_api_key()
        if api_key is not None:
            return await compact_google_http(
                api_key=api_key,
                system_prompt=system_prompt,
                workspace_path=workspace_path,
                model=model,
                resume_session_id=resume_session_id,
                model_info_by_id=self._http_model_info,
                http_client_factory=self._http_client_factory,
            )
        reject_http_session_for_cli(resume_session_id)
        cli_path = self._resolve_cli()
        async with self._acp_session(cli_path, auth) as (
            isolated_cwd,
            proc,
            stderr,
            messages,
            client,
        ):
            context_usage: dict[str, Any] | None = None
            done = False
            unexpected_chunks: list[str] = []
            try:
                async with asyncio.timeout(COMPACT_TIMEOUT_S):
                    await self._initialize_acp(client)
                    await self._open_session(
                        client,
                        cwd=isolated_cwd,
                        system_prompt=None,
                        mcp_servers=[],
                        resume_session_id=resume_session_id,
                    )
                    if model:
                        await self._configure_model(
                            client, resume_session_id, model, effort
                        )
                    commands = await self._drain_setup_updates(proc, messages)
                    if commands is not None and "compact" not in commands:
                        raise RuntimeError(
                            "Antigravity ACP does not support /compact for this session."
                        )
                    req_id = await client.send_request(
                        "session/prompt",
                        {
                            "sessionId": resume_session_id,
                            "prompt": [{"type": "text", "text": "/compact"}],
                        },
                        disconnect_message="Antigravity ACP disconnected before compacting.",
                    )
                    async for msg in messages:
                        if msg.get("id") is not None and "method" in msg:
                            await self._handle_request(proc, msg, frozenset())
                            continue
                        if msg.get("method") == "session/update":
                            update = (msg.get("params") or {}).get("update") or {}
                            kind = update.get("sessionUpdate")
                            if kind == "available_commands_update":
                                commands = _parse_available_commands(update)
                                if "compact" not in commands:
                                    raise RuntimeError(
                                        "Antigravity ACP does not support /compact for this session."
                                    )
                            elif kind == "agent_message_chunk":
                                chunk = _extract_message_chunk(update)
                                if chunk and chunk.strip():
                                    unexpected_chunks.append(chunk.strip())
                            elif kind == "usage_update":
                                payload = context_usage_payload(
                                    update.get("used"),
                                    update.get("size"),
                                    model,
                                )
                                if payload is not None:
                                    context_usage = payload
                        elif msg.get("id") == req_id:
                            done = True
                            if "error" in msg and msg["error"] is not None:
                                raise RuntimeError(
                                    rpc_error_message(
                                        msg["error"],
                                        "Antigravity compaction failed.",
                                    )
                                )
                            if unexpected_chunks:
                                raise RuntimeError(" ".join(unexpected_chunks))
                            result = msg.get("result") or {}
                            if result.get("stopReason") == "cancelled":
                                raise asyncio.CancelledError(
                                    "Google Antigravity compaction was cancelled."
                                )
                            raw_usage = result.get("usage")
                            if context_usage is None:
                                context_usage = _usage_to_context(raw_usage, model)
                            if context_usage is None and not isinstance(
                                raw_usage, dict
                            ):
                                raise RuntimeError(
                                    "Antigravity did not confirm that compaction completed."
                                )
                            break
            except TimeoutError as exc:
                raise RuntimeError(
                    f"Google Antigravity compaction timed out after {int(COMPACT_TIMEOUT_S)}s."
                ) from exc
            if not done:
                detail = await stderr.text()
                raise RuntimeError(
                    detail or "Antigravity did not confirm that compaction completed."
                )
            return CompactResult(
                session_id=resume_session_id, context_usage=context_usage
            )
