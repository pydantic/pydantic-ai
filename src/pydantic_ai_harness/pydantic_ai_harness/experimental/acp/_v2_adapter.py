"""Adapt a Pydantic AI agent to the Agent Client Protocol (ACP) v2 agent interface.

ACP v2 replaces synchronous prompt blocking with receipt-based turns (`session/prompt` returns a
`PromptResponse(message_id=...)` immediately while foreground work streams `state_update`,
`agent_message_chunk`, patch-based `tool_call_update`, and first-class `terminal_update` /
`terminal_output_chunk` notifications), and replaces `session/load` with `session/resume` +
`replay_from`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterable, Callable, Hashable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from inspect import isawaitable
from typing import Generic, Literal
from uuid import uuid4

import acp
import anyio
from acp import schema as v1_schema
from acp.experimental import v2
from acp.experimental.v2 import schema as v2_schema

from pydantic_ai import DeferredToolRequests, DeferredToolResults, ToolDenied, UsageLimitExceeded, capture_run_messages
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponsePart,
    ModelResponsePartDelta,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    repair_messages,
)
from pydantic_ai.models import KnownModelName, Model, known_model_names
from pydantic_ai.output import OutputDataT
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.experimental.acp._common import (
    DEFAULT_VERSION,
    MODEL_CONFIG_ID,
    TurnCancelled,
    apply_interrupted_turn,
    apply_permission_option,
    approval_scope,
    bound_title as _bound_title,
    cached_approval_decision,
    finish_reason_to_stop_reason,
    load_stored_session,
    needs_pending_downgrade,
    output_text as _output_text,
    persist_stored_session,
    raw_input as _raw_input,
    reject_unconfigured_mcp_servers,
    resolve_run_model,
    scan_approval_names,
    session_not_found,
    validate_external_tool_calls,
)
from pydantic_ai_harness.experimental.acp._permission import PermissionPolicy, default_permission_scope
from pydantic_ai_harness.experimental.acp._presentation import (
    ToolCallPresentation,
    ToolCallPresenter,
    absolutize,
    default_coding_presenter,
)
from pydantic_ai_harness.experimental.acp._serialize import (
    MAX_TEXT_UPDATE_BYTES,
    bounded_jsonable,
    chunk_text,
    jsonable,
)
from pydantic_ai_harness.experimental.acp._session import ACPSessionConfig
from pydantic_ai_harness.experimental.acp._store import SessionStore, StoredSession
from pydantic_ai_harness.experimental.acp._v2_content import (
    V2PromptContentBlock,
    V2ToolCallContent,
    chunk_terminal_bytes_base64,
    to_v2_mcp_capabilities,
    to_v2_prompt_capabilities,
    v1_locations_to_v2,
    v1_presentation_to_v2_content,
    v2_prompt_blocks_to_user_content,
)
from pydantic_ai_harness.experimental.acp._v2_session import (
    ACPv2Client,
    ACPv2Session,
    V2McpServers,
    V2SessionConfigFunc,
    V2SessionState,
)
from pydantic_ai_harness.permissions import approval_metadata
from pydantic_ai_harness.permissions._capability import person_only_request
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_harness.shell._limits import parse_exit_code

_logger = logging.getLogger(__name__)

_MAX_QUEUED_TURNS = 32
"""How many unfinished turns a session holds, the running one included."""

_MAX_QUEUED_PROMPT_BYTES = 64 * 1024 * 1024
"""The total prompt size of those turns. An idle session takes a prompt of any size."""


def _terminal_exit_code(
    tool_call_id: str,
    tool_name: str,
    status: str,
    raw_output: object,
    recorded: dict[str, int | None],
) -> int | None:
    """Return a known exit code for a terminal, or `None` when none was reported."""
    if tool_call_id in recorded:
        return recorded[tool_call_id]
    if status == 'completed' and isinstance(raw_output, str):
        return parse_exit_code(raw_output, default_zero=tool_name == 'run_command')
    return None


def _to_v2_usage(usage: RunUsage) -> v2_schema.Usage:
    """Map a Pydantic AI `RunUsage` to ACP v2's `Usage`."""
    return v2_schema.Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cached_read_tokens=usage.cache_read_tokens,
        cached_write_tokens=usage.cache_write_tokens,
    )


def _make_tool_call_update(
    tool_call_id: str,
    *,
    name: str | None = None,
    title: str | None = None,
    kind: v1_schema.ToolKind | None = None,
    status: Literal['pending', 'in_progress', 'paused', 'completed', 'failed', 'cancelled'] | None = None,
    content: Sequence[V2ToolCallContent] | None = None,
    locations: Sequence[v2_schema.ToolCallLocation] | None = None,
    raw_input: object = None,
    has_raw_input: bool = False,
    raw_output: object = None,
    has_raw_output: bool = False,
) -> v2_schema.SessionToolCallUpdate:
    """Build a patch-safe `SessionToolCallUpdate` containing only explicitly supplied fields."""
    update = v2_schema.SessionToolCallUpdate(tool_call_id=tool_call_id)
    if name is not None:
        update.name = name
    if title is not None:
        update.title = title
    if kind is not None:
        update.kind = kind
    if status is not None:
        update.status = status
    if content is not None:
        update.content = list(content)
    if locations is not None:
        update.locations = list(locations)
    if has_raw_input:
        update.raw_input = raw_input
    if has_raw_output:
        update.raw_output = raw_output
    return update


def _make_permission_tool_call(
    tool_call_id: str,
    *,
    name: str,
    title: str,
    kind: v1_schema.ToolKind,
    content: list[V2ToolCallContent] | None,
    locations: list[v2_schema.ToolCallLocation] | None,
    raw_input: object,
) -> v2_schema.ToolCallUpdate:
    """Build a patch-safe `ToolCallUpdate` for a v2 `ToolCallPermissionSubjectVariant`."""
    tool_call = v2_schema.ToolCallUpdate(tool_call_id=tool_call_id, name=name, title=title, kind=kind, status='pending')
    if content is not None:
        tool_call.content = content
    if locations is not None:
        tool_call.locations = locations
    if raw_input is not None:
        tool_call.raw_input = raw_input
    return tool_call


def _make_terminal_update(
    terminal_id: str,
    *,
    command: str | None = None,
    exit_status: v2_schema.TerminalExitStatus | None = None,
) -> v2_schema.SessionTerminalUpdate:
    """Build a patch-safe `SessionTerminalUpdate` containing only explicitly supplied fields."""
    update = v2_schema.SessionTerminalUpdate(terminal_id=terminal_id)
    if command is not None:
        update.command = command
    if exit_status is not None:
        update.exit_status = exit_status
    return update


def _sanitize_tool_call_update(update: v2_schema.SessionToolCallUpdate) -> v2_schema.SessionToolCallUpdate:
    data = update.model_dump(exclude_none=True)
    return v2_schema.SessionToolCallUpdate.model_validate(data)


def _sanitize_terminal_update(update: v2_schema.SessionTerminalUpdate) -> v2_schema.SessionTerminalUpdate:
    data = update.model_dump(exclude_none=True)
    return v2_schema.SessionTerminalUpdate.model_validate(data)


def _sanitize_replay_update(update: v2_schema.SessionUpdate) -> v2_schema.SessionUpdate:
    """Strip unset-turned-None fields on patch updates so replayed updates never clear prior fields.

    A durable `SessionStore` that serializes `StoredSession` with default Pydantic JSON dumping
    populates all optional fields as `None`, which puts them into `model_fields_set` on reload.
    Revalidating from `exclude_none=True` preserves ACP v2's omit-means-unchanged contract.
    """
    if isinstance(update, v2_schema.SessionToolCallUpdate):
        return _sanitize_tool_call_update(update)
    if isinstance(update, v2_schema.SessionTerminalUpdate):
        return _sanitize_terminal_update(update)
    return update


class _EchoAbandoned(Exception):
    """A second cancel gave a turn's prompt echo up; the echo task sends the cancelled `idle`."""


@dataclass(kw_only=True)
class _V2TurnState:
    """Per-turn state shared across stream handlers in a single ACP v2 foreground turn."""

    conn: ACPv2Client
    session_id: str
    cwd: str
    config_generation: int
    agent_message_id: str
    thought_message_id: str
    approval_names: frozenset[str]
    known_non_approval_names: frozenset[str] = frozenset()
    started: set[str] = field(default_factory=set[str])
    denied: set[str] = field(default_factory=set[str])
    resulted: set[str] = field(default_factory=set[str])
    calls_with_content: set[str] = field(default_factory=set[str])
    terminal_calls: set[str] = field(default_factory=set[str])
    terminal_commands: dict[str, str] = field(default_factory=dict[str, str])
    terminals_started: set[str] = field(default_factory=set[str])
    terminals_closed: set[str] = field(default_factory=set[str])
    streamed_terminal_calls: set[str] = field(default_factory=set[str])
    terminal_exit_codes: dict[str, int | None] = field(default_factory=dict[str, int | None])
    announced_status: dict[str, str] = field(default_factory=dict[str, str])
    updates: list[v2_schema.SessionUpdate] = field(default_factory=list[v2_schema.SessionUpdate])


@dataclass(frozen=True, kw_only=True)
class _V2ToolCallFields:
    """ACP v2 tool-call fields derived from `ToolCallPresenter`."""

    title: str
    kind: v1_schema.ToolKind | None
    content: list[V2ToolCallContent] | None
    locations: list[v2_schema.ToolCallLocation] | None
    # The unbounded presenter title when `_bound_title` shortened it, for the approval prompt (see v1).
    full_title: str | None = None


def _permission_content(
    turn: _V2TurnState, tool_call_id: str, fields: _V2ToolCallFields
) -> list[V2ToolCallContent] | None:
    """Attach bounded full command text to the approval prompt when an execute title was shortened, as v1 does."""
    if fields.content is not None or fields.kind != 'execute' or fields.full_title is None:
        return fields.content
    text = _output_text(fields.full_title)
    assert text is not None
    items: list[V2ToolCallContent] = [v2_schema.ContentToolCallContent(content=v2_schema.TextContentBlock(text=text))]
    if tool_call_id in turn.terminal_calls:
        items.append(v2_schema.TerminalToolCallContent(terminal_id=tool_call_id))
    return items


class PydanticAIACPv2Agent(Generic[AgentDepsT, OutputDataT]):
    """An ACP v2 agent backed by a Pydantic AI [`Agent`][pydantic_ai.Agent].

    Implements the `acp.experimental.v2.interfaces.Agent` protocol surface:

    - Receipt-based `session/prompt` returning `PromptResponse(message_id=...)` immediately while
      running the turn in the background and streaming `state_update`, `agent_message_chunk`,
      `agent_thought_chunk`, patch-based `tool_call_update`, and `terminal_update` /
      `terminal_output_chunk` notifications.
    - A live echo of the prompt under the receipt's `message_id` when its turn starts, as `user_message_chunk`
      updates, or a `user_message` without `content` for a non-text block too large to send.
    - Tool approvals via v2 `session/request_permission` with a `ToolCallPermissionSubjectVariant`
      (shell commands included, with the command in `raw_input`), with `requires_action` and
      `running` state transitions.
    - Session persistence and replay via `session/resume` with `replay_from` (`type='start'`) and
      `replay_complete`.
    - Model selection via `session/set_config_option` (`config_id='model'`).
    """

    def __init__(
        self,
        agent: AbstractAgent[AgentDepsT, OutputDataT],
        *,
        deps: AgentDepsT = None,
        name: str | None = None,
        version: str = DEFAULT_VERSION,
        session_config: V2SessionConfigFunc[AgentDepsT] | None = None,
        permission_policy: PermissionPolicy | None = None,
        prompt_capabilities: v1_schema.PromptCapabilities | v2_schema.PromptCapabilities | None = None,
        mcp_capabilities: v1_schema.McpCapabilities | v2_schema.McpCapabilities | None = None,
        tool_presenter: ToolCallPresenter | None = None,
        session_store: SessionStore | None = None,
        models: Sequence[KnownModelName | str] | Literal['all'] | None = None,
        model_resolver: Callable[[str], Model | str] | None = None,
        usage_limits: UsageLimits | None = None,
    ) -> None:
        """Build the ACP v2 adapter.

        Args:
            agent: The Pydantic AI agent to expose. Its model, tools, and instructions are used as-is.
            deps: Dependencies passed to every agent run when `session_config` is not given.
            name: Name advertised to the client. Defaults to the agent's name, then `'pydantic-ai-agent'`.
            version: Version advertised to the client.
            session_config: Optional factory called once per session with the client's
                [`ACPv2Session`][pydantic_ai_harness.experimental.acp.ACPv2Session] setup (its `cwd`,
                MCP servers, and v2 capabilities; ACP v2 has no client fs/terminal RPCs). Returns an
                [`ACPSessionConfig`][pydantic_ai_harness.experimental.acp.ACPSessionConfig]. May be
                sync or async.
            permission_policy: Optional function deciding the scope under which an "always
                allow"/"always reject" decision is remembered. Defaults to the exact call (tool
                name plus arguments).
            prompt_capabilities: Prompt content the agent advertises support for. Accepts either
                ACP v1 `acp.schema.PromptCapabilities` or v2 `acp.experimental.v2.schema.PromptCapabilities`.
                Defaults to text-only.
            mcp_capabilities: MCP transports the agent advertises support for. Accepts either ACP v1
                `acp.schema.McpCapabilities` or v2 `acp.experimental.v2.schema.McpCapabilities`, and
                requires a `session_config` that connects the MCP servers. When `mcp_capabilities` is
                `None` or a v1 model and `session_config` is set, `session.mcp.stdio` is advertised
                automatically for v1 parity; pass an explicit v2 `McpCapabilities` to control every
                transport marker directly.
            tool_presenter: Maps a tool call to its rich presentation (`kind`, file `locations`, and
                diffs, rendered as git patches in ACP v2). Defaults to
                [`default_coding_presenter`][pydantic_ai_harness.experimental.acp.default_coding_presenter].
            session_store: Optional [`SessionStore`][pydantic_ai_harness.experimental.acp.SessionStore]
                enabling durable `session/resume` and transcript replay (`v2_updates`) across
                restarts or connections. Without a store, resident sessions on the current
                connection can still resume with transcript replay (including an in-flight turn's
                updates), while unknown ids fail with resource-not-found.
            models: Optional models the client may switch between with the `model` session config
                option (`config_id='model'`). The first is each session's default. Pass `'all'` to
                offer every model `KnownModelName` lists. Defaults to `None`.
            model_resolver: Optional hook mapping an advertised model id to the `Model` (or model
                string) used for that run. Defaults to identity.
            usage_limits: Optional per-run ceilings (`request_limit`, `tool_calls_limit`, token
                limits) applied to each approval-to-approval run segment. An exceeded limit ends the
                turn with `max_tokens`/`max_turn_requests` on the terminal `idle` `state_update`.
                By default, no request limit is applied.
        """
        self._agent = agent
        self._deps = deps
        self._name = name or agent.name or 'pydantic-ai-agent'
        self._version = version
        self._session_config = session_config
        self._permission_policy = permission_policy or default_permission_scope
        self._prompt_capabilities = to_v2_prompt_capabilities(prompt_capabilities)
        if mcp_capabilities is not None and session_config is None:
            raise ValueError('mcp_capabilities requires a session_config that connects the MCP servers')
        self._mcp_capabilities = to_v2_mcp_capabilities(mcp_capabilities, has_session_config=session_config is not None)
        self._tool_presenter = tool_presenter or default_coding_presenter
        self._session_store = session_store
        self._models: tuple[str, ...] = known_model_names() if models == 'all' else tuple(models) if models else ()
        self._model_resolver = model_resolver
        self._usage_limits = usage_limits if usage_limits is not None else UsageLimits(request_limit=None)
        self._client_capabilities: v2_schema.ClientCapabilities | None = None
        self._conn: ACPv2Client | None = None
        self._sessions: dict[str, V2SessionState[AgentDepsT]] = {}

    def on_connect(self, conn: ACPv2Client) -> None:
        """Capture the outbound v2 connection used to stream updates and request permission."""
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        info: v2_schema.Implementation,
        capabilities: v2_schema.ClientCapabilities | None = None,
        **kwargs: object,
    ) -> v2_schema.InitializeResponse:
        """Negotiate ACP v2 and advertise the agent's capabilities."""
        self._client_capabilities = capabilities
        session_caps = v2_schema.SessionCapabilities()
        if self._prompt_capabilities is not None:
            session_caps.prompt = self._prompt_capabilities
        if self._mcp_capabilities is not None:
            session_caps.mcp = self._mcp_capabilities
        return v2_schema.InitializeResponse(
            protocol_version=v2.PROTOCOL_VERSION,
            info=v2_schema.Implementation(name=self._name, version=self._version),
            capabilities=v2_schema.AgentCapabilities(session=session_caps),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: V2McpServers = None,
        system_prompt: v2_schema.SystemPrompt | None = None,
        config_options: list[
            v2_schema.InitialIdConfigOption | v2_schema.InitialBooleanConfigOption | v2_schema.OtherInitialConfigOption
        ]
        | None = None,
        **kwargs: object,
    ) -> v2_schema.NewSessionResponse:
        """Start a new ACP v2 session with an empty conversation history."""
        session_id = uuid4().hex
        config = await self._build_config(session_id, cwd, mcp_servers)
        default_model = self._models[0] if self._models else None
        state = V2SessionState(session_id=session_id, config=config, cwd=cwd, model=default_model)
        self._sessions[session_id] = state
        await self._persist(state)
        options = self._model_config_options(state.model)
        if options is not None:
            return v2_schema.NewSessionResponse(session_id=session_id, config_options=options)
        return v2_schema.NewSessionResponse(session_id=session_id)

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: V2McpServers = None,
        replay_from: v2_schema.ReplayFromStartVariant | v2_schema.OtherReplayFrom | None = None,
        system_prompt: v2_schema.SystemPrompt | None = None,
        config_options: list[
            v2_schema.InitialIdConfigOption | v2_schema.InitialBooleanConfigOption | v2_schema.OtherInitialConfigOption
        ]
        | None = None,
        **kwargs: object,
    ) -> v2_schema.ResumeSessionResponse:
        """Reopen a stored or resident session, optionally replaying its stored v2 transcript.

        An in-flight resident turn is preserved rather than cancelled. Every successful resume emits
        the session's current `state_update` snapshot (after any requested replay) before returning.
        """
        assert self._conn is not None, 'resume_session called before on_connect()'
        if replay_from is not None and not isinstance(replay_from, v2_schema.ReplayFromStartVariant):
            raise acp.RequestError.invalid_params(
                {'replay_from': replay_from.type, 'reason': 'unsupported replay cursor'}
            )
        state = await self._load_resumed_state(session_id, cwd, mcp_servers)
        self._sessions[session_id] = state
        # A turn inserts its prompt under this lock, so the replay holds that prompt whole or not at all,
        # and no live update of the insertion lands inside the replay.
        async with state.replay_lock:
            if isinstance(replay_from, v2_schema.ReplayFromStartVariant):
                for update in [*state.transcript, *state.active_turn_updates]:
                    await self._conn.session_update(session_id=session_id, update=_sanitize_replay_update(update))
                await self._conn.session_update(session_id=session_id, update=v2_schema.SessionReplayComplete())
            # Per ACP v2, every successful session/resume MUST emit the current state snapshot before
            # returning, even when replay_from is omitted.
            await self._conn.session_update(session_id=session_id, update=state.current_state)
        options = self._model_config_options(state.model)
        if options is not None:
            return v2_schema.ResumeSessionResponse(config_options=options)
        return v2_schema.ResumeSessionResponse()

    def _reattach_live_state(
        self, resident: V2SessionState[AgentDepsT], config: ACPSessionConfig[AgentDepsT], cwd: str
    ) -> V2SessionState[AgentDepsT]:
        resident.config = config
        resident.cwd = cwd
        resident.config_generation += 1
        resident.always_allow.clear()
        resident.always_reject.clear()
        return resident

    async def _load_stored_resumed_state(
        self, store: SessionStore, session_id: str, cwd: str, mcp_servers: V2McpServers
    ) -> V2SessionState[AgentDepsT]:
        stored = await load_stored_session(store, session_id)
        if stored is None:
            raise session_not_found(session_id)
        if stored.updates:
            raise acp.RequestError.invalid_params(
                {'session_id': session_id, 'reason': 'session was persisted on ACP v1 and cannot be resumed on ACP v2'}
            )
        config = await self._build_config(session_id, cwd, mcp_servers)
        return V2SessionState(
            session_id=session_id,
            config=config,
            cwd=cwd,
            history=list(stored.messages),
            transcript=list(stored.v2_updates),
            model=stored.model,
        )

    async def _load_resumed_state(
        self, session_id: str, cwd: str, mcp_servers: V2McpServers
    ) -> V2SessionState[AgentDepsT]:
        resident = self._sessions.get(session_id)
        if resident is not None:
            # Keep resident history, transcript, and idempotency keys (which may be ahead of the
            # store if a prior save failed or was cancelled); rebuild config safely first and clear
            # workspace-relative remembered approvals.
            config = await self._build_config(session_id, cwd, mcp_servers)
            # Meanwhile, another resume may have replaced the state, or a close discarded it.
            resident = self._sessions.get(session_id)
            if resident is None:
                raise session_not_found(session_id)
            if any(not task.done() for task in resident.queued_turns):
                return self._reattach_live_state(resident, config, cwd)
            return V2SessionState(
                session_id=session_id,
                config=config,
                cwd=cwd,
                history=list(resident.history),
                transcript=list(resident.transcript),
                model=resident.model,
                idempotency_keys=dict(resident.idempotency_keys),
            )
        if self._session_store is None:
            raise session_not_found(session_id)
        return await self._load_stored_resumed_state(self._session_store, session_id, cwd, mcp_servers)

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: Literal['exclude', 'include', 'only'] | str | None = None,
        **kwargs: object,
    ) -> v2_schema.ListSessionsResponse:
        """List resident sessions on this connection, ordered by most recent activity first.

        `SessionStore` does not define enumeration, so only resident sessions are listed.
        """
        if cursor is not None:
            raise acp.RequestError.invalid_params({'cursor': cursor, 'reason': 'invalid pagination cursor'})
        if archived == 'only':
            return v2_schema.ListSessionsResponse(sessions=[])
        states = [s for s in self._sessions.values() if cwd is None or s.cwd == cwd]
        states.sort(key=lambda s: s.updated_at, reverse=True)
        return v2_schema.ListSessionsResponse(
            sessions=[
                v2_schema.SessionInfo(session_id=s.session_id, cwd=s.cwd, updated_at=s.updated_at) for s in states
            ]
        )

    async def prompt(
        self,
        session_id: str,
        prompt: list[V2PromptContentBlock],
        idempotency_key: str | None = None,
        **kwargs: object,
    ) -> v2_schema.PromptResponse:
        """Accept a user prompt, enqueue its background turn, and return a receipt immediately."""
        assert self._conn is not None, 'prompt() called before on_connect()'
        state = self._sessions.get(session_id)
        if state is None:
            raise session_not_found(session_id)
        if idempotency_key is not None and (existing_id := state.idempotency_keys.get(idempotency_key)) is not None:
            return v2_schema.PromptResponse(message_id=existing_id)

        prompt_bytes = sum(len(block.model_dump_json().encode()) for block in prompt)
        unfinished = [size for task, size in state.queued_turns.items() if not task.done()]
        if unfinished and (
            len(unfinished) >= _MAX_QUEUED_TURNS or sum(unfinished) + prompt_bytes > _MAX_QUEUED_PROMPT_BYTES
        ):
            raise acp.RequestError.invalid_request({'session_id': session_id, 'reason': 'too many prompts are queued'})

        user_content = v2_prompt_blocks_to_user_content(prompt)
        message_id = uuid4().hex
        if idempotency_key is not None:
            state.idempotency_keys[idempotency_key] = message_id

        task = asyncio.create_task(
            self._execute_prompt(state, message_id, prompt, user_content),
            name=f'acp-v2-turn-{state.session_id}-{message_id}',
        )
        state.queued_turns[task] = prompt_bytes
        task.add_done_callback(state.queued_turns.pop)
        self.on_turn_started(session_id, task)
        return v2_schema.PromptResponse(message_id=message_id)

    def on_turn_started(self, session_id: str, task: asyncio.Task[None]) -> None:
        """Called with the task of each turn `prompt` starts, before it runs; a replayed prompt starts none.

        Override it to track a session's queued turns. Does nothing by default.
        """

    def turn_context(self, session_id: str) -> AbstractContextManager[None]:
        """Entered in a turn's task around its run, once the turns queued before it have ended.

        Override it to tie per-session resources to the turn that uses them. Does nothing by default.
        """
        return contextlib.nullcontext()

    async def cancel_session(self, session_id: str, **kwargs: object) -> None:
        """Cancel the in-flight and queued turns for a session, if any."""
        state = self._sessions.get(session_id)
        if state is None:
            return
        for task in list(state.queued_turns):
            task.cancel()

    async def close_session(self, session_id: str, **kwargs: object) -> v2_schema.CloseSessionResponse:
        """Cancel any in-flight or queued turns and discard all state for the session."""
        state = self._sessions.pop(session_id, None)
        if state is not None:
            await self._cancel_all_turns(state)
        return v2_schema.CloseSessionResponse()

    async def aclose(self) -> None:
        """Cancel and await all remaining background turns across live sessions."""
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for state in sessions:
            await self._cancel_all_turns(state)

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: object,
        *,
        type: str | None = None,
        **kwargs: object,
    ) -> v2_schema.SetSessionConfigOptionResponse:
        """Switch the session's model through ACP v2's session config option surface."""
        state = self._sessions.get(session_id)
        if state is None:
            raise session_not_found(session_id)
        if config_id != MODEL_CONFIG_ID:
            raise acp.RequestError.invalid_params({'config_id': config_id, 'reason': 'unknown config option'})
        if type is not None and type != 'id':
            raise acp.RequestError.invalid_params({'type': type, 'reason': 'expected id value for model option'})
        if not isinstance(value, str) or value not in self._models:
            raise acp.RequestError.invalid_params({'model_id': value, 'reason': 'not an advertised model'})
        state.model = value
        state.updated_at = datetime.now(UTC)
        await self._persist(state)
        options = self._model_config_options(state.model)
        assert options is not None
        return v2_schema.SetSessionConfigOptionResponse(config_options=options)

    async def login(self, method_id: str, **kwargs: object) -> v2_schema.LoginAuthResponse:
        """No authentication is required by default, so login succeeds as a no-op."""
        return v2_schema.LoginAuthResponse()

    def session_history(self, session_id: str) -> list[ModelMessage] | None:
        """Return a shallow snapshot of a resident session's committed model history, or `None`."""
        state = self._sessions.get(session_id)
        return list(state.history) if state is not None else None

    def session_model_option(self, session_id: str) -> v2_schema.SelectSessionConfigOption | None:
        """Return the model config option for a resident session, or `None`."""
        state = self._sessions.get(session_id)
        return self._model_option(state.model) if state is not None else None

    async def _cancel_all_turns(self, state: V2SessionState[AgentDepsT]) -> None:
        """Cancel and await every queued or active turn task on `state`."""
        # Repeated because a turn cancelled twice leaves the task that echoes its prompt behind.
        while tasks := [task for task in state.queued_turns if not task.done()]:
            for task in tasks:
                task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.wait(tasks)
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    task.exception()

    async def _send_cancelled_idle(self, session_id: str, *, usage: RunUsage | None = None) -> None:
        assert self._conn is not None
        update = v2_schema.IdleSessionStateUpdate(
            stop_reason='cancelled', usage=None if usage is None else _to_v2_usage(usage)
        )
        with anyio.CancelScope(shield=True), contextlib.suppress(Exception):
            await self._conn.session_update(session_id=session_id, update=update)

    async def _abort_cancelled_turn(
        self, state: V2SessionState[AgentDepsT], turn: _V2TurnState, history: list[ModelMessage]
    ) -> None:
        """Commit a cancelled turn's repaired `history` and updates, as v1 and a usage limit do, then go idle.

        Its tools may already have edited files. A session closed or replaced meanwhile, or a turn cancelled
        before its prompt reached the run, commits nothing.
        """
        state.active_turn_updates = []
        state.current_state = v2_schema.IdleSessionStateUpdate()
        with anyio.CancelScope(shield=True):
            await self._fail_outstanding_tool_calls(turn, record=True, cancelled=True)
            if self._sessions.get(state.session_id) is state and history != state.history:
                state.history = history
                state.updated_at = datetime.now(UTC)
                state.transcript.extend(turn.updates)
                if self._session_store is not None:
                    await self._persist(state)
        await self._send_cancelled_idle(state.session_id)

    async def _execute_prompt(
        self,
        state: V2SessionState[AgentDepsT],
        message_id: str,
        prompt: list[V2PromptContentBlock],
        user_content: list[UserContent],
    ) -> None:
        """Serialize foreground turns for a session and guarantee an `idle` state transition."""
        async with state.lock:
            if self._sessions.get(state.session_id) is not state:
                await self._send_cancelled_idle(state.session_id)
                return
            with self.turn_context(state.session_id):
                await self._run_turn(state, message_id, prompt, user_content)

    async def _run_turn(
        self,
        state: V2SessionState[AgentDepsT],
        user_message_id: str,
        prompt: list[V2PromptContentBlock],
        user_content: list[UserContent],
    ) -> None:
        conn = self._conn
        assert conn is not None
        history = state.history
        config = state.config
        usage = RunUsage()
        stop_reason: str = 'end_turn'
        deferred_results: DeferredToolResults | None = None
        run_input: list[UserContent] | None = user_content
        output_type = [self._agent.output_type, DeferredToolRequests]
        approval_names, known_non_approval_names = scan_approval_names(self._agent, config)
        turn = _V2TurnState(
            conn=conn,
            session_id=state.session_id,
            cwd=state.cwd,
            config_generation=state.config_generation,
            agent_message_id=uuid4().hex,
            thought_message_id=uuid4().hex,
            approval_names=approval_names,
            known_non_approval_names=known_non_approval_names,
        )
        state.active_turn_updates = turn.updates

        captured: list[ModelMessage] = []
        try:
            running = v2_schema.RunningSessionStateUpdate()
            state.current_state = running
            await conn.session_update(session_id=state.session_id, update=running)
            await self._insert_prompt(state, turn, user_message_id, prompt)
            while True:
                with capture_run_messages() as captured:
                    async with self._agent.run_stream_events(
                        run_input,
                        message_history=history,
                        deferred_tool_results=deferred_results,
                        output_type=output_type,
                        deps=config.deps,
                        capabilities=config.capabilities,
                        toolsets=config.toolsets,
                        workspace=config.workspace,
                        model=resolve_run_model(state.model, self._model_resolver),
                        usage_limits=self._usage_limits,
                    ) as stream:
                        result = await self._forward_events(turn, stream)

                assert result is not None, 'run_stream_events always yields a final result event'
                history = result.all_messages()
                usage += result.usage
                output = result.output
                if not isinstance(output, DeferredToolRequests):
                    await self._emit_structured_output(turn, output)
                    stop_reason = finish_reason_to_stop_reason(result.response.finish_reason)
                    break
                if not output.approvals and not output.calls:  # pragma: no cover
                    break
                deferred_results = await self._resolve_approvals(turn, state, output)
                run_input = None
        except _EchoAbandoned:
            raise asyncio.CancelledError from None
        except TurnCancelled:
            await self._abort_cancelled_turn(state, turn, repair_messages(captured or history))
            return
        except asyncio.CancelledError:
            await self._abort_cancelled_turn(state, turn, repair_messages(captured or history))
            raise
        except (UsageLimitExceeded, ContentFilterError) as exc:
            with anyio.CancelScope(shield=True):
                await self._fail_outstanding_tool_calls(turn, record=True)
            history, stop_reason = apply_interrupted_turn(exc, usage, captured, history, turn.started)
        except Exception as exc:
            _logger.exception('ACP v2 turn failed for session %s', state.session_id)
            state.active_turn_updates = []
            state.current_state = v2_schema.IdleSessionStateUpdate()
            with anyio.CancelScope(shield=True):
                await self._fail_outstanding_tool_calls(turn)
                error = _exception_to_v2_error(exc)
                with contextlib.suppress(Exception):
                    await conn.session_update(
                        session_id=state.session_id,
                        update=v2_schema.IdleSessionStateUpdate(stop_reason='error', error=error),
                    )
            return

        state.history = history
        state.updated_at = datetime.now(UTC)
        state.active_turn_updates = []
        state.transcript.extend(turn.updates)
        if self._session_store is not None:
            try:
                await self._persist(state)
            except asyncio.CancelledError:
                _logger.warning(
                    'persisting ACP v2 session %s was cancelled; durable state is now behind', state.session_id
                )
                state.current_state = v2_schema.IdleSessionStateUpdate()
                await self._send_cancelled_idle(state.session_id, usage=usage)
                raise

        state.current_state = v2_schema.IdleSessionStateUpdate()
        with anyio.CancelScope(shield=True), contextlib.suppress(Exception):
            await conn.session_update(
                session_id=state.session_id,
                update=v2_schema.IdleSessionStateUpdate(stop_reason=stop_reason, usage=_to_v2_usage(usage)),
            )

    async def _insert_prompt(
        self,
        state: V2SessionState[AgentDepsT],
        turn: _V2TurnState,
        message_id: str,
        prompt: list[V2PromptContentBlock],
    ) -> None:
        """Echo the turn's prompt in its own task, so that one cancel of the turn cannot cut it short.

        `cancel_session` uses a native `Task.cancel()`, which a shield does not stop. A first cancel is raised once
        the echo is done, so a slow client gets the whole prompt before `idle`. A second one raises `_EchoAbandoned`
        while the echo is still being sent: the client may have stopped reading, so the turn ends now, as it does on
        a second cancel during `idle`.
        """
        echoing = asyncio.create_task(self._echo_prompt(state, turn, message_id, prompt))
        cancelled = False
        try:
            await asyncio.wait((echoing,))
        except asyncio.CancelledError:
            cancelled = True
            current = asyncio.current_task()
            assert current is not None
            # Two cancels made before this task next ran raise a single `CancelledError`.
            cancelled_again = current.cancelling() > 1
            if not cancelled_again:
                try:
                    await asyncio.wait((echoing,))
                except asyncio.CancelledError:
                    cancelled_again = True
            # A finished echo sends no `idle`, so the turn takes the normal cancel path, which does.
            if cancelled_again and not echoing.done():
                # The turn stops counting here; the echo task takes its place until it has sent the `idle`.
                state.active_turn_updates = []
                state.current_state = v2_schema.IdleSessionStateUpdate()
                state.queued_turns[echoing] = 0
                echoing.add_done_callback(state.queued_turns.pop)
                echoing.cancel()
                raise _EchoAbandoned from None
        failure = echoing.exception()
        if cancelled:
            raise asyncio.CancelledError
        if failure is not None:
            raise failure

    async def _echo_prompt(
        self,
        state: V2SessionState[AgentDepsT],
        turn: _V2TurnState,
        message_id: str,
        prompt: list[V2PromptContentBlock],
    ) -> None:
        """Echo the prompt under its receipt's `message_id` in updates that fit a client's read buffer.

        Each update is recorded for replay in the same step that sends it, and `replay_lock` keeps a resume's
        replay out until the last one is sent. Cancelled only by a turn that gives the echo up: it then sends
        the turn's cancelled `idle`, which the turn no longer waits for.
        """
        try:
            await self._send_prompt_chunks(state, turn, message_id, prompt)
        except asyncio.CancelledError:
            await self._send_cancelled_idle(state.session_id)
            raise

    async def _send_prompt_chunks(
        self,
        state: V2SessionState[AgentDepsT],
        turn: _V2TurnState,
        message_id: str,
        prompt: list[V2PromptContentBlock],
    ) -> None:
        async with state.replay_lock:
            for block in prompt:
                chunk = v2_schema.UserMessageChunk(message_id=message_id, content=block)
                wire_size = len(json.dumps(block.model_dump(mode='json', by_alias=True, exclude_none=True)))
                if wire_size <= MAX_TEXT_UPDATE_BYTES:
                    await self._send_update(turn, chunk)
                elif isinstance(block, v2_schema.TextContentBlock):
                    for text in chunk_text(block.text):
                        part = block.model_copy(update={'text': text})
                        await self._send_update(turn, v2_schema.UserMessageChunk(message_id=message_id, content=part))
                else:
                    # Other blocks can't be split. Replay keeps the block; live, an update without `content`
                    # reports the message id and leaves the content the client holds unchanged.
                    turn.updates.append(chunk)
                    await turn.conn.session_update(
                        session_id=turn.session_id, update=v2_schema.UserMessageUpdate(message_id=message_id)
                    )

    async def _forward_events(
        self, turn: _V2TurnState, stream: AsyncIterable[AgentStreamEvent | AgentRunResultEvent[object]]
    ) -> AgentRunResult[object] | None:
        result = None
        async for event in stream:
            if isinstance(event, AgentRunResultEvent):
                result = event.result
            else:
                await self._emit_event(turn, event)
        return result

    async def _emit_structured_output(self, turn: _V2TurnState, output: object) -> None:
        if output is not None and not isinstance(output, str):
            await self._emit_text(turn, json.dumps(jsonable(output)), thought=False)

    async def _emit_event(self, turn: _V2TurnState, event: AgentStreamEvent) -> None:
        match event:
            case PartStartEvent():
                await self._emit_part_start(turn, event.part)
            case PartDeltaEvent():
                await self._emit_part_delta(turn, event.delta)
            case FunctionToolCallEvent():
                await self._emit_tool_call(turn, event.part)
            case FunctionToolResultEvent():
                await self._emit_tool_result(turn, event.part)
            case CommandStartedEvent():
                await self._emit_command_started(turn, event)
            case CommandOutputEvent():
                await self._emit_command_output(turn, event)
            case CommandFinishedEvent():
                if event.tool_call_id is not None and event.tool_call_id in turn.terminal_calls:
                    turn.terminal_exit_codes[event.tool_call_id] = event.exit_code
            case _:
                pass

    async def _emit_part_start(self, turn: _V2TurnState, part: ModelResponsePart) -> None:
        if isinstance(part, TextPart) and part.content:
            await self._emit_text(turn, part.content, thought=False)
        elif isinstance(part, ThinkingPart) and part.content:
            await self._emit_text(turn, part.content, thought=True)

    async def _emit_part_delta(self, turn: _V2TurnState, delta: ModelResponsePartDelta) -> None:
        if isinstance(delta, TextPartDelta) and delta.content_delta:
            await self._emit_text(turn, delta.content_delta, thought=False)
        elif isinstance(delta, ThinkingPartDelta) and delta.content_delta:
            await self._emit_text(turn, delta.content_delta, thought=True)

    async def _send_update(self, turn: _V2TurnState, update: v2_schema.SessionUpdate) -> None:
        turn.updates.append(update)
        await turn.conn.session_update(session_id=turn.session_id, update=update)

    async def _emit_text(self, turn: _V2TurnState, text: str, *, thought: bool) -> None:
        for chunk in chunk_text(text):
            block = v2_schema.TextContentBlock(text=chunk)
            update: v2_schema.SessionUpdate = (
                v2_schema.AgentThoughtChunk(message_id=turn.thought_message_id, content=block)
                if thought
                else v2_schema.AgentMessageChunk(message_id=turn.agent_message_id, content=block)
            )
            await self._send_update(turn, update)

    def _tool_call_fields(
        self, call: ToolCallPart, cwd: str, *, default_kind: v1_schema.ToolKind | None = None
    ) -> _V2ToolCallFields:
        presentation = self._tool_presenter(call)
        presentation = absolutize(presentation, cwd) if presentation is not None else ToolCallPresentation()
        v2_content = v1_presentation_to_v2_content(presentation.content, cwd) or None
        v2_locations = v1_locations_to_v2(presentation.locations) or None
        title = _bound_title(presentation.title) if presentation.title is not None else None
        full_title = (
            presentation.title
            if presentation.title is not None and title is not None and title != presentation.title.strip()
            else None
        )
        return _V2ToolCallFields(
            title=title or call.tool_name,
            kind=presentation.kind or default_kind,
            content=v2_content,
            locations=v2_locations,
            full_title=full_title,
        )

    async def _emit_tool_call(self, turn: _V2TurnState, call: ToolCallPart) -> None:
        if call.tool_call_id in turn.started:
            return
        turn.started.add(call.tool_call_id)
        fields = self._tool_call_fields(call, turn.cwd)
        status: Literal['pending', 'in_progress'] = (
            'pending' if call.tool_name in turn.approval_names else 'in_progress'
        )
        turn.announced_status[call.tool_call_id] = status
        content = fields.content
        if fields.kind == 'execute' and content is None:
            turn.terminal_calls.add(call.tool_call_id)
            raw_cmd = call.args_as_dict().get('command')
            if isinstance(raw_cmd, str) and raw_cmd:
                turn.terminal_commands[call.tool_call_id] = raw_cmd
        elif content:
            turn.calls_with_content.add(call.tool_call_id)

        raw_in = bounded_jsonable(_raw_input(call))
        await self._send_update(
            turn,
            _make_tool_call_update(
                call.tool_call_id,
                name=call.tool_name,
                title=fields.title,
                kind=fields.kind,
                status=status,
                content=content,
                locations=fields.locations,
                raw_input=raw_in,
                has_raw_input=raw_in is not None,
            ),
        )

    async def _attach_and_start_terminal(self, turn: _V2TurnState, tool_call_id: str, command: str | None) -> None:
        if tool_call_id in turn.terminals_started:
            return
        turn.terminal_calls.add(tool_call_id)
        turn.terminals_started.add(tool_call_id)
        await self._send_update(
            turn,
            _make_tool_call_update(
                tool_call_id,
                content=[v2_schema.TerminalToolCallContent(terminal_id=tool_call_id)],
            ),
        )
        # Bounded like tool output, so a long model-written command can't overflow the client's stdio line.
        await self._send_update(turn, _make_terminal_update(tool_call_id, command=_output_text(command)))

    async def _emit_command_started(self, turn: _V2TurnState, event: CommandStartedEvent) -> None:
        # An event emitted outside a tool call, or for one the client was never told about, has no terminal.
        tool_call_id = event.tool_call_id
        if tool_call_id is None or tool_call_id not in turn.started:
            return
        turn.terminal_commands[tool_call_id] = event.command
        await self._attach_and_start_terminal(turn, tool_call_id, event.command)

    async def _emit_command_output(self, turn: _V2TurnState, event: CommandOutputEvent) -> None:
        tool_call_id = event.tool_call_id
        if tool_call_id is None or tool_call_id not in turn.started or not event.text:
            return
        await self._attach_and_start_terminal(turn, tool_call_id, turn.terminal_commands.get(tool_call_id))
        turn.streamed_terminal_calls.add(tool_call_id)
        for encoded in chunk_terminal_bytes_base64(event.text):
            await self._send_update(
                turn,
                v2_schema.SessionTerminalOutputChunk(terminal_id=tool_call_id, data=encoded),
            )

    async def _emit_tool_result(self, turn: _V2TurnState, part: ToolReturnPart) -> None:
        if part.outcome == 'retried':
            status: Literal['completed', 'failed'] = 'failed'
            raw_output: object = part.model_response_str(wrap_if_error=False)
        elif part.tool_call_id in turn.denied:
            status = 'failed'
            raw_output = part.content
        else:
            status = 'completed'
            raw_output = part.content
        turn.resulted.add(part.tool_call_id)

        content: list[V2ToolCallContent] | None = None
        if part.tool_call_id in turn.terminals_started:
            await self._finish_terminal(turn, part.tool_call_id, part.tool_name, status, raw_output)
        elif part.tool_call_id in turn.terminal_calls and status == 'completed':
            await self._attach_and_start_terminal(
                turn, part.tool_call_id, turn.terminal_commands.get(part.tool_call_id)
            )
            await self._finish_terminal(turn, part.tool_call_id, part.tool_name, status, raw_output)
        elif part.tool_call_id not in turn.calls_with_content:
            if (text := _output_text(raw_output)) is not None:
                content = [v2_schema.ContentToolCallContent(content=v2_schema.TextContentBlock(text=text))]

        bounded_out = bounded_jsonable(raw_output)
        await self._send_update(
            turn,
            _make_tool_call_update(
                part.tool_call_id,
                status=status,
                content=content,
                raw_output=bounded_out,
                has_raw_output=bounded_out is not None,
            ),
        )

    async def _finish_terminal(
        self,
        turn: _V2TurnState,
        tool_call_id: str,
        tool_name: str,
        status: Literal['completed', 'failed'],
        raw_output: object,
    ) -> None:
        if (
            tool_call_id not in turn.streamed_terminal_calls
            and tool_call_id not in turn.terminal_exit_codes
            and (text := _output_text(raw_output)) is not None
        ):
            for encoded in chunk_terminal_bytes_base64(text):
                await self._send_update(
                    turn,
                    v2_schema.SessionTerminalOutputChunk(terminal_id=tool_call_id, data=encoded),
                )
        exit_code = _terminal_exit_code(tool_call_id, tool_name, status, raw_output, turn.terminal_exit_codes)
        turn.terminals_closed.add(tool_call_id)
        await self._send_update(
            turn,
            _make_terminal_update(
                tool_call_id,
                exit_status=v2_schema.TerminalExitStatus(exit_code=exit_code),
            ),
        )

    async def _fail_outstanding_tool_calls(
        self, turn: _V2TurnState, *, record: bool = False, cancelled: bool = False
    ) -> None:
        terminal_status: Literal['cancelled', 'failed'] = 'cancelled' if cancelled else 'failed'
        for tool_call_id in turn.started - turn.resulted:
            if tool_call_id in turn.terminals_started - turn.terminals_closed:
                term_update = _make_terminal_update(
                    tool_call_id, exit_status=v2_schema.TerminalExitStatus(exit_code=None)
                )
                turn.terminals_closed.add(tool_call_id)
                if record:
                    turn.updates.append(term_update)
                with contextlib.suppress(Exception):
                    await turn.conn.session_update(session_id=turn.session_id, update=term_update)
            update = _make_tool_call_update(tool_call_id, status=terminal_status)
            if record:
                turn.updates.append(update)
            with contextlib.suppress(Exception):
                await turn.conn.session_update(session_id=turn.session_id, update=update)

    async def _resolve_approvals(
        self, turn: _V2TurnState, state: V2SessionState[AgentDepsT], requests: DeferredToolRequests
    ) -> DeferredToolResults:
        validate_external_tool_calls(requests)

        results = DeferredToolResults()
        asked_client = False
        for call in requests.approvals:
            person_only = person_only_request(requests.metadata.get(call.tool_call_id))
            decision, asked_client = await self._resolve_one_approval(
                turn, state, call, asked_client, person_only=person_only, requests=requests
            )
            results.approvals[call.tool_call_id] = decision
            if not isinstance(decision, ToolDenied):
                # The client's user answered just now, so a call only a person may approve can run.
                results.metadata[call.tool_call_id] = approval_metadata('person')
        if asked_client:
            running = v2_schema.RunningSessionStateUpdate()
            state.current_state = running
            await turn.conn.session_update(session_id=turn.session_id, update=running)
        return requests.build_results(approvals=results.approvals, metadata=results.metadata)

    async def _resolve_one_approval(
        self,
        turn: _V2TurnState,
        state: V2SessionState[AgentDepsT],
        call: ToolCallPart,
        asked_client: bool,
        *,
        person_only: bool,
        requests: DeferredToolRequests,
    ) -> tuple[bool | ToolDenied, bool]:
        if needs_pending_downgrade(turn.announced_status, turn.known_non_approval_names, call):
            await self._update_status(turn, call.tool_call_id, 'pending')
        scope = approval_scope(self._permission_policy, call, requests)
        decision = (
            None
            if person_only
            else cached_approval_decision(scope, always_allow=state.always_allow, always_reject=state.always_reject)
        )
        if decision is None:
            if not asked_client:
                asked_client = True
                requires_action = v2_schema.RequiresActionSessionStateUpdate()
                state.current_state = requires_action
                await turn.conn.session_update(session_id=turn.session_id, update=requires_action)
            decision = await self._request_permission(turn, state, call, scope, person_only=person_only)
        if isinstance(decision, ToolDenied):
            turn.denied.add(call.tool_call_id)
        else:
            await self._promote_approved_call(turn, call.tool_call_id)
        return decision, asked_client

    async def _promote_approved_call(self, turn: _V2TurnState, tool_call_id: str) -> None:
        await self._update_status(turn, tool_call_id, 'in_progress')

    async def _update_status(
        self, turn: _V2TurnState, tool_call_id: str, status: Literal['pending', 'in_progress']
    ) -> None:
        await self._send_update(turn, _make_tool_call_update(tool_call_id, status=status))

    async def _request_permission(
        self,
        turn: _V2TurnState,
        state: V2SessionState[AgentDepsT],
        call: ToolCallPart,
        scope: Hashable,
        *,
        person_only: bool,
    ) -> bool | ToolDenied:
        fields = self._tool_call_fields(call, turn.cwd, default_kind='execute')
        assert fields.kind is not None
        # Never a `command` subject: its required `cwd` would assert the session directory, but the
        # command runs in the run's workspace, which the session config or a capability may move.
        subject = v2_schema.ToolCallPermissionSubjectVariant(
            tool_call=_make_permission_tool_call(
                call.tool_call_id,
                name=call.tool_name,
                title=fields.title,
                kind=fields.kind,
                content=_permission_content(turn, call.tool_call_id, fields),
                locations=fields.locations,
                raw_input=bounded_jsonable(_raw_input(call)),
            )
        )
        options = [
            v2_schema.PermissionOption(kind='allow_once', name='Allow', option_id='allow_once'),
            v2_schema.PermissionOption(kind='allow_always', name='Always allow', option_id='allow_always'),
            v2_schema.PermissionOption(kind='reject_once', name='Reject', option_id='reject_once'),
            v2_schema.PermissionOption(kind='reject_always', name='Always reject', option_id='reject_always'),
        ]
        if person_only:
            options = [option for option in options if option.kind in ('allow_once', 'reject_once')]
        response = await turn.conn.request_permission(
            session_id=turn.session_id,
            title=fields.title,
            subject=subject,
            options=options,
        )
        outcome = response.outcome
        if isinstance(outcome, v2_schema.CancelledPermissionOutcome):
            raise TurnCancelled
        if not isinstance(outcome, v2_schema.SelectedPermissionOutcomeVariant):
            return ToolDenied('Rejected by the client.')
        # Ignore `*_always` persistence when the session was resumed into a new config/workspace
        # while this permission request was still pending, or when the request is `person_only`.
        same_gen = state.config_generation == turn.config_generation
        return apply_permission_option(
            outcome.option_id,
            scope,
            always_allow=state.always_allow,
            always_reject=state.always_reject,
            remember=same_gen and not person_only,
        )

    async def _build_config(self, session_id: str, cwd: str, mcp_servers: V2McpServers) -> ACPSessionConfig[AgentDepsT]:
        if self._session_config is None:
            reject_unconfigured_mcp_servers(mcp_servers)
            return ACPSessionConfig(deps=self._deps)
        assert self._conn is not None, '_build_config called before on_connect()'
        session = ACPv2Session(
            cwd=cwd,
            mcp_servers=mcp_servers or [],
            client_capabilities=self._client_capabilities,
            client=self._conn,
            session_id=session_id,
        )
        result = self._session_config(session)
        return await result if isawaitable(result) else result

    async def _persist(self, state: V2SessionState[AgentDepsT]) -> None:
        await persist_stored_session(
            self._session_store,
            state.session_id,
            StoredSession(
                messages=list(state.history),
                v2_updates=list(state.transcript),
                model=state.model,
            ),
            label='ACP v2 session',
        )

    def _model_option(self, current_model_id: str | None) -> v2_schema.SelectSessionConfigOption | None:
        if current_model_id is None or not self._models:
            return None
        return v2_schema.SelectSessionConfigOption(
            config_id=MODEL_CONFIG_ID,
            name='Model',
            category='model',
            current_value=current_model_id,
            options=[v2_schema.SessionConfigSelectOption(value=model, name=model) for model in self._models],
        )

    def _model_config_options(
        self, current_model_id: str | None
    ) -> (
        list[
            v2_schema.SelectSessionConfigOption
            | v2_schema.BooleanSessionConfigOption
            | v2_schema.OtherSessionConfigOption
        ]
        | None
    ):
        option = self._model_option(current_model_id)
        return None if option is None else [option]


def _exception_to_v2_error(exc: Exception) -> v2_schema.Error:
    if isinstance(exc, acp.RequestError):
        return v2_schema.Error(code=exc.code, message=str(exc), data=exc.data)
    return v2_schema.Error(code=-32603, message=str(exc) or type(exc).__name__)
