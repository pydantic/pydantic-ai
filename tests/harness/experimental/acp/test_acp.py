"""Tests for the Pydantic AI -> ACP adapter.

Organized by behavior: lifecycle, streaming/event ordering, tool calls, permission/HITL,
cancellation, multi-turn history & isolation, errors, unsupported methods, and entry points.
Most tests drive the adapter directly with an in-memory `FakeClient`; the entry-point tests drive it
over the in-memory wire, and one spawns a real subprocess over stdio, as a TUI client (Zed/Toad) would.
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError, dataclass, fields, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

import acp
import anyio
import pytest
from acp import RequestError, schema
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as v2_schema
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    CallToolsNode,
    DeferredToolRequests,
    ModelRequestNode,
    RunContext,
    Tool,
    UsageLimitExceeded,
)
from pydantic_ai.capabilities import AbstractCapability, AgentNode, Capability, Hooks, RaiseContentFilterError
from pydantic_ai.exceptions import ApprovalRequired, ContentFilterError
from pydantic_ai.messages import (
    AgentStreamEvent,
    BinaryContent,
    FinishReason,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import CompletedStreamedResponse, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import CombinedToolset, FunctionToolset
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import FileSystem, Permissions, Shell
from pydantic_ai_harness.compaction import DEFAULT_CONTEXT_WINDOW
from pydantic_ai_harness.experimental import HarnessExperimentalWarning
from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    ACPTerminalToolset,
    ACPv2Session,
    InMemorySessionStore,
    PydanticAIACPAgent,
    ToolCallPresentation,
    acp_filesystem,
    acp_terminal,
    chain_presenters,
    default_coding_presenter,
    run_acp_stdio,
    run_acp_stdio_sync,
)
from pydantic_ai_harness.experimental.acp._adapter import (
    _TurnState,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.experimental.acp._common import (
    USAGE_LIMIT_STOP_REASONS as _USAGE_LIMIT_STOP_REASONS,
    finish_reason_to_stop_reason as _finish_reason_to_stop_reason,
    usage_limit_stop_reason as _usage_limit_stop_reason,
)
from pydantic_ai_harness.experimental.acp._content import PromptContentBlock
from pydantic_ai_harness.experimental.acp._presentation import (
    _HANDLERS,  # pyright: ignore[reportPrivateUsage]
    absolutize,
)
from pydantic_ai_harness.experimental.acp._serialize import (
    MAX_RAW_FIELD_CHARS,
    MAX_TEXT_UPDATE_BYTES,
    _escaped_len,  # pyright: ignore[reportPrivateUsage]
    chunk_text,
)
from pydantic_ai_harness.experimental.acp._session import SessionState
from pydantic_ai_harness.file_system import FILE_SYSTEM_TOOL_NAMES, FileSystemToolset, FileWrittenEvent
from pydantic_ai_harness.permissions import PermissionRule
from pydantic_ai_harness.shell import SHELL_TOOL_NAMES, CommandFinishedEvent, CommandOutputEvent
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.experimental.acp._acp_clients import (
    RecordingClient,
    RecordingClientBase,
)
from tests.harness.experimental.acp._wire import wire_agent, wire_router_v1, wire_router_v2

# A decider maps a permission request (the tool call) to the option_id the client "clicks",
# or to None to signal a cancelled permission outcome (the user dismissed the dialog).
PermissionDecider = Callable[[schema.ToolCallUpdate], str | None]


class FakeClient(RecordingClientBase):
    """In-memory ACP client recording `session/update`s and answering `session/request_permission`.

    `decider` chooses the permission option per request (default: allow once). Returning `None`
    from the decider produces a cancelled outcome. Filesystem and terminal callbacks stay stubbed
    by `RecordingClientBase`.
    """

    def __init__(self, decider: PermissionDecider | None = None) -> None:
        super().__init__()
        self.permission_options: list[list[str]] = []
        self.permission_requests: list[schema.ToolCallUpdate] = []
        self._decider: PermissionDecider = decider or (lambda _call: 'allow_once')

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **kwargs: object,
    ) -> schema.RequestPermissionResponse:
        self.permission_options.append([option.option_id for option in options])
        self.permission_requests.append(tool_call)
        option_id = self._decider(tool_call)
        if option_id is None:
            return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome(outcome='cancelled'))
        return schema.RequestPermissionResponse(outcome=schema.AllowedOutcome(outcome='selected', option_id=option_id))

    # --- assertion helpers -------------------------------------------------------------

    def events(self) -> list[tuple[str, object]]:
        """The ordered stream as `(kind, payload)` pairs, where payload is the text or status.

        Raises on an unexpected update kind so schema drift surfaces loudly rather than silently.
        """
        out: list[tuple[str, object]] = []
        for update in self.updates:
            kind = getattr(update, 'session_update', '')
            if kind in ('agent_message_chunk', 'agent_thought_chunk'):
                out.append((kind, getattr(getattr(update, 'content', None), 'text', '')))
            elif kind == 'tool_call':
                out.append((kind, getattr(update, 'title', '')))
            elif kind == 'tool_call_update':
                out.append((kind, getattr(update, 'status', '')))
            elif kind == 'usage_update':
                continue
            else:  # pragma: no cover - guards against schema drift, not exercised
                raise AssertionError(f'unexpected session/update kind: {kind!r}')
        return out

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events()]

    def text(self) -> str:
        return ''.join(str(payload) for kind, payload in self.events() if kind == 'agent_message_chunk')

    def tool_starts(self) -> list[tuple[object, object, object]]:
        """`(tool_call_id, title, status)` for each `tool_call` (start) update."""
        return [
            (getattr(u, 'tool_call_id', None), getattr(u, 'title', None), getattr(u, 'status', None))
            for u in self.updates
            if getattr(u, 'session_update', '') == 'tool_call'
        ]

    def tool_completions(self) -> list[tuple[object, object, object]]:
        """`(tool_call_id, status, raw_output)` for each `tool_call_update` update."""
        return [
            (getattr(u, 'tool_call_id', None), getattr(u, 'status', None), getattr(u, 'raw_output', None))
            for u in self.updates
            if getattr(u, 'session_update', '') == 'tool_call_update'
        ]


async def _start(adapter: PydanticAIACPAgent[None, object], client: FakeClient) -> str:
    adapter.on_connect(client)
    await adapter.initialize(protocol_version=1)
    session = await adapter.new_session(cwd='.')
    return session.session_id


def _has_tool_return(messages: list[ModelMessage]) -> bool:
    last = messages[-1]
    return isinstance(last, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in last.parts)


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    """Every user-prompt text in history, flattening both bare-string and list `content` forms."""
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, UserPromptPart):
                continue
            if isinstance(part.content, str):
                # ACP prompts always use list content.
                texts.append(part.content)  # pragma: no cover
            else:
                texts.extend(item for item in part.content if isinstance(item, str))
    return texts


class _CompletedFunctionModel(FunctionModel):
    """Present a `FunctionModel`'s complete response through the streaming agent API."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[CompletedStreamedResponse]:
        del run_context
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)


def _calls_tool_each_turn(*deltas: DeltaToolCall) -> FunctionModel:
    """A model that calls the given tool(s) on every user turn, then replies `done`.

    Unlike `TestModel` (which calls each tool only once per conversation), this re-invokes the
    tools on each turn, which is needed to exercise multi-turn approval behavior.
    """

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if _has_tool_return(messages):
            yield 'done'
        else:
            yield {i: delta for i, delta in enumerate(deltas)}

    return FunctionModel(stream_function=stream)


def _approval_agent(executed: list[str], *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    agent = Agent(
        _calls_tool_each_turn(DeltaToolCall(name='delete_file', json_args='{"path": "x"}')),
        deps_type=type(None),
        capabilities=list(capabilities),
    )

    @agent.tool_plain(requires_approval=True)
    def delete_file(path: str) -> str:
        executed.append(path)
        return f'deleted {path}'

    return agent


class _PerRunApprovalCapability(AbstractCapability[None]):
    """A session capability whose `for_run()` supplies an approval-gated tool the pre-run scan cannot see.

    `get_toolset()` contributes nothing until the run, so `_scan_approval_names` cannot know its
    `delete_file` pauses for approval and the call is announced as running. The run still pauses it
    (the per-run instance carries the same tool with `requires_approval=True`), which is exactly the
    per-run gap from #820.
    """

    def __init__(self, executed: list[str]) -> None:
        self._executed = executed

    def get_toolset(self) -> None:
        return None

    async def for_run(self, ctx: RunContext[None]) -> Capability[None]:
        del ctx

        def delete_file(path: str) -> str:
            self._executed.append(path)
            return f'deleted {path}'

        return Capability(
            id='per-run-approval',
            toolsets=[FunctionToolset([Tool(delete_file, name='delete_file', requires_approval=True)])],
        )


def _for_run_approval_session(executed: list[str]) -> Callable[[ACPSession], ACPSessionConfig[None]]:
    """A `session_config` handing the adapter a capability that builds its approval tool per run."""

    def session_config(_session: ACPSession) -> ACPSessionConfig[None]:
        return ACPSessionConfig(deps=None, capabilities=[_PerRunApprovalCapability(executed)])

    return session_config


def _body_raises_approval_agent(executed: list[str]) -> Agent[None, str]:
    """An agent whose approval tool is a statically-known plain tool raising `ApprovalRequired` from its body."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if _has_tool_return(messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='delete_file', json_args='{"path": "x"}')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    def delete_file(path: str) -> str:
        # The side effect happens before the body asks for approval: the call has begun running.
        executed.append(path)
        raise ApprovalRequired()

    return agent


def _last_prompt(messages: list[ModelMessage]) -> str | None:
    """The text of the most recent user prompt in `messages`."""
    for message in reversed(messages):
        for part in reversed(message.parts):
            if isinstance(part, UserPromptPart):
                content = [part.content] if isinstance(part.content, str) else part.content
                return ''.join(item for item in content if isinstance(item, str))
    return None  # pragma: no cover


class TestLifecycle:
    async def test_initialize_advertises_capabilities(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()), name='demo', version='9.9')
        response = await adapter.initialize(protocol_version=1)
        assert response.protocol_version == 1
        assert response.agent_info is not None
        assert (response.agent_info.name, response.agent_info.version) == ('demo', '9.9')
        capabilities = response.agent_capabilities
        assert capabilities is not None
        assert capabilities.load_session is False
        assert capabilities.prompt_capabilities is not None
        # Text-only by default; rich content is opt-in via `prompt_capabilities`.
        assert capabilities.prompt_capabilities.image is False
        assert capabilities.prompt_capabilities.audio is False
        assert capabilities.prompt_capabilities.embedded_context is False
        # Session close is implemented, so it is advertised.
        assert capabilities.session_capabilities is not None
        assert capabilities.session_capabilities.close is not None

    async def test_initialize_negotiates_down_to_supported_version(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        response = await adapter.initialize(protocol_version=acp.PROTOCOL_VERSION + 1)
        assert response.protocol_version == acp.PROTOCOL_VERSION

    async def test_initialize_rejects_unsupported_lower_version(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        response = await adapter.initialize(protocol_version=0)
        assert response.protocol_version == acp.PROTOCOL_VERSION

    async def test_prompt_capabilities_can_be_restricted(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(TestModel()),
            prompt_capabilities=schema.PromptCapabilities(image=False, audio=False, embedded_context=True),
        )
        response = await adapter.initialize(protocol_version=1)
        capabilities = response.agent_capabilities
        assert capabilities is not None and capabilities.prompt_capabilities is not None
        # The conservative values the embedder chose are advertised verbatim.
        assert capabilities.prompt_capabilities.image is False
        assert capabilities.prompt_capabilities.audio is False
        assert capabilities.prompt_capabilities.embedded_context is True

    async def test_image_block_reaches_the_model_as_binary_content(self) -> None:
        # End-to-end through prompt(): an opted-in image block must arrive in the model's user
        # prompt as the decoded bytes, not be dropped or stringified on the way.
        raw = b'\x89PNG\r\n'
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(TestModel()), prompt_capabilities=schema.PromptCapabilities(image=True)
        )
        client = FakeClient()
        session_id = await _start(adapter, client)

        blocks: list[PromptContentBlock] = [
            schema.TextContentBlock(type='text', text='look'),
            schema.ImageContentBlock(type='image', data=base64.b64encode(raw).decode(), mime_type='image/png'),
        ]
        await adapter.prompt(prompt=blocks, session_id=session_id)

        history = adapter._sessions[session_id].history  # pyright: ignore[reportPrivateUsage]
        prompt_parts = [
            part
            for message in history
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        [user_prompt] = prompt_parts
        assert not isinstance(user_prompt.content, str)
        [image] = [item for item in user_prompt.content if isinstance(item, BinaryContent)]
        assert image.data == raw
        assert image.media_type == 'image/png'

    async def test_name_defaults_to_agent_name(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(), name='my_agent'))
        response = await adapter.initialize(protocol_version=1)
        assert response.agent_info is not None
        assert response.agent_info.name == 'my_agent'

    async def test_new_session_ids_are_unique_with_empty_history(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        first = await adapter.new_session(cwd='.')
        second = await adapter.new_session(cwd='.')
        assert first.session_id != second.session_id


@dataclass
class _Workspace:
    cwd: str


def _workspace_agent() -> Agent[_Workspace, str]:
    """An agent whose only tool reports the workspace cwd carried in its deps."""
    agent = Agent(TestModel(), deps_type=_Workspace)

    @agent.tool
    def where(ctx: RunContext[_Workspace]) -> str:
        return ctx.deps.cwd

    return agent


class TestSessionConfig:
    def test_config_is_an_immutable_value(self) -> None:
        first = ACPSessionConfig(deps=_Workspace(cwd='/x'))
        second = ACPSessionConfig(deps=_Workspace(cwd='/x'))
        assert first == second  # dataclass value equality
        assert first.toolsets is None  # documented default
        with pytest.raises(FrozenInstanceError):
            first.deps = _Workspace(cwd='/y')  # pyright: ignore[reportAttributeAccessIssue]  # frozen

    async def test_factory_receives_setup_and_supplies_deps(self) -> None:
        seen: list[ACPSession] = []

        def make(session: ACPSession) -> ACPSessionConfig[_Workspace]:
            seen.append(session)
            return ACPSessionConfig(deps=_Workspace(cwd=session.cwd))

        # The factory's per-session deps must override this constructor fallback.
        adapter = PydanticAIACPAgent(_workspace_agent(), deps=_Workspace(cwd='/fallback'), session_config=make)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1, client_capabilities=schema.ClientCapabilities())
        mcp = schema.McpServerStdio(name='fs', command='echo', args=[], env=[])
        session = await adapter.new_session(cwd='/projects/app', mcp_servers=[mcp])

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=session.session_id)

        # The factory saw the client's full session setup, nothing silently dropped.
        assert seen[0].cwd == '/projects/app'
        assert [server.name for server in seen[0].mcp_servers] == ['fs']
        assert seen[0].client_capabilities is not None
        # ...and the deps it returned reached the run.
        [(_id, _status, raw_output)] = client.tool_completions()
        assert raw_output == '/projects/app'

    async def test_mcp_servers_without_a_session_config_are_rejected(self) -> None:
        # This adapter does not connect MCP servers itself; a session_config must turn them into
        # toolsets. Without one, a request carrying MCP servers is rejected rather than dropped.
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        adapter.on_connect(FakeClient())
        await adapter.initialize(protocol_version=1)
        mcp = schema.McpServerStdio(name='fs', command='echo', args=[], env=[])

        with pytest.raises(RequestError) as exc:
            await adapter.new_session(cwd='/projects/app', mcp_servers=[mcp])

        assert exc.value.data is not None
        assert 'mcp_servers' in str(exc.value.data)

    async def test_initialize_advertises_configured_mcp_capabilities(self) -> None:
        # A spec-following client only sends HTTP/SSE MCP servers when these are advertised
        # during initialize, so an embedder whose session_config connects them must say so.
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(TestModel()),
            session_config=lambda _session: ACPSessionConfig(deps=None),
            mcp_capabilities=schema.McpCapabilities(http=True, sse=True),
        )
        capabilities = (await adapter.initialize(protocol_version=1)).agent_capabilities
        assert capabilities is not None
        assert capabilities.mcp_capabilities == schema.McpCapabilities(http=True, sse=True)

    async def test_initialize_advertises_no_mcp_capabilities_by_default(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        capabilities = (await adapter.initialize(protocol_version=1)).agent_capabilities
        assert capabilities is not None
        assert capabilities.mcp_capabilities == schema.McpCapabilities(http=False, sse=False)

    def test_mcp_capabilities_without_a_session_config_are_rejected(self) -> None:
        # Advertising HTTP/SSE support without a session_config would invite server
        # definitions that `session/new` then rejects; fail at construction instead.
        with pytest.raises(ValueError, match='session_config'):
            PydanticAIACPAgent(Agent(TestModel()), mcp_capabilities=schema.McpCapabilities(http=True))

    async def test_two_sessions_get_independent_deps(self) -> None:
        adapter = PydanticAIACPAgent(
            _workspace_agent(),
            deps=_Workspace(cwd='/fallback'),
            session_config=lambda s: ACPSessionConfig(deps=_Workspace(cwd=s.cwd)),
        )
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        first = (await adapter.new_session(cwd='/a')).session_id
        second = (await adapter.new_session(cwd='/b')).session_id

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=first)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=second)

        assert [raw_output for _id, _status, raw_output in client.tool_completions()] == ['/a', '/b']

    async def test_async_factory_is_awaited(self) -> None:
        async def make(session: ACPSession) -> ACPSessionConfig[_Workspace]:
            return ACPSessionConfig(deps=_Workspace(cwd=session.cwd))

        adapter = PydanticAIACPAgent(_workspace_agent(), deps=_Workspace(cwd='/fallback'), session_config=make)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd='/async')

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=session.session_id)

        [(_id, _status, raw_output)] = client.tool_completions()
        assert raw_output == '/async'

    async def test_session_toolsets_are_added_to_the_run(self) -> None:
        extra = FunctionToolset[None]()

        @extra.tool
        def extra_tool(ctx: RunContext[None]) -> str:
            return 'from-extra'

        adapter = PydanticAIACPAgent(
            Agent(TestModel()), session_config=lambda _s: ACPSessionConfig(deps=None, toolsets=[extra])
        )
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd='.')

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session.session_id)

        assert 'extra_tool' in {title for _id, title, _status in client.tool_starts()}

    async def test_session_sandbox_is_attached_to_the_run(self, tmp_path: Path) -> None:
        agent: Agent[object, str] = Agent(TestModel(call_tools=['sandbox_working_dir']))

        @agent.tool
        async def sandbox_working_dir(ctx: RunContext[object]) -> str:
            return await ctx.workspace.working_dir()

        client = FakeClient()
        backend = LocalWorkspaceBackend(working_dir=tmp_path)
        adapter = PydanticAIACPAgent(
            agent, session_config=lambda _session: ACPSessionConfig(deps=None, workspace=backend)
        )
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd='.')
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=session.session_id)

        [(_id, _status, raw_output)] = client.tool_completions()
        assert raw_output == str(tmp_path)

    async def test_without_factory_falls_back_to_constructor_deps(self) -> None:
        adapter = PydanticAIACPAgent(_workspace_agent(), deps=_Workspace(cwd='/fixed'))
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session_id = (await adapter.new_session(cwd='.')).session_id

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='where')], session_id=session_id)

        [(_id, _status, raw_output)] = client.tool_completions()
        assert raw_output == '/fixed'


class TestStreaming:
    async def test_text_is_streamed_then_turn_ends(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='hi there')))
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='hello')], session_id=session_id
        )

        assert response.stop_reason == 'end_turn'
        assert set(client.kinds()) == {'agent_message_chunk'}  # streamed as one or more text chunks
        assert client.text() == 'hi there'  # chunks concatenate in order

    async def test_structured_output_is_delivered_as_final_message(self) -> None:
        class Weather(BaseModel):
            city: str
            sunny: bool

        adapter: PydanticAIACPAgent[None, Weather] = PydanticAIACPAgent(Agent(TestModel(), output_type=Weather))
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='weather?')], session_id=session_id
        )

        assert response.stop_reason == 'end_turn'
        # The structured result is serialized to JSON and sent as a single final assistant message.
        assert client.kinds() == ['agent_message_chunk']
        payload = json.loads(client.text())
        assert set(payload) == {'city', 'sunny'}
        assert isinstance(payload['city'], str) and isinstance(payload['sunny'], bool)

    async def test_emit_event_covers_every_part_and_delta_branch(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())

        async def emit(event: AgentStreamEvent) -> None:
            await adapter._emit_event(turn, event)  # pyright: ignore[reportPrivateUsage]

        await emit(PartStartEvent(index=0, part=TextPart(content='hi')))
        await emit(PartStartEvent(index=0, part=TextPart(content='')))  # empty -> no update
        await emit(PartStartEvent(index=0, part=ThinkingPart(content='hmm')))
        await emit(PartStartEvent(index=0, part=ToolCallPart(tool_name='t', tool_call_id='c')))  # no update
        await emit(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='more')))
        await emit(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='think')))
        await emit(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{}')))  # no update

        assert client.events() == [
            ('agent_message_chunk', 'hi'),
            ('agent_thought_chunk', 'hmm'),
            ('agent_message_chunk', 'more'),
            ('agent_thought_chunk', 'think'),
        ]

    async def test_a_retried_tool_result_is_marked_failed(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        event = FunctionToolResultEvent(
            part=ToolReturnPart(content='bad args', tool_name='t', tool_call_id='c1', outcome='retried')
        )

        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())
        await adapter._emit_event(turn, event)  # pyright: ignore[reportPrivateUsage]

        [update] = client.updates
        assert (getattr(update, 'session_update', ''), getattr(update, 'status', None)) == (
            'tool_call_update',
            'failed',
        )

    async def test_non_json_tool_output_does_not_crash_the_stream(self) -> None:
        class NotJson:
            def __str__(self) -> str:
                return 'stringified'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        event = FunctionToolResultEvent(part=ToolReturnPart(tool_name='t', content=NotJson(), tool_call_id='c1'))

        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())
        await adapter._emit_event(turn, event)  # pyright: ignore[reportPrivateUsage]

        [update] = client.updates
        assert getattr(update, 'status', None) == 'completed'
        assert getattr(update, 'raw_output', None) == 'stringified'

    async def test_non_utf8_bytes_tool_output_is_base64_encoded(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        event = FunctionToolResultEvent(part=ToolReturnPart(tool_name='t', content=b'\x80\x81\xff', tool_call_id='c1'))

        # Raw non-UTF-8 bytes must not crash the update; they are base64-encoded.
        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())
        await adapter._emit_event(turn, event)  # pyright: ignore[reportPrivateUsage]

        [update] = client.updates
        assert getattr(update, 'status', None) == 'completed'
        assert isinstance(getattr(update, 'raw_output', None), str)

    async def test_large_text_output_is_chunked_under_the_buffer_limit(self) -> None:
        big = 'x' * (MAX_TEXT_UPDATE_BYTES * 3 + 17)
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text=big)))
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        chunks = [payload for kind, payload in client.events() if kind == 'agent_message_chunk']
        # Split into several updates, each within the byte budget, and losslessly reassembled.
        assert len(chunks) >= 4
        assert all(isinstance(chunk, str) and len(json.dumps(chunk)) - 2 <= MAX_TEXT_UPDATE_BYTES for chunk in chunks)
        assert ''.join(str(chunk) for chunk in chunks) == big

    async def test_prompt_response_reports_token_usage(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='hi')))
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        assert response.usage is not None
        assert response.usage.input_tokens > 0 and response.usage.output_tokens > 0
        assert response.usage.total_tokens == response.usage.input_tokens + response.usage.output_tokens

    async def test_prompt_sends_usage_update_once_per_prompt_with_model_usage_and_window(self) -> None:
        agent = Agent(TestModel(custom_output_text='unused', profile={'context_window': 999}))
        selected_model = TestModel(custom_output_text='done', profile={'context_window': 123_456})
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        with agent.override(model=selected_model):
            first = await adapter.prompt(
                prompt=[schema.TextContentBlock(type='text', text='first')], session_id=session_id
            )
            second = await adapter.prompt(
                prompt=[schema.TextContentBlock(type='text', text='second')], session_id=session_id
            )

        assert first.usage is not None and second.usage is not None
        updates = [item for item in client.updates if isinstance(item, schema.UsageUpdate)]
        assert [(update.used, update.size) for update in updates] == [
            (first.usage.total_tokens, 123_456),
            (second.usage.total_tokens, 123_456),
        ]

    async def test_usage_limit_reports_interrupted_response_usage(self) -> None:
        model = _CompletedFunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=100, output_tokens=20)
            )
        )
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(model), usage_limits=UsageLimits(output_tokens_limit=15)
        )
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        assert response.stop_reason == 'max_tokens'
        [update] = [item for item in client.updates if isinstance(item, schema.UsageUpdate)]
        assert update.used == 120

    async def test_usage_update_reads_the_context_size_not_a_summed_usage(self) -> None:
        # A response whose usage sums several requests (a long decode, a server-side tool loop)
        # carries the input tokens that measure its context; `used` is those plus its output.
        model = _CompletedFunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=300, output_tokens=20),
                metadata={'__pydantic_ai__': {'context_input_tokens': 100}},
            )
        )
        client = FakeClient()
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(model))
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        [update] = [item for item in client.updates if isinstance(item, schema.UsageUpdate)]
        assert update.used == 120

    @pytest.mark.parametrize('output_tokens_limit', [None, 15], ids=['completed', 'interrupted'])
    async def test_usage_update_after_approval_uses_last_request_not_turn_total(
        self, output_tokens_limit: int | None
    ) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if _has_tool_return(messages):
                return ModelResponse(
                    parts=[TextPart(content='done')],
                    usage=RequestUsage(input_tokens=100, cache_read_tokens=30, cache_write_tokens=40, output_tokens=20),
                )
            return ModelResponse(
                parts=[ToolCallPart(tool_name='delete_file', args={'path': 'x'}, tool_call_id='call')],
                usage=RequestUsage(input_tokens=50, output_tokens=10),
            )

        agent = Agent(_CompletedFunctionModel(respond, profile={'context_window': 123_456}))

        @agent.tool_plain(requires_approval=True)
        def delete_file(path: str) -> str:
            return f'deleted {path}'

        usage_limits = UsageLimits(output_tokens_limit=output_tokens_limit) if output_tokens_limit is not None else None
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, usage_limits=usage_limits)
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        assert response.stop_reason == ('max_tokens' if output_tokens_limit is not None else 'end_turn')
        assert response.usage is not None and response.usage.total_tokens == 180
        [update] = [item for item in client.updates if isinstance(item, schema.UsageUpdate)]
        assert (update.used, update.size) == (120, 123_456)

    async def test_usage_update_falls_back_to_default_context_window(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='done')))
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        [update] = [item for item in client.updates if isinstance(item, schema.UsageUpdate)]
        assert update.size == DEFAULT_CONTEXT_WINDOW

    async def test_usage_update_errors_do_not_fail_the_committed_turn(self) -> None:
        class FailingUsageClient(FakeClient):
            async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
                if isinstance(update, schema.UsageUpdate):
                    raise RuntimeError('usage update failed')
                await super().session_update(session_id, update, **kwargs)

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='done')))
        session_id = await _start(adapter, FailingUsageClient())

        response = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        assert response.stop_reason == 'end_turn'
        assert _user_texts(adapter.session_history(session_id) or []) == ['go']

    async def test_usage_sums_across_approval_passes(self) -> None:
        # An approval pause splits the turn into two model passes; the reported usage must cover
        # both, not just the resume.
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient()  # default decider approves
        session_id = await _start(adapter, client)
        approval = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        # Baseline: the same final pass alone (a model that answers 'done' with no tool call).
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'done'

        baseline_adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(FunctionModel(stream_function=stream))
        )
        baseline_session = await _start(baseline_adapter, FakeClient())
        baseline = await baseline_adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=baseline_session
        )

        assert approval.usage is not None and baseline.usage is not None
        # Reporting only the resume pass would equal the baseline's output; the sum must also
        # include the first pass's tool-call output.
        assert approval.usage.output_tokens > baseline.usage.output_tokens


@dataclass
class _RefuseWhenNoText(AbstractCapability[None]):
    """Mark a response with no text and no tool calls as a refusal, so the run ends in `ContentFilterError`."""

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if response.text or response.tool_calls:
            return response
        return replace(response, finish_reason='content_filter')


class TestStopReason:
    """`_finish_reason_to_stop_reason` maps a completed run's finish reason to the ACP stop reason."""

    @pytest.mark.parametrize(
        ('finish_reason', 'expected'),
        [
            ('length', 'max_tokens'),
            ('content_filter', 'refusal'),
            ('stop', 'end_turn'),
            ('tool_call', 'end_turn'),
            (None, 'end_turn'),
        ],
    )
    def test_finish_reason_maps_to_stop_reason(
        self, finish_reason: FinishReason | None, expected: schema.StopReason
    ) -> None:
        assert _finish_reason_to_stop_reason(finish_reason) == expected

    @pytest.mark.parametrize(
        ('check', 'expected'),
        [
            # Raised by pydantic-ai's own checks, so a change to their wording fails here, not silently.
            pytest.param(
                lambda: UsageLimits(request_limit=1).check_before_request(RunUsage(requests=1)),
                'max_turn_requests',
                id='request_limit',
            ),
            pytest.param(
                lambda: UsageLimits(tool_calls_limit=1).check_before_tool_call(RunUsage(tool_calls=2)),
                'max_turn_requests',
                id='tool_calls_limit',
            ),
            pytest.param(
                lambda: UsageLimits(cost_limit=Decimal(1)).check_cost(RunUsage(cost=Decimal(2))),
                'max_turn_requests',
                id='cost_limit',
            ),
            pytest.param(
                lambda: UsageLimits(cost_limit=Decimal(1)).check_before_request(RunUsage(cost=Decimal(2))),
                'max_turn_requests',
                id='cost_limit-before-request',
            ),
            pytest.param(
                lambda: UsageLimits(input_tokens_limit=1).check_tokens(RunUsage(input_tokens=2)),
                'max_tokens',
                id='input_tokens_limit',
            ),
            pytest.param(
                lambda: UsageLimits(input_tokens_limit=1).check_before_request(RunUsage(input_tokens=2)),
                'max_tokens',
                id='input_tokens_limit-before-request',
            ),
            pytest.param(
                lambda: UsageLimits(output_tokens_limit=1).check_tokens(RunUsage(output_tokens=2)),
                'max_tokens',
                id='output_tokens_limit',
            ),
            pytest.param(
                lambda: UsageLimits(total_tokens_limit=1).check_tokens(RunUsage(input_tokens=2)),
                'max_tokens',
                id='total_tokens_limit',
            ),
            pytest.param(
                lambda: UsageLimits(total_tokens_limit=1).check_before_request(RunUsage(input_tokens=2)),
                'max_tokens',
                id='total_tokens_limit-before-request',
            ),
            pytest.param(
                lambda: UsageLimits(per_request_input_tokens_limit=1).check_per_request_input_tokens(2),
                'max_tokens',
                id='per_request_input_tokens_limit',
            ),
        ],
    )
    def test_usage_limit_maps_to_stop_reason(self, check: Callable[[], None], expected: schema.StopReason) -> None:
        with pytest.raises(UsageLimitExceeded) as exc_info:
            check()
        assert _usage_limit_stop_reason(exc_info.value) == expected

    def test_every_usage_limit_has_a_stop_reason(self) -> None:
        """A new `UsageLimits` field must get a deliberate mapping instead of the silent fallback."""
        limit_fields = {f.name for f in fields(UsageLimits) if f.name.endswith('_limit')}
        assert limit_fields == set(_USAGE_LIMIT_STOP_REASONS)

    def test_unrecognized_usage_limit_falls_back_to_max_turn_requests(self) -> None:
        assert _usage_limit_stop_reason(UsageLimitExceeded('Budget exhausted')) == 'max_turn_requests'

    async def test_default_usage_limits_do_not_limit_requests(self) -> None:
        request_count = 0

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            nonlocal request_count
            request_count += 1
            if request_count > 50:
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert response.stop_reason == 'end_turn'
        assert response.usage is not None
        assert request_count == 51
        assert len(adapter._sessions[session_id].history) >= 2  # pyright: ignore[reportPrivateUsage]

    async def test_configured_usage_limits_end_the_turn_with_max_turn_requests(self) -> None:
        request_count = 0
        spins = 0

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            nonlocal request_count
            request_count += 1
            if _last_prompt(messages) == 'next':
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            nonlocal spins
            spins += 1
            return 'again'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, usage_limits=UsageLimits(request_limit=2))
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert response.stop_reason == 'max_turn_requests'
        # Both requests the turn made, and committed, are counted.
        assert response.usage is not None
        assert response.usage.input_tokens > 0
        assert request_count == 2
        # The tools that ran before the limit stay in the history, so the next turn knows about them.
        history = adapter._sessions[session_id].history  # pyright: ignore[reportPrivateUsage]
        assert _last_prompt(history) == 'go'
        assert sum(isinstance(part, ToolReturnPart) for message in history for part in message.parts) == spins == 2

        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'

    @pytest.mark.parametrize(
        'chunks', [[''], [{0: DeltaThinkingPart(content='I should refuse.')}]], ids=['empty', 'thinking-only']
    )
    async def test_refusal_without_text_ends_the_turn_with_refusal(
        self, chunks: list[str | dict[int, DeltaThinkingPart]]
    ) -> None:
        """A refusal with no text ends the turn with `refusal` and commits nothing of the turn.

        Not a VCR test: no provider recording yields this refusal on demand, so it is synthesized with a
        `FunctionModel` and a capability that marks the response `content_filter`.
        """
        follow_up_messages: list[ModelMessage] = []

        async def refuse(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaThinkingPart]]:
            if _last_prompt(messages) == 'next':
                follow_up_messages.extend(messages)
                yield 'done'
                return
            for chunk in chunks:
                yield chunk

        agent = Agent(FunctionModel(stream_function=refuse), deps_type=type(None), capabilities=[_RefuseWhenNoText()])
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert response.stop_reason == 'refusal'
        assert response.usage is not None and response.usage.input_tokens > 0
        # The refused response, which the run's error carries, never reaches the client.
        assert not any('content_filter' in str(update) for update in client.updates)
        # The refused prompt is rolled back with the refusal, so the session carries on and the model
        # is never sent an empty or reasoning-only assistant turn.
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'
        assert not any(isinstance(message, ModelResponse) for message in follow_up_messages)
        prompts = [
            part.content for message in follow_up_messages for part in message.parts if isinstance(part, UserPromptPart)
        ]
        assert prompts == [['next']]

    @pytest.mark.parametrize('after_tool_call', [False, True], ids=['second-turn', 'after-tool-call'])
    async def test_raised_refusal_keeps_the_history_it_did_not_append(self, after_tool_call: bool) -> None:
        """`RaiseContentFilterError` raises before the refused response reaches history: nothing is dropped.

        Not a VCR test: no provider recording yields this refusal on demand, so it is synthesized with a
        `FunctionModel` and a capability that marks the response `content_filter`.
        """
        follow_up_messages: list[ModelMessage] = []

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls]:
            prompt = _last_prompt(messages)
            if prompt == 'three':
                follow_up_messages.extend(messages)
                yield 'done'
            elif prompt == 'two' or (
                isinstance(messages[-1], ModelRequest)
                and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts)
            ):
                yield {0: DeltaThinkingPart(content='I should refuse.')}
            elif after_tool_call:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}
            else:
                yield 'ok'

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[RaiseContentFilterError(), _RefuseWhenNoText()],
        )

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        session_id = await _start(adapter, FakeClient())
        if not after_tool_call:
            await adapter.prompt(
                prompt=[schema.TextContentBlock(type='text', text='one')], session_id=session_id, message_id='m1'
            )
        first = 'go' if after_tool_call else 'two'

        refused = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text=first)], session_id=session_id, message_id='m2'
        )
        assert refused.stop_reason == 'refusal'
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='three')], session_id=session_id, message_id='m3'
        )
        assert follow_up.stop_reason == 'end_turn'

        calls = {part.tool_call_id for m in follow_up_messages for part in m.parts if isinstance(part, ToolCallPart)}
        returns = {
            part.tool_call_id for m in follow_up_messages for part in m.parts if isinstance(part, ToolReturnPart)
        }
        assert calls == returns
        responses = [m for m in follow_up_messages if isinstance(m, ModelResponse)]
        assert len(responses) == 1
        assert bool(calls) == after_tool_call
        prompts = [
            part.content for message in follow_up_messages for part in message.parts if isinstance(part, UserPromptPart)
        ]
        assert prompts == ([['go'], ['three']] if after_tool_call else [['one'], ['three']])

    @pytest.mark.parametrize('response', ['text', 'tool-call'])
    async def test_raised_refusal_on_a_response_with_content_ends_the_turn_with_refusal(self, response: str) -> None:
        """`RaiseContentFilterError` ends the turn with `refusal` for a response with text or tool calls too.

        The turn is stored without the response, so there is no orphan tool call. The client sees the content
        the response streamed before the raise, never its serialized body in an error. Not a VCR test: no provider recording yields this refusal on demand, so it is synthesized with a
        `FunctionModel` and a capability that marks the response `content_filter`.
        """
        follow_up_messages: list[ModelMessage] = []
        refusing = True

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_prompt(messages) == 'next':
                follow_up_messages.extend(messages)
                yield 'done'
            elif response == 'text':
                yield 'I cannot help with that.'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        @dataclass
        class MarkContentFilter(AbstractCapability[None]):
            async def after_model_request(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
            ) -> ModelResponse:
                return replace(response, finish_reason='content_filter') if refusing else response

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[RaiseContentFilterError(), MarkContentFilter()],
        )

        @agent.tool_plain
        def spin() -> str:
            # The refusal is raised before the tool call runs.
            return 'again'  # pragma: no cover

        store = InMemorySessionStore()
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_store=store)
        client = FakeClient()
        session_id = await _start(adapter, client)

        refused = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert refused.stop_reason == 'refusal'
        assert not any('content_filter' in str(update) for update in client.updates)
        stored = await store.load(session_id)
        assert stored is not None
        assert stored.messages == adapter.session_history(session_id)
        assert stored.messages == []

        refusing = False
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'
        assert not any(isinstance(part, ToolCallPart) for m in follow_up_messages for part in m.parts)
        assert not any(isinstance(m, ModelResponse) for m in follow_up_messages)

    async def test_refusal_raised_before_the_request_keeps_the_earlier_response(self) -> None:
        """A `ContentFilterError` raised before the turn's request is built drops no earlier response.

        Not a VCR test: no provider recording yields this refusal on demand, so it is synthesized with a
        `FunctionModel` and a capability that marks the response `content_filter`.
        """
        follow_up_messages: list[ModelMessage] = []
        armed = False

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            if _last_prompt(messages) == 'three':
                follow_up_messages.extend(messages)
            yield 'ok'

        @dataclass
        class RaiseBeforeRequest(AbstractCapability[None]):
            async def before_node_run(self, ctx: RunContext[None], *, node: AgentNode[None]) -> AgentNode[None]:
                if armed and isinstance(node, ModelRequestNode):
                    raise ContentFilterError('blocked before the request')
                return node

            async def after_model_request(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
            ) -> ModelResponse:
                return response if armed else replace(response, finish_reason='content_filter')

        agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[RaiseBeforeRequest()])
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        session_id = await _start(adapter, FakeClient())
        first = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='one')], session_id=session_id, message_id='m1'
        )
        assert first.stop_reason == 'refusal'  # a refusal with text, which the success path reports
        armed = True
        refused = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='two')], session_id=session_id, message_id='m2'
        )
        assert refused.stop_reason == 'refusal'
        armed = False
        await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='three')], session_id=session_id, message_id='m3'
        )

        responses = [m for m in follow_up_messages if isinstance(m, ModelResponse)]
        assert [(m.text, m.finish_reason) for m in responses] == [('ok', 'content_filter')]
        prompts = [part.content for m in follow_up_messages for part in m.parts if isinstance(part, UserPromptPart)]
        # The refused prompt never reached the request, so it is not committed (as for a usage limit there).
        assert prompts == [['one'], ['three']]

    async def test_refusal_raised_after_a_tool_call_response_commits_no_orphan_calls(self) -> None:
        """A `ContentFilterError` raised before a response's tool calls run commits nothing of the turn.

        Not a VCR test: no provider recording yields this refusal on demand, so it is raised from a
        capability hook, as an application guardrail would.
        """
        follow_up_messages: list[ModelMessage] = []
        armed = True

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _last_prompt(messages) == 'next':
                follow_up_messages.extend(messages)
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        @dataclass
        class RaiseOnToolCalls(AbstractCapability[None]):
            async def before_node_run(self, ctx: RunContext[None], *, node: AgentNode[None]) -> AgentNode[None]:
                if armed and isinstance(node, CallToolsNode):
                    raise ContentFilterError('blocked before the tool calls ran')
                return node

        agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[RaiseOnToolCalls()])

        @agent.tool_plain
        def spin() -> str:
            # The refusal is raised before the tool call runs.
            return 'again'  # pragma: no cover

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        session_id = await _start(adapter, FakeClient())
        refused = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )
        assert refused.stop_reason == 'refusal'
        assert adapter.session_history(session_id) == []

        armed = False
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'
        assert not any(isinstance(part, ToolCallPart) for m in follow_up_messages for part in m.parts)

    async def test_tool_calls_limit_commits_the_turn_without_the_unrun_calls(self) -> None:
        """A limit hit before a response's tool calls run leaves those calls out of the committed history."""

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _last_prompt(messages) == 'next':
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, usage_limits=UsageLimits(tool_calls_limit=1))
        session_id = await _start(adapter, FakeClient())

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )
        assert response.stop_reason == 'max_turn_requests'

        history = adapter._sessions[session_id].history  # pyright: ignore[reportPrivateUsage]
        # The call that ran and its result are kept; the second call, stopped before it ran, is not.
        assert isinstance(history[-1], ModelRequest) and history[-1].state != 'interrupted'
        assert sum(isinstance(part, ToolReturnPart) for part in history[-1].parts) == 1
        # The dropped response was still generated, so its tokens are reported with the kept one's.
        committed_input = sum(m.usage.input_tokens for m in history if isinstance(m, ModelResponse))
        assert response.usage is not None
        assert response.usage.input_tokens > committed_input > 0
        # A dangling call would make this prompt fail with "unprocessed tool calls".
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'

    async def test_limit_before_the_first_request_keeps_the_prior_history(self) -> None:
        """A prompt refused before it reached the model is not committed, so the next turn does not resend it."""
        agent = Agent(TestModel())  # never called: the limit refuses the first request
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, usage_limits=UsageLimits(request_limit=0))
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert response.stop_reason == 'max_turn_requests'
        assert adapter._sessions[session_id].history == []  # pyright: ignore[reportPrivateUsage]
        # No request was made, so there is no context reading to report.
        assert not [item for item in client.updates if isinstance(item, schema.UsageUpdate)]

    async def test_limit_inside_a_running_tool_keeps_the_interrupted_call(self) -> None:
        """A limit raised while a tool runs (e.g. a delegate sharing the usage) keeps and fails that call."""

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _last_prompt(messages) == 'next':
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='delegate', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def delegate() -> str:
            raise UsageLimitExceeded('The next request would exceed the request_limit of 1')

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_store=InMemorySessionStore())
        session_id = await _start(adapter, FakeClient())

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )
        assert response.stop_reason == 'max_turn_requests'

        state = adapter._sessions[session_id]  # pyright: ignore[reportPrivateUsage]
        # The call started, so it stays in the history; the next run closes it out as interrupted.
        assert any(isinstance(message, ModelResponse) and message.tool_calls for message in state.history)
        # The committed transcript ends the call as failed, so `session/load` does not replay it as running.
        assert any(getattr(update, 'status', None) == 'failed' for update in state.transcript)
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'

    async def test_limit_on_the_retry_keeps_the_rejected_answer(self) -> None:
        """A limit refusing the retry of a text answer commits that answer, not the unsent retry."""

        class Answer(BaseModel):
            answer: int

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _last_prompt(messages) == 'next':
                yield {0: DeltaToolCall(name='final_result', json_args='{"answer": 1}')}
            else:
                yield 'plain text where an `Answer` is required'

        agent = Agent(FunctionModel(stream_function=stream), output_type=Answer)
        adapter: PydanticAIACPAgent[None, Answer] = PydanticAIACPAgent(agent, usage_limits=UsageLimits(request_limit=1))
        session_id = await _start(adapter, FakeClient())

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )
        assert response.stop_reason == 'max_turn_requests'

        history = adapter._sessions[session_id].history  # pyright: ignore[reportPrivateUsage]
        assert isinstance(history[-1], ModelResponse) and not history[-1].tool_calls
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )
        assert follow_up.stop_reason == 'end_turn'

    async def test_limit_before_the_run_records_anything_keeps_the_prior_history(self) -> None:
        """A limit raised before the run records a message, e.g. by a `before_run` hook, commits nothing."""
        refuse = False

        async def check_budget(ctx: RunContext[Any]) -> None:
            if refuse:
                raise UsageLimitExceeded('The next request would exceed the request_limit of 1')

        agent = Agent(TestModel(), capabilities=[Hooks(before_run=check_budget)])
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        session_id = await _start(adapter, FakeClient())
        first = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )
        assert first.stop_reason == 'end_turn'
        history = list(adapter._sessions[session_id].history)  # pyright: ignore[reportPrivateUsage]

        refuse = True
        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id, message_id='m2'
        )

        assert response.stop_reason == 'max_turn_requests'
        assert adapter._sessions[session_id].history == history  # pyright: ignore[reportPrivateUsage]

    async def test_default_usage_limits_allow_normal_tool_resume(self) -> None:
        request_count = 0

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            nonlocal request_count
            request_count += 1
            if _has_tool_return(messages):
                yield 'done'
            else:
                yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='m1'
        )

        assert response.stop_reason == 'end_turn'
        assert response.usage is not None
        assert request_count == 2
        assert len(adapter._sessions[session_id].history) >= 2  # pyright: ignore[reportPrivateUsage]


class TestChunkText:
    """`chunk_text` bounds the JSON-escaped byte size of each streamed update (see `_serialize`)."""

    def test_ascii_splits_by_byte_budget(self) -> None:
        assert list(chunk_text('x' * 25, budget=10)) == ['x' * 10, 'x' * 10, 'x' * 5]

    def test_empty_text_yields_nothing(self) -> None:
        assert list(chunk_text('')) == []

    def test_non_ascii_stays_within_byte_budget_where_a_char_cap_would_not(self) -> None:
        # Each emoji escapes to a 12-byte surrogate pair under `ensure_ascii=True`, so a char-count
        # cap would let a chunk balloon ~12x and overrun the client's read buffer.
        text = '😀' * 1000
        chunks = list(chunk_text(text, budget=120))
        assert ''.join(chunks) == text
        assert all(len(json.dumps(chunk)) - 2 <= 120 for chunk in chunks)
        assert all(len(chunk) <= 10 for chunk in chunks)  # 120 budget / 12 bytes per emoji

    def test_exact_budget_fit_yields_a_single_chunk(self) -> None:
        # The boundary case for `if chunk and size + char_size > budget`: an exact fit must not
        # split, and one char over must spill into a second chunk -- never an empty trailing one.
        assert list(chunk_text('abcde', budget=5)) == ['abcde']
        assert list(chunk_text('abcdef', budget=5)) == ['abcde', 'f']

    def test_escaped_len_covers_every_character_class(self) -> None:
        assert _escaped_len('"') == 2 and _escaped_len('\n') == 2  # short escapes
        assert _escaped_len('\x00') == 6  # other control char -> \u00XX
        assert _escaped_len('a') == 1  # printable ASCII
        assert _escaped_len('é') == 6  # BMP non-ASCII -> \uXXXX
        assert _escaped_len('😀') == 12  # astral -> surrogate pair


class TestToolCalls:
    async def test_single_tool_call_emits_start_and_completion(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def get_weather(city: str) -> str:
            return f'Sunny in {city}'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='weather?')], session_id=session_id)

        # tool_call (start) precedes its tool_call_update (completion), then the final text.
        kinds = client.kinds()
        assert kinds.index('tool_call') < kinds.index('tool_call_update') < kinds.index('agent_message_chunk')
        # The start carries in_progress status and the raw input; completion carries the result, paired by id.
        [(start_id, title, start_status)] = client.tool_starts()
        [(done_id, done_status, raw_output)] = client.tool_completions()
        assert (title, start_status) == ('get_weather', 'in_progress')
        assert start_id == done_id and done_status == 'completed'
        assert raw_output == 'Sunny in a'  # TestModel fills string args with 'a'

    async def test_multiple_tools_are_all_surfaced(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def tool_a() -> str:
            return 'a'

        @agent.tool_plain
        def tool_b() -> str:
            return 'b'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        starts = client.tool_starts()
        completions = client.tool_completions()
        assert {title for _id, title, _status in starts} == {'tool_a', 'tool_b'}
        # Every start has exactly one matching completion, paired by tool_call_id, all completed.
        start_ids = {sid for sid, _t, _s in starts}
        done = {did: status for did, status, _out in completions}
        assert set(done) == start_ids
        assert all(status == 'completed' for status in done.values())


def _path_deleting_agent(deleted: list[str]) -> Agent[None, str]:
    """An agent that calls `delete_file(path=<latest user text>)`, requiring approval each turn."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if _has_tool_return(messages):
            yield 'done'
            return
        latest = _user_texts(messages)[-1]
        yield {0: DeltaToolCall(name='delete_file', json_args=json.dumps({'path': latest}))}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain(requires_approval=True)
    def delete_file(path: str) -> str:
        deleted.append(path)
        return 'deleted'

    return agent


class TestPermission:
    async def test_allow_once_runs_the_tool(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id
        )

        assert response.stop_reason == 'end_turn'
        assert len(client.permission_requests) == 1
        assert client.permission_requests[0].title == 'delete_file'
        assert executed == ['x']

    async def test_reject_once_skips_the_tool(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'reject_once')
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id
        )

        assert response.stop_reason == 'end_turn'
        assert executed == []

    async def test_rejected_tool_starts_pending_then_failed(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'reject_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        # An approval-gated call starts as `pending` (never shown as running before approval) and,
        # when rejected, goes straight to `failed` without an intervening `in_progress`. One start,
        # no duplicate on resume, and the tool never ran.
        [(_id, title, start_status)] = client.tool_starts()
        assert (title, start_status) == ('delete_file', 'pending')
        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'failed'),
        ]
        assert executed == []
        # The failed update carries the denial as its output, so the client can show why.
        [(_cid, _status, raw_output)] = client.tool_completions()
        assert 'Rejected by the client.' in str(raw_output)

    async def test_approved_tool_starts_pending_then_in_progress_then_completed(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        # The lifecycle moves forward only: `pending` while awaiting approval, `in_progress`
        # once the client approves, then `completed`.
        [(_id, title, start_status)] = client.tool_starts()
        assert (title, start_status) == ('delete_file', 'pending')
        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'in_progress'),
            ('tool_call_update', 'completed'),
        ]
        assert executed == ['x']

    async def test_for_run_built_approval_tool_is_corrected_to_pending_before_rejection(self) -> None:
        # A `for_run()`-built approval tool is invisible to the pre-run scan (#820), so its call
        # starts announced as running; the run's own approval report corrects it to `pending`
        # before the decision, and a rejection then renders as failed, never as executed.
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(_calls_tool_each_turn(DeltaToolCall(name='delete_file', json_args='{"path": "x"}'))),
            session_config=_for_run_approval_session(executed),
        )
        client = FakeClient(decider=lambda _call: 'reject_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        [(_id, _title, start_status)] = client.tool_starts()
        assert start_status == 'in_progress'  # the pre-run scan could not flag this tool
        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'pending'),
            ('tool_call_update', 'failed'),
        ]
        assert executed == []

    async def test_for_run_built_approval_tool_promotes_after_approval(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(_calls_tool_each_turn(DeltaToolCall(name='delete_file', json_args='{"path": "x"}'))),
            session_config=_for_run_approval_session(executed),
        )
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        # Corrected to `pending` before the dialog, then promoted once approved, then completed.
        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'pending'),
            ('tool_call_update', 'in_progress'),
            ('tool_call_update', 'completed'),
        ]
        assert executed == ['x']

    async def test_for_run_built_approval_tool_always_reject_is_never_rendered_as_running(self) -> None:
        # The always-reject path sends no permission dialog at all, so without the correction the
        # call would go straight from its `in_progress` start to `failed`, as if it had run.
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(_calls_tool_each_turn(DeltaToolCall(name='delete_file', json_args='{"path": "x"}'))),
            session_config=_for_run_approval_session(executed),
        )
        client = FakeClient(decider=lambda _call: 'reject_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'pending'),
            ('tool_call_update', 'failed'),
        ]
        assert executed == []

    async def test_body_raised_approval_tool_stays_in_progress(self) -> None:
        # A statically-known tool that raises `ApprovalRequired` from its body has already started
        # executing, so it is NOT corrected to `pending`: the run's approval report only downgrades
        # calls whose tool the pre-run scan could not see.
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_body_raises_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'reject_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        [(_id, _title, start_status)] = client.tool_starts()
        assert start_status == 'in_progress'  # the tool did start, so it is never shown as pending
        tool_events = [event for event in client.events() if event[0] in ('tool_call', 'tool_call_update')]
        assert tool_events == [
            ('tool_call', 'delete_file'),
            ('tool_call_update', 'failed'),
        ]
        # The side effect ran before the approval question, exactly as the docs describe.
        assert executed == ['x']

    async def test_approval_turn_with_a_store_persists_each_update_once(self) -> None:
        # The turn pauses for approval and resumes, accumulating updates across passes. The
        # persisted transcript must be the user's prompt plus what the client saw, with no
        # duplicated tool-call start.
        store = InMemorySessionStore()
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent([]), session_store=store)
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        stored = await store.load(session_id)
        assert stored is not None
        persisted_updates = [update for update in client.updates if not isinstance(update, schema.UsageUpdate)]
        assert stored.updates == [
            schema.UserMessageChunk(
                session_update='user_message_chunk', content=schema.TextContentBlock(type='text', text='delete')
            ),
            *persisted_updates,
        ]

    @pytest.mark.moves_cache_prefix(reason='Switching MCP servers between turns changes the bridge tool name.')
    @pytest.mark.parametrize('prefix', ['', 'shared'])
    async def test_remembered_mcp_approval_is_scoped_to_one_server(self, tmp_path: Path, prefix: str) -> None:
        pytest.importorskip('fastmcp')
        from fastmcp import FastMCP

        from pydantic_ai.capabilities import MCP

        executed: list[str] = []

        def server(name: str) -> FastMCP:
            local = FastMCP(name)

            @local.tool
            def add(a: int, b: int) -> int:
                executed.append(name)
                return a + b

            return local

        # CombinedToolset requires unique names before folding, so expose one server per turn.
        servers = {name: server(name) for name in ('one', 'two')}
        tool_name = 'shared_add' if prefix else 'add'
        bridges: list[str] = []

        class SelectedServer(AbstractCapability[None]):
            async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
                return MCP[None](local=servers[target], id=target, tool_prefix=prefix or False).with_authority('none')

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _has_tool_return(messages):
                yield 'done'
            else:
                (bridge,) = [tool.name for tool in info.function_tools if tool.name.startswith('call_mcp_')]
                bridges.append(bridge)
                yield {
                    0: DeltaToolCall(
                        name=bridge,
                        json_args=json.dumps({'tool_name': tool_name, 'args_json': '{"a":1,"b":2}'}),
                    )
                }

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[
                SelectedServer(),
                Permissions[None](rules=[PermissionRule('ask')]),
            ],
        )
        client = FakeClient(decider=lambda _: 'allow_always' if not executed else 'reject_once')
        async with wire_agent(PydanticAIACPAgent(agent), client) as (conn, _):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            for target, count in [('one', 1), ('two', 2), ('one', 2)]:
                result = await conn.prompt(
                    session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='add')]
                )
                assert result.stop_reason == 'end_turn'
                assert len(client.permission_requests) == count
                assert client.permission_requests[-1].title == tool_name
                assert client.permission_requests[-1].raw_input == {'a': 1, 'b': 2}
        # Each gate tool is named for its capability's id, whatever the tools' shared prefix.
        assert bridges[0] == bridges[2] != bridges[1]
        assert executed == ['one', 'one']

    async def test_allow_always_skips_the_prompt_on_later_turns(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete again')], session_id=session_id)

        # The client is asked exactly once; the second turn auto-approves.
        assert len(client.permission_requests) == 1
        assert executed == ['x', 'x']

    async def test_a_call_only_a_person_may_approve_runs_on_the_clients_answer_and_is_asked_each_time(self) -> None:
        """The client's answer is recorded as the person's, and "Always allow" doesn't cover a `person_only` call."""
        executed: list[str] = []
        managed = Permissions[None](managed_rules=[PermissionRule('ask', tools=['delete_file'])])
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed, managed))
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete again')], session_id=session_id)

        assert len(client.permission_requests) == 2
        assert executed == ['x', 'x']

    async def test_reject_always_skips_the_prompt_on_later_turns(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'reject_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete again')], session_id=session_id)

        assert len(client.permission_requests) == 1
        assert executed == []

    async def test_always_allow_is_scoped_to_the_tool(self) -> None:
        ran: list[str] = []

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _has_tool_return(messages):
                yield 'done'
                return
            latest = _user_texts(messages)[-1]
            yield {0: DeltaToolCall(name='keep' if 'keep' in latest else 'other', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain(requires_approval=True)
        def keep() -> str:
            ran.append('keep')
            return 'kept'

        @agent.tool_plain(requires_approval=True)
        def other() -> str:
            ran.append('other')
            return 'done'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='keep it')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='other now')], session_id=session_id)

        # Always-allow for `keep` must not auto-approve a different tool: `other` is still asked.
        assert len(client.permission_requests) == 2
        assert ran == ['keep', 'other']

    async def test_always_allow_is_scoped_to_the_exact_call_by_default(self) -> None:
        deleted: list[str] = []
        adapter = PydanticAIACPAgent(_path_deleting_agent(deleted))
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='tmp.txt')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='.env')], session_id=session_id)

        # "Always allow delete_file(path='tmp.txt')" must NOT auto-approve delete_file(path='.env'):
        # the second call has a different scope, so the client is asked again.
        assert len(client.permission_requests) == 2
        assert deleted == ['tmp.txt', '.env']

    async def test_always_allow_survives_reordered_json_string_args(self) -> None:
        deleted: list[str] = []

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _has_tool_return(messages):
                yield 'done'
                return
            # The same logical call each turn, but the model serializes the argument keys in a
            # different order (as streaming providers do). The remembered "always allow" must still
            # match: the scope is keyed on the canonicalized arguments, not their raw text.
            first_turn = len(_user_texts(messages)) == 1
            args = '{"path": "x", "force": true}' if first_turn else '{"force": true, "path": "x"}'
            yield {0: DeltaToolCall(name='delete_file', json_args=args)}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain(requires_approval=True)
        def delete_file(path: str, force: bool) -> str:
            deleted.append(path)
            return 'deleted'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='again')], session_id=session_id)

        # One prompt only: the reordered second call resolves to the same scope and auto-approves.
        assert len(client.permission_requests) == 1
        assert deleted == ['x', 'x']

    @pytest.mark.parametrize('answer', ['allow_always', 'reject_always'])
    async def test_person_only_is_never_remembered(self, tmp_path: Path, answer: str) -> None:
        from pydantic_ai.capabilities import LocalWorkspace

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _has_tool_return(messages):
                yield 'done'
                return
            args = {'path': _user_texts(messages)[-1], 'content': 'x'}
            yield {0: DeltaToolCall(name='write_file', json_args=json.dumps(args))}

        (tmp_path / 'secret').mkdir()
        agent = Agent(
            FunctionModel(stream_function=stream),
            capabilities=[
                LocalWorkspace(tmp_path),
                FileSystem(),
                Permissions('read-only', protected_paths=('secret',)),
            ],
        )
        adapter = PydanticAIACPAgent(agent, permission_policy=lambda call: call.tool_name)
        client = FakeClient(decider=lambda _call: answer)
        session_id = await _start(adapter, client)
        for path in ('secret/a', 'normal', 'secret/b'):
            await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text=path)], session_id=session_id)

        assert len(client.permission_requests) == 3
        assert client.permission_options[0] == client.permission_options[2] == ['allow_once', 'reject_once']
        assert (tmp_path / 'secret/b').exists() is (answer == 'allow_always')

    async def test_permission_policy_can_widen_scope_to_the_tool_name(self) -> None:
        deleted: list[str] = []
        adapter = PydanticAIACPAgent(_path_deleting_agent(deleted), permission_policy=lambda call: call.tool_name)
        client = FakeClient(decider=lambda _call: 'allow_always')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='tmp.txt')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='.env')], session_id=session_id)

        # Widening the scope to the tool name makes one "always allow" cover any later arguments.
        assert len(client.permission_requests) == 1
        assert deleted == ['tmp.txt', '.env']

    async def test_oversized_tool_output_is_truncated_in_the_update(self) -> None:
        big = 'y' * (MAX_RAW_FIELD_CHARS * 2)
        agent = Agent(TestModel())

        @agent.tool_plain
        def big_tool() -> str:
            return big

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        [(_id, status, raw_output)] = client.tool_completions()
        assert status == 'completed'
        # The whole payload would overrun one notification, so it is replaced with a bounded marker.
        serialized = json.dumps(raw_output)
        assert '"truncated": true' in serialized
        assert '"original_length"' in serialized
        # The marker is far smaller than the original payload (which was twice the cap).
        assert len(serialized) <= MAX_RAW_FIELD_CHARS + 1024

    async def test_always_decisions_are_isolated_per_session(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: 'allow_always')
        first = await _start(adapter, client)
        second = (await adapter.new_session(cwd='.')).session_id

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=first)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=second)

        # "Always allow" in the first session does not carry into the second.
        assert len(client.permission_requests) == 2

    async def test_mixed_approvals_in_one_turn(self) -> None:
        ran: list[str] = []
        model = _calls_tool_each_turn(
            DeltaToolCall(name='keep', json_args='{}'),
            DeltaToolCall(name='drop', json_args='{}'),
        )
        agent = Agent(model)

        @agent.tool_plain(requires_approval=True)
        def keep() -> str:
            ran.append('keep')
            return 'kept'

        @agent.tool_plain(requires_approval=True)
        def drop() -> str:  # pragma: no cover - rejected by the client, so never executed
            ran.append('drop')
            return 'dropped'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda call: 'allow_once' if call.title == 'keep' else 'reject_once')
        session_id = await _start(adapter, client)

        response = await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        assert response.stop_reason == 'end_turn'
        assert len(client.permission_requests) == 2
        assert ran == ['keep']  # only the approved tool executed

    async def test_cancel_while_a_permission_request_is_in_flight(self) -> None:
        # The spec's normal cancellation interleaving: the user hits stop while a permission
        # dialog is open, so session/cancel races the unanswered request. The turn must end
        # `cancelled` and the pending tool call must be driven to a terminal status.
        requested = asyncio.Event()

        class _BlockedPermissionClient(FakeClient):
            async def request_permission(
                self,
                session_id: str,
                tool_call: schema.ToolCallUpdate,
                options: list[schema.PermissionOption],
                **kwargs: object,
            ) -> schema.RequestPermissionResponse:
                requested.set()
                await asyncio.Event().wait()  # the dialog is never answered; cancel unwinds the turn
                raise AssertionError('unreachable')  # pragma: no cover

        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = _BlockedPermissionClient()
        session_id = await _start(adapter, client)

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(requested.wait(), timeout=5)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'
        assert executed == []  # the tool never ran
        [(start_id, _title, start_status)] = client.tool_starts()
        assert start_status == 'pending'  # announced as awaiting approval
        assert (start_id, 'failed') in [(cid, status) for cid, status, _out in client.tool_completions()]
        # The unanswered approval call is closed out, so the next prompt is not refused for it.
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id
        )
        assert follow_up.stop_reason == 'end_turn'

    async def test_cancel_during_permission_cancels_the_turn(self) -> None:
        executed: list[str] = []
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent(executed))
        client = FakeClient(decider=lambda _call: None)  # dismissed dialog -> cancelled outcome
        session_id = await _start(adapter, client)

        response = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id, message_id='msg-1'
        )

        assert response.stop_reason == 'cancelled'
        assert executed == []
        # The tool the dismissed dialog was for is closed out as failed, not left pending forever.
        assert 'failed' in [status for _id, status, _out in client.tool_completions()]
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id
        )
        assert follow_up.stop_reason == 'end_turn'
        assert executed == []

    async def test_external_tool_calls_are_rejected(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        requests = DeferredToolRequests(calls=[ToolCallPart(tool_name='run_remote', tool_call_id='c1')])
        state = SessionState(session_id='sid', config=ACPSessionConfig(deps=None), cwd='.')
        turn = _TurnState(conn=FakeClient(), session_id='sid', cwd='.', approval_names=frozenset())
        with pytest.raises(RequestError) as exc:
            await adapter._resolve_approvals(turn, state, requests)  # pyright: ignore[reportPrivateUsage]
        assert exc.value.data is not None
        assert 'external tool execution' in str(exc.value.data)
        assert 'run_remote' in str(exc.value.data)

    def test_approval_names_come_from_function_toolsets_only(self) -> None:
        # A non-`FunctionToolset` session toolset cannot expose `requires_approval` without a live
        # run context, so it contributes nothing to either static name set and its calls start
        # `in_progress`.

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_approval_agent([]))
        config: ACPSessionConfig[None] = ACPSessionConfig(deps=None, toolsets=[CombinedToolset([])])

        names, plain = adapter._scan_approval_names(config)  # pyright: ignore[reportPrivateUsage]

        assert names == frozenset({'delete_file'})
        assert plain == frozenset()


class TestCancellation:
    async def test_cancel_stops_an_in_flight_turn(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        turn = asyncio.ensure_future(
            adapter.prompt(
                prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id, message_id='msg-1'
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'

    async def test_cancel_during_usage_update_returns_cancelled(self) -> None:
        usage_started = asyncio.Event()

        class BlockedUsageClient(FakeClient):
            async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
                if isinstance(update, schema.UsageUpdate):
                    usage_started.set()
                    await asyncio.Event().wait()
                else:
                    await super().session_update(session_id, update, **kwargs)

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='done')))
        session_id = await _start(adapter, BlockedUsageClient())

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(usage_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=READINESS_WAIT_TIMEOUT)

        # The turn was committed before the notification, so it keeps its history and usage.
        assert response.stop_reason == 'cancelled'
        assert response.usage is not None and response.usage.total_tokens > 0
        assert _user_texts(adapter.session_history(session_id) or []) == ['go']

    async def test_cancel_closes_out_in_flight_tool_calls(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'
        # The tool was announced `in_progress`; cancelling drives it to a terminal `failed` so the
        # client stops rendering it as running.
        [(start_id, _title, start_status)] = client.tool_starts()
        assert start_status == 'in_progress'
        assert (start_id, 'failed') in [(cid, status) for cid, status, _out in client.tool_completions()]

    async def test_fail_outstanding_tool_calls_closes_only_unfinished(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())
        turn.started.update({'c1', 'c2'})
        turn.resulted.add('c2')  # c2 already has a terminal result; only c1 is still outstanding

        await adapter._fail_outstanding_tool_calls(turn)  # pyright: ignore[reportPrivateUsage]

        assert [(cid, status) for cid, status, _out in client.tool_completions()] == [('c1', 'failed')]

    async def test_fail_outstanding_tool_calls_with_none_outstanding_is_a_noop(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        turn = _TurnState(conn=client, session_id='sid', cwd='.', approval_names=frozenset())

        await adapter._fail_outstanding_tool_calls(turn)  # pyright: ignore[reportPrivateUsage]

        assert client.tool_completions() == []

    async def test_cancel_keeps_the_completed_tool_exchange_for_the_next_turn(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[list[ModelMessage]] = []

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            calls.append(messages)
            if _last_prompt(messages) == 'next':
                yield 'done'
            elif not any(isinstance(part, ToolReturnPart) for m in messages for part in m.parts):
                yield {0: DeltaToolCall(name='write', json_args='{}')}
            else:
                yield {0: DeltaToolCall(name='slow_tool', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def write() -> str:
            return 'written'

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        session_id = await _start(adapter, FakeClient())

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=READINESS_WAIT_TIMEOUT)
        assert response.stop_reason == 'cancelled'

        # The prompt and the completed `write` exchange survive; the cut-short call is closed out.
        history = adapter.session_history(session_id)
        assert history is not None
        assert _user_texts(history) == ['go']
        returns = [
            part for m in history if isinstance(m, ModelRequest) for part in m.parts if isinstance(part, ToolReturnPart)
        ]
        assert [part.tool_name for part in returns] == ['write', 'slow_tool']
        assert returns[0].content == 'written'
        assert returns[1].metadata == {'pydantic_ai_synthesized_tool_return': True}

        # The next prompt sees all of it and is not refused for the dangling call.
        follow_up = await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id
        )
        assert follow_up.stop_reason == 'end_turn'
        assert _user_texts(calls[-1]) == ['go', 'next']
        assert any(
            isinstance(part, ToolReturnPart) and part.content == 'written' for m in calls[-1] for part in m.parts
        )

    async def test_cancel_before_the_model_answers_keeps_the_prompt(self) -> None:
        started = asyncio.Event()

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _last_prompt(messages) == 'next':
                yield 'done'
            else:
                started.set()
                await asyncio.Event().wait()  # the model never answers; cancel unwinds the turn
                yield 'unreachable'  # pragma: no cover

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(FunctionModel(stream_function=stream)))
        session_id = await _start(adapter, FakeClient())

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel(session_id=session_id)
        assert (await asyncio.wait_for(turn, timeout=READINESS_WAIT_TIMEOUT)).stop_reason == 'cancelled'

        history = adapter.session_history(session_id)
        assert history is not None and _user_texts(history) == ['go']
        assert (
            await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='next')], session_id=session_id)
        ).stop_reason == 'end_turn'

    async def test_cancel_before_the_prompt_reaches_the_run_commits_nothing(self) -> None:
        store = InMemorySessionStore()
        entered = asyncio.Event()

        class _SlowEntryToolset(FunctionToolset[None]):
            async def __aenter__(self) -> Self:
                entered.set()
                await asyncio.Event().wait()  # still connecting when the cancel lands
                raise AssertionError('unreachable')  # pragma: no cover

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            Agent(TestModel()),
            session_store=store,
            session_config=lambda _s: ACPSessionConfig(deps=None, toolsets=[_SlowEntryToolset()]),
        )
        session_id = await _start(adapter, FakeClient())

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(entered.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel(session_id=session_id)
        assert (await asyncio.wait_for(turn, timeout=READINESS_WAIT_TIMEOUT)).stop_reason == 'cancelled'

        assert adapter.session_history(session_id) == []
        stored = await store.load(session_id)
        assert stored is not None and stored.messages == [] and stored.updates == []

    async def test_cancelled_turn_with_a_store_persists_what_it_did(self) -> None:
        store = InMemorySessionStore()
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_store=store)
        client = FakeClient()
        session_id = await _start(adapter, client)
        before = await store.load(session_id)

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await adapter.cancel(session_id=session_id)
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'
        # The store holds the cancelled turn alongside the live history, so `session/load` restores it.
        assert before is not None and before.messages == [] and before.updates == []
        stored = await store.load(session_id)
        assert stored is not None
        assert stored.messages == adapter.session_history(session_id)
        assert _user_texts(stored.messages) == ['go']
        assert stored.updates  # the replayable transcript: the prompt and the failed tool call

    async def test_cancel_during_terminal_create_kills_the_terminal_end_to_end(self) -> None:
        # The full leak path: session/cancel raw-cancels the turn (which pierces anyio shields)
        # while the editor-native terminal create is in flight. The client started the command
        # regardless, so the late-learned terminal must still be killed and released.
        client = RecordingClient(block_create=True)
        agent = Agent(TestModel(call_tools=['run_command']))
        toolset = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            agent, session_config=lambda _session: ACPSessionConfig(deps=None, toolsets=[toolset])
        )
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd='/ws')

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='run')], session_id=session.session_id)
        )
        await asyncio.wait_for(client.create_event.wait(), timeout=5)
        await adapter.cancel(session_id=session.session_id)
        client.release_create.set()  # the client answers the create only after the cancellation
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'
        assert client.killed == ['term-1']
        assert client.released == ['term-1']

    async def test_double_cancel_is_idempotent(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await adapter.cancel(session_id=session_id)
        await adapter.cancel(session_id=session_id)  # a repeated cancel must not raise or wedge the turn
        response = await asyncio.wait_for(turn, timeout=5)
        assert response.stop_reason == 'cancelled'

    async def test_cancel_unknown_session_is_a_noop(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        adapter.on_connect(FakeClient())
        await adapter.cancel(session_id='no-such-session')  # must not raise

    async def test_cancel_idle_session_is_a_noop(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        session_id = await _start(adapter, client)
        # An existing session with no in-flight turn: cancel must not raise and leaves no turn.
        await adapter.cancel(session_id=session_id)
        assert adapter._sessions[session_id].active_turn is None  # pyright: ignore[reportPrivateUsage]

    async def test_teardown_cancellation_during_a_session_cancel_still_propagates(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        prompt_task = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        # A session/cancel and connection teardown race: the prompt handler itself is cancelled
        # while the turn it just cancelled is still unwinding. Its own cancellation must win --
        # answering a request the connection already abandoned would deadlock its shutdown.
        await adapter.cancel(session_id=session_id)
        prompt_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(prompt_task, timeout=5)

    async def test_teardown_cancellation_racing_a_cancelled_permission_dialog_propagates(self) -> None:
        executed: list[str] = []
        agent = _approval_agent(executed)
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: None)  # the user dismisses the dialog
        session_id = await _start(adapter, client)

        prompt_task = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        # prompt() sets active_turn once it holds the session lock; acquiring it is a checkpoint.
        session = adapter._sessions[session_id]  # pyright: ignore[reportPrivateUsage]
        with anyio.fail_after(5):
            while session.active_turn is None:
                await asyncio.sleep(0)
        turn = session.active_turn
        # Tear the prompt handler down in the same tick the dismissed dialog ends the turn: the
        # turn's internal rollback signal must not escape (or replace) the handler's cancellation.
        turn.add_done_callback(lambda _turn: prompt_task.cancel())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(prompt_task, timeout=5)
        assert executed == []

    async def test_outer_cancellation_propagates_and_stops_the_inner_turn(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        tool_finished = False
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            nonlocal tool_finished
            started.set()
            await release.wait()
            tool_finished = True  # pragma: no cover - cancelled before returning
            return 'done'  # pragma: no cover - cancelled before returning

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        # Cancel the prompt coroutine itself (not via adapter.cancel) - e.g. connection teardown.
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        # The inner turn was stopped rather than orphaned, so the tool never completed.
        await asyncio.sleep(0)
        assert tool_finished is False


class TestMultiTurn:
    async def test_session_history_returns_committed_history_only(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        session_id = await _start(adapter, client)

        assert adapter.session_history(session_id) == []
        assert adapter.session_history('no-such-session') is None

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='first')], session_id=session_id)
        first_history = adapter.session_history(session_id)
        assert first_history is not None
        assert _user_texts(first_history) == ['first']

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='second')], session_id=session_id)
        second_history = adapter.session_history(session_id)
        assert second_history is not None
        assert len(second_history) > len(first_history)
        assert _user_texts(second_history) == ['first', 'second']

        started = asyncio.Event()
        release = asyncio.Event()
        cancel_agent = Agent(TestModel())

        @cancel_agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled before returning

        cancel_adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(cancel_agent)
        cancel_session_id = await _start(cancel_adapter, FakeClient())
        before_cancel = cancel_adapter.session_history(cancel_session_id)
        turn = asyncio.ensure_future(
            cancel_adapter.prompt(
                prompt=[schema.TextContentBlock(type='text', text='cancel me')], session_id=cancel_session_id
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await cancel_adapter.cancel(session_id=cancel_session_id)
        response = await asyncio.wait_for(turn, timeout=5)

        assert response.stop_reason == 'cancelled'
        # The cancelled turn is committed (see `test_cancel_keeps_the_completed_tool_exchange_for_the_next_turn`).
        assert before_cancel == []
        cancelled_history = cancel_adapter.session_history(cancel_session_id)
        assert cancelled_history is not None and _user_texts(cancelled_history) == ['cancel me']

    async def test_history_persists_across_turns(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='first')], session_id=session_id)
        first_len = len(adapter._sessions[session_id].history)  # pyright: ignore[reportPrivateUsage]
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='second')], session_id=session_id)
        second_len = len(adapter._sessions[session_id].history)  # pyright: ignore[reportPrivateUsage]

        assert first_len >= 2
        assert second_len > first_len  # the second turn appended to, not replaced, history

    async def test_sessions_are_isolated(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        first = await _start(adapter, client)
        second = (await adapter.new_session(cwd='.')).session_id

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='hi')], session_id=first)

        assert len(adapter._sessions[first].history) >= 2  # pyright: ignore[reportPrivateUsage]
        assert adapter._sessions[second].history == []  # pyright: ignore[reportPrivateUsage]

    async def test_concurrent_turns_on_one_session_are_serialized(self) -> None:
        # A tool that records how many turns are running at once; the lock should keep it at 1.
        active = 0
        max_active = 0
        agent = Agent(_calls_tool_each_turn(DeltaToolCall(name='work', json_args='{}')))

        @agent.tool_plain
        async def work() -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return 'ok'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        responses = await asyncio.gather(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='one')], session_id=session_id),
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='two')], session_id=session_id),
        )

        assert [r.stop_reason for r in responses] == ['end_turn', 'end_turn']
        assert max_active == 1  # the two turns never overlapped
        assert _user_texts(adapter._sessions[session_id].history) == ['one', 'two']  # pyright: ignore[reportPrivateUsage]

    async def test_second_turn_receives_prior_history(self) -> None:
        seen_user_prompts: list[list[str]] = []

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen_user_prompts.append(_user_texts(messages))
            yield 'ok'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(FunctionModel(stream_function=stream)))
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='first')], session_id=session_id)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='second')], session_id=session_id)

        # The model's first turn saw only 'first'; the second turn saw the full history.
        assert seen_user_prompts[0] == ['first']
        assert seen_user_prompts[1] == ['first', 'second']

    async def test_concurrent_turns_on_distinct_sessions(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        sessions = [(await adapter.new_session(cwd='.')).session_id for _ in range(4)]

        await asyncio.gather(
            *(adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='hi')], session_id=s) for s in sessions)
        )

        for s in sessions:
            assert len(adapter._sessions[s].history) >= 2  # pyright: ignore[reportPrivateUsage]


class TestSessionClose:
    async def test_close_discards_session_state(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        client = FakeClient()
        session_id = await _start(adapter, client)
        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='hi')], session_id=session_id)

        await adapter.close_session(session_id=session_id)

        assert session_id not in adapter._sessions  # pyright: ignore[reportPrivateUsage]
        # A prompt after close is rejected like any unknown session.
        with pytest.raises(RequestError):
            await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='again')], session_id=session_id)

    async def test_close_unknown_session_is_a_noop(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        adapter.on_connect(FakeClient())
        assert await adapter.close_session(session_id='missing') is not None  # does not raise

    async def test_teardown_cancellation_of_close_while_the_turn_unwinds_propagates(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        hold_unwind = asyncio.Event()
        unwinding = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            try:
                await release.wait()
                return 'done'  # pragma: no cover - cancelled by close
            finally:
                unwinding.set()
                await hold_unwind.wait()  # keep the turn's unwind in flight

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)
        prompt_task = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)

        close_task = asyncio.ensure_future(adapter.close_session(session_id=session_id))
        await asyncio.wait_for(unwinding.wait(), timeout=5)
        # The connection tears the close handler down while it waits for the turn's unwind; the
        # handler's own cancellation must propagate, not be mistaken for the turn's.
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=5)

        hold_unwind.set()
        response = await asyncio.wait_for(prompt_task, timeout=5)
        assert response.stop_reason == 'cancelled'

    async def test_queued_prompt_is_rejected_when_the_session_closes_mid_wait(self) -> None:
        store = InMemorySessionStore()
        started = asyncio.Event()
        release = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            await release.wait()
            return 'done'  # pragma: no cover - cancelled by close

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_store=store)
        client = FakeClient()
        session_id = await _start(adapter, client)
        snapshot = await store.load(session_id)

        first = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='one')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        # A second prompt queues on the session's turn lock behind the in-flight first turn.
        queued = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='two')], session_id=session_id)
        )
        await asyncio.sleep(0)
        await adapter.close_session(session_id=session_id)

        assert (await asyncio.wait_for(first, timeout=5)).stop_reason == 'cancelled'
        # The queued prompt must not run against the discarded session state: it would be
        # uncancellable (cancel no longer finds it) and would persist over the closed session.
        with pytest.raises(RequestError) as excinfo:
            await asyncio.wait_for(queued, timeout=5)
        assert excinfo.value.code == -32002
        assert excinfo.value.data == {
            'sessionId': session_id,
            'reason': 'session was closed while the prompt was queued',
        }
        assert await store.load(session_id) == snapshot

    async def test_close_awaits_the_in_flight_turn_before_returning(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        unwound = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow_tool() -> str:
            started.set()
            try:
                await release.wait()  # released only by cancellation
                return 'done'  # pragma: no cover - cancelled by close
            finally:
                unwound.set()

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)
        turn = asyncio.ensure_future(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        )
        await asyncio.wait_for(started.wait(), timeout=5)

        await adapter.close_session(session_id=session_id)

        # close awaited the cancelled turn: the tool's cancellation has fully unwound (its `finally`
        # ran) before close returned, rather than racing the client's close response.
        assert unwound.is_set()
        response = await asyncio.wait_for(turn, timeout=5)

        # Closing mid-turn ends the prompt gracefully as cancelled and drops the session.
        assert response.stop_reason == 'cancelled'
        assert session_id not in adapter._sessions  # pyright: ignore[reportPrivateUsage]


class TestErrors:
    async def test_prompt_for_unknown_session_raises_resource_not_found(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        adapter.on_connect(FakeClient())
        with pytest.raises(RequestError) as excinfo:
            await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='hi')], session_id='missing')
        assert excinfo.value.code == -32002  # resource_not_found
        assert excinfo.value.data == {'sessionId': 'missing'}

    async def test_empty_prompt_is_handled(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel(custom_output_text='ok')))
        client = FakeClient()
        session_id = await _start(adapter, client)

        # A prompt with no content blocks runs the agent with empty user input rather than erroring.
        response = await adapter.prompt(prompt=[], session_id=session_id)

        assert response.stop_reason == 'end_turn'
        assert client.text() == 'ok'

    async def test_agent_error_propagates_and_cleans_up(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def boom() -> str:
            raise RuntimeError('tool exploded')

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        with pytest.raises(RuntimeError, match='tool exploded'):
            await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)
        # The failed turn is cleared so the session is usable again.
        assert adapter._sessions[session_id].active_turn is None  # pyright: ignore[reportPrivateUsage]
        # The announced tool call was closed out, so the client does not keep rendering it as
        # running alongside the turn's error.
        [(start_id, _title, _status)] = client.tool_starts()
        assert (start_id, 'failed') in [(cid, status) for cid, status, _out in client.tool_completions()]


class TestUnsupportedMethods:
    async def test_authenticate_and_ext_notification_are_noops(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        assert await adapter.authenticate(method_id='x') is None
        assert await adapter.ext_notification(method='x', params={}) is None
        assert await adapter.notify_mcp(server_id='s', request_id='r', method='m') is None

    async def test_optional_methods_raise_method_not_found(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(Agent(TestModel()))
        calls = [
            adapter.load_session(cwd='.', session_id='s'),
            adapter.list_sessions(),
            adapter.delete_session(session_id='s'),
            adapter.archive_session(session_id='s'),
            adapter.unarchive_session(session_id='s'),
            adapter.session_status(session_id='s'),
            adapter.session_options(cwd='.'),
            adapter.set_session_title(session_id='s', title='t'),
            adapter.fork_session(cwd='.', session_id='s'),
            adapter.resume_session(cwd='.', session_id='s'),
            adapter.set_session_mode(mode_id='m', session_id='s'),
            adapter.logout(),
            adapter.auth_status(),
            adapter.list_providers(),
            adapter.set_provider(provider_id='p', api_type='openai', base_url='https://example.com'),
            adapter.disable_provider(provider_id='p'),
            adapter.ext_method(method='x', params={}),
        ]
        for call in calls:
            with pytest.raises(RequestError) as excinfo:
                await call
            assert excinfo.value.code == -32601  # method_not_found for an unsupported method


class TestEntryPoints:
    async def test_run_acp_stdio_serves_the_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            await run_acp_stdio(Agent(TestModel()))
        assert len(served) == 1
        async with wire_router_v1(served[0]) as (conn1, _client1):
            init1 = await conn1.initialize(protocol_version=1)
            assert init1.protocol_version == 1
        async with wire_router_v2(served[0]) as (conn2, _client2):
            init2 = await conn2.initialize(
                protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
            )
            assert init2.protocol_version == 2

    async def test_run_acp_stdio_forwards_session_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        seen_v2: list[ACPv2Session] = []

        def v2_cfg(session: ACPv2Session) -> ACPSessionConfig[_Workspace]:
            seen_v2.append(session)
            return ACPSessionConfig(deps=_Workspace(cwd=f'v2:{session.cwd}'))

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            await run_acp_stdio(
                _workspace_agent(),
                deps=_Workspace(cwd='/fallback'),
                session_config=lambda s: ACPSessionConfig(deps=_Workspace(cwd=s.cwd)),
                v2_session_config=v2_cfg,
                permission_policy=lambda call: call.tool_name,
            )

        # The helper handed both session_config and v2_session_config to the router: wired v1 and v2 runs
        # each use their respective per-session deps.
        async with wire_router_v1(served[0]) as (conn, client):
            await conn.initialize(protocol_version=1)
            session = await conn.new_session(cwd='/wired', mcp_servers=[])
            await conn.prompt(
                prompt=[schema.TextContentBlock(type='text', text='where')], session_id=session.session_id
            )

        assert [
            u.raw_output for u in client.updates if isinstance(u, schema.ToolCallProgress) and u.status == 'completed'
        ] == ['/wired']

        async with wire_router_v2(served[0]) as (conn2, client2):
            await conn2.initialize(
                protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
            )
            session2 = await conn2.new_session(cwd='/wired-v2', mcp_servers=[])
            await conn2.prompt(
                prompt=[v2_schema.TextContentBlock(type='text', text='where')], session_id=session2.session_id
            )
            idle2 = await client2.wait_for_idle()

        assert idle2.stop_reason == 'end_turn'
        assert len(seen_v2) == 1
        assert isinstance(seen_v2[0], ACPv2Session)
        assert seen_v2[0].cwd == '/wired-v2'
        assert [
            u.raw_output
            for u in client2.updates
            if isinstance(u, v2_schema.SessionToolCallUpdate) and u.status == 'completed'
        ] == ['v2:/wired-v2']

    async def test_run_acp_stdio_forwards_usage_limits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[dict[int, DeltaToolCall]]:
            yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            await run_acp_stdio(agent, usage_limits=UsageLimits(request_limit=2))

        # The helper handed the limits to the router: an endlessly tool-calling run is cut off.
        async with wire_router_v1(served[0]) as (conn, _client):
            await conn.initialize(protocol_version=1)
            session = await conn.new_session(cwd='/ws', mcp_servers=[])
            response = await conn.prompt(
                prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session.session_id, message_id='m1'
            )
        assert response.stop_reason == 'max_turn_requests'

        async with wire_router_v2(served[0]) as (conn2, client2):
            await conn2.initialize(
                protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
            )
            session2 = await conn2.new_session(cwd='/ws', mcp_servers=[])
            await conn2.prompt(prompt=[v2_schema.TextContentBlock(text='go')], session_id=session2.session_id)
            assert (await client2.wait_for_idle()).stop_reason == 'max_turn_requests'

    async def test_run_acp_stdio_forwards_model_resolver(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'resolved model'

        seen: list[str] = []

        def resolve(model_id: str) -> FunctionModel:
            seen.append(model_id)
            return FunctionModel(stream_function=stream)

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            await run_acp_stdio(Agent(TestModel()), models=['test', 'host:custom'], model_resolver=resolve)

        # The helper handed the resolver to the router: a selected model id goes through it.
        async with wire_router_v1(served[0]) as (conn, _client):
            await conn.initialize(protocol_version=1)
            session = await conn.new_session(cwd='/ws', mcp_servers=[])
            await conn.set_config_option(config_id='model', value='host:custom', session_id=session.session_id)
            response = await conn.prompt(
                prompt=[schema.TextContentBlock(type='text', text='hi')], session_id=session.session_id
            )
        assert response.stop_reason == 'end_turn'
        assert seen == ['host:custom']

        async with wire_router_v2(served[0]) as (conn2, client2):
            await conn2.initialize(
                protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
            )
            session2 = await conn2.new_session(cwd='/ws', mcp_servers=[])
            await conn2.set_config_option(config_id='model', value='host:custom', session_id=session2.session_id)
            await conn2.prompt(prompt=[v2_schema.TextContentBlock(text='hi')], session_id=session2.session_id)
            assert (await client2.wait_for_idle()).stop_reason == 'end_turn'
        assert seen == ['host:custom', 'host:custom']

    def test_run_acp_stdio_sync_serves_the_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []
        seen_v2: list[ACPv2Session] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        def v2_cfg(session: ACPv2Session) -> ACPSessionConfig[None]:
            seen_v2.append(session)
            return ACPSessionConfig(deps=None)

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            run_acp_stdio_sync(
                Agent(TestModel()),
                session_config=lambda _s: ACPSessionConfig(deps=None),
                v2_session_config=v2_cfg,
            )

        async def check() -> tuple[int, int]:
            async with wire_router_v1(served[0]) as (conn, _client):
                init1 = await conn.initialize(protocol_version=1)
            async with wire_router_v2(served[0]) as (conn2, _client2):
                init2 = await conn2.initialize(
                    protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
                )
                await conn2.new_session(cwd='/sync-v2', mcp_servers=[])
            return init1.protocol_version, init2.protocol_version

        assert asyncio.run(check()) == (1, 2)
        assert len(seen_v2) == 1
        assert isinstance(seen_v2[0], ACPv2Session)
        assert seen_v2[0].cwd == '/sync-v2'

    def test_run_acp_stdio_sync_forwards_model_resolver_and_usage_limits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        served: list[AgentProtocolRouter] = []

        async def fake_run(router: AgentProtocolRouter, **kwargs: object) -> None:
            served.append(router)

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[dict[int, DeltaToolCall]]:
            yield {0: DeltaToolCall(name='spin', json_args='{}')}

        seen: list[str] = []

        def resolve(model_id: str) -> FunctionModel:
            seen.append(model_id)
            return FunctionModel(stream_function=stream)

        agent = Agent(TestModel())

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        with monkeypatch.context() as mp:
            mp.setattr(AgentProtocolRouter, 'run', fake_run)
            run_acp_stdio_sync(
                agent,
                models=['test', 'host:custom'],
                model_resolver=resolve,
                usage_limits=UsageLimits(request_limit=2),
            )

        # One drive proves both: the selected id goes through the resolver, whose endlessly
        # tool-calling model is then cut off by the forwarded limits.
        async def drive() -> schema.PromptResponse:
            async with wire_router_v1(served[0]) as (conn, _client):
                await conn.initialize(protocol_version=1)
                session = await conn.new_session(cwd='/ws', mcp_servers=[])
                await conn.set_config_option(config_id='model', value='host:custom', session_id=session.session_id)
                return await conn.prompt(
                    prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session.session_id
                )

        async def drive_v2() -> str | None:
            async with wire_router_v2(served[0]) as (conn, client):
                await conn.initialize(
                    protocol_version=2, info=v2_schema.Implementation(name='test-client', version='1.0.0')
                )
                session = await conn.new_session(cwd='/ws', mcp_servers=[])
                await conn.set_config_option(config_id='model', value='host:custom', session_id=session.session_id)
                await conn.prompt(prompt=[v2_schema.TextContentBlock(text='go')], session_id=session.session_id)
                return (await client.wait_for_idle()).stop_reason

        response = asyncio.run(drive())
        assert seen == ['host:custom']
        assert response.stop_reason == 'max_turn_requests'
        assert asyncio.run(drive_v2()) == 'max_turn_requests'
        assert seen == ['host:custom', 'host:custom']

    @pytest.mark.subprocess(reason='the one test that drives the ACP entry point over real stdio')
    async def test_end_to_end_over_stdio(self) -> None:
        """Drive the adapter as a real subprocess over ACP stdio, as a TUI client would."""
        client = FakeClient()
        script = Path(__file__).parent / '_demo_agent.py'
        async with acp.spawn_agent_process(client, sys.executable, str(script)) as (conn, _proc):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            response = await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type='text', text='weather?')],
                message_id=uuid4().hex,
            )

        assert response.stop_reason == 'end_turn'
        kinds = client.kinds()
        # Ordered over the real wire: the tool starts and completes before the final text.
        assert kinds[0] == 'tool_call'
        assert kinds.index('tool_call_update') < kinds.index('agent_message_chunk')
        # The streamed text is the model's JSON-encoded tool result, delivered intact.
        assert 'Sunny in a' in client.text()

    # The tests below drive the adapter over the in-memory wire (`_wire.py`): the real SDK router
    # and JSON codec, without an interpreter start-up per test. `test_end_to_end_over_stdio` above
    # is the one test that crosses a real process boundary.

    async def test_end_to_end_permission_over_the_wire(self) -> None:
        """A tool requiring approval round-trips a real permission request over the wire."""
        agent = Agent(TestModel())

        @agent.tool_plain(requires_approval=True)
        def delete_file(path: str) -> str:
            return f'deleted {path}'

        client = FakeClient(decider=lambda _call: 'allow_once')
        async with wire_agent(PydanticAIACPAgent(agent), client) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            response = await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type='text', text='delete')],
                message_id=uuid4().hex,
            )

        assert response.stop_reason == 'end_turn'
        assert len(client.permission_requests) == 1
        assert client.permission_requests[0].title == 'delete_file'

    async def test_cancel_notification_over_the_wire(self) -> None:
        """A real `session/cancel` notification mid-prompt yields a cancelled stop reason over the wire."""
        started = asyncio.Event()
        agent = Agent(TestModel())

        @agent.tool_plain
        async def slow() -> str:
            started.set()
            await asyncio.sleep(30)
            # Cancelled before it returns.
            return 'done'  # pragma: no cover

        async with wire_agent(PydanticAIACPAgent(agent)) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            prompt = asyncio.ensure_future(
                conn.prompt(
                    session_id=session.session_id,
                    prompt=[schema.TextContentBlock(type='text', text='go')],
                    message_id=uuid4().hex,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=10)
            await conn.cancel(session_id=session.session_id)
            response = await asyncio.wait_for(prompt, timeout=10)

        assert response.stop_reason == 'cancelled'

    async def test_large_output_over_the_wire(self) -> None:
        """A large streamed message survives the default client read buffer intact (chunked, not truncated)."""
        # `wire_agent` keeps the client reader's default 64 KiB line limit: the adapter must chunk so
        # it is never overrun. Raising the buffer here would mask the real-client failure mode.
        adapter = PydanticAIACPAgent(Agent(TestModel(custom_output_text='x' * 200_000)))
        async with wire_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type='text', text='go')],
                message_id=uuid4().hex,
            )

        assert client.texts() == 'x' * 200_000

    async def test_model_config_and_unstable_close_route_over_the_wire(self) -> None:
        """Model config updates and unstable `session/close` reach the handler over a real wire."""
        adapter = PydanticAIACPAgent(Agent(TestModel(custom_output_text='hi')), models=['test', 'openai:gpt-4o'])
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            model_result = await conn.set_config_option(
                config_id='model', value='openai:gpt-4o', session_id=session.session_id
            )
            await conn.close_session(session_id=session.session_id)

        [option] = model_result.config_options
        assert isinstance(option, schema.SessionConfigOptionSelect)
        assert option.current_value == 'openai:gpt-4o'

    async def test_native_toolsets_route_over_the_wire(self) -> None:
        """Client-backed fs/terminal tools reach the real client over the wire when mounted per session."""

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if _has_tool_return(messages):
                yield 'done'
                return
            yield {
                0: DeltaToolCall(name='read_file', json_args=json.dumps({'path': 'notes.txt'})),
                1: DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'echo hi'})),
            }

        def session_config(session: ACPSession) -> ACPSessionConfig[None]:
            capabilities = [
                capability for capability in (acp_filesystem(session), acp_terminal(session)) if capability is not None
            ]
            return ACPSessionConfig(deps=None, capabilities=capabilities)

        adapter = PydanticAIACPAgent(Agent(FunctionModel(stream_function=stream)), session_config=session_config)
        client = RecordingClient(files={'notes.txt': 'hello'}, output='hi')
        capabilities = schema.ClientCapabilities(
            fs=schema.FileSystemCapabilities(read_text_file=True, write_text_file=True), terminal=True
        )
        async with wire_agent(adapter, client) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION, client_capabilities=capabilities)
            session = await conn.new_session(cwd='.', mcp_servers=[])
            await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type='text', text='go')],
                message_id=uuid4().hex,
            )

        # The agent's read_file/run_command calls were served by the client over the wire.
        assert ('notes.txt', session.session_id) in client.reads
        assert any(command == 'echo hi' for command, _cwd in client.created)


class TestExperimentalStatus:
    def test_importing_acp_warns_experimental(self) -> None:
        # Lives here (not test_packaging.py) so base installs without the `acp` SDK never import it.
        module = importlib.import_module('pydantic_ai_harness.experimental.acp')
        with pytest.warns(HarnessExperimentalWarning, match='acp'):
            importlib.reload(module)


def _tool_call(name: str, args: str | dict[str, Any] | None) -> ToolCallPart:
    return ToolCallPart(tool_name=name, args=args, tool_call_id='call-1')


class TestDefaultCodingPresenter:
    """Unit tests for the mapping from a recognized tool call to its ACP presentation."""

    def test_handler_names_match_the_filesystem_and_shell_tools(self) -> None:
        # Recognition couples to tool names, so a rename in those capabilities would silently
        # degrade rich rendering to generic JSON. This fails loudly instead.
        filesystem = FileSystem[None](tools=FILE_SYSTEM_TOOL_NAMES).get_toolset()
        assert isinstance(filesystem, FileSystemToolset)
        fs_tools = set(filesystem.tools)
        shell_tools = set(Shell[None](tools=SHELL_TOOL_NAMES).get_toolset().tools)
        assert set(_HANDLERS) == fs_tools | shell_tools

    def test_edit_file_yields_edit_kind_location_and_diff(self) -> None:
        presentation = default_coding_presenter(
            _tool_call('edit_file', {'path': 'a.py', 'old_text': 'x', 'new_text': 'y'})
        )
        assert presentation is not None
        assert presentation.kind == 'edit'
        assert presentation.title == 'Edit a.py'
        assert [loc.path for loc in presentation.locations] == ['a.py']
        [diff] = presentation.content
        assert (diff.path, diff.old_text, diff.new_text) == ('a.py', 'x', 'y')

    def test_write_file_yields_addition_diff_without_old_text(self) -> None:
        presentation = default_coding_presenter(_tool_call('write_file', {'path': 'a.py', 'content': 'hello'}))
        assert presentation is not None
        assert presentation.kind == 'edit'
        assert presentation.title == 'Write a.py'
        [diff] = presentation.content
        assert (diff.path, diff.old_text, diff.new_text) == ('a.py', None, 'hello')

    def test_read_file_yields_read_kind_and_location(self) -> None:
        presentation = default_coding_presenter(_tool_call('read_file', {'path': 'a.py'}))
        assert presentation is not None
        assert presentation.kind == 'read'
        assert [loc.path for loc in presentation.locations] == ['a.py']
        assert presentation.content == ()

    def test_search_with_path_locates_it(self) -> None:
        presentation = default_coding_presenter(_tool_call('list_directory', {'path': 'src'}))
        assert presentation is not None
        assert presentation.kind == 'search'
        assert [loc.path for loc in presentation.locations] == ['src']

    def test_search_without_path_has_no_location(self) -> None:
        presentation = default_coding_presenter(_tool_call('search_files', {'pattern': r'foo\d+'}))
        assert presentation is not None
        assert presentation.kind == 'search'
        assert presentation.title == r"Search 'foo\d+'"
        assert presentation.locations == ()

    def test_create_directory_yields_other_kind(self) -> None:
        presentation = default_coding_presenter(_tool_call('create_directory', {'path': 'pkg'}))
        assert presentation is not None
        assert presentation.kind == 'other'
        assert presentation.title == 'Create directory pkg'
        assert [loc.path for loc in presentation.locations] == ['pkg']

    def test_run_command_yields_execute_kind_without_location(self) -> None:
        presentation = default_coding_presenter(_tool_call('run_command', {'command': 'ls'}))
        assert presentation is not None
        assert presentation.kind == 'execute'
        assert presentation.title == 'ls'
        assert presentation.locations == ()

    def test_unknown_tool_returns_none(self) -> None:
        assert default_coding_presenter(_tool_call('get_weather', {'city': 'a'})) is None

    def test_recognized_name_with_missing_args_returns_none(self) -> None:
        # `edit_file` shape requires path/old_text/new_text; a partial call falls back to generic.
        assert default_coding_presenter(_tool_call('edit_file', {'path': 'a.py'})) is None

    def test_recognized_name_with_missing_path_returns_none(self) -> None:
        assert default_coding_presenter(_tool_call('read_file', {})) is None
        assert default_coding_presenter(_tool_call('create_directory', {})) is None
        assert default_coding_presenter(_tool_call('write_file', {'path': 'a.py'})) is None

    def test_non_string_argument_returns_none(self) -> None:
        # A recognized name whose argument is the wrong type is not mis-rendered.
        assert default_coding_presenter(_tool_call('read_file', {'path': 123})) is None

    def test_unparseable_args_return_none(self) -> None:
        # Malformed string args become a sentinel dict with no `path`, so the call falls back.
        assert default_coding_presenter(_tool_call('read_file', 'not json')) is None

    def test_presentation_is_immutable(self) -> None:
        presentation = ToolCallPresentation(kind='read')
        with pytest.raises(FrozenInstanceError):
            presentation.kind = 'edit'  # pyright: ignore[reportAttributeAccessIssue]


def _starts(client: FakeClient) -> list[object]:
    return [u for u in client.updates if getattr(u, 'session_update', '') == 'tool_call']


def _edit_agent_each_turn() -> Agent[None, str]:
    """An agent that calls `edit_file(path, old_text, new_text)` once per turn, requiring approval."""
    delta = DeltaToolCall(name='edit_file', json_args=json.dumps({'path': 'a.py', 'old_text': 'x', 'new_text': 'y'}))
    agent = Agent(_calls_tool_each_turn(delta))

    @agent.tool_plain(requires_approval=True)
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        return 'edited'

    return agent


class TestToolCallPresentationIntegration:
    """The adapter applies the presenter to tool-call starts and permission requests."""

    async def test_edit_call_start_carries_rich_presentation(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            return 'edited'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='edit it')], session_id=session_id)

        [start] = _starts(client)
        assert getattr(start, 'kind') == 'edit'
        assert [loc.path for loc in getattr(start, 'locations')] == ['a']
        assert getattr(start, 'content') is not None and len(getattr(start, 'content')) == 1

    async def test_unrecognized_tool_start_has_no_kind(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def get_weather(city: str) -> str:
            return 'sunny'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='weather')], session_id=session_id)

        [start] = _starts(client)
        # Falls back to generic rendering: title is the tool name, no kind/locations/content.
        assert getattr(start, 'title') == 'get_weather'
        assert getattr(start, 'kind') is None
        assert getattr(start, 'locations') is None
        assert getattr(start, 'content') is None

    async def test_custom_presenter_overrides_the_default(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def get_weather(city: str) -> str:
            return 'sunny'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(
            agent, tool_presenter=lambda _call: ToolCallPresentation(kind='fetch', title='Weather')
        )
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='weather')], session_id=session_id)

        [start] = _starts(client)
        assert getattr(start, 'kind') == 'fetch'
        assert getattr(start, 'title') == 'Weather'

    async def test_permission_request_uses_presenter_kind_not_hardcoded_execute(self) -> None:
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(_edit_agent_each_turn())
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='edit')], session_id=session_id)

        [request] = client.permission_requests
        assert request.kind == 'edit'
        assert request.content is not None and len(request.content) == 1


class TestPresenterArgValidation:
    """Recognized names still fall back to generic rendering when the argument shape is wrong."""

    def test_execute_requires_a_command(self) -> None:
        assert default_coding_presenter(_tool_call('run_command', {'foo': 'bar'})) is None
        assert default_coding_presenter(_tool_call('start_command', {})) is None
        assert default_coding_presenter(_tool_call('shell', {'command': ''})) is None
        assert default_coding_presenter(_tool_call('shell', {'command': 'pwd'})) == ToolCallPresentation(
            kind='execute', title='pwd'
        )

    def test_command_ref_requires_a_command_id(self) -> None:
        assert default_coding_presenter(_tool_call('check_command', {'command_id': 'abc'})) == ToolCallPresentation(
            kind='execute', title='Check command abc'
        )
        assert default_coding_presenter(_tool_call('stop_command', {'command_id': 'abc'})) == ToolCallPresentation(
            kind='execute', title='Stop command abc'
        )
        assert default_coding_presenter(_tool_call('check_command', {})) is None
        assert default_coding_presenter(_tool_call('stop_command', {'command': 'ls'})) is None

    def test_grep_requires_a_pattern(self) -> None:
        assert default_coding_presenter(_tool_call('search_files', {'junk': 'x'})) is None
        assert default_coding_presenter(_tool_call('find_files', {})) is None
        assert default_coding_presenter(_tool_call('grep', {'pattern': ''})) is None
        assert default_coding_presenter(_tool_call('grep', {'pattern': 'TODO', 'path': 'src'})) == ToolCallPresentation(
            kind='search', title="Search 'TODO' in src", locations=(schema.ToolCallLocation(path='src'),)
        )
        assert default_coding_presenter(_tool_call('find_files', {'pattern': '*.py'})) == ToolCallPresentation(
            kind='search', title="Find '*.py'"
        )
        assert default_coding_presenter(
            _tool_call('find_files', {'pattern': '*.py', 'path': 'src'})
        ) == ToolCallPresentation(
            kind='search', title="Find '*.py' in src", locations=(schema.ToolCallLocation(path='src'),)
        )

    def test_list_directory_matches_by_name_alone(self) -> None:
        # Their arguments are all optional, so they cannot be arg-validated -- documented exception.
        presentation = default_coding_presenter(_tool_call('list_directory', {'unrelated': 1}))
        assert presentation == ToolCallPresentation(kind='search', title='List directory')
        assert default_coding_presenter(_tool_call('list_directory', {'path': 'src'})) == ToolCallPresentation(
            kind='search', title='List src', locations=(schema.ToolCallLocation(path='src'),)
        )
        assert default_coding_presenter(_tool_call('list_files', {})) == ToolCallPresentation(
            kind='search', title='List files'
        )
        assert default_coding_presenter(_tool_call('list_files', {'path': 'src'})) == ToolCallPresentation(
            kind='search', title='List src', locations=(schema.ToolCallLocation(path='src'),)
        )
        list_files = default_coding_presenter(_tool_call('list_files', {'glob': '*.py'}))
        assert list_files == ToolCallPresentation(kind='search', title='Find *.py')
        list_files_in_dir = default_coding_presenter(_tool_call('list_files', {'path': 'src', 'glob': '*.py'}))
        assert list_files_in_dir == ToolCallPresentation(
            kind='search', title='Find *.py in src', locations=(schema.ToolCallLocation(path='src'),)
        )

    def test_read_file_and_file_info_titles_and_line_locations(self) -> None:
        assert default_coding_presenter(_tool_call('read_file', {'path': 'a.py'})) == ToolCallPresentation(
            kind='read', title='Read a.py', locations=(schema.ToolCallLocation(path='a.py'),)
        )
        assert default_coding_presenter(
            _tool_call('read_file', {'path': 'a.py', 'offset': 10})
        ) == ToolCallPresentation(
            kind='read', title='Read a.py (from line 10)', locations=(schema.ToolCallLocation(path='a.py', line=10),)
        )
        assert default_coding_presenter(_tool_call('read_file', {'path': 'a.py', 'limit': 20})) == ToolCallPresentation(
            kind='read', title='Read a.py (1-20)', locations=(schema.ToolCallLocation(path='a.py'),)
        )
        assert default_coding_presenter(
            _tool_call('read_file', {'path': 'a.py', 'offset': 1, 'limit': 20})
        ) == ToolCallPresentation(
            kind='read', title='Read a.py (1-20)', locations=(schema.ToolCallLocation(path='a.py', line=1),)
        )
        assert default_coding_presenter(
            _tool_call('read_file', {'path': 'a.py', 'offset': 10, 'limit': 5})
        ) == ToolCallPresentation(
            kind='read', title='Read a.py (10-14)', locations=(schema.ToolCallLocation(path='a.py', line=10),)
        )
        # Non-positive or boolean offset/limit are ignored rather than mis-rendered.
        assert default_coding_presenter(
            _tool_call('read_file', {'path': 'a.py', 'offset': True, 'limit': 0})
        ) == ToolCallPresentation(kind='read', title='Read a.py', locations=(schema.ToolCallLocation(path='a.py'),))
        assert default_coding_presenter(_tool_call('file_info', {'path': 'a.py'})) == ToolCallPresentation(
            kind='read', title='File info a.py', locations=(schema.ToolCallLocation(path='a.py'),)
        )
        assert default_coding_presenter(_tool_call('file_info', {})) is None

    def test_edit_file_replacements_list_and_validation(self) -> None:
        multi = default_coding_presenter(
            _tool_call(
                'edit_file',
                {
                    'path': 'a.py',
                    'replacements': [
                        {'old_text': 'x', 'new_text': 'y'},
                        {'old_text': 'a', 'new_text': ''},
                    ],
                },
            )
        )
        assert multi is not None
        assert multi.kind == 'edit'
        assert multi.title == 'Edit a.py'
        assert [
            (diff.path, diff.old_text, diff.new_text)
            for diff in multi.content
            if isinstance(diff, schema.FileEditToolCallContent)
        ] == [('a.py', 'x', 'y'), ('a.py', 'a', '')]
        # Mixed or invalid replacements fall back to generic rendering.
        assert (
            default_coding_presenter(
                _tool_call(
                    'edit_file',
                    {'path': 'a.py', 'old_text': 'x', 'replacements': [{'old_text': 'x', 'new_text': 'y'}]},
                )
            )
            is None
        )
        assert default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'replacements': []})) is None
        assert default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'replacements': 'bad'})) is None
        assert default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'replacements': ['bad']})) is None
        assert default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'replacements': [{1: 'x'}]})) is None
        assert (
            default_coding_presenter(
                _tool_call('edit_file', {'path': 'a.py', 'replacements': [{'old_text': '', 'new_text': 'y'}]})
            )
            is None
        )

    def test_empty_path_falls_back(self) -> None:
        assert default_coding_presenter(_tool_call('read_file', {'path': ''})) is None
        assert default_coding_presenter(_tool_call('create_directory', {'path': ''})) is None

    def test_empty_old_text_edit_falls_back(self) -> None:
        assert (
            default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'old_text': '', 'new_text': 'y'})) is None
        )

    def test_empty_replacement_and_empty_write_are_still_recognized(self) -> None:
        # An empty new_text (delete a snippet) and empty write content (empty file) are legitimate.
        edit = default_coding_presenter(_tool_call('edit_file', {'path': 'a.py', 'old_text': 'x', 'new_text': ''}))
        assert edit is not None and edit.kind == 'edit'
        write = default_coding_presenter(_tool_call('write_file', {'path': 'a.py', 'content': ''}))
        assert write is not None and write.kind == 'edit'


class TestPresenterComposition:
    def test_chain_uses_the_first_presenter_that_matches(self) -> None:
        def weather_presenter(call: ToolCallPart) -> ToolCallPresentation | None:
            return ToolCallPresentation(kind='fetch') if call.tool_name == 'get_weather' else None

        presenter = chain_presenters(weather_presenter, default_coding_presenter)
        # Custom presenter handles its tool; the default still handles FileSystem/Shell tools.
        weather = presenter(_tool_call('get_weather', {'city': 'a'}))
        assert weather is not None and weather.kind == 'fetch'
        edit = presenter(_tool_call('read_file', {'path': 'a.py'}))
        assert edit is not None and edit.kind == 'read'

    def test_chain_returns_none_when_nothing_matches(self) -> None:
        presenter = chain_presenters(default_coding_presenter)
        assert presenter(_tool_call('mystery_tool', {})) is None


class TestPathAbsolutization:
    def test_relative_paths_resolve_against_cwd(self) -> None:
        presentation = default_coding_presenter(
            _tool_call('edit_file', {'path': 'src/a.py', 'old_text': 'x', 'new_text': 'y'})
        )
        assert presentation is not None
        resolved = absolutize(presentation, '/work')
        assert [loc.path for loc in resolved.locations] == ['/work/src/a.py']
        [diff] = resolved.content
        assert diff.path == '/work/src/a.py'

    def test_absolute_paths_are_left_unchanged(self) -> None:
        presentation = default_coding_presenter(_tool_call('read_file', {'path': '/etc/hosts'}))
        assert presentation is not None
        resolved = absolutize(presentation, '/work')
        assert [loc.path for loc in resolved.locations] == ['/etc/hosts']

    def test_non_file_content_is_left_untouched(self) -> None:
        presentation = ToolCallPresentation(
            kind='other',
            content=(
                schema.ContentToolCallContent(
                    type='content', content=schema.TextContentBlock(type='text', text='note')
                ),
            ),
        )
        resolved = absolutize(presentation, '/work')
        assert resolved.content == presentation.content

    def test_relative_traversal_escaping_the_workspace_drops_the_location(self) -> None:
        # A `..` path that normalizes outside cwd is not shown as a location: the tool sandbox
        # rejects it, and an editor should never get a click-to-file link outside the workspace.
        presentation = default_coding_presenter(_tool_call('read_file', {'path': '../../etc/passwd'}))
        assert presentation is not None
        resolved = absolutize(presentation, '/work/project')
        assert resolved.locations == ()

    def test_escaping_edit_drops_both_location_and_diff(self) -> None:
        presentation = default_coding_presenter(
            _tool_call('edit_file', {'path': '../secret.py', 'old_text': 'x', 'new_text': 'y'})
        )
        assert presentation is not None
        resolved = absolutize(presentation, '/work/project')
        assert resolved.locations == ()
        assert resolved.content == ()


class TestAbsolutizationIntegration:
    async def test_tool_call_paths_are_absolutized_against_session_cwd(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            return 'edited'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd='/work')

        await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='edit it')], session_id=session.session_id
        )

        [start] = _starts(client)
        assert [loc.path for loc in getattr(start, 'locations')] == ['/work/a']
        [diff] = getattr(start, 'content')
        assert diff.path == '/work/a'


class TestWorkspaceRooting:
    """A `session_config` factory roots `FileSystem` at the client's `cwd`, with absolute locations."""

    async def test_session_config_roots_filesystem_at_client_cwd(self, tmp_path: Path) -> None:
        write = DeltaToolCall(name='write_file', json_args=json.dumps({'path': 'note.txt', 'content': 'hi'}))
        agent = Agent(_calls_tool_each_turn(write))  # the agent itself has no filesystem tools

        def session_config(session: ACPSession) -> ACPSessionConfig[None]:
            return ACPSessionConfig(
                deps=None,
                capabilities=[FileSystem[None](root_dir=session.cwd)],
                workspace=LocalWorkspaceBackend(session.cwd),
            )

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_config=session_config)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd=str(tmp_path))

        await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='write the note')], session_id=session.session_id
        )

        # The edit landed in the client's workspace...
        assert (tmp_path / 'note.txt').read_text() == 'hi'
        # ...and the tool call reported the absolute path under that workspace.
        [start] = _starts(client)
        assert [loc.path for loc in getattr(start, 'locations')] == [str(tmp_path / 'note.txt')]

    async def test_session_capability_owns_the_events_its_tools_emit(self, tmp_path: Path) -> None:
        """A session capability's tools keep their owner, so the events they emit are attributable.

        Passing `FileSystem(...).get_toolset()` as a `toolsets` entry instead drops the capability,
        and core then rejects the `CapabilityEvent` its tools emit as having no owner.
        """
        write = DeltaToolCall(name='write_file', json_args=json.dumps({'path': 'note.txt', 'content': 'hi'}))
        agent = Agent(_calls_tool_each_turn(write))
        seen: list[FileWrittenEvent] = []

        hooks = Hooks[None]()

        @hooks.on.event(FileWrittenEvent)
        async def record(ctx: RunContext[None], event: FileWrittenEvent) -> None:
            seen.append(event)

        def session_config(session: ACPSession) -> ACPSessionConfig[None]:
            return ACPSessionConfig(
                deps=None,
                capabilities=[FileSystem[None](root_dir=session.cwd), hooks],
                workspace=LocalWorkspaceBackend(session.cwd),
            )

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent, session_config=session_config)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=1)
        session = await adapter.new_session(cwd=str(tmp_path))

        await adapter.prompt(
            prompt=[schema.TextContentBlock(type='text', text='write the note')], session_id=session.session_id
        )

        # The event reached a listener at all, which it only can when its emitter has an owner.
        assert [event.path for event in seen] == ['note.txt']
        assert all(event.capability_id is not None for event in seen)


def _tool_progress_updates(client: FakeClient) -> list[schema.ToolCallProgress]:
    return [u for u in client.updates if isinstance(u, schema.ToolCallProgress)]


class TestToolInputAndOutputContent:
    """Tool calls send structured dict `raw_input` and visible text `content` without clobbering diffs."""

    async def test_json_string_args_canonicalized_to_dict_in_start_and_permission(self) -> None:
        delta = DeltaToolCall(name='run_command', json_args='{"command": "echo hi"}', tool_call_id='c1')
        agent = Agent(_calls_tool_each_turn(delta))

        @agent.tool_plain(requires_approval=True)
        def run_command(command: str) -> str:
            return 'hi'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='run')], session_id=session_id)

        [start] = _starts(client)
        assert isinstance(start, schema.ToolCallStart)
        assert start.title == 'echo hi'
        assert start.raw_input == {'command': 'echo hi'}
        [request] = client.permission_requests
        assert request.title == 'echo hi'
        assert request.raw_input == {'command': 'echo hi'}

    async def test_oversized_and_multiline_titles_are_bounded_in_start_and_permission(self) -> None:
        heredoc = 'cat <<EOF > out.txt\n' + 'x' * 50_000 + '\nEOF'
        long_cmd = 'echo ' + 'a' * 50_000
        long_pattern = 'p' * 500
        astral_cmd = '😀' * 100
        calls = (
            DeltaToolCall(name='shell', json_args=json.dumps({'command': heredoc}), tool_call_id='c-heredoc'),
            DeltaToolCall(name='shell', json_args=json.dumps({'command': long_cmd}), tool_call_id='c-long'),
            DeltaToolCall(name='shell', json_args=json.dumps({'command': '   \n  '}), tool_call_id='c-blank'),
            DeltaToolCall(name='shell', json_args=json.dumps({'command': astral_cmd}), tool_call_id='c-astral'),
            DeltaToolCall(name='grep', json_args=json.dumps({'pattern': long_pattern}), tool_call_id='c-grep'),
        )
        agent = Agent(_calls_tool_each_turn(*calls))

        @agent.tool_plain(requires_approval=True)
        def shell(command: str) -> str:
            return 'ok'

        @agent.tool_plain
        def grep(pattern: str) -> str:
            return 'no match'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: 'allow_once')
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='run')], session_id=session_id)

        starts = {u.tool_call_id: u for u in _starts(client) if isinstance(u, schema.ToolCallStart)}
        perms = {r.tool_call_id: r for r in client.permission_requests}

        assert starts['c-heredoc'].title == 'cat <<EOF > out.txt...'
        assert perms['c-heredoc'].title == 'cat <<EOF > out.txt...'
        heredoc_content = perms['c-heredoc'].content
        assert heredoc_content is not None and len(heredoc_content) == 1
        assert isinstance(heredoc_content[0], schema.ContentToolCallContent)
        assert isinstance(heredoc_content[0].content, schema.TextContentBlock)
        assert heredoc_content[0].content.text.startswith('cat <<EOF > out.txt\n')
        assert f'(truncated, {len(heredoc)} chars total)' in heredoc_content[0].content.text

        assert starts['c-long'].title is not None
        assert starts['c-long'].title.endswith('...')
        assert len(json.dumps(starts['c-long'].title)) - 2 <= 200
        assert perms['c-long'].title == starts['c-long'].title

        # Whitespace-only commands fall back to the tool name rather than sending an empty title.
        assert starts['c-blank'].title == 'shell'

        assert starts['c-astral'].title is not None
        assert starts['c-astral'].title.endswith('...')
        assert len(json.dumps(starts['c-astral'].title, ensure_ascii=True)) - 2 <= 200

        assert starts['c-grep'].title is not None
        assert starts['c-grep'].title.endswith('...')
        assert len(json.dumps(starts['c-grep'].title)) - 2 <= 200

    async def test_raw_input_preserves_none_dict_and_non_object_string(self) -> None:
        calls = (
            DeltaToolCall(name='ping', json_args=None, tool_call_id='c-none'),
            DeltaToolCall(name='bad_args', json_args='not json', tool_call_id='c-bad'),
            DeltaToolCall(name='bad_args', json_args='null', tool_call_id='c-null'),
        )
        agent = Agent(_calls_tool_each_turn(*calls))

        @agent.tool_plain
        def ping() -> str:
            return 'pong'

        @agent.tool_plain
        def bad_args(x: str) -> str:  # pragma: no cover
            return x

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        starts = {u.tool_call_id: u for u in _starts(client) if isinstance(u, schema.ToolCallStart)}
        assert starts['c-none'].raw_input is None
        assert starts['c-bad'].raw_input == 'not json'
        assert starts['c-null'].raw_input == 'null'

        # `TestModel` produces dict-typed `call.args` directly.
        dict_agent = Agent(TestModel())

        @dict_agent.tool_plain
        def echo_dict(x: int) -> dict[str, int]:
            return {'x': x}

        dict_adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(dict_agent)
        dict_client = FakeClient()
        dict_session_id = await _start(dict_adapter, dict_client)
        await dict_adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=dict_session_id)
        [dict_start] = _starts(dict_client)
        assert isinstance(dict_start, schema.ToolCallStart)
        assert dict_start.raw_input == {'x': 0}

    async def test_non_diff_tool_results_emit_text_content_and_truncate_oversized(self) -> None:
        big = 'x' * (MAX_RAW_FIELD_CHARS + 500)
        nested: object = ['x'] * 500
        for _ in range(80):
            nested = [nested]
        calls = (
            DeltaToolCall(name='t_str', json_args='{}', tool_call_id='c-str'),
            DeltaToolCall(name='t_dict', json_args='{}', tool_call_id='c-dict'),
            DeltaToolCall(name='t_nested', json_args='{}', tool_call_id='c-nested'),
            DeltaToolCall(name='t_empty', json_args='{}', tool_call_id='c-empty'),
            DeltaToolCall(name='t_none', json_args='{}', tool_call_id='c-none'),
            DeltaToolCall(name='t_big', json_args='{}', tool_call_id='c-big'),
        )
        agent = Agent(_calls_tool_each_turn(*calls))

        @agent.tool_plain
        def t_str() -> str:
            return 'hello output'

        @agent.tool_plain
        def t_dict() -> dict[str, int]:
            return {'count': 3}

        @agent.tool_plain
        def t_nested() -> object:
            return nested

        @agent.tool_plain
        def t_empty() -> str:
            return ''

        @agent.tool_plain
        def t_none() -> None:
            return None

        @agent.tool_plain
        def t_big() -> str:
            return big

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='go')], session_id=session_id)

        done = {u.tool_call_id: u for u in _tool_progress_updates(client) if u.status == 'completed'}
        str_content = done['c-str'].content
        assert str_content is not None and len(str_content) == 1
        assert isinstance(str_content[0], schema.ContentToolCallContent)
        assert isinstance(str_content[0].content, schema.TextContentBlock)
        assert str_content[0].content.text == 'hello output'

        dict_content = done['c-dict'].content
        assert dict_content is not None and isinstance(dict_content[0], schema.ContentToolCallContent)
        assert isinstance(dict_content[0].content, schema.TextContentBlock)
        assert json.loads(dict_content[0].content.text) == {'count': 3}

        nested_content = done['c-nested'].content
        assert nested_content is not None and isinstance(nested_content[0], schema.ContentToolCallContent)
        assert isinstance(nested_content[0].content, schema.TextContentBlock)
        assert nested_content[0].content.text.endswith('\n... (truncated)')
        assert len(nested_content[0].content.text) <= MAX_RAW_FIELD_CHARS + 64

        assert done['c-empty'].content is None
        assert done['c-none'].content is None

        big_content = done['c-big'].content
        assert big_content is not None and isinstance(big_content[0], schema.ContentToolCallContent)
        assert isinstance(big_content[0].content, schema.TextContentBlock)
        assert f'(truncated, {len(big)} chars total)' in big_content[0].content.text

    async def test_edit_tool_result_preserves_start_time_diff_content(self) -> None:
        delta = DeltaToolCall(
            name='edit_file',
            json_args=json.dumps({'path': '/work/a.py', 'old_text': 'x', 'new_text': 'y'}),
            tool_call_id='c-edit',
        )
        agent = Agent(_calls_tool_each_turn(delta))

        @agent.tool_plain
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            return 'edited'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await _start(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='edit')], session_id=session_id)

        [start] = _starts(client)
        assert isinstance(start, schema.ToolCallStart)
        assert start.title == 'Edit /work/a.py'
        assert start.content is not None and isinstance(start.content[0], schema.FileEditToolCallContent)

        [done] = _tool_progress_updates(client)
        # Sending `content` on the result would replace the start-time diff in ACP clients.
        assert done.content is None
        assert done.raw_output == 'edited'


class TestDisplayTerminalOutput:
    """When a client advertises `_meta.terminal_output`, `execute` calls drive a display-only terminal."""

    async def _start_with_terminal_output(
        self, adapter: PydanticAIACPAgent[None, str], client: FakeClient, *, cwd: str = '/work'
    ) -> str:
        adapter.on_connect(client)
        await adapter.initialize(
            protocol_version=1,
            client_capabilities=schema.ClientCapabilities(field_meta={'terminal_output': True}),
        )
        session = await adapter.new_session(cwd=cwd)
        return session.session_id

    async def test_execute_calls_register_terminal_and_fall_back_to_tool_return(self) -> None:
        calls = (
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'echo ok'}), tool_call_id='c-ok'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'false'}), tool_call_id='c-err'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'limit'}), tool_call_id='c-limit'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'sigterm'}), tool_call_id='c-neg'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'prose'}), tool_call_id='c-prose'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'timeout'}), tool_call_id='c-timeout'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'true'}), tool_call_id='c-empty'),
            DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'json'}), tool_call_id='c-json'),
            DeltaToolCall(name='read_file', json_args=json.dumps({'path': '/work/a.py'}), tool_call_id='c-read'),
        )
        agent = Agent(_calls_tool_each_turn(*calls))

        @agent.tool_plain
        def run_command(command: str) -> str | dict[str, bool]:
            if command == 'false':
                # Earlier stdout mimicking an exit-code line must not shadow the final trailer.
                return '[exit code: 0]\nboom\n[exit code: 2]'
            if command == 'limit':
                return '[exit code: 153]\n[Command failed with max_file_bytes=1024; file writes may have reached the per-file limit.]'
            if command == 'sigterm':
                return '[stdout]\nkilled\n[exit code: -15]\n[job directory not removed: permission denied]'
            if command == 'prose':
                return '[exit code: 2] details'
            if command == 'timeout':
                return '[stdout]\npartial\n[Command timed out after 30s]'
            if command == 'true':
                return ''
            if command == 'json':
                return {'ok': True}
            return 'ok\n'

        @agent.tool_plain
        def read_file(path: str) -> str:
            return f'contents of {path}'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await self._start_with_terminal_output(adapter, client, cwd='/work')

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='run')], session_id=session_id)

        starts = {u.tool_call_id: u for u in _starts(client) if isinstance(u, schema.ToolCallStart)}
        assert starts['c-ok'].title == 'echo ok'
        assert starts['c-ok'].content == [schema.TerminalToolCallContent(type='terminal', terminal_id='c-ok')]
        assert starts['c-ok'].field_meta == {'terminal_info': {'terminal_id': 'c-ok', 'cwd': '/work'}}
        # Non-execute tools do not attach display terminals even when the client supports them.
        assert starts['c-read'].title == 'Read /work/a.py'
        assert starts['c-read'].content is None
        assert starts['c-read'].field_meta is None

        done = {u.tool_call_id: u for u in _tool_progress_updates(client) if u.status == 'completed'}
        assert done['c-read'].field_meta is None
        read_content = done['c-read'].content
        assert read_content is not None and isinstance(read_content[0], schema.ContentToolCallContent)
        assert isinstance(read_content[0].content, schema.TextContentBlock)
        assert read_content[0].content.text == 'contents of /work/a.py'
        assert done['c-ok'].content is None
        assert done['c-ok'].field_meta == {
            'terminal_output': {'terminal_id': 'c-ok', 'data': 'ok\n'},
            'terminal_exit': {'terminal_id': 'c-ok', 'exit_code': 0},
        }
        assert done['c-err'].field_meta == {
            'terminal_output': {'terminal_id': 'c-err', 'data': '[exit code: 0]\nboom\n[exit code: 2]'},
            'terminal_exit': {'terminal_id': 'c-err', 'exit_code': 2},
        }
        assert done['c-limit'].field_meta == {
            'terminal_output': {
                'terminal_id': 'c-limit',
                'data': '[exit code: 153]\n[Command failed with max_file_bytes=1024; file writes may have reached the per-file limit.]',
            },
            'terminal_exit': {'terminal_id': 'c-limit', 'exit_code': 153},
        }
        assert done['c-neg'].field_meta == {
            'terminal_output': {
                'terminal_id': 'c-neg',
                'data': '[stdout]\nkilled\n[exit code: -15]\n[job directory not removed: permission denied]',
            },
            'terminal_exit': {'terminal_id': 'c-neg', 'exit_code': -15},
        }
        assert done['c-prose'].field_meta == {
            'terminal_output': {'terminal_id': 'c-prose', 'data': '[exit code: 2] details'},
            'terminal_exit': {'terminal_id': 'c-prose', 'exit_code': 0},
        }
        assert done['c-timeout'].field_meta == {
            'terminal_output': {'terminal_id': 'c-timeout', 'data': '[stdout]\npartial\n[Command timed out after 30s]'},
            'terminal_exit': {'terminal_id': 'c-timeout', 'exit_code': None},
        }
        assert done['c-empty'].field_meta == {'terminal_exit': {'terminal_id': 'c-empty', 'exit_code': 0}}
        assert done['c-json'].field_meta == {
            'terminal_output': {'terminal_id': 'c-json', 'data': '{\n  "ok": true\n}'},
            'terminal_exit': {'terminal_id': 'c-json', 'exit_code': None},
        }

    async def test_background_command_tools_report_known_or_null_exit_codes(self) -> None:
        calls = (
            DeltaToolCall(name='start_command', json_args=json.dumps({'command': 'serve'}), tool_call_id='c-start'),
            DeltaToolCall(name='check_command', json_args=json.dumps({'command_id': 'bg1'}), tool_call_id='c-running'),
            DeltaToolCall(name='check_command', json_args=json.dumps({'command_id': 'bg2'}), tool_call_id='c-done'),
            DeltaToolCall(name='stop_command', json_args=json.dumps({'command_id': 'bg1'}), tool_call_id='c-stop'),
        )
        agent = Agent(_calls_tool_each_turn(*calls))

        @agent.tool_plain
        def start_command(command: str) -> str:
            return f'Started background command: {command!r}\nID: bg1'

        @agent.tool_plain
        def check_command(command_id: str) -> str:
            if command_id == 'bg1':
                return '[stdout]\nready\n[status: running]'
            return '[stdout]\ndone\n[status: finished]\n[exit code: 0]'

        @agent.tool_plain
        def stop_command(command_id: str) -> str:
            return (
                '[stdout]\nstopping\n[stopped]\n[exit code: 143]\n'
                '[File-size limit exceeded: max_file_bytes=1024]\n'
                '[job directory not removed: permission denied]'
            )

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await self._start_with_terminal_output(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='manage')], session_id=session_id)

        done = {u.tool_call_id: u for u in _tool_progress_updates(client) if u.status == 'completed'}
        assert done['c-start'].field_meta == {
            'terminal_output': {'terminal_id': 'c-start', 'data': "Started background command: 'serve'\nID: bg1"},
            'terminal_exit': {'terminal_id': 'c-start', 'exit_code': None},
        }
        assert done['c-running'].field_meta == {
            'terminal_output': {'terminal_id': 'c-running', 'data': '[stdout]\nready\n[status: running]'},
            'terminal_exit': {'terminal_id': 'c-running', 'exit_code': None},
        }
        assert done['c-done'].field_meta == {
            'terminal_output': {'terminal_id': 'c-done', 'data': '[stdout]\ndone\n[status: finished]\n[exit code: 0]'},
            'terminal_exit': {'terminal_id': 'c-done', 'exit_code': 0},
        }
        assert done['c-stop'].field_meta == {
            'terminal_output': {
                'terminal_id': 'c-stop',
                'data': (
                    '[stdout]\nstopping\n[stopped]\n[exit code: 143]\n'
                    '[File-size limit exceeded: max_file_bytes=1024]\n'
                    '[job directory not removed: permission denied]'
                ),
            },
            'terminal_exit': {'terminal_id': 'c-stop', 'exit_code': 143},
        }

    async def test_denied_execute_call_reports_denial_and_null_exit_code(self) -> None:
        command = 'printf ok\nrm -rf /tmp/x'
        delta = DeltaToolCall(name='shell', json_args=json.dumps({'command': command}), tool_call_id='c-deny')
        agent = Agent(_calls_tool_each_turn(delta))

        @agent.tool_plain(requires_approval=True)
        def shell(command: str) -> str:  # pragma: no cover
            return command

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient(decider=lambda _call: 'reject_once')
        session_id = await self._start_with_terminal_output(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='delete')], session_id=session_id)

        # Approval prompt surfaces the full multi-line command while preserving the terminal ref.
        [request] = client.permission_requests
        assert request.title == 'printf ok...'
        assert request.content is not None and len(request.content) == 2
        assert isinstance(request.content[0], schema.ContentToolCallContent)
        assert isinstance(request.content[0].content, schema.TextContentBlock)
        assert request.content[0].content.text == command
        assert request.content[1] == schema.TerminalToolCallContent(type='terminal', terminal_id='c-deny')

        [done] = [u for u in _tool_progress_updates(client) if u.status == 'failed']
        assert done.field_meta == {
            'terminal_output': {'terminal_id': 'c-deny', 'data': 'Rejected by the client.'},
            'terminal_exit': {'terminal_id': 'c-deny', 'exit_code': None},
        }

    async def test_command_events_stream_live_output_and_skip_duplicate_handles(self) -> None:
        async def shell(ctx: RunContext[None], command: str) -> str:
            assert ctx.tool_call_id is not None
            if command == 'stream':
                await ctx.emit(CommandOutputEvent(tool_call_id=ctx.tool_call_id, text=''))
                await ctx.emit(CommandOutputEvent(tool_call_id='unrelated-id', text='ignored'))
                await ctx.emit(CommandOutputEvent(tool_call_id=ctx.tool_call_id, text='line 1\n'))
                await ctx.emit(CommandOutputEvent(tool_call_id=ctx.tool_call_id, text='line 2\n'))
                await ctx.emit(
                    CommandFinishedEvent(
                        tool_call_id=ctx.tool_call_id,
                        pid=123,
                        output_path='/tmp/out',
                        status_path='/tmp/status',
                        exit_code=7,
                        truncated=False,
                    )
                )
                await ctx.emit(
                    CommandFinishedEvent(
                        tool_call_id='unrelated-id',
                        pid=124,
                        output_path='/tmp/out2',
                        status_path='/tmp/status2',
                        exit_code=0,
                        truncated=False,
                    )
                )
            else:
                # Quiet command: finishes cleanly without emitting any output chunks.
                await ctx.emit(
                    CommandFinishedEvent(
                        tool_call_id=ctx.tool_call_id,
                        pid=125,
                        output_path='/tmp/out3',
                        status_path='/tmp/status3',
                        exit_code=0,
                        truncated=False,
                    )
                )
            return 'PID: 123\nOutput: /tmp/out\nStatus: /tmp/status'

        cap = Capability[None](id='test-shell', toolsets=[FunctionToolset([Tool(shell, name='shell')])])
        calls = (
            DeltaToolCall(name='shell', json_args=json.dumps({'command': 'stream'}), tool_call_id='c-stream'),
            DeltaToolCall(name='shell', json_args=json.dumps({'command': 'quiet'}), tool_call_id='c-quiet'),
        )
        agent = Agent(_calls_tool_each_turn(*calls), deps_type=type(None), capabilities=[cap])
        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await self._start_with_terminal_output(adapter, client)

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='run')], session_id=session_id)

        assert all(u.tool_call_id != 'unrelated-id' for u in _tool_progress_updates(client))
        stream_updates = [u for u in _tool_progress_updates(client) if u.tool_call_id == 'c-stream']
        assert [u.field_meta for u in stream_updates[:-1]] == [
            {'terminal_output': {'terminal_id': 'c-stream', 'data': 'line 1\n'}},
            {'terminal_output': {'terminal_id': 'c-stream', 'data': 'line 2\n'}},
        ]
        # Completion carries only `terminal_exit`, not the internal `PID/Output/Status` handles.
        assert stream_updates[-1].status == 'completed'
        assert stream_updates[-1].field_meta == {'terminal_exit': {'terminal_id': 'c-stream', 'exit_code': 7}}

        [quiet_done] = [u for u in _tool_progress_updates(client) if u.tool_call_id == 'c-quiet']
        assert quiet_done.field_meta == {'terminal_exit': {'terminal_id': 'c-quiet', 'exit_code': 0}}

    async def test_cancelled_execute_call_closes_display_terminal(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        delta = DeltaToolCall(name='shell', json_args=json.dumps({'command': 'sleep 99'}), tool_call_id='c-cancel')
        agent = Agent(_calls_tool_each_turn(delta))

        @agent.tool_plain
        async def shell(command: str) -> str:
            started.set()
            await release.wait()
            return command  # pragma: no cover

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        session_id = await self._start_with_terminal_output(adapter, client)

        prompt_task = asyncio.create_task(
            adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='wait')], session_id=session_id)
        )
        await started.wait()
        await adapter.cancel(session_id=session_id)
        response = await prompt_task
        assert response.stop_reason == 'cancelled'

        [failed] = [u for u in _tool_progress_updates(client) if u.tool_call_id == 'c-cancel']
        assert failed.status == 'failed'
        assert failed.field_meta == {'terminal_exit': {'terminal_id': 'c-cancel', 'exit_code': None}}

    async def test_client_without_terminal_output_uses_text_content_for_execute(self) -> None:
        delta = DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo hi'}), tool_call_id='c-plain')
        agent = Agent(_calls_tool_each_turn(delta))

        @agent.tool_plain
        def shell(command: str) -> str:
            return 'hi'

        adapter: PydanticAIACPAgent[None, str] = PydanticAIACPAgent(agent)
        client = FakeClient()
        adapter.on_connect(client)
        await adapter.initialize(
            protocol_version=1,
            client_capabilities=schema.ClientCapabilities(field_meta={'terminal_output': False}),
        )
        session = await adapter.new_session(cwd='/work')

        await adapter.prompt(prompt=[schema.TextContentBlock(type='text', text='hi')], session_id=session.session_id)

        [start] = _starts(client)
        assert isinstance(start, schema.ToolCallStart)
        assert start.title == 'echo hi'
        assert start.content is None
        assert start.field_meta is None

        [done] = _tool_progress_updates(client)
        assert done.field_meta is None
        assert done.content is not None and isinstance(done.content[0], schema.ContentToolCallContent)
        assert isinstance(done.content[0].content, schema.TextContentBlock)
        assert done.content[0].content.text == 'hi'
