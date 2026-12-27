"""Tests for ACP v2 (`PydanticAIACPv2Agent`) and dual-stack v1/v2 routing (`create_acp_router`).

Not VCR tests: `FunctionModel` and `TestModel` drive the runs, and what is pinned is the adapter's ACP wire
behavior and session state, with no provider request to record.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import socket
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import anyio
import pytest
from acp import RequestError, schema as v1_schema
from acp.experimental import v2
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as v2_schema
from pydantic import AnyUrl, BaseModel, TypeAdapter

from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimitExceeded
from pydantic_ai.capabilities import AbstractCapability, Hooks, Toolset
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, ExternalToolset, FunctionToolset
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness import Permissions
from pydantic_ai_harness.experimental.acp import (
    ACPRouter,
    ACPSession,
    ACPSessionConfig,
    ACPv2Client,
    ACPv2Session,
    InMemorySessionStore,
    PydanticAIACPAgent,
    PydanticAIACPv2Agent,
    StoredSession,
    ToolCallPresentation,
    acp_filesystem,
    acp_terminal,
    chain_presenters,
    create_acp_router,
    default_coding_presenter,
    run_acp_stdio,
)
from pydantic_ai_harness.file_system import WRITE_FILE_KIND
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import no_leaked_tasks
from tests.harness.experimental.acp._wire import V2WireClient, wire_router_v1, wire_router_v2, wire_v2_agent

_CLIENT_INFO = v2_schema.Implementation(name='test-client', version='1.0.0')


@dataclass(frozen=True)
class _SessionDeps:
    cwd: str
    mcp_names: tuple[str, ...]


class _ToolCapability(AbstractCapability[None]):
    def __init__(self, toolset: FunctionToolset[None]) -> None:
        self._toolset = toolset

    def get_toolset(self) -> AbstractToolset[None]:
        return self._toolset


@dataclass
class _RefuseWhenNoText(AbstractCapability[None]):
    """Mark every response a refusal, so a response with no text ends the run in `ContentFilterError`."""

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        return replace(response, finish_reason='content_filter')


def _v2_text(text: str) -> v2_schema.TextContentBlock:
    return v2_schema.TextContentBlock(text=text)


def _last_has_tool_return(messages: list[ModelMessage]) -> bool:
    return bool(messages) and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts)


def _select_option(
    response: v2_schema.NewSessionResponse | v2_schema.ResumeSessionResponse | v2_schema.SetSessionConfigOptionResponse,
) -> v2_schema.SelectSessionConfigOption:
    assert response.config_options is not None
    [option] = response.config_options
    assert isinstance(option, v2_schema.SelectSessionConfigOption)
    return option


async def _start_v2(
    adapter: PydanticAIACPv2Agent[None, object],
    client: V2WireClient,
    *,
    cwd: str = '/ws',
) -> str:
    adapter.on_connect(client)
    await adapter.initialize(protocol_version=v2.PROTOCOL_VERSION, info=_CLIENT_INFO)
    return (await adapter.new_session(cwd=cwd)).session_id


class _PausingConnection:
    """Send through the real connection, then suspend the first matching update's sender, as a slow drain does."""

    def __init__(self, conn: ACPv2Client, pause_on: type[v2_schema.SessionUpdate]) -> None:
        self._conn = conn
        self._pause_on = pause_on
        self.paused = asyncio.Event()
        self.release = asyncio.Event()

    async def session_update(self, session_id: str, update: v2_schema.SessionUpdate) -> None:
        await self._conn.session_update(session_id=session_id, update=update)
        if isinstance(update, self._pause_on) and not self.paused.is_set():
            self.paused.set()
            await asyncio.wait_for(self.release.wait(), timeout=READINESS_WAIT_TIMEOUT)

    async def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[v2_schema.PermissionOption],
        description: str | None = None,
        subject: v2_schema.ToolCallPermissionSubjectVariant
        | v2_schema.CommandPermissionSubjectVariant
        | v2_schema.OtherPermissionSubject
        | None = None,
    ) -> v2_schema.RequestPermissionResponse:
        raise NotImplementedError  # pragma: no cover


class _PausingACPv2Agent(PydanticAIACPv2Agent[None, str]):
    def __init__(self, pause_on: type[v2_schema.SessionUpdate]) -> None:
        super().__init__(Agent(TestModel(custom_output_text='ok')))
        self._pause_on = pause_on

    def on_connect(self, conn: ACPv2Client) -> None:
        self.pausing = _PausingConnection(conn, self._pause_on)
        super().on_connect(self.pausing)


def _user_echo_and_idle(updates: list[v2_schema.SessionUpdate]) -> list[str]:
    """The live user-message texts and `idle` states, in the order the client received them."""
    return [
        u.content.text if isinstance(u, v2_schema.UserMessageChunk) else 'idle'
        for u in updates
        if isinstance(u, v2_schema.IdleSessionStateUpdate)
        or (isinstance(u, v2_schema.UserMessageChunk) and isinstance(u.content, v2_schema.TextContentBlock))
    ]


class _StallingClient(V2WireClient):
    """Stop draining at the first `stall_on` update: that send and every later one wait until `drain` is set."""

    def __init__(self, stall_on: type[v2_schema.SessionUpdate]) -> None:
        super().__init__()
        self._stall_on = stall_on
        self.stalled = asyncio.Event()
        self.drain = asyncio.Event()

    async def session_update(self, session_id: str, update: v2_schema.SessionUpdate, **kwargs: object) -> None:
        await super().session_update(session_id, update, **kwargs)
        if isinstance(update, self._stall_on):
            self.stalled.set()
        if self.stalled.is_set():
            await self.drain.wait()


class TestV2PromptEchoOrdering:
    async def test_cancel_during_the_echo_still_delivers_the_whole_prompt(self) -> None:
        adapter = _PausingACPv2Agent(v2_schema.UserMessageChunk)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            sid = (await conn.new_session(cwd='/ws')).session_id
            await conn.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
            await asyncio.wait_for(adapter.pausing.paused.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await adapter.cancel_session(sid)
            adapter.pausing.release.set()
            await client.wait_for_idle()

            assert _user_echo_and_idle(client.updates) == ['one', 'two', 'idle']

    async def test_prompt_waking_on_a_closed_adapter_is_not_echoed(self) -> None:
        started = asyncio.Event()

        async def slow_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'started'
            started.set()
            await asyncio.Event().wait()

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=slow_stream)))
        client = V2WireClient()
        async with wire_v2_agent(adapter, client) as (conn, _):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            first = (await conn.new_session(cwd='/r1')).session_id
            second = (await conn.new_session(cwd='/r2')).session_id
            await conn.prompt(session_id=first, prompt=[_v2_text('hold')])
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # Accepted and not yet started when `aclose()` clears the sessions.
            await adapter.prompt(session_id=second, prompt=[_v2_text('raced')])
            await adapter.aclose()
            await client.wait_for_idle(count=2)

            # The second prompt's turn never started, so it was never inserted into the conversation.
            assert _user_echo_and_idle(client.updates) == ['hold', 'idle', 'idle']

    async def test_close_session_does_not_echo_queued_prompts(self) -> None:
        running = asyncio.Event()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            running.set()
            await asyncio.Event().wait()
            yield 'unreachable'  # pragma: no cover

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            sid = (await conn.new_session(cwd='/ws')).session_id
            await conn.prompt(session_id=sid, prompt=[_v2_text('one')])
            await asyncio.wait_for(running.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await conn.prompt(session_id=sid, prompt=[_v2_text('two')])
            await conn.close_session(session_id=sid)
            await client.wait_for_idle()

            assert _user_echo_and_idle(client.updates) == ['one', 'idle']

    async def test_resume_while_reporting_running_shows_the_prompt_once(self) -> None:
        adapter = _PausingACPv2Agent(v2_schema.RunningSessionStateUpdate)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            sid = (await conn.new_session(cwd='/ws')).session_id
            await conn.prompt(session_id=sid, prompt=[_v2_text('one')])
            await asyncio.wait_for(adapter.pausing.paused.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await conn.resume_session(session_id=sid, cwd='/ws', replay_from=v2_schema.ReplayFromStartVariant())
            adapter.pausing.release.set()
            await client.wait_for_idle()

            assert _user_echo_and_idle(client.updates) == ['one', 'idle']

    async def test_resume_during_the_echo_replays_the_whole_prompt_after_it(self) -> None:
        adapter = _PausingACPv2Agent(v2_schema.UserMessageChunk)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            sid = (await conn.new_session(cwd='/ws')).session_id
            await conn.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
            await asyncio.wait_for(adapter.pausing.paused.wait(), timeout=READINESS_WAIT_TIMEOUT)
            sent_before = len(client.updates)
            resuming = asyncio.create_task(
                adapter.resume_session(session_id=sid, cwd='/ws', replay_from=v2_schema.ReplayFromStartVariant())
            )
            await anyio.wait_all_tasks_blocked()
            adapter.pausing.release.set()
            await asyncio.wait_for(resuming, timeout=READINESS_WAIT_TIMEOUT)
            await client.wait_for_idle()

            # The rest of the echo goes out first, then the replay holds each block once.
            assert _user_echo_and_idle(client.updates[sent_before:]) == ['two', 'one', 'two', 'idle']

    async def test_failed_echo_ends_the_turn_with_an_error(self) -> None:
        class FailingClient(V2WireClient):
            async def session_update(self, session_id: str, update: v2_schema.SessionUpdate, **kwargs: object) -> None:
                if isinstance(update, v2_schema.UserMessageChunk):
                    raise ConnectionError('gone')
                await super().session_update(session_id, update, **kwargs)

        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = FailingClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])

        assert (await client.wait_for_idle()).stop_reason == 'error'

    @pytest.mark.parametrize('stall_on', [v2_schema.RunningSessionStateUpdate, v2_schema.UserMessageChunk])
    @pytest.mark.parametrize('second', ['cancel_session', 'close_session', 'aclose'])
    async def test_second_cancel_ends_a_turn_stalled_on_a_client_that_never_reads(
        self,
        stall_on: type[v2_schema.SessionUpdate],
        second: Literal['cancel_session', 'close_session', 'aclose'],
    ) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = _StallingClient(stall_on)
        sid = await _start_v2(adapter, client)
        with no_leaked_tasks():
            await adapter.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
            [turn] = [task for task in asyncio.all_tasks() if task.get_name().startswith('acp-v2-turn-')]
            await asyncio.wait_for(client.stalled.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await adapter.cancel_session(sid)
            await anyio.wait_all_tasks_blocked()
            assert not turn.done()

            if second == 'cancel_session':
                await adapter.cancel_session(sid)
            elif second == 'close_session':
                await asyncio.wait_for(adapter.close_session(sid), timeout=READINESS_WAIT_TIMEOUT)
            else:
                await asyncio.wait_for(adapter.aclose(), timeout=READINESS_WAIT_TIMEOUT)
            await asyncio.wait((turn,), timeout=READINESS_WAIT_TIMEOUT)
            assert turn.cancelled()

            # After two `cancel_session` calls during the echo, its task still waits to send `idle`.
            await asyncio.wait_for(adapter.aclose(), timeout=READINESS_WAIT_TIMEOUT)

    async def test_second_cancel_just_after_the_echo_finishes_still_sends_idle(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        cancels: list[asyncio.Task[None]] = []

        class CancellingClient(_StallingClient):
            async def session_update(self, session_id: str, update: v2_schema.SessionUpdate, **kwargs: object) -> None:
                await super().session_update(session_id, update, **kwargs)
                if isinstance(update, v2_schema.UserMessageChunk):
                    # Runs after the echo task has ended and before its turn resumes.
                    cancels.append(asyncio.create_task(adapter.cancel_session(session_id)))

        client = CancellingClient(v2_schema.UserMessageChunk)
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
        await asyncio.wait_for(client.stalled.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel_session(sid)
        await anyio.wait_all_tasks_blocked()
        client.drain.set()

        assert (await client.wait_for_idle()).stop_reason == 'cancelled'
        assert _user_echo_and_idle(client.updates) == ['one', 'idle']

    async def test_two_cancels_in_one_loop_iteration_end_a_turn_stalled_in_the_echo(self) -> None:
        """asyncio raises one `CancelledError` for two `Task.cancel()` calls made before the task next runs."""
        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = _StallingClient(v2_schema.UserMessageChunk)
        sid = await _start_v2(adapter, client)
        with no_leaked_tasks():
            await adapter.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
            [turn] = [task for task in asyncio.all_tasks() if task.get_name().startswith('acp-v2-turn-')]
            await asyncio.wait_for(client.stalled.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await adapter.cancel_session(sid)
            await adapter.cancel_session(sid)
            await asyncio.wait((turn,), timeout=READINESS_WAIT_TIMEOUT)
            done = turn.done()
            await asyncio.wait_for(adapter.aclose(), timeout=READINESS_WAIT_TIMEOUT)
            assert done

    async def test_idle_follows_an_echo_cut_by_a_second_cancel(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = _StallingClient(v2_schema.UserMessageChunk)
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
        await asyncio.wait_for(client.stalled.wait(), timeout=READINESS_WAIT_TIMEOUT)
        for _ in range(2):
            await adapter.cancel_session(sid)
            await anyio.wait_all_tasks_blocked()
        client.drain.set()
        await client.wait_for_idle()

        assert _user_echo_and_idle(client.updates) == ['one', 'idle']


class TestV2LifecycleAndStreaming:
    async def test_initialize_capabilities_and_login(self) -> None:
        with pytest.raises(ValueError, match='mcp_capabilities requires a session_config'):
            PydanticAIACPv2Agent(Agent(TestModel()), mcp_capabilities=v1_schema.McpCapabilities(http=True))

        adapter = PydanticAIACPv2Agent(
            Agent(TestModel()),
            name='custom-v2',
            version='2.3.4',
            session_config=lambda _s: ACPSessionConfig(deps=None),
            prompt_capabilities=v1_schema.PromptCapabilities(image=True, audio=True, embedded_context=True),
            mcp_capabilities=v1_schema.McpCapabilities(http=True),
        )
        client = V2WireClient()
        adapter.on_connect(client)
        response = await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert response.protocol_version == v2.PROTOCOL_VERSION
        assert response.info == v2_schema.Implementation(name='custom-v2', version='2.3.4')
        assert response.capabilities is not None and response.capabilities.session is not None
        prompt_caps = response.capabilities.session.prompt
        assert prompt_caps is not None
        assert prompt_caps.image is not None
        assert prompt_caps.audio is not None
        assert prompt_caps.embedded_context is not None
        assert response.capabilities.session.mcp is not None
        assert response.capabilities.session.mcp.stdio is not None
        assert response.capabilities.session.mcp.http is not None
        assert await adapter.login(method_id='none') == v2_schema.LoginAuthResponse()

        # Also accepts v2 capability models directly and keeps v1 stdio parity when session_config is set.
        v2_caps_adapter = PydanticAIACPv2Agent(
            Agent(TestModel()),
            session_config=lambda _s: ACPSessionConfig(deps=None),
            prompt_capabilities=v2_schema.PromptCapabilities(image=v2_schema.PromptImageCapabilities()),
            mcp_capabilities=v2_schema.McpCapabilities(http=v2_schema.McpHttpCapabilities()),
        )
        res2 = await v2_caps_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert res2.capabilities is not None and res2.capabilities.session is not None
        assert res2.capabilities.session.prompt is not None and res2.capabilities.session.prompt.image is not None
        assert res2.capabilities.session.mcp is not None
        assert res2.capabilities.session.mcp.http is not None
        assert res2.capabilities.session.mcp.stdio is None

        v1_shaped_adapter = PydanticAIACPv2Agent(
            Agent(TestModel()),
            session_config=lambda _s: ACPSessionConfig(deps=None),
            prompt_capabilities=v1_schema.PromptCapabilities(),
            mcp_capabilities=v1_schema.McpCapabilities(sse=True),
        )
        res3 = await v1_shaped_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert res3.capabilities is not None and res3.capabilities.session is not None
        assert res3.capabilities.session.prompt is None
        assert res3.capabilities.session.mcp is not None
        assert res3.capabilities.session.mcp.stdio is not None
        assert res3.capabilities.session.mcp.http is None

        no_cfg_adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        res_no_cfg = await no_cfg_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert res_no_cfg.capabilities is not None and res_no_cfg.capabilities.session is not None
        assert res_no_cfg.capabilities.session.mcp is None

        # A dual-stack router with a v1 session_config and no mcp_capabilities advertises stdio on v2.
        router_stdio = create_acp_router(
            Agent(TestModel()),
            session_config=lambda _s: ACPSessionConfig(deps=None),
        )
        async with wire_router_v2(router_stdio) as (conn_stdio, _client_stdio):
            init_stdio = await conn_stdio.initialize(protocol_version=2, info=_CLIENT_INFO)
            assert init_stdio.capabilities is not None and init_stdio.capabilities.session is not None
            assert init_stdio.capabilities.session.mcp is not None
            assert init_stdio.capabilities.session.mcp.stdio is not None
            assert init_stdio.capabilities.session.mcp.http is None

        image_only_adapter = PydanticAIACPv2Agent(
            Agent(TestModel()),
            prompt_capabilities=v1_schema.PromptCapabilities(image=True),
        )
        res4 = await image_only_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert res4.capabilities is not None and res4.capabilities.session is not None
        assert res4.capabilities.session.prompt is not None
        assert res4.capabilities.session.prompt.image is not None
        assert res4.capabilities.session.prompt.embedded_context is None

        audio_only_adapter = PydanticAIACPv2Agent(
            Agent(TestModel()),
            prompt_capabilities=v1_schema.PromptCapabilities(audio=True),
        )
        res5 = await audio_only_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        assert res5.capabilities is not None and res5.capabilities.session is not None
        assert res5.capabilities.session.prompt is not None
        assert res5.capabilities.session.prompt.image is None
        assert res5.capabilities.session.prompt.audio is not None

    async def test_prompt_receipt_streams_text_thinking_and_idle_usage(self) -> None:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaThinkingCalls]:
            yield {0: DeltaThinkingPart(content='pondering ')}
            yield {0: DeltaThinkingPart(content='deeply')}
            yield 'hello '
            yield 'world'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        async with wire_v2_agent(adapter) as (conn, client):
            init = await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            assert init.protocol_version == 2
            session = await conn.new_session(cwd='/ws')
            assert session.config_options is None
            receipt = await conn.prompt(session_id=session.session_id, prompt=[_v2_text('hi')])
            assert receipt.message_id
            idle = await client.wait_for_idle()

        assert idle.stop_reason == 'end_turn'
        assert idle.usage is not None
        assert isinstance(client.updates[0], v2_schema.RunningSessionStateUpdate)
        assert client.thoughts() == 'pondering deeply'
        assert client.texts() == 'hello world'

    async def test_prompt_receipt_live_user_message_chunk_carries_receipt_id(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='ok')))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        receipt = await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')])
        await client.wait_for_idle()

        assert client.updates[:2] == [
            v2_schema.RunningSessionStateUpdate(),
            v2_schema.UserMessageChunk(message_id=receipt.message_id, content=_v2_text('hi')),
        ]

    async def test_live_user_message_echoes_each_block_under_one_receipt_id(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='ok')))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        receipt = await adapter.prompt(session_id=sid, prompt=[_v2_text('one'), _v2_text('two')])
        await client.wait_for_idle()

        assert client.updates[1:3] == [
            v2_schema.UserMessageChunk(message_id=receipt.message_id, content=_v2_text('one')),
            v2_schema.UserMessageChunk(message_id=receipt.message_id, content=_v2_text('two')),
        ]

    async def test_large_prompt_is_echoed_in_updates_a_client_can_read(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='ok')), session_store=InMemorySessionStore())
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        text = _v2_text('é' * 20_000)
        image = v2_schema.ImageContentBlock(data='A' * 100_000, mime_type='image/png')
        receipt = await adapter.prompt(session_id=sid, prompt=[text, image])
        await client.wait_for_idle()

        echo = [u for u in client.updates if isinstance(u, (v2_schema.UserMessageChunk, v2_schema.UserMessageUpdate))]
        assert {u.message_id for u in echo} == {receipt.message_id}
        # The SDK escapes non-ASCII text on the wire, and asyncio's default line buffer is 64 KiB.
        assert all(len(json.dumps(u.model_dump(mode='json', exclude_unset=True))) < 64 * 1024 for u in echo)
        chunks = [u.content for u in echo if isinstance(u, v2_schema.UserMessageChunk)]
        assert ''.join(c.text for c in chunks if isinstance(c, v2_schema.TextContentBlock)) == text.text
        # The image can't be split, so its echo carries no `content`, which leaves the client's content as is.
        assert echo[-1] == v2_schema.UserMessageUpdate(message_id=receipt.message_id)
        assert 'content' not in echo[-1].model_fields_set

        client.updates.clear()
        await adapter.resume_session(session_id=sid, cwd='/ws', replay_from=v2_schema.ReplayFromStartVariant())

        # Replay holds the chunks sent live, and the whole of the block that could not be split.
        replayed = [u.content for u in client.updates if isinstance(u, v2_schema.UserMessageChunk)]
        assert replayed == [*chunks, image]

    async def test_queued_prompt_live_user_message_uses_each_receipt_id(self) -> None:
        release = asyncio.Event()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            await release.wait()
            yield 'done'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        first = await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
        second = await adapter.prompt(session_id=sid, prompt=[_v2_text('two')])
        release.set()
        await client.wait_for_idle(count=2)

        # Each queued turn echoes its own prompt at turn start, not at receipt time.
        relevant = [
            u for u in client.updates if isinstance(u, (v2_schema.UserMessageChunk, v2_schema.IdleSessionStateUpdate))
        ]
        assert [type(u) for u in relevant] == [v2_schema.UserMessageChunk, v2_schema.IdleSessionStateUpdate] * 2
        chunks = [u for u in relevant if isinstance(u, v2_schema.UserMessageChunk)]
        assert [chunk.message_id for chunk in chunks] == [first.message_id, second.message_id]
        assert [chunk.content for chunk in chunks] == [_v2_text('one'), _v2_text('two')]

    @pytest.mark.parametrize('end', ['cancel_session', 'close_session'])
    async def test_prompt_cancelled_before_its_turn_is_not_echoed(
        self, end: Literal['cancel_session', 'close_session']
    ) -> None:
        running = asyncio.Event()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            running.set()
            await asyncio.Event().wait()
            yield 'unreachable'  # pragma: no cover

        adapter = PydanticAIACPv2Agent(
            Agent(FunctionModel(stream_function=stream)), session_store=InMemorySessionStore()
        )
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        first = await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
        await asyncio.wait_for(running.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('two')])
        # The last prompt's task has not taken its first step when it is cancelled.
        await adapter.prompt(session_id=sid, prompt=[_v2_text('three')])
        if end == 'cancel_session':
            await adapter.cancel_session(sid)
        else:
            await adapter.close_session(sid)
        await client.wait_for_idle()

        chunks = [u for u in client.updates if isinstance(u, v2_schema.UserMessageChunk)]
        assert [(chunk.message_id, chunk.content) for chunk in chunks] == [
            (first.message_id, _v2_text('one')),
        ]

    async def test_prompt_cancelled_while_reporting_running_is_not_echoed(self) -> None:
        sending, cancelled = asyncio.Event(), asyncio.Event()

        class SlowRunningClient(V2WireClient):
            async def session_update(self, session_id: str, update: v2_schema.SessionUpdate, **kwargs: object) -> None:
                await super().session_update(session_id, update, **kwargs)
                if isinstance(update, v2_schema.RunningSessionStateUpdate):
                    sending.set()
                    await cancelled.wait()

        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = SlowRunningClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
        await asyncio.wait_for(sending.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel_session(sid)

        assert (await client.wait_for_idle()).stop_reason == 'cancelled'
        assert not any(isinstance(u, v2_schema.UserMessageChunk) for u in client.updates)

    async def test_resume_replay_emits_one_user_message_chunk_per_prompt(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='ok')), session_store=InMemorySessionStore())
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        first = await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
        await client.wait_for_idle()
        second = await adapter.prompt(session_id=sid, prompt=[_v2_text('two')])
        await client.wait_for_idle(count=2)
        client.updates.clear()

        await adapter.resume_session(session_id=sid, cwd='/ws', replay_from=v2_schema.ReplayFromStartVariant())

        # Each echoed chunk is recorded as it is sent, so replay holds exactly one chunk per prompt.
        chunks = [u for u in client.updates if isinstance(u, v2_schema.UserMessageChunk)]
        assert [(chunk.message_id, chunk.content) for chunk in chunks] == [
            (first.message_id, _v2_text('one')),
            (second.message_id, _v2_text('two')),
        ]

    async def test_structured_output_emits_json_text(self) -> None:
        class Answer(BaseModel):
            value: int

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaThinkingCalls | DeltaToolCalls]:
            yield {0: DeltaThinkingPart(content='think')}
            yield {1: DeltaToolCall(name='final_result', json_args='{"value": 42}')}

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream), output_type=Answer))
        client = V2WireClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        session = await adapter.new_session(cwd='/ws')
        await adapter.prompt(session_id=session.session_id, prompt=[_v2_text('compute')])
        idle = await client.wait_for_idle()
        assert idle.stop_reason == 'end_turn'
        assert client.thoughts() == 'think'
        assert '{"value": 42}' in client.texts()

    async def test_idempotency_key_deduplicates_prompt(self) -> None:
        calls = 0

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            nonlocal calls
            calls += 1
            yield 'once'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        client = V2WireClient()
        session_id = await _start_v2(adapter, client)
        first = await adapter.prompt(session_id=session_id, prompt=[_v2_text('hi')], idempotency_key='k1')
        second = await adapter.prompt(session_id=session_id, prompt=[_v2_text('hi')], idempotency_key='k1')
        assert first.message_id == second.message_id
        await client.wait_for_idle()
        assert calls == 1

    async def test_on_turn_started_gets_each_turn_but_no_replay(self) -> None:
        """The hook is called with every accepted prompt's task, a queued one included, and not for a retried prompt."""
        started: list[tuple[str, asyncio.Task[None]]] = []

        class Adapter(PydanticAIACPv2Agent[None, str]):
            def on_turn_started(self, session_id: str, task: asyncio.Task[None]) -> None:
                started.append((session_id, task))

        adapter = Adapter(Agent(TestModel()))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        for key in ('k1', 'k1', 'k2'):
            await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')], idempotency_key=key)
        assert [session_id for session_id, _ in started] == [sid, sid]
        assert not any(task.done() for _, task in started)
        await asyncio.wait_for(asyncio.gather(*(task for _, task in started)), timeout=READINESS_WAIT_TIMEOUT)

    async def test_prompt_queue_is_bounded_by_count(self) -> None:
        """A session holds a bounded number of unfinished turns; a retry of an accepted prompt still gets its receipt."""
        release = asyncio.Event()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            await release.wait()
            yield 'done'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        receipts = [
            await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')], idempotency_key=f'k{i}') for i in range(32)
        ]
        with pytest.raises(RequestError) as exc:
            await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')], idempotency_key='rejected')
        assert exc.value.code == -32600
        assert exc.value.data == {'session_id': sid, 'reason': 'too many prompts are queued'}
        retry = await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')], idempotency_key='k31')
        assert retry == receipts[31]

        release.set()
        await client.wait_for_idle(count=32)
        # A rejected prompt left no receipt behind, so its key can be sent again.
        accepted = await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')], idempotency_key='rejected')
        assert accepted.message_id not in {receipt.message_id for receipt in receipts}
        await client.wait_for_idle(count=33)

    async def test_prompt_queue_is_bounded_by_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unfinished prompts have a total size bound, which a prompt sent to an idle session may exceed."""
        monkeypatch.setattr('pydantic_ai_harness.experimental.acp._v2_adapter._MAX_QUEUED_PROMPT_BYTES', 1000)
        release = asyncio.Event()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            await release.wait()
            yield 'done'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('x' * 600)])
        with pytest.raises(RequestError) as exc:
            await adapter.prompt(session_id=sid, prompt=[_v2_text('x' * 600)])
        assert exc.value.data == {'session_id': sid, 'reason': 'too many prompts are queued'}
        await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')])
        release.set()
        await client.wait_for_idle(count=2)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('x' * 2000)])
        await client.wait_for_idle(count=3)

    async def test_prompt_unknown_session_and_mcp_without_session_config(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel()))
        client = V2WireClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)

        with pytest.raises(RequestError) as exc:
            await adapter.prompt(session_id='missing', prompt=[_v2_text('hi')])
        assert exc.value.code == -32002
        assert exc.value.data == {'sessionId': 'missing'}

        with pytest.raises(RequestError) as mcp_exc:
            await adapter.new_session(
                cwd='/ws',
                mcp_servers=[v2_schema.StdioMcpServer(name='s', command='echo', args=[])],
            )
        assert mcp_exc.value.code == -32602

    async def test_prompt_content_blocks_all_variants(self) -> None:
        seen_prompts: list[str | Sequence[UserContent]] = []

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            first_part = messages[-1].parts[0]
            assert isinstance(first_part, UserPromptPart)
            seen_prompts.append(first_part.content)
            yield 'ok'

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=stream)))
        client = V2WireClient()
        session_id = await _start_v2(adapter, client)
        raw_img = b'\x89PNG\r\n'
        blocks: list[
            v2_schema.TextContentBlock
            | v2_schema.ImageContentBlock
            | v2_schema.AudioContentBlock
            | v2_schema.ResourceContentBlock
            | v2_schema.EmbeddedResourceContentBlock
            | v2_schema.SkillContentBlock
            | v2_schema.OtherContentBlock
        ] = [
            _v2_text('hello'),
            v2_schema.ImageContentBlock(data=base64.b64encode(raw_img).decode(), mime_type='image/png'),
            v2_schema.ImageContentBlock(data='', mime_type='image/png', uri=AnyUrl('https://example.com/a.png')),
            v2_schema.AudioContentBlock(data=base64.b64encode(b'snd').decode(), mime_type='audio/wav'),
            v2_schema.EmbeddedResourceContentBlock(
                resource=v2_schema.TextResourceContents(uri=AnyUrl('file:///a.txt'), text='file text')
            ),
            v2_schema.EmbeddedResourceContentBlock(
                resource=v2_schema.BlobResourceContents(
                    uri=AnyUrl('file:///a.bin'), blob=base64.b64encode(b'xx').decode()
                )
            ),
            v2_schema.ResourceContentBlock(name='a.txt', uri=AnyUrl('file:///a.txt'), title='My File'),
            v2_schema.ResourceContentBlock(name='', uri=AnyUrl('file:///b.txt')),
            v2_schema.SkillContentBlock(name='review'),
            v2_schema.OtherContentBlock(type='custom'),
        ]
        await adapter.prompt(session_id=session_id, prompt=blocks)
        await client.wait_for_idle()
        assert len(seen_prompts) == 1
        items = seen_prompts[0]
        assert isinstance(items, Sequence) and not isinstance(items, str)
        assert items[0] == 'hello'
        assert isinstance(items[1], BinaryContent) and items[1].data == raw_img
        assert isinstance(items[2], ImageUrl) and items[2].url == 'https://example.com/a.png'
        assert isinstance(items[3], BinaryContent) and items[3].media_type == 'audio/wav'
        assert items[4] == 'file text'
        assert isinstance(items[5], BinaryContent) and items[5].media_type == 'application/octet-stream'
        assert items[6] == 'My File (file:///a.txt)'
        assert items[7] == 'file:///b.txt'
        assert items[8] == '/review'
        assert json.loads(str(items[9])) == {'type': 'custom'}

    async def test_large_non_ascii_output_chunks_over_v2_wire(self) -> None:
        payload = '\U0001f600' * 20_000
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text=payload)))
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('go')])
            idle = await client.wait_for_idle()
        assert idle.stop_reason == 'end_turn'
        assert client.texts() == payload

    async def test_usage_limit_commits_history_and_reports_stop_reason(self) -> None:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[dict[int, DeltaToolCall]]:
            yield {0: DeltaToolCall(name='spin', json_args='{}')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def spin() -> str:
            return 'again'

        store = InMemorySessionStore()
        adapter = PydanticAIACPv2Agent(agent, usage_limits=UsageLimits(request_limit=2), session_store=store)
        client = V2WireClient()
        session_id = await _start_v2(adapter, client)
        await adapter.prompt(session_id=session_id, prompt=[_v2_text('loop')])
        idle = await client.wait_for_idle()
        assert idle.stop_reason == 'max_turn_requests'
        assert idle.usage is not None
        assert adapter.session_history(session_id)

    @pytest.mark.parametrize(
        'chunks', [[''], [{0: DeltaThinkingPart(content='I should refuse.')}]], ids=['empty', 'thinking-only']
    )
    async def test_refusal_without_text_reports_refusal_and_rolls_the_turn_back(
        self, chunks: list[str | dict[int, DeltaThinkingPart]]
    ) -> None:
        """A refusal with no text ends the turn `refusal`, not `error`, and the turn is rolled back.

        Not a VCR test: no provider recording yields this refusal on demand, so it is synthesized with a
        `FunctionModel` and a capability that marks the response `content_filter`.
        """

        async def refuse(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaThinkingPart]]:
            for chunk in chunks:
                yield chunk

        agent = Agent(FunctionModel(stream_function=refuse), deps_type=type(None), capabilities=[_RefuseWhenNoText()])
        adapter: PydanticAIACPv2Agent[None, object] = PydanticAIACPv2Agent(agent)
        client = V2WireClient()
        session_id = await _start_v2(adapter, client)
        await adapter.prompt(session_id=session_id, prompt=[_v2_text('go')])
        idle = await client.wait_for_idle()
        assert idle.stop_reason == 'refusal'
        assert idle.error is None
        assert idle.usage is not None and idle.usage.input_tokens > 0
        assert not any('content_filter' in str(update) for update in client.updates)
        assert adapter.session_history(session_id) == []

    async def test_unhandled_error_and_request_error_emit_idle_error(self, caplog: pytest.LogCaptureFixture) -> None:
        async def boom(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            raise RuntimeError('model exploded')
            yield ''  # pragma: no cover

        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=boom)))
        client = V2WireClient()
        session_id = await _start_v2(adapter, client)
        with caplog.at_level(logging.ERROR):
            await adapter.prompt(session_id=session_id, prompt=[_v2_text('go')])
            idle = await client.wait_for_idle()
        assert idle.stop_reason == 'error'
        assert idle.error is not None
        assert idle.error.code == -32603
        assert 'model exploded' in idle.error.message
        assert f'ACP v2 turn failed for session {session_id}' in caplog.text
        assert 'RuntimeError: model exploded' in caplog.text

        # Also cover a tool raising RequestError mapping to an invalid_params idle error.
        agent2 = Agent(TestModel())

        @agent2.tool_plain
        def ext() -> str:
            raise RequestError.invalid_params({'bad': True})

        adapter2 = PydanticAIACPv2Agent(agent2)
        client2 = V2WireClient()
        sid2 = await _start_v2(adapter2, client2)
        await adapter2.prompt(session_id=sid2, prompt=[_v2_text('go')])
        idle2 = await client2.wait_for_idle()
        assert idle2.stop_reason == 'error'
        assert idle2.error is not None and idle2.error.code == -32602


class TestV2ToolsAndTerminalStreaming:
    async def test_patch_semantics_and_rich_diff_and_locations(self) -> None:
        calls = [
            DeltaToolCall(
                name='edit_file',
                json_args=json.dumps({'path': '/ws/src/a.py', 'old_text': 'a\fb = 1', 'new_text': 'a\fb = 2'}),
                tool_call_id='c-edit',
            ),
            DeltaToolCall(
                name='write_file',
                json_args=json.dumps({'path': '/ws/src/new\tfile.py', 'content': 'x = 1\n'}),
                tool_call_id='c-write',
            ),
            DeltaToolCall(
                name='custom_rich',
                json_args='not-json',
                tool_call_id='c-custom',
            ),
            DeltaToolCall(
                name='retry_tool',
                json_args=json.dumps({'x': 'a' * 20_000}),
                tool_call_id='c-retry',
            ),
            DeltaToolCall(name='none_tool', json_args='{}', tool_call_id='c-none'),
            DeltaToolCall(name='long_tool', json_args='{}', tool_call_id='c-long'),
            DeltaToolCall(name='bare_exec', json_args='{}', tool_call_id='c-bare'),
        ]

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_has_tool_return(messages):
                yield 'done'
                return
            yield dict(enumerate(calls))
            # Stream an edit outside cwd across two argument deltas to cover `ToolCallPartDelta` and relative-path fallback.
            yield {
                len(calls): DeltaToolCall(
                    name='edit_file', json_args='{"path": "/outside/other.py", ', tool_call_id='c-outside'
                )
            }
            yield {len(calls): DeltaToolCall(json_args='"old_text": "1", "new_text": "2"}', tool_call_id='c-outside')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            return 'edited'

        @agent.tool_plain
        def write_file(path: str, content: str) -> str:
            return 'written'

        @agent.tool_plain
        def custom_rich() -> str:
            return 'unused'  # pragma: no cover

        @agent.tool_plain
        def retry_tool(x: str) -> str:
            raise ModelRetry('try again')

        @agent.tool_plain
        def none_tool() -> None:
            return None

        @agent.tool_plain
        def long_tool() -> str:
            return 'c' * 20_000

        @agent.tool_plain
        def bare_exec() -> str:
            return 'ran'

        def presenter(call: ToolCallPart) -> ToolCallPresentation | None:
            if call.tool_name == 'bare_exec':
                return ToolCallPresentation(title='Bare Exec', kind='execute')
            if call.tool_name == 'custom_rich':
                return ToolCallPresentation(
                    title='Custom Rich',
                    kind='read',
                    locations=(v1_schema.ToolCallLocation(path='/ws/f.py', line=7),),
                    content=(
                        v1_schema.ContentToolCallContent(
                            type='content', content=v1_schema.TextContentBlock(type='text', text='note')
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.ImageContentBlock(
                                type='image', data='', mime_type='image/png', uri='https://example.com/i.png'
                            ),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.ImageContentBlock(type='image', data='AA==', mime_type='image/png'),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.AudioContentBlock(type='audio', data='AA==', mime_type='audio/wav'),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.ResourceContentBlock(
                                type='resource_link', name='r', uri='file:///r.txt', title='R'
                            ),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.ResourceContentBlock(
                                type='resource_link', name='r2', uri='file:///r2.txt'
                            ),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.EmbeddedResourceContentBlock(
                                type='resource',
                                resource=v1_schema.TextResourceContents(uri='file:///t.txt', text='txt'),
                            ),
                        ),
                        v1_schema.ContentToolCallContent(
                            type='content',
                            content=v1_schema.EmbeddedResourceContentBlock(
                                type='resource',
                                resource=v1_schema.BlobResourceContents(uri='file:///b.bin', blob='AA=='),
                            ),
                        ),
                        v1_schema.TerminalToolCallContent(type='terminal', terminal_id='t-ref'),
                        v1_schema.ToolCallContentSession(type='session', session_id='sub-1'),
                    ),
                )
            return None

        adapter = PydanticAIACPv2Agent(agent, tool_presenter=chain_presenters(presenter, default_coding_presenter))
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('go')])
            idle = await client.wait_for_idle()

        assert idle.stop_reason == 'end_turn'
        tool_updates = [u for u in client.updates if isinstance(u, v2_schema.SessionToolCallUpdate)]

        # Edit diff has ModifyDiffChange + git_patch, and its completion patch omits `title` and `content`.
        edit_updates = [u for u in tool_updates if u.tool_call_id == 'c-edit']
        assert len(edit_updates) == 2
        assert edit_updates[0].kind == 'edit'
        assert edit_updates[0].content is not None
        [diff] = edit_updates[0].content
        assert isinstance(diff, v2_schema.DiffToolCallContent)
        assert isinstance(diff.changes[0], v2_schema.ModifyDiffChange)
        assert diff.patch is not None and diff.patch.format == 'git_patch'
        assert '-a\fb = 1\n\\ No newline at end of file\n+a\fb = 2\n\\ No newline at end of file\n' in diff.patch.text
        # Completion patch must NOT set `title` or `content` (patch semantics).
        assert 'title' not in edit_updates[1].model_fields_set
        assert 'content' not in edit_updates[1].model_fields_set
        assert edit_updates[1].status == 'completed'

        # Write diff has AddDiffChange + new file mode header, and quotes special chars in headers.
        write_start = [u for u in tool_updates if u.tool_call_id == 'c-write'][0]
        assert write_start.content is not None
        assert isinstance(write_start.content[0], v2_schema.DiffToolCallContent)
        assert isinstance(write_start.content[0].changes[0], v2_schema.AddDiffChange)
        assert write_start.content[0].patch is not None
        assert 'diff --git "a/src/new\\tfile.py" "b/src/new\\tfile.py"\n' in write_start.content[0].patch.text
        assert 'new file mode 100644' in write_start.content[0].patch.text

        # An edit outside `cwd` keeps its real path, with no patch a client would apply at the session root.
        outside_start = [u for u in tool_updates if u.tool_call_id == 'c-outside'][0]
        assert outside_start.content is not None
        [outside_diff] = outside_start.content
        assert isinstance(outside_diff, v2_schema.DiffToolCallContent)
        assert outside_diff.changes == [v2_schema.ModifyDiffChange(path='/outside/other.py', file_type='text')]
        assert outside_diff.patch is None

        # Custom rich preserved locations with line number and all content variants.
        custom_start = [u for u in tool_updates if u.tool_call_id == 'c-custom'][0]
        assert custom_start.locations is not None and custom_start.locations[0].line == 7
        assert custom_start.content is not None and len(custom_start.content) == 10

        # Retried tool reports failed status with truncated output text content.
        retry_done = [u for u in tool_updates if u.tool_call_id == 'c-retry'][-1]
        assert retry_done.status == 'failed'
        assert retry_done.content is not None

    async def test_oversized_or_quadratic_diff_omits_git_patch(self) -> None:
        many_old = '\n'.join(f'a{i}' for i in range(300)) + '\n'
        many_new = '\n'.join(f'b{i}' for i in range(300)) + '\n'
        calls = [
            DeltaToolCall(
                name='edit_file',
                json_args=json.dumps({'path': '/ws/big.txt', 'old_text': 'x' * 50_000, 'new_text': 'y'}),
                tool_call_id='c-huge',
            ),
            DeltaToolCall(
                name='edit_file',
                json_args=json.dumps({'path': '/ws/many.txt', 'old_text': many_old, 'new_text': many_new}),
                tool_call_id='c-pairs',
            ),
            DeltaToolCall(
                name='edit_file',
                json_args=json.dumps({'path': '/ws/wide.txt', 'old_text': 'a' * 30_000, 'new_text': 'b' * 30_000}),
                tool_call_id='c-rendered',
            ),
        ]

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_has_tool_return(messages):
                yield 'done'
                return
            yield dict(enumerate(calls))

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            return 'edited'

        adapter = PydanticAIACPv2Agent(agent)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('edit')])
            idle = await client.wait_for_idle()

        assert idle.stop_reason == 'end_turn'
        for call_id in ('c-huge', 'c-pairs', 'c-rendered'):
            start = [
                u
                for u in client.updates
                if isinstance(u, v2_schema.SessionToolCallUpdate) and u.tool_call_id == call_id
            ][0]
            assert start.content is not None
            [diff] = start.content
            assert isinstance(diff, v2_schema.DiffToolCallContent)
            assert isinstance(diff.changes[0], v2_schema.ModifyDiffChange)
            assert diff.patch is None

    async def test_shell_events_stream_v2_terminal_updates_and_base64_chunks(self) -> None:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_has_tool_return(messages):
                yield 'all done'
                return
            yield {
                0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo hi'}), tool_call_id='c-stream'),
                1: DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'false'}), tool_call_id='c-run'),
                2: DeltaToolCall(name='run_command', json_args=json.dumps({'command': 'sleep'}), tool_call_id='c-to'),
                3: DeltaToolCall(name='custom_exec', json_args=json.dumps({}), tool_call_id='c-lazy'),
                4: DeltaToolCall(name='custom_out', json_args=json.dumps({}), tool_call_id='c-lazy-out'),
                5: DeltaToolCall(name='failing_exec', json_args=json.dumps({}), tool_call_id='c-fail'),
                6: DeltaToolCall(
                    name='run_command', json_args=json.dumps({'command': 'cat log'}), tool_call_id='c-mid'
                ),
                7: DeltaToolCall(
                    name='check_command', json_args=json.dumps({'command_id': 'job-1'}), tool_call_id='c-check'
                ),
            }

        toolset = FunctionToolset[None]()

        @toolset.tool
        async def shell(ctx: RunContext[None], command: str) -> str:
            await ctx.emit(CommandStartedEvent(command=command, pid=123))
            await ctx.emit(CommandOutputEvent(text=''))  # empty ignored
            await ctx.emit(CommandOutputEvent(text='line 1\n'))
            await ctx.emit(CommandOutputEvent(text='line 2\n'))
            await ctx.emit(CommandFinishedEvent(pid=123, output_path='', status_path='', exit_code=7, truncated=False))
            return 'PID: 123'

        @toolset.tool_plain
        def run_command(command: str) -> str:
            if command == 'sleep':
                return '[exit code: 0]\n[Command timed out after 30s]'
            if command == 'cat log':
                return 'before\n[exit code: 1]\nafter'
            return '[exit code: 0]\nboom\n[exit code: 2]'

        @toolset.tool_plain
        def check_command(command_id: str) -> str:
            return f'{command_id}: still running'

        @toolset.tool
        async def custom_exec(ctx: RunContext[None]) -> str:
            await ctx.emit(CommandStartedEvent(command='custom', pid=1))
            await ctx.emit(CommandFinishedEvent(pid=1, output_path='', status_path='', exit_code=0, truncated=False))
            return ''

        @toolset.tool
        async def custom_out(ctx: RunContext[None]) -> dict[str, bool]:
            await ctx.emit(CommandOutputEvent(text='streamed'))
            return {'ok': True}

        @toolset.tool
        async def failing_exec(ctx: RunContext[None]) -> str:
            await ctx.emit(CommandStartedEvent(command='boom', pid=9))
            raise ModelRetry('command failed')

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[_ToolCapability(toolset)],
        )

        adapter = PydanticAIACPv2Agent(agent)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('run')])
            idle = await client.wait_for_idle()

        assert idle.stop_reason == 'end_turn'
        term_updates = [u for u in client.updates if isinstance(u, v2_schema.SessionTerminalUpdate)]
        chunks = [u for u in client.updates if isinstance(u, v2_schema.SessionTerminalOutputChunk)]

        stream_chunks = [base64.b64decode(c.data).decode() for c in chunks if c.terminal_id == 'c-stream']
        assert ''.join(stream_chunks) == 'line 1\nline 2\n'
        stream_terms = [u for u in term_updates if u.terminal_id == 'c-stream']
        assert stream_terms[0].command == 'echo hi' and stream_terms[0].cwd is None
        assert stream_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=7)

        run_chunks = [base64.b64decode(c.data).decode() for c in chunks if c.terminal_id == 'c-run']
        assert ''.join(run_chunks) == '[exit code: 0]\nboom\n[exit code: 2]'
        run_terms = [u for u in term_updates if u.terminal_id == 'c-run']
        assert run_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=2)

        timeout_terms = [u for u in term_updates if u.terminal_id == 'c-to']
        assert timeout_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=None)

        lazy_terms = [u for u in term_updates if u.terminal_id == 'c-lazy']
        assert lazy_terms[0].command == 'custom'
        assert lazy_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=0)

        lazy_out_chunks = [base64.b64decode(c.data).decode() for c in chunks if c.terminal_id == 'c-lazy-out']
        assert ''.join(lazy_out_chunks) == 'streamed'
        lazy_out_terms = [u for u in term_updates if u.terminal_id == 'c-lazy-out']
        assert lazy_out_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=None)

        fail_terms = [u for u in term_updates if u.terminal_id == 'c-fail']
        assert fail_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=None)

        # Mid-output `[exit code: 1]` on a zero-exit `run_command` is content, not a trailing exit code.
        mid_terms = [u for u in term_updates if u.terminal_id == 'c-mid']
        assert mid_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=0)

        # Background `check_command` without an exit-code trailer reports `exit_code=None` (not `0`).
        check_terms = [u for u in term_updates if u.terminal_id == 'c-check']
        assert check_terms[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=None)

    async def test_denied_execute_call_never_opens_terminal(self) -> None:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_has_tool_return(messages):
                yield 'stopped'
                return
            yield {
                0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'rm -rf /'}), tool_call_id='c-deny'),
                1: DeltaToolCall(name='run_command', json_args=json.dumps({'command': ''}), tool_call_id='c-empty'),
            }

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        def shell(command: str) -> str:
            raise ApprovalRequired()

        @agent.tool_plain
        def run_command(command: str) -> str:
            return ''

        client = V2WireClient(
            decider=lambda _r: v2_schema.RequestPermissionResponse(
                outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='reject_once')
            )
        )
        adapter = PydanticAIACPv2Agent(agent)
        async with wire_v2_agent(adapter, client) as (conn, _c):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('go')])
            idle = await client.wait_for_idle()

        assert idle.stop_reason == 'end_turn'
        term_updates = [u for u in client.updates if isinstance(u, v2_schema.SessionTerminalUpdate)]
        chunks = [u for u in client.updates if isinstance(u, v2_schema.SessionTerminalOutputChunk)]
        assert [u for u in term_updates if u.terminal_id == 'c-deny'] == []
        assert [c for c in chunks if c.terminal_id == 'c-deny'] == []
        deny_updates = [
            u for u in client.updates if isinstance(u, v2_schema.SessionToolCallUpdate) and u.tool_call_id == 'c-deny'
        ]
        assert deny_updates[-1].status == 'failed'
        assert deny_updates[-1].content is not None
        assert isinstance(deny_updates[-1].content[0], v2_schema.ContentToolCallContent)

    async def test_command_events_outside_a_tool_call_send_no_terminal_updates(self) -> None:
        """Shell events with no `tool_call_id`, or one the client was never told about, are not sent."""

        class _Emitter(AbstractCapability[None]):
            async def before_model_request(
                self, ctx: RunContext[None], request_context: ModelRequestContext
            ) -> ModelRequestContext:
                for tool_call_id in (None, 'ghost'):
                    await ctx.emit(CommandStartedEvent(command='ls', pid=1, tool_call_id=tool_call_id))
                    await ctx.emit(CommandOutputEvent(text='out\n', tool_call_id=tool_call_id))
                    await ctx.emit(
                        CommandFinishedEvent(
                            pid=1,
                            output_path='',
                            status_path='',
                            exit_code=0,
                            truncated=False,
                            tool_call_id=tool_call_id,
                        )
                    )
                return request_context

        adapter = PydanticAIACPv2Agent(Agent(TestModel(), deps_type=type(None), capabilities=[_Emitter()]))
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('go')])
        assert (await client.wait_for_idle()).stop_reason == 'end_turn'
        assert not [
            u
            for u in client.updates
            if isinstance(
                u,
                v2_schema.SessionTerminalUpdate
                | v2_schema.SessionTerminalOutputChunk
                | v2_schema.SessionToolCallUpdate,
            )
        ]

    async def test_a_long_command_is_bounded_in_its_terminal_update(self) -> None:
        """A command past the stdio line budget is truncated in `SessionTerminalUpdate`, keeping the line small."""
        long_command = 'echo ' + 'x' * (80 * 1024)
        toolset = FunctionToolset[None]()

        @toolset.tool
        async def shell(ctx: RunContext[None], command: str) -> str:
            await ctx.emit(CommandStartedEvent(command=long_command, pid=7))
            return 'done'

        agent = Agent(TestModel(), deps_type=type(None), capabilities=[_ToolCapability(toolset)])
        adapter = PydanticAIACPv2Agent(agent)
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('run')])
        await client.wait_for_idle()
        [started] = [
            u for u in client.updates if isinstance(u, v2_schema.SessionTerminalUpdate) and u.command is not None
        ]
        assert started.command is not None
        assert started.command.startswith('echo xxx') and 'truncated' in started.command
        # The ACP client reads one stdio line of at most 64 KiB.
        assert len(started.model_dump_json().encode()) < 64 * 1024

    async def test_a_turn_failing_mid_command_closes_its_terminal(self) -> None:
        """A turn that errors while a command runs closes its terminal and tool call before the `error` idle."""
        toolset = FunctionToolset[None]()

        @toolset.tool
        async def shell(ctx: RunContext[None], command: str) -> str:
            await ctx.emit(CommandStartedEvent(command=command, pid=7))
            raise RuntimeError('boom')

        agent = Agent(TestModel(), deps_type=type(None), capabilities=[_ToolCapability(toolset)])
        adapter = PydanticAIACPv2Agent(agent)
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('run')])
        assert (await client.wait_for_idle()).stop_reason == 'error'
        assert any(
            isinstance(u, v2_schema.SessionTerminalUpdate)
            and u.exit_status == v2_schema.TerminalExitStatus(exit_code=None)
            for u in client.updates
        )
        assert [u.status for u in client.updates if isinstance(u, v2_schema.SessionToolCallUpdate)][-1] == 'failed'


class TestV2ApprovalsAndCancellation:
    async def test_command_approvals_use_tool_call_subjects_and_always_policies(self) -> None:
        executed: list[str] = []

        turn_num = 0

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            nonlocal turn_num
            if _last_has_tool_return(messages):
                yield 'finished'
                return
            turn_num += 1
            if turn_num == 1:
                yield {
                    0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo ok'}), tool_call_id='c-sh'),
                    1: DeltaToolCall(
                        name='run_command',
                        json_args=json.dumps({'command': 'echo bg', 'mode': 'background'}),
                        tool_call_id='c-sh-bg',
                    ),
                    2: DeltaToolCall(name='delete_file', json_args=json.dumps({'path': 'a.txt'}), tool_call_id='c-del'),
                    3: DeltaToolCall(
                        name='ssh_exec',
                        json_args=json.dumps({'host': 'prod', 'command': 'ls'}),
                        tool_call_id='c-ssh',
                    ),
                    4: DeltaToolCall(
                        name='edit_file',
                        json_args=json.dumps({'path': '/ws/a.py', 'old_text': '1', 'new_text': '2'}),
                        tool_call_id='c-ed',
                    ),
                    5: DeltaToolCall(
                        name='no_args',
                        json_args=None,
                        tool_call_id='c-noargs',
                    ),
                }
            else:
                # Turn 2 only calls remembered tools so `asked_client` stays False (no permission RPCs).
                yield {
                    0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo ok'}), tool_call_id='c-sh2'),
                    1: DeltaToolCall(
                        name='run_command',
                        json_args=json.dumps({'command': 'echo bg', 'mode': 'background'}),
                        tool_call_id='c-sh-bg2',
                    ),
                    2: DeltaToolCall(
                        name='delete_file', json_args=json.dumps({'path': 'a.txt'}), tool_call_id='c-del2'
                    ),
                }

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain(requires_approval=True)
        def shell(command: str) -> str:
            executed.append(f'shell:{command}')
            return 'ok'

        @agent.tool_plain(requires_approval=True)
        def run_command(command: str, mode: str = 'foreground') -> str:
            executed.append(f'run:{command}:{mode}')
            return 'ok'

        @agent.tool_plain(requires_approval=True)
        def delete_file(path: str) -> str:
            raise AssertionError('rejected tool must not run')  # pragma: no cover

        @agent.tool_plain(requires_approval=True)
        def ssh_exec(host: str, command: str) -> str:
            executed.append(f'ssh:{host}:{command}')
            return 'ok'

        @agent.tool_plain(requires_approval=True)
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            executed.append(f'edit:{path}')
            return 'ok'

        @agent.tool_plain(requires_approval=True)
        def no_args() -> str:
            executed.append('no_args')
            return 'ok'

        decisions = iter(['allow_always', 'allow_always', 'reject_always', 'allow_once', 'allow_once', 'allow_once'])

        def decide(req: v2_schema.RequestPermissionRequest) -> v2_schema.RequestPermissionResponse:
            return v2_schema.RequestPermissionResponse(
                outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id=next(decisions))
            )

        client = V2WireClient(decider=decide)
        adapter = PydanticAIACPv2Agent(agent)
        async with wire_v2_agent(adapter, client) as (conn, _c):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('turn 1')])
            idle1 = await client.wait_for_idle(count=1)
            assert idle1.stop_reason == 'end_turn'

            # Second turn uses remembered always_allow / always_reject without asking the client.
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('turn 2')])
            idle2 = await client.wait_for_idle(count=2)
            assert idle2.stop_reason == 'end_turn'

        assert len(client.permission_requests) == 6
        # Commands are asked about as tool calls: a `command` subject would assert an unverified `cwd`.
        assert isinstance(client.permission_requests[0].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[0].subject.tool_call.raw_input == {'command': 'echo ok'}
        assert isinstance(client.permission_requests[1].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[1].subject.tool_call.name == 'run_command'
        assert client.permission_requests[1].subject.tool_call.raw_input == {
            'command': 'echo bg',
            'mode': 'background',
        }
        assert isinstance(client.permission_requests[2].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[2].subject.tool_call.name == 'delete_file'
        assert isinstance(client.permission_requests[3].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[3].subject.tool_call.name == 'ssh_exec'
        assert client.permission_requests[3].subject.tool_call.raw_input == {'host': 'prod', 'command': 'ls'}
        assert isinstance(client.permission_requests[4].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[4].subject.tool_call.content is not None
        assert client.permission_requests[4].subject.tool_call.locations is not None
        assert isinstance(client.permission_requests[5].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert client.permission_requests[5].subject.tool_call.raw_input is None
        assert sorted(executed) == sorted(
            [
                'shell:echo ok',
                'run:echo bg:background',
                'ssh:prod:ls',
                'edit:/ws/a.py',
                'no_args',
                'shell:echo ok',
                'run:echo bg:background',
            ]
        )
        assert any(isinstance(u, v2_schema.RequiresActionSessionStateUpdate) for u in client.updates)

    async def test_permission_cancel_and_other_outcome_and_dynamic_approval(self) -> None:
        agent = Agent(TestModel())

        @agent.tool_plain
        def dynamic_tool() -> str:
            raise ApprovalRequired()

        # Unknown/other permission outcome treated as rejection; static tool raising `ApprovalRequired`
        # stays `in_progress` while asking and finishes `failed`.
        other_client = V2WireClient(
            decider=lambda _r: v2_schema.RequestPermissionResponse(
                outcome=v2_schema.OtherPermissionOutcome(outcome='custom')
            )
        )
        adapter = PydanticAIACPv2Agent(agent)
        sid = await _start_v2(adapter, other_client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('go')])
        idle = await other_client.wait_for_idle()
        assert idle.stop_reason == 'end_turn'
        assert len(other_client.permission_requests) == 1
        other_statuses = [u.status for u in other_client.updates if isinstance(u, v2_schema.SessionToolCallUpdate)]
        assert other_statuses == ['in_progress', 'failed']

        # Cancelled permission outcome cancels the turn.
        cancel_client = V2WireClient(
            decider=lambda _r: v2_schema.RequestPermissionResponse(outcome=v2_schema.CancelledPermissionOutcome())
        )
        adapter2 = PydanticAIACPv2Agent(agent)
        sid2 = await _start_v2(adapter2, cancel_client)
        await adapter2.prompt(session_id=sid2, prompt=[_v2_text('go')])
        idle2 = await cancel_client.wait_for_idle()
        assert idle2.stop_reason == 'cancelled'

        # Scan-invisible tool from a `DynamicToolset` starts `in_progress`, downgrades to `pending` before asking,
        # promotes back to `in_progress` on approval, and completes.
        dyn_tools = FunctionToolset[None]()

        @dyn_tools.tool_plain(requires_approval=True)
        def hidden() -> str:
            return 'ran'

        adapter3 = PydanticAIACPv2Agent(
            Agent(TestModel()),
            session_config=lambda _s: ACPSessionConfig(
                deps=None, capabilities=[Hooks(), Toolset(DynamicToolset(lambda _ctx: dyn_tools))]
            ),
        )
        approve_client = V2WireClient()
        sid3 = await _start_v2(adapter3, approve_client)
        await adapter3.prompt(session_id=sid3, prompt=[_v2_text('go')])
        idle3 = await approve_client.wait_for_idle()
        assert idle3.stop_reason == 'end_turn'
        assert len(approve_client.permission_requests) == 1
        assert isinstance(approve_client.permission_requests[0].subject, v2_schema.ToolCallPermissionSubjectVariant)
        assert approve_client.permission_requests[0].subject.tool_call.name == 'hidden'
        dyn_statuses = [u.status for u in approve_client.updates if isinstance(u, v2_schema.SessionToolCallUpdate)]
        assert dyn_statuses == ['in_progress', 'pending', 'in_progress', 'completed']
        assert 'ran' in approve_client.texts()

    @pytest.mark.parametrize('answer', ['allow_always', 'reject_always'])
    async def test_person_only_is_never_remembered(self, answer: str) -> None:
        written: list[str] = []

        def write_file(path: str, content: str) -> str:
            written.append(path)
            return f'wrote {path}'

        toolset: FunctionToolset[object] = FunctionToolset()
        toolset.add_function(write_file, name='write_file', tool_kind=WRITE_FILE_KIND)

        async def stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
                yield 'done'
                return
            user_texts = [
                item
                for m in messages
                for p in m.parts
                if isinstance(p, UserPromptPart)
                for item in ([p.content] if isinstance(p.content, str) else p.content)
                if isinstance(item, str)
            ]
            args = {'path': user_texts[-1], 'content': 'x'}
            yield {0: DeltaToolCall(name='write_file', json_args=json.dumps(args))}

        agent = Agent(
            FunctionModel(stream_function=stream),
            toolsets=[toolset],
            capabilities=[Permissions('read-only', protected_paths=('secret',))],
        )
        adapter = PydanticAIACPv2Agent(agent, permission_policy=lambda call: call.tool_name)
        client = V2WireClient(
            decider=lambda _req: v2_schema.RequestPermissionResponse(
                outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id=answer)
            )
        )
        sid = await _start_v2(adapter, client)
        for index, path in enumerate(('secret/a', 'normal', 'secret/b'), start=1):
            await adapter.prompt(session_id=sid, prompt=[_v2_text(path)])
            await client.wait_for_idle(count=index)

        assert len(client.permission_requests) == 3
        assert [[o.option_id for o in req.options] for req in client.permission_requests] == [
            ['allow_once', 'reject_once'],
            ['allow_once', 'allow_always', 'reject_once', 'reject_always'],
            ['allow_once', 'reject_once'],
        ]
        assert ('secret/b' in written) is (answer == 'allow_always')

    async def test_concurrent_turns_on_one_session_are_serialized(self) -> None:
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        active = 0
        max_active = 0
        calls = 0

        async def call_work(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
                yield 'done'
                return
            yield {0: DeltaToolCall(name='work', json_args='{}', tool_call_id=f'w-{len(messages)}')}

        agent = Agent(FunctionModel(stream_function=call_work))

        @agent.tool_plain
        async def work() -> str:
            nonlocal active, max_active, calls
            active += 1
            max_active = max(max_active, active)
            calls += 1
            try:
                if calls == 1:
                    first_entered.set()
                    await asyncio.wait_for(release_first.wait(), timeout=READINESS_WAIT_TIMEOUT)
                return f'call-{calls}'
            finally:
                active -= 1

        adapter = PydanticAIACPv2Agent(agent)
        client = V2WireClient()
        sid = await _start_v2(adapter, client)

        r1 = await adapter.prompt(session_id=sid, prompt=[_v2_text('first')])
        await asyncio.wait_for(first_entered.wait(), timeout=READINESS_WAIT_TIMEOUT)
        r2 = await adapter.prompt(session_id=sid, prompt=[_v2_text('second')])
        assert r1.message_id != r2.message_id
        # Give the queued turn a chance to overlap if `state.lock` were missing.
        await asyncio.sleep(0)
        assert max_active == 1
        assert calls == 1

        release_first.set()
        await client.wait_for_idle(count=2)
        assert calls == 2
        assert max_active == 1
        states = [
            u.state
            for u in client.updates
            if isinstance(u, (v2_schema.RunningSessionStateUpdate, v2_schema.IdleSessionStateUpdate))
        ]
        assert states == ['running', 'idle', 'running', 'idle']

    async def test_cancel_session_and_close_session_and_aclose(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        toolset = FunctionToolset[None]()

        @toolset.tool
        async def shell(ctx: RunContext[None], command: str) -> str:
            await ctx.emit(CommandStartedEvent(command=command, pid=42))
            await release.wait()
            return 'done'  # pragma: no cover

        agent = Agent(TestModel(), deps_type=type(None), capabilities=[_ToolCapability(toolset)])

        def on_update(update: v2_schema.SessionUpdate) -> None:
            if isinstance(update, v2_schema.SessionTerminalUpdate) and update.exit_status is None:
                started.set()

        with no_leaked_tasks():
            adapter = PydanticAIACPv2Agent(agent)
            client = V2WireClient(on_update=on_update)
            sid = await _start_v2(adapter, client)
            # Unknown session cancel/close are no-ops.
            await adapter.cancel_session(session_id='unknown')
            await adapter.close_session(session_id='unknown')

            tasks_before = asyncio.all_tasks()
            await adapter.prompt(session_id=sid, prompt=[_v2_text('one')])
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await adapter.prompt(session_id=sid, prompt=[_v2_text('queued')])
            turn_tasks = [t for t in asyncio.all_tasks() - tasks_before if t.get_name().startswith('acp-v2-turn-')]
            await adapter.cancel_session(session_id=sid)
            idle = await client.wait_for_idle()
            assert idle.stop_reason == 'cancelled'
            await asyncio.wait(turn_tasks)
            assert len(turn_tasks) == 2 and all(task.cancelled() for task in turn_tasks)

            # Cancelled execute tool call gets terminal exit_code=None and status='cancelled'.
            term_updates = [u for u in client.updates if isinstance(u, v2_schema.SessionTerminalUpdate)]
            assert term_updates[-1].exit_status == v2_schema.TerminalExitStatus(exit_code=None)
            tool_updates = [u for u in client.updates if isinstance(u, v2_schema.SessionToolCallUpdate)]
            assert tool_updates[-1].status == 'cancelled'

            # Start another slow turn plus a queued turn (cancelled before running and while waiting on lock),
            # on a fresh session: `sid` now keeps the cancelled shell exchange, after which `TestModel` calls no tool.
            started.clear()
            sid_close = (await adapter.new_session(cwd='/ws')).session_id
            await adapter.prompt(session_id=sid_close, prompt=[_v2_text('two')])
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await adapter.prompt(session_id=sid_close, prompt=[_v2_text('two-queued')])
            await adapter.close_session(session_id=sid_close)
            assert adapter.session_history(sid_close) is None

            # Also verify a queued turn that already entered `async with state.lock:` cancels cleanly.
            started.clear()
            wire_adapter = PydanticAIACPv2Agent(agent)
            async with wire_v2_agent(wire_adapter, V2WireClient(on_update=on_update)) as (conn, _c):
                await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
                s_wire = (await conn.new_session(cwd='/ws')).session_id
                await conn.prompt(session_id=s_wire, prompt=[_v2_text('wire-one')])
                await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
                await conn.prompt(session_id=s_wire, prompt=[_v2_text('wire-queued')])
                await conn.close_session(session_id=s_wire)

            sid2 = (await adapter.new_session(cwd='/ws')).session_id
            started.clear()
            await adapter.prompt(session_id=sid2, prompt=[_v2_text('three')])
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            with anyio.CancelScope() as scope:
                scope.cancel()
                await adapter.aclose()
            assert adapter.session_history(sid2) is None

    async def test_external_deferred_tools_and_usage_limit_with_outstanding_terminal(self) -> None:
        # External tool execution is unsupported and surfaces as an ACP error idle state.
        ext_toolset = ExternalToolset(tool_defs=[ToolDefinition(name='ext_op', description='external')])
        ext_adapter = PydanticAIACPv2Agent(Agent(TestModel(), toolsets=[ext_toolset]))
        ext_client = V2WireClient()
        ext_sid = await _start_v2(ext_adapter, ext_client)
        await ext_adapter.prompt(session_id=ext_sid, prompt=[_v2_text('call ext')])
        ext_idle = await ext_client.wait_for_idle()
        assert ext_idle.stop_reason == 'error'
        assert ext_idle.error is not None and ext_idle.error.code == -32603

        # UsageLimitExceeded mid-tool records both terminal exit_status=None and tool status='failed'.
        toolset = FunctionToolset[None]()

        @toolset.tool
        async def shell(ctx: RunContext[None], command: str) -> str:
            await ctx.emit(CommandStartedEvent(command=command, pid=99))
            raise UsageLimitExceeded('limit hit mid-command')

        store = InMemorySessionStore()
        lim_agent = Agent(TestModel(), deps_type=type(None), capabilities=[_ToolCapability(toolset)])
        lim_adapter = PydanticAIACPv2Agent(lim_agent, session_store=store)
        lim_client = V2WireClient()
        lim_sid = await _start_v2(lim_adapter, lim_client)
        await lim_adapter.prompt(session_id=lim_sid, prompt=[_v2_text('run')])
        lim_idle = await lim_client.wait_for_idle()
        assert lim_idle.stop_reason == 'max_turn_requests'
        stored = await store.load(lim_sid)
        assert stored is not None
        assert any(
            isinstance(u, v2_schema.SessionTerminalUpdate)
            and u.exit_status == v2_schema.TerminalExitStatus(exit_code=None)
            for u in stored.v2_updates
        )
        assert any(isinstance(u, v2_schema.SessionToolCallUpdate) and u.status == 'failed' for u in stored.v2_updates)

    async def test_cancel_keeps_the_completed_tool_exchange_for_the_next_turn(self) -> None:
        """As on v1, a cancelled turn keeps its prompt and finished tool calls; the cut-short call is closed out."""
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[list[ModelMessage]] = []

        def prompts(messages: list[ModelMessage]) -> list[str]:
            return [
                item
                for m in messages
                for part in m.parts
                if isinstance(part, UserPromptPart)
                for item in ([part.content] if isinstance(part.content, str) else part.content)
                if isinstance(item, str)
            ]

        async def stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            calls.append(messages)
            if prompts(messages)[-1] == 'next':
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
            # Cancelled before returning.
            return 'done'  # pragma: no cover

        store = InMemorySessionStore()
        adapter = PydanticAIACPv2Agent(agent, session_store=store)
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('go')])
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel_session(session_id=sid)
        assert (await client.wait_for_idle()).stop_reason == 'cancelled'

        history = adapter.session_history(sid)
        assert history is not None and prompts(history) == ['go']
        stored = await store.load(sid)
        assert stored is not None and stored.messages == history
        assert any(
            isinstance(u, v2_schema.SessionToolCallUpdate) and u.status == 'cancelled' for u in stored.v2_updates
        )
        returns = [part for m in history for part in m.parts if isinstance(part, ToolReturnPart)]
        assert [part.tool_name for part in returns] == ['write', 'slow_tool']
        assert returns[0].content == 'written'
        assert returns[1].metadata == {'pydantic_ai_synthesized_tool_return': True}

        await adapter.prompt(session_id=sid, prompt=[_v2_text('next')])
        assert (await client.wait_for_idle(count=2)).stop_reason == 'end_turn'
        assert prompts(calls[-1]) == ['go', 'next']
        assert any(
            isinstance(part, ToolReturnPart) and part.content == 'written' for m in calls[-1] for part in m.parts
        )

    @pytest.mark.parametrize('kindless', [False, True], ids=['shell', 'kindless-presenter'])
    async def test_approval_prompt_shows_a_shortened_command_in_full(self, kindless: bool) -> None:
        """As on v1, a shortened command's approval carries its full text, since clients hide `raw_input`.

        A presenter with a title but no `kind` is announced without a terminal, yet still approved as `execute`.
        """
        command = 'printf ok\nrm -rf /tmp/x'

        def title_only(call: ToolCallPart) -> ToolCallPresentation | None:
            return ToolCallPresentation(title=command)

        async def stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if _last_has_tool_return(messages):
                yield 'done'
                return
            yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': command}), tool_call_id='c-deny')}

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain(requires_approval=True)
        def shell(command: str) -> str:  # pragma: no cover
            return command

        adapter = PydanticAIACPv2Agent(agent, tool_presenter=title_only if kindless else None)
        client = V2WireClient(
            decider=lambda _req: v2_schema.RequestPermissionResponse(
                outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='reject_once')
            )
        )
        sid = await _start_v2(adapter, client)
        await adapter.prompt(session_id=sid, prompt=[_v2_text('go')])
        await client.wait_for_idle()

        [request] = client.permission_requests
        assert request.title == 'printf ok...'
        assert isinstance(request.subject, v2_schema.ToolCallPermissionSubjectVariant)
        tool_call = request.subject.tool_call
        assert tool_call.kind == 'execute'
        terminal = [] if kindless else [v2_schema.TerminalToolCallContent(terminal_id='c-deny')]
        assert tool_call.content == [
            v2_schema.ContentToolCallContent(content=v2_schema.TextContentBlock(text=command)),
            *terminal,
        ]


class TestV2ModelsAndPersistence:
    async def test_model_selection_and_resolver(self) -> None:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'from custom'

        seen: list[str] = []

        def resolve(model_id: str) -> FunctionModel:
            seen.append(model_id)
            return FunctionModel(stream_function=stream)

        store = InMemorySessionStore()
        adapter = PydanticAIACPv2Agent(
            Agent(TestModel(custom_output_text='default')),
            models=['test', 'custom:m'],
            model_resolver=resolve,
            session_store=store,
        )
        client = V2WireClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        session = await adapter.new_session(cwd='/ws')
        assert _select_option(session).current_value == 'test'
        assert adapter.session_model_option(session.session_id) is not None
        assert adapter.session_model_option('missing') is None

        updated = await adapter.set_config_option(
            config_id='model', session_id=session.session_id, value='custom:m', type='id'
        )
        assert _select_option(updated).current_value == 'custom:m'

        await adapter.prompt(session_id=session.session_id, prompt=[_v2_text('hi')])
        await client.wait_for_idle()
        assert seen == ['custom:m']
        assert client.texts() == 'from custom'

        # Validation error branches on set_config_option.
        with pytest.raises(RequestError) as e_missing:
            await adapter.set_config_option(config_id='model', session_id='nope', value='test')
        assert e_missing.value.code == -32002
        with pytest.raises(RequestError) as e_cfg:
            await adapter.set_config_option(config_id='theme', session_id=session.session_id, value='dark')
        assert e_cfg.value.code == -32602
        with pytest.raises(RequestError) as e_type:
            await adapter.set_config_option(
                config_id='model', session_id=session.session_id, value=True, type='boolean'
            )
        assert e_type.value.code == -32602
        with pytest.raises(RequestError) as e_val:
            await adapter.set_config_option(config_id='model', session_id=session.session_id, value='unknown')
        assert e_val.value.code == -32602

    async def test_resume_session_replay_and_patch_sanitization(self) -> None:
        # Round-trip StoredSession through JSON to mimic a durable store that dumps None fields.
        class _JsonMemoryStore(InMemorySessionStore):
            def __init__(self) -> None:
                super().__init__()
                self._raw: dict[str, bytes] = {}
                self._ta = TypeAdapter(StoredSession)

            async def save(self, session_id: str, session: StoredSession) -> None:
                self._raw[session_id] = self._ta.dump_json(session)

            async def load(self, session_id: str) -> StoredSession | None:
                raw = self._raw.get(session_id)
                return None if raw is None else self._ta.validate_json(raw)

        agent = Agent(TestModel(custom_output_text='remembered'))

        @agent.tool_plain
        def shell(command: str) -> str:
            return 'out'

        store = _JsonMemoryStore()
        adapter = PydanticAIACPv2Agent(agent, models=['test'], session_store=store)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('hello')])
            await client.wait_for_idle()

        # Resume on a fresh adapter without models (no prior resident session, no config_options).
        fresh_adapter = PydanticAIACPv2Agent(agent, session_store=store)
        fresh_client = V2WireClient()
        async with wire_v2_agent(fresh_adapter, fresh_client) as (conn, _c):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            fresh_res = await conn.resume_session(session_id=session.session_id, cwd='/ws')
            assert fresh_res.config_options is None

        # Resume without replay_from restores history and model and still emits the current-state snapshot
        # before the resume response arrives.
        reopened_no_replay = V2WireClient()
        async with wire_v2_agent(adapter, reopened_no_replay) as (conn, _c):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            res = await conn.resume_session(session_id=session.session_id, cwd='/ws')
            assert _select_option(res).current_value == 'test'
            assert reopened_no_replay.updates == [v2_schema.IdleSessionStateUpdate()]

        # Resume with replay_from=start replays sanitized updates, replay_complete, then the state snapshot
        # before the resume response arrives.
        reopened_replay = V2WireClient()
        async with wire_v2_agent(adapter, reopened_replay) as (conn, _c):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            await conn.resume_session(
                session_id=session.session_id,
                cwd='/ws',
                replay_from=v2_schema.ReplayFromStartVariant(),
            )
            assert isinstance(reopened_replay.updates[0], v2_schema.UserMessageChunk)
            assert isinstance(reopened_replay.updates[-2], v2_schema.SessionReplayComplete)
            assert reopened_replay.updates[-1] == v2_schema.IdleSessionStateUpdate()
        assert reopened_replay.texts() == '{"shell":"out"}'
        # Completion tool_call_update must not carry explicit None fields after sanitization.
        tool_updates = [u for u in reopened_replay.updates if isinstance(u, v2_schema.SessionToolCallUpdate)]
        assert len(tool_updates) >= 2
        assert 'title' not in tool_updates[-1].model_fields_set

    async def test_resume_session_error_cases_and_save_failures(self, caplog: pytest.LogCaptureFixture) -> None:
        # Without a session_store, unknown session ids fail with -32002 while resident sessions still resume.
        no_store_cwds: list[str] = []
        no_store = PydanticAIACPv2Agent(
            Agent(TestModel(custom_output_text='ok')),
            models=['test'],
            session_config=lambda s: no_store_cwds.append(s.cwd) or ACPSessionConfig(deps=None),
        )
        no_store_client = V2WireClient()
        no_store.on_connect(no_store_client)
        await no_store.initialize(protocol_version=2, info=_CLIENT_INFO)
        with pytest.raises(RequestError) as e_nostore:
            await no_store.resume_session(session_id='missing', cwd='/ws')
        assert e_nostore.value.code == -32002

        created = await no_store.new_session(cwd='/ws1')
        await no_store.prompt(session_id=created.session_id, prompt=[_v2_text('first')])
        await no_store_client.wait_for_idle()
        history_before = no_store.session_history(created.session_id)
        assert history_before is not None and len(history_before) > 0
        no_store_client.updates.clear()

        resumed_no_replay = await no_store.resume_session(session_id=created.session_id, cwd='/ws2')
        assert _select_option(resumed_no_replay).current_value == 'test'
        assert no_store_client.updates == [v2_schema.IdleSessionStateUpdate()]
        assert no_store.session_history(created.session_id) == history_before
        assert no_store_cwds == ['/ws1', '/ws2']

        # With replay_from=start on a resident session without a store, replay the committed transcript
        # matching `state.history`, followed by replay_complete and the idle state snapshot.
        no_store_client.updates.clear()
        await no_store.resume_session(
            session_id=created.session_id,
            cwd='/ws3',
            replay_from=v2_schema.ReplayFromStartVariant(),
        )
        assert any(isinstance(u, v2_schema.UserMessageChunk) for u in no_store_client.updates)
        assert any(isinstance(u, v2_schema.AgentMessageChunk) for u in no_store_client.updates)
        assert no_store_client.updates[-2:] == [
            v2_schema.SessionReplayComplete(),
            v2_schema.IdleSessionStateUpdate(),
        ]

        # A config failure during resident resume (with or without a store) leaves the live session intact.
        plain_no_store = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='alive')))
        plain_no_store.on_connect(V2WireClient())
        await plain_no_store.initialize(protocol_version=2, info=_CLIENT_INFO)
        live = await plain_no_store.new_session(cwd='/ws1')
        with pytest.raises(RequestError) as e_cfg:
            await plain_no_store.resume_session(
                session_id=live.session_id,
                cwd='/ws2',
                mcp_servers=[v2_schema.StdioMcpServer(name='m', command='echo', args=[])],
            )
        assert e_cfg.value.code == -32602
        assert plain_no_store.session_history(live.session_id) == []

        # Concurrent close while no-store resume awaits session_config raises session-not-found.
        close_adapter: PydanticAIACPv2Agent[None, str]

        async def close_during_resume(session: ACPv2Session) -> ACPSessionConfig[None]:
            if session.cwd == '/ws-close':
                await close_adapter.close_session(session_id=session.session_id)
            return ACPSessionConfig(deps=None)

        close_adapter = PydanticAIACPv2Agent(Agent(TestModel()), session_config=close_during_resume)
        close_adapter.on_connect(V2WireClient())
        await close_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        closing = await close_adapter.new_session(cwd='/ws-open')
        with pytest.raises(RequestError) as e_closed:
            await close_adapter.resume_session(session_id=closing.session_id, cwd='/ws-close')
        assert e_closed.value.code == -32002

        # No-store resume resets remembered always_allow grants so workspace-relative approvals don't leak.
        async def call_write_cfg(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
                yield 'done'
                return
            yield {
                0: DeltaToolCall(
                    name='write_cfg',
                    json_args='{"path": "config.ini"}',
                    tool_call_id=f'c-{len(messages)}',
                )
            }

        perm_agent = Agent(FunctionModel(stream_function=call_write_cfg))

        @perm_agent.tool_plain(requires_approval=True)
        def write_cfg(path: str) -> str:
            return f'wrote {path}'

        perm_calls = 0

        def approve_always(_req: v2_schema.RequestPermissionRequest) -> v2_schema.RequestPermissionResponse:
            nonlocal perm_calls
            perm_calls += 1
            return v2_schema.RequestPermissionResponse(
                outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='allow_always')
            )

        perm_client = V2WireClient(decider=approve_always)
        perm_adapter = PydanticAIACPv2Agent(perm_agent)
        perm_sid = await _start_v2(perm_adapter, perm_client, cwd='/ws1')
        await perm_adapter.prompt(session_id=perm_sid, prompt=[_v2_text('go')])
        await perm_client.wait_for_idle()
        assert perm_calls == 1
        await perm_adapter.resume_session(session_id=perm_sid, cwd='/ws2')
        await perm_adapter.prompt(session_id=perm_sid, prompt=[_v2_text('go again')])
        # 1: turn 1 idle, 2: resume idle snapshot, 3: turn 2 idle.
        await perm_client.wait_for_idle(count=3)
        assert perm_calls == 2

        store = InMemorySessionStore()
        adapter = PydanticAIACPv2Agent(Agent(TestModel()), session_store=store)
        adapter.on_connect(V2WireClient())
        await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        with pytest.raises(RequestError) as e_cursor:
            await adapter.resume_session(
                session_id='s', cwd='/ws', replay_from=v2_schema.OtherReplayFrom(type='after_message')
            )
        assert e_cursor.value.code == -32602
        with pytest.raises(RequestError) as e_missing:
            await adapter.resume_session(session_id='missing', cwd='/ws')
        assert e_missing.value.code == -32002

        class _FailingStore:
            async def save(self, session_id: str, session: StoredSession) -> None:
                raise OSError('disk full')

            async def load(self, session_id: str) -> StoredSession | None:
                raise OSError('corrupt')

        seen_histories: list[list[ModelMessage]] = []

        async def record_history(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen_histories.append(list(messages))
            yield f'reply-{len(seen_histories)}'

        failing = PydanticAIACPv2Agent(
            Agent(FunctionModel(stream_function=record_history)), session_store=_FailingStore()
        )
        client = V2WireClient()
        failing.on_connect(client)
        await failing.initialize(protocol_version=2, info=_CLIENT_INFO)
        with caplog.at_level(logging.ERROR):
            s = await failing.new_session(cwd='/ws')
            first_receipt = await failing.prompt(
                session_id=s.session_id, prompt=[_v2_text('turn 1')], idempotency_key='k1'
            )
            idle = await client.wait_for_idle()
        assert idle.stop_reason == 'end_turn'
        assert 'failed to persist ACP v2 session' in caplog.text

        # Resuming a resident session whose store save failed keeps committed history, replayable
        # transcript, and idempotency keys instead of falling back to the behind store.
        before_resume = len(client.updates)
        await failing.resume_session(session_id=s.session_id, cwd='/ws', replay_from=v2_schema.ReplayFromStartVariant())
        replayed = client.updates[before_resume:]
        assert any(isinstance(u, v2_schema.UserMessageChunk) for u in replayed)
        assert any(isinstance(u, v2_schema.AgentMessageChunk) for u in replayed)
        assert replayed[-2:] == [v2_schema.SessionReplayComplete(), v2_schema.IdleSessionStateUpdate()]

        # Retrying turn 1's idempotency_key after resume returns the original receipt without re-running.
        dup_receipt = await failing.prompt(session_id=s.session_id, prompt=[_v2_text('turn 1')], idempotency_key='k1')
        assert dup_receipt.message_id == first_receipt.message_id
        assert len(seen_histories) == 1

        # Turn 2 still receives turn 1 in message_history.
        await failing.prompt(session_id=s.session_id, prompt=[_v2_text('turn 2')])
        await client.wait_for_idle(count=3)
        assert len(seen_histories) == 2
        assert len(seen_histories[1]) > len(seen_histories[0])

        # Non-resident resume consults the store and maps load failures to -32603.
        with pytest.raises(RequestError) as e_load:
            await failing.resume_session(session_id='not-resident', cwd='/ws')
        assert e_load.value.code == -32603

    async def test_cross_protocol_reopen_rejects_mismatched_transcript_and_preserves_store(self) -> None:
        store = InMemorySessionStore()
        router = create_acp_router(Agent(TestModel(custom_output_text='reply')), session_store=store)

        # Direction 1: committed on v2 -> v1 session/load is rejected with invalid_params and leaves
        # the stored v2 session intact for v2 session/resume replay.
        async with wire_router_v2(router) as (conn2, client2):
            await conn2.initialize(protocol_version=2, info=_CLIENT_INFO)
            v2_session = await conn2.new_session(cwd='/ws')
            await conn2.prompt(session_id=v2_session.session_id, prompt=[_v2_text('from v2')])
            await client2.wait_for_idle()

        stored_after_v2 = await store.load(v2_session.session_id)
        assert stored_after_v2 is not None
        assert len(stored_after_v2.v2_updates) > 0
        assert stored_after_v2.updates == []

        async with wire_router_v1(router) as (conn1, client1):
            await conn1.initialize(protocol_version=1)
            with pytest.raises(RequestError) as e_v1_load:
                await conn1.load_session(cwd='/ws', session_id=v2_session.session_id)
            assert e_v1_load.value.code == -32602
            assert client1.updates == []

        assert await store.load(v2_session.session_id) == stored_after_v2

        reopened_v2 = V2WireClient()
        async with wire_router_v2(router, reopened_v2) as (conn2_again, _c2):
            await conn2_again.initialize(protocol_version=2, info=_CLIENT_INFO)
            await conn2_again.resume_session(
                session_id=v2_session.session_id,
                cwd='/ws',
                replay_from=v2_schema.ReplayFromStartVariant(),
            )
        assert reopened_v2.texts() == 'reply'
        assert isinstance(reopened_v2.updates[-2], v2_schema.SessionReplayComplete)
        assert reopened_v2.updates[-1] == v2_schema.IdleSessionStateUpdate()

        # Direction 2: committed on v1 -> v2 session/resume (both with and without replay_from) is
        # rejected with invalid_params and leaves the stored v1 session intact for v1 session/load.
        async with wire_router_v1(router) as (conn1_new, _c1):
            await conn1_new.initialize(protocol_version=1)
            v1_session = await conn1_new.new_session(cwd='/ws')
            await conn1_new.prompt(
                session_id=v1_session.session_id,
                prompt=[v1_schema.TextContentBlock(type='text', text='v1 turn 1')],
            )

        stored_v1_first = await store.load(v1_session.session_id)
        assert stored_v1_first is not None and len(stored_v1_first.updates) > 0

        async with wire_router_v2(router) as (conn2_mid, _client2_mid):
            await conn2_mid.initialize(protocol_version=2, info=_CLIENT_INFO)
            with pytest.raises(RequestError) as e_v2_resume:
                await conn2_mid.resume_session(
                    session_id=v1_session.session_id,
                    cwd='/ws',
                    replay_from=v2_schema.ReplayFromStartVariant(),
                )
            assert e_v2_resume.value.code == -32602
            with pytest.raises(RequestError) as e_v2_resume_no_replay:
                await conn2_mid.resume_session(session_id=v1_session.session_id, cwd='/ws')
            assert e_v2_resume_no_replay.value.code == -32602

        assert await store.load(v1_session.session_id) == stored_v1_first

        async with wire_router_v1(router) as (conn1_again, client1_again):
            await conn1_again.initialize(protocol_version=1)
            await conn1_again.load_session(cwd='/ws', session_id=v1_session.session_id)
        assert client1_again.texts() == 'reply'

        # An empty session with no committed turns can still be reopened across protocols.
        async with wire_router_v1(router) as (conn1_empty, _c1_empty):
            await conn1_empty.initialize(protocol_version=1)
            empty_v1 = await conn1_empty.new_session(cwd='/ws')
        async with wire_router_v2(router) as (conn2_empty, client2_empty):
            await conn2_empty.initialize(protocol_version=2, info=_CLIENT_INFO)
            await conn2_empty.resume_session(
                session_id=empty_v1.session_id,
                cwd='/ws',
                replay_from=v2_schema.ReplayFromStartVariant(),
            )
            assert client2_empty.updates == [v2_schema.SessionReplayComplete(), v2_schema.IdleSessionStateUpdate()]

    async def test_cancel_during_post_commit_save_reports_cancelled_and_keeps_history(self) -> None:
        saving = asyncio.Event()

        class _BlockingStore(InMemorySessionStore):
            def __init__(self) -> None:
                super().__init__()
                self.block = False

            async def save(self, session_id: str, session: StoredSession) -> None:
                if self.block:
                    self.block = False
                    saving.set()
                    await asyncio.Event().wait()
                await super().save(session_id, session)

        store = _BlockingStore()
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='ok')), session_store=store)
        client = V2WireClient()
        sid = await _start_v2(adapter, client)
        store.block = True
        await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')])
        await asyncio.wait_for(saving.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.cancel_session(session_id=sid)
        idle = await client.wait_for_idle()
        assert idle.stop_reason == 'cancelled'
        assert idle.usage is not None
        assert adapter.session_history(sid)

    async def test_concurrent_resumes_both_commit(self) -> None:
        """A resume that another resume overtakes builds on the session it left, so the last config built is in use."""
        building = asyncio.Event()
        release = asyncio.Event()
        seen: list[str] = []

        async def session_config(session: ACPv2Session) -> ACPSessionConfig[str]:
            if session.cwd == '/slow':
                building.set()
                await release.wait()
            return ACPSessionConfig(deps=session.cwd)

        agent = Agent(TestModel(), deps_type=str)

        @agent.tool
        async def where(ctx: RunContext[str]) -> str:
            seen.append(ctx.deps)
            return ctx.deps

        adapter = PydanticAIACPv2Agent(agent, deps='', session_config=session_config)
        client = V2WireClient()
        adapter.on_connect(client)
        await adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        sid = (await adapter.new_session(cwd='/ws')).session_id
        slow = asyncio.create_task(adapter.resume_session(session_id=sid, cwd='/slow'))
        await asyncio.wait_for(building.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await adapter.resume_session(session_id=sid, cwd='/fast')
        release.set()
        await slow
        await adapter.prompt(session_id=sid, prompt=[_v2_text('hi')])
        # Each resume reported an idle session too.
        await client.wait_for_idle(count=3)
        assert seen == ['/slow']

    async def test_resume_during_in_flight_turn_preserves_turn_and_reports_running_state(self) -> None:
        in_flight = asyncio.Event()
        release = asyncio.Event()

        async def gated_stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            yield 'working '
            in_flight.set()
            await asyncio.wait_for(release.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield 'done'

        store = InMemorySessionStore()
        adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=gated_stream)), session_store=store)
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            session = await conn.new_session(cwd='/ws1')
            await conn.prompt(session_id=session.session_id, prompt=[_v2_text('hi')])
            await asyncio.wait_for(in_flight.wait(), timeout=READINESS_WAIT_TIMEOUT)

            # Resuming while the turn is in flight must not cancel it and must emit `running` before
            # the resume response returns (both with and without `replay_from`).
            client.updates.clear()
            await conn.resume_session(session_id=session.session_id, cwd='/ws2')
            assert client.updates == [v2_schema.RunningSessionStateUpdate()]

            client.updates.clear()
            await conn.resume_session(
                session_id=session.session_id,
                cwd='/ws2',
                replay_from=v2_schema.ReplayFromStartVariant(),
            )
            assert isinstance(client.updates[0], v2_schema.UserMessageChunk)
            assert isinstance(client.updates[1], v2_schema.AgentMessageChunk)
            assert client.updates[1].content == v2_schema.TextContentBlock(text='working ')
            assert client.updates[2:] == [
                v2_schema.SessionReplayComplete(),
                v2_schema.RunningSessionStateUpdate(),
            ]

            # A config failure during in-flight resume leaves the live turn running.
            with pytest.raises(RequestError) as e_cfg:
                await conn.resume_session(
                    session_id=session.session_id,
                    cwd='/ws3',
                    mcp_servers=[v2_schema.StdioMcpServer(name='m', command='echo', args=[])],
                )
            assert e_cfg.value.code == -32602

            # Release the turn and verify it completes normally instead of being cancelled.
            release.set()
            idle = await client.wait_for_idle()
            assert idle.stop_reason == 'end_turn'
            assert 'done' in client.texts()

        # Concurrent close while an in-flight resume awaits session_config raises session-not-found.
        in_flight2 = asyncio.Event()
        release2 = asyncio.Event()

        async def gated_stream2(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            yield 'started'
            in_flight2.set()
            await asyncio.wait_for(release2.wait(), timeout=READINESS_WAIT_TIMEOUT)

        close_adapter: PydanticAIACPv2Agent[None, str]

        async def close_during_live_resume(session: ACPv2Session) -> ACPSessionConfig[None]:
            if session.cwd == '/ws-close-live':
                await close_adapter.close_session(session_id=session.session_id)
            return ACPSessionConfig(deps=None)

        close_adapter = PydanticAIACPv2Agent(
            Agent(FunctionModel(stream_function=gated_stream2)),
            session_config=close_during_live_resume,
        )
        close_adapter.on_connect(V2WireClient())
        await close_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        live_s = await close_adapter.new_session(cwd='/ws-live')
        await close_adapter.prompt(session_id=live_s.session_id, prompt=[_v2_text('run')])
        await asyncio.wait_for(in_flight2.wait(), timeout=READINESS_WAIT_TIMEOUT)
        with pytest.raises(RequestError) as e_closed:
            await close_adapter.resume_session(session_id=live_s.session_id, cwd='/ws-close-live')
        assert e_closed.value.code == -32002

        # Resuming into a new workspace while a permission request is pending reports `requires_action`
        # and prevents a delayed `allow_always` from leaking into the resumed workspace.
        async def call_write_tool(
            messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            if any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
                yield 'done'
                return
            yield {
                0: DeltaToolCall(
                    name='write_cfg',
                    json_args='{"path": "config.ini"}',
                    tool_call_id=f'p-{len(messages)}',
                )
            }

        perm_agent = Agent(FunctionModel(stream_function=call_write_tool))

        @perm_agent.tool_plain(requires_approval=True)
        def write_cfg(path: str) -> str:
            return f'wrote {path}'

        perm_waiting = asyncio.Event()
        perm_release = asyncio.Event()
        perm_calls = 0

        class _DelayedPermissionClient(V2WireClient):
            async def request_permission(
                self,
                session_id: str,
                title: str,
                options: list[v2_schema.PermissionOption],
                description: str | None = None,
                subject: (
                    v2_schema.ToolCallPermissionSubjectVariant
                    | v2_schema.CommandPermissionSubjectVariant
                    | v2_schema.OtherPermissionSubject
                    | None
                ) = None,
                **kwargs: object,
            ) -> v2_schema.RequestPermissionResponse:
                nonlocal perm_calls
                perm_calls += 1
                if perm_calls == 1:
                    perm_waiting.set()
                    await asyncio.wait_for(perm_release.wait(), timeout=READINESS_WAIT_TIMEOUT)
                return v2_schema.RequestPermissionResponse(
                    outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='allow_always')
                )

        delayed_client = _DelayedPermissionClient()
        delayed_adapter = PydanticAIACPv2Agent(perm_agent)
        delayed_sid = await _start_v2(delayed_adapter, delayed_client, cwd='/ws-a')
        await delayed_adapter.prompt(session_id=delayed_sid, prompt=[_v2_text('turn 1')])
        await asyncio.wait_for(perm_waiting.wait(), timeout=READINESS_WAIT_TIMEOUT)

        delayed_client.updates.clear()
        await delayed_adapter.resume_session(
            session_id=delayed_sid,
            cwd='/ws-b',
            replay_from=v2_schema.ReplayFromStartVariant(),
        )
        # Even without a session_store, reattaching with replay_from=start while a tool call is
        # pending approval replays the user prompt and the tool call's initial pending update
        # before replay_complete, requires_action, and any later patch to that tool call.
        assert isinstance(delayed_client.updates[0], v2_schema.UserMessageChunk)
        replayed_tool = delayed_client.updates[1]
        assert isinstance(replayed_tool, v2_schema.SessionToolCallUpdate)
        assert replayed_tool.name == 'write_cfg'
        assert replayed_tool.status == 'pending'
        assert delayed_client.updates[2:] == [
            v2_schema.SessionReplayComplete(),
            v2_schema.RequiresActionSessionStateUpdate(),
        ]

        perm_release.set()
        await delayed_client.wait_for_idle(count=1)
        assert perm_calls == 1
        # The live completion patches arrive after the replayed initial pending tool call.
        post_replay_tools = [u for u in delayed_client.updates[4:] if isinstance(u, v2_schema.SessionToolCallUpdate)]
        assert [u.status for u in post_replay_tools] == ['in_progress', 'completed']
        assert all(u.tool_call_id == replayed_tool.tool_call_id for u in post_replay_tools)

        # Next turn in /ws-b must still ask for permission instead of reusing /ws-a's delayed allow_always.
        await delayed_adapter.prompt(session_id=delayed_sid, prompt=[_v2_text('turn 2')])
        await delayed_client.wait_for_idle(count=2)
        assert perm_calls == 2

        # A prompt arriving while `session_config` is blocked during an idle resume (both stored and
        # no-store) transitions the resume onto the live session instead of orphaning the new turn.
        for use_store in (True, False):
            cfg_entered = asyncio.Event()
            cfg_release = asyncio.Event()
            turn_started = asyncio.Event()
            turn_release = asyncio.Event()

            async def racing_stream(
                messages: list[ModelMessage],
                _info: AgentInfo,
                _turn_started: asyncio.Event = turn_started,
                _turn_release: asyncio.Event = turn_release,
            ) -> AsyncIterator[str]:
                yield 'raced-ok'
                _turn_started.set()
                await asyncio.wait_for(_turn_release.wait(), timeout=READINESS_WAIT_TIMEOUT)

            async def blocking_cfg(
                session: ACPv2Session,
                _cfg_entered: asyncio.Event = cfg_entered,
                _cfg_release: asyncio.Event = cfg_release,
            ) -> ACPSessionConfig[None]:
                if session.cwd == '/ws-resume':
                    _cfg_entered.set()
                    await asyncio.wait_for(_cfg_release.wait(), timeout=READINESS_WAIT_TIMEOUT)
                return ACPSessionConfig(deps=None)

            race_store = InMemorySessionStore() if use_store else None
            race_adapter = PydanticAIACPv2Agent(
                Agent(FunctionModel(stream_function=racing_stream)),
                session_config=blocking_cfg,
                session_store=race_store,
            )
            race_client = V2WireClient()
            race_sid = await _start_v2(race_adapter, race_client, cwd='/ws-init')
            resume_task = asyncio.create_task(race_adapter.resume_session(session_id=race_sid, cwd='/ws-resume'))
            await asyncio.wait_for(cfg_entered.wait(), timeout=READINESS_WAIT_TIMEOUT)

            await race_adapter.prompt(session_id=race_sid, prompt=[_v2_text('during resume')])
            await asyncio.wait_for(turn_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            cfg_release.set()
            await resume_task
            assert isinstance(race_client.updates[-1], v2_schema.RunningSessionStateUpdate)

            turn_release.set()
            idle = await race_client.wait_for_idle()
            assert idle.stop_reason == 'end_turn'
            assert race_adapter.session_history(race_sid)
            if race_store is not None:
                persisted = await race_store.load(race_sid)
                assert persisted is not None and len(persisted.messages) == len(
                    race_adapter.session_history(race_sid) or []
                )


class TestDualStackRouterAndClientToolsetFallback:
    async def test_acp_client_toolsets_return_none_on_v2_session(self) -> None:
        session = ACPv2Session(
            cwd='/ws', mcp_servers=[], client_capabilities=None, client=V2WireClient(), session_id='s1'
        )
        assert acp_filesystem(session) is None
        assert acp_terminal(session) is None

    @pytest.mark.parametrize('client_toolset', [acp_filesystem, acp_terminal])
    async def test_v1_client_routed_session_config_refuses_v2_sessions(
        self, client_toolset: Callable[[ACPSession], Toolset[None] | None]
    ) -> None:
        local_fallbacks: list[str] = []

        def session_config(session: ACPSession) -> ACPSessionConfig[None]:
            if client_toolset(session) is None:
                local_fallbacks.append(session.cwd)  # pragma: no cover
            return ACPSessionConfig(deps=None)  # pragma: no cover

        router = create_acp_router(Agent(TestModel()), session_config=session_config)
        async with wire_router_v2(router) as (conn, _client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            with pytest.raises(RequestError) as exc:
                await conn.new_session(cwd='/v2-ws')
            assert exc.value.code == -32600
            assert str(exc.value) == (
                f'session_config calls {client_toolset.__name__}, which needs ACP v1 client RPCs; '
                'pass v2_session_config to serve ACP v2 clients'
            )
            assert (await conn.list_sessions()).sessions == []
        assert local_fallbacks == []

    async def test_dual_stack_router_negotiates_both_v1_and_v2_with_shared_session_config(self) -> None:
        agent = Agent(TestModel(), deps_type=_SessionDeps)

        @agent.tool
        def inspect_session(ctx: RunContext[_SessionDeps]) -> str:
            return f'{ctx.deps.cwd}:{",".join(ctx.deps.mcp_names)}'

        async def session_config(session: ACPSession) -> ACPSessionConfig[_SessionDeps]:
            return ACPSessionConfig(
                deps=_SessionDeps(cwd=session.cwd, mcp_names=tuple(s.name for s in session.mcp_servers))
            )

        with pytest.raises(ValueError, match='mcp_capabilities requires a session_config'):
            create_acp_router(Agent(TestModel()), mcp_capabilities=v1_schema.McpCapabilities(http=True))

        router = create_acp_router(
            agent, deps=_SessionDeps(cwd='/fallback', mcp_names=()), session_config=session_config
        )

        # v1 client negotiates protocolVersion 1
        async with wire_router_v1(router) as (conn1, client1):
            init1 = await conn1.initialize(protocol_version=1)
            assert init1.protocol_version == 1
            s1 = await conn1.new_session(
                cwd='/v1-ws',
                mcp_servers=[v1_schema.McpServerStdio(name='m1', command='echo', args=[], env=[])],
            )
            res1 = await conn1.prompt(
                session_id=s1.session_id,
                prompt=[v1_schema.TextContentBlock(type='text', text='go')],
            )
            assert res1.stop_reason == 'end_turn'
            assert '/v1-ws:m1' in client1.texts()

        # v2 client negotiates protocolVersion 2 on the same router
        async with wire_router_v2(router) as (conn2, client2):
            init2 = await conn2.initialize(protocol_version=2, info=_CLIENT_INFO)
            assert init2.protocol_version == 2
            s2 = await conn2.new_session(
                cwd='/v2-ws',
                mcp_servers=[
                    v2_schema.StdioMcpServer(name='m-stdio', command='echo', args=[]),
                    v2_schema.HttpMcpServer(name='m-http', url=AnyUrl('https://example.com/mcp')),
                    v2_schema.AcpMcpServer(name='m-acp', server_id='srv-1'),
                ],
            )
            await conn2.prompt(session_id=s2.session_id, prompt=[_v2_text('go')])
            idle2 = await client2.wait_for_idle()
            assert idle2.stop_reason == 'end_turn'
            assert '/v2-ws:m-stdio,m-http,m-acp' in client2.texts()

            # Unsupported OtherMcpServer is rejected on bridged v1 session_config.
            with pytest.raises(RequestError) as exc:
                await conn2.new_session(cwd='/v2-ws', mcp_servers=[v2_schema.OtherMcpServer(type='custom')])
            assert exc.value.code == -32602

    async def test_bridged_v1_client_raises_on_direct_v1_rpc_and_v2_session_config_works(self) -> None:
        captured: list[ACPSession] = []

        def v1_cfg(session: ACPSession) -> ACPSessionConfig[None]:
            captured.append(session)
            return ACPSessionConfig(deps=None)

        router = create_acp_router(Agent(TestModel(custom_output_text='ok')), session_config=v1_cfg)
        async with wire_router_v2(router) as (conn, _client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            await conn.new_session(cwd='/ws')
        assert len(captured) == 1
        bridged_client = captured[0].client
        assert bridged_client.on_connect(PydanticAIACPAgent(Agent(TestModel()))) is None
        assert await bridged_client.ext_notification('custom/ping', {}) is None
        with pytest.raises(RequestError) as ext_err:
            await bridged_client.ext_method('custom/echo', {})
        assert ext_err.value.code == -32601

        unsupported_calls = [
            bridged_client.session_update(
                's',
                v1_schema.AgentMessageChunk(
                    session_update='agent_message_chunk',
                    content=v1_schema.TextContentBlock(type='text', text='x'),
                ),
            ),
            bridged_client.request_permission('s', v1_schema.ToolCallUpdate(tool_call_id='c'), []),
            bridged_client.read_text_file(session_id='s', path='/ws/a.py'),
            bridged_client.write_text_file(session_id='s', path='/ws/a.py', content='x'),
            bridged_client.create_terminal(session_id='s', command='echo'),
            bridged_client.wait_for_terminal_exit(session_id='s', terminal_id='t'),
            bridged_client.terminal_output(session_id='s', terminal_id='t'),
            bridged_client.kill_terminal(session_id='s', terminal_id='t'),
            bridged_client.release_terminal(session_id='s', terminal_id='t'),
            bridged_client.create_elicitation(
                message='ok?',
                mode=v1_schema.ElicitationUrlSessionMode(
                    elicitation_id='e1', session_id='s', url=AnyUrl('https://example.com')
                ),
            ),
            bridged_client.complete_elicitation(elicitation_id='e1'),
            bridged_client.mcp_message(server_id='m1', request_id='r1', method='tools/list'),
            bridged_client.auth_status_update(state='authenticated'),
        ]
        for coro in unsupported_calls:
            with pytest.raises(RuntimeError, match='ACP v1 client methods are unavailable'):
                await coro

        # Passing v2_session_config without session_config raises ValueError so v1 clients aren't silently unconfigured.
        with pytest.raises(ValueError, match='v2_session_config overrides session_config'):
            create_acp_router(
                Agent(TestModel(custom_output_text='ok')),
                v2_session_config=lambda _s: ACPSessionConfig(deps=None),
            )

        # Native v2_session_config alongside session_config overrides v2 sessions with ACPv2Session while keeping v1 configured.
        seen_v1: list[ACPSession] = []
        seen_v2: list[ACPv2Session] = []
        router2 = create_acp_router(
            Agent(TestModel(custom_output_text='ok')),
            session_config=lambda s: seen_v1.append(s) or ACPSessionConfig(deps=None),
            v2_session_config=lambda s: seen_v2.append(s) or ACPSessionConfig(deps=None),
            mcp_capabilities=v1_schema.McpCapabilities(http=True),
        )
        async with wire_router_v2(router2) as (conn, _client):
            init2 = await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            assert init2.capabilities is not None
            assert init2.capabilities.session is not None
            assert init2.capabilities.session.mcp is not None
            assert init2.capabilities.session.mcp.http is not None
            await conn.new_session(cwd='/v2')
        assert len(seen_v2) == 1 and seen_v2[0].cwd == '/v2'
        async with wire_router_v1(router2) as (conn1, _client1):
            init1 = await conn1.initialize(protocol_version=1)
            assert init1.protocol_version == 1
            await conn1.new_session(cwd='/v1')
        assert len(seen_v1) == 1 and seen_v1[0].cwd == '/v1'

    async def test_run_acp_stdio_closes_created_v2_adapters_on_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        closed = False
        orig_aclose = PydanticAIACPv2Agent.aclose

        async def track_aclose(self: PydanticAIACPv2Agent[object, str]) -> None:
            nonlocal closed
            closed = True
            await orig_aclose(self)

        monkeypatch.setattr(PydanticAIACPv2Agent, 'aclose', track_aclose)
        orig_super_run = AgentProtocolRouter.run
        agent_sock, client_sock = socket.socketpair()
        agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
        client_reader, client_writer = await asyncio.open_connection(sock=client_sock)

        async def run_over_socketpair(router: AgentProtocolRouter, **kwargs: object) -> None:
            server_task = asyncio.create_task(
                orig_super_run(router, input_stream=agent_writer, output_stream=agent_reader)
            )
            try:
                conn = v2.connect_to_agent(V2WireClient(), input_stream=client_writer, output_stream=client_reader)
                init = await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
                assert init.protocol_version == 2
                assert not closed
            finally:
                server_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await server_task

        monkeypatch.setattr(AgentProtocolRouter, 'run', run_over_socketpair)
        try:
            await run_acp_stdio(Agent(TestModel()))
        finally:
            for writer in (client_writer, agent_writer):
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
        assert closed

    async def test_list_sessions_over_wire_and_aclose_race(self) -> None:
        adapter = PydanticAIACPv2Agent(Agent(TestModel(custom_output_text='hi')))
        async with wire_v2_agent(adapter) as (conn, client):
            await conn.initialize(protocol_version=2, info=_CLIENT_INFO)
            s1 = await conn.new_session(cwd='/ws-a')
            s2 = await conn.new_session(cwd='/ws-b')
            # Running a prompt on s1 updates its activity timestamp ahead of s2.
            await conn.prompt(session_id=s1.session_id, prompt=[_v2_text('bump')])
            await client.wait_for_idle()

            listed = await conn.list_sessions()
            assert [info.session_id for info in listed.sessions] == [s1.session_id, s2.session_id]
            assert [info.cwd for info in listed.sessions] == ['/ws-a', '/ws-b']
            assert all(info.updated_at is not None for info in listed.sessions)

            filtered = await conn.list_sessions(cwd='/ws-b')
            assert [info.session_id for info in filtered.sessions] == [s2.session_id]

            archived_only = await conn.list_sessions(archived='only')
            assert archived_only.sessions == []

            with pytest.raises(RequestError) as cursor_err:
                await conn.list_sessions(cursor='opaque')
            assert cursor_err.value.code == -32602

        # Direct ACPRouter(v1=..., v2=...) tracks created v2 adapters automatically without an external list.
        created: list[PydanticAIACPv2Agent[None, str]] = []
        direct_router = ACPRouter(
            v1=lambda _c: PydanticAIACPAgent(Agent(TestModel())),
            v2=lambda _c: (a := PydanticAIACPv2Agent(Agent(TestModel()))) and (created.append(a) or a),
        )
        async with wire_router_v2(direct_router) as (conn2, _c2):
            await conn2.initialize(protocol_version=2, info=_CLIENT_INFO)
            s_direct = await conn2.new_session(cwd='/ws')
            assert created and created[0].session_history(s_direct.session_id) == []
        assert created[0].session_history(s_direct.session_id) is None

        # Two-session aclose() exercises the stale-session guard when a newly scheduled prompt wakes after pop.
        started = asyncio.Event()

        async def slow_stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            yield 'started'
            started.set()
            await asyncio.Event().wait()

        race_adapter = PydanticAIACPv2Agent(Agent(FunctionModel(stream_function=slow_stream)))
        race_client = V2WireClient()
        race_adapter.on_connect(race_client)
        await race_adapter.initialize(protocol_version=2, info=_CLIENT_INFO)
        r1 = await race_adapter.new_session(cwd='/r1')
        r2 = await race_adapter.new_session(cwd='/r2')
        await race_adapter.prompt(session_id=r1.session_id, prompt=[_v2_text('hold')])
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        # Enqueue on r2 without yielding, then immediately aclose(): r1's teardown yields so r2's task
        # wakes after `_sessions.clear()`, emits a cancelled idle update for its receipt, and exits.
        await race_adapter.prompt(session_id=r2.session_id, prompt=[_v2_text('raced')])
        await race_adapter.aclose()
        assert race_adapter.session_history(r1.session_id) is None
        assert race_adapter.session_history(r2.session_id) is None
        cancelled_idles = [
            u
            for u in race_client.updates
            if isinstance(u, v2_schema.IdleSessionStateUpdate) and u.stop_reason == 'cancelled'
        ]
        assert len(cancelled_idles) == 2
