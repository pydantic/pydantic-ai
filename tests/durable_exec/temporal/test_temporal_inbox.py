"""Tests for `Inbox` and `send_to_run` under Temporal durable execution."""

from __future__ import annotations

import asyncio
import sys
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import timedelta

import pytest

from pydantic_ai import (
    Agent,
    AgentRunResult,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, Inbox, InboxMessage
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import CapabilityPart, SystemPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.tools import DeferredToolRequests
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.temporal_utils import temporal_dev_server_cache_dir

try:
    from temporalio import workflow
    from temporalio.api.enums.v1 import EventType
    from temporalio.client import Client, WorkflowUpdateFailedError
    from temporalio.service import RPCError
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalDurability,
        send_to_run,
    )
    from pydantic_ai.durable_exec.temporal._inbox import (
        _InboxReceiver,  # pyright: ignore[reportPrivateUsage]
        _InboxUpdate,  # pyright: ignore[reportPrivateUsage]
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip('temporalio sandbox is incompatible with Python 3.14', allow_module_level=True)

pytestmark = [pytest.mark.xdist_group(name='temporal-inbox')]

_UPDATE_EVENT_TYPES = frozenset(
    {
        EventType.EVENT_TYPE_WORKFLOW_EXECUTION_UPDATE_ACCEPTED,
        EventType.EVENT_TYPE_WORKFLOW_EXECUTION_UPDATE_COMPLETED,
        EventType.EVENT_TYPE_WORKFLOW_EXECUTION_UPDATE_REJECTED,
        EventType.EVENT_TYPE_WORKFLOW_EXECUTION_UPDATE_ADMITTED,
    }
)


def _user_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        part.content
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


@dataclass
class _Shared:
    tool_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_tool: asyncio.Event = field(default_factory=asyncio.Event)
    sequential_gates: list[tuple[asyncio.Event, asyncio.Event]] = field(
        default_factory=list[tuple[asyncio.Event, asyncio.Event]]
    )
    final_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_final: asyncio.Event = field(default_factory=asyncio.Event)
    post_sleep_started: asyncio.Event = field(default_factory=asyncio.Event)
    seen_turns: list[list[str]] = field(default_factory=list[list[str]])
    source_reads: list[tuple[str, str, bool]] = field(default_factory=list[tuple[str, str, bool]])
    source_batches: dict[str, list[InboxMessage]] = field(default_factory=dict[str, list[InboxMessage]])
    source_queue: list[InboxMessage] = field(default_factory=list[InboxMessage])
    stream_pending: list[str] = field(default_factory=list[str])
    enqueued_parts: list[object] = field(default_factory=list[object])


_shared: list[_Shared] = []


def _state() -> _Shared:
    return _shared[-1]


# --- Native Temporal transport agent (max_per_read=1 to stress batching & dupes) ---


async def _wait_tool_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    s = _state()
    texts = _user_texts(messages)
    s.seen_turns.append(texts)
    if len(s.seen_turns) == 1:
        return ModelResponse(parts=[ToolCallPart('slow_work', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_native_agent: Agent[None, str] = Agent(
    FunctionModel(_wait_tool_model),
    name='temporal_inbox_native',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None](max_per_read=1)],
)


@_native_agent.tool_plain
async def slow_work() -> str:
    s = _state()
    s.tool_started.set()
    await s.release_tool.wait()
    return 'done-work'


@workflow.defn
class NativeInboxWorkflow:
    @workflow.run
    async def run(self, prompt: str, post_sleep_ms: int = 0) -> str:
        res = await _native_agent.run(prompt)
        if post_sleep_ms > 0:
            _state().post_sleep_started.set()
            await workflow.sleep(timedelta(milliseconds=post_sleep_ms))
        return res.output


# --- End-of-run arrival agent ---


async def _end_arrival_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    s = _state()
    texts = _user_texts(messages)
    s.seen_turns.append(texts)
    if len(s.seen_turns) == 1:
        s.final_started.set()
        await s.release_final.wait()
        return ModelResponse(parts=[TextPart('first-final')])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_end_agent: Agent[None, str] = Agent(
    FunctionModel(_end_arrival_model),
    name='temporal_inbox_end',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None]()],
)


@workflow.defn
class EndArrivalWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _end_agent.run(prompt)).output


# --- Deferred pause & stream exit preservation ---


async def _pause_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    s = _state()
    s.final_started.set()
    await s.release_final.wait()
    return ModelResponse(parts=[ToolCallPart('approve_me', {})])


_pause_agent: Agent[None, str | DeferredToolRequests] = Agent(
    FunctionModel(_pause_model),
    name='temporal_inbox_pause',
    deps_type=type(None),
    output_type=[str, DeferredToolRequests],
    capabilities=[TemporalDurability[None](), Inbox[None]()],
)


@_pause_agent.tool_plain(requires_approval=True)
def approve_me() -> str:
    return 'approved'  # pragma: no cover


@workflow.defn
class DeferredPauseWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        res = await _pause_agent.run('go')
        assert isinstance(res.output, DeferredToolRequests)
        return _user_texts(res.all_messages())


async def _stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
    s = _state()
    s.final_started.set()
    await s.release_final.wait()
    yield 'streamed-done'


class _CaptureStreamPending(AbstractCapability[None]):
    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        s = _state()
        assert ctx.pending_messages is not None
        s.stream_pending.extend(
            part.content
            for pending in ctx.pending_messages
            for msg in pending.messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        )
        return result


_stream_agent: Agent[None, str] = Agent(
    FunctionModel(stream_function=_stream_model),
    name='temporal_inbox_stream',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), _CaptureStreamPending(), Inbox[None]()],
)


@workflow.defn
class StreamExitWorkflow:
    @workflow.run
    async def run(self) -> str:
        async with _stream_agent.run_stream('go') as response:
            return await response.get_output()


# --- Sequential, concurrent, custom-address, and delayed-start runs ---


async def _simple_tool_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    texts = _user_texts(messages)
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('hold', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_multi_agent: Agent[None, str] = Agent(
    FunctionModel(_simple_tool_model),
    name='temporal_inbox_multi',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None]()],
)


@_multi_agent.tool_plain
async def hold() -> str:
    s = _state()
    if s.sequential_gates:
        started, release = s.sequential_gates.pop(0)
        started.set()
        await release.wait()
        return 'held'
    s.tool_started.set()
    await s.release_tool.wait()
    return 'held'


_addr_agent: Agent[None, str] = Agent(
    FunctionModel(_simple_tool_model),
    name='temporal_inbox_addr',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None](address=lambda ctx: f'addr:{ctx.run_id}')],
)


@_addr_agent.tool_plain
async def hold_addr() -> str:  # pragma: no cover
    return 'unused'


_addr_agent.tool_plain(name='hold')(hold)


@workflow.defn
class SequentialRunsWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        r1 = (await _multi_agent.run('run1')).output
        r2 = (await _multi_agent.run('run2')).output
        return [r1, r2]


@workflow.defn
class ConcurrentRunsWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        r1, r2 = await asyncio.gather(
            _addr_agent.run('alpha', run_id='alpha'),
            _addr_agent.run('beta', run_id='beta'),
        )
        return [r1.output, r2.output]


@workflow.defn
class CancelledRunWorkflow:
    def __init__(self) -> None:
        self._cancel = False
        self._cancel_sent = False
        self._cancelled = False
        self._finish = False

    @workflow.update
    async def request_cancel(self) -> None:
        self._cancel = True
        await workflow.wait_condition(lambda: self._cancel_sent)

    @workflow.update
    async def wait_cancelled(self) -> None:
        await workflow.wait_condition(lambda: self._cancelled)

    @workflow.signal
    def finish(self) -> None:
        self._finish = True

    @workflow.run
    async def run(self) -> str:
        task = asyncio.create_task(_native_agent.run('cancelled'))
        await workflow.wait_condition(lambda: self._cancel)
        task.cancel()
        self._cancel_sent = True
        try:
            await task
        except asyncio.CancelledError:
            self._cancelled = True
            await workflow.wait_condition(lambda: self._finish)
            return 'cancelled-ok'
        return 'unexpected'  # pragma: no cover


@workflow.defn
class DelayedStartWorkflow:
    def __init__(self) -> None:
        self._proceed = False

    @workflow.signal
    def proceed(self) -> None:
        self._proceed = True

    @workflow.run
    async def run(self) -> str:
        await workflow.wait_condition(lambda: self._proceed)
        return (await _native_agent.run('delayed')).output


# --- Custom durable source under Temporal ---


class _TemporalCustomSource:
    async def read(
        self,
        ctx: RunContext[None],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        s = _state()
        s.source_reads.append((address, read_key, at_end))
        assert read_key not in s.source_batches
        s.source_batches[read_key] = list(s.source_queue)
        s.source_queue.clear()
        return s.source_batches[read_key]


async def _custom_source_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    s = _state()
    texts = _user_texts(messages)
    s.seen_turns.append(texts)
    if len(s.seen_turns) == 1:
        return ModelResponse(parts=[ToolCallPart('push_five', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_custom_agent: Agent[None, str] = Agent(
    FunctionModel(_custom_source_model),
    name='temporal_inbox_custom',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None](source=_TemporalCustomSource())],
)


@_custom_agent.tool_plain
async def push_five() -> str:
    s = _state()
    for i in range(5):
        s.source_queue.append(InboxMessage(id=f'src-{i}', content=f'item-{i}'))
    return 'pushed'


@workflow.defn
class CustomSourceWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _custom_agent.run(prompt)).output


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncGenerator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ) as env:
        yield env


@pytest.fixture
def shared() -> _Shared:
    state = _Shared()
    _shared.append(state)
    return state


async def _run_worker(client: Client, *agents: Agent[None, object], workflows: list[type]):
    return Worker(
        client,
        task_queue='inbox-tq',
        workflows=workflows,
        plugins=[AgentPlugin(agent) for agent in agents],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )


class _BlockingEndSource:
    async def read(self, ctx: RunContext[None], *, address: str, read_key: str, at_end: bool) -> Sequence[InboxMessage]:
        s = _state()
        if at_end and not s.tool_started.is_set():
            s.tool_started.set()
            await s.release_tool.wait()
        return ()


async def _combo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('|'.join(_user_texts(messages)))])


_combo_agent: Agent[None, str] = Agent(
    FunctionModel(_combo_model),
    name='temporal_inbox_combo',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](),
        Inbox[None](id='native-in'),
        Inbox[None](source=_BlockingEndSource(), id='src-in'),
    ],
)


@workflow.defn
class CombinedNativeAndSourceWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _combo_agent.run(prompt)).output


async def _unload_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    texts = _user_texts(messages)
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_inc', {})])
    if len(messages) == 3:
        return ModelResponse(parts=[ToolCallPart('unload_inc', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


class _ToggleTempInc(AbstractCapability[None]):
    async def after_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: object, args: object, result: object
    ) -> object:
        if call.tool_name == 'load_inc':
            assert ctx.load_capability('temp-inc') is True
        else:
            assert call.tool_name == 'unload_inc'
            assert ctx.unload_capability('temp-inc') is True
        return result


_deferred_temporal_inc = Inbox[None](id='temp-inc')
_deferred_temporal_inc.defer_loading = True

_unload_agent: Agent[None, str] = Agent(
    FunctionModel(_unload_model),
    name='temporal_inbox_unload',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), _ToggleTempInc(), _deferred_temporal_inc],
)


@_unload_agent.tool_plain
async def load_inc() -> str:
    return 'loaded'


@_unload_agent.tool_plain
async def unload_inc() -> str:
    s = _state()
    s.tool_started.set()
    await s.release_tool.wait()
    return 'unloaded'


@workflow.defn
class UnloadTemporalWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _unload_agent.run(prompt)).output


def test_receiver_duplicate_open_and_address_checks() -> None:
    """Verify `_InboxReceiver` rejects duplicate run IDs / colliding addresses and doesn't poison dedup on invalid input.

    Not a VCR test: exercises internal Temporal Update receiver invariants directly without model calls,
    because public `send_to_run` validates empty text upfront and cannot inject duplicate `open()` calls
    for the same `run_id`.
    """
    receiver = _InboxReceiver()
    receiver.open('r1', address='room-1')
    with pytest.raises(UserError, match='already uses identifier'):
        receiver.open('r1', address='room-2')
    with pytest.raises(UserError, match='already uses identifier'):
        receiver.open('room-1', address=None)
    with pytest.raises(UserError, match='already uses address'):
        receiver.open('r2', address='room-1')
    receiver.open('r2', address=None)
    with pytest.raises(UserError, match='already uses address'):
        receiver.open('r3', address='r2')
    assert receiver.drain('missing', max_messages=5) == []
    # Invalid content does not poison seen_ids: a valid retry with the same message_id is still accepted & buffered.
    with pytest.raises(UserError, match='must not be empty'):
        receiver(_InboxUpdate(text='', message_id='retry-me', address='room-1'))
    assert receiver(_InboxUpdate(text='valid', message_id='retry-me', address='room-1')) == 'accepted'
    # Explicit address and explicit run_id target the same run and share one per-run dedup set.
    assert receiver(_InboxUpdate(text='dup-via-run-id', message_id='retry-me', address='r1')) == 'accepted'
    assert [m.content for m in receiver.drain('r1', max_messages=5)] == ['valid']
    receiver.close('r1', address='room-1')
    # Address-less and explicit run_id targeting the single active run share the same per-run dedup set.
    assert receiver(_InboxUpdate(text='first-r2', message_id='m2', address=None)) == 'accepted'
    assert receiver(_InboxUpdate(text='dup-r2', message_id='m2', address='r2')) == 'accepted'
    assert [m.content for m in receiver.drain('r2', max_messages=5)] == ['first-r2']
    receiver.close('r2', address=None)


async def test_temporal_native_mid_run_max_per_read_dedup_post_work_and_replay(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    async with await _run_worker(temporal_env.client, _native_agent, workflows=[NativeInboxWorkflow]):
        wf_id = f'native-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            NativeInboxWorkflow.run, args=['start', 500], id=wf_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

        # With max_per_read=1: send A, retry A, then send B -> both A and B MUST reach the model!
        assert await send_to_run(temporal_env.client, wf_id, 'steer-A', message_id='msg-1') == 'accepted'
        assert await send_to_run(temporal_env.client, wf_id, 'steer-A-dup', message_id='msg-1') == 'accepted'
        assert await send_to_run(temporal_env.client, wf_id, 'steer-B', message_id='msg-2') == 'accepted'

        shared.release_tool.set()
        # While workflow is still alive in post-agent sleep, send_to_run returns 'not_running'.
        await asyncio.wait_for(shared.post_sleep_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert (
            await send_to_run(temporal_env.client, wf_id, 'during-post-sleep', message_id='msg-post') == 'not_running'
        )

        result = await handle.result()
        assert result == 'start|steer-A|steer-B'

        # Positive control: history DOES contain Update events when updates arrived.
        history = await handle.fetch_history()
        assert any(event.event_type in _UPDATE_EVENT_TYPES for event in history.events)

        # After workflow completes, send_to_run cleanly returns 'not_running'.
        assert await send_to_run(temporal_env.client, wf_id, 'after-done', message_id='msg-late') == 'not_running'

        # Non-existent workflow raises RPCError; empty message_id/text raises UserError.
        with pytest.raises(RPCError):
            await send_to_run(temporal_env.client, f'missing-{uuid.uuid4()}', 'hi', message_id='m')
        with pytest.raises(UserError, match='non-empty string'):
            await send_to_run(temporal_env.client, wf_id, 'hi', message_id='')
        with pytest.raises(UserError, match='non-empty string'):
            await send_to_run(temporal_env.client, wf_id, '', message_id='m')

        # Replay recorded history cleanly.
        replayer = Replayer(
            workflows=[NativeInboxWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            plugins=[PydanticAIPlugin()],
        )
        await replayer.replay_workflow(history)


async def test_temporal_native_end_of_run_arrival_and_early_send(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    async with await _run_worker(
        temporal_env.client,
        _end_agent,
        _native_agent,
        workflows=[EndArrivalWorkflow, DelayedStartWorkflow, CancelledRunWorkflow],
    ):
        wf_id = f'end-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            EndArrivalWorkflow.run, 'start', id=wf_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.final_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, wf_id, 'just-in-time', message_id='jit-1') == 'accepted'
        shared.release_final.set()
        assert await handle.result() == 'start|just-in-time'

        # Cancelling an in-flight agent run task unwinds via `abort_run` and closes acceptance while workflow stays alive.
        shared.seen_turns.clear()
        shared.tool_started.clear()
        shared.release_tool.clear()
        cancel_id = f'cancel-{uuid.uuid4()}'
        cancel_handle = await temporal_env.client.start_workflow(
            CancelledRunWorkflow.run, id=cancel_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await cancel_handle.execute_update(CancelledRunWorkflow.request_cancel)  # pyright: ignore[reportUnknownMemberType]
        shared.release_tool.set()
        await cancel_handle.execute_update(CancelledRunWorkflow.wait_cancelled)  # pyright: ignore[reportUnknownMemberType]
        assert await send_to_run(temporal_env.client, cancel_id, 'after-cancel', message_id='c1') == 'not_running'
        await cancel_handle.signal(CancelledRunWorkflow.finish)
        assert await cancel_handle.result() == 'cancelled-ok'

        # Early send while DelayedStartWorkflow waits on its signal (before entering Inbox) returns 'not_running'.
        shared.seen_turns.clear()
        shared.release_tool.set()
        early_id = f'early-{uuid.uuid4()}'
        early_handle = await temporal_env.client.start_workflow(
            DelayedStartWorkflow.run, id=early_id, task_queue='inbox-tq'
        )
        assert await send_to_run(temporal_env.client, early_id, 'too-early', message_id='e1') == 'not_running'
        await early_handle.signal(DelayedStartWorkflow.proceed)
        assert await early_handle.result() == 'delayed'


async def test_temporal_native_empty_run_adds_zero_update_events(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    shared.release_tool.set()
    async with await _run_worker(temporal_env.client, _native_agent, workflows=[NativeInboxWorkflow]):
        wf_id = f'empty-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            NativeInboxWorkflow.run, args=['start', 0], id=wf_id, task_queue='inbox-tq'
        )
        assert await handle.result() == 'start'
        history = await handle.fetch_history()
        assert not any(event.event_type in _UPDATE_EVENT_TYPES for event in history.events)


async def test_temporal_native_preserves_accepted_messages_on_deferred_pause_and_stream(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    async with await _run_worker(
        temporal_env.client, _pause_agent, _stream_agent, workflows=[DeferredPauseWorkflow, StreamExitWorkflow]
    ):
        pause_id = f'pause-{uuid.uuid4()}'
        pause_handle = await temporal_env.client.start_workflow(
            DeferredPauseWorkflow.run, id=pause_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.final_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, pause_id, 'cancel-that', message_id='p1') == 'accepted'
        shared.release_final.set()
        # Accepted message is recorded in the paused history (never silently dropped).
        assert await pause_handle.result() == ['go', 'cancel-that']

        # Pause with no accepted messages also closes cleanly without enqueuing anything.
        shared.final_started.clear()
        shared.release_final.set()
        empty_pause_id = f'pause-empty-{uuid.uuid4()}'
        empty_pause_handle = await temporal_env.client.start_workflow(
            DeferredPauseWorkflow.run, id=empty_pause_id, task_queue='inbox-tq'
        )
        assert await empty_pause_handle.result() == ['go']

        # Stream exit also drains & closes cleanly, preserving accepted messages in `ctx.pending_messages`.
        shared.final_started.clear()
        shared.release_final.clear()
        stream_id = f'stream-{uuid.uuid4()}'
        stream_handle = await temporal_env.client.start_workflow(
            StreamExitWorkflow.run, id=stream_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.final_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, stream_id, 'mid-stream', message_id='st1') == 'accepted'
        shared.release_final.set()
        assert await stream_handle.result() == 'streamed-done'
        assert shared.stream_pending == ['mid-stream']


async def test_temporal_sequential_per_run_dedup_and_concurrent_runs(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    async with await _run_worker(
        temporal_env.client, _multi_agent, _addr_agent, workflows=[SequentialRunsWorkflow, ConcurrentRunsWorkflow]
    ):
        # Sequential runs: deduplication is per-run (matching DBOS and enqueue_id), so reusing message_id 's1'
        # in run 2 is accepted AND delivered to run 2 rather than silently dropped.
        run1_started, run1_release = asyncio.Event(), asyncio.Event()
        run2_started, run2_release = asyncio.Event(), asyncio.Event()
        shared.sequential_gates = [(run1_started, run1_release), (run2_started, run2_release)]
        seq_id = f'seq-{uuid.uuid4()}'
        seq_handle = await temporal_env.client.start_workflow(
            SequentialRunsWorkflow.run, id=seq_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(run1_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, seq_id, 'for-run1', message_id='s1') == 'accepted'
        assert await send_to_run(temporal_env.client, seq_id, 'dup-in-run1', message_id='s1') == 'accepted'
        run1_release.set()
        await asyncio.wait_for(run2_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, seq_id, 'for-run2-reused', message_id='s1') == 'accepted'
        assert await send_to_run(temporal_env.client, seq_id, 'for-run2', message_id='s2') == 'accepted'
        run2_release.set()
        assert await seq_handle.result() == ['run1|for-run1', 'run2|for-run2-reused|for-run2']

        # Concurrent runs: omitting address fails; targeting custom address and run_id both work.
        shared.tool_started.clear()
        shared.release_tool.clear()
        conc_id = f'conc-{uuid.uuid4()}'
        conc_handle = await temporal_env.client.start_workflow(
            ConcurrentRunsWorkflow.run, id=conc_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        with pytest.raises(WorkflowUpdateFailedError):
            await send_to_run(temporal_env.client, conc_id, 'ambiguous', message_id='c0')
        assert (
            await send_to_run(temporal_env.client, conc_id, 'to-alpha', message_id='same-id', address='addr:alpha')
            == 'accepted'
        )
        assert (
            await send_to_run(temporal_env.client, conc_id, 'to-beta', message_id='same-id', address='beta')
            == 'accepted'
        )
        assert (
            await send_to_run(temporal_env.client, conc_id, 'to-missing', message_id='cm', address='nope')
            == 'not_running'
        )
        shared.release_tool.set()
        assert await conc_handle.result() == ['alpha|to-alpha', 'beta|to-beta']


async def test_temporal_combined_native_and_source_does_not_lose_late_update(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    """An Update arriving while a custom source awaits its final read is drained before closing and continues the run."""
    async with await _run_worker(temporal_env.client, _combo_agent, workflows=[CombinedNativeAndSourceWorkflow]):
        wf_id = f'combo-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            CombinedNativeAndSourceWorkflow.run, 'start', id=wf_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert (
            await send_to_run(temporal_env.client, wf_id, 'during-source-read', message_id='late-src-1') == 'accepted'
        )
        shared.release_tool.set()
        assert await handle.result() == 'start|during-source-read'


async def test_temporal_unload_mid_run_preserves_accepted_messages(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    """Unloading a Temporal `Inbox` capability mid-run drains buffered messages into the queue instead of dropping them."""
    async with await _run_worker(temporal_env.client, _unload_agent, workflows=[UnloadTemporalWorkflow]):
        wf_id = f'unload-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            UnloadTemporalWorkflow.run, 'start', id=wf_id, task_queue='inbox-tq'
        )
        await asyncio.wait_for(shared.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert await send_to_run(temporal_env.client, wf_id, 'before-unload', message_id='u1') == 'accepted'
        shared.release_tool.set()
        result = await handle.result()
        assert 'before-unload' in result.split('|')


class _SideEnqueueSource:
    async def read(self, ctx: RunContext[None], *, address: str, read_key: str, at_end: bool) -> Sequence[InboxMessage]:
        if not at_end:
            ctx.enqueue(SystemPromptPart('side-channel-prompt'), enqueue_id='side-1')
        return ()


async def _capture_parts_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')])


_side_operator_agent: Agent[None, str] = Agent(
    FunctionModel(_capture_parts_model),
    name='temporal_side_operator',
    deps_type=type(None),
    capabilities=[TemporalDurability[None](), Inbox[None](source=_SideEnqueueSource())],
)

_side_lowered_agent: Agent[None, str] = Agent(
    FunctionModel(_capture_parts_model),
    name='temporal_side_lowered',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](),
        Inbox[None](source=_SideEnqueueSource()).with_authority('none'),
    ],
)


@workflow.defn
class SideEnqueueOperatorWorkflow:
    @workflow.run
    async def run(self) -> list[tuple[str, str | None]]:
        res = await _side_operator_agent.run('go')
        return [
            (part.part_kind, part.source.authority if isinstance(part, CapabilityPart) else None)
            for msg in res.all_messages()
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ]


@workflow.defn
class SideEnqueueLoweredWorkflow:
    @workflow.run
    async def run(self) -> list[tuple[str, str | None]]:
        res = await _side_lowered_agent.run('go')
        return [
            (part.part_kind, part.source.authority if isinstance(part, CapabilityPart) else None)
            for msg in res.all_messages()
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ]


async def test_temporal_custom_source_ctx_enqueue_preserves_attribution_and_authority(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    """A custom source calling `ctx.enqueue()` inside a Temporal activity succeeds at operator authority and respects `.with_authority('none')`."""
    async with await _run_worker(
        temporal_env.client,
        _side_operator_agent,
        _side_lowered_agent,
        workflows=[SideEnqueueOperatorWorkflow, SideEnqueueLoweredWorkflow],
    ):
        op_handle = await temporal_env.client.start_workflow(
            SideEnqueueOperatorWorkflow.run, id=f'side-op-{uuid.uuid4()}', task_queue='inbox-tq'
        )
        op_parts = await op_handle.result()
        assert ('system-prompt', None) in op_parts

        with pytest.warns(UserWarning, match='SystemPromptPart'):
            low_handle = await temporal_env.client.start_workflow(
                SideEnqueueLoweredWorkflow.run, id=f'side-low-{uuid.uuid4()}', task_queue='inbox-tq'
            )
            low_parts = await low_handle.result()
        # Under `.with_authority('none')`, SystemPromptPart must be lowered to a CapabilityPart at authority='none'.
        assert ('system-prompt', None) not in low_parts
        assert ('capability', 'none') in low_parts


async def test_temporal_custom_source_batches_in_one_activity(
    temporal_env: WorkflowEnvironment, shared: _Shared
) -> None:
    async with await _run_worker(temporal_env.client, _custom_agent, workflows=[CustomSourceWorkflow]):
        wf_id = f'custom-{uuid.uuid4()}'
        handle = await temporal_env.client.start_workflow(
            CustomSourceWorkflow.run, 'go', id=wf_id, task_queue='inbox-tq'
        )
        res = await handle.result()
        assert res == 'go|item-0|item-1|item-2|item-3|item-4'
        assert len(shared.source_reads) == 3
        assert [at_end for _, _, at_end in shared.source_reads] == [False, False, True]
