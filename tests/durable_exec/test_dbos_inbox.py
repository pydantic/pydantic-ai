"""Tests for `Inbox` and `send_to_run` under DBOS durable execution."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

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
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.tools import DeferredToolRequests
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytest.importorskip('dbos')

from dbos import DBOS, DBOSClient, DBOSConfig, SetWorkflowID
from dbos._error import DBOSNonExistentWorkflowError

from pydantic_ai.durable_exec.dbos import DBOSDurability, send_to_run
from pydantic_ai.durable_exec.dbos._durability import _DBOS_INBOX_TRANSPORT  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.durable_exec.dbos._inbox import (
    _VERDICT_PREFIX,  # pyright: ignore[reportPrivateUsage]
    DBOSInboxTransport,
    _DBOSRunState,  # pyright: ignore[reportPrivateUsage]
    _run_topic,  # pyright: ignore[reportPrivateUsage]
    _state_key,  # pyright: ignore[reportPrivateUsage]
)
from tests.dbos_utils import launch_dbos

pytestmark = [pytest.mark.xdist_group(name='dbos')]


def _user_texts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        part.content
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


@dataclass
class _Records:
    tool_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_tool: asyncio.Event = field(default_factory=asyncio.Event)
    gate_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_gate: asyncio.Event = field(default_factory=asyncio.Event)
    sequential_gates: list[tuple[asyncio.Event, asyncio.Event]] = field(
        default_factory=list[tuple[asyncio.Event, asyncio.Event]]
    )
    seen_turns: list[list[str]] = field(default_factory=list[list[str]])
    source_reads: list[tuple[str, str, bool]] = field(default_factory=list[tuple[str, str, bool]])
    source_batches: dict[str, list[InboxMessage]] = field(default_factory=dict[str, list[InboxMessage]])
    source_queue: list[InboxMessage] = field(default_factory=list[InboxMessage])
    stream_pending: list[str] = field(default_factory=list[str])
    captured_run_id: str | None = None
    crash_after_commit: bool = False
    crashed_once: bool = False
    crash_mid_tool: bool = False
    wf_attempts: int = 0


_records: list[_Records] = []


def _current() -> _Records:
    return _records[-1]


class _Crash(BaseException):
    """Leave the workflow pending so `DBOS.resume_workflow_async` replays recorded steps."""


# --- Native DBOS transport agent ---


async def _native_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    r = _current()
    texts = _user_texts(messages)
    r.seen_turns.append(texts)
    if len(r.seen_turns) == 1:
        return ModelResponse(parts=[ToolCallPart('wait_step', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_native_agent: Agent[None, str] = Agent(
    FunctionModel(_native_model),
    name='dbos_inbox_native',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), Inbox[None](max_per_read=2)],
)


@_native_agent.tool_plain
async def wait_step() -> str:
    r = _current()
    if r.crash_mid_tool and not r.crashed_once:
        r.crashed_once = True
        raise _Crash
    r.tool_started.set()
    await r.release_tool.wait()
    return 'done'


@DBOS.workflow()
async def native_inbox_workflow(prompt: str, crash_after_run: bool = False, wait_before_run: bool = False) -> str:
    if wait_before_run:
        r = _current()
        r.gate_started.set()
        await r.release_gate.wait()
    output = (await _native_agent.run(prompt)).output
    if crash_after_run:
        r = _current()
        r.wf_attempts += 1
        if r.wf_attempts == 1:
            raise _Crash
    return output


# --- Custom address DBOS native agent ---


class _RecordRunId(AbstractCapability[None]):
    async def before_run(self, ctx: RunContext[None]) -> None:
        _current().captured_run_id = ctx.run_id


_addressed_agent: Agent[None, str] = Agent(
    FunctionModel(_native_model),
    name='dbos_inbox_addressed',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), _RecordRunId(), Inbox[None](address=lambda ctx: 'a:b', max_per_read=1)],
)
_addressed_agent.tool_plain(name='wait_step')(wait_step)


@DBOS.workflow()
async def addressed_inbox_workflow(prompt: str) -> str:
    return (await _addressed_agent.run(prompt)).output


# --- Sequential runs, deferred pause, stream exit, when_idle, nested duplicate, and error workflows ---


async def _seq_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    texts = _user_texts(messages)
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('seq_wait', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_seq_agent: Agent[None, str] = Agent(
    FunctionModel(_seq_model),
    name='dbos_inbox_seq',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), Inbox[None]()],
)


@_seq_agent.tool_plain
async def seq_wait() -> str:
    r = _current()
    started, release = r.sequential_gates.pop(0)
    started.set()
    await release.wait()
    return 'held'


@DBOS.workflow()
async def sequential_inbox_workflow() -> list[str]:
    r1 = (await _seq_agent.run('run1')).output
    r2 = (await _seq_agent.run('run2')).output
    return [r1, r2]


async def _pause_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    r = _current()
    r.gate_started.set()
    await r.release_gate.wait()
    return ModelResponse(parts=[ToolCallPart('approve_me', {})])


_pause_agent: Agent[None, str | DeferredToolRequests] = Agent(
    FunctionModel(_pause_model),
    name='dbos_inbox_pause',
    deps_type=type(None),
    output_type=[str, DeferredToolRequests],
    capabilities=[DBOSDurability[None](), Inbox[None]()],
)


@_pause_agent.tool_plain(requires_approval=True)
def approve_me() -> str:
    return 'approved'  # pragma: no cover


@DBOS.workflow()
async def deferred_pause_inbox_workflow() -> list[str]:
    res = await _pause_agent.run('go')
    assert isinstance(res.output, DeferredToolRequests)
    return _user_texts(res.all_messages())


async def _stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
    r = _current()
    r.gate_started.set()
    await r.release_gate.wait()
    yield 'streamed-done'


class _CaptureStreamPending(AbstractCapability[None]):
    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        assert ctx.pending_messages is not None
        _current().stream_pending.extend(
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
    name='dbos_inbox_stream',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), _CaptureStreamPending(), Inbox[None]()],
)


@DBOS.workflow()
async def stream_exit_inbox_workflow() -> str:
    async with _stream_agent.run_stream('go') as response:
        return await response.get_output()


class _EnqueueWhenIdle(AbstractCapability[None]):
    async def after_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: object, args: object, result: object
    ) -> object:
        if call.tool_name == 'queue_idle':
            ctx.enqueue('local-idle', priority='when_idle', enqueue_id='idle-1')
        return result


async def _idle_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    r = _current()
    texts = _user_texts(messages)
    r.seen_turns.append(texts)
    if len(r.seen_turns) == 1:
        return ModelResponse(parts=[ToolCallPart('queue_idle', {})])
    if len(r.seen_turns) == 2:
        return ModelResponse(parts=[TextPart('before-idle')])
    if len(r.seen_turns) == 3:
        # Continuing via local when_idle: DBOS inbox must STILL be open!
        return ModelResponse(parts=[ToolCallPart('wait_step', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_idle_agent: Agent[None, str] = Agent(
    FunctionModel(_idle_model),
    name='dbos_inbox_when_idle',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), _EnqueueWhenIdle(), Inbox[None]()],
)


@_idle_agent.tool_plain
async def queue_idle() -> str:
    return 'queued'


_idle_agent.tool_plain(name='wait_step')(wait_step)


@DBOS.workflow()
async def when_idle_inbox_workflow() -> str:
    return (await _idle_agent.run('start')).output


# --- Nested duplicate address & error workflows ---


_nested_inner_agent: Agent[None, str] = Agent(
    FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('inner')])),
    name='dbos_inbox_nested_inner',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), Inbox[None]()],
)

_nested_distinct_inner_agent: Agent[None, str] = Agent(
    FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('inner-distinct')])),
    name='dbos_inbox_nested_distinct_inner',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), Inbox[None](address=lambda ctx: 'child')],
)


_nested_outer_agent: Agent[None, str] = Agent(
    FunctionModel(
        lambda m, i: (
            ModelResponse(parts=[ToolCallPart('call_inner', {})])
            if len(m) == 1
            else ModelResponse(parts=[TextPart('outer')])
        )
    ),
    name='dbos_inbox_nested_outer',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), Inbox[None]()],
)


@_nested_outer_agent.tool_plain
async def call_inner() -> str:
    # Nested run with a distinct address succeeds alongside the active outer run.
    assert (await _nested_distinct_inner_agent.run('distinct')).output == 'inner-distinct'
    return (await _nested_inner_agent.run('nested')).output


@DBOS.workflow()
async def nested_duplicate_address_workflow() -> str:
    return (await _nested_outer_agent.run('outer')).output


@DBOS.workflow()
async def stuck_closing_then_error_workflow(fail_now: bool = True) -> str:
    await DBOS.set_event_async(
        _state_key(None),
        {'phase': 'closing', 'run_id': 'r-dead', 'topic': _run_topic(DBOS.workflow_id or '', 'r-dead', None), 'n': 1},
    )
    if fail_now:
        raise RuntimeError('simulated crash while closing')
    r = _current()
    r.gate_started.set()
    await r.release_gate.wait()
    raise RuntimeError('simulated crash during verdict wait')


@DBOS.workflow()
async def open_then_error_workflow() -> str:
    await DBOS.set_event_async(
        _state_key(None),
        {'phase': 'open', 'run_id': 'r-open-dead', 'topic': _run_topic(DBOS.workflow_id or '', 'r-open-dead', None)},
    )
    raise RuntimeError('failed while open')


# --- Custom durable source under DBOS ---


class _DBOSCustomSource:
    async def read(
        self,
        ctx: RunContext[None],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        r = _current()
        r.source_reads.append((address, read_key, at_end))
        if read_key not in r.source_batches:
            r.source_batches[read_key] = list(r.source_queue)
            r.source_queue.clear()
        batch = r.source_batches[read_key]
        if r.crash_after_commit and batch and not r.crashed_once:
            r.crashed_once = True
            r.source_queue.append(InboxMessage(id='arrived-during-crash', content='next-turn'))
            raise _Crash
        return batch


async def _custom_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    r = _current()
    texts = _user_texts(messages)
    r.seen_turns.append(texts)
    if len(r.seen_turns) == 1:
        return ModelResponse(parts=[ToolCallPart('seed_five', {})])
    return ModelResponse(parts=[TextPart('|'.join(texts))])


_custom_agent: Agent[None, str] = Agent(
    FunctionModel(_custom_model),
    name='dbos_inbox_custom',
    deps_type=type(None),
    capabilities=[
        DBOSDurability[None](),
        Inbox[None](source=_DBOSCustomSource(), id='inbox'),
    ],
)


@_custom_agent.tool_plain
async def seed_five() -> str:
    r = _current()
    for i in range(5):
        r.source_queue.append(InboxMessage(id=f'dbos-src-{i}', content=f'item-{i}'))
    return 'seeded'


@DBOS.workflow()
async def custom_inbox_workflow(prompt: str) -> str:
    return (await _custom_agent.run(prompt)).output


@pytest.fixture(scope='module')
async def dbos_env(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[tuple[DBOS, str]]:
    url = f'sqlite:///{tmp_path_factory.mktemp("dbos") / "dbos.sqlite"}'
    config: DBOSConfig = {
        'name': 'pydantic_ai_dbos_inbox',
        'system_database_url': url,
        'enable_otlp': False,
    }
    instance = launch_dbos(config)
    try:
        yield instance, url
    finally:
        DBOS.destroy()


@pytest.fixture(scope='module')
async def dbos(dbos_env: tuple[DBOS, str]) -> AsyncGenerator[DBOS]:
    yield dbos_env[0]


@pytest.fixture(scope='module')
async def dbos_url(dbos_env: tuple[DBOS, str]) -> AsyncGenerator[str]:
    yield dbos_env[1]


@pytest.fixture(autouse=True)
async def records() -> AsyncIterator[_Records]:
    _records.append(_Records())
    yield _current()


async def test_dbos_native_mid_run_bounded_dedup_and_replay(dbos: DBOS, records: _Records) -> None:
    wf_id = f'dbos-inbox-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(native_inbox_workflow, 'start', True)
    await asyncio.wait_for(records.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    assert await send_to_run(wf_id, 'first', message_id='m1') == 'accepted'
    assert await send_to_run(wf_id, 'first-dup', message_id='m1') == 'accepted'
    assert await send_to_run(wf_id, 'second', message_id='m2') == 'accepted'
    assert await send_to_run(wf_id, 'third', message_id='m3') == 'accepted'

    records.release_tool.set()
    with pytest.raises(_Crash):
        await handle.get_result()

    # After the run closed, a new message returns 'not_running', while retrying an accepted ID returns 'accepted'.
    assert await send_to_run(wf_id, 'too-late', message_id='m-late') == 'not_running'
    assert await send_to_run(wf_id, 'first-retry', message_id='m1') == 'accepted'

    assert records.seen_turns == [
        ['start'],
        ['start', 'first', 'second'],
        ['start', 'first', 'second', 'third'],
    ]

    turns_before_resume = len(records.seen_turns)
    resumed = await DBOS.resume_workflow_async(wf_id)
    assert await resumed.get_result(polling_interval_sec=0.01) == 'start|first|second|third'
    assert len(records.seen_turns) == turns_before_resume


async def test_dbos_native_early_send_and_mid_run_crash_replay(dbos: DBOS, records: _Records) -> None:
    # Early send before Inbox opens returns 'not_running'.
    wf_id = f'dbos-early-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(native_inbox_workflow, 'start', False, True)
    await asyncio.wait_for(records.gate_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert await send_to_run(wf_id, 'too-early', message_id='e1') == 'not_running'
    records.release_gate.set()
    records.release_tool.set()
    assert await handle.get_result() == 'start'

    # Mid-run BaseException crash uses abort_run (no DBOS close steps recorded) and replays cleanly.
    _records.append(_Records(crash_mid_tool=True))
    r2 = _current()
    crash_wf_id = f'dbos-mid-crash-{uuid.uuid4()}'
    with SetWorkflowID(crash_wf_id):
        crash_handle = await DBOS.start_workflow_async(native_inbox_workflow, 'start')
    with pytest.raises(_Crash):
        await crash_handle.get_result()
    r2.release_tool.set()
    resumed = await DBOS.resume_workflow_async(crash_wf_id)
    assert await resumed.get_result(polling_interval_sec=0.01) == 'start'


async def test_dbos_native_closing_window_races_reopen_and_reject(
    dbos: DBOS, records: _Records, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.durable_exec.dbos import _inbox as dbos_inbox_mod  # pyright: ignore[reportPrivateUsage]

    # Race 1: send lands AFTER workflow writes phase='closing' and BEFORE final recv -> workflow reopens & delivers!
    records.release_tool.set()
    in_closing = asyncio.Event()
    send_committed = asyncio.Event()
    resume_closing = asyncio.Event()
    orig_recv = _DBOS_INBOX_TRANSPORT._recv_batch  # pyright: ignore[reportPrivateUsage]
    orig_send_async = DBOS.send_async
    intercepted = False

    async def _pause_before_close_recv(run: _DBOSRunState, *, max_messages: int | None) -> list[InboxMessage]:
        nonlocal intercepted
        if max_messages is None and not intercepted:
            intercepted = True
            in_closing.set()
            await resume_closing.wait()
        return await orig_recv(run, max_messages=max_messages)

    async def _signal_after_send(*args: Any, **kwargs: Any) -> Any:
        res = await orig_send_async(*args, **kwargs)
        send_committed.set()
        return res

    monkeypatch.setattr(_DBOS_INBOX_TRANSPORT, '_recv_batch', _pause_before_close_recv)
    monkeypatch.setattr(dbos_inbox_mod.DBOS, 'send_async', _signal_after_send)
    wf1 = f'dbos-race-reopen-{uuid.uuid4()}'
    with SetWorkflowID(wf1):
        h1 = await DBOS.start_workflow_async(native_inbox_workflow, 'start')
    await asyncio.wait_for(in_closing.wait(), timeout=READINESS_WAIT_TIMEOUT)

    send_task = asyncio.create_task(send_to_run(wf1, 'just-in-time', message_id='jit-1'))
    await asyncio.wait_for(send_committed.wait(), timeout=READINESS_WAIT_TIMEOUT)
    resume_closing.set()
    assert await send_task == 'accepted'
    assert await h1.get_result() == 'start|just-in-time'

    # Race 2: send lands AFTER workflow's final recv returned empty and BEFORE verdict='closed' is written -> 'not_running'!
    _records.append(_Records())
    _current().release_tool.set()
    after_empty_recv = asyncio.Event()
    send_committed.clear()
    resume_verdict = asyncio.Event()
    intercepted_2 = False

    async def _pause_after_close_recv(run: _DBOSRunState, *, max_messages: int | None) -> list[InboxMessage]:
        nonlocal intercepted_2
        res = await orig_recv(run, max_messages=max_messages)
        if max_messages is None and not intercepted_2:
            intercepted_2 = True
            after_empty_recv.set()
            await resume_verdict.wait()
        return res

    monkeypatch.setattr(_DBOS_INBOX_TRANSPORT, '_recv_batch', _pause_after_close_recv)
    wf2 = f'dbos-race-reject-{uuid.uuid4()}'
    with SetWorkflowID(wf2):
        h2 = await DBOS.start_workflow_async(native_inbox_workflow, 'start')
    await asyncio.wait_for(after_empty_recv.wait(), timeout=READINESS_WAIT_TIMEOUT)

    send_task_2 = asyncio.create_task(send_to_run(wf2, 'missed-window', message_id='miss-1'))
    await asyncio.wait_for(send_committed.wait(), timeout=READINESS_WAIT_TIMEOUT)
    resume_verdict.set()
    assert await send_task_2 == 'not_running'
    assert await h2.get_result() == 'start'

    # Race 3: workflow closes completely between sender's first state read and second state read (same run_id,
    # phase=='closed') -> sender sees phase=='closed' and returns 'not_running' without waiting for a verdict.
    monkeypatch.setattr(_DBOS_INBOX_TRANSPORT, '_recv_batch', orig_recv)
    _records.append(_Records())
    r3 = _current()
    wf3 = f'dbos-race-closed-{uuid.uuid4()}'
    with SetWorkflowID(wf3):
        h3 = await DBOS.start_workflow_async(native_inbox_workflow, 'start')
    await asyncio.wait_for(r3.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    async def _finish_before_second_read(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(dbos_inbox_mod.DBOS, 'send_async', orig_send_async)
        r3.release_tool.set()
        assert await h3.get_result() == 'start'
        return await orig_send_async(*args, **kwargs)

    monkeypatch.setattr(dbos_inbox_mod.DBOS, 'send_async', _finish_before_second_read)
    assert await send_to_run(wf3, 'after-close-mid-send', message_id='late-mid-1') == 'not_running'


async def test_dbos_native_sequential_runs_isolation_and_closed_key_fallback(
    dbos: DBOS, records: _Records, monkeypatch: pytest.MonkeyPatch
) -> None:
    r1_start, r1_rel = asyncio.Event(), asyncio.Event()
    r2_start, r2_rel = asyncio.Event(), asyncio.Event()
    records.sequential_gates = [(r1_start, r1_rel), (r2_start, r2_rel)]

    wf_id = f'dbos-seq-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(sequential_inbox_workflow)
    await asyncio.wait_for(r1_start.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert await send_to_run(wf_id, 'for-run1', message_id='s1') == 'accepted'

    # Simulate sender reading Run 1's state, then Run 1 closes and Run 2 opens BEFORE sender's second read ->
    # sender falls back to `_closed_key(run1, address)` returning 'not_running', and message never leaks into Run 2!
    from pydantic_ai.durable_exec.dbos import _inbox as dbos_inbox_mod  # pyright: ignore[reportPrivateUsage]

    orig_send_async = DBOS.send_async

    async def _advance_to_run2(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(dbos_inbox_mod.DBOS, 'send_async', orig_send_async)
        r1_rel.set()
        await asyncio.wait_for(r2_start.wait(), timeout=READINESS_WAIT_TIMEOUT)
        return await orig_send_async(*args, **kwargs)

    monkeypatch.setattr(dbos_inbox_mod.DBOS, 'send_async', _advance_to_run2)
    assert await send_to_run(wf_id, 'stray-for-run1', message_id='stray-1') == 'not_running'

    assert await send_to_run(wf_id, 'for-run2', message_id='s2') == 'accepted'
    r2_rel.set()
    assert await handle.get_result() == ['run1|for-run1', 'run2|for-run2']


async def test_dbos_native_deferred_pause_stream_and_when_idle_continuation(dbos: DBOS, records: _Records) -> None:
    # Deferred pause drains accepted messages into paused history and closes cleanly.
    pause_wf = f'dbos-pause-{uuid.uuid4()}'
    with SetWorkflowID(pause_wf):
        pause_handle = await DBOS.start_workflow_async(deferred_pause_inbox_workflow)
    await asyncio.wait_for(records.gate_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert await send_to_run(pause_wf, 'cancel-that', message_id='p1') == 'accepted'
    records.release_gate.set()
    assert await pause_handle.get_result() == ['go', 'cancel-that']
    assert await send_to_run(pause_wf, 'after-pause', message_id='p2') == 'not_running'

    # Stream exit drains accepted messages into pending_messages and closes cleanly.
    _records.append(_Records())
    r_stream = _current()
    stream_wf = f'dbos-stream-{uuid.uuid4()}'
    with SetWorkflowID(stream_wf):
        stream_handle = await DBOS.start_workflow_async(stream_exit_inbox_workflow)
    await asyncio.wait_for(r_stream.gate_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert await send_to_run(stream_wf, 'mid-stream', message_id='st1') == 'accepted'
    r_stream.release_gate.set()
    assert await stream_handle.get_result() == 'streamed-done'
    assert r_stream.stream_pending == ['mid-stream']
    assert await send_to_run(stream_wf, 'after-stream', message_id='st2') == 'not_running'

    # Local `when_idle` continues the run WITHOUT closing DBOS inbox early.
    _records.append(_Records())
    r_idle = _current()
    idle_wf = f'dbos-idle-{uuid.uuid4()}'
    with SetWorkflowID(idle_wf):
        idle_handle = await DBOS.start_workflow_async(when_idle_inbox_workflow)
    await asyncio.wait_for(r_idle.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert await send_to_run(idle_wf, 'during-idle-turn', message_id='wi1') == 'accepted'
    r_idle.release_tool.set()
    assert await idle_handle.get_result() == 'start|local-idle|during-idle-turn'


async def test_dbos_native_address_client_unambiguous_keys_and_malformed_payload(
    dbos: DBOS, dbos_url: str, records: _Records
) -> None:
    wf_id = f'dbos-addr-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(addressed_inbox_workflow, 'start')
    await asyncio.wait_for(records.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert records.captured_run_id is not None

    # Inject 20 malformed payloads AHEAD of the valid message with max_per_read=1:
    # mid-run reads hit the 17-skip cap (returning empty) while `close_if_empty` drains past the remaining
    # malformed rows and still delivers the valid message instead of closing and stranding it!
    topic = _run_topic(wf_id, records.captured_run_id, 'a:b')
    for i in range(20):
        await DBOS.send_async(wf_id, {'not': f'valid-{i}'}, topic)
    # Distinct `(address, message_id)` pairs with overlapping colons do not collide.
    client = DBOSClient(system_database_url=dbos_url)
    try:
        assert await send_to_run(wf_id, 'other-topic', message_id='b:c', address='a', client=client) == 'not_running'
        assert await send_to_run(wf_id, 'valid-from-client', message_id='c', address='a:b', client=client) == 'accepted'
    finally:
        client.destroy()
    await DBOS.send_async(wf_id, {'id': 'c', 'text': 'raw-duplicate'}, topic)

    records.release_tool.set()
    with pytest.warns(UserWarning, match='malformed DBOS inbox payload'):
        result = await handle.get_result()
    assert result == 'start|valid-from-client'


async def test_dbos_native_duplicate_address_terminal_failures_and_timeout(
    dbos: DBOS, dbos_url: str, records: _Records, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.durable_exec.dbos import _inbox as dbos_inbox_mod  # pyright: ignore[reportPrivateUsage]

    # Nested Inbox runs in the same workflow sharing the same address raise UserError.
    nested_wf = f'dbos-nested-{uuid.uuid4()}'
    with SetWorkflowID(nested_wf), pytest.raises(UserError, match='already uses the same address'):
        await nested_duplicate_address_workflow()

    # Workflow that failed while phase='open' returns 'not_running'.
    open_dead_wf = f'dbos-open-dead-{uuid.uuid4()}'
    with SetWorkflowID(open_dead_wf), pytest.raises(RuntimeError, match='failed while open'):
        await open_then_error_workflow()
    assert await send_to_run(open_dead_wf, 'after-crash', message_id='d1') == 'not_running'

    # Workflow that failed while phase='closing' returns 'not_running' (both before and during verdict wait).
    close_dead_wf = f'dbos-close-dead-{uuid.uuid4()}'
    with SetWorkflowID(close_dead_wf), pytest.raises(RuntimeError, match='simulated crash while closing'):
        await stuck_closing_then_error_workflow(True)
    assert await send_to_run(close_dead_wf, 'after-close-crash', message_id='d2') == 'not_running'

    # Workflow that crashes while sender is actively polling for verdict returns 'not_running' instead of hanging.
    wait_dead_wf = f'dbos-wait-dead-{uuid.uuid4()}'
    with SetWorkflowID(wait_dead_wf):
        wait_handle = await DBOS.start_workflow_async(stuck_closing_then_error_workflow, False)
    await asyncio.wait_for(records.gate_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    # First verify TimeoutError fires when verdict is not published within timeout_seconds.
    with pytest.raises(TimeoutError, match='Timed out waiting'):
        await send_to_run(wait_dead_wf, 'will-timeout', message_id='t1', timeout_seconds=0.05)

    # Now let the workflow fail while sender is polling -> returns 'not_running'.
    polling_verdict = asyncio.Event()
    orig_get_event = dbos_inbox_mod._get_event  # pyright: ignore[reportPrivateUsage]

    async def _signal_on_verdict_poll(
        workflow_id: str, key: str, timeout_seconds: float, *, client: DBOSClient | None
    ) -> Any:
        if key.startswith(_VERDICT_PREFIX):
            polling_verdict.set()
        return await orig_get_event(workflow_id, key, timeout_seconds, client=client)

    monkeypatch.setattr(dbos_inbox_mod, '_get_event', _signal_on_verdict_poll)
    poll_task = asyncio.create_task(send_to_run(wait_dead_wf, 'during-crash', message_id='t2', timeout_seconds=5.0))
    await asyncio.wait_for(polling_verdict.wait(), timeout=READINESS_WAIT_TIMEOUT)
    records.release_gate.set()
    with pytest.raises(RuntimeError, match='simulated crash during verdict wait'):
        await wait_handle.get_result()
    assert await poll_task == 'not_running'

    # Client-side validation & missing workflow check.
    client = DBOSClient(system_database_url=dbos_url)
    try:
        assert await send_to_run(open_dead_wf, 'via-client', message_id='dc1', client=client) == 'not_running'
    finally:
        client.destroy()


_multi_addr_agent: Agent[None, str] = Agent(
    FunctionModel(_native_model),
    name='dbos_inbox_multi_addr',
    deps_type=type(None),
    capabilities=[
        DBOSDurability[None](),
        Inbox[None](address=lambda ctx: 'room-a', id='inbox-a'),
        Inbox[None](address=lambda ctx: 'room-b', id='inbox-b'),
    ],
)
_multi_addr_agent.tool_plain(name='wait_step')(wait_step)


@DBOS.workflow()
async def multi_address_inbox_workflow(prompt: str) -> str:
    return (await _multi_addr_agent.run(prompt)).output


@DBOS.workflow()
async def reopen_transport_workflow() -> str:
    wf_id = DBOS.workflow_id
    assert wf_id is not None
    transport = DBOSInboxTransport()
    await transport.open_run('r-reopen', address=None)
    # Calling reopen_run while already open is a no-op.
    await transport.reopen_run('r-reopen', address=None)
    assert await transport.close_if_empty('r-reopen', address=None) == ()
    # Calling close_if_empty / read while closed is a no-op.
    assert await transport.read('r-reopen', address=None, max_messages=5, at_end=False) == ()
    assert await transport.close_if_empty('r-reopen', address=None) == ()
    # Simulate a racing sender whose payload landed on generation 0 after close (and received 'not_running').
    await DBOS.send_async(
        wf_id,
        {'id': 'rejected-gen0', 'text': 'must-not-deliver'},
        _run_topic(wf_id, 'r-reopen', None),
    )
    # Reopen rotates to generation 1 so generation 0's rejected payload is never delivered.
    await transport.reopen_run('r-reopen', address=None)
    assert await transport.read('r-reopen', address=None, max_messages=5, at_end=False) == []
    # New sends target generation 1 and are accepted & delivered.
    assert await send_to_run(wf_id, 'after-reopen', message_id='gen1-msg') == 'accepted'
    delivered = await transport.read('r-reopen', address=None, max_messages=5, at_end=False)
    assert [m.content for m in delivered] == ['after-reopen']
    assert await transport.drain_on_pause('r-reopen', address=None) == []
    return 'reopened-ok'


async def test_dbos_native_multi_address_in_same_run(dbos: DBOS, records: _Records) -> None:
    wf_id = f'dbos-multi-addr-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(multi_address_inbox_workflow, 'start')
    await asyncio.wait_for(records.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    assert await send_to_run(wf_id, 'for-a', message_id='ma', address='room-a') == 'accepted'
    assert await send_to_run(wf_id, 'for-b', message_id='mb', address='room-b') == 'accepted'
    records.release_tool.set()
    assert await handle.get_result() == 'start|for-a|for-b'


async def test_dbos_native_validation_and_missing_workflow(dbos: DBOS) -> None:
    transport = DBOSInboxTransport()
    assert await transport.read('r1', address=None, max_messages=5, at_end=False) == ()
    assert await transport.close_if_empty('r1', address=None) == ()
    await transport.reopen_run('r1', address=None)
    assert await transport.drain_on_pause('r1', address=None) == ()
    transport.abort_run('r1', address=None)

    wf_reopen = f'dbos-reopen-{uuid.uuid4()}'
    with SetWorkflowID(wf_reopen):
        assert await reopen_transport_workflow() == 'reopened-ok'

    with pytest.raises(UserError, match='non-empty string'):
        await send_to_run('any-wf', 'hi', message_id='')
    with pytest.raises(UserError, match='non-empty string'):
        await send_to_run('any-wf', '', message_id='m1')
    with pytest.raises(UserError, match='must be positive'):
        await send_to_run('any-wf', 'hi', message_id='m1', timeout_seconds=0)
    with pytest.raises(DBOSNonExistentWorkflowError):
        await send_to_run(f'missing-{uuid.uuid4()}', 'hi', message_id='m1')


async def test_dbos_custom_source_one_step_and_crash_retry_idempotency(dbos: DBOS, records: _Records) -> None:
    records.crash_after_commit = True
    wf_id = f'dbos-custom-{uuid.uuid4()}'
    with SetWorkflowID(wf_id), pytest.raises(_Crash):
        await custom_inbox_workflow('start')

    resumed = await DBOS.resume_workflow_async(wf_id)
    result = await resumed.get_result(polling_interval_sec=0.01)
    assert result == 'start|item-0|item-1|item-2|item-3|item-4|next-turn'

    steps = [step['function_name'] for step in await DBOS.list_workflow_steps_async(wf_id)]
    assert 'DBOS.recv' not in steps
    read_steps = [name for name in steps if 'inbox' in name and name.endswith('read')]
    assert len(read_steps) == 5, f'unexpected steps: {steps}'
