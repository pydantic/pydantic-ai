"""Tests for `IncomingMessages` and `send_to_run` under DBOS durable execution."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import IncomingMessage, IncomingMessages
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytest.importorskip('dbos')

from dbos import DBOS, DBOSClient, DBOSConfig, SetWorkflowID
from dbos._error import DBOSNonExistentWorkflowError

from pydantic_ai.durable_exec.dbos import DBOSDurability, send_to_run
from pydantic_ai.durable_exec.dbos._incoming_messages import (
    _TOPIC_PREFIX,  # pyright: ignore[reportPrivateUsage]
    DBOSIncomingMessageTransport,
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
    seen_turns: list[list[str]] = field(default_factory=list[list[str]])
    source_reads: list[tuple[str, str, bool]] = field(default_factory=list[tuple[str, str, bool]])
    source_batches: dict[str, list[IncomingMessage]] = field(default_factory=dict[str, list[IncomingMessage]])
    source_queue: list[IncomingMessage] = field(default_factory=list[IncomingMessage])
    crash_after_commit: bool = False
    crashed_once: bool = False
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
    name='dbos_incoming_native',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), IncomingMessages[None](max_per_read=2)],
)


@_native_agent.tool_plain
async def wait_step() -> str:
    r = _current()
    r.tool_started.set()
    await r.release_tool.wait()
    return 'done'


@DBOS.workflow()
async def native_incoming_workflow(prompt: str, crash_after_run: bool = False) -> str:
    output = (await _native_agent.run(prompt)).output
    if crash_after_run:
        r = _current()
        r.wf_attempts += 1
        if r.wf_attempts == 1:
            raise _Crash
    return output


# --- Custom address DBOS native agent ---


_addressed_agent: Agent[None, str] = Agent(
    FunctionModel(_native_model),
    name='dbos_incoming_addressed',
    deps_type=type(None),
    capabilities=[DBOSDurability[None](), IncomingMessages[None](address=lambda ctx: 'a:b', max_per_read=1)],
)
_addressed_agent.tool_plain(name='wait_step')(wait_step)


@DBOS.workflow()
async def addressed_incoming_workflow(prompt: str) -> str:
    return (await _addressed_agent.run(prompt)).output


# --- Custom durable source under DBOS ---


class _DBOSCustomSource:
    async def read(
        self,
        ctx: RunContext[None],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[IncomingMessage]:
        r = _current()
        r.source_reads.append((address, read_key, at_end))
        if read_key not in r.source_batches:
            r.source_batches[read_key] = list(r.source_queue)
            r.source_queue.clear()
        batch = r.source_batches[read_key]
        if r.crash_after_commit and batch and not r.crashed_once:
            r.crashed_once = True
            r.source_queue.append(IncomingMessage(id='arrived-during-crash', content='next-turn'))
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
    name='dbos_incoming_custom',
    deps_type=type(None),
    capabilities=[
        DBOSDurability[None](),
        IncomingMessages[None](source=_DBOSCustomSource(), id='incoming-messages'),
    ],
)


@_custom_agent.tool_plain
async def seed_five() -> str:
    r = _current()
    for i in range(5):
        r.source_queue.append(IncomingMessage(id=f'dbos-src-{i}', content=f'item-{i}'))
    return 'seeded'


@DBOS.workflow()
async def custom_incoming_workflow(prompt: str) -> str:
    return (await _custom_agent.run(prompt)).output


@pytest.fixture(scope='module')
async def dbos_env(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[tuple[DBOS, str]]:
    url = f'sqlite:///{tmp_path_factory.mktemp("dbos") / "dbos.sqlite"}'
    config: DBOSConfig = {
        'name': 'pydantic_ai_dbos_incoming_messages',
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
    wf_id = f'dbos-incoming-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(native_incoming_workflow, 'start', True)
    await asyncio.wait_for(records.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    await send_to_run(wf_id, 'first', message_id='m1')
    await send_to_run(wf_id, 'first-dup', message_id='m1')
    await send_to_run(wf_id, 'second', message_id='m2')
    await send_to_run(wf_id, 'third', message_id='m3')

    records.release_tool.set()
    with pytest.raises(_Crash):
        await handle.get_result()

    assert records.seen_turns == [
        ['start'],
        ['start', 'first', 'second'],
        ['start', 'first', 'second', 'third'],
    ]

    turns_before_resume = len(records.seen_turns)
    resumed = await DBOS.resume_workflow_async(wf_id)
    assert await resumed.get_result(polling_interval_sec=0.01) == 'start|first|second|third'
    assert len(records.seen_turns) == turns_before_resume


async def test_dbos_native_address_client_unambiguous_keys_and_malformed_payload(
    dbos: DBOS, dbos_url: str, records: _Records
) -> None:
    wf_id = f'dbos-addr-{uuid.uuid4()}'
    with SetWorkflowID(wf_id):
        handle = await DBOS.start_workflow_async(addressed_incoming_workflow, 'start')
    await asyncio.wait_for(records.tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    # Inject a stray malformed payload AHEAD of the valid message with max_per_read=1:
    # malformed payload warns and skips without starving the valid message!
    await DBOS.send_async(wf_id, {'not': 'valid'}, f'{_TOPIC_PREFIX}:a:b')
    # Distinct `(address, message_id)` pairs with overlapping colons do not collide on idempotency key.
    client = DBOSClient(system_database_url=dbos_url)
    try:
        await send_to_run(wf_id, 'other-topic', message_id='b:c', address='a', client=client)
        await send_to_run(wf_id, 'valid-from-client', message_id='c', address='a:b', client=client)
    finally:
        client.destroy()

    records.release_tool.set()
    with pytest.warns(UserWarning, match='malformed DBOS incoming message payload'):
        result = await handle.get_result()
    assert result == 'start|valid-from-client'


async def test_dbos_native_validation_and_missing_workflow(dbos: DBOS) -> None:
    assert DBOSIncomingMessageTransport().drain_on_pause('r1', address=None) == ()
    with pytest.raises(UserError, match='non-empty string'):
        await send_to_run('any-wf', 'hi', message_id='')
    with pytest.raises(UserError, match='non-empty string'):
        await send_to_run('any-wf', '', message_id='m1')
    with pytest.raises(DBOSNonExistentWorkflowError):
        await send_to_run(f'missing-{uuid.uuid4()}', 'hi', message_id='m1')


async def test_dbos_custom_source_one_step_and_crash_retry_idempotency(dbos: DBOS, records: _Records) -> None:
    records.crash_after_commit = True
    wf_id = f'dbos-custom-{uuid.uuid4()}'
    with SetWorkflowID(wf_id), pytest.raises(_Crash):
        await custom_incoming_workflow('start')

    resumed = await DBOS.resume_workflow_async(wf_id)
    result = await resumed.get_result(polling_interval_sec=0.01)
    assert result == 'start|item-0|item-1|item-2|item-3|item-4|next-turn'

    steps = [step['function_name'] for step in await DBOS.list_workflow_steps_async(wf_id)]
    assert 'DBOS.recv' not in steps
    read_steps = [name for name in steps if 'incoming-messages' in name and name.endswith('read')]
    assert len(read_steps) == 5, f'unexpected steps: {steps}'
