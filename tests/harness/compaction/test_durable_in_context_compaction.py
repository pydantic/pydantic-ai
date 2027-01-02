"""`InContextCompaction` under DBOS: its record request is the run's model step, which a replay reads back.

Core builds the model the record request is sent with from the run's prepared model, which durability wrapped, so
the request is recorded like the run's own, and the cancellation of a suspended record is recorded too.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterable, AsyncIterator, Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import InContextCompaction
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY),
]

SUMMARY = 'The user asked the assistant to explore the repository, which it did.'

_record_requests: list[str] = []
"""The first prompt of each record request the model answered."""
_cancelled: list[ModelResponse] = []
"""The suspended records the model cancelled."""


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_in_context_compaction',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


def _history(prompt: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)]),
        ModelResponse(parts=[TextPart('explored the repository ' * 50)]),
    ]


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer the record request with a record, or a suspended one when the history starts with `suspend`."""
    last = messages[-1].parts[-1]
    if not (isinstance(last, UserPromptPart) and '<compaction>' in str(last.content)):
        return ModelResponse(parts=[TextPart('done')])
    first = messages[0].parts[0]
    assert isinstance(first, UserPromptPart) and isinstance(first.content, str)
    _record_requests.append(first.content)
    if first.content == 'suspend':
        return ModelResponse(parts=[TextPart(f'<summary>{SUMMARY}</summary>')], state='suspended')
    return ModelResponse(parts=[TextPart(f'<summary>{SUMMARY}</summary>')])


class _CancellingModel(FunctionModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        _cancelled.append(response)


_agent: Agent[None, str] = Agent(
    _CancellingModel(_respond, model_name='in_context'),
    name='durable_in_context',
    deps_type=type(None),
    capabilities=[CompactionThreshold(tokens=1), InContextCompaction[None](id=None), DBOSDurability[None]()],
)


@DBOS.workflow(name='durable_in_context')
async def _workflow(prompt: str) -> str:
    return (await _agent.run('continue', message_history=_history(prompt))).all_messages_json().decode()


def _summaries(messages_json: str) -> list[str | None]:
    return [
        part.content
        for message in ModelMessagesTypeAdapter.validate_json(messages_json)
        for part in message.parts
        if isinstance(part, CompactionPart)
    ]


def _contents(messages_json: str) -> list[list[tuple[str, object]]]:
    """Each message's parts, by kind and content, without the timestamps a fork's run stamps anew."""
    return [
        [(part.part_kind, getattr(part, 'content', None)) for part in message.parts]
        for message in ModelMessagesTypeAdapter.validate_json(messages_json)
    ]


async def _steps(dbos: DBOS, workflow_id: str) -> list[tuple[int, str, str]]:
    return [
        (step['function_id'], step['function_name'], str(step['output']))
        for step in await dbos.list_workflow_steps_async(workflow_id)
    ]


async def test_dbos_records_the_record_request_and_replays_it(dbos: DBOS) -> None:
    _record_requests.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        compacted = await _workflow('explore')

    assert _summaries(compacted) == [SUMMARY]
    assert _record_requests == ['explore']
    # The record request is the run's first model step, then the compacted-size patch marker, then the request it
    # compacted for.
    steps = await _steps(dbos, workflow_id)
    assert [name for _, name, _ in steps] == [
        'durable_in_context__model.request',
        'DBOS.patch-pydantic_ai:compacted_size',
        'durable_in_context__model.request',
    ]
    assert SUMMARY in steps[0][2]

    # A fork after the last step reads every model step back from the journal: the model isn't asked again.
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1][0] + 1)
    assert _contents(await fork.get_result()) == _contents(compacted)
    assert _record_requests == ['explore']


async def test_dbos_records_the_cancellation_of_a_suspended_record(dbos: DBOS) -> None:
    _record_requests.clear()
    _cancelled.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        uncompacted = await _workflow('suspend')

    assert _summaries(uncompacted) == []
    assert _record_requests == ['suspend']
    assert [response.state for response in _cancelled] == ['suspended']
    steps = await _steps(dbos, workflow_id)
    assert [name for _, name, _ in steps] == [
        'durable_in_context__model.request',
        'durable_in_context__model.cancel_suspended_response',
        'durable_in_context__model.request',
    ]

    fork = await dbos.fork_workflow_async(workflow_id, steps[-1][0] + 1)
    assert _contents(await fork.get_result()) == _contents(uncompacted)
    assert _record_requests == ['suspend']
    assert len(_cancelled) == 1


_previews: list[str] = []
_answers: list[str] = []


async def _stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    last = messages[-1].parts[-1]
    if isinstance(last, UserPromptPart) and '<compaction>' in str(last.content):
        assert info.model_settings and info.model_settings.get('max_tokens') == 3000
        yield f'<summary>{SUMMARY}</summary>'
    else:
        assert not info.model_settings or 'max_tokens' not in info.model_settings
        yield 'done'


async def _preview(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in events:
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            _previews.append(event.part.content)


async def _answer(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in events:
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            _answers.append(event.part.content)


_streaming_agent = Agent(
    FunctionModel(stream_function=_stream, model_name='streaming_record'),
    name='streaming_record',
    deps_type=type(None),
    capabilities=[
        InContextCompaction[None](event_stream_handler=_preview, model_settings={'max_tokens': 3000}),
        DBOSDurability[None](event_stream_handler=_answer),
    ],
)


@DBOS.workflow(name='streaming_record')
async def _streaming_workflow() -> str:
    history = _history('explore')
    # The recorded window leaves less space than the history needs after reserving the record and its instruction.
    history[-1].metadata = {'__pydantic_ai__': {'context_window': {'model_name': 'streaming_record', 'tokens': 3400}}}
    result = await _streaming_agent.run('continue', message_history=history)
    assert result.usage.requests == 2
    return result.all_messages_json().decode()


async def test_dbos_replays_the_validated_history_without_repeating_the_preview(dbos: DBOS) -> None:
    _previews.clear()
    _answers.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        compacted = await _streaming_workflow()

    assert _summaries(compacted) == [SUMMARY]
    steps = await _steps(dbos, workflow_id)
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1][0] + 1)
    assert _contents(await fork.get_result()) == _contents(compacted)
    assert _previews == [f'<summary>{SUMMARY}</summary>']
    assert _answers == ['done']
