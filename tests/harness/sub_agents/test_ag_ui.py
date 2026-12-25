"""`SubAgentsAGUIAdapter` sends each delegation's start and end to the client."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, CapabilityEvent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolUIVisibility
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationStartedEvent,
    SubAgent,
    SubAgents,
    TaskControl,
)

from ...conftest import IsSameStr, try_import

with try_import() as imports_successful:
    from ag_ui.core import RunAgentInput, UserMessage

    from pydantic_ai_harness.sub_agents.ag_ui import SubAgentsAGUIAdapter, SubAgentsAGUIEventStream

pytestmark = pytest.mark.skipif(not imports_successful(), reason='ag-ui-protocol 1.0 not installed')


def _run_input(protocol_version: str | None = '1.0') -> RunAgentInput:
    return RunAgentInput(
        thread_id='t',
        run_id='r',
        state=None,
        messages=[UserMessage(id='m', content='go')],
        tools=[],
        context=[],
        forwarded_props=None,
        protocol_version=protocol_version,
    )


async def _delegate(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
    if len(messages) == 1:
        args = json.dumps({'agent_name': 'worker', 'task': 'secret task'})
        yield {0: DeltaToolCall(name='delegate_task', json_args=args, tool_call_id='call')}
    else:
        yield 'all done'


async def _events(
    worker: Agent[object, str],
    protocol_version: str | None = '1.0',
    *,
    default_ui_visibility: ToolUIVisibility = 'public',
    task_control: TaskControl | None = None,
) -> list[dict[str, Any]]:
    agent = Agent(
        FunctionModel(stream_function=_delegate),
        capabilities=[SubAgents(agents=[SubAgent(worker, contain_errors=True)], task_control=task_control)],
    )
    adapter = SubAgentsAGUIAdapter(
        agent=agent,
        run_input=_run_input(protocol_version),
        default_ui_visibility=default_ui_visibility,
        manage_message_history='server',
    )
    return [json.loads(event.removeprefix('data: ')) async for event in adapter.encode_stream(adapter.run_stream())]


def _subagent_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in event.items() if key != 'timestamp'}
        for event in events
        if event['type'].startswith('SUBAGENT_')
    ]


async def test_a_delegation_is_sent_between_its_tool_call_and_result() -> None:
    events = await _events(Agent(TestModel(custom_output_text='W'), name='worker'))

    types = [event['type'] for event in events]
    start = types.index('SUBAGENT_STARTED')
    assert types[start - 1 : start + 3] == [
        'TOOL_CALL_END',
        'SUBAGENT_STARTED',
        'SUBAGENT_FINISHED',
        'TOOL_CALL_RESULT',
    ]
    assert _subagent_events(events) == snapshot(
        [
            {
                'type': 'SUBAGENT_STARTED',
                'subagentRunId': (subagent_run_id := IsSameStr()),
                'name': 'worker',
                'parentToolCallId': 'call',
            },
            {'type': 'SUBAGENT_FINISHED', 'subagentRunId': subagent_run_id},
        ]
    )


async def test_a_failed_delegation_is_sent_as_an_error_without_its_output() -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise UnexpectedModelBehavior('secret failure')

    events = _subagent_events(await _events(Agent(FunctionModel(fail), name='worker')))

    assert [event['type'] for event in events] == ['SUBAGENT_STARTED', 'SUBAGENT_ERROR']
    assert events[1]['code'] == 'failed'
    assert 'secret' not in json.dumps(events)


async def test_a_client_before_1_0_gets_no_subagent_events() -> None:
    assert _subagent_events(await _events(Agent(TestModel(), name='worker'), protocol_version=None)) == []


@pytest.mark.parametrize('task_control', [None, TaskControl()], ids=['call', 'task'])
async def test_a_private_delegation_is_not_sent(task_control: TaskControl | None) -> None:
    worker = Agent(TestModel(), name='worker')
    shown = await _events(worker, task_control=task_control)
    hidden = await _events(worker, task_control=task_control, default_ui_visibility='private')
    assert _subagent_events(shown)
    assert _subagent_events(hidden) == []


async def test_a_task_under_one_that_was_not_sent_is_left_out() -> None:
    assert await _transform(_started('child', parent='unsent')) == []


async def test_an_error_does_not_name_the_model() -> None:
    finished = _finished('a')
    finished.outcome = 'error'
    finished.error_summary = 'Authentication failed on secret:model.'
    _, end = await _transform(_started('a'), finished)
    assert end['message'] == "The sub-agent ended with outcome 'error'."


def _started(task_id: str | None, *, parent: str | None = None, call: str | None = 'call') -> DelegationStartedEvent:
    return DelegationStartedEvent(
        agent_name='worker',
        task='t',
        truncated=False,
        model=None,
        task_id=task_id,
        parent_task_id=parent,
        tool_call_id=call,
    )


def _finished(task_id: str | None, *, call: str | None = 'call') -> DelegationFinishedEvent:
    return DelegationFinishedEvent(
        agent_name='worker',
        outcome='ok',
        output='',
        truncated=False,
        usage=None,
        duration_ms=1,
        task_id=task_id,
        tool_call_id=call,
    )


async def _transform(*events: CapabilityEvent, cancelled: bool = False) -> list[dict[str, Any]]:
    """The `SUBAGENT_*` events sent for capability events a real run can't be made to emit on cue."""
    stream = SubAgentsAGUIEventStream[object, str](_run_input())
    sent = [ag_ui_event for event in events async for ag_ui_event in stream.handle_event(event)]
    stream._cancelled_run = cancelled  # pyright: ignore[reportPrivateUsage]
    sent += [event async for event in stream.after_stream()]
    dumped = [event.model_dump(mode='json', by_alias=True, exclude_none=True) for event in sent]
    assert dumped[-1]['type'] == 'RUN_FINISHED'
    return _subagent_events(dumped)


async def test_a_repeated_id_gets_a_new_subagent_run_id() -> None:
    """A client rejects a `subagentRunId` that starts twice in a run."""
    events = await _transform(_started(None), _finished(None), _started(None), _finished(None))
    first, first_end, second, second_end = [event['subagentRunId'] for event in events]
    assert first == first_end
    assert second == second_end
    assert first != second


async def test_a_nested_task_names_its_parent_and_open_tasks_are_closed() -> None:
    parent, child, *closed = await _transform(_started('a'), _started('b', parent='a'))
    assert child['parentSubagentRunId'] == parent['subagentRunId']
    assert closed == [
        {'type': 'SUBAGENT_FINISHED', 'subagentRunId': event['subagentRunId'], 'outcome': {'type': 'suspended'}}
        for event in (parent, child)
    ]


async def test_a_cancelled_run_closes_its_delegation_as_an_error() -> None:
    start, end = await _transform(_started(None), cancelled=True)
    assert end == {
        'type': 'SUBAGENT_ERROR',
        'subagentRunId': start['subagentRunId'],
        'message': 'The run was cancelled.',
        'code': 'cancelled',
    }


async def test_a_failed_run_sends_nothing_after_its_error() -> None:
    """`RUN_ERROR` ends the stream, so a delegation still open isn't closed after it."""
    stream = SubAgentsAGUIEventStream[object, str](_run_input())
    started = [event.type.value async for event in stream.handle_event(_started(None))]
    failed = [event.type.value async for event in stream.on_error(ValueError('boom'))]
    assert started == ['SUBAGENT_STARTED']
    assert failed == ['RUN_ERROR']
    assert [event async for event in stream.after_stream()] == []


async def test_an_event_without_a_matching_start_or_id_is_left_out() -> None:
    assert await _transform(_started(None, call=None), _finished('unknown')) == []
