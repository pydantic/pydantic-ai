"""Waiting for a decision inside a Temporal workflow, with `HandleDeferredToolCalls`.

The run calls the handler with a token that names the workflow, in an activity whose result the history
records: the capability's own activity when the handler has an `id`, and a local activity when it has none. When the handler answers, the run continues. Otherwise the workflow waits until a test resolves the
token with `resolve_external_event` or `fail_external_event`, which signal the workflow, or the
timeout elapses, which Temporal's time-skipping test server fast-forwards to.
"""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import anyio
import pytest
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls, Instrumentation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai.ui import NativeEvent
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.temporal_utils import temporal_dev_server_cache_dir

try:
    from temporalio import workflow
    from temporalio.api.enums.v1 import EventType
    from temporalio.api.history.v1 import MarkerRecordedEventAttributes
    from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker, WorkflowRunner
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import (
        AgentEventStream,
        AgentPlugin,
        PydanticAIPlugin,
        TemporalDurability,
        fail_external_event,
        resolve_external_event,
    )
    from pydantic_ai.durable_exec.temporal._external_events import (
        _ASK_OPERATION_PATCH,  # pyright: ignore[reportPrivateUsage]
    )

    from .main_recorded_wait import (
        MAIN_RECORDED_WAIT_HISTORY,
        MAIN_RECORDED_WAIT_WORKFLOW_ID,
        MainRecordedWaitWorkflow,
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

pytestmark = [pytest.mark.xdist_group(name='temporal-external-events')]

ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
)


@dataclass
class Records:
    """What the agents' functions did in the current test, as the worker's copy of this module saw it."""

    send_token: MemoryObjectSendStream[str]
    """Each token `ask` hands on, for the test to receive as the approver would."""
    receive_token: MemoryObjectReceiveStream[str]
    tokens: list[str] = field(default_factory=list[str])
    asked_about: list[list[str]] = field(default_factory=list[list[str]])
    deleted: list[str] = field(default_factory=list[str])
    ran_on: list[object] = field(default_factory=list[object])
    """The agent each handler call saw on its context, as the worker's copy of this module saw it."""
    handler_calls: int = 0
    model_calls: int = 0
    log: list[str] = field(default_factory=list[str])
    """What the model and the run's in-flight work did, in order."""


_records: list[Records] = []


def _current() -> Records:
    return _records[-1]


def _delete_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _current().model_calls += 1
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(f'{returned.outcome}: {returned.content}')])


async def _hand_on(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
    records = _current()
    records.tokens.append(token)
    records.asked_about.append([call.tool_call_id for call in requests.approvals])
    records.send_token.send_nowait(token)


async def _hand_on_from_worker(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
    """Fails unless it is the worker's copy of this module that runs it, since only that copy has the test's records."""
    _current().ran_on.append(ctx.agent)
    await _hand_on(ctx, requests, token)


def _delete(path: str) -> str:
    _current().deleted.append(path)
    return f'deleted {path}'


_approvals_agent = Agent(
    FunctionModel(_delete_then_report),
    name='temporal_approvals',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(minutes=30)),
    ],
)
_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class ApprovalsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _approvals_agent.run(prompt)).output


def _delete_twice_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returned) < 2:
        path = 'ab'[len(returned)] + '.txt'
        return ModelResponse(parts=[ToolCallPart('delete', {'path': path}, tool_call_id=f'call-{path}')])
    return ModelResponse(parts=[TextPart(', '.join(str(part.content) for part in returned))])


def _approve_all(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
    return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})


_policy_agent = Agent(
    FunctionModel(_delete_twice_then_report),
    name='temporal_approval_policy',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_approve_all, timeout=timedelta(minutes=5)),
    ],
)
_policy_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class ApprovalPolicyWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _policy_agent.run(prompt)).output


_two_approvals_agent = Agent(
    FunctionModel(_delete_twice_then_report),
    name='temporal_two_approvals',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(minutes=30)),
    ],
)
_two_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class TwoApprovalsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _two_approvals_agent.run(prompt)).output


def _logged_delete_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _current().log.append('model request')
    if len(messages) > 1 and not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        # The turn the run gives the model once the `'drain'` work it waited for at its end has queued its result.
        return ModelResponse(parts=[TextPart('noted')])
    return _delete_then_report(messages, info)


@dataclass
class _StartsWork(AbstractCapability[None]):
    """Starts in-flight work from `before_run`, in workflow code: a `'cancel'` piece and a `'drain'` piece."""

    async def before_run(self, ctx: RunContext[None]) -> None:
        log = _current().log

        async def never_finishes() -> None:
            try:
                await workflow.wait_condition(lambda: False)
            finally:
                log.append('cancel work stopped')

        async def reports_once_the_wait_began() -> None:
            # Workflow state, so a replay reaches it at the same point: the wait cancels this work as it begins.
            await workflow.wait_condition(lambda: cancel_work.state == 'cancelled')
            # A durable timer, which the time-skipping server only fires once the workflow has nothing else to do:
            # the run goes on past the wait and reaches its next model request first.
            await workflow.sleep(timedelta(hours=1))
            log.append('drain work finished')
            ctx.enqueue('background result')

        cancel_work = ctx.in_flight.start(
            never_finishes, kind='test', name='never finishes', id='cancel-work', on_end='cancel'
        )
        ctx.in_flight.start(reports_once_the_wait_began, kind='test', name='reports', id='drain-work')


_in_flight_approvals_agent = Agent(
    FunctionModel(_logged_delete_then_report),
    name='temporal_in_flight_approvals',
    deps_type=type(None),
    capabilities=[
        _StartsWork(),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_approve_all, timeout=timedelta(minutes=5)),
    ],
)
_in_flight_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class InFlightApprovalsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        result = await _in_flight_approvals_agent.run(prompt)
        return [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, UserPromptPart) and part.content != prompt
        ]


def _waits_for_the_background_result(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    texts = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    return ModelResponse(parts=[TextPart('got it' if 'background result' in texts else 'waiting')])


@dataclass
class _StartsDrainWork(AbstractCapability[None]):
    """Starts `'drain'` work in workflow code that queues its result after the run's first model request."""

    async def before_run(self, ctx: RunContext[None]) -> None:
        async def report_later() -> None:
            # Fired by the time-skipping server once the model request's activity has completed.
            await workflow.sleep(timedelta(hours=1))
            ctx.enqueue('background result')

        ctx.in_flight.start(report_later, kind='test', name='reports later', id='drain-work')


_in_flight_end_agent = Agent(
    FunctionModel(_waits_for_the_background_result),
    name='temporal_in_flight_end',
    deps_type=type(None),
    capabilities=[_StartsDrainWork(), TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class InFlightEndWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _in_flight_end_agent.run(prompt)).output


_worker_approvals_agent = Agent(
    FunctionModel(_delete_then_report),
    name='temporal_worker_approvals',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_hand_on_from_worker, id='approvals', timeout=timedelta(minutes=30)),
    ],
)
_worker_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class WorkerApprovalsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _worker_approvals_agent.run(prompt)).output


def _counting_approve_all(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
    _current().handler_calls += 1
    return _approve_all(ctx, requests, token)


_operation_policy_agent = Agent(
    FunctionModel(_delete_twice_then_report),
    name='temporal_operation_policy',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_counting_approve_all, id='approvals', timeout=timedelta(minutes=5)),
    ],
)
_operation_policy_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class OperationPolicyWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _operation_policy_agent.run(prompt)).output


# Two agents and workflows stand for one deployment before and after the handler got an `id`, so they share names.
_legacy_agent = Agent(
    FunctionModel(_delete_then_report),
    name='temporal_in_flight',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(minutes=30)),
    ],
)
_legacy_agent.tool_plain(name='delete', requires_approval=True)(_delete)
_upgraded_agent = Agent(
    FunctionModel(_delete_then_report),
    name='temporal_in_flight',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        HandleDeferredToolCalls[None](_hand_on, id='approvals', timeout=timedelta(minutes=30)),
    ],
)
_upgraded_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn(name='InFlightApprovals')
class LegacyInFlightWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _legacy_agent.run(prompt)).output


@workflow.defn(name='InFlightApprovals')
class UpgradedInFlightWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _upgraded_agent.run(prompt)).output


_wait_handler_events: list[AgentStreamEvent] = []


async def _record_handler_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _wait_handler_events.append(event)


async def _stream_delete_then_report(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    response = _delete_then_report(messages, info)
    for index, part in enumerate(response.parts):
        if isinstance(part, ToolCallPart):
            yield {
                index: DeltaToolCall(
                    name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id
                )
            }
        elif isinstance(part, TextPart):  # pragma: no branch
            yield part.content


_streaming_durability = TemporalDurability[None](
    activity_config=ACTIVITY_CONFIG, event_stream_topic='agent_events', event_stream_handler=_record_handler_events
)
_streaming_approvals_agent = Agent(
    FunctionModel(_delete_then_report, stream_function=_stream_delete_then_report),
    name='temporal_streaming_approvals',
    deps_type=type(None),
    capabilities=[_streaming_durability, HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(minutes=30))],
)
_streaming_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class StreamingApprovalsWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            return (await _streaming_approvals_agent.run(prompt)).output


def _delete_both_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1'),
                ToolCallPart('delete', {'path': 'b.txt'}, tool_call_id='call-2'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


_resumed_instrumentation = InstrumentationSettings()
_resumed_approvals_agent = Agent(
    FunctionModel(_delete_both_then_report),
    name='temporal_resumed_approvals',
    deps_type=type(None),
    output_type=[str, DeferredToolRequests],
    capabilities=[
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        Instrumentation(settings=_resumed_instrumentation),
    ],
)
_resumed_approvals_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class ResumedApprovalsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        asked = await _resumed_approvals_agent.run(prompt)
        result = await _resumed_approvals_agent.run(
            message_history=asked.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'call-1': True, 'call-2': ToolDenied()}),
        )
        return str(result.output)


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        yield env


@pytest.fixture(autouse=True)
async def records() -> AsyncIterator[Records]:
    send_token, receive_token = anyio.create_memory_object_stream[str](10)
    async with send_token, receive_token:
        _records.append(Records(send_token=send_token, receive_token=receive_token))
        yield _current()


def _worker(
    client: Client,
    task_queue: str,
    workflow_class: type,
    agent: Agent[None, object],
    runner: WorkflowRunner | None = None,
    max_cached_workflows: int = 1000,
) -> Worker:
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[workflow_class],
        plugins=[AgentPlugin(agent)],
        workflow_runner=runner or UnsandboxedWorkflowRunner(),
        max_cached_workflows=max_cached_workflows,
    )


async def _start(client: Client, task_queue: str) -> WorkflowHandle[Any, str]:
    return await client.start_workflow(
        ApprovalsWorkflow.run, args=['clean up'], id=f'approvals-{uuid.uuid4()}', task_queue=task_queue
    )


async def _until_asked(handle: WorkflowHandle[Any, str], records: Records) -> str:
    """Wait until `ask` handed the token on and the history recorded it, and return the token."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        token = await records.receive_token.receive()
        # Temporal answers a query once the workflow task in progress, which ran `ask`, has completed. A workflow
        # task that fails, such as on a result it can't decode, is retried without end, so the wait is bounded.
        await handle.query('__stack_trace')
    return token


async def _result(handle: WorkflowHandle[Any, str]) -> str:
    """The workflow's result, bounded: a workflow task that keeps failing would otherwise leave the test waiting."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        return await handle.result()


async def test_the_run_waits_for_the_decision_and_a_new_worker_resumes_it_without_asking_again(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    client = temporal_env.client
    task_queue = f'approvals-{uuid.uuid4()}'
    # Caching nothing keeps the workflow off this worker's sticky queue, so the next worker picks it up right away.
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ApprovalsWorkflow],
        plugins=[AgentPlugin(_approvals_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        max_cached_workflows=0,
    ):
        handle = await _start(client, task_queue)
        token = await _until_asked(handle, records)
    assert token.startswith(f'{handle.id}:'), 'the token names the workflow'
    assert records.asked_about == [['call-1']]
    assert records.deleted == []

    # The worker that asked is gone. The decision is signalled to the workflow, and a new worker replays it.
    decision = {'approvals': {'call-1': {'kind': 'tool-approved', 'override_args': {'path': 'b.txt'}}}}
    await resolve_external_event(client, token, decision)
    async with _worker(client, task_queue, ApprovalsWorkflow, _approvals_agent):
        assert await _result(handle) == 'success: deleted b.txt'

    assert records.deleted == ['b.txt']
    assert records.asked_about == [['call-1']], 'the replay does not ask again'
    assert records.model_calls == 2, 'the first model response came from the history'

    await Replayer(
        workflows=[ApprovalsWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(await handle.fetch_history())
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['b.txt']


async def test_a_denial_reaches_the_model_without_running_the_tool(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """In the workflow sandbox, with the module that defines `ask` passed through, so `ask` shares the worker's state."""
    client = temporal_env.client
    task_queue = f'approvals-{uuid.uuid4()}'
    runner = SandboxedWorkflowRunner(restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__))
    async with _worker(client, task_queue, ApprovalsWorkflow, _approvals_agent, runner):
        handle = await _start(client, task_queue)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            token = await records.receive_token.receive()
        await resolve_external_event(client, token, DeferredToolResults(approvals={'call-1': ToolDenied('Not today.')}))
        assert await _result(handle) == 'denied: Not today.'

    assert records.deleted == []


async def test_a_failed_wait_denies_the_call(temporal_env: WorkflowEnvironment, records: Records) -> None:
    client = temporal_env.client
    task_queue = f'approvals-{uuid.uuid4()}'
    async with _worker(client, task_queue, ApprovalsWorkflow, _approvals_agent):
        handle = await _start(client, task_queue)
        token = await _until_asked(handle, records)
        await fail_external_event(client, token, 'The approver is away.')
        assert await _result(handle) == 'denied: No decision on this tool call arrived: The approver is away.'

    assert records.deleted == []


async def test_a_wait_that_times_out_denies_the_call(temporal_env: WorkflowEnvironment, records: Records) -> None:
    """Awaiting the result lets the time-skipping server jump over the 30-minute timeout."""
    client = temporal_env.client
    task_queue = f'approvals-{uuid.uuid4()}'
    async with _worker(client, task_queue, ApprovalsWorkflow, _approvals_agent):
        handle = await _start(client, task_queue)
        assert await _result(handle) == (
            'denied: No decision on this tool call arrived: No resolution arrived within 0:30:00.'
        )

    assert records.asked_about == [['call-1']]
    assert records.deleted == []


async def test_answers_from_ask_are_recorded_and_the_run_continues_without_waiting(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """In the default workflow sandbox: each wait's `ask` answers in place, and a replay reuses the answers."""
    client = temporal_env.client
    task_queue = f'approval-policy-{uuid.uuid4()}'
    async with Worker(
        client, task_queue=task_queue, workflows=[ApprovalPolicyWorkflow], plugins=[AgentPlugin(_policy_agent)]
    ):
        handle = await client.start_workflow(
            ApprovalPolicyWorkflow.run, args=['clean up'], id=f'approval-policy-{uuid.uuid4()}', task_queue=task_queue
        )
        assert await _result(handle) == 'deleted a.txt, deleted b.txt'

    history = await handle.fetch_history()
    # One local activity per wait called `ask`, and nothing was signalled.
    markers = [event.marker_recorded_event_attributes.marker_name for event in history.events]
    assert markers.count('core_local_activity') == 2
    assert not any(event.HasField('workflow_execution_signaled_event_attributes') for event in history.events)
    assert records.deleted == ['a.txt', 'b.txt']

    await Replayer(
        workflows=[ApprovalPolicyWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert records.deleted == ['a.txt', 'b.txt']


async def test_a_resolution_for_a_wait_that_ended_is_discarded(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """A late failure of the first wait's token, sent while the run waits again, changes nothing."""
    client = temporal_env.client
    task_queue = f'two-approvals-{uuid.uuid4()}'
    async with _worker(client, task_queue, TwoApprovalsWorkflow, _two_approvals_agent):
        handle = await client.start_workflow(
            TwoApprovalsWorkflow.run, args=['clean up'], id=f'two-approvals-{uuid.uuid4()}', task_queue=task_queue
        )
        first = await _until_asked(handle, records)
        await resolve_external_event(client, first, {'approvals': {'call-a.txt': True}})
        second = await _until_asked(handle, records)
        await fail_external_event(client, first, 'Sent too late.')
        await resolve_external_event(client, second, {'approvals': {'call-b.txt': True}})
        assert await _result(handle) == 'deleted a.txt, deleted b.txt'

    assert records.asked_about == [['call-a.txt'], ['call-b.txt']]
    assert records.deleted == ['a.txt', 'b.txt']


async def test_the_wait_cancels_cancel_work_and_goes_on_without_waiting_for_drain_work(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """In-flight work started in workflow code keeps running past the wait, which cancels the `'cancel'` piece.

    The run goes on once the approval arrives, and waits for the `'drain'` piece only at its end, which then gives the
    model a turn on what it queued.
    """
    client = temporal_env.client
    task_queue = f'in-flight-approvals-{uuid.uuid4()}'
    async with _worker(client, task_queue, InFlightApprovalsWorkflow, _in_flight_approvals_agent):
        handle = await client.start_workflow(
            InFlightApprovalsWorkflow.run,
            args=['clean up'],
            id=f'in-flight-approvals-{uuid.uuid4()}',
            task_queue=task_queue,
        )
        assert await handle.result() == ['background result']

    assert records.log == [
        'model request',
        'cancel work stopped',
        'model request',
        'drain work finished',
        'model request',
    ]
    assert records.deleted == ['a.txt']

    await Replayer(
        workflows=[InFlightApprovalsWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(await handle.fetch_history())


async def test_the_run_waits_to_end_for_drain_work_started_in_workflow_code(temporal_env: WorkflowEnvironment) -> None:
    """The model ends the run before the work queued its result: the run waits, then gives the model a turn on it."""
    client = temporal_env.client
    task_queue = f'in-flight-end-{uuid.uuid4()}'
    async with _worker(client, task_queue, InFlightEndWorkflow, _in_flight_end_agent):
        handle = await client.start_workflow(
            InFlightEndWorkflow.run, args=['go'], id=f'in-flight-end-{uuid.uuid4()}', task_queue=task_queue
        )
        assert await handle.result() == 'got it'

    history = await handle.fetch_history()
    completions = [
        name
        for event in history.events
        if (name := EventType.Name(event.event_type))
        in ('EVENT_TYPE_ACTIVITY_TASK_COMPLETED', 'EVENT_TYPE_TIMER_FIRED')
    ]
    # The work queued its result between the two model requests: after the first had ended the run, so it waited.
    assert completions[-3:] == [
        'EVENT_TYPE_ACTIVITY_TASK_COMPLETED',
        'EVENT_TYPE_TIMER_FIRED',
        'EVENT_TYPE_ACTIVITY_TASK_COMPLETED',
    ]
    await Replayer(
        workflows=[InFlightEndWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)


async def test_a_token_from_elsewhere_is_refused(temporal_env: WorkflowEnvironment) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a Temporal workflow'):
        await resolve_external_event(temporal_env.client, 'not-a-token', {'approvals': {}})


def _marker_name(marker: MarkerRecordedEventAttributes) -> str:
    """A marker's name, with the ID of a patch, or the activity type of a local activity."""
    if marker.marker_name == 'core_patch':
        return f'core_patch:{json.loads(marker.details["patch-data"].payloads[0].data)["id"]}'
    if marker.marker_name == 'core_local_activity':
        return f'core_local_activity:{json.loads(marker.details["data"].payloads[0].data)["activity_type"]}'
    return marker.marker_name


def _event_names(history: WorkflowHistory) -> tuple[list[str], list[str]]:
    """The names of the markers, as `_marker_name` gives them, and of the activities scheduled in a history."""
    markers = [_marker_name(event.marker_recorded_event_attributes) for event in history.events]
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    return markers, activities


async def test_ask_runs_on_the_workers_agent_not_the_sandboxes_copy(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """With the default sandbox, which re-imports this module, only the worker's copy has the test's records."""
    client = temporal_env.client
    task_queue = f'worker-approvals-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[WorkerApprovalsWorkflow],
        plugins=[AgentPlugin(_worker_approvals_agent)],
    ):
        handle = await client.start_workflow(
            WorkerApprovalsWorkflow.run,
            args=['clean up'],
            id=f'worker-approvals-{uuid.uuid4()}',
            task_queue=task_queue,
        )
        token = await _until_asked(handle, records)
        await resolve_external_event(client, token, DeferredToolResults(approvals={'call-1': ToolDenied('Not today.')}))
        assert await _result(handle) == 'denied: Not today.'

    assert records.tokens == [token]
    assert records.ran_on == [_worker_approvals_agent], "the handler ran on the worker's agent"
    history = await handle.fetch_history()
    markers, activities = _event_names(history)
    assert 'agent__temporal_worker_approvals__capability__approvals__ask' in activities
    assert f'core_patch:{_ASK_OPERATION_PATCH}' in markers
    assert not [marker for marker in markers if marker.endswith('__external_event_ask')]
    assert records.deleted == []

    await Replayer(
        workflows=[WorkerApprovalsWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert records.asked_about == [['call-1']], 'the replay does not ask again'


async def test_an_in_flight_wait_recorded_in_the_local_activity_replays_there(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    """A workflow started before the handler had an `id` finishes on the local activity it recorded."""
    client = temporal_env.client
    task_queue = f'in-flight-{uuid.uuid4()}'
    # Caching nothing keeps the workflow off this worker's sticky queue, so the next worker picks it up right away.
    async with _worker(client, task_queue, LegacyInFlightWorkflow, _legacy_agent, max_cached_workflows=0):
        handle = await client.start_workflow(
            'InFlightApprovals',
            args=['clean up'],
            id=f'in-flight-{uuid.uuid4()}',
            task_queue=task_queue,
            result_type=str,
        )
        token = await _until_asked(handle, records)
    await resolve_external_event(client, token, {'approvals': {'call-1': True}})
    async with _worker(client, task_queue, UpgradedInFlightWorkflow, _upgraded_agent):
        assert await _result(handle) == 'success: deleted a.txt'

    assert records.asked_about == [['call-1']], 'the upgraded worker does not ask again'
    history = await handle.fetch_history()
    markers, activities = _event_names(history)
    assert 'core_local_activity:agent__temporal_in_flight__external_event_ask' in markers
    assert f'core_patch:{_ASK_OPERATION_PATCH}' not in markers
    assert 'agent__temporal_in_flight__capability__approvals__ask' not in activities

    await Replayer(
        workflows=[UpgradedInFlightWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert records.asked_about == [['call-1']]


async def test_an_answer_from_the_operation_is_recorded_and_reused(
    temporal_env: WorkflowEnvironment, records: Records
) -> None:
    client = temporal_env.client
    task_queue = f'operation-policy-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[OperationPolicyWorkflow],
        plugins=[AgentPlugin(_operation_policy_agent)],
    ):
        handle = await client.start_workflow(
            OperationPolicyWorkflow.run,
            args=['clean up'],
            id=f'operation-policy-{uuid.uuid4()}',
            task_queue=task_queue,
        )
        assert await _result(handle) == 'deleted a.txt, deleted b.txt'

    history = await handle.fetch_history()
    markers, activities = _event_names(history)
    assert activities.count('agent__temporal_operation_policy__capability__approvals__ask') == 2
    assert not [marker for marker in markers if marker.endswith('__external_event_ask')]
    assert not any(event.HasField('workflow_execution_signaled_event_attributes') for event in history.events)
    assert records.handler_calls == 2

    await Replayer(
        workflows=[OperationPolicyWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert records.handler_calls == 2, 'the replay does not call the handler again'


async def test_a_wait_recorded_before_the_handler_chain_became_a_task_replays() -> None:
    """A history of a token-handler wait beside in-flight work, recorded with the code before this change, replays.

    The handler chain now runs as its own task, a loop tick later than the inline await it replaced. A run in flight
    across the upgrade replays its recorded commands with the new code, so they have to come out in the same order.
    The history was recorded on `main` at c1a36a7e0b with `main_recorded_wait.py`, not with this code, which a
    history recorded in the test itself would be.
    """
    history = WorkflowHistory.from_json(MAIN_RECORDED_WAIT_WORKFLOW_ID, MAIN_RECORDED_WAIT_HISTORY.read_text())
    # It waited for the answer, which came as a signal, while the background work's timer ran.
    assert any(event.HasField('workflow_execution_signaled_event_attributes') for event in history.events)
    assert any(event.HasField('timer_started_event_attributes') for event in history.events)

    await Replayer(
        workflows=[MainRecordedWaitWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_the_wait_is_published_while_the_workflow_waits(
    temporal_env: WorkflowEnvironment, records: Records, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """A consumer outside the workflow sees the wait before anything resolves it.

    The announcement is gated by a patch: a history recorded before it replays without the announcement, because
    announcing flushes the run's buffered events to the `event_stream_handler`, an activity such a history never
    scheduled. Faking `workflow.patched` off for this patch stands in for the code before the upgrade; the history
    it records is then replayed with the real `workflow.patched`, which returns `False` for a history without the
    marker, as a replay of a workflow started before the upgrade does.
    """
    _wait_handler_events.clear()
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:deferred_wait_events' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    client = temporal_env.client
    task_queue = f'streaming-approvals-{uuid.uuid4()}'
    received: list[NativeEvent] = []
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[StreamingApprovalsWorkflow],
        plugins=[AgentPlugin(_streaming_approvals_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamingApprovalsWorkflow.run,
            args=['clean up'],
            id=f'streaming-approvals-{uuid.uuid4()}',
            task_queue=task_queue,
        )
        stream = _streaming_durability.stream_agent_events(
            client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
        )
        if patched:
            async with stream as events:
                async for event in events:
                    received.append(event)
                    if isinstance(event, DeferredToolCallsWaitStartEvent):
                        # The workflow is still waiting: nothing has resolved the token.
                        assert (await handle.describe()).status == WorkflowExecutionStatus.RUNNING
                        assert [call.tool_call_id for call in event.requests.approvals] == ['call-1']
                        await resolve_external_event(client, records.tokens[0], {'approvals': {'call-1': True}})
        else:
            token = await _until_asked(handle, records)
            await resolve_external_event(client, token, {'approvals': {'call-1': True}})
            async with stream as events:
                received = [event async for event in events]
        assert await handle.result() == 'success: deleted a.txt'
    monkeypatch.undo()

    wait_kinds = [event.event_kind for event in received if 'wait' in event.event_kind]
    handled = [event.event_kind for event in _wait_handler_events if 'wait' in event.event_kind]
    expected = ['deferred_tool_calls_wait_start', 'deferred_tool_calls_wait_end'] if patched else []
    assert wait_kinds == expected
    assert handled == expected
    handler_kinds = [
        event.event_kind
        for event in _wait_handler_events
        if event.event_kind in ('deferred_tool_requests', 'deferred_tool_results') or 'wait' in event.event_kind
    ]
    # The handler saw the batch first, then the wait (when the history has it), then the answer.
    assert handler_kinds == [
        'deferred_tool_requests',
        *expected,
        'deferred_tool_results',
    ]
    if patched:
        end = next(event for event in received if isinstance(event, DeferredToolCallsWaitEndEvent))
        assert (end.name, end.tool_call_ids, end.error) == ('deferred_tool_calls', ['call-1'], None)
    history = await handle.fetch_history()
    replay = await Replayer(
        workflows=[StreamingApprovalsWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


async def test_approval_decisions_of_a_resumed_run_are_recorded_on_its_spans(
    temporal_env: WorkflowEnvironment, records: Records, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `opentelemetry-sdk` arrives with the `logfire` extra, which the rest of this module doesn't need.
    pytest.importorskip('opentelemetry.sdk')
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider(shutdown_on_exit=False)
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    monkeypatch.setattr(_resumed_instrumentation, 'tracer', tracer_provider.get_tracer('pydantic-ai'))
    client = temporal_env.client
    task_queue = f'approvals-{uuid.uuid4()}'
    # Caching nothing replays the history on every workflow task, so the denial is applied again on replay.
    async with _worker(client, task_queue, ResumedApprovalsWorkflow, _resumed_approvals_agent, max_cached_workflows=0):
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            output = await client.execute_workflow(
                ResumedApprovalsWorkflow.run, args=['clean up'], id=f'resumed-{uuid.uuid4()}', task_queue=task_queue
            )

    assert output == 'done'
    assert records.deleted == ['a.txt']
    # Sorted by call id: eviction, not the run, decides the order the spans are exported in.
    assert sorted(
        (
            ((span.attributes or {}).get('gen_ai.operation.name'), dict(event.attributes or {}))
            for span in spans.get_finished_spans()
            for event in span.events
            if event.name == 'pydantic_ai.approval.decision'
        ),
        key=lambda decision: str(decision[1]['gen_ai.tool.call.id']),
    ) == [
        (
            'execute_tool',
            {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'delete', 'pydantic_ai.approval.approved': True},
        ),
        (
            'invoke_agent',
            {'gen_ai.tool.call.id': 'call-2', 'gen_ai.tool.name': 'delete', 'pydantic_ai.approval.approved': False},
        ),
    ]
