from __future__ import annotations

import json
import sys
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any, Literal, Protocol, cast
from unittest.mock import ANY

import anyio
import pytest
from inline_snapshot import snapshot
from pydantic import ValidationError

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CapabilityEvent,
    CustomEvent,
    EnqueuedMessagesEvent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseEndEvent,
    ModelResponseOrigin,
    ModelResponseStartEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RequestUsage,
    RunContext,
    RunUsage,
    TextPart,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import AbstractCapability, Hooks, ModelFallback, ProcessEventStream, on_event
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent

try:
    from openai.types import responses
    from temporalio import activity, workflow
    from temporalio.client import (
        Client,
        WorkflowContinuedAsNewError,
        WorkflowFailureError,
        WorkflowHandle,
        WorkflowHistory,
    )
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.contrib.workflow_streams import WorkflowStreamItem, WorkflowStreamState
    from temporalio.exceptions import ApplicationError
    from temporalio.service import RPCError, RPCStatusCode
    from temporalio.testing import ActivityEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import (
        AgentEventStream,
        AgentPlugin,
        DurableAgentRunEvents,
        TemporalDurability,
        WorkflowStreamTopic,
        stream_agent_events,
        workflow_stream_event_handler,
    )

    # Direct construction covers the consumer's RPC failure branch without a racy server shutdown.
    from pydantic_ai.durable_exec.temporal._event_stream import (
        _DurableAgentRunResultEvent,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    # Loads `vcr`, which Temporal doesn't like without passing through the import.
    from ...conftest import IsDatetime, IsStr
    from ...models.mock_openai import MockOpenAIResponses, response_stream
    from ...rejected_response_utils import ANSWER, announce_then_answer, reject_announcements
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-workflow-streams')]

TOPIC = 'agent_events'


# --- A model that calls a tool before answering ---------------------------------------------------
#
# Model events reach the topic from inside the model-request activity, but tool-call and tool-result
# events are produced in workflow code and published from there. A text-only model exercises only the
# first path, so every workflow below runs a model that takes a tool-calling step first.


def _tool_calling_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    raise AssertionError('these tests always stream')


async def _tool_calling_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    if len(messages) == 1:
        yield {0: DeltaToolCall(name='get_answer', json_args='{}')}
    else:
        yield 'Stream'
        yield 'ed '
        yield 'response'


async def _failing_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    yield {0: DeltaToolCall(name='fail', json_args='{}')}


_model = FunctionModel(_tool_calling_model, stream_function=_tool_calling_stream)


async def get_answer() -> str:
    return '42'


def _kinds(events: list[Any]) -> list[str]:
    return [type(event).__name__ for event in events]


async def _collect(events: AsyncIterable[Any]) -> list[Any]:
    return [event async for event in events]


# --- Publishing, fan-out to a handler, and the terminal event -------------------------------------

_handler_events: list[AgentStreamEvent] = []


async def _handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _handler_events.append(event)


_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_topic=TOPIC,
    event_stream_handler=_handler,
)
_agent = Agent(_model, name='workflow_stream_agent', tools=[get_answer], capabilities=[_durability])


@workflow.defn
class StreamingWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _agent.run(prompt)
        return result.output


async def test_consumer_receives_the_whole_run(client: Client) -> None:
    """A consumer outside the workflow sees model *and* tool events, then the run's result.

    Tool events take a different route to the topic than model events -- they are produced in
    workflow code and published from there, rather than from inside the model-request activity -- so
    a run without a tool call would leave that half of the feature untested.
    """
    _handler_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamingWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            args=['Hello'],
            id=f'{StreamingWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        events = _durability.stream_agent_events(
            client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
        )
        received = await _collect(events)
        output = await handle.result()

    assert output == 'Streamed response'

    # The run in full: the tool call streamed from the first model request, the workflow-side call
    # and result events, the text streamed from the second, and the terminal event, with each model
    # response between its start and end events.
    assert _kinds(received) == [
        'ModelResponseStartEvent',
        'PartStartEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
        'FunctionToolCallEvent',
        'FunctionToolResultEvent',
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartDeltaEvent',
        'PartDeltaEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
        'AgentRunResultEvent',
    ]

    # The terminal event carries the real result, decoded into the agent's output type.
    terminal = cast(AgentRunResultEvent[str], received[-1])
    assert isinstance(terminal, AgentRunResultEvent)
    assert terminal.result.output == 'Streamed response'
    assert events.result is not None and events.result.output == 'Streamed response'
    assert len(terminal.result.all_messages()) == 4

    # A topic is orthogonal to an `event_stream_handler`: the handler still sees every event.
    assert any(isinstance(event, PartDeltaEvent) for event in _handler_events)
    assert any(isinstance(event, FunctionToolCallEvent) for event in _handler_events)
    assert any(isinstance(event, FunctionToolResultEvent) for event in _handler_events)


async def test_a_late_consumer_still_gets_the_whole_run(client: Client) -> None:
    """The workflow holds itself open until a subscriber has drained the stream.

    A Workflow Stream can only be read while its workflow is running, so a consumer that connects
    after the run has finished would otherwise find nothing at all. Waiting until the terminal event
    is in the log means the run is over and the workflow is parked on the drain.
    """
    from temporalio.contrib.workflow_streams import WorkflowStreamClient

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamingWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            args=['Hello'],
            id=f'{StreamingWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        stream_client = WorkflowStreamClient(handle, client=client)
        try:
            # Bounded: a workflow that fails never reaches this offset, and an unbounded wait would
            # hang the run rather than report it.
            with anyio.fail_after(30):
                while await stream_client.get_offset() < 14:
                    await anyio.sleep(0.05)
        except TimeoutError:  # pragma: no cover
            await handle.result()  # surfaces the workflow's own failure, if that's why we waited
            raise

        received = await _collect(
            _durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        output = await handle.result()

    assert output == 'Streamed response'
    assert len(received) == 14
    assert isinstance(received[-1], AgentRunResultEvent)


# --- A model-request activity that Temporal retries after it streamed ------------------------------


async def _stream_failing_on_the_first_activity_attempt(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str]:
    if activity.info().attempt == 1:
        yield 'Hel'
        raise RuntimeError('connection lost')
    yield 'Hello'


_retried_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    model_activity_config=ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60),
        retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(milliseconds=10)),
    ),
    event_stream_topic=TOPIC,
)
_retried_agent = Agent(
    FunctionModel(_tool_calling_model, stream_function=_stream_failing_on_the_first_activity_attempt),
    name='retried_stream_agent',
    capabilities=[_retried_durability],
)


@workflow.defn
class RetriedStreamWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _retried_agent.run(prompt)
        return result.output


async def test_a_retried_activity_streams_a_later_execution_of_the_same_response(client: Client) -> None:
    """A retried model-request activity republishes its response under the same `response_id`, one execution later.

    Both executions' events reach the topic, so the consumer drops those of the execution the later one supersedes.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RetriedStreamWorkflow],
        plugins=[AgentPlugin(_retried_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            RetriedStreamWorkflow.run,
            args=['Hello'],
            id=f'{RetriedStreamWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _retried_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        assert await handle.result() == 'Hello'

    run_id = cast(AgentRunResultEvent[str], received.pop()).result.run_id
    first = ModelResponseOrigin(run_id=run_id, run_step=1)
    second = ModelResponseOrigin(run_id=run_id, run_step=1, execution_attempt=2)
    assert _kinds(received) == [
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'ModelResponseEndEvent',
        'ModelResponseEndEvent',
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
    ]
    assert received[1:3] == [
        PartStartEvent(index=0, part=TextPart(content='Hel')),
        FinalResultEvent(tool_name=None, tool_call_id=None),
    ]
    assert received[6:9] == [
        PartStartEvent(index=0, part=TextPart(content='Hello')),
        FinalResultEvent(tool_name=None, tool_call_id=None),
        PartEndEvent(index=0, part=TextPart(content='Hello')),
    ]
    # The first execution's response ends as it failed, then the second execution closes it as superseded.
    assert [(event.status, event.error) for event in received if isinstance(event, ModelResponseEndEvent)] == [
        ('failed', 'RuntimeError: connection lost'),
        ('superseded', None),
        ('complete', None),
    ]
    origins: list[ModelResponseOrigin] = [event.origin for event in received]
    assert origins == [first] * 5 + [second] * 5
    assert second.supersedes(first)
    assert second.response_id == first.response_id

    # Dropping the events of every origin a later one supersedes leaves the response the run ended with.
    assert [
        event for event, origin in zip(received, origins) if not any(later.supersedes(origin) for later in origins)
    ] == received[5:]


async def _stream_failing_before_output(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelAPIError(model_name='failing', message='boom')
    yield ''  # pragma: no cover


async def _fallback_target_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'Hello'


_fallback_stream_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    models={'fallback_target': FunctionModel(stream_function=_fallback_target_stream, model_name='fallback_target')},
    event_stream_topic=TOPIC,
)
_fallback_stream_agent = Agent(
    FunctionModel(_tool_calling_model, stream_function=_stream_failing_before_output, model_name='failing'),
    name='fallback_stream_agent',
    capabilities=[ModelFallback('fallback_target'), _fallback_stream_durability],
)


@workflow.defn
class FallbackStreamWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _fallback_stream_agent.run(prompt)
        return result.output


async def test_a_fallback_streams_the_next_attempt_from_its_own_activity(client: Client) -> None:
    """The attempt the workflow counts reaches the activity that streams it, so its events carry it."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackStreamWorkflow],
        plugins=[AgentPlugin(_fallback_stream_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FallbackStreamWorkflow.run,
            args=['Hello'],
            id=f'{FallbackStreamWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _fallback_stream_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        assert await handle.result() == 'Hello'

    run_id = cast(AgentRunResultEvent[str], received.pop()).result.run_id
    assert _kinds(received) == [
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
    ]
    assert {event.origin for event in received} == {ModelResponseOrigin(run_id=run_id, run_step=1, attempt=2)}


_impatient_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_impatient_agent = Agent(
    TestModel(custom_output_text='done'), name='impatient_stream_agent', capabilities=[_impatient_durability]
)


@workflow.defn
class ImpatientWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream(drain_timeout=timedelta(milliseconds=1))

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _impatient_agent.run(prompt)
        return result.output


async def test_a_run_nobody_is_watching_finishes_anyway(client: Client) -> None:
    """`drain_timeout` bounds the wait, so an unwatched run can't hang on a subscriber that never comes."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ImpatientWorkflow],
        plugins=[AgentPlugin(_impatient_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ImpatientWorkflow.run,
            args=['Hello'],
            id=f'{ImpatientWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'


async def fail() -> str:
    raise RuntimeError('tool exploded')


_failing_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_failing_agent = Agent(
    FunctionModel(_tool_calling_model, stream_function=_failing_stream),
    name='failing_stream_agent',
    tools=[fail],
    capabilities=[_failing_durability],
)


@workflow.defn
class FailingWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> None:
        # The run always raises, so this never returns a value; leaving the `async with` on the
        # exception path is the behaviour under test.
        async with self.events:
            await _failing_agent.run(prompt)


async def test_a_failed_run_ends_the_stream_without_a_result(client: Client) -> None:
    """A run that fails publishes no terminal event, so the subscription just ends.

    `result` staying `None` is how a consumer tells "the run finished" from "the workflow ended some
    other way"; the workflow handle carries the actual failure.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FailingWorkflow],
        plugins=[AgentPlugin(_failing_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FailingWorkflow.run,
            args=['Hello'],
            id=f'{FailingWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        events = _failing_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        received = await _collect(events)
        with pytest.raises(WorkflowFailureError):
            await handle.result()

    assert events.result is None
    assert not any(isinstance(event, AgentRunResultEvent) for event in received)


_final_result_hooks = Hooks[bool]()


@_final_result_hooks.on.after_run
async def _replace_final_result(ctx: RunContext[bool], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
    if ctx.deps:
        raise ApplicationError('after_run exploded', non_retryable=True)
    return replace(result, output='finalized')


_final_result_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_final_result_agent = Agent(
    TestModel(custom_output_text='original'),
    name='final_result_stream_agent',
    deps_type=bool,
    capabilities=[_final_result_hooks, _final_result_durability],
)


@workflow.defn
class FinalResultWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _final_result_agent.run(prompt, deps=prompt == 'fail')
        return result.output


async def test_terminal_event_carries_the_finalized_result(client: Client) -> None:
    """The terminal event is published after every capability has transformed the result."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FinalResultWorkflow],
        plugins=[AgentPlugin(_final_result_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FinalResultWorkflow.run,
            args=['Hello'],
            id=f'{FinalResultWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _final_result_durability.stream_agent_events(
                client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
            )
        )
        output = await handle.result()

    terminal = cast(AgentRunResultEvent[str], received[-1])
    assert output == 'finalized'
    assert terminal.result.output == output


async def test_after_run_failure_publishes_no_terminal_event(client: Client) -> None:
    """A later `after_run` failure must not publish a false successful result."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FinalResultWorkflow],
        plugins=[AgentPlugin(_final_result_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FinalResultWorkflow.run,
            args=['fail'],
            id=f'{FinalResultWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        events = _final_result_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        received = await _collect(events)
        with pytest.raises(WorkflowFailureError):
            await handle.result()

    assert events.result is None
    assert not any(isinstance(event, AgentRunResultEvent) for event in received)


_topic_only_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_topic_only_agent = Agent(
    _model, name='topic_only_stream_agent', tools=[get_answer], capabilities=[_topic_only_durability]
)


@workflow.defn
class TopicOnlyWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _topic_only_agent.run(prompt)
        return result.output


async def test_workflow_side_events_cost_no_activity(client: Client) -> None:
    """A topic on its own adds no durable unit: workflow-side events are published from workflow code.

    Only the two model requests and the tool call are scheduled. An `event_stream_handler` is what
    puts workflow-side events through an event-handler activity; publishing to a topic appends to the
    workflow's own log instead of going out to an activity and coming back as a signal.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TopicOnlyWorkflow],
        plugins=[AgentPlugin(_topic_only_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            TopicOnlyWorkflow.run,
            args=['Hello'],
            id=f'{TopicOnlyWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await _collect(
            _topic_only_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        await handle.result()
        history = await handle.fetch_history()

    scheduled = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert sorted(scheduled) == [
        'agent__topic_only_stream_agent__model_request_stream',
        'agent__topic_only_stream_agent__model_request_stream',
        'agent__topic_only_stream_agent__toolset__<agent>__call_tool',
    ]


# --- A rejected response --------------------------------------------------------------------------

_rejection_handler_events: list[AgentStreamEvent] = []


async def _rejection_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _rejection_handler_events.append(event)


_rejection_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC, event_stream_handler=_rejection_handler
)
_rejection_agent = Agent(
    FunctionModel(stream_function=announce_then_answer),
    name='rejection_stream_agent',
    capabilities=[_rejection_durability],
)
_rejection_agent.output_validator(reject_announcements)


@workflow.defn
class RejectionStreamingWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _rejection_agent.run(prompt)
        return result.output


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_rejection_is_published_with_or_without_the_dispatch_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """The rejected-event dispatch patch gates only the `event_stream_handler`: the topic gets the rejection either way.

    Publishing appends to the workflow's own log and schedules no activity, so a history recorded before the patch
    replays it unchanged. Faking `workflow.patched` off for this patch stands in for the code before the upgrade.
    """
    _rejection_handler_events.clear()
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:rejected_event_dispatch' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RejectionStreamingWorkflow],
        plugins=[AgentPlugin(_rejection_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            RejectionStreamingWorkflow.run,
            args=['When does the store open?'],
            id=f'{RejectionStreamingWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _rejection_durability.stream_agent_events(
                client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
            )
        )
        assert await handle.result() == ANSWER

    assert _kinds(received) == [
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
        'ModelResponseRejectedEvent',
        'ModelResponseStartEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'ModelResponseEndEvent',
        'AgentRunResultEvent',
    ]
    assert ('ModelResponseRejectedEvent' in _kinds(_rejection_handler_events)) is patched


# --- Filtering ------------------------------------------------------------------------------------

_filtered_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    # One event from each publish path: `PartDeltaEvent` goes out from the model-request activity,
    # `FunctionToolCallEvent` from workflow code. A filter has to reach both.
    event_stream_topic=WorkflowStreamTopic(
        TOPIC, events=lambda event: not isinstance(event, (PartDeltaEvent, FunctionToolCallEvent))
    ),
)
_filtered_agent = Agent(_model, name='filtered_stream_agent', tools=[get_answer], capabilities=[_filtered_durability])


@workflow.defn
class FilteredWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _filtered_agent.run(prompt)
        return result.output


async def test_topic_filter_keeps_the_terminal_event(client: Client) -> None:
    """`events=` drops what it rejects, but never the terminal event, which ends the subscription."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FilteredWorkflow],
        plugins=[AgentPlugin(_filtered_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FilteredWorkflow.run,
            args=['Hello'],
            id=f'{FilteredWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _filtered_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        await handle.result()

    assert not any(isinstance(event, PartDeltaEvent) for event in received)  # activity-side
    assert not any(isinstance(event, FunctionToolCallEvent) for event in received)  # workflow-side
    assert any(isinstance(event, PartStartEvent) for event in received)
    assert any(isinstance(event, FunctionToolResultEvent) for event in received)
    assert isinstance(received[-1], AgentRunResultEvent)


# --- Raw reasoning deltas -------------------------------------------------------------------------
#
# OpenAI Responses streams gpt-oss's raw chain of thought as deltas whose `provider_details` is a
# callable that updates the thinking part's `raw_content`. A callable can't cross the payload boundary.

_raw_reasoning_item = responses.ResponseReasoningItem(id='rs_1', summary=[], type='reasoning')
_raw_reasoning_model = OpenAIResponsesModel(
    'gpt-oss-120b',
    provider=OpenAIProvider(
        openai_client=MockOpenAIResponses.create_mock_stream(
            response_stream(
                [
                    responses.ResponseOutputItemAddedEvent(
                        item=_raw_reasoning_item, output_index=0, type='response.output_item.added', sequence_number=0
                    ),
                    *(
                        responses.ResponseReasoningTextDeltaEvent(
                            content_index=content_index,
                            delta=delta,
                            item_id='rs_1',
                            output_index=0,
                            type='response.reasoning_text.delta',
                            sequence_number=0,
                        )
                        for content_index, delta in [(0, 'Let me '), (0, 'think.'), (1, 'The answer '), (1, 'is 4.')]
                    ),
                    # A summary delta on the same part carries no `provider_details`, so it's published as is.
                    responses.ResponseReasoningSummaryTextDeltaEvent(
                        delta='Thinking about it.',
                        item_id='rs_1',
                        output_index=0,
                        summary_index=0,
                        type='response.reasoning_summary_text.delta',
                        sequence_number=0,
                    ),
                    responses.ResponseOutputItemDoneEvent(
                        item=_raw_reasoning_item, output_index=0, type='response.output_item.done', sequence_number=0
                    ),
                    responses.ResponseTextDeltaEvent(
                        content_index=0,
                        delta='4',
                        item_id='msg_1',
                        output_index=1,
                        logprobs=[],
                        type='response.output_text.delta',
                        sequence_number=0,
                    ),
                ]
            )
        )
    ),
)
_raw_reasoning_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_raw_reasoning_agent = Agent(
    _raw_reasoning_model, name='raw_reasoning_stream_agent', capabilities=[_raw_reasoning_durability]
)


@workflow.defn
class RawReasoningWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _raw_reasoning_agent.run(prompt)
        return result.output


def _thinking_part_end(events: Sequence[AgentStreamEvent]) -> ThinkingPart:
    (part,) = (
        event.part for event in events if isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart)
    )
    return part


async def test_raw_reasoning_deltas_are_published_without_their_callable(
    allow_model_requests: None, client: Client
) -> None:
    """A delta with a callable `provider_details` is published without it, and the part's end carries its raw content."""
    in_process: list[AgentStreamEvent] = []

    async def collect(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            in_process.append(event)

    await Agent(_raw_reasoning_model).run('Hello', event_stream_handler=collect)

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RawReasoningWorkflow],
        plugins=[AgentPlugin(_raw_reasoning_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            RawReasoningWorkflow.run,
            args=['Hello'],
            id=f'{RawReasoningWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _raw_reasoning_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        assert await handle.result() == '4'

    def thinking_deltas(events: Sequence[AgentStreamEvent]) -> list[ThinkingPartDelta]:
        return [
            event.delta
            for event in events
            if isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta)
        ]

    # In process, the deltas after the first raw content delta carry a callable that updates `raw_content`.
    assert [callable(delta.provider_details) for delta in thinking_deltas(in_process)] == [True, True, True, False]
    # On the topic, those deltas are published without it, and everything else about them is unchanged.
    assert thinking_deltas(received) == [replace(delta, provider_details=None) for delta in thinking_deltas(in_process)]
    # The part's end carries its full raw content, as it does in process.
    part = _thinking_part_end(received)
    assert (part.content, part.provider_details) == snapshot(
        ('Thinking about it.', {'raw_content': ['Let me think.', 'The answer is 4.']})
    )
    assert part == _thinking_part_end(in_process)


# --- More than one run on one stream --------------------------------------------------------------


@workflow.defn
class TwoRunWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()
        self.finished = False

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            await _topic_only_agent.run(prompt)
            second = await _topic_only_agent.run(prompt)
        self.finished = True
        return second.output

    @workflow.query
    def runs_finished(self) -> bool:
        return self.finished


async def test_each_run_gets_its_own_terminal_event(client: Client) -> None:
    """One iterator covers one run; the next run is picked up by reconnecting at the next offset.

    Each terminal event has its own idempotent acknowledgment, so replaying the first event cannot
    release the second run's drain barrier.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TwoRunWorkflow],
        plugins=[AgentPlugin(_topic_only_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            TwoRunWorkflow.run,
            args=['Hello'],
            id=f'{TwoRunWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        first = _topic_only_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        first_events = await _collect(first)
        duplicate = _topic_only_durability.stream_agent_events(
            client, handle, from_offset=first.offset, poll_cooldown=timedelta(milliseconds=50)
        )
        duplicate_events = await _collect(duplicate)
        assert await handle.query(TwoRunWorkflow.runs_finished) is False
        second = _topic_only_durability.stream_agent_events(
            client, handle, from_offset=first.offset + 1, poll_cooldown=timedelta(milliseconds=50)
        )
        second_events = await _collect(second)
        assert await handle.result() == 'Streamed response'

    # Each subscription ends at its own run's terminal event rather than running on into the next.
    assert sum(1 for event in first_events if isinstance(event, AgentRunResultEvent)) == 1
    first_terminal = cast(AgentRunResultEvent[str], first_events[-1])
    assert isinstance(first_terminal, AgentRunResultEvent)
    assert len(duplicate_events) == 1
    duplicate_terminal = cast(AgentRunResultEvent[str], duplicate_events[0])
    assert isinstance(duplicate_terminal, AgentRunResultEvent)
    assert duplicate_terminal.result.run_id == first_terminal.result.run_id
    assert sum(1 for event in second_events if isinstance(event, AgentRunResultEvent)) == 1
    assert isinstance(second_events[-1], AgentRunResultEvent)
    assert _kinds(first_events) == _kinds(second_events)


async def test_acknowledgment_failure_does_not_hide_the_terminal_event() -> None:
    """A failed drain signal only delays workflow completion; the received result stays usable."""

    async def subscription() -> AsyncIterator[WorkflowStreamItem[AgentStreamEvent | _DurableAgentRunResultEvent[str]]]:
        result = AgentRunResult(output='done')
        yield WorkflowStreamItem(
            topic=TOPIC,
            data=_DurableAgentRunResultEvent(result, drain_token='run:0'),
            offset=7,
        )

    class FailingHandle:
        async def signal(self, signal: str, arg: str) -> None:
            raise RPCError('workflow completed', RPCStatusCode.NOT_FOUND, b'')

    stream = DurableAgentRunEvents(
        cast(
            'AsyncIterator[WorkflowStreamItem[AgentStreamEvent | AgentRunResultEvent[Any]]]',
            subscription(),
        ),
        cast('WorkflowHandle[Any, Any]', FailingHandle()),
    )
    with pytest.warns(RuntimeWarning, match='Failed to acknowledge the terminal agent event'):
        terminal = await anext(stream)

    assert isinstance(terminal, AgentRunResultEvent)
    assert terminal.result.output == 'done'
    assert stream.result is terminal.result
    assert stream.offset == 7


# --- Resuming from an offset ----------------------------------------------------------------------


@workflow.defn
class NoisyWorkflow:
    """Publishes to a second topic, so the agent's offsets are not simply 0, 1, 2, ..."""

    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()
        other = self.events.stream.topic('other_events')
        for i in range(3):
            other.publish(f'noise-{i}')

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _topic_only_agent.run(prompt)
        return result.output


async def test_a_consumer_can_resume_at_the_next_offset(client: Client) -> None:
    """Reconnecting with `from_offset=offset + 1` continues without gaps or duplicates."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NoisyWorkflow],
        plugins=[AgentPlugin(_topic_only_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            NoisyWorkflow.run,
            args=['Hello'],
            id=f'{NoisyWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        # `async with` is how a consumer that stops early releases its long-poll immediately.
        async with _topic_only_durability.stream_agent_events(
            client, handle, poll_cooldown=timedelta(milliseconds=50)
        ) as first:
            first_event = await anext(first)

        rest = _topic_only_durability.stream_agent_events(
            client, handle, from_offset=first.offset + 1, poll_cooldown=timedelta(milliseconds=50)
        )
        received = await _collect(rest)
        await handle.result()

    # Offsets run over the whole stream, so the three items on the other topic are skipped rather
    # than renumbered: the agent's first event is at offset 3, and the sequence has gaps.
    assert first.offset == 3
    assert rest.offset > first.offset
    assert isinstance(received[-1], AgentRunResultEvent)
    assert isinstance(first_event, ModelResponseStartEvent)
    assert 'ModelResponseStartEvent' not in _kinds(received[:1])  # the first event was consumed above


# --- Event kinds from a newer worker --------------------------------------------------------------


@workflow.defn
class NewerWorkerWorkflow:
    """Publishes event kinds this version doesn't know between known events, as a newer worker would."""

    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()
        topic = self.events.stream.topic(TOPIC)
        topic.publish(PartStartEvent(index=0, part=TextPart('before')))
        topic.publish({'event_kind': 'future_event', 'payload': 1})
        topic.publish({'event_kind': 'future_event', 'payload': 2})
        topic.publish({'event_kind': 'other_future_event'})

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _topic_only_agent.run(prompt)
        return result.output


async def test_unknown_event_kinds_are_skipped(client: Client) -> None:
    """A consumer on an older version skips event kinds it can't decode, warning once per kind."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NewerWorkerWorkflow],
        plugins=[AgentPlugin(_topic_only_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            NewerWorkerWorkflow.run,
            args=['Hello'],
            id=f'{NewerWorkerWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        with pytest.warns(UserWarning, match='unknown kind') as warned:
            received = await _collect(
                _topic_only_durability.stream_agent_events(
                    client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
                )
            )
        await handle.result()

    assert [str(warning.message) for warning in warned] == snapshot(
        [
            "Skipping agent events of unknown kind 'future_event' on Workflow Stream topic 'agent_events': they were likely published by a worker running a newer version of Pydantic AI. Upgrade `pydantic-ai` in this consumer to receive them.",
            "Skipping agent events of unknown kind 'other_future_event' on Workflow Stream topic 'agent_events': they were likely published by a worker running a newer version of Pydantic AI. Upgrade `pydantic-ai` in this consumer to receive them.",
        ]
    )
    # The warning points at the code iterating the events, so a module-scoped warnings filter matches it.
    assert {warning.filename for warning in warned} == {__file__}
    assert received[0] == PartStartEvent(index=0, part=TextPart('before'))
    assert _kinds(received) == snapshot(
        [
            'PartStartEvent',
            'ModelResponseStartEvent',
            'PartStartEvent',
            'PartEndEvent',
            'ModelResponseEndEvent',
            'FunctionToolCallEvent',
            'FunctionToolResultEvent',
            'ModelResponseStartEvent',
            'PartStartEvent',
            'FinalResultEvent',
            'PartDeltaEvent',
            'PartDeltaEvent',
            'PartEndEvent',
            'ModelResponseEndEvent',
            'AgentRunResultEvent',
        ]
    )
    terminal = cast(AgentRunResultEvent[str], received[-1])
    assert isinstance(terminal, AgentRunResultEvent)
    assert terminal.result.output == 'Streamed response'


@workflow.defn
class MalformedEventWorkflow:
    """Publishes a known event kind with a payload that doesn't validate, then waits to be terminated."""

    @workflow.init
    def __init__(self, event: dict[str, Any]) -> None:
        self.events = AgentEventStream()
        self.events.stream.topic(TOPIC).publish(event)

    @workflow.run
    async def run(self, event: dict[str, Any]) -> None:
        await workflow.wait_condition(lambda: False)


@pytest.mark.parametrize(
    'event,errors',
    [
        pytest.param(
            {'event_kind': 'part_start', 'index': 'not-an-index'},
            [('int_parsing', ('part_start', 'index')), ('missing', ('part_start', 'part'))],
            id='bad-payload',
        ),
        pytest.param(
            {'event_kind': 'part_start', 'index': 0, 'part': {'part_kind': 'future_part'}},
            [('union_tag_invalid', ('part_start', 'part'))],
            id='unknown-nested-tag',
        ),
    ],
)
async def test_a_malformed_known_event_kind_still_raises(
    client: Client, event: dict[str, Any], errors: list[tuple[str, tuple[str, ...]]]
) -> None:
    """Only unknown top-level kinds are skipped: a known kind that fails to validate is a real error.

    That includes an unknown tag nested inside a known event, such as a part kind.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MalformedEventWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            MalformedEventWorkflow.run,
            event,
            id=f'{MalformedEventWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        try:
            async with stream_agent_events(client, handle, TOPIC, poll_cooldown=timedelta(milliseconds=50)) as events:
                with pytest.raises(ValidationError) as exc_info:
                    await anext(events)
        finally:
            await handle.terminate()

    assert [(error['type'], error['loc']) for error in exc_info.value.errors()] == errors


# --- Replay safety --------------------------------------------------------------------------------

_replay_handler_runs = 0


async def _workflow_side_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
    """A workflow-side handler installed with the same publisher the capability uses.

    `ProcessEventStream` runs in workflow code, which re-runs on replay. The publisher must not
    publish there -- and the whole run must not be re-published when a history is replayed.
    """
    global _replay_handler_runs
    _replay_handler_runs += 1
    await workflow_stream_event_handler(TOPIC)(ctx, stream)


_replay_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_replay_agent = Agent(
    _model,
    name='replay_stream_agent',
    tools=[get_answer],
    capabilities=[ProcessEventStream(_workflow_side_handler), _replay_durability],
)


@workflow.defn
class ReplayWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _replay_agent.run(prompt)
        return result.output


async def test_replay_does_not_duplicate_events(client: Client) -> None:
    global _replay_handler_runs
    _replay_handler_runs = 0

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ReplayWorkflow],
        plugins=[AgentPlugin(_replay_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ReplayWorkflow.run,
            args=['Hello'],
            id=f'{ReplayWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _replay_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        await handle.result()
        history = await handle.fetch_history()

    assert _replay_handler_runs > 0
    assert len([event for event in received if isinstance(event, PartDeltaEvent)]) == 2
    assert sum(1 for event in received if isinstance(event, AgentRunResultEvent)) == 1

    _replay_handler_runs = 0
    await Replayer(
        workflows=[ReplayWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    # The workflow-side handler ran again, and publishing from it was a no-op rather than a failure
    # or a second copy of the run on the topic.
    assert _replay_handler_runs > 0


# --- Continue-as-new ------------------------------------------------------------------------------

_declined_continuations: list[int] = []


async def _continue_as_new_with_stream(ctx: RunContext[object]) -> None:
    instance = cast(ContinueAsNewEnqueueWorkflow, workflow.instance())
    if instance.continues_as_new:
        await instance.events.stream.continue_as_new(lambda state: [True, instance.listener, ctx.messages, state])
    _declined_continuations.append(ctx.run_step)


def _listener() -> Literal['mutate', 'replace'] | None:
    return cast(ContinueAsNewEnqueueWorkflow, workflow.instance()).listener


@dataclass(kw_only=True)
class _RequestCheckEvent(CapabilityEvent, namespace='continue_as_new_stream_test', dispatch='immediate'):
    """Emitted before each model request, so its listeners have already run when the run may continue as new."""


_request_checks: list[int] = []
_listened: list[list[Any]] = []


@dataclass
class _RequestChecks(AbstractCapability[object]):
    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if _listener() is not None:
            await ctx.emit(_RequestCheckEvent())
        return request_context

    @on_event(_RequestCheckEvent)
    async def count(self, ctx: RunContext[object], event: _RequestCheckEvent) -> None:
        _request_checks.append(ctx.run_step)


_redacting_hooks = Hooks[object]()


@_redacting_hooks.on.event(EnqueuedMessagesEvent)
async def _redact(ctx: RunContext[object], event: EnqueuedMessagesEvent) -> EnqueuedMessagesEvent | None:
    """Redact delivered content from the event, in place or with a replacement; the history keeps the original."""
    if (listener := _listener()) is None:
        return None
    _listened.append(_user_prompts(event.messages))
    redacted = (ModelRequest(parts=[UserPromptPart('[redacted]')]),)
    if listener == 'replace':
        return replace(event, messages=redacted)
    event.messages = redacted
    return None


_handled: list[list[Any]] = []


async def _record_handled(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        if isinstance(event, EnqueuedMessagesEvent):
            _handled.append(_user_prompts(event.messages))


_continue_as_new_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    # The checks stay off the topic: their listeners running exactly once is what the tests count.
    event_stream_topic=WorkflowStreamTopic(TOPIC, events=lambda event: not isinstance(event, _RequestCheckEvent)),
    event_stream_handler=_record_handled,
    continue_as_new=_continue_as_new_with_stream,
)
_continue_as_new_agent = Agent(
    _model,
    name='continue_as_new_stream_agent',
    tools=[get_answer],
    capabilities=[_RequestChecks(), _redacting_hooks, _continue_as_new_durability],
)


@workflow.defn
class ContinueAsNewEnqueueWorkflow:
    """Enqueues content while the tool runs, so it's delivered at the request where Temporal suggests continuing."""

    @workflow.init
    def __init__(
        self,
        continues_as_new: bool,
        listener: Literal['mutate', 'replace'] | None,
        history: list[ModelMessage] | None = None,
        state: WorkflowStreamState | None = None,
    ) -> None:
        self.continues_as_new = continues_as_new
        self.listener: Literal['mutate', 'replace'] | None = listener
        self.events = AgentEventStream(prior_state=state)

    @workflow.run
    async def run(
        self,
        continues_as_new: bool,
        listener: Literal['mutate', 'replace'] | None,
        history: list[ModelMessage] | None = None,
        state: WorkflowStreamState | None = None,
    ) -> list[ModelMessage]:
        async with self.events:
            async with _continue_as_new_agent.iter(None if history else 'Hello', message_history=history) as run:
                async for node in run:
                    # Only for the tool call: a run that doesn't continue would otherwise enqueue at every answer.
                    if history is None and Agent.is_call_tools_node(node) and node.model_response.tool_calls:
                        run.enqueue('Follow-up')
        assert run.result is not None
        return run.result.all_messages()


async def _run_continue_as_new_enqueue_workflow(
    client: Client, *, continues_as_new: bool, listener: Literal['mutate', 'replace'] | None = None
) -> tuple[list[Any], list[ModelMessage], WorkflowHistory]:
    """Run the workflow to the end: the topic's events, the final messages, and the first run's history."""
    _handled.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ContinueAsNewEnqueueWorkflow],
        plugins=[AgentPlugin(_continue_as_new_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ContinueAsNewEnqueueWorkflow.run,
            args=[continues_as_new, listener, None, None],
            id=f'{ContinueAsNewEnqueueWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        if continues_as_new:
            # Subscribe once the first run is over: a poll that reaches it while it's closing for the continuation
            # fails the subscription. The successor carries the whole log, and waits for the subscriber to drain it.
            with pytest.raises(WorkflowContinuedAsNewError):
                await handle.result(follow_runs=False)
        received = await _collect(
            _continue_as_new_durability.stream_agent_events(
                client, client.get_workflow_handle(handle.id), poll_cooldown=timedelta(milliseconds=50)
            )
        )
        messages = await handle.result()
    history = await client.get_workflow_handle(handle.id, run_id=handle.first_execution_run_id).fetch_history()
    return received, messages, history


def _user_prompts(messages: Sequence[ModelMessage]) -> list[Any]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def _enqueued_prompts(received: list[Any]) -> list[list[Any]]:
    return [_user_prompts(event.messages) for event in received if isinstance(event, EnqueuedMessagesEvent)]


_CONTINUE_AS_NEW_ENQUEUE_KINDS = [
    'ModelResponseStartEvent',
    'PartStartEvent',
    'PartEndEvent',
    'ModelResponseEndEvent',
    'FunctionToolCallEvent',
    'FunctionToolResultEvent',
    'EnqueuedMessagesEvent',
    'ModelResponseStartEvent',
    'PartStartEvent',
    'FinalResultEvent',
    'PartDeltaEvent',
    'PartDeltaEvent',
    'PartEndEvent',
    'ModelResponseEndEvent',
    'AgentRunResultEvent',
]


async def _replay_continue_as_new_enqueue_workflow(history: WorkflowHistory) -> None:
    replay = await Replayer(
        workflows=[ContinueAsNewEnqueueWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


async def test_continue_as_new_publishes_the_enqueued_messages_event(client: Client) -> None:
    """Content delivered at the request where the run continues as new still has its event on the topic.

    The first run delivers the content and carries it into the successor's history, which never delivers it
    again, so the first run is the one that has to publish its `EnqueuedMessagesEvent`.
    """
    received, messages, history = await _run_continue_as_new_enqueue_workflow(client, continues_as_new=True)

    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert _kinds(received) == _CONTINUE_AS_NEW_ENQUEUE_KINDS
    assert _enqueued_prompts(received) == [['Follow-up']]
    # The `event_stream_handler` gets it too, from the first run only.
    assert _handled == [['Follow-up']]
    await _replay_continue_as_new_enqueue_workflow(history)


async def test_declined_continue_as_new_publishes_the_enqueued_messages_event_once(client: Client) -> None:
    """When `continue_as_new` declines, the events published ahead of it aren't published again by the stream."""
    _declined_continuations.clear()
    received, messages, history = await _run_continue_as_new_enqueue_workflow(client, continues_as_new=False)

    assert _declined_continuations
    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert _kinds(received) == _CONTINUE_AS_NEW_ENQUEUE_KINDS
    assert _handled == [['Follow-up']]
    # The handler activity ran ahead of `continue_as_new` and the stream then skipped the event; replay agrees.
    await _replay_continue_as_new_enqueue_workflow(history)


@pytest.mark.parametrize('listener', ['mutate', 'replace'])
@pytest.mark.parametrize('continues_as_new', [True, False])
async def test_continue_as_new_publishes_events_as_their_listeners_left_them(
    client: Client, continues_as_new: bool, listener: Literal['mutate', 'replace']
) -> None:
    """Buffered events reach their listeners before they're published ahead of `continue_as_new`, each exactly once.

    So the topic carries what a listener that redacts the event left, whether or not the run then continues, and
    an immediately dispatched event, whose listeners already ran when it was emitted, isn't dispatched again. The
    topic leaves those out, so the filter applies to what's published ahead too.
    """
    _request_checks.clear()
    _listened.clear()
    warns = (
        pytest.warns(PydanticAIDeprecationWarning, match='returning a replacement event')
        if listener == 'replace'
        else nullcontext()
    )
    with warns:
        received, messages, _ = await _run_continue_as_new_enqueue_workflow(
            client, continues_as_new=continues_as_new, listener=listener
        )

    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert _listened == [['Follow-up']]
    assert _enqueued_prompts(received) == [['[redacted]']]
    assert _handled == [['[redacted]']]
    # One check per model request: the successor makes the third.
    assert len(_request_checks) == (3 if continues_as_new else 2)
    assert _kinds(received) == _CONTINUE_AS_NEW_ENQUEUE_KINDS


async def test_continue_as_new_replays_a_history_recorded_without_publishing_buffered_events(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that continued as new before buffered events were published ahead of it replays unchanged.

    Unsandboxed, so the patched `workflow.patched` is the one the workflow calls.
    """

    # Without this change's patch markers, the workflow runs the way it did before: the buffered events are lost.
    real_patched = workflow.patched

    def unpatched(patch_id: str) -> bool:
        return patch_id not in {
            'pydantic_ai:publish_buffered_events_before_continue_as_new',
            'pydantic_ai:deliver_buffered_events_before_continue_as_new',
        } and real_patched(patch_id)

    monkeypatch.setattr(workflow, 'patched', unpatched)
    received, messages, history = await _run_continue_as_new_enqueue_workflow(client, continues_as_new=True)
    monkeypatch.undo()

    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert 'EnqueuedMessagesEvent' not in _kinds(received)
    assert _handled == []
    await _replay_continue_as_new_enqueue_workflow(history)


# Without a topic, there is nothing to publish ahead of `continue_as_new`, but the listeners still run ahead of it.


@dataclass
class _FollowUpHeard(CustomEvent, name='continue_as_new_follow_up_heard'):
    """Emitted by a listener while the buffered events are delivered, so it lands behind them in the buffer."""


_topicless_listened: list[list[Any]] = []
_topicless_heard: list[str] = []
_topicless_handled: list[str] = []
_topicless_hooks = Hooks[object]()


@_topicless_hooks.on.event(EnqueuedMessagesEvent)
async def _listen_topicless(ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
    _topicless_listened.append(_user_prompts(event.messages))
    await ctx.emit(_FollowUpHeard())


@_topicless_hooks.on.event(_FollowUpHeard)
async def _hear_follow_up(ctx: RunContext[object], event: _FollowUpHeard) -> None:
    _topicless_heard.append(event.name)


async def _record_topicless_handled(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        if isinstance(event, EnqueuedMessagesEvent | _FollowUpHeard):
            _topicless_handled.append(type(event).__name__)


class _ContinuesAsNew(Protocol):
    """A workflow whose first run continues as new: `TopiclessContinueAsNewWorkflow` or `ListenerBoundContinueAsNewWorkflow`."""

    continues_as_new: bool


def _continue_as_new_without_stream(ctx: RunContext[object]) -> None:
    if cast(_ContinuesAsNew, workflow.instance()).continues_as_new:
        workflow.continue_as_new(args=[False, ctx.messages])


_topicless_agent = Agent(
    _model,
    name='topicless_continue_as_new_agent',
    tools=[get_answer],
    capabilities=[
        _topicless_hooks,
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_record_topicless_handled,
            continue_as_new=_continue_as_new_without_stream,
        ),
    ],
)


@workflow.defn
class TopiclessContinueAsNewWorkflow:
    @workflow.init
    def __init__(self, continues_as_new: bool, history: list[ModelMessage] | None = None) -> None:
        self.continues_as_new = continues_as_new

    @workflow.run
    async def run(self, continues_as_new: bool, history: list[ModelMessage] | None = None) -> list[ModelMessage]:
        async with _topicless_agent.iter(None if history else 'Hello', message_history=history) as run:
            async for node in run:
                if history is None and Agent.is_call_tools_node(node) and node.model_response.tool_calls:
                    run.enqueue('Follow-up')
        assert run.result is not None
        return run.result.all_messages()


@pytest.mark.parametrize('continues_as_new', [True, False])
async def test_continue_as_new_without_a_topic_dispatches_buffered_events_once(
    client: Client, continues_as_new: bool
) -> None:
    """An `on_event` listener sees the event of content delivered where the run continues as new, exactly once.

    So do the listeners of an event that listener emits during that delivery, and the `event_stream_handler` gets both.
    """
    _topicless_listened.clear()
    _topicless_heard.clear()
    _topicless_handled.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TopiclessContinueAsNewWorkflow],
        plugins=[AgentPlugin(_topicless_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            TopiclessContinueAsNewWorkflow.run,
            args=[continues_as_new, None],
            id=f'{TopiclessContinueAsNewWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        messages = await handle.result()
    latest = await client.get_workflow_handle(handle.id).describe()
    history = await client.get_workflow_handle(handle.id, run_id=handle.first_execution_run_id).fetch_history()

    assert (latest.run_id != handle.first_execution_run_id) is continues_as_new
    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert _topicless_listened == [['Follow-up']]
    assert _topicless_heard == ['continue_as_new_follow_up_heard']  # once, not again at the stream position
    assert _topicless_handled == ['EnqueuedMessagesEvent', '_FollowUpHeard']
    assert 'pydantic_ai:deliver_buffered_events_before_continue_as_new' in _patch_ids(history)
    replay = await Replayer(
        workflows=[TopiclessContinueAsNewWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


def _patch_ids(history: WorkflowHistory) -> set[str]:
    """The IDs of the `workflow.patched()` markers recorded in `history`."""
    return {
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.marker_recorded_event_attributes.marker_name == 'core_patch'
    }


_endless_heard: list[str] = []
_endless_hooks = Hooks[object]()


@_endless_hooks.on.event(EnqueuedMessagesEvent)
async def _start_answering(ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
    await ctx.emit(_FollowUpHeard())


@_endless_hooks.on.event(_FollowUpHeard)
async def _answer_every_follow_up(ctx: RunContext[object], event: _FollowUpHeard) -> None:
    _endless_heard.append(event.name)
    await ctx.emit(_FollowUpHeard())


_endless_agent = Agent(
    _model,
    name='endless_listener_continue_as_new_agent',
    tools=[get_answer],
    capabilities=[
        _endless_hooks,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, continue_as_new=_continue_as_new_without_stream),
    ],
)


def _calling_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """`_tool_calling_stream` without streaming: with nothing listening to the events, the run doesn't stream."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('get_answer', {})])
    return ModelResponse(parts=[TextPart('Answered')])


_unlistened_agent = Agent(
    FunctionModel(_calling_model),
    name='unlistened_continue_as_new_agent',
    tools=[get_answer],
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, continue_as_new=_continue_as_new_without_stream)
    ],
)


@workflow.defn
class ListenerBoundContinueAsNewWorkflow:
    """Like `TopiclessContinueAsNewWorkflow`, with either a listener that never stops emitting or no listener at all."""

    @workflow.init
    def __init__(self, listens: bool, history: list[ModelMessage] | None = None) -> None:
        self.continues_as_new = history is None

    @workflow.run
    async def run(self, listens: bool, history: list[ModelMessage] | None = None) -> list[ModelMessage]:
        agent = _endless_agent if listens else _unlistened_agent
        async with agent.iter(None if history else 'Hello', message_history=history) as run:
            async for node in run:
                if history is None and Agent.is_call_tools_node(node) and node.model_response.tool_calls:
                    run.enqueue('Follow-up')
        assert run.result is not None
        return run.result.all_messages()


async def _start_listener_bound_workflow(client: Client, *, listens: bool) -> WorkflowHandle[Any, list[ModelMessage]]:
    return await client.start_workflow(
        ListenerBoundContinueAsNewWorkflow.run,
        args=[listens, None],
        id=f'{ListenerBoundContinueAsNewWorkflow.__name__}-{uuid.uuid4()}',
        task_queue=TASK_QUEUE,
    )


async def test_continue_as_new_stops_delivering_to_a_listener_that_keeps_emitting(client: Client) -> None:
    """Delivery ahead of `continue_as_new` gives up on a listener that answers every event with another one."""
    _endless_heard.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ListenerBoundContinueAsNewWorkflow],
        plugins=[AgentPlugin(_endless_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await _start_listener_bound_workflow(client, listens=True)
        with pytest.raises(WorkflowFailureError) as exc_info:
            await handle.result()

    assert 'still emitting events after 100 rounds' in str(exc_info.value.__cause__)
    # The first of the 100 rounds delivers the `EnqueuedMessagesEvent`, each of the others one `_FollowUpHeard`.
    assert len(_endless_heard) == 99


async def test_continue_as_new_without_a_listener_or_handler_delivers_nothing(client: Client) -> None:
    """With nothing to deliver the buffered events to, the run continues as new without recording the patch marker."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ListenerBoundContinueAsNewWorkflow],
        plugins=[AgentPlugin(_unlistened_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await _start_listener_bound_workflow(client, listens=False)
        messages = await handle.result()
    latest = await client.get_workflow_handle(handle.id).describe()
    history = await client.get_workflow_handle(handle.id, run_id=handle.first_execution_run_id).fetch_history()

    assert latest.run_id != handle.first_execution_run_id
    assert _user_prompts(messages) == ['Hello', 'Follow-up']
    assert 'pydantic_ai:deliver_buffered_events_before_continue_as_new' not in _patch_ids(history)


# --- Guards and validation ------------------------------------------------------------------------


@workflow.defn
class StreamlessWorkflow:
    """A workflow that forgot to host an `AgentEventStream`."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _streamless_agent.run(prompt)).output


_streamless_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_topic=TOPIC)
_streamless_agent = Agent(
    TestModel(custom_output_text='done'), name='streamless', capabilities=[_streamless_durability]
)


async def test_a_workflow_without_an_event_stream_fails_clearly(client: Client) -> None:

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamlessWorkflow],
        plugins=[AgentPlugin(_streamless_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamlessWorkflow.run,
            args=['Hello'],
            id=f'{StreamlessWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        with pytest.raises(WorkflowFailureError) as exc_info:
            await handle.result()

    assert 'needs its workflow to host an `AgentEventStream`' in str(exc_info.value.__cause__)


async def test_the_topic_is_transparent_outside_a_workflow() -> None:
    """An agent configured for Temporal streaming still runs normally outside one."""
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    agent = Agent(
        TestModel(custom_output_text='done'),
        name='outside_topic',
        capabilities=[TemporalDurability(event_stream_topic=TOPIC, event_stream_handler=handler)],
    )
    assert (await agent.run('Hello')).output == 'done'
    assert any(isinstance(event, PartStartEvent) for event in events)

    # Without a handler the topic is inert outside a workflow, rather than forcing a streamed run.
    plain = Agent(
        TestModel(custom_output_text='done'),
        name='outside_topic_no_handler',
        capabilities=[TemporalDurability(event_stream_topic=TOPIC)],
    )
    assert (await plain.run('Hello')).output == 'done'


async def test_the_publisher_rejects_a_standalone_activity() -> None:
    """An activity started directly on the client has no workflow stream to publish to."""
    handler = workflow_stream_event_handler(TOPIC)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='standalone-run')
    env = ActivityEnvironment()
    env.info = replace(env.info, workflow_id=None, workflow_run_id=None)

    send, receive = anyio.create_memory_object_stream[AgentStreamEvent](0)
    async with send, receive:
        with pytest.raises(UserError, match='can only publish from an activity scheduled by a workflow'):
            await env.run(handler, ctx, receive)


@pytest.mark.parametrize('batch_interval', [timedelta(0), timedelta(milliseconds=-1)])
def test_a_topic_rejects_a_non_positive_batch_interval(batch_interval: timedelta) -> None:
    with pytest.raises(UserError, match='batch interval must be greater than zero'):
        WorkflowStreamTopic(TOPIC, batch_interval=batch_interval)


def test_a_topic_needs_a_name() -> None:
    with pytest.raises(UserError, match='needs a name'):
        WorkflowStreamTopic('')


async def test_streaming_without_a_topic_is_rejected(client: Client) -> None:
    durability = TemporalDurability[None]()
    with pytest.raises(UserError, match='has no `event_stream_topic`'):
        durability.stream_agent_events(client, client.get_workflow_handle('some-workflow'))


@pytest.mark.parametrize('poll_cooldown', [timedelta(0), timedelta(milliseconds=-1)])
async def test_streaming_rejects_a_non_positive_poll_cooldown(client: Client, poll_cooldown: timedelta) -> None:
    with pytest.raises(UserError, match='poll cooldown must be greater than zero'):
        stream_agent_events(
            client,
            client.get_workflow_handle('some-workflow'),
            TOPIC,
            poll_cooldown=poll_cooldown,
        )


async def test_the_publisher_passes_a_wrapped_handler_the_stream_outside_an_activity() -> None:
    """Composed explicitly and run outside an activity, the wrapped handler still sees every event."""
    seen: list[AgentStreamEvent] = []

    async def inner(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            seen.append(event)

    agent = Agent(
        TestModel(custom_output_text='done'),
        name='composed_handler',
        capabilities=[TemporalDurability(event_stream_handler=workflow_stream_event_handler(TOPIC, handler=inner))],
    )
    assert (await agent.run('Hello')).output == 'done'
    assert any(isinstance(event, PartStartEvent) for event in seen)


# --- Driving a UI protocol over the workflow boundary ---------------------------------------------
#
# The shape the Temporal docs document: the HTTP handler turns the request into a protocol stream,
# and the workflow rebuilds the run arguments from the same request body. These tests run that code
# rather than a hand-built run input, so the documented flow is the thing under test.

with workflow.unsafe.imports_passed_through():
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter


def _request_body(text: str = 'Hello') -> bytes:
    """What a Vercel AI frontend POSTs to a chat endpoint."""
    return json.dumps(
        {
            'trigger': 'submit-message',
            'id': 'chat-1',
            'messages': [{'id': 'msg-1', 'role': 'user', 'parts': [{'type': 'text', 'text': text}]}],
        }
    ).encode()


@workflow.defn
class ChatWorkflow:
    @workflow.init
    def __init__(self, body: bytes) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, body: bytes) -> str:
        adapter = VercelAIAdapter(agent=_agent, run_input=VercelAIAdapter.build_run_input(body))
        async with self.events:
            result = await _agent.run(
                message_history=adapter.messages,
                deferred_tool_results=adapter.deferred_tool_results,
                conversation_id=adapter.conversation_id,
            )
        return result.output


def _chat_adapter(body: bytes) -> VercelAIAdapter[Any, Any]:
    """What the HTTP handler builds, from the same body it hands the workflow."""
    return VercelAIAdapter(agent=_agent, run_input=VercelAIAdapter.build_run_input(body))


async def test_the_events_drive_a_ui_adapter(client: Client) -> None:
    """The point of the terminal event: the stream is what a `UIAdapter` already consumes.

    The handler starts the workflow and serves the protocol stream straight from the topic, with
    `on_complete` receiving the run result exactly as it would for an in-process run.
    """
    completed: list[str] = []

    async def on_complete(result: Any) -> None:
        completed.append(result.output)

    body = _request_body()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ChatWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ChatWorkflow.run,
            args=[body],
            id=f'{ChatWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        chunks = await _collect(
            _chat_adapter(body).transform_stream(
                _durability.stream_agent_events(
                    client, handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
                ),
                on_complete=on_complete,
            )
        )
        output = await handle.result()

    # The workflow received the frontend's message, not the raw bytes.
    assert 'TextDeltaChunk' in _kinds(chunks)
    assert 'ToolInputAvailableChunk' in _kinds(chunks)
    assert 'ToolOutputAvailableChunk' in _kinds(chunks)
    assert completed == [output] == ['Streamed response']

    # `transform_stream` needs the terminal event to close the protocol out; without it the stream
    # would end mid-message and the frontend would never see the run finish.
    assert _kinds(chunks)[-2:] == ['FinishChunk', 'DoneChunk']


async def test_a_reattached_ui_replays_the_whole_run(client: Client) -> None:
    """A frontend that drops mid-run gets the same message back when it reconnects.

    The stream is the workflow's own state, so a consumer that reattaches from offset 0 replays
    every event the run has produced so far and keeps going from there. That is what lets a browser
    refresh, or a crashed HTTP process, resume a run it did not start: the reattaching endpoint has
    only the workflow ID and the stored request body, never a handle on the run itself.
    """
    completed: list[str] = []

    async def on_complete(result: Any) -> None:
        completed.append(result.output)

    body = _request_body()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ChatWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        workflow_id = f'{ChatWorkflow.__name__}-{uuid.uuid4()}'
        await client.start_workflow(ChatWorkflow.run, args=[body], id=workflow_id, task_queue=TASK_QUEUE)

        # The first connection drops after a couple of chunks, the way a closed browser tab does.
        dropped: list[Any] = []
        async with _durability.stream_agent_events(
            client, client.get_workflow_handle(workflow_id), output_type=str, poll_cooldown=timedelta(milliseconds=50)
        ) as interrupted:
            async for chunk in _chat_adapter(body).transform_stream(interrupted):
                dropped.append(chunk)
                if len(dropped) == 2:
                    break

        # The reattaching endpoint holds only the workflow ID and the stored body.
        reattached_handle = client.get_workflow_handle(workflow_id)
        reattached = await _collect(
            _chat_adapter(body).transform_stream(
                _durability.stream_agent_events(
                    client, reattached_handle, output_type=str, poll_cooldown=timedelta(milliseconds=50)
                ),
                on_complete=on_complete,
            )
        )
        output = await reattached_handle.result()

    assert len(dropped) == 2
    assert _kinds(reattached[: len(dropped)]) == _kinds(dropped)
    assert len(reattached) > len(dropped)
    assert 'TextDeltaChunk' in _kinds(reattached)
    assert 'ToolOutputAvailableChunk' in _kinds(reattached)
    assert completed == [output]


# --- Response boundaries on the topic -----------------------------------------------------------


_boundaries_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    model_activity_config=ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60),
        retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(milliseconds=10)),
    ),
    event_stream_topic=TOPIC,
)
_boundaries_agent = Agent(
    FunctionModel(_tool_calling_model, stream_function=_stream_failing_on_the_first_activity_attempt),
    name='boundaries_stream_agent',
    capabilities=[_boundaries_durability],
)


@workflow.defn
class BoundariesStreamWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _boundaries_agent.run(prompt)
        return result.output


async def test_a_retried_activity_closes_the_previous_execution_as_superseded(client: Client) -> None:
    """Each execution's response is opened and closed on the topic.

    The first execution sends its own `'failed'` end before Temporal retries it, and the retry closes it again as
    `'superseded'` before it starts: a consumer applies the first end of each origin. Replaying the run's history
    shows the boundaries, which the activity publishes, add no workflow commands.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BoundariesStreamWorkflow],
        plugins=[AgentPlugin(_boundaries_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            BoundariesStreamWorkflow.run,
            args=['Hello'],
            id=f'{BoundariesStreamWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _boundaries_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        assert await handle.result() == 'Hello'
        history = await handle.fetch_history()

    run_id = cast(AgentRunResultEvent[str], received.pop()).result.run_id
    first = ModelResponseOrigin(run_id=run_id, run_step=1)
    second = ModelResponseOrigin(run_id=run_id, run_step=1, execution_attempt=2)
    assert received == snapshot(
        [
            ModelResponseStartEvent(
                origin=ANY,
                model_name='function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                provider_name=None,
            ),
            PartStartEvent(index=0, part=TextPart(content='Hel')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            ModelResponseEndEvent(
                origin=ANY,
                status='failed',
                response=ModelResponse(
                    parts=[TextPart(content='Hel')],
                    usage=RequestUsage(input_tokens=50, output_tokens=1),
                    model_name='function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                    model_id='function:function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                    timestamp=IsDatetime(),
                    run_id=run_id,
                    conversation_id=IsStr(),
                    state='interrupted',
                ),
                error='RuntimeError: connection lost',
            ),
            ModelResponseEndEvent(origin=ANY, status='superseded', response=None),
            ModelResponseStartEvent(
                origin=ANY,
                model_name='function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                provider_name=None,
            ),
            PartStartEvent(index=0, part=TextPart(content='Hello')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartEndEvent(index=0, part=TextPart(content='Hello')),
            ModelResponseEndEvent(
                origin=ANY,
                status='complete',
                response=ModelResponse(
                    parts=[TextPart(content='Hello')],
                    usage=RequestUsage(input_tokens=50, output_tokens=1),
                    model_name='function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                    model_id='function:function:_tool_calling_model:_stream_failing_on_the_first_activity_attempt',
                    timestamp=IsDatetime(),
                    run_id=run_id,
                    conversation_id=IsStr(),
                ),
            ),
        ]
    )
    assert [event.origin for event in received] == [first] * 5 + [second] * 5

    await Replayer(
        workflows=[BoundariesStreamWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)


_in_activity_events: list[AgentStreamEvent] = []


async def _record_in_activity(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _in_activity_events.append(event)


_unbounded_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_topic=WorkflowStreamTopic(
        TOPIC, events=lambda event: not isinstance(event, ModelResponseStartEvent | ModelResponseEndEvent)
    ),
    event_stream_handler=_record_in_activity,
)
_unbounded_agent = Agent(
    _model,
    name='unbounded_stream_agent',
    deps_type=type(None),
    tools=[get_answer],
    capabilities=[_unbounded_durability],
)


@workflow.defn
class UnboundedStreamWorkflow:
    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await _unbounded_agent.run(prompt)
        return result.output


async def test_an_events_filter_keeps_response_boundaries_off_the_topic(client: Client) -> None:
    """An `events` filter keeps the boundaries from a subscriber on a release before 2.77, which can't decode them.

    The activity's own event stream handler still gets them.
    """
    _in_activity_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnboundedStreamWorkflow],
        plugins=[AgentPlugin(_unbounded_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            UnboundedStreamWorkflow.run,
            args=['Hello'],
            id=f'{UnboundedStreamWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        received = await _collect(
            _unbounded_durability.stream_agent_events(client, handle, poll_cooldown=timedelta(milliseconds=50))
        )
        await handle.result()

    assert not any(isinstance(event, ModelResponseStartEvent | ModelResponseEndEvent) for event in received)
    assert [
        type(event).__name__
        for event in _in_activity_events
        if isinstance(event, ModelResponseStartEvent | ModelResponseEndEvent)
    ] == ['ModelResponseStartEvent', 'ModelResponseEndEvent', 'ModelResponseStartEvent', 'ModelResponseEndEvent']
