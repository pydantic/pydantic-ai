from __future__ import annotations

import asyncio
import sys
import uuid
import warnings
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from typing import Any

import anyio
import pytest

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    FunctionToolset,
    ModelMessage,
    ModelRequest,
    ModelRequestTimeout,
    ModelResponse,
    NativeOutput,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    RunTimedOut,
    RunUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    Hooks,
    ModelFallback,
    ProcessEventStream,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
)
from pydantic_ai.durable_exec._operation import (
    EventStreamHandlerParams,
    event_stream_handler_params,
    handled_events,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    UserError,
)
from pydantic_ai.models import (
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.realtime import RealtimeModel, RealtimeModelProfile, RealtimeModelSettings, WebRTCSession
from pydantic_ai.realtime.codec import RealtimeCodecEvent, RealtimeConnection, RealtimeInput, ResponseDone
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets._dynamic import DynamicToolset

from ...continuation_utils import ScriptedContinuationModel, StreamSegment, scripted_response
from ...realtime_connections import InferredConnection

try:
    from temporalio import activity, workflow
    from temporalio.client import (
        Client,
        WorkflowFailureError,
        WorkflowHistory,
    )
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.exceptions import (
        ActivityError,
        ApplicationError,
    )
    from temporalio.worker import (
        Replayer,
        UnsandboxedWorkflowRunner,
        Worker,
    )
    from temporalio.workflow import (
        ActivityCancellationType,
        ActivityConfig,
        NondeterminismError,
    )

    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._transports import _EventStreamHandlerTransport


except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)


# The 3.14 durable-exec CI leg takes this skip; every other leg falls through. `lax` rather than
# plain because which of the two arms a run measures depends on its Python version.
if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )


with workflow.unsafe.imports_passed_through():
    # Workaround for a race condition when running `logfire.info` inside an activity with attributes to serialize and pandas importable:
    # AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
    try:
        import pandas  # pyright: ignore[reportUnusedImport] # noqa: F401
    except ImportError:  # pragma: lax no cover
        pass

    # https://github.com/temporalio/sdk-python/blob/3244f8bffebee05e0e7efefb1240a75039903dda/tests/test_client.py#L112C1-L113C1

    from ..._inline_snapshot import snapshot
    from ...clock_utils import LONG_TIMEOUT, Clock
    from ..preamble_text import (
        RunAndStreamResult,
        StructuredOutput,
        plain_run_and_stream,
        preamble_text_agents,
        preamble_text_before_output_tool,
        run_and_stream,
    )
    from ..queued_output import streamed_output, streamed_queued_output_agent
    from ..streamed_deferred_call import run_stream_output, streamed_deferred_call_agent

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        StreamDurableAgentWorkflow,
        _durability_reveal_tool,  # pyright: ignore[reportPrivateUsage]
        _scheduled_activity_count,  # pyright: ignore[reportPrivateUsage]
        _stream_durable_agent,  # pyright: ignore[reportPrivateUsage]
        _stream_events_collected,  # pyright: ignore[reportPrivateUsage]
        _stream_fn_model,  # pyright: ignore[reportPrivateUsage]
        _stream_model_events_in_activity,  # pyright: ignore[reportPrivateUsage]
        scheduled_activity_types,
    )


# `TemporalAgent` is deprecated in favor of `capabilities=[TemporalDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. module-level construction of `TemporalAgent`).
warnings.filterwarnings('ignore', message='`TemporalAgent` is deprecated', category=PydanticAIDeprecationWarning)

# No `xdist_group`: see `temporal_env` in `conftest.py`.
pytestmark = [
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


model_request_user_ids: list[str | None] = []


_user_id_recorder: Agent[object, str] = Agent(TestModel(), name='durability_user_id_recorder')


@_user_id_recorder.instructions
def _record_recorder_user_id(ctx: RunContext[object]) -> str:
    model_request_user_ids.append(ctx.user_id)
    return ''


async def _record_model_request_user_id(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A run started inside the model request activity inherits the user the activity bound.
    await _user_id_recorder.run('inside the model request')
    return ModelResponse(parts=[TextPart('ok')])


user_id_model_agent = Agent(
    FunctionModel(_record_model_request_user_id),
    name='durability_user_id_model',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UserIdModelWorkflow:
    @workflow.run
    async def run(self, user_id: str) -> str:
        return (await user_id_model_agent.run('Hi', user_id=user_id)).output


async def test_durability_model_request_activity_sees_user_id(client: Client):
    """A model request in an activity, outside the run's own context, gets the run's `user_id` from the serialized context."""
    model_request_user_ids.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UserIdModelWorkflow],
        plugins=[AgentPlugin(user_id_model_agent)],
    ):
        await client.execute_workflow(
            UserIdModelWorkflow.run, args=['u-42'], id=UserIdModelWorkflow.__name__, task_queue=TASK_QUEUE
        )
    assert model_request_user_ids == ['u-42']


async def _record_streamed_request_user_id(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # A run started inside the streamed model request activity inherits the user the activity bound.
    await _user_id_recorder.run('inside the streamed model request')
    yield 'ok'


async def _record_stream_handler_user_id(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _event in stream:
        pass
    await _user_id_recorder.run('inside the event stream handler')


user_id_streamed_model_agent = Agent(
    FunctionModel(stream_function=_record_streamed_request_user_id),
    name='durability_user_id_streamed_model',
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_record_stream_handler_user_id)
    ],
)


@workflow.defn
class UserIdStreamedModelWorkflow:
    @workflow.run
    async def run(self, user_id: str) -> str:
        return (await user_id_streamed_model_agent.run('Hi', user_id=user_id)).output


async def test_durability_streamed_model_request_activity_sees_user_id(client: Client):
    """The streamed model request activity, which also runs the event stream handler, gets the run's `user_id` too."""
    model_request_user_ids.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UserIdStreamedModelWorkflow],
        plugins=[AgentPlugin(user_id_streamed_model_agent)],
    ):
        await client.execute_workflow(
            UserIdStreamedModelWorkflow.run,
            args=['u-42'],
            id=UserIdStreamedModelWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    # Once from the streaming model, once from the event stream handler.
    assert model_request_user_ids == ['u-42', 'u-42']


_backup_streamed: list[str] = []


def _late_stream_failure_agent(name: str, *, fail_after_output: bool) -> Agent[object, str]:
    """An agent whose model fails partway through a stream, or before it, with a `ModelFallback` to another model."""

    class PrimaryModel(FunctionModel):
        """The prompt can make the stream report a value its response can't carry across the activity boundary."""

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[Any] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                prompt = next(part.content for part in messages[0].parts if isinstance(part, UserPromptPart))
                if prompt == 'unwritable':
                    stream.provider_details = {'a': object()}
                elif prompt == 'unreadable':
                    stream.usage.input_tokens = 1.5  # pyright: ignore[reportAttributeAccessIssue]
                elif prompt == 'no_usable_part':
                    get = stream.get
                    part = TextPart('partial', provider_details={'a': object()})
                    stream.get = lambda: replace(get(), parts=[part])
                yield stream

    async def primary(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if fail_after_output:
            yield 'partial'
        raise ModelAPIError('primary', 'stream broke')

    async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _backup_streamed.append(name)
        yield 'from backup'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in stream:
            pass

    return Agent(
        PrimaryModel(stream_function=primary, model_name='primary'),
        deps_type=object,
        name=name,
        capabilities=[
            ModelFallback('backup'),
            TemporalDurability(
                activity_config=BASE_ACTIVITY_CONFIG,
                models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
                event_stream_handler=handler,
            ),
        ],
    )


late_stream_failure_agent = _late_stream_failure_agent('durability_late_stream_failure', fail_after_output=True)


early_stream_failure_agent = _late_stream_failure_agent('durability_early_stream_failure', fail_after_output=False)


@workflow.defn
class LateStreamFailureWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, int, int, int]:
        usage = RunUsage()
        try:
            output = (await late_stream_failure_agent.run(prompt, usage=usage)).output
        except ModelAPIError as error:
            output = f'raised: {error.message}'
        return output, usage.input_tokens, usage.output_tokens, usage.requests


@workflow.defn
class EarlyStreamFailureWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await early_stream_failure_agent.run(prompt)).output


@pytest.mark.parametrize(
    'prompt,input_tokens,output_tokens',
    [
        pytest.param('hello', 50, 1, id='readable'),
        pytest.param('unwritable', 50, 1, id='unwritable'),
        # The usage doesn't validate, so it's left out of what crosses.
        pytest.param('unreadable', 0, 0, id='unreadable'),
        pytest.param('no_usable_part', 50, 1, id='no_usable_part'),
    ],
)
@pytest.mark.filterwarnings('ignore:Pydantic serializer warnings')
async def test_durability_stream_failing_after_output_does_not_fall_back(
    client: Client, prompt: str, input_tokens: int, output_tokens: int
):
    """A stream that fails after producing output in its activity is raised, not fallen back from.

    Its usage counts, unless it holds a value that doesn't validate, which leaves it out.

    The activity delivers the output to the event handler before the workflow sees the stream, as outside durable
    execution, where only a stream that fails before its first event falls back. The error crosses the activity
    boundary with what the stream produced, so the interrupted response is committed with its usage.
    """
    _backup_streamed.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LateStreamFailureWorkflow],
        plugins=[AgentPlugin(late_stream_failure_agent)],
    ):
        result = await client.execute_workflow(
            LateStreamFailureWorkflow.run,
            args=[prompt],
            id=f'{LateStreamFailureWorkflow.__name__}-{prompt}',
            task_queue=TASK_QUEUE,
        )
    assert result == ('raised: stream broke', input_tokens, output_tokens, 1)
    assert _backup_streamed == []


async def test_durability_stream_failing_before_output_falls_back(client: Client):
    """A stream that fails before producing any output still falls back to the next model."""
    _backup_streamed.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EarlyStreamFailureWorkflow],
        plugins=[AgentPlugin(early_stream_failure_agent)],
    ):
        output = await client.execute_workflow(
            EarlyStreamFailureWorkflow.run,
            args=['hello'],
            id=EarlyStreamFailureWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'from backup'
    assert _backup_streamed == ['durability_early_stream_failure']


async def test_durability_stream_stuck_on_an_unreadable_response_gets_the_model_error():
    """A history recorded before the response was checked, whose workflow task failed reading it, now replays."""
    from .main_recorded_unreadable_response import (
        MAIN_RECORDED_UNREADABLE_HISTORY,
        MAIN_RECORDED_UNREADABLE_WORKFLOW_ID,
        MainRecordedUnreadableWorkflow,
        run_errors,
    )

    run_errors.clear()
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_UNREADABLE_WORKFLOW_ID, MAIN_RECORDED_UNREADABLE_HISTORY.read_text()
    )
    [failed] = [e for e in history.events if e.HasField('activity_task_failed_event_attributes')]
    payloads = failed.activity_task_failed_event_attributes.failure.application_failure_info.details.payloads
    [detail] = pydantic_data_converter.payload_converter.from_payloads(payloads)
    assert detail['pydantic_ai_streamed_before_failing']['usage']['input_tokens'] == 1.5

    await Replayer(
        workflows=[MainRecordedUnreadableWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)

    assert [(type(e), str(e)) for e in run_errors] == [
        (ModelHTTPError, 'status_code: 503, model_name: fractional-usage, body: None')
    ]


# --- Model errors reach workflow code with their original type ---


def _overloaded_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(503, 'overloaded-model', body={'error': 'overloaded'}, headers={'Retry-After': '7'})


async def _overloaded_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelHTTPError(503, 'overloaded-model', body={'error': 'overloaded'}, headers={'Retry-After': '7'})
    yield ''  # pragma: no cover


def _broken_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ValueError('not a model error')


def _describe(error: Exception) -> str:
    if isinstance(error, ModelHTTPError):
        return f'{type(error).__name__} {error.status_code} {error.retry_after} {error.body}'
    return type(error).__name__


async def _describe_model_error(
    ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
) -> ModelResponse:
    """Recover with a description of the error the hook received in workflow code."""
    return ModelResponse(parts=[TextPart(_describe(error))])


async def _drain_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


def _model_error_agent(name: str, model: FunctionModel, *, streamed: bool = False) -> Agent[None, str]:
    # A failure to open a streamed request isn't handed to `on_model_request_error`, so the streamed
    # agent lets the error reach the workflow, which describes it instead.
    capabilities: list[AbstractCapability[None]] = (
        [ProcessEventStream(_drain_events)] if streamed else [Hooks[None](model_request_error=_describe_model_error)]
    )
    capabilities.append(TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG))
    return Agent(model, name=name, deps_type=type(None), capabilities=capabilities)


model_error_agent = _model_error_agent('durability_model_error', FunctionModel(_overloaded_model_fn))


streamed_model_error_agent = _model_error_agent(
    'durability_streamed_model_error', FunctionModel(stream_function=_overloaded_stream_fn), streamed=True
)


other_error_agent = _model_error_agent('durability_other_error', FunctionModel(_broken_model_fn))


@workflow.defn
class ModelErrorWorkflow:
    @workflow.run
    async def run(self, agent_name: str) -> str:
        agent = {agent.name: agent for agent in (model_error_agent, streamed_model_error_agent, other_error_agent)}[
            agent_name
        ]
        try:
            return (await agent.run('hello')).output
        except ModelHTTPError as error:
            return _describe(error)


@pytest.mark.parametrize(
    'agent',
    [pytest.param(model_error_agent, id='request'), pytest.param(streamed_model_error_agent, id='stream')],
)
async def test_durability_model_error_reaches_workflow_with_its_type(client: Client, agent: Agent[None, str]):
    """A model activity's `ModelHTTPError` reaches workflow code as itself, fields included, not as `ActivityError`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ModelErrorWorkflow],
        plugins=[AgentPlugin(agent)],
    ):
        output = await client.execute_workflow(
            ModelErrorWorkflow.run,
            args=[agent.name],
            id=f'{ModelErrorWorkflow.__name__}_{agent.name}',
            task_queue=TASK_QUEUE,
        )
    assert output == "ModelHTTPError 503 7.0 {'error': 'overloaded'}"


async def test_durability_non_model_error_still_reaches_workflow_as_activity_error(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ModelErrorWorkflow],
        plugins=[AgentPlugin(other_error_agent)],
    ):
        output = await client.execute_workflow(
            ModelErrorWorkflow.run,
            args=[other_error_agent.name],
            id=f'{ModelErrorWorkflow.__name__}_{other_error_agent.name}',
            task_queue=TASK_QUEUE,
        )
    assert output == 'ActivityError'


# --- `ModelSettings['request_timeout']` runs on the workflow's clock ---


async def _hanging_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    await asyncio.sleep(3600)
    raise AssertionError('unreachable')  # pragma: no cover


async def _hanging_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    await asyncio.sleep(3600)
    yield 'unreachable'  # pragma: no cover


def _request_timeout_agent(name: str, model: FunctionModel, *, streamed: bool = False) -> Agent[None, str]:
    capabilities: list[AbstractCapability[None]] = [ProcessEventStream(_drain_events)] if streamed else []
    capabilities.append(TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG))
    return Agent(
        model,
        name=name,
        deps_type=type(None),
        capabilities=capabilities,
        model_settings={'request_timeout': 0.2},
    )


request_timeout_agent = _request_timeout_agent(
    'durability_request_timeout', FunctionModel(_hanging_model_fn, model_name='hanging')
)


streamed_request_timeout_agent = _request_timeout_agent(
    'durability_streamed_request_timeout',
    FunctionModel(stream_function=_hanging_stream_fn, model_name='hanging'),
    streamed=True,
)


@workflow.defn
class RequestTimeoutWorkflow:
    @workflow.run
    async def run(self, agent_name: str) -> str:
        agent = {agent.name: agent for agent in (request_timeout_agent, streamed_request_timeout_agent)}[agent_name]
        try:
            await agent.run('hello')
        except ModelRequestTimeout as error:
            return f'{type(error).__name__} {error.model_name} {error.timeout}'
        raise AssertionError('unreachable')  # pragma: no cover


@pytest.mark.parametrize(
    'agent',
    [pytest.param(request_timeout_agent, id='request'), pytest.param(streamed_request_timeout_agent, id='stream')],
)
async def test_durability_request_timeout_cancels_the_model_activity(client: Client, agent: Agent[None, str]):
    """The deadline is a workflow timer: when it fires, the hanging model activity is cancelled and the workflow sees
    `ModelRequestTimeout`, well within the activity's own timeouts."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RequestTimeoutWorkflow],
        plugins=[AgentPlugin(agent)],
    ):
        handle = await client.start_workflow(
            RequestTimeoutWorkflow.run,
            args=[agent.name],
            id=f'{RequestTimeoutWorkflow.__name__}_{agent.name}',
            task_queue=TASK_QUEUE,
        )
        output = await handle.result()
        history = await handle.fetch_history()

    assert output == 'ModelRequestTimeout hanging 0.2'
    event_types = {event.WhichOneof('attributes') for event in history.events}
    assert {'timer_started_event_attributes', 'activity_task_cancel_requested_event_attributes'} <= event_types

    # The deadline replays from history, so a replayed run raises at the same point.
    await Replayer(
        workflows=[RequestTimeoutWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[PydanticAIPlugin(), AgentPlugin(agent)],
    ).replay_workflow(history)


async def _stream_then_hang_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'The partial reply'
    await asyncio.Event().wait()
    yield 'unreachable'  # pragma: no cover


opted_in_run_timeout_agent = Agent(
    FunctionModel(stream_function=_stream_then_hang_fn, model_name='hanging'),
    name='durability_opted_in_run_timeout',
    deps_type=type(None),
    capabilities=[
        ProcessEventStream(_drain_events),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            # Opted in to keeping a cancelled stream's partial. A short heartbeat timeout delivers the cancellation to
            # the activity quickly.
            model_activity_config=ActivityConfig(
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                heartbeat_timeout=timedelta(seconds=1),
            ),
        ),
    ],
)


@workflow.defn
class OptedInRunTimeoutWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            # Long enough for the activity to stream its text before the deadline.
            await opted_in_run_timeout_agent.run('hello', timeout=1)
        except RunTimedOut as exc:
            last = exc.all_messages()[-1]
            assert isinstance(last, ModelResponse)
            return f'RunTimedOut {last.state} {[part.content for part in last.parts if isinstance(part, TextPart)]}'
        raise AssertionError('unreachable')  # pragma: no cover


async def test_durability_opted_in_run_timeout_waits_for_the_model_activity(client: Client):
    """A run's `timeout=` waits for its cancelled streamed model activity, as any cancellation does under an opted-in
    `WAIT_CANCELLATION_COMPLETED`, and keeps what it streamed: the activity returns it for the cancellation, so it
    completes, rather than being recorded as cancelled, before the workflow does."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OptedInRunTimeoutWorkflow],
        plugins=[AgentPlugin(opted_in_run_timeout_agent)],
    ):
        handle = await client.start_workflow(
            OptedInRunTimeoutWorkflow.run,
            id=f'{OptedInRunTimeoutWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        output = await handle.result()
        history = await handle.fetch_history()

    assert output == "RunTimedOut interrupted ['The partial reply']"
    event_types = [event.WhichOneof('attributes') for event in history.events]
    assert 'activity_task_canceled_event_attributes' not in event_types
    completed = event_types.index('activity_task_completed_event_attributes')
    assert completed < event_types.index('workflow_execution_completed_event_attributes')


# --- `ModelSettings['first_event_timeout']` runs in the model activity, which sees the stream's events ---


# The activity runs on the test's event loop, so the stream functions move its clock past the deadline rather than wait.
first_event_clock = Clock()


async def _stalls_before_first_event_fn(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    yield {}  # opens the stream without producing an event
    first_event_clock.advance()
    await asyncio.sleep(3600)


async def _pauses_after_first_event_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial '
    first_event_clock.advance(2 * LONG_TIMEOUT)
    await anyio.lowlevel.checkpoint()  # a first-event deadline that survived the first event would cancel here
    yield 'answer'


def _first_event_timeout_agent(name: str, stream_function: StreamFunctionDef) -> Agent[None, str]:
    return Agent(
        FunctionModel(stream_function=stream_function, model_name='slow'),
        name=name,
        deps_type=type(None),
        capabilities=[ProcessEventStream(_drain_events), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
        model_settings={'first_event_timeout': LONG_TIMEOUT},
    )


stalled_first_event_agent = _first_event_timeout_agent(
    'durability_first_event_timeout_stalled', _stalls_before_first_event_fn
)


paused_first_event_agent = _first_event_timeout_agent(
    'durability_first_event_timeout_paused', _pauses_after_first_event_fn
)


@workflow.defn
class FirstEventTimeoutWorkflow:
    @workflow.run
    async def run(self, agent_name: str) -> str:
        agent = {agent.name: agent for agent in (stalled_first_event_agent, paused_first_event_agent)}[agent_name]
        try:
            return (await agent.run('hello')).output
        except ModelRequestTimeout as error:
            return f'{type(error).__name__} {error.setting} {error.timeout}'


@pytest.mark.parametrize(
    ('agent', 'expected'),
    [
        pytest.param(
            stalled_first_event_agent, f'ModelRequestTimeout first_event_timeout {LONG_TIMEOUT}', id='stalled'
        ),
        pytest.param(paused_first_event_agent, 'partial answer', id='paused-after-first-event'),
    ],
)
async def test_durability_first_event_timeout_runs_in_the_model_activity(
    client: Client, monkeypatch: pytest.MonkeyPatch, agent: Agent[None, str], expected: str
):
    """The workflow only gets a streamed response once the activity has consumed it, so the activity enforces the
    deadline: a stream that stalls before its first event times out, and one that pauses after it doesn't."""
    first_event_clock.install(monkeypatch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FirstEventTimeoutWorkflow],
        plugins=[AgentPlugin(agent)],
    ):
        output = await client.execute_workflow(
            FirstEventTimeoutWorkflow.run,
            args=[agent.name],
            id=f'{FirstEventTimeoutWorkflow.__name__}_{agent.name}',
            task_queue=TASK_QUEUE,
        )
    assert output == expected


def test_durability_event_stream_handler_activity_config_keeps_non_retryable_errors() -> None:
    durability = TemporalDurability(
        activity_config=ActivityConfig(summary='base'),
        event_stream_handler_activity_config=ActivityConfig(
            summary='handle stream event',
            retry_policy=RetryPolicy(non_retryable_error_types=['HandlerError']),
        ),
    )
    config = durability._event_stream_handler_activity_config  # pyright: ignore[reportPrivateUsage]
    assert config.get('summary') == 'handle stream event'
    retry_policy = config.get('retry_policy')
    assert retry_policy is not None
    assert retry_policy.non_retryable_error_types == [
        'HandlerError',
        'UserError',
        'PydanticUserError',
        'UnexpectedModelBehavior',
        'UsageLimitExceeded',
        'SuspendedResponseExpired',
        'WorkspaceTimeoutError',
        'WorkspaceOutputLimitError',
        'WorkspaceReadOnlyError',
        'WorkspaceUnavailableError',
        'PayloadsTooLarge',
        'PayloadSizeError',
    ]


# --- `run_sync()` / `run_stream()` / `run_stream_events()` inside a workflow ---
# The deprecated `TemporalAgent` wrapper rejects all three inside a workflow (see
# `test_temporal_agent_run_sync_in_workflow` and friends). The `TemporalDurability`
# capability has no such guards, so these tests pin what the capability actually does:
# the two streaming entry points work, and `run_sync()` does not.
# `test_temporal_durability_buffers_caller_streams` already covers the single-step text
# happy path for both streaming methods; these add the durability `event_stream_handler`
# under `run_stream()` (completing the handler matrix alongside `run()` and `iter()`) and
# a multi-step tool-calling run under `run_stream_events()`.


_run_stream_handler_events: list[tuple[str, bool]] = []


async def _run_stream_durability_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _run_stream_handler_events.append((type(event).__name__, activity.in_activity()))


_run_stream_durable_agent = Agent(
    _stream_fn_model,
    name='durability_run_stream_agent',
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_run_stream_durability_handler)
    ],
)


@workflow.defn
class RunStreamDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, list[str]]:
        async with _run_stream_durable_agent.run_stream(prompt) as result:
            deltas = [delta async for delta in result.stream_text(delta=True)]
            return await result.get_output(), deltas


async def test_durability_run_stream_in_workflow(client: Client) -> None:
    """`agent.run_stream()` works inside a workflow under the `TemporalDurability` capability.

    The model streams inside the request-stream activity — the capability's handler sees the model
    events with `activity.in_activity()` true — and the workflow-side `StreamedRunResult` is fed by
    the activity's final response, one event per part, so it stays deterministic across replays.
    The single text delta is not a durability artifact: `run_stream()` consumes events up to the
    `FinalResultEvent` before yielding, so `stream_text(delta=True)` returns the same one chunk for
    this model outside a workflow.
    """
    _run_stream_handler_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunStreamDurableAgentWorkflow],
        plugins=[AgentPlugin(_run_stream_durable_agent)],
    ):
        output, deltas = await client.execute_workflow(
            RunStreamDurableAgentWorkflow.run,
            args=['Hello'],
            id=RunStreamDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert output == snapshot('Streamed response')
    assert deltas == snapshot(['Streamed response'])
    assert _run_stream_handler_events == snapshot(
        [
            ('PartStartEvent', True),
            ('FinalResultEvent', True),
            ('PartDeltaEvent', True),
            ('PartDeltaEvent', True),
            ('PartEndEvent', True),
        ]
    )


_streamed_deferred_call_agent = streamed_deferred_call_agent(
    'durability_streamed_deferred_call_agent', TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)
)


@workflow.defn
class StreamedDeferredCallWorkflow:
    @workflow.run
    async def run(self) -> str:
        return await run_stream_output(_streamed_deferred_call_agent)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_durability_run_stream_gives_a_deferred_call_to_handlers_behind_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker has `run_stream()` give a streamed deferred call to the handlers.

    A history recorded before the patch ended the run on the call after the model request activity, so replaying it
    under this code must end there too, not schedule the tool call and the next model request. Faking
    `workflow.patched` off for this patch stands in for the code before the upgrade, which never called it; without
    the gate, replaying that history fails. Unsandboxed, so the fake reaches workflow code.
    """
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:run_stream_deferred_handlers' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamedDeferredCallWorkflow],
        plugins=[AgentPlugin(_streamed_deferred_call_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamedDeferredCallWorkflow.run,
            id=f'{StreamedDeferredCallWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == ('done' if patched else 'deferred')
    monkeypatch.undo()

    history = await handle.fetch_history()
    model_request = 'agent__durability_streamed_deferred_call_agent__model_request_stream'
    tool_call = 'agent__durability_streamed_deferred_call_agent__toolset__<agent>__call_tool'
    assert scheduled_activity_types(history) == (
        [model_request, tool_call, model_request] if patched else [model_request]
    )

    def replayer() -> Replayer:
        return Replayer(
            workflows=[StreamedDeferredCallWorkflow],
            plugins=[PydanticAIPlugin()],
            workflow_runner=UnsandboxedWorkflowRunner(),
        )

    replay = await replayer().replay_workflow(history)
    assert replay.replay_failure is None

    if not patched:

        async def ungated(self: TemporalDurability[None], ctx: RunContext[None]) -> bool:
            return True

        monkeypatch.setattr(TemporalDurability, '_hands_streamed_deferred_calls_to_handlers', ungated)
        replay = await replayer().replay_workflow(history, raise_on_replay_failure=False)
        assert isinstance(replay.replay_failure, NondeterminismError)


_streamed_queued_output_agent = streamed_queued_output_agent(
    'durability_streamed_queued_output_agent', TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)
)


@workflow.defn
class StreamedQueuedOutputWorkflow:
    @workflow.run
    async def run(self) -> str:
        return await streamed_output(_streamed_queued_output_agent)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_durability_run_stream_refuses_a_streamed_output_with_queued_content_behind_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker has `run_stream()` refuse an output tool call streamed while content is queued.

    A history recorded before committed that output when it streamed in, so it replays that way. Faking
    `workflow.patched` off for this patch stands in for the code before the upgrade, which never called it.
    Unsandboxed, so the fake reaches workflow code.
    """
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:refuse_output_while_pending' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamedQueuedOutputWorkflow],
        plugins=[AgentPlugin(_streamed_queued_output_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StreamedQueuedOutputWorkflow.run,
            id=f'{StreamedQueuedOutputWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == ('second' if patched else 'first')
    monkeypatch.undo()

    history = await handle.fetch_history()
    activities = scheduled_activity_types(history)
    if patched:
        assert activities == snapshot(
            [
                'agent__durability_streamed_queued_output_agent__model_request_stream',
                'agent__durability_streamed_queued_output_agent__toolset__<agent>__call_tool',
                'agent__durability_streamed_queued_output_agent__model_request_stream',
                'agent__durability_streamed_queued_output_agent__model_request_stream',
            ]
        )
    else:
        assert activities == snapshot(
            [
                'agent__durability_streamed_queued_output_agent__model_request_stream',
                'agent__durability_streamed_queued_output_agent__toolset__<agent>__call_tool',
                'agent__durability_streamed_queued_output_agent__model_request_stream',
            ]
        )

    replay = await Replayer(
        workflows=[StreamedQueuedOutputWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


async def test_durability_run_stream_refuses_a_streamed_output_with_queued_content_outside_a_workflow() -> None:
    """Outside a workflow, `run_stream()` refuses the streamed output without asking `workflow.patched`."""
    assert await streamed_output(_streamed_queued_output_agent) == 'second'


_run_stream_events_durable_agent = Agent(
    TestModel(custom_output_text='Streamed events output'),
    name='durability_run_stream_events_agent',
    tools=[_durability_reveal_tool],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class RunStreamEventsDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        async with _run_stream_events_durable_agent.run_stream_events(prompt) as stream:
            return [type(event).__name__ async for event in stream]


_preamble_text_agents = preamble_text_agents(lambda: TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG))


@workflow.defn
class StructuredOutputAfterPreambleTextWorkflow:
    @workflow.run
    async def run(self) -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in _preamble_text_agents]


async def test_durability_structured_output_after_preamble_text_in_workflow(client: Client) -> None:
    """Text streamed before a tool call isn't the final result when the output type is structured.

    The workflow replays the activity's stream against the parameters the activity's model prepared, in which `'auto'`
    has resolved to tool output, so the text isn't output, as in a plain run. The handler passed to `run()` sees the
    replayed events; one set on the capability runs in the activity and would see the live stream.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StructuredOutputAfterPreambleTextWorkflow],
        plugins=[AgentPlugin(agent) for agent in _preamble_text_agents],
    ):
        output = await client.execute_workflow(
            StructuredOutputAfterPreambleTextWorkflow.run,
            id=StructuredOutputAfterPreambleTextWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert output == await plain_run_and_stream()


_fallback_preamble_text_agents = preamble_text_agents(
    lambda: TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG), fallback=True
)


@workflow.defn
class FallbackStructuredOutputAfterPreambleTextWorkflow:
    @workflow.run
    async def run(self) -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in _fallback_preamble_text_agents]


async def test_durability_fallback_model_structured_output_after_preamble_text_in_workflow(client: Client) -> None:
    """Behind a `FallbackModel`, text streamed before a tool call isn't the final result either.

    Preparing the request again in the workflow leaves `'auto'` to the candidate, so the activity returns the mode the
    candidate that answered resolved it to with the response, and the workflow prepares the replay's parameters with
    it.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackStructuredOutputAfterPreambleTextWorkflow],
        plugins=[AgentPlugin(agent) for agent in _fallback_preamble_text_agents],
    ):
        output = await client.execute_workflow(
            FallbackStructuredOutputAfterPreambleTextWorkflow.run,
            id=FallbackStructuredOutputAfterPreambleTextWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert output == await plain_run_and_stream()


_rejected_native_output_agent = Agent(
    FunctionModel(
        stream_function=preamble_text_before_output_tool, profile=ModelProfile(supports_json_schema_output=False)
    ),
    name='durability_rejected_native_output',
    output_type=NativeOutput(StructuredOutput),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class RejectedNativeOutputWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        async with _rejected_native_output_agent.run_stream_events('hello') as stream:
            return [type(event).__name__ async for event in stream]


async def test_durability_streamed_request_the_model_rejects_fails_in_the_activity(client: Client) -> None:
    """A streamed request the model rejects fails in the activity, as a request that isn't streamed does.

    The workflow prepares the request again for the replay only once the activity has returned, so
    `prepare_request` rejecting native output for this model fails the activity, and the workflow raises the
    `ModelFeatureUnsupportedError` it rebuilds from that failure.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RejectedNativeOutputWorkflow],
        plugins=[AgentPlugin(_rejected_native_output_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                RejectedNativeOutputWorkflow.run,
                id=RejectedNativeOutputWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )

    failure = exc_info.value.cause
    assert isinstance(failure, ApplicationError)
    assert (failure.type, failure.message) == snapshot(
        ('ModelFeatureUnsupportedError', 'Native structured output is not supported by this model.')
    )
    assert isinstance(failure.cause, ActivityError)


async def test_durability_run_stream_events_in_workflow(client: Client) -> None:
    """`agent.run_stream_events()` works inside a workflow under the `TemporalDurability` capability.

    Model events are replayed workflow-side after each model-request activity completes, so the
    workflow sees the full event stream (including tool call/result events) and the final
    `AgentRunResultEvent`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunStreamEventsDurableAgentWorkflow],
        plugins=[AgentPlugin(_run_stream_events_durable_agent)],
    ):
        events = await client.execute_workflow(
            RunStreamEventsDurableAgentWorkflow.run,
            args=['Hello'],
            id=RunStreamEventsDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert events == snapshot(
        [
            'PartStartEvent',
            'PartEndEvent',
            'FunctionToolCallEvent',
            'FunctionToolResultEvent',
            'ToolAvailabilityDeltaEvent',
            'PartStartEvent',
            'FinalResultEvent',
            'PartEndEvent',
            'AgentRunResultEvent',
        ]
    )


async def test_durability_streaming_in_workflow(client: Client):
    """`ProcessEventStream` routes model requests through a streaming activity."""
    _stream_events_collected.clear()
    _stream_model_events_in_activity.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StreamDurableAgentWorkflow],
        plugins=[AgentPlugin(_stream_durable_agent)],
    ):
        output, model_events_in_activity = await client.execute_workflow(
            StreamDurableAgentWorkflow.run,
            args=['Hello streaming'],
            id=StreamDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        # The non-streaming FunctionModel function is NOT used for the streaming activity;
        # instead, request_stream_activity uses the stream_function path.
        # The final response is assembled from the streamed chunks.
        assert output == 'Streamed response'
        assert model_events_in_activity
        assert not any(model_events_in_activity)


# --- ProcessEventStream capability fires workflow-side ---

_process_events_collected: list[AgentStreamEvent] = []


_process_model_events_in_activity: list[bool] = []


async def _process_event_stream_handler(
    ctx: RunContext[object],
    stream: AsyncIterable[AgentStreamEvent],
) -> None:
    async for event in stream:
        if isinstance(event, (PartStartEvent, PartDeltaEvent)):
            _process_model_events_in_activity.append(activity.in_activity())
        _process_events_collected.append(event)


_process_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)


_process_durable_agent = Agent(
    _stream_fn_model,
    name='durability_process_agent',
    capabilities=[
        ProcessEventStream(_process_event_stream_handler),
        _process_durability,
    ],
)


@workflow.defn
class ProcessStreamDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, list[bool], list[str], list[str]]:
        result = await _process_durable_agent.run(prompt)
        model_event_kinds = [
            type(event).__name__
            for event in _process_events_collected
            if isinstance(event, (PartStartEvent, PartDeltaEvent))
        ]
        text_parts = [
            event.part.content
            for event in _process_events_collected
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart)
        ]
        return result.output, _process_model_events_in_activity, text_parts, model_event_kinds


async def test_durability_process_event_stream_fires_workflow_side(client: Client):
    """ProcessEventStream sees the activity's final response replayed in the workflow, each part complete."""
    _process_events_collected.clear()
    _process_model_events_in_activity.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ProcessStreamDurableAgentWorkflow],
        plugins=[AgentPlugin(_process_durable_agent)],
    ):
        output, model_events_in_activity, text_parts, model_event_kinds = await client.execute_workflow(
            ProcessStreamDurableAgentWorkflow.run,
            args=['Hello'],
            id=ProcessStreamDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'Streamed response'
        assert model_events_in_activity
        assert not any(model_events_in_activity)

    assert text_parts == ['Streamed response']
    assert model_event_kinds == ['PartStartEvent']


def _dynamic_activity_config_toolset(ctx: RunContext[Any]) -> FunctionToolset[Any]:
    toolset = FunctionToolset[Any](id='dynamic_activity_config_inner')

    @toolset.tool_plain(metadata={'temporal': ActivityConfig(start_to_close_timeout=timedelta(seconds=30))})
    def timed_tool() -> str:
        assert activity.in_activity()
        return 'timed result'

    return toolset


# Passed at construction time so the durability capability actually wraps it (see #6902).
_dynamic_activity_config_agent = Agent(
    TestModel(),
    name='dynamic_activity_config_agent',
    toolsets=[DynamicToolset(_dynamic_activity_config_toolset, id='dynamic_activity_config')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DynamicToolActivityConfigWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _dynamic_activity_config_agent.run('Call the tool')).output


async def test_durability_dynamic_tool_timedelta_activity_config_survives_round_trip(client: Client):
    """A `timedelta` in a dynamic tool's `ActivityConfig` metadata reaches `execute_activity` intact.

    The tool is discovered inside the get-tools activity, so its metadata comes back to the
    workflow as JSON and the `timedelta` arrives as the string `'PT5M'`. Handing that to
    `workflow.execute_activity` raises inside protobuf's `Duration.FromTimedelta`, which is a
    workflow-*task* failure that Temporal retries forever — hence the short `execution_timeout`,
    so a regression fails the test instead of hanging it.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicToolActivityConfigWorkflow],
        plugins=[AgentPlugin(_dynamic_activity_config_agent)],
    ):
        output = await client.execute_workflow(
            DynamicToolActivityConfigWorkflow.run,
            id='test_dynamic_tool_activity_config',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == snapshot('{"timed_tool":"timed result"}')


class _ContinuationFailsToOpen(ScriptedContinuationModel):
    """Fails to open the stream that would continue a suspended response."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self.request_stream_calls += 1
        raise ModelAPIError(model_name='scripted', message='continuation failed')
        yield  # pragma: no cover


async def _streamed_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'from the backup'


_resume_failing_model = _ContinuationFailsToOpen()


_resume_fallback_agent = Agent(
    _resume_failing_model,
    deps_type=type(None),
    name='durability_resume_fallback_agent',
    capabilities=[
        ModelFallback('resume_backup'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'resume_backup': FunctionModel(stream_function=_streamed_answer, model_name='resume_backup')},
            event_stream_handler=_drain_events,
        ),
    ],
)


@workflow.defn
class DurabilityResumeFallbackWorkflow:
    @workflow.run
    async def run(self, history: list[ModelMessage]) -> AgentRunResult[str]:
        return await _resume_fallback_agent.run(message_history=history)


async def test_durability_resumed_step_falls_back_when_its_continuation_fails_to_open(client: Client):
    """A step resumed from a suspended response, whose streamed continuation fails to open, falls back in the workflow.

    The suspended response's job is cancelled, and the next model generates the turn in an activity of its own.
    """
    _resume_failing_model.reset()
    history_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        scripted_response(
            texts=['The answer '], state='suspended', provider_response_id='job-1', input_tokens=5, output_tokens=2
        ),
    ]
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityResumeFallbackWorkflow],
        plugins=[AgentPlugin(_resume_fallback_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityResumeFallbackWorkflow.run,
            args=[history_messages],
            id=DurabilityResumeFallbackWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'from the backup'
    assert _resume_failing_model.request_stream_calls == 1
    assert [response.provider_response_id for response in _resume_failing_model.cancelled] == ['job-1']
    assert [(attempt.model_name, attempt.outcome) for attempt in result.response.failed_attempts or []] == [
        ('scripted', 'error')
    ]
    # The failed continuation, the job cancellation, and the backup's request.
    assert _scheduled_activity_count(history) == 3


# --- Streaming continuation chains inside the activity ---

_continuation_stream_model = ScriptedContinuationModel()


_continuation_stream_events: list[AgentStreamEvent] = []


async def _continuation_event_stream_handler(
    ctx: RunContext[object],
    stream: AsyncIterable[AgentStreamEvent],
) -> None:
    async for event in stream:
        _continuation_stream_events.append(event)


_continuation_stream_agent = Agent(
    _continuation_stream_model,
    name='durability_continuation_stream_agent',
    capabilities=[
        ProcessEventStream(_continuation_event_stream_handler),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DurabilityContinuationStreamWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[AgentRunResult[str], list[tuple[str, int]]]:
        result = await _continuation_stream_agent.run(prompt)
        return result, _text_part_indices(_continuation_stream_events)


@workflow.defn
class DurabilityContinuationStreamResumeWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> tuple[AgentRunResult[str], list[tuple[str, int]]]:
        result = await _continuation_stream_agent.run(message_history=messages)
        return result, _text_part_indices(_continuation_stream_events)


def _text_part_indices(events: list[AgentStreamEvent]) -> list[tuple[str, int]]:
    return [
        (type(event).__name__, event.index) for event in events if isinstance(event, (PartStartEvent, PartDeltaEvent))
    ]


async def test_durability_streaming_continuation_chain_in_workflow(client: Client):
    """A streamed suspended → complete chain is stitched across per-segment activities.

    `ProcessEventStream` receives each segment's final response in workflow code, one event per
    part, and the final response merges both segments' text with usage summed once.
    """
    _continuation_stream_model.reset(
        segments=[
            StreamSegment(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            StreamSegment(
                texts=['is 42.'], state='complete', provider_response_id='cont2', input_tokens=3, output_tokens=4
            ),
        ]
    )
    _continuation_stream_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationStreamWorkflow],
        plugins=[AgentPlugin(_continuation_stream_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityContinuationStreamWorkflow.run,
            args=['go'],
            id='DurabilityContinuationStreamWorkflow_chain',
            task_queue=TASK_QUEUE,
        )
        result, indices = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'The answer is 42.'
    usage = result.usage
    assert usage.requests == 1
    assert usage.input_tokens == 8
    assert usage.output_tokens == 6
    assert indices == snapshot([('PartStartEvent', 0), ('PartStartEvent', 1)])
    assert _continuation_stream_model.request_stream_calls == 2
    assert _scheduled_activity_count(history) == 2


async def test_durability_streaming_continuation_resume_from_history(client: Client):
    """A streamed resume passes the suspended history tail to the first activity.

    The suspended tail seeds the workflow-side composite and the final output merges both texts.
    """
    _continuation_stream_model.reset(
        segments=[
            StreamSegment(
                texts=['is 42.'], state='complete', provider_response_id='cont2', input_tokens=3, output_tokens=4
            ),
        ]
    )
    _continuation_stream_events.clear()
    history_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        scripted_response(
            texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
        ),
    ]
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationStreamResumeWorkflow],
        plugins=[AgentPlugin(_continuation_stream_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityContinuationStreamResumeWorkflow.run,
            args=[history_messages],
            id='DurabilityContinuationStreamWorkflow_resume',
            task_queue=TASK_QUEUE,
        )
        result, indices = await wf.result()

    assert result.output == 'The answer is 42.'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert [part.content for part in response.parts if isinstance(part, TextPart)] == ['The answer ', 'is 42.']
    assert indices == snapshot([('PartStartEvent', 1)])
    assert _continuation_stream_model.request_stream_calls == 1


class _RealtimeConnection(InferredConnection):
    async def send_input(self, content: RealtimeInput) -> None: ...  # pragma: no cover

    async def codec_events(self) -> AsyncIterator[RealtimeCodecEvent]:
        yield ResponseDone()


class _RealtimeModel(RealtimeModel):
    @property
    def model_name(self) -> str:
        return 'fake-realtime'

    @property
    def system(self) -> str:
        return 'fake'

    @property
    def profile(self) -> RealtimeModelProfile:
        return RealtimeModelProfile(supports_session_seeding=True)

    @asynccontextmanager
    async def connect(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: RealtimeModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[RealtimeConnection]:
        yield _RealtimeConnection()


async def test_realtime_session_with_durability_outside_workflow_does_not_warn() -> None:
    """Outside a workflow the model-request hooks (including `continue_as_new`'s) pass through, so a session doesn't warn."""
    agent = Agent(
        TestModel(), name='realtime_durability', capabilities=[TemporalDurability(continue_as_new=lambda ctx: None)]
    )
    async with agent.realtime(_RealtimeModel()).session() as session:
        async for _ in session:
            pass


async def test_realtime_session_with_durability_in_workflow_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """In workflow code, a session and the signaling for one are refused before the provider is contacted.

    Temporal can't record or replay a live connection. The agent is built outside the workflow, as it must be.
    """
    agent = Agent(TestModel(), name='realtime_durability_in_workflow', capabilities=[TemporalDurability()])
    realtime = agent.realtime(_RealtimeModel())
    monkeypatch.setattr(workflow, 'in_workflow', lambda: True)
    with pytest.raises(UserError, match='Realtime sessions cannot run in Temporal workflow code'):
        async with realtime.session():
            pass  # pragma: no cover
    with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
        await realtime.answer_webrtc_offer('v=0')
    with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
        await realtime.create_client_secret()
    with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
        await realtime.hang_up(WebRTCSession(provider_name='openai', session_id='rtc_x'))


def test_event_transport_keeps_single_event_wire_and_writes_bursts_as_lists() -> None:
    """Older histories carry single-event payloads, so the transport must still load them; no cassette sees the wire."""
    agent = Agent(TestModel(), name='event-wire-compat', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    transport = _EventStreamHandlerTransport(durability)
    call = FunctionToolCallEvent(ToolCallPart('tool', {}, '0'))
    result = FunctionToolResultEvent(ToolReturnPart('tool', 0, '0'))

    wire, deps = transport.dump(EventStreamHandlerParams(call, run_context=ctx))
    assert wire.event == call
    loaded = transport.load((wire, deps), runtime=object())
    assert type(loaded) is EventStreamHandlerParams
    assert loaded.event == call

    burst: list[AgentStreamEvent] = [call, result]
    wire, deps = transport.dump(event_stream_handler_params(burst, ctx))
    assert wire.event == burst
    assert handled_events(transport.load((wire, deps), runtime=object())) == burst
