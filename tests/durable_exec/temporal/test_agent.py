from __future__ import annotations

import asyncio
import gc
import inspect
import json
import logging
import os
import re
import sys
import uuid
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import ANY, patch

import anyio
import httpx
import pytest
from opentelemetry.trace import NoOpTracer
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    AgentStreamEvent,
    CancellationToken,
    ExternalToolset,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    FunctionToolset,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseEndEvent,
    ModelResponseRejectedEvent,
    ModelResponseStartEvent,
    ModelSettings,
    OutputToolCallEvent,
    OutputToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RequestUsage,
    RetryFeedbackPart,
    RetryInfo,
    RunContext,
    RunUsage,
    TextPart,
    TextPartDelta,
    Tool,
    ToolCallPart,
    ToolCallPartDelta,
    ToolKind,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._durable_replay import in_replay_scope
from pydantic_ai._enqueue import recording_unit_side_effects
from pydantic_ai._run_context import AnchoredEvidence, get_current_run_context
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.capabilities import (
    BatchModelRequests,
    Capability,
    Hooks,
    ImageGeneration,
    Instrumentation,
    ModelFallback,
    ProcessHistory,
    WrapModelRequestHandler,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    RunCancelled,
    ToolFailed,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.images import ImageGenerator, TestImageGenerationModel
from pydantic_ai.messages import CustomEvent, InstructionBaselinePart, InstructionDeltaPart, ModelMessagesTypeAdapter
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import ImageGenerationTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.realtime import (
    RealtimeModel,
    RealtimeModelProfile,
    RealtimeModelSettings,
    RealtimeSession,
    WebRTCSession,
)
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.toolsets import DynamicToolset, PrefixedToolset
from pydantic_ai.toolsets.prepared import PreparedToolset
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)

from ..._inline_snapshot import snapshot
from ...continuation_utils import ScriptedContinuationModel, scripted_response
from ...model_lifecycle_utils import LifecycleTrackingModel
from ...realtime_connections import InferredConnection
from ...workspace_fakes import (
    RecordingWorkspaceBackend,
)
from ...wrapped_retry_toolsets import call_probe_once, snapshot_probe_toolset
from ..durable_unsupported_cases import RUN_CAPABILITY_CASES, DurableUnsupportedCapability, durable_unsupported_message
from ..span_utils import drop_fastmcp_client_spans

try:
    from temporalio import activity, workflow
    from temporalio.activity import (
        ActivityCancellationDetails,
        _Definition as ActivityDefinition,  # pyright: ignore[reportPrivateUsage]
    )
    from temporalio.api.history.v1 import ActivityTaskScheduledEventAttributes
    from temporalio.client import Client, WorkflowFailureError, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.exceptions import ApplicationError, CancelledError as TemporalCancelledError
    from temporalio.testing import ActivityEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityCancellationType, ActivityConfig, NondeterminismError

    from pydantic_ai.durable_exec._utils import (
        ResolvedOutputModeResult,
        StreamedActivityResult,
        StreamedModelRequestResult,
    )
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        PydanticAIWorkflow,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._activity_execution import (
        execute_activity as execute_temporal_activity,
    )
    from pydantic_ai.durable_exec.temporal._durability import (
        _CancelParams,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._function_toolset import (
        TemporalFunctionToolset,
    )
    from pydantic_ai.durable_exec.temporal._keep_partial import (
        _marked as _keeps_partial_mark,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._mcp_toolset import TemporalMCPToolset
    from pydantic_ai.durable_exec.temporal._model import TemporalModel
    from pydantic_ai.durable_exec.temporal._run_context import (
        TemporalRunContext,
        deserialize_run_context,
    )
    from pydantic_ai.durable_exec.temporal._spec import TEMPORAL_ENGINE_SPEC
    from pydantic_ai.durable_exec.temporal._toolset import CallToolParams
    from pydantic_ai.durable_exec.temporal._transports import _RequestParams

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

try:
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    from pydantic_ai.mcp import MCPToolset  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

try:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)


with workflow.unsafe.imports_passed_through():
    # Workaround for a race condition when running `logfire.info` inside an activity with attributes to serialize and pandas importable:
    # AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
    try:
        import pandas  # pyright: ignore[reportUnusedImport] # noqa: F401
    except ImportError:  # pragma: lax no cover
        pass

    # https://github.com/temporalio/sdk-python/blob/3244f8bffebee05e0e7efefb1240a75039903dda/tests/test_client.py#L112C1-L113C1

    from ..._inline_snapshot import snapshot

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    from ...conftest import IsDatetime, IsStr
    from ...rejected_response_utils import (
        ANNOUNCEMENT,
        ANSWER,
        RejectAnnouncements,
        always_announce,
        announce_then_answer,
        answer,
        is_announcement,
        reject_announcements,
    )
    from ...workspace_fakes import FakeWorkspace

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        Answer,
        BasicSpan,
        ComplexAgentWorkflow,
        Deps,
        GraphState,
        Response,
        _workflow_failure_cause,  # pyright: ignore[reportPrivateUsage]
        complex_agent,
        complex_temporal_agent,
        get_weather,
        http_client,
        model,
        model_settings,
        parallel_test_graph,
        scheduled_activity_types,
        simple_temporal_agent,
        workflow_activity_raises,
        workflow_raises,
    )


# `TemporalAgent` is deprecated in favor of `capabilities=[TemporalDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. module-level construction of `TemporalAgent`).
warnings.filterwarnings('ignore', message='`TemporalAgent` is deprecated', category=PydanticAIDeprecationWarning)

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.xdist_group(name='temporal-agent'),
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


@workflow.defn
class SimpleAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt)
        return result.output


async def test_simple_agent_run_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflow],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        output = await client.execute_workflow(
            SimpleAgentWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=SimpleAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


_cancellation_activity_started: asyncio.Event | None = None

_cancellation_activity_cancel_absorbed = False


async def _cancellation_stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    global _cancellation_activity_cancel_absorbed

    assert _cancellation_activity_started is not None
    _cancellation_activity_started.set()
    try:
        while True:
            activity.heartbeat()
            await asyncio.sleep(0.01)
    except asyncio.CancelledError:
        _cancellation_activity_cancel_absorbed = True
        yield 'completed despite activity cancellation'


async def _cancellation_event_stream_handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    try:
        async for _ in stream:
            pass
    except asyncio.CancelledError:
        pass


_cancellation_agent = Agent(
    FunctionModel(stream_function=_cancellation_stream_model),
    name='cancellation_backstop_agent',
    deps_type=type(None),
    capabilities=[
        TemporalDurability(
            event_stream_handler=_cancellation_event_stream_handler,
            model_activity_config=ActivityConfig(
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                heartbeat_timeout=timedelta(seconds=1),
            ),
        )
    ],
)


@workflow.defn
class CancellationBackstopWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _cancellation_agent.run(prompt)).output


@activity.defn
async def _slow_cancellable_activity() -> str:
    await asyncio.sleep(1)
    return 'completed slowly'


@workflow.defn
class AnyioScopeActivityCancellationWorkflow:
    @workflow.run
    async def run(self) -> str:
        async def run_activity() -> None:
            await execute_temporal_activity(
                _slow_cancellable_activity,
                args=[],
                start_to_close_timeout=timedelta(seconds=5),
                retry_policy=RetryPolicy(maximum_attempts=1),
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            )

        async def run_in_task_group() -> None:
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(run_activity)

        try:
            await asyncio.wait_for(run_in_task_group(), timeout=0.1)
        except TimeoutError:
            return 'timed out cleanly'
        return 'completed'  # pragma: no cover


async def test_anyio_scope_cancel_of_activity_await_does_not_wedge(client: Client) -> None:
    """Exercise the precise anyio/Temporal interaction that cannot be timed reliably through the agent API.

    Agent-level activity awaits use the same executor, and the test below covers the public path.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AnyioScopeActivityCancellationWorkflow],
        activities=[_slow_cancellable_activity],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            AnyioScopeActivityCancellationWorkflow.run,
            id=f'{AnyioScopeActivityCancellationWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'timed out cleanly'
        history = await handle.fetch_history()

    assert not [event for event in history.events if 'WORKFLOW_TASK_FAILED' in str(event.event_type)]


@workflow.defn
class WaitForNonStreamingAgentTimeoutWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            result = await asyncio.wait_for(_wait_for_nonstreaming_agent.run('say hi'), timeout=0.5)
        except TimeoutError:
            return 'clean-timeout'
        return f'unexpected-success:{result.output}'  # pragma: no cover


async def _slow_nonstreaming_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    await asyncio.sleep(10)
    return ModelResponse(parts=[TextPart('done')])  # pragma: no cover


_wait_for_nonstreaming_agent = Agent(
    FunctionModel(_slow_nonstreaming_model, model_name='slow-model'),
    name='wait_for_nonstreaming_agent',
    deps_type=type(None),
    capabilities=[TemporalDurability()],
)


async def test_wait_for_nonstreaming_agent_timeout_does_not_livelock(client: Client) -> None:
    """The exact MRE shape from #6883 (trigger A): a non-streaming model request as an activity,
    the workflow body bounding `agent.run()` with `asyncio.wait_for`. Must end in a clean
    `TimeoutError`, not a deadlock-detector livelock."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WaitForNonStreamingAgentTimeoutWorkflow],
        plugins=[AgentPlugin(_wait_for_nonstreaming_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        result = await client.execute_workflow(
            WaitForNonStreamingAgentTimeoutWorkflow.run,
            id=f'{WaitForNonStreamingAgentTimeoutWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert result == 'clean-timeout'


@workflow.defn
class CancelledActivityErrorRetrievedWorkflow:
    def __init__(self) -> None:
        self.timed_out = False
        self.finish = False

    @workflow.run
    async def run(self) -> None:
        try:
            # real-wait: the issue's shape, a workflow timer that cancels the in-flight model request activity
            await asyncio.wait_for(_wait_for_nonstreaming_agent.run('say hi'), timeout=0.5)
        except TimeoutError:
            self.timed_out = True
        # Stay open: once the workflow ends, Temporal discards anything its event loop would still log.
        await workflow.wait_condition(lambda: self.finish)

    @workflow.update
    async def wait_for_timeout(self) -> None:
        await workflow.wait_condition(lambda: self.timed_out)

    @workflow.signal
    def finish_run(self) -> None:
        self.finish = True


async def test_cancelled_activity_error_is_not_logged(client: Client, caplog: pytest.LogCaptureFixture) -> None:
    """Cancelling a model request activity must not leave its `ActivityError` for asyncio to log (#13459).

    asyncio logs an unread handle error when the handle is garbage collected, so the test collects
    while the workflow is still open.
    """
    caplog.set_level(logging.ERROR)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CancelledActivityErrorRetrievedWorkflow],
        plugins=[AgentPlugin(_wait_for_nonstreaming_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            CancelledActivityErrorRetrievedWorkflow.run,
            id=f'{CancelledActivityErrorRetrievedWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await handle.execute_update(CancelledActivityErrorRetrievedWorkflow.wait_for_timeout)  # pyright: ignore[reportUnknownMemberType]
        gc.collect()
        await handle.signal(CancelledActivityErrorRetrievedWorkflow.finish_run)
        await handle.result()

    logged = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert [m for m in logged if 'never retrieved' in m or 'shielded future' in m] == []


async def _wait_for_timeout_stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    while True:
        activity.heartbeat()
        await asyncio.sleep(0.01)
        yield ''


async def _consume_wait_for_timeout_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


_wait_for_timeout_agent = Agent(
    FunctionModel(stream_function=_wait_for_timeout_stream_model),
    name='wait_for_timeout_agent',
    deps_type=type(None),
    capabilities=[
        TemporalDurability(
            event_stream_handler=_consume_wait_for_timeout_events,
            model_activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=10),
                heartbeat_timeout=timedelta(seconds=1),
                retry_policy=RetryPolicy(maximum_attempts=1),
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            ),
        )
    ],
)


@workflow.defn
class WaitForAgentTimeoutWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            await asyncio.wait_for(_wait_for_timeout_agent.run('go slowly'), timeout=0.5)
        except TimeoutError:
            return 'timed out cleanly'
        return 'completed'  # pragma: no cover


async def test_wait_for_agent_timeout_in_workflow_does_not_livelock(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WaitForAgentTimeoutWorkflow],
        plugins=[AgentPlugin(_wait_for_timeout_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        result = await client.execute_workflow(
            WaitForAgentTimeoutWorkflow.run,
            id=f'{WaitForAgentTimeoutWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert result == 'timed out cleanly'


async def test_temporal_cancellation_backstop_survives_absorbed_activity_cancel(client: Client) -> None:
    """A cancelled workflow cannot complete after its streaming model activity absorbs cancellation."""
    global _cancellation_activity_cancel_absorbed, _cancellation_activity_started

    _cancellation_activity_started = asyncio.Event()
    _cancellation_activity_cancel_absorbed = False
    workflow_id = f'{CancellationBackstopWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CancellationBackstopWorkflow],
        plugins=[AgentPlugin(_cancellation_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            CancellationBackstopWorkflow.run,
            args=['cancel me'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        await _cancellation_activity_started.wait()
        await handle.cancel()

        with pytest.raises(WorkflowFailureError) as exc_info:
            await handle.result()
        assert isinstance(exc_info.value.__cause__, TemporalCancelledError)
        assert _cancellation_activity_cancel_absorbed

        history = await handle.fetch_history()

    await Replayer(
        workflows=[CancellationBackstopWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)


_signal_cancellation_activity_started: asyncio.Event | None = None


async def _signal_cancellation_stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    assert _signal_cancellation_activity_started is not None
    _signal_cancellation_activity_started.set()
    yield 'thinking'
    # Block until the model activity is cancelled by the run's first-party cancellation.
    while True:
        activity.heartbeat()
        await asyncio.sleep(0.01)


async def _signal_cancellation_event_stream_handler(
    ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]
) -> None:
    async for _ in stream:
        pass


_signal_cancellation_model_activity_config = ActivityConfig(
    cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    heartbeat_timeout=timedelta(seconds=1),
)

_signal_cancellation_agent = Agent(
    FunctionModel(stream_function=_signal_cancellation_stream_model),
    name='signal_cancellation_agent',
    deps_type=type(None),
    capabilities=[
        TemporalDurability(
            event_stream_handler=_signal_cancellation_event_stream_handler,
            model_activity_config=_signal_cancellation_model_activity_config,
        )
    ],
)

_signal_cancellation_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        FunctionModel(stream_function=_signal_cancellation_stream_model),
        name='signal_cancellation_temporal_agent',
        deps_type=type(None),
    ),
    event_stream_handler=_signal_cancellation_event_stream_handler,
    model_activity_config=_signal_cancellation_model_activity_config,
)

_signal_cancellation_agents: dict[str, AbstractAgent[None, str]] = {
    'capability': _signal_cancellation_agent,
    'wrapper': _signal_cancellation_temporal_agent,
}


# Lets a test reach a running workflow's token from outside the workflow, to fire it from the wrong place.
_signal_cancellation_tokens: dict[str, CancellationToken] = {}


@workflow.defn
class SignalCancellationWorkflow:
    def __init__(self) -> None:
        # Created in workflow code and fired only from the signal handler below, so the cancellation
        # lands at the same point in the workflow's history on replay.
        self._token = CancellationToken()
        _signal_cancellation_tokens[workflow.info().workflow_id] = self._token

    @workflow.run
    async def run(self, prompt: str, catch: bool, agent: str) -> str:
        try:
            return (await _signal_cancellation_agents[agent].run(prompt, cancellation_token=self._token)).output
        except RunCancelled:
            if not catch:
                raise
            # Catching `RunCancelled` lets the workflow complete normally on a first-party cancel
            # rather than ending *Cancelled*.
            return 'run cancelled'

    @workflow.signal
    def cancel(self) -> None:
        self._token.cancel()


async def test_temporal_run_cancelled_by_workflow_signal(client: Client) -> None:
    """A `CancellationToken` created in the workflow and fired from a `@workflow.signal` handler
    cancels the in-flight durable run first-party: the run raises `RunCancelled`, which the workflow
    catches to complete normally rather than ending as a *Cancelled* workflow. The recorded history
    replays deterministically."""
    await _replay_signal_cancellation(await _run_signal_cancellation_workflow(client, catch=True))


async def test_temporal_uncaught_run_cancelled_fails_workflow_and_replays(client: Client) -> None:
    """Left uncaught, the `RunCancelled` fails the workflow as a typed application error, and that
    history replays too, given the same `PydanticAIPlugin` the worker runs with: it registers
    `AgentRunError` (and so `RunCancelled`) as a workflow-failure exception type."""
    await _replay_signal_cancellation(await _run_signal_cancellation_workflow(client, catch=False))


async def test_temporal_agent_run_cancelled_by_workflow_signal(client: Client) -> None:
    """The deprecated `TemporalAgent` wrapper accepts a signal-fired `CancellationToken` too."""
    await _replay_signal_cancellation(await _run_signal_cancellation_workflow(client, catch=True, agent='wrapper'))


async def test_temporal_signal_before_run_starts_cancels_run(client: Client) -> None:
    """A cancel signal delivered with the workflow start fires the token before the run registers
    with it, so the run is cancelled before it schedules any model activity, and replays."""
    async with _signal_cancellation_worker(client):
        handle = await client.start_workflow(
            SignalCancellationWorkflow.run,
            args=['cancel me', True, 'capability'],
            id=f'{SignalCancellationWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
            start_signal='cancel',
        )
        assert await handle.result() == 'run cancelled'
        history = await handle.fetch_history()

    assert not any(event.HasField('activity_task_scheduled_event_attributes') for event in history.events)
    await _replay_signal_cancellation(history)


async def test_temporal_token_fired_outside_the_workflow_raises_and_cancels_nothing(client: Client) -> None:
    """Firing the token from outside the workflow's loop (here, the test's own loop) can't reach the
    run: it raises a `UserError` pointing at a signal handler, and records nothing, so the run isn't
    cancelled at a point Temporal never recorded. Firing it from the signal handler afterwards still
    cancels the run, and the history replays."""
    global _signal_cancellation_activity_started

    _signal_cancellation_activity_started = asyncio.Event()
    workflow_id = f'{SignalCancellationWorkflow.__name__}-{uuid.uuid4()}'
    async with _signal_cancellation_worker(client):
        handle = await client.start_workflow(
            SignalCancellationWorkflow.run,
            args=['cancel me', True, 'capability'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        await _signal_cancellation_activity_started.wait()
        token = _signal_cancellation_tokens.pop(workflow_id)

        with pytest.raises(UserError, match="can't be reached from another thread or loop"):
            token.cancel()
        assert not token.cancelled

        await handle.signal(SignalCancellationWorkflow.cancel)
        assert await handle.result() == 'run cancelled'
        history = await handle.fetch_history()

    await _replay_signal_cancellation(history)


def _signal_cancellation_worker(client: Client) -> Worker:
    return Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SignalCancellationWorkflow],
        activities=_signal_cancellation_temporal_agent.temporal_activities,
        plugins=[AgentPlugin(_signal_cancellation_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )


async def _run_signal_cancellation_workflow(
    client: Client, *, catch: bool, agent: str = 'capability'
) -> WorkflowHistory:
    global _signal_cancellation_activity_started

    _signal_cancellation_activity_started = asyncio.Event()
    async with _signal_cancellation_worker(client):
        handle = await client.start_workflow(
            SignalCancellationWorkflow.run,
            args=['cancel me', catch, agent],
            id=f'{SignalCancellationWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await _signal_cancellation_activity_started.wait()
        await handle.signal(SignalCancellationWorkflow.cancel)

        if catch:
            assert await handle.result() == 'run cancelled'
        else:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await handle.result()
            cause = exc_info.value.__cause__
            assert isinstance(cause, ApplicationError)
            assert cause.type == 'RunCancelled'

        return await handle.fetch_history()


async def _replay_signal_cancellation(history: WorkflowHistory) -> None:
    # Replay with the plugin the worker ran with: it registers `AgentRunError` (and so `RunCancelled`)
    # as a workflow-failure exception type, which the recorded failure needs to match on replay.
    await Replayer(
        workflows=[SignalCancellationWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[PydanticAIPlugin()],
    ).replay_workflow(history)


_partial_cancellation_activity_started: asyncio.Event | None = None


async def _partial_cancellation_stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'The partial '
    yield 'reply'
    assert _partial_cancellation_activity_started is not None
    _partial_cancellation_activity_started.set()
    # Block until the run's cancellation cancels the model activity.
    await asyncio.Event().wait()


async def _fallback_partial_cancellation_stream_model(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str]:
    yield 'The partial '
    assert _partial_cancellation_activity_started is not None
    _partial_cancellation_activity_started.set()
    try:
        # Block until the run's cancellation cancels the model activity.
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        # The stream ends normally as the run's cancellation reaches the activity, which then returns what it streamed.
        yield 'reply'


async def _partial_cancellation_event_stream_handler(
    ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]
) -> None:
    async for _ in stream:
        pass


_partial_cancellation_agents: dict[str, Agent[None, Any]] = {
    # Opted in to keeping what was streamed. A short heartbeat timeout delivers the cancellation to the activity quickly.
    'opted_in': Agent(
        FunctionModel(stream_function=_partial_cancellation_stream_model),
        name='partial_cancellation_agent',
        deps_type=type(None),
        capabilities=[
            TemporalDurability(
                event_stream_handler=_partial_cancellation_event_stream_handler,
                model_activity_config=ActivityConfig(
                    heartbeat_timeout=timedelta(seconds=1),
                    cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                ),
            )
        ],
    ),
    # The default config, with the default `heartbeat_timeout`, so waiting for the activity would show.
    'default': Agent(
        FunctionModel(stream_function=_partial_cancellation_stream_model),
        name='default_partial_cancellation_agent',
        deps_type=type(None),
        capabilities=[TemporalDurability(event_stream_handler=_partial_cancellation_event_stream_handler)],
    ),
    # Opted in, with a `FallbackModel` and `'auto'` output, whose activity returns a `ResolvedOutputModeResult`.
    'fallback': Agent(
        FallbackModel(FunctionModel(stream_function=_fallback_partial_cancellation_stream_model)),
        name='fallback_partial_cancellation_agent',
        deps_type=type(None),
        output_type=int,
        capabilities=[
            TemporalDurability(
                event_stream_handler=_partial_cancellation_event_stream_handler,
                model_activity_config=ActivityConfig(
                    heartbeat_timeout=timedelta(seconds=1),
                    cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                ),
            )
        ],
    ),
}

_partial_cancellation_messages: list[ModelMessage] = []
"""What the cancelled run recorded, as a workflow cancelled by `handle.cancel()` can't return it."""

_partial_cancellation_usage: list[RunUsage] = []
"""The usage the cancelled run recorded."""

_partial_cancellation_waits: list[timedelta] = []
"""How long, on the workflow's clock, the run took to raise once the signal cancelled it."""


@workflow.defn
class PartialCancellationWorkflow:
    def __init__(self) -> None:
        self._token = CancellationToken()
        self._cancelled_at: datetime | None = None

    @workflow.run
    async def run(self, prompt: str, scenario: str) -> str:
        try:
            await _partial_cancellation_agents[scenario].run(prompt, cancellation_token=self._token)
        except RunCancelled as exc:
            assert self._cancelled_at is not None
            _partial_cancellation_waits[:] = [workflow.now() - self._cancelled_at]
            _partial_cancellation_messages[:] = exc.all_messages()
            _partial_cancellation_usage[:] = [exc.usage]
            return 'run cancelled'
        except asyncio.CancelledError as exc:
            run_cancelled = RunCancelled.from_cancellation(exc)
            assert run_cancelled is not None
            _partial_cancellation_messages[:] = run_cancelled.all_messages()
            _partial_cancellation_usage[:] = [run_cancelled.usage]
            raise
        return 'completed'  # pragma: no cover

    @workflow.signal
    def cancel(self) -> None:
        self._cancelled_at = workflow.now()
        self._token.cancel()


async def _run_partial_cancellation_workflow(
    client: Client, *, by_signal: bool, scenario: str = 'opted_in'
) -> tuple[list[ModelMessage], WorkflowHistory]:
    global _partial_cancellation_activity_started

    _partial_cancellation_activity_started = asyncio.Event()
    _partial_cancellation_messages.clear()
    _partial_cancellation_usage.clear()
    _partial_cancellation_waits.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PartialCancellationWorkflow],
        plugins=[AgentPlugin(agent) for agent in _partial_cancellation_agents.values()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            PartialCancellationWorkflow.run,
            args=['Write a reply.', scenario],
            id=f'{PartialCancellationWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await _partial_cancellation_activity_started.wait()
        if by_signal:
            await handle.signal(PartialCancellationWorkflow.cancel)
            assert await handle.result() == 'run cancelled'
        else:
            await handle.cancel()
            with pytest.raises(WorkflowFailureError) as exc_info:
                await handle.result()
            assert isinstance(exc_info.value.__cause__, TemporalCancelledError)
        return list(_partial_cancellation_messages), await handle.fetch_history()


def _assert_streamed_partial_kept(messages: list[ModelMessage]) -> None:
    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.parts == [TextPart(content='The partial reply')]
    assert response.state == 'interrupted'
    # The partial's usage is billed once, as the one request the run made.
    [usage] = _partial_cancellation_usage
    assert usage.requests == 1
    assert usage.output_tokens == response.usage.output_tokens > 0


async def _replay_partial_cancellation(history: WorkflowHistory) -> None:
    await Replayer(
        workflows=[PartialCancellationWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[PydanticAIPlugin()],
    ).replay_workflow(history)


def _scheduled_model_activity(history: WorkflowHistory) -> ActivityTaskScheduledEventAttributes:
    [scheduled] = [
        event.activity_task_scheduled_event_attributes
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__model_request_stream')
    ]
    return scheduled


def _has_patch_marker(history: WorkflowHistory) -> bool:
    """Whether the run recorded the `pydantic_ai:stream_cancel_partial` patch marker."""
    return any(
        event.HasField('marker_recorded_event_attributes')
        and b'pydantic_ai:stream_cancel_partial' in event.SerializeToString()
        for event in history.events
    )


async def test_temporal_run_cancelled_by_signal_loses_streamed_partial_by_default(client: Client) -> None:
    """By default, a run cancelled while its model activity streams stops at once and records an empty response.

    The run issues exactly the commands it did before streamed partials could be kept: it never checks the patch
    marker, so none is recorded, and it schedules the model activity with the same input (its parameters and deps)
    and no header, so the activity fails on the cancellation as before rather than returning what it streamed. The
    history can't show that last part: the workflow completes before the activity learns of the cancellation, from the
    response to a heartbeat up to 24 seconds later, after which nothing is recorded. The `unmarked` case of
    `test_temporal_marked_stream_activity_keeps_partial_only_for_a_requested_cancel` runs the activity without the
    header and pins it.
    """
    messages, history = await _run_partial_cancellation_workflow(client, by_signal=True, scenario='default')

    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.parts == []
    assert response.state == 'interrupted'
    # Waiting for the activity would take up to 24 seconds, with the default `heartbeat_timeout` of 30.
    [wait] = _partial_cancellation_waits
    assert wait < timedelta(seconds=5)
    assert not _has_patch_marker(history)
    scheduled = _scheduled_model_activity(history)
    assert len(scheduled.input.payloads) == 2
    assert dict(scheduled.header.fields) == {}
    await _replay_partial_cancellation(history)


async def test_temporal_run_cancelled_by_signal_keeps_streamed_partial_response(client: Client) -> None:
    """Opted in, a run cancelled while its model activity streams keeps what was streamed, as `'interrupted'`."""
    messages, history = await _run_partial_cancellation_workflow(client, by_signal=True)

    _assert_streamed_partial_kept(messages)
    assert _has_patch_marker(history)
    # The same input, and a header that has the activity return what it streamed for the cancellation.
    scheduled = _scheduled_model_activity(history)
    assert len(scheduled.input.payloads) == 2
    assert list(scheduled.header.fields) == ['pydantic-ai-keep-partial-on-cancel']
    await _replay_partial_cancellation(history)


async def test_temporal_workflow_cancel_keeps_streamed_partial_response(client: Client) -> None:
    """Opted in, cancelling the workflow keeps what the run's model activity streamed; the workflow still ends cancelled."""
    messages, history = await _run_partial_cancellation_workflow(client, by_signal=False)

    _assert_streamed_partial_kept(messages)
    await _replay_partial_cancellation(history)


@pytest.mark.parametrize(
    ('details', 'marked'),
    [
        pytest.param(ActivityCancellationDetails(cancel_requested=True, timed_out=True), True, id='heartbeat-timeout'),
        pytest.param(
            ActivityCancellationDetails(cancel_requested=True, worker_shutdown=True), True, id='worker-shutdown'
        ),
        pytest.param(ActivityCancellationDetails(cancel_requested=True, paused=True), True, id='paused'),
        pytest.param(ActivityCancellationDetails(cancel_requested=True, reset=True), True, id='reset'),
        pytest.param(ActivityCancellationDetails(cancel_requested=True), True, id='cancel-requested'),
        pytest.param(ActivityCancellationDetails(cancel_requested=True), False, id='unmarked'),
    ],
)
async def test_temporal_marked_stream_activity_keeps_partial_only_for_a_requested_cancel(
    details: ActivityCancellationDetails, marked: bool
) -> None:
    """A streamed model activity marked to keep its partial returns it only for a cancellation the workflow requested.

    Ended by a heartbeat timeout, a worker shutting down, a pause or a reset, it still fails, so Temporal retries the
    attempt, and the run records nothing the attempt streamed. Scheduled without the header, as a run that didn't opt
    in schedules it, it fails even for a requested cancellation. The activity runs in an `ActivityEnvironment`, which
    sets the cancellation details a real worker reports: reaching a heartbeat timeout or a worker shutdown through a
    worker would take a stalled event loop or a second worker to retry on.
    """
    global _partial_cancellation_activity_started

    durability = TemporalDurability.from_agent(_partial_cancellation_agents['opted_in'])
    assert durability is not None
    [registration] = [
        registered
        for registered in durability.temporal_activities
        if (ActivityDefinition.must_from_callable(registered).name or '').endswith('__model_request_stream')  # pyright: ignore[reportUnknownMemberType]
    ]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='marked-stream-run')
    params = _RequestParams(
        messages=[ModelRequest(parts=[UserPromptPart('Write a reply.')])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )

    _partial_cancellation_activity_started = asyncio.Event()
    env = ActivityEnvironment()
    # The header the workflow schedules an opted-in stream's activity with, as the plugin's interceptor reads it.
    token = _keeps_partial_mark.set(marked)
    try:
        run = asyncio.create_task(env.run(registration, params, None))
    finally:
        _keeps_partial_mark.reset(token)
    await _partial_cancellation_activity_started.wait()
    env.cancel(cancellation_details=details)

    if not marked or details.timed_out or details.worker_shutdown or details.paused or details.reset:
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        response = await run
        assert isinstance(response, ModelResponse)
        assert response.parts == [TextPart(content='The partial reply')]
        assert response.state == 'interrupted'


async def test_temporal_stream_cancellation_replays_history_recorded_without_the_partial(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A history an opted-in run recorded before a cancelled stream's activity handed over its partial replays.

    Without the patch marker, the run waits for the activity (`WAIT_CANCELLATION_COMPLETED`) but discards its result,
    so it records an empty interrupted response.
    """
    patched = workflow.patched

    def without_stream_cancel_partial(patch_id: str) -> bool:
        return False if patch_id == 'pydantic_ai:stream_cancel_partial' else patched(patch_id)

    monkeypatch.setattr(workflow, 'patched', without_stream_cancel_partial)
    messages, history = await _run_partial_cancellation_workflow(client, by_signal=True)
    monkeypatch.undo()

    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.parts == []
    assert response.state == 'interrupted'
    await _replay_partial_cancellation(history)


async def test_temporal_run_cancelled_by_signal_keeps_fallback_model_stream_response(client: Client) -> None:
    """A run cancelled as its `FallbackModel` stream's activity completes keeps the response, with `'auto'` output.

    The activity returns the response with the output mode the answering model resolved `'auto'` to, which the run
    unwraps to record the response, as it records a bare `ModelResponse`.
    """
    messages, history = await _run_partial_cancellation_workflow(client, by_signal=True, scenario='fallback')

    _assert_streamed_partial_kept(messages)
    await _replay_partial_cancellation(history)


async def _migration_event_stream_handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


async def _migration_tool() -> str:
    return 'tool result'


async def _second_migration_tool() -> str:
    return 'second tool result'


_migration_agent_name = 'temporal_agent_migration'

# A tool call makes the recorded history include graph-level `__event_stream_handler`
# activities and a tool-call activity, so replay verifies the workflow-side event
# dispatch sequence — not just the model activities.
_legacy_migration_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        TestModel(custom_output_text='migrated'),
        name=_migration_agent_name,
        deps_type=type(None),
        tools=[_migration_tool],
    ),
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_handler=_migration_event_stream_handler,
)

_capability_migration_agent = Agent(
    TestModel(custom_output_text='migrated'),
    name=_migration_agent_name,
    deps_type=type(None),
    tools=[_migration_tool],
    capabilities=[
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_migration_event_stream_handler,
        )
    ],
)


async def test_temporal_agent_rejects_timeout() -> None:
    """The deprecated wrapper agent has no replay-safe clock, so it points to `TemporalDurability` instead."""
    with pytest.raises(UserError, match='`timeout` is not supported by the deprecated `TemporalAgent`'):
        await _legacy_migration_agent.run('hello', timeout=1)


_batched_legacy_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(TestModel(), name='temporal_batched_agent', capabilities=[BatchModelRequests()]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class TemporalAgentModelWrapperWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _batched_legacy_agent.run(prompt)).output


async def test_temporal_agent_rejects_model_wrappers(client: Client) -> None:
    """In a workflow, the deprecated wrapper agent sends requests without the capabilities' model wrappers."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalAgentModelWrapperWorkflow],
        activities=_batched_legacy_agent.temporal_activities,
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                TemporalAgentModelWrapperWorkflow.run,
                args=['hello'],
                id=f'{TemporalAgentModelWrapperWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UserError.__name__
    assert cause.message == snapshot(
        '`TemporalAgent` does not support capabilities that wrap the model, such as `BatchModelRequests`. '
        'Use `TemporalDurability` instead.'
    )


_short_circuit_handled_event_kinds: list[str] = []


async def _record_short_circuit_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _short_circuit_handled_event_kinds.append(event.event_kind)


async def _short_circuit_model_request(
    ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from the hook')])


_short_circuit_legacy_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        TestModel(),
        name='temporal_short_circuit_agent',
        capabilities=[Hooks(model_request=_short_circuit_model_request)],
    ),
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_handler=_record_short_circuit_events,
)


@workflow.defn
class TemporalAgentShortCircuitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _short_circuit_legacy_agent.run(prompt)).output


async def test_temporal_agent_dispatches_no_response_boundaries(client: Client) -> None:
    """The deprecated wrapper agent hands its handler no response start or end, so a run recorded before they existed replays.

    A `wrap_model_request` hook that skips the model replays its response's events in the workflow, and the
    wrapper runs one handler activity per event.
    """
    _short_circuit_handled_event_kinds.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalAgentShortCircuitWorkflow],
        activities=_short_circuit_legacy_agent.temporal_activities,
    ):
        handle = await client.start_workflow(
            TemporalAgentShortCircuitWorkflow.run,
            args=['hello'],
            id=f'{TemporalAgentShortCircuitWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'from the hook'

    history = await handle.fetch_history()
    handler_activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and 'event_stream_handler' in event.activity_task_scheduled_event_attributes.activity_type.name
    ]
    assert len(handler_activities) == len(_short_circuit_handled_event_kinds)
    assert _short_circuit_handled_event_kinds == snapshot(['part_start', 'final_result', 'part_end'])


_migration_agent: AbstractAgent[None, str] = _legacy_migration_agent


@workflow.defn
class TemporalAgentMigrationWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _migration_agent.run(prompt)).output


async def test_temporal_agent_history_replays_after_migrating_to_durability(client: Client) -> None:
    """A recorded wrapper-agent workflow must replay with the capability implementation.

    This is an engine-level replay test rather than a provider VCR test: the compatibility
    contract is the Temporal activity payload and result schema, independent of the provider.
    """
    global _migration_agent

    _migration_agent = _legacy_migration_agent
    workflow_id = f'{TemporalAgentMigrationWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalAgentMigrationWorkflow],
        activities=_legacy_migration_agent.temporal_activities,
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            TemporalAgentMigrationWorkflow.run,
            args=['hello'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert output == 'migrated'

    _migration_agent = _capability_migration_agent
    try:
        await Replayer(
            workflows=[TemporalAgentMigrationWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=pydantic_data_converter,
        ).replay_workflow(history)
    finally:
        _migration_agent = _legacy_migration_agent


class _UnpatchedEventDispatchDurability(TemporalDurability[None]):
    @property
    def _batch_event_stream_dispatch(self) -> bool:
        return False


_event_dispatch_agent_name = 'event_dispatch_patch_replay'
# Two tools, so the model response that `TestModel` returns holds two calls: an unpatched
# history then has one event-handler activity per call, which the patched burst loop must replay.
_EVENT_ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=30), schedule_to_close_timeout=timedelta(seconds=45)
)
_unpatched_event_dispatch_agent = Agent(
    TestModel(custom_output_text='replayed'),
    name=_event_dispatch_agent_name,
    deps_type=type(None),
    tools=[_migration_tool, _second_migration_tool],
    capabilities=[
        _UnpatchedEventDispatchDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_migration_event_stream_handler,
            event_stream_handler_activity_config=_EVENT_ACTIVITY_CONFIG,
        )
    ],
)
_patched_event_dispatch_agent = Agent(
    TestModel(custom_output_text='replayed'),
    name=_event_dispatch_agent_name,
    deps_type=type(None),
    tools=[_migration_tool, _second_migration_tool],
    capabilities=[
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_migration_event_stream_handler,
            event_stream_handler_activity_config=_EVENT_ACTIVITY_CONFIG,
        )
    ],
)
_event_dispatch_agent: AbstractAgent[None, str] = _patched_event_dispatch_agent


class _DispatchedEvent(TypedDict):
    event_kind: str


class _EventHandlerActivityInput(TypedDict):
    event: _DispatchedEvent | list[_DispatchedEvent]


_event_handler_activity_input_ta = TypeAdapter(_EventHandlerActivityInput)


def _recorded_call_event_units(history: WorkflowHistory) -> list[tuple[int, int, int, str]]:
    """Each event-handler activity carrying tool call events: how many, its timeouts in seconds, and its summary."""
    units: list[tuple[int, int, int, str]] = []
    for event in history.events:
        if not event.HasField('activity_task_scheduled_event_attributes'):
            continue
        scheduled = event.activity_task_scheduled_event_attributes
        if not scheduled.activity_type.name.endswith('__event_stream_handler'):
            continue
        payload = _event_handler_activity_input_ta.validate_json(scheduled.input.payloads[0].data)['event']
        events = payload if isinstance(payload, list) else [payload]
        if calls := sum(entry['event_kind'] == 'function_tool_call' for entry in events):
            summary = json.loads(event.user_metadata.summary.data)
            timeouts = scheduled.start_to_close_timeout.seconds, scheduled.schedule_to_close_timeout.seconds
            units.append((calls, *timeouts, summary))
    return units


@workflow.defn
class EventDispatchPatchReplayWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _event_dispatch_agent.run(prompt)).output


@pytest.mark.parametrize('record_patched', [False, True])
async def test_event_dispatch_patch_replays_patched_and_unpatched_histories(
    client: Client, record_patched: bool
) -> None:
    global _event_dispatch_agent

    recorded_agent = _patched_event_dispatch_agent if record_patched else _unpatched_event_dispatch_agent
    _event_dispatch_agent = recorded_agent
    workflow_id = f'{EventDispatchPatchReplayWorkflow.__name__}-{record_patched}-{uuid.uuid4()}'
    try:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[EventDispatchPatchReplayWorkflow],
            plugins=[AgentPlugin(recorded_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            output = await client.execute_workflow(
                EventDispatchPatchReplayWorkflow.run,
                args=['hello'],
                id=workflow_id,
                task_queue=TASK_QUEUE,
            )
            history = await client.get_workflow_handle(workflow_id).fetch_history()

        assert output == 'replayed'
        # The unpatched recording dispatches one activity per call; the patched one sends both calls as one burst,
        # which gets each event's timeouts once per event.
        assert _recorded_call_event_units(history) == (
            [(2, 60, 90, 'handle events: 2')]
            if record_patched
            else [(1, 30, 45, 'handle event: function_tool_call'), (1, 30, 45, 'handle event: function_tool_call')]
        )

        _event_dispatch_agent = _patched_event_dispatch_agent
        await Replayer(
            workflows=[EventDispatchPatchReplayWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=pydantic_data_converter,
        ).replay_workflow(history)
    finally:
        _event_dispatch_agent = _patched_event_dispatch_agent


def test_temporal_agent_construction_warns_deprecated() -> None:
    """The `TemporalAgent` deprecation fires at runtime; the module-level filters only suppress it."""
    with pytest.warns(PydanticAIDeprecationWarning, match='`TemporalAgent` is deprecated'):
        TemporalAgent(Agent(TestModel(), name='temporal_agent_deprecation_probe'))  # pyright: ignore[reportDeprecated]


async def test_temporal_operation_backend_registers_novel_id_generically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.durable_exec._operation import DurableOperation, NoCacheIdentity, TypedResultCodec
    from pydantic_ai.durable_exec.temporal._operation_backend import (
        TemporalOperationBackend,
        TemporalParameterTransport,
    )

    @dataclass(frozen=True)
    class NovelOperationId:
        name: str

    @dataclass(frozen=True)
    class Params:
        value: str

    @dataclass(frozen=True)
    class WireParams:
        value: str

    class Transport(TemporalParameterTransport[Params, tuple[WireParams, None]]):
        wire_type = WireParams
        result_type = str

        def dump(self, params: Params) -> tuple[WireParams, None]:
            return WireParams(params.value), None

        def load(self, payload: tuple[WireParams, None], *, runtime: object) -> Params:
            return Params(payload[0].value)

    async def handler(params: Params) -> str:
        return f'handled:{params.value}'

    async def execute_registered_activity(
        activity: Callable[..., object], *, args: Sequence[object], **config: object
    ) -> object:
        return await cast(Any, activity)(*args)

    monkeypatch.setattr(
        'pydantic_ai.durable_exec.temporal._operation_backend.execute_activity',
        execute_registered_activity,
    )
    operation = DurableOperation(
        operation_id=cast(Any, NovelOperationId('novel')),
        handler=handler,
        parameter_transport=Transport(),
        cache_identity=NoCacheIdentity[Params](),
        result_codec=TypedResultCodec[str](str, mode='identity'),
        config_role='capability',
    )
    backend = TemporalOperationBackend(
        agent_name='novel',
        deps_type=type(None),
        model_config={},
        event_config={},
        tool_config={},
        resolve_tool_config=lambda operation_id, tool, tool_name: {},
    )
    bound, registrations = backend.register(operation, name='novel.generic', config={})

    assert await bound(Params('input')) == 'handled:input'
    assert registrations == (cast(Any, bound).registration,)


async def test_temporal_durability_accepts_legacy_cancel_activity_payload() -> None:
    """Temporal decodes old cancel payloads and manages only inferred models."""
    response = ModelResponse(parts=[TextPart(content='cancel')], model_name='test')
    params = TypeAdapter(_CancelParams).validate_python({'response': response, 'model_id': None})
    assert params == _CancelParams(response=response)
    assert params.serialized_run_context is None

    class RecordingModel(LifecycleTrackingModel):
        def __init__(self, name: str, events: list[str], *, fail: bool = False):
            super().__init__(events, fail=fail)
            self.name = name

        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            self.events.append(f'cancel:{self.name}')
            if self.fail:
                raise RuntimeError('cancel failed')

    default_events: list[str] = []
    registered_events: list[str] = []
    default_model = RecordingModel('default', default_events)
    registered_model = RecordingModel('registered', registered_events)
    agent = Agent(
        default_model,
        name='legacy_cancel_payload',
        capabilities=[TemporalDurability(models={'registered': registered_model})],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    signature = inspect.signature(durability.cancel_suspended_response_activity)
    assert signature.parameters['deps'].default is None

    await durability.cancel_suspended_response_activity(_CancelParams(response=response, model_id='registered'))
    await durability.cancel_suspended_response_activity(_CancelParams(response=response))
    assert registered_events == ['cancel:registered']
    assert default_events == ['cancel:default']

    inferred_events: list[str] = []
    inferred_model = RecordingModel('inferred', inferred_events)
    with patch('pydantic_ai.durable_exec.temporal._durability.infer_model', return_value=inferred_model):
        await durability.cancel_suspended_response_activity(_CancelParams(response=response, model_id='unregistered'))
    assert inferred_events == ['enter', 'cancel:inferred', 'exit:none']

    failing_events: list[str] = []
    failing_model = RecordingModel('failing', failing_events, fail=True)
    with (
        patch('pydantic_ai.durable_exec.temporal._durability.infer_model', return_value=failing_model),
        pytest.raises(RuntimeError, match='cancel failed'),
    ):
        await durability.cancel_suspended_response_activity(_CancelParams(response=response, model_id='failing'))
    assert failing_events == ['enter', 'cancel:failing', 'exit:RuntimeError']


async def test_temporal_cancel_activity_installs_the_rebuilt_run_context() -> None:
    """A model's `cancel_suspended_response` finds the run's context, and none for a payload recorded before it was carried."""
    seen: list[str | None] = []

    class ContextRecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            ctx = get_current_run_context()
            seen.append(None if ctx is None else ctx.run_id)

    agent = Agent(ContextRecordingModel(), name='cancel_run_context', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    response = ModelResponse(parts=[TextPart('suspended')])

    await durability.cancel_suspended_response_activity(
        _CancelParams(response=response, serialized_run_context={'run_id': 'the-run'})
    )
    await durability.cancel_suspended_response_activity(_CancelParams(response=response))

    assert seen == ['the-run', None]
    assert get_current_run_context() is None


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_complex_agent_run_in_workflow(
    allow_model_requests: None, client_with_logfire: Client, capfire: CaptureLogfire, complex_agent_mcp: None
):
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[ComplexAgentWorkflow],
        plugins=[AgentPlugin(complex_temporal_agent)],
    ):
        output = await client_with_logfire.execute_workflow(
            ComplexAgentWorkflow.run,
            args=[
                'Tell me: the capital of the country; the weather there; the product name',
                Deps(country='Mexico'),
            ],
            id=ComplexAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            Response(
                answers=[
                    Answer(label='Capital of the country', answer='Mexico City'),
                    Answer(label='Weather in the capital', answer='Sunny'),
                    Answer(label='Product Name', answer='Pydantic AI'),
                ]
            )
        )
    exporter = capfire.exporter

    spans = exporter.exported_spans_as_dict()
    basic_spans_by_id = {
        span['context']['span_id']: BasicSpan(
            parent_id=span['parent']['span_id'] if span['parent'] else None,
            content=attributes.get('event') or attributes.get('logfire.msg') or span['name'],
        )
        for span in spans
        if (attributes := span.get('attributes'))
    }
    root_span = None
    for basic_span in basic_spans_by_id.values():
        if basic_span.parent_id is None:
            root_span = basic_span
        else:
            parent_id = basic_span.parent_id
            parent_span = basic_spans_by_id[parent_id]
            parent_span.children.append(basic_span)

    def _normalize_json_spans(span: BasicSpan) -> None:
        """Normalize non-deterministic tool_call_ids in JSON event spans."""
        import json

        for child in span.children:
            if child.content.startswith('{'):
                try:
                    data = json.loads(child.content)
                    _strip_volatile_fields(data)
                    child.content = json.dumps(data)
                except json.JSONDecodeError:
                    pass
            _normalize_json_spans(child)

    def _strip_volatile_fields(obj: dict[str, Any]) -> None:
        for k, v in obj.items():
            if k in ('tool_call_id', 'timestamp'):
                obj[k] = None
            elif isinstance(v, dict):
                _strip_volatile_fields(cast(dict[str, Any], v))

    assert root_span is not None
    drop_fastmcp_client_spans(root_span)
    _normalize_json_spans(root_span)

    assert root_span == snapshot(
        BasicSpan(
            content='StartWorkflow:ComplexAgentWorkflow',
            children=[
                BasicSpan(content='RunWorkflow:ComplexAgentWorkflow'),
                BasicSpan(
                    content='complex_agent run',
                    children=[
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__mcp_server__mcp__get_tools',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__mcp_server__mcp__get_tools',
                                    children=[BasicSpan(content='tools/list')],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__complex_agent__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__complex_agent__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=1'),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_country", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_country", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": "tool-call", "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "part": {"tool_name": "get_product_name", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": "tool-call", "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "delta": {"tool_name_delta": null, "args_delta": "{}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 1, "part": {"tool_name": "get_product_name", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_country", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_product_name", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(content='running tool: get_country'),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_country", "content": "Mexico", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='running tool: get_product_name',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__complex_agent__mcp_server__mcp__call_tool',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__complex_agent__mcp_server__mcp__call_tool',
                                            children=[BasicSpan(content='tools/call get_product_name')],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_product_name", "content": "Pydantic AI", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__complex_agent__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__complex_agent__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=2'),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_weather", "args": "", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "city", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Mexico", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " City", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "get_weather", "args": "{\\"city\\":\\"Mexico City\\"}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_weather", "args": "{\\"city\\":\\"Mexico City\\"}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='running tool: get_weather',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__complex_agent__toolset__<agent>__call_tool',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__complex_agent__toolset__<agent>__call_tool'
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "get_weather", "content": "sunny", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='StartActivity:agent__complex_agent__model_request_stream',
                                    children=[
                                        BasicSpan(
                                            content='RunActivity:agent__complex_agent__model_request_stream',
                                            children=[
                                                BasicSpan(content='ctx.run_step=3'),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "final_result", "args": "", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "previous_part_kind": null, "canonical_system": null, "event_kind": "part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"tool_name": "final_result", "tool_call_id": null, "event_kind": "final_result"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answers", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":[", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Capital", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " of", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " the", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " country", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Mexico", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " City", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"},{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Weather", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " in", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " the", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " capital", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Sunny", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"},{\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "label", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "Product", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " Name", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\",\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "answer", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\":\\"", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "P", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "yd", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "antic", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": " AI", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "\\"}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "delta": {"tool_name_delta": null, "args_delta": "]}", "tool_call_id": null, "provider_name": null, "provider_details": null, "part_delta_kind": "tool_call"}, "event_kind": "part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index": 0, "part": {"tool_name": "final_result", "args": "{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product Name\\",\\"answer\\":\\"Pydantic AI\\"}]}", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "next_part_kind": null, "canonical_system": null, "event_kind": "part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "final_result", "args": "{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product Name\\",\\"answer\\":\\"Pydantic AI\\"}]}", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "output_tool_call"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='StartActivity:agent__complex_agent__event_stream_handler',
                            children=[
                                BasicSpan(
                                    content='RunActivity:agent__complex_agent__event_stream_handler',
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content='{"part": {"tool_name": "final_result", "content": "Final result processed.", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "event_kind": "output_tool_result"}'
                                        ),
                                    ],
                                )
                            ],
                        ),
                    ],
                ),
                BasicSpan(content='CompleteWorkflow:ComplexAgentWorkflow'),
            ],
        )
    )


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_complex_agent_run(allow_model_requests: None, complex_agent_mcp: None):
    events: list[AgentStreamEvent] = []

    async def event_stream_handler(
        ctx: RunContext[Deps],
        stream: AsyncIterable[AgentStreamEvent],
    ):
        async for event in stream:
            events.append(event)

    with complex_temporal_agent.override(deps=Deps(country='Mexico')):
        result = await complex_temporal_agent.run(
            'Tell me: the capital of the country; the weather there; the product name',
            deps=Deps(country='The Netherlands'),
            event_stream_handler=event_stream_handler,
        )
    assert result.output == snapshot(
        Response(
            answers=[
                Answer(label='Capital', answer='The capital of Mexico is Mexico City.'),
                Answer(label='Weather', answer='The weather in Mexico City is currently sunny.'),
                Answer(label='Product Name', answer='The product name is Pydantic AI.'),
            ]
        )
    )
    assert events == snapshot(
        [
            ModelResponseStartEvent(origin=ANY, model_name='gpt-4o-2024-08-06', provider_name='openai'),
            PartStartEvent(
                index=0,
                part=ToolCallPart(tool_name='get_country', args='', tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z'),
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='{}', tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z')
            ),
            PartEndEvent(
                index=0,
                part=ToolCallPart(tool_name='get_country', args='{}', tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z'),
                next_part_kind='tool-call',
            ),
            PartStartEvent(
                index=1,
                part=ToolCallPart(tool_name='get_product_name', args='', tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5'),
                previous_part_kind='tool-call',
            ),
            PartDeltaEvent(
                index=1, delta=ToolCallPartDelta(args_delta='{}', tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5')
            ),
            PartEndEvent(
                index=1,
                part=ToolCallPart(
                    tool_name='get_product_name', args='{}', tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5'
                ),
            ),
            ModelResponseEndEvent(
                origin=ANY,
                status='complete',
                response=ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='get_country', args='{}', tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z'),
                        ToolCallPart(
                            tool_name='get_product_name', args='{}', tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5'
                        ),
                    ],
                    usage=RequestUsage(
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        input_tokens=364,
                        output_tokens=40,
                        cost=Decimal('0.00131'),
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'timestamp': IsDatetime(),
                        'service_tier': 'default',
                        'finish_reason': 'tool_calls',
                    },
                    provider_response_id='chatcmpl-C2QD1kGWsTW5OWiqAtOSFEAOfPfQH',
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            FunctionToolCallEvent(
                part=ToolCallPart(tool_name='get_country', args='{}', tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z'),
                args_valid=True,
            ),
            FunctionToolCallEvent(
                part=ToolCallPart(
                    tool_name='get_product_name', args='{}', tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5'
                ),
                args_valid=True,
            ),
            FunctionToolResultEvent(
                part=ToolReturnPart(
                    tool_name='get_country',
                    content='Mexico',
                    tool_call_id='call_q2UyBRP7eXNTzAoR8lEhjc9Z',
                    timestamp=IsDatetime(),
                )
            ),
            FunctionToolResultEvent(
                part=ToolReturnPart(
                    tool_name='get_product_name',
                    content='Pydantic AI',
                    tool_call_id='call_b51ijcpFkDiTQG1bQzsrmtW5',
                    timestamp=IsDatetime(),
                )
            ),
            ModelResponseStartEvent(origin=ANY, model_name='gpt-4o-2024-08-06', provider_name='openai'),
            PartStartEvent(
                index=0,
                part=ToolCallPart(tool_name='get_weather', args='', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv'),
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='{"', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='city', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='Mexico', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' City', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='"}', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv')
            ),
            PartEndEvent(
                index=0,
                part=ToolCallPart(
                    tool_name='get_weather', args='{"city":"Mexico City"}', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv'
                ),
            ),
            ModelResponseEndEvent(
                origin=ANY,
                status='complete',
                response=ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='get_weather',
                            args='{"city":"Mexico City"}',
                            tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv',
                        )
                    ],
                    usage=RequestUsage(
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        input_tokens=423,
                        output_tokens=15,
                        cost=Decimal('0.0012075'),
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'timestamp': IsDatetime(),
                        'service_tier': 'default',
                        'finish_reason': 'tool_calls',
                    },
                    provider_response_id='chatcmpl-C2QD2NQfRbWW5ww5we2oDjS1mgHtK',
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            FunctionToolCallEvent(
                part=ToolCallPart(
                    tool_name='get_weather', args='{"city":"Mexico City"}', tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv'
                ),
                args_valid=True,
            ),
            FunctionToolResultEvent(
                part=ToolReturnPart(
                    tool_name='get_weather',
                    content='sunny',
                    tool_call_id='call_LwxJUB9KppVyogRRLQsamRJv',
                    timestamp=IsDatetime(),
                )
            ),
            ModelResponseStartEvent(origin=ANY, model_name='gpt-4o-2024-08-06', provider_name='openai'),
            PartStartEvent(
                index=0,
                part=ToolCallPart(
                    tool_name='final_result', args='', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn', tool_kind='output'
                ),
            ),
            FinalResultEvent(tool_name='final_result', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn'),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='{"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='answers', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":[', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='{"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='label', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='Capital', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='","', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='answer', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='The', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' capital', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' of', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' Mexico', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' is', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' Mexico', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' City', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='."', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='},{"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='label', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='Weather', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='","', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='answer', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='The', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' weather', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' in', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' Mexico', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' City', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' is', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' currently', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' sunny', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='."', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='},{"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='label', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='Product', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' Name', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='","', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='answer', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='":"', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='The', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' product', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' name', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' is', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' P', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='yd', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='antic', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=' AI', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='."', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta='}', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartDeltaEvent(
                index=0, delta=ToolCallPartDelta(args_delta=']}', tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn')
            ),
            PartEndEvent(
                index=0,
                part=ToolCallPart(
                    tool_name='final_result',
                    args='{"answers":[{"label":"Capital","answer":"The capital of Mexico is Mexico City."},{"label":"Weather","answer":"The weather in Mexico City is currently sunny."},{"label":"Product Name","answer":"The product name is Pydantic AI."}]}',
                    tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn',
                    tool_kind='output',
                ),
            ),
            ModelResponseEndEvent(
                origin=ANY,
                status='complete',
                response=ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args='{"answers":[{"label":"Capital","answer":"The capital of Mexico is Mexico City."},{"label":"Weather","answer":"The weather in Mexico City is currently sunny."},{"label":"Product Name","answer":"The product name is Pydantic AI."}]}',
                            tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        input_tokens=448,
                        output_tokens=62,
                        cost=Decimal('0.00174'),
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'timestamp': IsDatetime(),
                        'service_tier': 'default',
                        'finish_reason': 'tool_calls',
                    },
                    provider_response_id='chatcmpl-C2QD4vblfNcSDeoXmULJR4umoKNqY',
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            OutputToolCallEvent(
                part=ToolCallPart(
                    tool_name='final_result',
                    args='{"answers":[{"label":"Capital","answer":"The capital of Mexico is Mexico City."},{"label":"Weather","answer":"The weather in Mexico City is currently sunny."},{"label":"Product Name","answer":"The product name is Pydantic AI."}]}',
                    tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn',
                    tool_kind='output',
                ),
                args_valid=True,
            ),
            OutputToolResultEvent(
                part=ToolReturnPart(
                    tool_name='final_result',
                    content='Final result processed.',
                    tool_call_id='call_CCGIWaMeYWmxOQ91orkmTvzn',
                    tool_kind='output',
                    timestamp=IsDatetime(),
                )
            ),
        ]
    )


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_multiple_agents(allow_model_requests: None, client: Client, complex_agent_mcp: None):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflow, ComplexAgentWorkflow],
        plugins=[AgentPlugin(simple_temporal_agent), AgentPlugin(complex_temporal_agent)],
    ):
        output = await client.execute_workflow(
            SimpleAgentWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=SimpleAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')

        output = await client.execute_workflow(
            ComplexAgentWorkflow.run,
            args=[
                'Tell me: the capital of the country; the weather there; the product name',
                Deps(country='Mexico'),
            ],
            id=ComplexAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            Response(
                answers=[
                    Answer(label='Capital of the Country', answer='Mexico City'),
                    Answer(label='Weather in Mexico City', answer='Sunny'),
                    Answer(label='Product Name', answer='Pydantic AI'),
                ]
            )
        )


async def test_agent_name_collision(allow_model_requests: None, client: Client):
    same_name_agent = TemporalAgent(Agent(model, name='simple_agent'), activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]
    with pytest.raises(ValueError, match='More than one activity named agent__simple_agent__event_stream_handler'):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[SimpleAgentWorkflow],
            plugins=[AgentPlugin(simple_temporal_agent), AgentPlugin(same_name_agent)],
        ):
            pass


async def test_agent_without_name():
    with pytest.raises(
        UserError,
        match=re.escape(
            "An agent needs to have a unique `name` in order to be used with Temporal. The name will be used to identify the agent's activities within the workflow."
        ),
    ):
        TemporalAgent(Agent())  # pyright: ignore[reportDeprecated]


async def test_agent_without_model():
    with pytest.raises(
        UserError,
        match=re.escape(
            "The wrapped agent's `model` or the TemporalAgent's `models` parameter must provide at least one Model instance to be used with Temporal. Models cannot be set at agent run time."
        ),
    ):
        TemporalAgent(Agent(name='test_agent'))  # pyright: ignore[reportDeprecated]


async def test_temporal_agent():
    assert isinstance(complex_temporal_agent.model, TemporalModel)
    assert complex_temporal_agent.model.wrapped == complex_agent.model

    toolsets = complex_temporal_agent.toolsets
    assert len(toolsets) == 5

    # Empty function toolset for the agent's own tools
    assert isinstance(toolsets[0], FunctionToolset)
    assert toolsets[0].id == '<agent>'
    assert toolsets[0].tools == {}

    # Wrapped function toolset for the agent's own tools
    assert isinstance(toolsets[1], TemporalFunctionToolset)
    assert toolsets[1].id == '<agent>'
    assert isinstance(toolsets[1].wrapped, FunctionToolset)
    assert toolsets[1].wrapped.tools.keys() == {'get_weather'}

    # Wrapped 'country' toolset
    assert isinstance(toolsets[2], TemporalFunctionToolset)
    assert toolsets[2].id == 'country'
    assert toolsets[2].wrapped == complex_agent.toolsets[1]
    assert isinstance(toolsets[2].wrapped, FunctionToolset)
    assert toolsets[2].wrapped.tools.keys() == {'get_country'}

    # Wrapped 'mcp' MCP server
    assert isinstance(toolsets[3], TemporalMCPToolset)
    assert toolsets[3].id == 'mcp'
    assert toolsets[3].wrapped == complex_agent.toolsets[2]

    # Unwrapped 'external' toolset
    assert isinstance(toolsets[4], ExternalToolset)
    assert toolsets[4].id == 'external'
    assert toolsets[4] == complex_agent.toolsets[3]

    assert [
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in complex_temporal_agent.temporal_activities
    ] == snapshot(
        [
            'agent__complex_agent__event_stream_handler',
            'agent__complex_agent__model_request',
            'agent__complex_agent__model_request_stream',
            'agent__complex_agent__model_cancel_suspended_response',
            'agent__complex_agent__toolset__<agent>__call_tool',
            'agent__complex_agent__toolset__country__call_tool',
            'agent__complex_agent__mcp_server__mcp__get_instructions',
            'agent__complex_agent__mcp_server__mcp__get_tools',
            'agent__complex_agent__mcp_server__mcp__call_tool',
        ]
    )


def test_temporal_wrapper_visit_and_replace():
    """Temporal wrapper toolsets should not be replaced by visit_and_replace."""
    from pydantic_ai.durable_exec.temporal._function_toolset import TemporalFunctionToolset

    toolsets = complex_temporal_agent._toolsets  # pyright: ignore[reportPrivateUsage]
    temporal_function_toolsets = [ts for ts in toolsets if isinstance(ts, TemporalFunctionToolset)]
    assert len(temporal_function_toolsets) >= 1

    temporal_function_toolset = temporal_function_toolsets[0]

    # visit_and_replace should return self for temporal wrappers
    result = temporal_function_toolset.visit_and_replace(lambda t: FunctionToolset(id='replaced'))
    assert result is temporal_function_toolset


async def test_temporal_agent_run(allow_model_requests: None):
    result = await simple_temporal_agent.run('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


def test_temporal_agent_run_sync(allow_model_requests: None):
    result = simple_temporal_agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


async def test_temporal_agent_run_stream(allow_model_requests: None):
    async with simple_temporal_agent.run_stream('What is the capital of Mexico?') as result:
        assert [c async for c in result.stream_text(debounce_by=None)] == snapshot(
            [
                'The',
                'The capital',
                'The capital of',
                'The capital of Mexico',
                'The capital of Mexico is',
                'The capital of Mexico is Mexico',
                'The capital of Mexico is Mexico City',
                'The capital of Mexico is Mexico City.',
            ]
        )


async def test_temporal_agent_run_stream_events(allow_model_requests: None):
    async with simple_temporal_agent.run_stream_events('What is the capital of Mexico?') as event_stream:
        events = [event async for event in event_stream]
    assert events == snapshot(
        [
            ModelResponseStartEvent(origin=ANY, model_name='gpt-4o-2024-08-06', provider_name='openai'),
            PartStartEvent(index=0, part=TextPart(content='The')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' capital')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' of')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' Mexico')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' is')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' Mexico')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' City')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='.')),
            PartEndEvent(index=0, part=TextPart(content='The capital of Mexico is Mexico City.')),
            ModelResponseEndEvent(
                origin=ANY,
                status='complete',
                response=ModelResponse(
                    parts=[TextPart(content='The capital of Mexico is Mexico City.')],
                    usage=RequestUsage(
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        input_tokens=14,
                        output_tokens=8,
                        cost=Decimal('0.000115'),
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={'timestamp': IsDatetime(), 'service_tier': 'default', 'finish_reason': 'stop'},
                    provider_response_id='chatcmpl-CMidXKdPxbospUp4AUR74aqBOfcdf',
                    finish_reason='stop',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            AgentRunResultEvent(result=AgentRunResult(output='The capital of Mexico is Mexico City.')),
        ]
    )


async def test_temporal_agent_iter(allow_model_requests: None):
    output: list[str] = []
    async with simple_temporal_agent.iter('What is the capital of Mexico?') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for chunk in stream.stream_text(debounce_by=None):
                        output.append(chunk)
    assert output == snapshot(
        [
            'The',
            'The capital',
            'The capital of',
            'The capital of Mexico',
            'The capital of Mexico is',
            'The capital of Mexico is Mexico',
            'The capital of Mexico is Mexico City',
            'The capital of Mexico is Mexico City.',
        ]
    )


@workflow.defn
class SimpleAgentWorkflowWithRunSync:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = simple_temporal_agent.run_sync(prompt)
        return result.output  # pragma: no cover


async def test_temporal_agent_run_sync_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithRunSync],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot('`agent.run_sync()` cannot be used inside a Temporal workflow. Use `await agent.run()` instead.'),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithRunSync.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithRunSync.__name__,
                task_queue=TASK_QUEUE,
            )


def drop_first_message(msgs: list[ModelMessage]) -> list[ModelMessage]:
    return msgs[1:] if len(msgs) > 1 else msgs


agent_with_sync_history_processor = Agent(
    model, name='agent_with_sync_history_processor', capabilities=[ProcessHistory(drop_first_message)]
)

temporal_agent_with_sync_history_processor = TemporalAgent(  # pyright: ignore[reportDeprecated]
    agent_with_sync_history_processor, activity_config=BASE_ACTIVITY_CONFIG
)


@workflow.defn
class AgentWithSyncHistoryProcessorWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await temporal_agent_with_sync_history_processor.run(prompt)
        return result.output


async def test_temporal_agent_with_sync_history_processor(allow_model_requests: None, client: Client):
    """Test that sync history processors work inside Temporal workflows.

    This validates that the _disable_threads ContextVar is properly set
    by TemporalAgent._temporal_overrides(), allowing sync history processors to
    execute without triggering NotImplementedError from anyio.to_thread.run_sync.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AgentWithSyncHistoryProcessorWorkflow],
        plugins=[AgentPlugin(temporal_agent_with_sync_history_processor)],
    ):
        output = await client.execute_workflow(
            AgentWithSyncHistoryProcessorWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=AgentWithSyncHistoryProcessorWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


_replay_scope_seen: list[bool] = []


@dataclass
class _RecordsReplayScope(AbstractCapability[Any]):
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _replay_scope_seen.append(in_replay_scope())
        return request_context


temporal_agent_in_replay_scope = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(TestModel(), name='agent_in_replay_scope', capabilities=[_RecordsReplayScope()]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class AgentInReplayScopeWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await temporal_agent_in_replay_scope.run(prompt)
        return result.output


async def test_temporal_agent_runs_in_a_replay_scope(client: Client):
    """The deprecated `TemporalAgent` runs its agent in `replay_scope()`, like `TemporalDurability`.

    Core uses it to skip `RequestLimitApproachingWarning` on a replayed request and to drop an error filter on it,
    which would otherwise fail the workflow task on every retry. A capability records the scope from inside the
    workflow's run; the worker is unsandboxed so the test sees what it recorded. `TestModel` needs no recording.
    """
    _replay_scope_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AgentInReplayScopeWorkflow],
        plugins=[AgentPlugin(temporal_agent_in_replay_scope)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            AgentInReplayScopeWorkflow.run,
            args=['Hello'],
            id=AgentInReplayScopeWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'success (no tool calls)'
    assert _replay_scope_seen and all(_replay_scope_seen)
    assert not in_replay_scope()


agent_with_sync_instructions = Agent(model, name='agent_with_sync_instructions')


@agent_with_sync_instructions.instructions
def sync_instructions_fn() -> str:
    return 'You are a helpful assistant.'


temporal_agent_with_sync_instructions = TemporalAgent(  # pyright: ignore[reportDeprecated]
    agent_with_sync_instructions, activity_config=BASE_ACTIVITY_CONFIG
)


@workflow.defn
class AgentWithSyncInstructionsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await temporal_agent_with_sync_instructions.run(prompt)
        return result.output


async def test_temporal_agent_with_sync_instructions(allow_model_requests: None, client: Client):
    """Test that sync instructions functions work inside Temporal workflows.

    This validates that the _disable_threads ContextVar is properly set
    by TemporalAgent._temporal_overrides(), allowing sync instructions functions to
    execute without triggering NotImplementedError from anyio.to_thread.run_sync.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AgentWithSyncInstructionsWorkflow],
        plugins=[AgentPlugin(temporal_agent_with_sync_instructions)],
    ):
        output = await client.execute_workflow(
            AgentWithSyncInstructionsWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=AgentWithSyncInstructionsWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


@workflow.defn
class SimpleAgentWorkflowWithRunStream:
    @workflow.run
    async def run(self, prompt: str) -> str:
        async with simple_temporal_agent.run_stream(prompt) as result:
            pass
        return await result.get_output()  # pragma: no cover


async def test_temporal_agent_run_stream_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithRunStream],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                '`agent.run_stream()` cannot be used inside a Temporal workflow. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithRunStream.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithRunStream.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class SimpleAgentWorkflowWithRunStreamEvents:
    @workflow.run
    async def run(self, prompt: str) -> list[AgentStreamEvent | AgentRunResultEvent]:
        async with simple_temporal_agent.run_stream_events(prompt) as event_stream:
            return [event async for event in event_stream]  # pragma: no cover


async def test_temporal_agent_run_stream_events_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithRunStreamEvents],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                '`agent.run_stream_events()` cannot be used inside a Temporal workflow. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithRunStreamEvents.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithRunStreamEvents.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class SimpleAgentWorkflowWithIter:
    @workflow.run
    async def run(self, prompt: str) -> str:
        async with simple_temporal_agent.iter(prompt) as run:
            async for _ in run:
                pass
        return 'done'  # pragma: no cover


async def test_temporal_agent_iter_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithIter],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                '`agent.iter()` cannot be used inside a Temporal workflow. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithIter.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithIter.__name__,
                task_queue=TASK_QUEUE,
            )


async def test_temporal_agent_realtime_session_in_workflow():
    # A realtime session opens a long-lived, non-deterministic connection, so it can't run inside a
    # workflow; the guard trips before the model is ever connected.
    with patch.object(workflow, 'in_workflow', return_value=True):
        with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
            async with simple_temporal_agent.realtime(cast('Any', object())).session():
                pass  # pragma: no cover


async def test_temporal_agent_realtime_signaling_in_workflow():
    # Browser-call signaling issues a live provider request, so it is guarded like a session: the two
    # helpers reach the agent through `_resolve_realtime_session`, which the wrapper guards too.
    with patch.object(workflow, 'in_workflow', return_value=True):
        realtime = simple_temporal_agent.realtime(cast('Any', object()))
        with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
            await realtime.answer_webrtc_offer('v=0')
        with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot run in Temporal workflow code'):
            await realtime.hang_up(WebRTCSession(provider_name='openai', session_id='rtc_x'))


class _FakeRealtimeConnection(InferredConnection):
    async def send_input(self, content: Any) -> None: ...  # pragma: no cover

    async def codec_events(self) -> AsyncIterator[Any]:
        return
        yield  # pragma: no cover


class _FakeRealtimeModel(RealtimeModel):
    @property
    def model_name(self) -> str:
        return 'fake-realtime'

    @property
    def system(self) -> str:
        return 'fake'

    @property
    def profile(self) -> RealtimeModelProfile:
        return RealtimeModelProfile(
            supports_image_input=True,
            supports_manual_turn_control=True,
            supports_interruption=True,
            supports_output_truncation=True,
            supports_session_seeding=True,
            supported_native_tools=frozenset(),
        )

    @asynccontextmanager
    async def connect(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: RealtimeModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[_FakeRealtimeConnection]:
        yield _FakeRealtimeConnection()


async def test_temporal_agent_realtime_session_outside_workflow():
    # Outside a workflow, the session is delegated to the wrapped agent.
    async with simple_temporal_agent.realtime(_FakeRealtimeModel()).session() as session:
        assert isinstance(session, RealtimeSession)
        assert [event async for event in session] == []


async def simple_event_stream_handler(
    ctx: RunContext,
    stream: AsyncIterable[AgentStreamEvent],
):
    pass


@workflow.defn
class SimpleAgentWorkflowWithEventStreamHandler:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt, event_stream_handler=simple_event_stream_handler)
        return result.output  # pragma: no cover


async def test_temporal_agent_run_in_workflow_with_event_stream_handler(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithEventStreamHandler],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Event stream handler cannot be set at agent run time inside a Temporal workflow, it must be set at agent creation time.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithEventStreamHandler.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithEventStreamHandler.__name__,
                task_queue=TASK_QUEUE,
            )


# Unregistered model instance for testing error case
unregistered_model = OpenAIChatModel(
    'gpt-4o-mini',
    provider=OpenAIProvider(
        api_key=os.getenv('OPENAI_API_KEY', 'mock-api-key'),
        http_client=http_client,
    ),
)


@workflow.defn
class SimpleAgentWorkflowWithRunModel:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt, model=unregistered_model)
        return result.output  # pragma: no cover


async def test_temporal_agent_run_in_workflow_with_model(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithRunModel],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Arbitrary model instances cannot be used at runtime inside a Temporal workflow. Register the model via `models` or reference a registered model by id.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithRunModel.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithRunModel.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class SimpleAgentWorkflowWithOverrideModel:
    @workflow.run
    async def run(self, prompt: str) -> None:
        with simple_temporal_agent.override(model=model):
            pass


async def test_temporal_agent_override_capabilities_in_workflow() -> None:
    """The guard raises before any model request, so there is nothing to record: `in_workflow` is patched instead."""
    with patch.object(workflow, 'in_workflow', return_value=True):
        with pytest.raises(
            UserError, match='Capabilities cannot be contextually overridden inside a Temporal workflow'
        ):
            with simple_temporal_agent.override(capabilities=[]):
                pass


async def test_temporal_agent_override_model_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithOverrideModel],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Model cannot be contextually overridden inside a Temporal workflow, it must be set at agent creation time.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithOverrideModel.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithOverrideModel.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class SimpleAgentWorkflowWithOverrideTools:
    @workflow.run
    async def run(self, prompt: str) -> None:
        with simple_temporal_agent.override(tools=[get_weather]):
            pass


async def test_temporal_agent_override_tools_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithOverrideTools],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Tools cannot be contextually overridden inside a Temporal workflow, they must be set at agent creation time.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithOverrideTools.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithOverrideTools.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class SimpleAgentWorkflowWithOverrideDeps:
    @workflow.run
    async def run(self, prompt: str) -> str:
        with simple_temporal_agent.override(deps=None):
            result = await simple_temporal_agent.run(prompt)
            return result.output


async def test_temporal_agent_override_deps_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithOverrideDeps],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        output = await client.execute_workflow(
            SimpleAgentWorkflowWithOverrideDeps.run,
            args=['What is the capital of Mexico?'],
            id=SimpleAgentWorkflowWithOverrideDeps.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


agent_with_sync_tool = Agent(model, name='agent_with_sync_tool', tools=[get_weather])


# This needs to be done before the `TemporalAgent` is bound to the workflow.
temporal_agent_with_sync_tool_activity_disabled = TemporalAgent(  # pyright: ignore[reportDeprecated]
    agent_with_sync_tool,
    activity_config=BASE_ACTIVITY_CONFIG,
    tool_activity_config={
        '<agent>': {
            'get_weather': False,
        },
    },
)


@workflow.defn
class AgentWorkflowWithSyncToolActivityDisabled:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await temporal_agent_with_sync_tool_activity_disabled.run(prompt)
        return result.output  # pragma: no cover


async def test_temporal_agent_sync_tool_activity_disabled(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AgentWorkflowWithSyncToolActivityDisabled],
        plugins=[AgentPlugin(temporal_agent_with_sync_tool_activity_disabled)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "Temporal activity config for tool 'get_weather' has been explicitly set to `False` (activity disabled by `durable=False`, its Temporal metadata or `tool_activity_config`), but non-async tools are run in threads which are not supported outside of an activity. Make the tool function async instead."
            ),
        ):
            await client.execute_workflow(
                AgentWorkflowWithSyncToolActivityDisabled.run,
                args=['What is the weather in Mexico City?'],
                id=AgentWorkflowWithSyncToolActivityDisabled.__name__,
                task_queue=TASK_QUEUE,
            )


unserializable_deps_agent = Agent(model, name='unserializable_deps_agent', deps_type=Model)


@unserializable_deps_agent.tool
async def get_model_name(ctx: RunContext[Model]) -> str:
    return ctx.deps.model_name  # pragma: no cover


# This needs to be done before the `TemporalAgent` is bound to the workflow.
unserializable_deps_temporal_agent = TemporalAgent(unserializable_deps_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class UnserializableDepsAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await unserializable_deps_temporal_agent.run(prompt, deps=unserializable_deps_temporal_agent.model)
        return result.output  # pragma: no cover


async def test_temporal_agent_with_unserializable_deps_type(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnserializableDepsAgentWorkflow],
        plugins=[AgentPlugin(unserializable_deps_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "A value passed to a Temporal activity failed to be serialized (Unable to serialize unknown type: <class 'pydantic_ai.providers.openai.OpenAIProvider'>). Temporal requires all values that are passed to activities to be serializable using Pydantic's `TypeAdapter`. Besides `deps`, this includes `model_settings`, the `RunContext` `metadata` and `tool_call_metadata`, tool `metadata`, and the payload fields of any emitted `CustomEvent` or `CapabilityEvent`, which ride the event stream handler activity."
            ),
        ):
            await client.execute_workflow(
                UnserializableDepsAgentWorkflow.run,
                args=['What is the model name?'],
                id=UnserializableDepsAgentWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


hitl_agent = Agent(
    model,
    name='hitl_agent',
    output_type=[str, DeferredToolRequests],
    instructions='Just call tools without asking for confirmation.',
)


@hitl_agent.tool
async def create_file(ctx: RunContext, path: str) -> None:
    raise CallDeferred


@hitl_agent.tool
async def delete_file(ctx: RunContext, path: str) -> bool:
    if not ctx.tool_call_approved:
        raise ApprovalRequired
    return True


hitl_temporal_agent = TemporalAgent(hitl_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class HitlAgentWorkflow:
    def __init__(self):
        self._status: Literal['running', 'waiting_for_results', 'done'] = 'running'
        self._deferred_tool_requests: DeferredToolRequests | None = None
        self._deferred_tool_results: DeferredToolResults | None = None

    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        while True:
            result = await hitl_temporal_agent.run(
                message_history=messages, deferred_tool_results=self._deferred_tool_results
            )
            messages = result.all_messages()

            if isinstance(result.output, DeferredToolRequests):
                self._deferred_tool_requests = result.output
                self._deferred_tool_results = None
                self._status = 'waiting_for_results'

                await workflow.wait_condition(lambda: self._deferred_tool_results is not None)
                self._status = 'running'
            else:
                self._status = 'done'
                return result

    @workflow.query
    def get_status(self) -> Literal['running', 'waiting_for_results', 'done']:
        return self._status

    @workflow.query
    def get_deferred_tool_requests(self) -> DeferredToolRequests | None:
        return self._deferred_tool_requests

    @workflow.signal
    def set_deferred_tool_results(self, results: DeferredToolResults) -> None:
        self._status = 'running'
        self._deferred_tool_requests = None
        self._deferred_tool_results = results


async def test_temporal_agent_with_hitl_tool(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[HitlAgentWorkflow],
        plugins=[AgentPlugin(hitl_temporal_agent)],
    ):
        workflow = await client.start_workflow(
            HitlAgentWorkflow.run,
            args=['Delete the file `.env` and create `test.txt`'],
            id=HitlAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        while True:
            await asyncio.sleep(1)
            status = await workflow.query(HitlAgentWorkflow.get_status)
            if status == 'done':
                break
            elif status == 'waiting_for_results':  # pragma: no branch
                deferred_tool_requests = await workflow.query(HitlAgentWorkflow.get_deferred_tool_requests)
                assert deferred_tool_requests is not None

                results = DeferredToolResults()
                # Approve all calls
                for tool_call in deferred_tool_requests.approvals:
                    results.approvals[tool_call.tool_call_id] = True

                for tool_call in deferred_tool_requests.calls:
                    results.calls[tool_call.tool_call_id] = 'Success'

                await workflow.signal(HitlAgentWorkflow.set_deferred_tool_results, results)

        result = await workflow.result()
        assert result.output == snapshot(
            'The file `.env` has been deleted and `test.txt` has been created successfully.'
        )
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='Delete the file `.env` and create `test.txt`',
                            timestamp=IsDatetime(),
                        )
                    ],
                    # NOTE in other tests we check timestamp=IsNow(tz=timezone.utc)
                    # but temporal tests fail when we use IsNow
                    timestamp=IsDatetime(),
                    instructions='Just call tools without asking for confirmation.',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='delete_file',
                            args='{"path": ".env"}',
                            tool_call_id='call_jYdIdRZHxZTn5bWCq5jlMrJi',
                        ),
                        ToolCallPart(
                            tool_name='create_file',
                            args='{"path": "test.txt"}',
                            tool_call_id='call_TmlTVWQbzrXCZ4jNsCVNbNqu',
                        ),
                    ],
                    usage=RequestUsage(
                        input_tokens=71,
                        output_tokens=46,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0006375'),
                        output_reasoning_tokens=0,
                    ),
                    model_name=IsStr(),
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'tool_calls',
                        'service_tier': 'default',
                        'timestamp': '2025-08-28T22:11:03Z',
                    },
                    provider_response_id=IsStr(),
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='delete_file',
                            content=True,
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                        ),
                        ToolReturnPart(
                            tool_name='create_file',
                            content='Success',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                        ),
                    ],
                    timestamp=IsDatetime(),
                    instructions='Just call tools without asking for confirmation.',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        TextPart(
                            content='The file `.env` has been deleted and `test.txt` has been created successfully.'
                        )
                    ],
                    usage=RequestUsage(
                        input_tokens=133,
                        output_tokens=19,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0005225'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'stop',
                        'service_tier': 'default',
                        'timestamp': '2025-08-28T22:11:06Z',
                    },
                    provider_response_id=IsStr(),
                    finish_reason='stop',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
            ]
        )


model_retry_agent = Agent(model, name='model_retry_agent')


@model_retry_agent.tool_plain
def get_weather_in_city(city: str) -> str:
    if city != 'Mexico City':
        raise ModelRetry('Did you mean Mexico City?')
    return 'sunny'


model_retry_temporal_agent = TemporalAgent(model_retry_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class ModelRetryWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        result = await model_retry_temporal_agent.run(prompt)
        return result


async def test_temporal_agent_with_model_retry(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ModelRetryWorkflow],
        plugins=[AgentPlugin(model_retry_temporal_agent)],
    ):
        workflow = await client.start_workflow(
            ModelRetryWorkflow.run,
            args=['What is the weather in CDMX?'],
            id=ModelRetryWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        result = await workflow.result()
        assert result.output == snapshot('The weather in Mexico City is currently sunny.')
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='What is the weather in CDMX?',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='get_weather_in_city',
                            args='{"city":"CDMX"}',
                            tool_call_id=IsStr(),
                        )
                    ],
                    usage=RequestUsage(
                        input_tokens=47,
                        output_tokens=17,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0002875'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'tool_calls',
                        'service_tier': 'default',
                        'timestamp': '2025-08-28T23:19:50Z',
                    },
                    provider_response_id=IsStr(),
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content='Did you mean Mexico City?',
                            tool_name='get_weather_in_city',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='get_weather_in_city',
                            args='{"city":"Mexico City"}',
                            tool_call_id=IsStr(),
                        )
                    ],
                    usage=RequestUsage(
                        input_tokens=87,
                        output_tokens=17,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.0003875'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'tool_calls',
                        'service_tier': 'default',
                        'timestamp': '2025-08-28T23:19:51Z',
                    },
                    provider_response_id=IsStr(),
                    finish_reason='tool_call',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='get_weather_in_city',
                            content='sunny',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[TextPart(content='The weather in Mexico City is currently sunny.')],
                    usage=RequestUsage(
                        input_tokens=116,
                        output_tokens=10,
                        details={
                            'accepted_prediction_tokens': 0,
                            'audio_tokens': 0,
                            'reasoning_tokens': 0,
                            'rejected_prediction_tokens': 0,
                        },
                        cost=Decimal('0.00039'),
                        output_reasoning_tokens=0,
                    ),
                    model_name='gpt-4o-2024-08-06',
                    model_id='openai:gpt-4o',
                    timestamp=IsDatetime(),
                    provider_name='openai',
                    provider_url='https://api.openai.com/v1/',
                    canonical_system='openai',
                    provider_details={
                        'finish_reason': 'stop',
                        'service_tier': 'default',
                        'timestamp': '2025-08-28T23:19:52Z',
                    },
                    provider_response_id=IsStr(),
                    finish_reason='stop',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
                ),
            ]
        )


tool_failed_agent = Agent(TestModel(call_tools=['failing_tool']), name='tool_failed_agent')


@tool_failed_agent.tool_plain
def failing_tool() -> str:
    raise ToolFailed('Disk full')


tool_failed_temporal_agent = TemporalAgent(tool_failed_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class ToolFailedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[tuple[str, Any, str]]:
        result = await tool_failed_temporal_agent.run(prompt)
        return [
            (part.tool_name, part.content, part.outcome)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]


async def test_temporal_agent_with_tool_failed(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ToolFailedWorkflow],
        plugins=[AgentPlugin(tool_failed_temporal_agent)],
    ):
        tool_returns = await client.execute_workflow(
            ToolFailedWorkflow.run,
            args=['Call the failing tool'],
            id=ToolFailedWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert tool_returns == [('failing_tool', 'Disk full', 'failed')]


def return_settings(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(str(agent_info.model_settings))])


return_settings_model = FunctionModel(return_settings, settings=model_settings)


settings_agent = Agent(return_settings_model, name='settings_agent')


# This needs to be done before the `TemporalAgent` is bound to the workflow.
settings_temporal_agent = TemporalAgent(settings_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class SettingsAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await settings_temporal_agent.run(prompt)
        return result.output


async def test_custom_model_settings(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SettingsAgentWorkflow],
        plugins=[AgentPlugin(settings_temporal_agent)],
    ):
        output = await client.execute_workflow(
            SettingsAgentWorkflow.run,
            args=['Give me those settings'],
            id=SettingsAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot("{'max_tokens': 123, 'custom_setting': 'custom_value'}")


# `httpx.Timeout` is a documented `ModelSettings.timeout` value, but it isn't serializable by
# Pydantic, so it fails when the model request activity is scheduled — the error must not blame `deps`.
timeout_settings_agent = Agent(
    FunctionModel(return_settings, settings=ModelSettings(timeout=httpx.Timeout(10.0))),
    name='timeout_settings_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UnserializableModelSettingsWorkflow:
    @workflow.run
    async def run(self) -> str:
        result = await timeout_settings_agent.run('Give me those settings')
        return result.output  # pragma: no cover


async def test_unserializable_model_settings(client: Client):
    """An unserializable `model_settings` value fails the workflow with an accurate `UserError`.

    The expected type name is built from `httpx.Timeout` itself because importing `google-genai`
    replaces it with a subclass of its own, so the name depends on what the session imported.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnserializableModelSettingsWorkflow],
        plugins=[AgentPlugin(timeout_settings_agent)],
    ):
        with workflow_raises(
            UserError,
            f'A value passed to a Temporal activity failed to be serialized '
            f'(Unable to serialize unknown type: {httpx.Timeout!r}). '
            "Temporal requires all values that are passed to activities to be serializable using Pydantic's "
            '`TypeAdapter`. Besides `deps`, this includes `model_settings`, the `RunContext` `metadata` and '
            '`tool_call_metadata`, tool `metadata`, and the payload fields of any emitted `CustomEvent` or '
            '`CapabilityEvent`, which ride the event stream handler activity.',
        ):
            await client.execute_workflow(
                UnserializableModelSettingsWorkflow.run,
                id=UnserializableModelSettingsWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


def test_temporal_run_context_preserves_run_id():
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        run_id='run-123',
    )

    serialized = TemporalRunContext.serialize_run_context(ctx)
    assert serialized['run_id'] == 'run-123'

    reconstructed = TemporalRunContext.deserialize_run_context(serialized, deps=None)
    assert reconstructed.run_id == 'run-123'


def _workspace_context(workspace: Workspace) -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage(), workspace=workspace)


def test_temporal_run_context_omits_ref_until_the_workspace_has_one():
    workspace = Workspace(FakeWorkspace('not-created-yet'))
    serialized = TemporalRunContext.serialize_run_context(_workspace_context(workspace))
    assert 'workspace_ref' not in serialized


def test_temporal_run_context_serializes_the_local_workspace_ref(tmp_path: Path):
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    serialized = TemporalRunContext.serialize_run_context(_workspace_context(workspace))
    assert serialized['workspace_ref'] == WorkspaceRef(provider='local', id=str(tmp_path))


async def test_temporal_run_context_serializes_only_a_concrete_workspace_ref():
    workspace = Workspace(RecordingWorkspaceBackend(WorkspaceRef(provider='fake', id='preprovisioned')))
    serialized = TemporalRunContext.serialize_run_context(_workspace_context(workspace))
    assert serialized['workspace_ref'] == WorkspaceRef(provider='fake', id='preprovisioned')

    decoded = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=None)
    assert decoded.workspace is decoded.workspace
    assert replace(decoded).workspace is decoded.workspace
    assert decoded.workspace.ref is None
    # Without a worker agent to rebuild it through, the ref cannot become a workspace.
    with pytest.raises(WorkspaceUnavailableError, match=r'No workspace is attached to this run'):
        await decoded.workspace.run(['pwd'])


async def test_temporal_application_deserializer_restores_validated_workspace_ref():
    class ApplicationTemporalRunContext(TemporalRunContext[None]):
        @classmethod
        def deserialize_run_context(cls, ctx: dict[str, Any], deps: None) -> TemporalRunContext[None]:
            ref = TypeAdapter(WorkspaceRef).validate_python(ctx['workspace_ref'])
            workspace = ReadOnlyWorkspace(Workspace(RecordingWorkspaceBackend(ref)))
            return cls(**{**ctx, 'workspace': workspace}, deps=deps)

    restored = deserialize_run_context(
        ApplicationTemporalRunContext,
        {'workspace_ref': {'provider': 'fake', 'id': 'readonly-ref'}},
        deps=None,
        agent=None,
    )
    copied = replace(restored, run_id='copy')
    assert copied.workspace is restored.workspace
    assert copied.workspace.ref == WorkspaceRef(provider='fake', id='readonly-ref')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await copied.workspace.run(['touch', 'blocked'])


class TemporalAgentWorkspaceCapability(AbstractCapability[None]):
    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> FakeWorkspace:
        return FakeWorkspace(ref.id if ref is not None else 'fresh', ref=ref)


temporal_agent_workspace_agent = Agent(
    TestModel(call_tools=['probe_workspace']),
    name='temporal_agent_workspace',
    deps_type=type(None),
    capabilities=[TemporalAgentWorkspaceCapability()],
)


@temporal_agent_workspace_agent.tool
async def probe_workspace(ctx: RunContext[None]) -> str:
    return (await ctx.workspace.run(['pwd'])).stdout


temporal_agent_workspace_wrapper = TemporalAgent(  # pyright: ignore[reportDeprecated]
    temporal_agent_workspace_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class TemporalAgentWorkspaceWorkflow:
    @workflow.run
    async def run(self, kind: str) -> str:
        workspace: Any
        if kind == 'ref':
            workspace = WorkspaceRef(provider='fake', id='existing-123')
        elif kind == 'live':
            workspace = FakeWorkspace('live')
        else:
            workspace = None
        result = await temporal_agent_workspace_wrapper.run('Use the workspace probe.', workspace=workspace)
        return result.output  # pragma: no cover


@pytest.mark.parametrize('kind', ['ref', 'live', 'capability'])
async def test_temporal_agent_rejects_a_workspace_inside_a_workflow(client: Client, kind: str) -> None:
    """The deprecated wrapper has no durability capability, so a workspace's operations could not run as activities."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalAgentWorkspaceWorkflow],
        plugins=[AgentPlugin(temporal_agent_workspace_wrapper)],
    ):
        with workflow_raises(
            UserError,
            'Workspaces are not supported inside a Temporal workflow through the deprecated wrapper agent. Use '
            '`Agent(..., capabilities=[TemporalDurability()])`, which runs every workspace operation as a durable '
            'unit, and attach the workspace through a capability such as `LocalWorkspace`.',
        ):
            await client.execute_workflow(
                TemporalAgentWorkspaceWorkflow.run,
                kind,
                id=f'{TemporalAgentWorkspaceWorkflow.__name__}-{kind}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )


async def test_temporal_agent_still_takes_a_workspace_outside_a_workflow() -> None:
    result = await temporal_agent_workspace_wrapper.run('Use the workspace probe.', workspace=FakeWorkspace('live'))
    assert result.output == '{"probe_workspace":"connected"}'


def test_temporal_agent_refuses_a_durable_unsupported_capability_when_it_wraps_the_agent() -> None:
    agent = Agent(TestModel(), name='temporal_agent_unsupported', capabilities=[DurableUnsupportedCapability()])
    with pytest.raises(UserError) as exc_info:
        TemporalAgent(agent)  # pyright: ignore[reportDeprecated]
    assert str(exc_info.value) == durable_unsupported_message(TEMPORAL_ENGINE_SPEC, wrapper='TemporalAgent')


@workflow.defn
class TemporalAgentDurableUnsupportedRunWorkflow:
    @workflow.run
    async def run(self, case: str) -> str:
        result = await simple_temporal_agent.run('Hello', capabilities=[RUN_CAPABILITY_CASES[case]()])
        return result.output  # pragma: no cover


@pytest.mark.parametrize('case', list(RUN_CAPABILITY_CASES))
async def test_temporal_agent_refuses_a_durable_unsupported_run_capability_in_a_workflow(
    client: Client, case: str
) -> None:
    """The wrapper adds no durability capability, so the capability it adds to each run gives the run its spec."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalAgentDurableUnsupportedRunWorkflow],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(UserError, durable_unsupported_message(TEMPORAL_ENGINE_SPEC)):
            await client.execute_workflow(
                TemporalAgentDurableUnsupportedRunWorkflow.run,
                args=[case],
                id=f'{TemporalAgentDurableUnsupportedRunWorkflow.__name__}_{case}',
                task_queue=TASK_QUEUE,
            )


def test_temporal_run_context_context_window_used_is_none_without_messages():
    reconstructed = TemporalRunContext.deserialize_run_context(
        TemporalRunContext.serialize_run_context(RunContext(deps=None, model=TestModel(), usage=RunUsage())), deps=None
    )
    assert reconstructed.context_window_used is None

    # Even if a custom activity context carries a model, the ratio stays unknown when it omits the
    # full message history, as the default Temporal context does to keep activity payloads small.
    reconstructed_with_model = TemporalRunContext(
        deps=None,
        model=TestModel(profile={'context_window': 100}),
        usage=RunUsage(),
        run_id='run-123',
    )
    assert reconstructed_with_model.context_window_used is None


run_id_test_agent = Agent(TestModel(custom_output_text='ok'), name='run_id_test_agent')

run_id_temporal_agent = TemporalAgent(run_id_test_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class RunIdAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, run_id: str) -> list[str]:
        result = await run_id_temporal_agent.run(prompt, run_id=run_id)
        return [result.run_id, *[m.run_id or '<unset>' for m in result.all_messages()]]


async def test_temporal_agent_explicit_run_id(client: Client):
    """A pre-minted `run_id=` survives Temporal activity serialization and stamps all new messages."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunIdAgentWorkflow],
        plugins=[AgentPlugin(run_id_temporal_agent)],
    ):
        output = await client.execute_workflow(
            RunIdAgentWorkflow.run,
            args=['Hello', 'run-from-temporal'],
            id=RunIdAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == ['run-from-temporal', 'run-from-temporal', 'run-from-temporal']


def test_temporal_run_context_serializes_metadata():
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        run_id='run-123',
        metadata={'env': 'prod'},
    )

    serialized = TemporalRunContext.serialize_run_context(ctx)
    assert serialized['metadata'] == {'env': 'prod'}

    reconstructed = TemporalRunContext.deserialize_run_context(serialized, deps=None)
    assert reconstructed.metadata == {'env': 'prod'}


def test_temporal_run_context_excludes_agent():
    """agent is not serialized but defaults to None after deserialization."""
    agent = Agent('test', name='test_agent')
    ctx = RunContext(
        deps=None,
        agent=agent,
        model=TestModel(),
        usage=RunUsage(),
        run_id='run-123',
    )

    serialized = TemporalRunContext.serialize_run_context(ctx)
    assert 'agent' not in serialized

    # Without agent — e.g. when _agent was never set on a temporal wrapper
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=None)
    assert reconstructed.agent is None

    # With agent — as used by TemporalAgent's wrappers
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=agent)
    assert reconstructed.agent is agent
    assert agent.name == 'test_agent'


def test_temporal_run_context_enqueue_raises_inside_activity():
    """`ctx.enqueue()` inside a Temporal activity whose result doesn't carry it raises the shared durable explanation.

    `pending_messages` isn't serialized across the activity boundary, so code running activity-side is in a
    durable unit whose result is replayed without re-running it. A tool call's activity records the message in
    its result for the workflow to queue; any other activity, such as an `event_stream_handler`'s, would drop it.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    serialized = TemporalRunContext.serialize_run_context(ctx)
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=None)

    with pytest.raises(UserError, match='enqueued messages would be dropped'):
        reconstructed.enqueue('later')
    # An empty enqueue stays a no-op, matching a normal run.
    assert reconstructed.enqueue() is None

    with recording_unit_side_effects() as effects:
        enqueue_id = reconstructed.enqueue('later')
    assert [pending.enqueue_id for pending in effects.enqueued] == [enqueue_id]


def test_temporal_run_context_serializes_usage():
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(
            requests=2,
            tool_calls=1,
            input_tokens=123,
            output_tokens=456,
            details={'foo': 1},
            future_tokens=7,
            label='original',
            zero_tokens=0,
        ),
        run_id='run-123',
    )

    serialized = TemporalRunContext.serialize_run_context(ctx)
    assert serialized['usage'] == ctx.usage

    reconstructed = TemporalRunContext.deserialize_run_context(serialized, deps=None)
    assert reconstructed.usage == ctx.usage


def test_temporal_run_context_serializes_usage_limits():
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        usage_limits=UsageLimits(request_limit=7, total_tokens_limit=1000),
        run_id='run-123',
    )

    serialized = TemporalRunContext.serialize_run_context(ctx)
    assert serialized['usage_limits'] == ctx.usage_limits

    reconstructed = TemporalRunContext.deserialize_run_context(serialized, deps=None)
    assert reconstructed.usage_limits == ctx.usage_limits


async def test_temporal_run_context_preserves_anchored_evidence():
    """Provider-exact evidence is computed workflow-side and survives the untyped activity payload."""
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        _anchored_evidence=AnchoredEvidence(
            discovered_tool_names=frozenset({'deferred_tool'}),
            loaded_capability_ids=frozenset({'deferred_capability'}),
        ),
    )

    wire = await _serialized_run_context_across_the_wire(ctx)
    reconstructed = TemporalRunContext.deserialize_run_context(wire, deps=None)

    assert reconstructed._anchored_evidence == AnchoredEvidence(  # pyright: ignore[reportPrivateUsage]
        discovered_tool_names=frozenset({'deferred_tool'}),
        loaded_capability_ids=frozenset({'deferred_capability'}),
    )


async def test_temporal_run_context_without_anchored_evidence_still_answers_availability():
    """A payload that predates the field keeps answering, with the history-derived window.

    `serialize_run_context` is a documented override point, so a subclass written against an
    earlier version returns a dict without it. Guarding it like the other omitted fields would
    turn that into a `UserError` from a tool that only asked whether it may run.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    wire = await _serialized_run_context_across_the_wire(ctx)
    older_payload = {name: value for name, value in wire.items() if name != '_anchored_evidence'}

    reconstructed = TemporalRunContext.deserialize_run_context(older_payload, deps=None)

    assert reconstructed._anchored_evidence == AnchoredEvidence()  # pyright: ignore[reportPrivateUsage]
    assert reconstructed.is_tool_available(ToolDefinition(name='hidden', defer_loading=True)) is False


@pytest.mark.parametrize('carried', [True, False, None])
async def test_temporal_run_context_accepts_the_legacy_capability_loaded_key(carried: bool | None):
    """A payload written under the old field name still lands on `capability_active`.

    An activity can be dispatched by one worker version and replayed by another, and
    `serialize_run_context` is a documented override point, so both a mid-deployment payload and a
    subclass written against the old name reach here. Without the mapping the value would sit in
    `__dict__` under a name nothing reads, and the guard would report `capability_active` as a
    field that never crossed the boundary.

    `None` is the case that matters most and is easiest to miss: it is what every activity dispatched
    *outside* capability dispatch carries, so a mapping keyed on the value rather than on the key's
    presence breaks the common path while passing for `True`.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), capability_active=carried)
    wire = await _serialized_run_context_across_the_wire(ctx)
    renamed = {'capability_active': 'capability_loaded', 'active_capability_ids': 'available_capability_ids'}
    legacy_payload = {renamed.get(name, name): value for name, value in wire.items()}
    assert 'capability_loaded' in legacy_payload
    assert 'available_capability_ids' in legacy_payload

    reconstructed = TemporalRunContext.deserialize_run_context(legacy_payload, deps=None)

    assert reconstructed.capability_active is carried
    # The second rename rides the same mapping: without it the guard would report
    # `active_capability_ids` as a field that never crossed the boundary.
    assert reconstructed.active_capability_ids == set()


async def _serialized_run_context_across_the_wire(ctx: RunContext[Any]) -> dict[str, Any]:
    """Serialize a run context and put it through Temporal's Pydantic data converter.

    The run context reaches an activity inside `CallToolParams.serialized_run_context`, which is
    `Any`-typed so `TemporalRunContext` subclasses can add their own fields. The converter has no
    type to decode against, so it hands back plain JSON — which is what makes rehydration in
    `TemporalRunContext.__init__` load-bearing rather than decoration.
    """
    params = CallToolParams(
        name='tool', tool_args={}, serialized_run_context=TemporalRunContext.serialize_run_context(ctx), tool_def=None
    )
    payloads = await pydantic_data_converter.encode([params])
    (decoded,) = await pydantic_data_converter.decode(payloads, [CallToolParams])
    return cast('dict[str, Any]', decoded.serialized_run_context)


async def test_temporal_run_context_rehydrates_containers():
    """Sets and usage arrive inside an activity as the objects they were.

    Everything structured degrades on the untyped hop: before rehydration `discovered_tool_names`
    and `loaded_capability_ids` arrived as `list`s, so `available_tool_names` raised
    `TypeError: unsupported operand type(s) for |: 'set' and 'list'` and
    `loaded_capability_ids.add(...)` raised `AttributeError: 'list' object has no attribute 'add'`.
    """
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(input_tokens=3),
        usage_limits=UsageLimits(request_limit=7),
        run_id='run-123',
        conversation_id='conv-123',
        discovered_tool_names={'searched_tool'},
        loaded_capability_ids={'deferred_capability'},
        trace_include_content=True,
        instrumentation_version=4,
    )

    wire = await _serialized_run_context_across_the_wire(ctx)
    # What the activity actually receives: sets as lists and models as dicts.
    assert wire['discovered_tool_names'] == ['searched_tool']
    assert isinstance(wire['usage'], dict)
    assert 'prompt' not in wire

    reconstructed = TemporalRunContext.deserialize_run_context(wire, deps=None)
    assert reconstructed.discovered_tool_names == {'searched_tool'}
    assert reconstructed.loaded_capability_ids == {'deferred_capability'}
    # Mutating the loaded-capability set is what the `load_capability` tool body does in-step.
    reconstructed.loaded_capability_ids.add('loaded_in_activity')
    assert reconstructed.loaded_capability_ids == {'deferred_capability', 'loaded_in_activity'}
    # `tool_manager` is `None` inside an activity, so this is the documented fallback path.
    assert reconstructed.tool_manager is None
    assert reconstructed.available_tool_names == {'searched_tool'}
    assert reconstructed.usage == ctx.usage
    assert reconstructed.usage_limits == ctx.usage_limits
    assert reconstructed.conversation_id == 'conv-123'
    assert reconstructed.trace_include_content is True
    assert reconstructed.instrumentation_version == 4


async def test_temporal_run_context_rebuilds_validation_context_from_the_worker_agent():
    """`validation_context` isn't serialized, but an activity's context rebuilds it from the agent's setting."""
    agent = Agent(TestModel(), name='validation_context_agent', validation_context=lambda ctx: {'run': ctx.run_id})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    reconstructed = deserialize_run_context(
        TemporalRunContext, await _serialized_run_context_across_the_wire(ctx), deps=None, agent=agent
    )

    assert reconstructed.validation_context == {'run': 'run-123'}


async def test_temporal_run_context_omitted_field_raises_instead_of_defaulting():
    """An omitted field raises rather than reading as the `RunContext` dataclass default.

    Fields with plain defaults live on the class, so `super().__getattribute__` used to find them:
    reads of `model_settings` and `validation_context` returned `None` inside an activity,
    indistinguishable from a run that really had none.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    reconstructed = deserialize_run_context(
        TemporalRunContext, await _serialized_run_context_across_the_wire(ctx), deps=None, agent=None
    )

    with pytest.raises(UserError) as exc_info:
        _ = reconstructed.model_settings
    assert str(exc_info.value) == snapshot(
        "'model_settings' is not available on 'TemporalRunContext' inside a Temporal activity. To make the attribute available, create a `TemporalRunContext` subclass with a custom `serialize_run_context` class method that returns a dictionary that includes the attribute and pass it as the `run_context_type` argument to `TemporalDurability`."
    )
    for name in ('prompt', 'messages', 'validation_context', 'model', 'capabilities'):
        with pytest.raises(UserError, match=f'{name!r} is not available'):
            getattr(reconstructed, name)

    # The framework re-attaches these, so they read as `None` rather than raising: `agent` and
    # `root_capability` come from the worker's agent instance, `tool_manager` is documented as
    # unavailable and keeps `available_tool_names` working.
    assert reconstructed.agent is None
    assert reconstructed.root_capability is None
    assert reconstructed.tool_manager is None
    assert reconstructed.available_tool_names == set()
    # An attribute that isn't a `RunContext` field at all keeps raising plain `AttributeError`.
    with pytest.raises(AttributeError, match='has no attribute'):
        getattr(reconstructed, 'not_a_field')


async def test_temporal_run_context_resolves_tracer_from_worker_agent():
    """`tracer` is resolved from the worker's agent rather than raising, so tools can open spans unconditionally.

    The live tracer can't cross the activity boundary, so the activity resolves it the way model units resolve their
    instrumentation: an `Instrumentation` capability on the agent wins over `instrument=`, and an uninstrumented
    agent gets the no-op tracer an uninstrumented run uses.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    serialized = await _serialized_run_context_across_the_wire(ctx)
    assert 'tracer' not in serialized

    for agent in (None, Agent(TestModel())):
        reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=agent)
        assert isinstance(reconstructed.tracer, NoOpTracer)

    settings = InstrumentationSettings()
    agent = Agent(TestModel())
    agent.instrument = settings
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=agent)
    assert reconstructed.tracer is settings.tracer

    capability_settings = InstrumentationSettings()
    agent = Agent(TestModel(), capabilities=[Instrumentation(settings=capability_settings)])
    agent.instrument = settings
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=agent)
    assert reconstructed.tracer is capability_settings.tracer

    # A subclass that restores a tracer of its own keeps it.
    own_tracer = NoOpTracer()

    class TracerRestoringRunContext(TemporalRunContext[Any]):
        @classmethod
        def deserialize_run_context(cls, ctx: dict[str, Any], deps: Any) -> TemporalRunContext[Any]:
            return cls(**ctx, deps=deps, tracer=own_tracer)

    reconstructed = deserialize_run_context(TracerRestoringRunContext, serialized, deps=None, agent=agent)
    assert reconstructed.tracer is own_tracer


async def test_is_tool_available_answers_for_a_capability_owned_tool_inside_an_activity():
    """The definition form must answer, not raise, for a tool a capability contributed.

    `is_tool_available` consults `active_capability_ids` for any tool carrying a
    `capability_id`, and the `capabilities` registry deliberately doesn't cross the boundary. The
    docs send toolset authors to the definition form precisely because it works inside `get_tools`,
    which under Temporal runs in an activity — so the ids travel as a snapshot.
    """
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        run_id='run-123',
        capabilities={'guarded': Capability[Any](id='guarded', description='Guarded.', defer_loading=True)},
        loaded_capability_ids={'guarded'},
        discovered_tool_names={'secret_op'},
    )
    reconstructed = deserialize_run_context(
        TemporalRunContext, await _serialized_run_context_across_the_wire(ctx), deps=None, agent=None
    )

    assert reconstructed.active_capability_ids == {'guarded'}
    loaded = ToolDefinition(name='secret_op', defer_loading=True, capability_id='guarded')
    assert reconstructed.is_tool_available(loaded) is True

    unloaded = ToolDefinition(name='other_op', defer_loading=True, capability_id='not_loaded')
    assert reconstructed.is_tool_available(unloaded) is False


async def test_loaded_capability_tool_without_a_reveal_marker_answers_inside_an_activity():
    """The on-demand set travels too, so a stripped reveal marker doesn't flip the answer.

    A deferred capability's load is itself the reveal for its own tools, and telling that apart
    from a capability since reconfigured always-on needs the *configured* set, which lives in the
    `capabilities` registry and cannot cross the boundary. Without the snapshot this degrades to
    the discovery check and answers `False` inside an activity while the workflow says `True` --
    for a tool no search can ever surface, so nothing could restore the marker.
    """
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        run_id='run-123',
        capabilities={'guarded': Capability[Any](id='guarded', description='Guarded.', defer_loading=True)},
        loaded_capability_ids={'guarded'},
        # No `discovered_tool_names`: the reveal marker is gone, as a history processor can leave it.
    )
    tool_def = ToolDefinition(name='secret_op', defer_loading=True, capability_id='guarded')
    assert ctx.is_tool_available(tool_def) is True

    reconstructed = deserialize_run_context(
        TemporalRunContext, await _serialized_run_context_across_the_wire(ctx), deps=None, agent=None
    )
    assert reconstructed.is_tool_available(tool_def) is True

    # The registry itself still doesn't cross — only the ids it resolves to.
    with pytest.raises(UserError, match="'capabilities' is not available"):
        _ = reconstructed.capabilities


async def test_image_generation_prepare_function_reads_the_model_inside_an_activity():
    """`ImageGeneration`'s per-request notice reads `ctx.model`, which is guarded inside an activity.

    A `DynamicCapability` re-resolves the capability's toolset activity-side, so its prepare
    function runs against a rehydrated context that deliberately left the live model behind. The
    native-vs-direct routing the notice describes was already decided in the workflow process, so
    the read has to degrade to "say nothing" rather than raise out of `get_tools`, while the tool
    still carries the `unless_native` stamp that lets a native-capable model drop it.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    reconstructed = deserialize_run_context(
        TemporalRunContext, await _serialized_run_context_across_the_wire(ctx), deps=None, agent=None
    )
    with pytest.raises(UserError, match="'model' is not available"):
        _ = reconstructed.model

    capability = ImageGeneration(
        native=ImageGenerationTool(),
        local=ImageGenerator(TestImageGenerationModel()),
        dimensions=(1280, 720),
    )
    toolset = capability.get_toolset()
    assert isinstance(toolset, PreparedToolset)

    tool_def = ToolDefinition(name='generate_image')
    prepared = toolset.prepare_func(reconstructed, [tool_def])
    assert inspect.isawaitable(prepared)
    assert await prepared == [replace(tool_def, unless_native=ImageGenerationTool.kind)]


@pytest.mark.parametrize(
    ('default', 'selection', 'capability', 'notice'),
    [
        pytest.param(
            'no_native',
            'native',
            ImageGeneration(fallback_image_model=TestImageGenerationModel(), quality='high'),
            None,
            id='selected-native-applies-quality',
        ),
        pytest.param(
            'no_native',
            'native',
            ImageGeneration(fallback_image_model=TestImageGenerationModel(), dimensions=(1280, 720)),
            r"supersedes the direct generator on 'native'",
            id='selected-native-drops-dimensions',
        ),
        *(
            pytest.param(
                default,
                selection,
                capability,
                None,
                id=f'{default}-default-{selection or "unselected"}-{setting}',
            )
            for default, selection in (('no_native', 'fallback'), ('fallback', 'fallback'), ('fallback', None))
            for setting, capability in (
                ('quality', ImageGeneration(fallback_image_model=TestImageGenerationModel(), quality='high')),
                (
                    'dimensions',
                    ImageGeneration(fallback_image_model=TestImageGenerationModel(), dimensions=(1280, 720)),
                ),
            )
        ),
    ],
)
async def test_image_generation_prepare_function_reads_the_model_temporal_selected(
    default: Literal['no_native', 'fallback'],
    selection: Literal['native', 'fallback'] | None,
    capability: ImageGeneration[None],
    notice: str | None,
):
    """`ImageGeneration`'s per-request notice reads the model `using_model()` selected, not the default.

    `TemporalModel` prepares a request against its current model's profile, and `wrapped` is only
    the default, so the notice reads the `TemporalModel`'s own profile to match that routing. A
    current `FallbackModel` has no profile, and nothing public says which model is current or which
    of its members runs -- a registered selection can share the default's `model_id` -- so the notice
    says nothing rather than reading `wrapped` in its place, whether that `FallbackModel` was
    selected or is the default. `using_model()` is reachable from public code only inside a
    `TemporalAgent` workflow, so this drives the prepare function directly rather than a VCR run.
    """
    no_native = TestModel(model_name='no_native', profile=ModelProfile(supported_native_tools=frozenset()))
    native = TestModel(
        model_name='native', profile=ModelProfile(supported_native_tools=frozenset({ImageGenerationTool}))
    )
    temporal_model = TemporalModel(
        no_native if default == 'no_native' else FallbackModel(no_native),
        activity_name_prefix='image_generation_selected_model',
        activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=60)),
        deps_type=type(None),
        models={'native': native, 'fallback': FallbackModel(native)},
    )
    ctx = RunContext(deps=None, model=temporal_model, usage=RunUsage(), run_id='run-123')
    tool_def = ToolDefinition(name='generate_image')
    toolset = capability.get_toolset()
    assert isinstance(toolset, PreparedToolset)

    with temporal_model.using_model(selection):
        if notice is None:
            # `filterwarnings = ['error']` turns an unexpected notice into the failure.
            prepared = toolset.prepare_func(ctx, [tool_def])
        else:
            with pytest.warns(UserWarning, match=notice):
                prepared = toolset.prepare_func(ctx, [tool_def])
    assert inspect.isawaitable(prepared)
    assert await prepared == [replace(tool_def, unless_native=ImageGenerationTool.kind)]


def _image_generation_tools_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    native = [tool.kind for tool in info.model_request_parameters.native_tools]
    function = [tool.name for tool in info.function_tools]
    return ModelResponse(parts=[TextPart(f'native={native} function={function}')])


fallback_image_generation_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        FallbackModel(
            FunctionModel(
                _image_generation_tools_fn,
                model_name='no_native',
                profile=ModelProfile(supported_native_tools=frozenset()),
            ),
            FunctionModel(
                _image_generation_tools_fn,
                model_name='native',
                profile=ModelProfile(supported_native_tools=frozenset({ImageGenerationTool})),
            ),
        ),
        name='fallback_image_generation_agent',
        capabilities=[
            ImageGeneration(fallback_image_model=TestImageGenerationModel(), quality='high', id='fallback_images')
        ],
    ),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class FallbackImageGenerationWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await fallback_image_generation_temporal_agent.run('Generate an image')).output


async def test_image_generation_notice_says_nothing_for_a_temporal_agent_fallback_model(client: Client):
    """Under `TemporalAgent`, the notice meets a `TemporalModel` over a `FallbackModel` and says nothing.

    In workflow code the run context carries the `TemporalModel`, whose profile is its current
    model's, and a current `FallbackModel` has none. Nothing public says which model `using_model()`
    made current, so the notice says nothing rather than read the members of a `FallbackModel` that
    may not be the one running, even though `no_native` drops `quality`. Under
    `filterwarnings = ['error']` a crash reading that profile, or a warning naming a member, fails
    the workflow task, which Temporal retries until the `execution_timeout` fails the test. The
    output pins that `no_native` answered with the direct generator and without the native tool.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackImageGenerationWorkflow],
        plugins=[AgentPlugin(fallback_image_generation_temporal_agent)],
    ):
        output = await client.execute_workflow(
            FallbackImageGenerationWorkflow.run,
            id=FallbackImageGenerationWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == snapshot("native=[] function=['generate_image']")


class LegacyFieldsRunContext(TemporalRunContext[Any]):
    """A user subclass with its own field set."""

    @classmethod
    def serialize_run_context(cls, ctx: RunContext[Any]) -> dict[str, Any]:
        return {
            'run_id': ctx.run_id,
            'usage': ctx.usage,
            'usage_limits': ctx.usage_limits,
            'discovered_tool_names': ctx.discovered_tool_names,
            # `FunctionToolset.get_tools` reads these, so a dynamic toolset needs them inside an activity.
            'retries': ctx.retries,
            'max_retries': ctx.max_retries,
            'custom': 'from-subclass',
        }


_LOOKUP_KIND = ToolKind('test_temporal_run_context', 'lookup')


def _lookup(query: str) -> str:
    # Only listed, never called.
    return query  # pragma: no cover


async def test_temporal_run_context_carries_tool_names_by_kind():
    """`tool_name_for_kind` answers inside an activity from the snapshot taken at dispatch.

    The tool manager can't cross the activity boundary, so without the snapshot a tool result built
    in the activity couldn't name another tool by kind; the name carries the prefix it was offered under.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    toolset = PrefixedToolset(FunctionToolset([Tool(_lookup, tool_kind=_LOOKUP_KIND)]), prefix='ws')
    ctx.tool_manager = await ToolManager(toolset=toolset).for_run_step(ctx)
    params = CallToolParams(
        name='tool',
        tool_args={},
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        tool_def=None,
    )
    payloads = await pydantic_data_converter.encode([params])
    (decoded,) = await pydantic_data_converter.decode(payloads, [CallToolParams])
    reconstructed = TemporalRunContext.deserialize_run_context(decoded.serialized_run_context, deps=None)

    assert reconstructed.tool_name_for_kind(_LOOKUP_KIND) == 'ws__lookup'
    assert reconstructed.tool_name_for_kind('test_temporal_run_context.missing') is None


async def test_temporal_run_context_subclass_with_its_own_field_set():
    """A subclass that overrides `serialize_run_context` keeps working, errors and all.

    Carrying more fields by default must not require subclasses to be updated: the fields the
    subclass includes (including its own extra ones) are available, and the ones it leaves out
    (here `prompt`, `conversation_id` and `instrumentation_version`) raise the error that points at
    `serialize_run_context`. `trace_include_content` is the exception: when it isn't carried it defaults
    to `False`, so the activity records no content rather than raising.
    """
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(input_tokens=3),
        prompt='hello',
        run_id='run-123',
        conversation_id='conv-123',
        discovered_tool_names={'searched_tool'},
    )
    params = CallToolParams(
        name='tool',
        tool_args={},
        serialized_run_context=LegacyFieldsRunContext.serialize_run_context(ctx),
        tool_def=None,
    )
    payloads = await pydantic_data_converter.encode([params])
    (decoded,) = await pydantic_data_converter.decode(payloads, [CallToolParams])
    reconstructed = LegacyFieldsRunContext.deserialize_run_context(decoded.serialized_run_context, deps=None)

    assert reconstructed.run_id == 'run-123'
    assert reconstructed.usage == ctx.usage
    assert reconstructed.discovered_tool_names == {'searched_tool'}
    assert reconstructed.available_tool_names == {'searched_tool'}
    # Nor a kind snapshot, so the base method answers, and without a tool manager it has nothing to name.
    assert reconstructed.tool_name_for_kind(_LOOKUP_KIND) is None
    # No capability snapshot in this subclass's field set, so the property falls back to the base
    # one, which reads the registry — and that is guarded, so it raises rather than quietly
    # reporting no capabilities are active.
    with pytest.raises(UserError, match="'capabilities' is not available"):
        _ = reconstructed.active_capability_ids
    # Same for the on-demand set that `is_tool_available` consults: an older subclass doesn't carry
    # it either, so the base property reads the guarded registry and raises rather than reporting an
    # empty set, which would silently answer "no capability is deferred" for every tool.
    with pytest.raises(UserError, match="'capabilities' is not available"):
        _ = reconstructed._deferred_capability_ids  # pyright: ignore[reportPrivateUsage]
    assert reconstructed.__dict__['custom'] == 'from-subclass'
    assert reconstructed.trace_include_content is False
    for name in ('prompt', 'conversation_id', 'instrumentation_version'):
        with pytest.raises(UserError, match=f'{name!r} is not available on {LegacyFieldsRunContext.__name__!r}'):
            getattr(reconstructed, name)
    # `dataclasses.replace` rebuilds from the fields the payload carried, plus the ones it is given. The dispatch
    # snapshots join them only when carried, so this subclass's copies keep their own field set.
    copied = replace(reconstructed, tool_name='tool', retry=0, max_retries=1)
    assert sorted(field.name for field in fields(copied)) == snapshot(
        [
            '_anchored_evidence',
            '_answered_by',
            '_code_unloaded_cache',
            '_compaction_requests',
            '_dispatched_capability',
            '_dispatched_tool_name',
            '_durable_operations',
            '_enclosing_runs',
            '_permission_layers',
            '_run_capabilities_by_id',
            '_run_error',
            '_run_held_toolsets',
            '_run_span',
            '_tool_call',
            '_tool_call_span',
            '_tool_name_path',
            '_tool_refusal',
            'agent',
            'deadline',
            'deps',
            'discovered_tool_names',
            'max_retries',
            'pending_messages',
            'realtime_session',
            'retries',
            'retry',
            'root_capability',
            'run_id',
            'tool_manager',
            'tool_name',
            'trace_include_content',
            'usage',
            'usage_limits',
            'user_id',
            'workspace',
        ]
    )


def test_replace_keeps_dispatch_snapshots():
    """`dataclasses.replace` on a reconstructed context keeps the snapshots serialized at dispatch.

    Core copies the context with `replace` inside activities, for a tool's `prepare`, a name-changing wrapper's
    `call_tool` and the `enqueue()` guard. The snapshots are not `RunContext` fields, so they survive only because
    the reconstructed context adds them to the field set `replace` rebuilds from. The real-run tests read
    `available_tool_names` and `active_capability_ids`; this one also covers the on-demand set behind
    `is_tool_available`, which none of them reach.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), discovered_tool_names={'searched_tool'})
    reconstructed = TemporalRunContext.deserialize_run_context(TemporalRunContext.serialize_run_context(ctx), deps=None)

    copied = replace(reconstructed, tool_name='tool')

    deferred = ToolDefinition(name='deferred', defer_loading=True, capability_id='deferred')
    assert (
        copied.available_tool_names,
        copied.active_capability_ids,
        copied.is_tool_available(deferred),
    ) == snapshot(({'searched_tool'}, set(), False))


_custom_context_reads: list[tuple[str, str, str, list[str]]] = []


def _record_custom_context_read(site: str, ctx: RunContext[None]) -> None:
    _custom_context_reads.append(
        (activity.info().activity_type.rsplit('__', 1)[-1], site, type(ctx).__name__, sorted(ctx.available_tool_names))
    )


_custom_context_agent = Agent(
    FunctionModel(call_probe_once),
    name='custom_context_dynamic',
    deps_type=type(None),
    toolsets=[DynamicToolset[None](snapshot_probe_toolset(_record_custom_context_read), id='dynamic').prefixed('demo')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, run_context_type=LegacyFieldsRunContext)],
)


@workflow.defn
class CustomContextDynamicToolsetWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _custom_context_agent.run('Probe.')).output


async def test_custom_run_context_type_runs_a_dynamic_toolset(client: Client):
    """A `run_context_type` that leaves out `tool_name` and `retry` still runs a dynamic toolset.

    Every context copy made inside an activity sets fields this subclass's payload doesn't carry, which
    `dataclasses.replace` accepts and a field-preserving copy would reject.
    """
    _custom_context_reads.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CustomContextDynamicToolsetWorkflow],
        plugins=[AgentPlugin(_custom_context_agent)],
    ):
        output = await client.execute_workflow(
            CustomContextDynamicToolsetWorkflow.run,
            id=CustomContextDynamicToolsetWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert (output, _custom_context_reads) == snapshot(
        (
            'Done.',
            [
                ('get_tools', 'factory', 'LegacyFieldsRunContext', []),
                ('get_tools', 'prepare', 'LegacyFieldsRunContext', []),
                ('get_tools', 'instructions', 'LegacyFieldsRunContext', []),
                ('validate_args', 'factory', 'LegacyFieldsRunContext', []),
                ('validate_args', 'prepare', 'LegacyFieldsRunContext', []),
                ('validate_args', 'validator', 'LegacyFieldsRunContext', []),
                ('call_tool', 'factory', 'LegacyFieldsRunContext', []),
                ('call_tool', 'prepare', 'LegacyFieldsRunContext', []),
                ('call_tool', 'body', 'LegacyFieldsRunContext', []),
                ('get_tools', 'factory', 'LegacyFieldsRunContext', []),
                ('get_tools', 'prepare', 'LegacyFieldsRunContext', []),
                ('get_tools', 'instructions', 'LegacyFieldsRunContext', []),
            ],
        )
    )


def _run_context_fields_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('report_run_context', {})])
    else:
        return ModelResponse(parts=[TextPart('done')])


_run_context_fields_agent = Agent(
    FunctionModel(_run_context_fields_model),
    name='run_context_fields_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_run_context_fields_agent.tool
def report_run_context(ctx: RunContext) -> dict[str, Any]:
    """Report what a tool running inside an activity sees on its run context."""
    try:
        prompt = repr(ctx.prompt)
    except UserError as e:
        prompt = str(e)
    try:
        messages = repr(ctx.messages)
    except UserError as e:
        messages = str(e)
    return {
        'prompt': prompt,
        'conversation_id': ctx.conversation_id,
        'discovered_tool_names_type': type(ctx.discovered_tool_names).__name__,
        'available_tool_names': sorted(ctx.available_tool_names),
        'instrumentation_version': ctx.instrumentation_version,
        'messages': messages,
    }


@workflow.defn
class RunContextFieldsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> dict[str, Any]:
        result = await _run_context_fields_agent.run(prompt)
        report = next(
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
        return {'report': report, 'conversation_id': result.conversation_id}


async def test_run_context_fields_in_temporal_activity(client: Client):
    """A tool inside an activity correlates to the conversation and lists tools.

    `conversation_id` is carried, and `available_tool_names` works because
    `discovered_tool_names` is rehydrated as a set. `prompt` and `messages` are not carried, so
    reading either raises the actionable error.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunContextFieldsWorkflow],
        plugins=[AgentPlugin(_run_context_fields_agent)],
    ):
        output = await client.execute_workflow(
            RunContextFieldsWorkflow.run,
            args=['What did I ask?'],
            id=RunContextFieldsWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    # The tool saw the run's real conversation id, not a `None` default.
    assert output['report']['conversation_id'] == output['conversation_id']
    # `available_tool_names` is the `discovered_tool_names` fallback here (no tool search in this
    # run, so empty), but it returns rather than raising `TypeError` on a `set | list`.
    assert output['report'] == snapshot(
        {
            'prompt': "'prompt' is not available on 'TemporalRunContext' inside a Temporal activity. To make the attribute available, create a `TemporalRunContext` subclass with a custom `serialize_run_context` class method that returns a dictionary that includes the attribute and pass it as the `run_context_type` argument to `TemporalDurability`.",
            'conversation_id': IsStr(),
            'discovered_tool_names_type': 'set',
            'available_tool_names': ['report_run_context'],
            'instrumentation_version': 5,
            'messages': "'messages' is not available on 'TemporalRunContext' inside a Temporal activity. To make the attribute available, create a `TemporalRunContext` subclass with a custom `serialize_run_context` class method that returns a dictionary that includes the attribute and pass it as the `run_context_type` argument to `TemporalDurability`.",
        }
    )


# ============================================================================
# ctx.agent in Temporal activities
# ============================================================================


def _ctx_agent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('get_agent_name', {})])
    else:
        return ModelResponse(parts=[TextPart('done')])


_ctx_agent_test_agent = Agent(
    FunctionModel(_ctx_agent_model),
    name='ctx_agent_test',
)


@_ctx_agent_test_agent.tool
def get_agent_name(ctx: RunContext) -> str:
    return (ctx.agent.name or 'unnamed') if ctx.agent else 'unknown'


_ctx_agent_temporal_agent = TemporalAgent(_ctx_agent_test_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class CtxAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        result = await _ctx_agent_temporal_agent.run(prompt)
        return result.all_messages()


async def test_ctx_agent_in_temporal_activity(allow_model_requests: None, client: Client):
    """ctx.agent is available inside Temporal activities, giving access to agent properties like name."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CtxAgentWorkflow],
        plugins=[AgentPlugin(_ctx_agent_temporal_agent)],
    ):
        messages = await client.execute_workflow(
            CtxAgentWorkflow.run,
            args=['test'],
            id=CtxAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_agent_name', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:_ctx_agent_model:',
                model_id='function:function:_ctx_agent_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_agent_name',
                        content='ctx_agent_test',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=52, output_tokens=3),
                model_name='function:_ctx_agent_model:',
                model_id='function:function:_ctx_agent_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@workflow.defn
class ParallelGraphWorkflow:
    """Workflow that executes a graph with parallel task execution."""

    @workflow.run
    async def run(self, input_value: int) -> list[int]:
        """Run the parallel graph workflow.

        Args:
            input_value: The input number to process

        Returns:
            List of results from parallel execution
        """
        result = await parallel_test_graph.run(
            state=GraphState(),
            inputs=input_value,
        )
        return result


async def test_beta_graph_parallel_execution_in_workflow(client: Client):
    """Test that beta graph API with parallel execution works in Temporal workflows.

    This test verifies the fix for the bug where parallel task execution in graphs
    wasn't working properly with Temporal workflows due to GraphTask/GraphTaskRequest
    serialization issues.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ParallelGraphWorkflow],
    ):
        output = await client.execute_workflow(
            ParallelGraphWorkflow.run,
            args=[10],
            id=ParallelGraphWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        # Results can be in any order due to parallel execution
        # 10 * 2 = 20, 10 * 3 = 30, 10 * 4 = 40
        assert sorted(output) == [20, 30, 40]


@workflow.defn
class WorkflowWithAgents(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [simple_temporal_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt)
        return result.output


@workflow.defn
class WorkflowWithAgentsWithoutPydanticAIWorkflow:
    __pydantic_ai_agents__ = [simple_temporal_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt)
        return result.output


async def test_passing_agents_through_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WorkflowWithAgents],
    ):
        output = await client.execute_workflow(
            WorkflowWithAgents.run,
            args=['What is the capital of Mexico?'],
            id=WorkflowWithAgents.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_passing_agents_through_workflow_without_pydantic_ai_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WorkflowWithAgentsWithoutPydanticAIWorkflow],
    ):
        output = await client.execute_workflow(
            WorkflowWithAgentsWithoutPydanticAIWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=WorkflowWithAgentsWithoutPydanticAIWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('The capital of Mexico is Mexico City.')


def test_temporal_agent_retry_policy_non_retryable_errors():
    """The deprecated wrapper normalizes its base activity retry policy with `with_non_retryable_errors`."""
    temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(TestModel(), name='retry_policy_probe_agent'),
    )

    retry_policy = temporal_agent.activity_config.get('retry_policy')
    assert retry_policy is not None
    assert retry_policy.non_retryable_error_types == [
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


def test_temporal_agent_custom_retry_policy_keeps_non_retryable_errors():
    """A caller-supplied `retry_policy` in a merged config must not drop the non-retryable errors.

    `TemporalAgent`'s `model_activity_config` (and per-toolset configs) merge over the normalized
    base config, and a `retry_policy` in the override replaces the base policy wholesale — without
    re-normalization an oversized payload would retry the whole (paid) model request forever.
    """
    toolset = FunctionToolset[None](id='merge_probe_toolset')

    async def my_tool() -> str:
        return 'ok'  # pragma: no cover

    toolset.add_function(my_tool)

    temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(TestModel(), name='retry_policy_merge_probe_agent', deps_type=type(None), toolsets=[toolset]),
        model_activity_config=ActivityConfig(retry_policy=RetryPolicy(non_retryable_error_types=['ModelError'])),
        toolset_activity_config={
            'merge_probe_toolset': ActivityConfig(retry_policy=RetryPolicy(non_retryable_error_types=['ToolError'])),
        },
    )

    model_retry = temporal_agent._temporal_model.activity_config.get('retry_policy')  # pyright: ignore[reportPrivateUsage]
    assert model_retry is not None
    assert model_retry.non_retryable_error_types == [
        'ModelError',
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


_durability_handler_events: list[tuple[AgentStreamEvent, bool]] = []


async def _durability_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _durability_handler_events.append((event, activity.in_activity()))


async def _durability_handler_tool() -> str:
    return 'handled'


_handler_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_handler=_durability_handler,
)

_handler_durable_agent = Agent(
    TestModel(),
    name='durability_handler_agent',
    tools=[_durability_handler_tool],
    capabilities=[_handler_durability],
)


@workflow.defn
class HandlerDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _handler_durable_agent.run(prompt)
        return result.output


_rejection_durable_agent = Agent(
    FunctionModel(stream_function=announce_then_answer),
    name='durability_rejection_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_durability_handler)],
)
_rejection_durable_agent.output_validator(reject_announcements)

_yielded_rejections: list[ModelResponseRejectedEvent] = []
"""The rejections `_rejection_durable_agent` yields workflow-side, visible to a test only in an unsandboxed worker."""


@_rejection_durable_agent.on_event(ModelResponseRejectedEvent)
async def _record_yielded_rejection(ctx: RunContext[None], event: ModelResponseRejectedEvent) -> None:
    _yielded_rejections.append(event)


_hooked_rejection_durable_agent = Agent(
    FunctionModel(stream_function=announce_then_answer),
    name='durability_hooked_rejection_agent',
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_durability_handler),
        RejectAnnouncements(),
    ],
)


@workflow.defn
class RejectionDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _rejection_durable_agent.run(prompt)
        return result.output


@workflow.defn
class HookedRejectionDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _hooked_rejection_durable_agent.run(prompt)
        return result.output


_ENQUEUE_GUARD_ERROR = (
    '`ctx.enqueue()` is not supported inside a durable activity: the durable runtime replays '
    "the activity's recorded result without re-running your code, so the enqueued messages "
    'would be dropped. Enqueue messages from workflow-level code instead.'
)
_enqueue_handler_boundaries: set[str] = set()
_enqueue_cancellation_rejected = False


async def _enqueue_guard_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        with pytest.raises(UserError, match='enqueued messages would be dropped'):
            ctx.enqueue('later')
        with pytest.raises(UserError, match=r'`ctx\.dequeue\(\)` is not supported inside a durable activity'):
            ctx.dequeue('some-enqueue-id')
        with pytest.raises(
            UserError, match=r'`ctx\.set_enqueue_priority\(\)` is not supported inside a durable activity'
        ):
            ctx.set_enqueue_priority('some-enqueue-id', 'asap')
        boundary = 'model' if isinstance(event, (PartStartEvent, PartDeltaEvent)) else 'agent'
        _enqueue_handler_boundaries.add(boundary)


_enqueue_guard_tool_queue: list[str] = []
_enqueue_guard_model_queue: list[str] = []


async def _enqueue_guard_tool(ctx: RunContext[Deps]) -> str:
    while _enqueue_guard_tool_queue:
        ctx.enqueue(_enqueue_guard_tool_queue.pop())
    return 'done'


def _enqueue_guard_model_request(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
    ctx = get_current_run_context()
    assert ctx is not None
    while _enqueue_guard_model_queue:
        ctx.enqueue(_enqueue_guard_model_queue.pop())
    return ModelResponse(parts=[TextPart('done')])


class _EnqueueOnCancelModel(ScriptedContinuationModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        global _enqueue_cancellation_rejected
        ctx = get_current_run_context()
        assert ctx is not None
        with pytest.raises(UserError, match='enqueued messages would be dropped'):
            ctx.enqueue('later')
        _enqueue_cancellation_rejected = True


_enqueue_handler_agent = Agent(
    TestModel(),
    name='temporal_handler_enqueue',
    tools=[_durability_handler_tool],
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_enqueue_guard_handler)
    ],
)
_enqueue_tool_agent = Agent(
    TestModel(),
    deps_type=Deps,
    name='temporal_tool_enqueue',
    tools=[_enqueue_guard_tool],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_enqueue_model_agent = Agent(
    FunctionModel(_enqueue_guard_model_request),
    name='temporal_model_enqueue',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_enqueue_cancel_model = _EnqueueOnCancelModel()
_enqueue_cancel_agent = Agent(
    _enqueue_cancel_model,
    name='temporal_cancel_enqueue',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class EnqueueGuardHandlerWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _enqueue_handler_agent.run('run')).output


@workflow.defn
class EnqueueGuardToolWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        result = await _enqueue_tool_agent.run('run', deps=Deps(country='test'))
        return _user_prompts(result.all_messages())


def _user_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


@workflow.defn
class EnqueueGuardModelWorkflow:
    @workflow.run
    async def run(self) -> None:
        await _enqueue_model_agent.run('run')


@workflow.defn
class EnqueueGuardCancellationWorkflow:
    @workflow.run
    async def run(self) -> None:
        await _enqueue_cancel_agent.run('run', usage_limits=UsageLimits(total_tokens_limit=50))


async def test_temporal_durability_event_stream_handler(client: Client) -> None:
    _durability_handler_events.clear()
    bound = TemporalDurability.from_agent(_handler_durable_agent)
    assert bound is not None
    activity_names = [
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in bound.temporal_activities
    ]
    assert 'agent__durability_handler_agent__event_stream_handler' in activity_names

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[HandlerDurableAgentWorkflow],
        plugins=[AgentPlugin(_handler_durable_agent)],
    ):
        await client.execute_workflow(
            HandlerDurableAgentWorkflow.run,
            args=['Hello'],
            id=HandlerDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    events = [event for event, _ in _durability_handler_events]
    assert events
    assert all(in_activity for _, in_activity in _durability_handler_events)
    assert sum(isinstance(event, FunctionToolCallEvent) for event in events) == 1
    assert sum(isinstance(event, FunctionToolResultEvent) for event in events) == 1
    assert any(isinstance(event, PartStartEvent) for event in events)
    assert any(isinstance(event, FinalResultEvent) for event in events)


@pytest.mark.parametrize(
    ('workflow_class', 'agent'),
    [
        (RejectionDurableAgentWorkflow, _rejection_durable_agent),
        (HookedRejectionDurableAgentWorkflow, _hooked_rejection_durable_agent),
    ],
    ids=['output validator', 'after_model_request'],
)
async def test_temporal_rejected_streamed_response_is_reported_between_the_attempts(
    client: Client,
    workflow_class: type[RejectionDurableAgentWorkflow | HookedRejectionDurableAgentWorkflow],
    agent: Agent[None, str],
) -> None:
    """Under Temporal, the rejected response's events, then `ModelResponseRejectedEvent`, then the retry's events.

    The model stream is handled inside the request activity; the rejection is decided workflow-side and dispatched
    to the handler activity before the next request's activity runs, so the order the design promises holds. An
    `after_model_request` verdict is waited for in the step's stream, so it holds the same order.
    """
    _durability_handler_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[workflow_class],
        plugins=[AgentPlugin(agent)],
    ):
        output = await client.execute_workflow(
            workflow_class.run,
            args=['When does the store open?'],
            id=workflow_class.__name__,
            task_queue=TASK_QUEUE,
        )

    assert output == ANSWER
    assert all(in_activity for _, in_activity in _durability_handler_events)
    assert [event.event_kind for event, _ in _durability_handler_events] == snapshot(
        [
            'model_response_start',
            'part_start',
            'final_result',
            'part_end',
            'model_response_end',
            'model_response_rejected',
            'model_response_start',
            'part_start',
            'final_result',
            'part_end',
            'model_response_end',
        ]
    )
    rejected = next(event for event, _ in _durability_handler_events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected.response.text == ANNOUNCEMENT
    assert isinstance(rejected.reason, RetryFeedbackPart)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_temporal_rejected_event_dispatch_is_gated_by_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker hands `ModelResponseRejectedEvent` to the `event_stream_handler`.

    A history recorded before the patch schedules no handler activity for the rejection, so replaying it under
    this code must not schedule one either. Faking `workflow.patched` off for this patch stands in for the code
    before the upgrade, which never called it. The rejection is yielded workflow-side either way. Unsandboxed, so
    the module-level lists see the workflow-side events.
    """
    _durability_handler_events.clear()
    _yielded_rejections.clear()
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:rejected_event_dispatch' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RejectionDurableAgentWorkflow],
        plugins=[AgentPlugin(_rejection_durable_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            RejectionDurableAgentWorkflow.run,
            args=['When does the store open?'],
            id=f'{RejectionDurableAgentWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == ANSWER
    monkeypatch.undo()

    assert [event.response.text for event in _yielded_rejections] == [ANNOUNCEMENT]
    handled = [event.event_kind for event, _ in _durability_handler_events]
    assert ('model_response_rejected' in handled) is patched
    history = await handle.fetch_history()
    assert scheduled_activity_types(history).count('agent__durability_rejection_agent__event_stream_handler') == int(
        patched
    )

    replay = await Replayer(
        workflows=[RejectionDurableAgentWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


_reattempt_durable_agent = Agent(
    FunctionModel(stream_function=always_announce, model_name='announcing'),
    name='durability_reattempt_agent',
    capabilities=[
        ModelFallback('answering', fallback_on=is_announcement),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_durability_handler,
            models={'answering': FunctionModel(stream_function=answer, model_name='answering')},
        ),
    ],
)


@workflow.defn
class ReattemptDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, list[str]]:
        result = await _reattempt_durable_agent.run(prompt)
        return result.output, [attempt.model_name or '' for attempt in result.response.failed_attempts or []]


async def test_temporal_streamed_response_rejected_for_another_attempt_is_reported_between_the_attempts(
    client: Client,
) -> None:
    """Under Temporal, the rejected attempt's events, then `ModelResponseRejectedEvent`, then the next attempt's.

    Each attempt streams inside its own request activity, and `ModelFallback` judges the response workflow-side once
    the step's stream has read it, so the rejection is dispatched between the two activities.

    Not a VCR test: it pins the activities Temporal schedules; the model is a `FunctionModel`.
    """
    _durability_handler_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ReattemptDurableAgentWorkflow],
        plugins=[AgentPlugin(_reattempt_durable_agent)],
    ):
        handle = await client.start_workflow(
            ReattemptDurableAgentWorkflow.run,
            args=['When does the store open?'],
            id=ReattemptDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == (ANSWER, ['announcing'])
        history = await handle.fetch_history()

    assert all(in_activity for _, in_activity in _durability_handler_events)
    assert [event.event_kind for event, _ in _durability_handler_events] == snapshot(
        [
            'model_response_start',
            'part_start',
            'final_result',
            'part_end',
            'model_response_end',
            'model_response_rejected',
            'model_response_start',
            'part_start',
            'final_result',
            'part_end',
            'model_response_end',
        ]
    )
    rejected = next(event for event, _ in _durability_handler_events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected.response.text == ANNOUNCEMENT
    assert isinstance(rejected.reason, ModelRequestAttempt)
    assert rejected.reason.model_name == 'announcing'
    assert scheduled_activity_types(history) == snapshot(
        [
            'agent__durability_reattempt_agent__model_request_stream',
            'agent__durability_reattempt_agent__event_stream_handler',
            'agent__durability_reattempt_agent__model_request_stream',
        ]
    )


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_temporal_model_fallback_judging_a_streamed_response_is_gated_by_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker falls back from a streamed response `ModelFallback` rejected.

    A history recorded while `ModelFallback` accepted streamed responses as is schedules one model activity, so
    replaying it under this code must accept the response too, with the warning it gave then. Faking
    `workflow.patched` off for this patch stands in for the code before the upgrade, which never called it. Replaying
    that history with the patch forced on schedules the next attempt, which fails replay: the gate is what keeps it
    replayable. Unsandboxed, so the fake reaches the workflow.

    Not a VCR test: it pins the activities Temporal schedules and replays; the model is a `FunctionModel`.
    """
    real_patched = workflow.patched

    def before_the_patch(patch_id: str) -> bool:
        return patch_id != 'pydantic_ai:model_fallback_judges_streamed_responses' and real_patched(patch_id)

    def judging_streamed_responses(patch_id: str) -> bool:
        return patch_id == 'pydantic_ai:model_fallback_judges_streamed_responses' or real_patched(patch_id)

    warns = (
        nullcontext()
        if patched
        else pytest.warns(UserWarning, match='`ModelFallback` response handlers in `fallback_on` are not applied')
    )
    replayer = Replayer(
        workflows=[ReattemptDurableAgentWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )
    with warns:
        if not patched:
            monkeypatch.setattr(workflow, 'patched', before_the_patch)
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[ReattemptDurableAgentWorkflow],
            plugins=[AgentPlugin(_reattempt_durable_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                ReattemptDurableAgentWorkflow.run,
                args=['When does the store open?'],
                id=f'{ReattemptDurableAgentWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )
            output = await handle.result()
        monkeypatch.undo()
        history = await handle.fetch_history()
        assert (await replayer.replay_workflow(history)).replay_failure is None

    requests = scheduled_activity_types(history).count('agent__durability_reattempt_agent__model_request_stream')
    if patched:
        assert output == (ANSWER, ['announcing'])
        assert requests == 2
    else:
        assert output == (ANNOUNCEMENT, [])
        assert requests == 1
        monkeypatch.setattr(workflow, 'patched', judging_streamed_responses)
        replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
        assert isinstance(replay.replay_failure, NondeterminismError)


async def test_temporal_event_stream_handler_rejects_enqueue(client: Client) -> None:
    _enqueue_handler_boundaries.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueGuardHandlerWorkflow],
        plugins=[AgentPlugin(_enqueue_handler_agent)],
    ):
        await client.execute_workflow(
            EnqueueGuardHandlerWorkflow.run,
            id=EnqueueGuardHandlerWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert _enqueue_handler_boundaries == {'model', 'agent'}


_snapshot_handler_reads: set[tuple[str, tuple[str, ...], int]] = set()


async def _snapshot_reading_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        boundary = 'model' if isinstance(event, (PartStartEvent, PartDeltaEvent)) else 'agent'
        _snapshot_handler_reads.add((boundary, tuple(sorted(ctx.available_tool_names)), len(ctx.active_capability_ids)))


_snapshot_handler_agent = Agent(
    TestModel(),
    name='temporal_handler_snapshots',
    tools=[_durability_handler_tool],
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_snapshot_reading_handler)
    ],
)


@workflow.defn
class SnapshotReadingHandlerWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _snapshot_handler_agent.run('run')).output


async def test_temporal_event_stream_handler_reads_dispatch_snapshots(client: Client) -> None:
    """An event stream handler inside an activity answers from the snapshots serialized at dispatch.

    The model and event-stream-handler activities hand the handler a copy of the context with `enqueue()` guarded,
    so that copy has to keep `available_tool_names` and `active_capability_ids`.
    """
    _snapshot_handler_reads.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SnapshotReadingHandlerWorkflow],
        plugins=[AgentPlugin(_snapshot_handler_agent)],
    ):
        await client.execute_workflow(
            SnapshotReadingHandlerWorkflow.run,
            id=SnapshotReadingHandlerWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert sorted(_snapshot_handler_reads) == snapshot(
        [('agent', ('_durability_handler_tool',), 3), ('model', ('_durability_handler_tool',), 3)]
    )


def _in_flight_error(ctx: RunContext[None]) -> str:
    with pytest.raises(UserError) as exc_info:
        _ = ctx.in_flight
    return str(exc_info.value)


@dataclass
class _InFlightInWorkflowCode(AbstractCapability[None]):
    """Reads `ctx.in_flight` from `before_run`, which runs in workflow code, and passes what it lists to the model."""

    async def before_run(self, ctx: RunContext[None]) -> None:
        ctx.enqueue(f'live work: {len(ctx.in_flight.live())}')


async def _in_flight_in_activity(ctx: RunContext[None]) -> str:
    """Runs in an activity, so its context holds the enqueue guard."""
    return _in_flight_error(ctx)


_in_flight_agent = Agent(
    TestModel(),
    name='temporal_in_flight',
    deps_type=type(None),
    tools=[_in_flight_in_activity],
    capabilities=[_InFlightInWorkflowCode(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class InFlightGuardWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        result = await _in_flight_agent.run('run')
        return [
            str(part.content)
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, (UserPromptPart, ToolReturnPart)) and part.content != 'run'
        ]


async def test_temporal_allows_in_flight_in_workflow_code_and_rejects_it_in_activities(client: Client) -> None:
    """`ctx.in_flight` works in workflow code, where its tasks run on the workflow loop, and raises in an activity."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[InFlightGuardWorkflow],
        plugins=[AgentPlugin(_in_flight_agent)],
    ):
        errors = await client.execute_workflow(
            InFlightGuardWorkflow.run, id=InFlightGuardWorkflow.__name__, task_queue=TASK_QUEUE
        )

    assert errors == snapshot(
        [
            'live work: 0',
            "`ctx.in_flight` is not supported inside a durable activity: the durable runtime replays the activity's recorded result without re-running your code, so work it started or registered would be lost.",
        ]
    )


async def test_temporal_tool_enqueue_is_carried_to_the_workflow(client: Client) -> None:
    """A message a tool enqueues inside its activity rides the activity's result and reaches the model, as in a plain run."""
    _enqueue_guard_tool_queue[:] = ['later']
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueGuardToolWorkflow],
        plugins=[AgentPlugin(_enqueue_tool_agent)],
    ):
        prompts = await client.execute_workflow(
            EnqueueGuardToolWorkflow.run,
            id=EnqueueGuardToolWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert prompts == ['run', 'later']
    assert not _enqueue_guard_tool_queue

    _enqueue_guard_tool_queue[:] = ['later']
    result = await _enqueue_tool_agent.run('run', deps=Deps(country='test'))
    assert _user_prompts(result.all_messages()) == ['run', 'later']
    assert not _enqueue_guard_tool_queue


@dataclass(kw_only=True)
class TemporalToolProgressEvent(CustomEvent, name='temporal_tool_progress'):
    done: int


_enqueue_and_emit_tool_runs: list[str | None] = []
_enqueue_and_emit_observed: list[tuple[list[str], list[str]]] = []


async def _enqueue_and_emit_tool(ctx: RunContext[None]) -> str:
    _enqueue_and_emit_tool_runs.append(ctx.tool_name)
    ctx.enqueue('Summarize the sync.')
    await ctx.emit(TemporalToolProgressEvent(done=2))
    return 'synced'


_enqueue_and_emit_agent = Agent(
    TestModel(custom_output_text='summarized'),
    name='temporal_tool_enqueue_and_emit',
    deps_type=type(None),
    tools=[_enqueue_and_emit_tool],
    capabilities=[TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class EnqueueAndEmitToolWorkflow:
    @workflow.run
    async def run(self) -> tuple[list[str], list[str]]:
        async with _enqueue_and_emit_agent.run_stream_events('Sync the repo') as stream:
            events = [event async for event in stream]
        final = events[-1]
        assert isinstance(final, AgentRunResultEvent)
        observed = (
            _user_prompts(final.result.all_messages()),
            [
                f'progress:{event.done}:{event.tool_name}'
                if isinstance(event, TemporalToolProgressEvent)
                else type(event).__name__
                for event in events
                if isinstance(event, TemporalToolProgressEvent | FunctionToolCallEvent | FunctionToolResultEvent)
            ],
        )
        # Unsandboxed, so this reaches the test's list on the first run and on the replay alike.
        _enqueue_and_emit_observed.append(observed)
        return observed


async def test_temporal_tool_enqueue_and_emit_are_reapplied_on_replay(client: Client) -> None:
    """What a tool enqueues and emits inside its activity is applied workflow-side, so a replay reproduces it.

    The activity's result carries the message and the event, and the workflow queues and emits them when the
    activity returns, before the tool's result event. Replaying the history doesn't run the tool again but sees the
    same message and event, from the recorded result.
    """
    _enqueue_and_emit_tool_runs.clear()
    _enqueue_and_emit_observed.clear()
    workflow_id = f'{EnqueueAndEmitToolWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueAndEmitToolWorkflow],
        plugins=[AgentPlugin(_enqueue_and_emit_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            EnqueueAndEmitToolWorkflow.run,
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    expected = (
        ['Sync the repo', 'Summarize the sync.'],
        ['FunctionToolCallEvent', 'progress:2:_enqueue_and_emit_tool', 'FunctionToolResultEvent'],
    )
    assert output == expected
    assert _enqueue_and_emit_tool_runs == ['_enqueue_and_emit_tool']

    _enqueue_and_emit_observed.clear()
    replay = await Replayer(
        workflows=[EnqueueAndEmitToolWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _enqueue_and_emit_observed == [expected]
    assert _enqueue_and_emit_tool_runs == ['_enqueue_and_emit_tool']


async def test_temporal_non_streaming_model_request_rejects_enqueue(client: Client) -> None:
    _enqueue_guard_model_queue[:] = ['later']
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueGuardModelWorkflow],
        plugins=[AgentPlugin(_enqueue_model_agent)],
    ):
        with workflow_activity_raises(UserError, _ENQUEUE_GUARD_ERROR):
            await client.execute_workflow(
                EnqueueGuardModelWorkflow.run,
                id=EnqueueGuardModelWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )

    _enqueue_guard_model_queue[:] = ['later']
    assert (await _enqueue_model_agent.run('run')).output == 'done'
    assert not _enqueue_guard_model_queue


async def test_temporal_cancellation_rejects_enqueue(client: Client) -> None:
    global _enqueue_cancellation_rejected
    _enqueue_cancellation_rejected = False
    _enqueue_cancel_model.reset(
        responses=[
            scripted_response(
                texts=['still going'], state='suspended', provider_response_id='cont1', input_tokens=10, output_tokens=5
            ),
            scripted_response(
                texts=['over budget'],
                state='suspended',
                provider_response_id='cont2',
                input_tokens=100,
                output_tokens=50,
            ),
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueGuardCancellationWorkflow],
        plugins=[AgentPlugin(_enqueue_cancel_agent)],
    ):
        with workflow_raises(
            UsageLimitExceeded,
            (
                'Exceeded the total_tokens_limit of 50 (total_tokens=165). Consider raising the limit, or see the docs '
                'on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits'
            ),
        ):
            await client.execute_workflow(
                EnqueueGuardCancellationWorkflow.run,
                id=EnqueueGuardCancellationWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    assert _enqueue_cancellation_rejected


_iter_handler_events: list[tuple[AgentStreamEvent, bool]] = []


async def _iter_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _iter_handler_events.append((event, activity.in_activity()))


_iter_handler_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_handler=_iter_handler,
)

_iter_handler_durable_agent = Agent(
    TestModel(),
    name='durability_iter_handler_agent',
    tools=[_durability_handler_tool],
    capabilities=[_iter_handler_durability],
)


@workflow.defn
class IterHandlerDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        async with _iter_handler_durable_agent.iter(prompt) as agent_run:
            async for _node in agent_run:
                pass
        assert agent_run.result is not None
        return str(agent_run.result.output)


async def test_temporal_durability_iter_in_workflow_event_stream_handler(client: Client) -> None:
    """`agent.iter()` inside a workflow delivers events to the durability capability's handler.

    Only the deprecated `TemporalAgent` wrapper blocks `iter()` inside a workflow; the
    `TemporalDurability` capability allows it, and used to skip the handler entirely because
    `wrap_run_event_stream` was applied by `run()`/`run_stream()` rather than by the node stream
    primitives. Delivery stays inside the model-request activity, matching the `run()` path.
    """
    _iter_handler_events.clear()

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[IterHandlerDurableAgentWorkflow],
        plugins=[AgentPlugin(_iter_handler_durable_agent)],
    ):
        await client.execute_workflow(
            IterHandlerDurableAgentWorkflow.run,
            args=['Hello'],
            id=IterHandlerDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    events = [event for event, _ in _iter_handler_events]
    assert events
    assert all(in_activity for _, in_activity in _iter_handler_events)
    assert sum(isinstance(event, FunctionToolCallEvent) for event in events) == 1
    assert sum(isinstance(event, FunctionToolResultEvent) for event in events) == 1
    assert any(isinstance(event, PartStartEvent) for event in events)
    assert any(isinstance(event, FinalResultEvent) for event in events)


async def test_temporal_durability_event_stream_handler_outside_workflow() -> None:
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    durability = TemporalDurability(event_stream_handler=handler)
    agent = Agent(TestModel(custom_output_text='done'), name='outside_handler', capabilities=[durability])
    await agent.run('Hello')
    assert any(isinstance(event, PartStartEvent) for event in events)


def test_temporal_durability_without_handler_does_not_wrap_event_stream() -> None:
    durability = TemporalDurability()
    assert durability.has_wrap_run_event_stream is False


async def test_stream_activity_payload_decodes_every_recorded_shape() -> None:
    """The stream-activity result union decodes every recorded wire shape unambiguously.

    `TemporalDurability` histories from v2.14 to v2.59 record a `StreamedActivityResult`; newer
    ones, like legacy `TemporalAgent` histories, record the bare `ModelResponse`, or a
    `ResolvedOutputModeResult` when the activity's model answers through others, like a
    `FallbackModel`. Replay of any in-flight workflow decodes the recorded payload through
    `StreamedModelRequestResult`.
    """
    response = {'parts': [{'content': 'streamed', 'part_kind': 'text'}], 'kind': 'response'}
    event = {'index': 0, 'part': {'content': 'streamed', 'part_kind': 'text'}, 'event_kind': 'part_start'}
    payloads = await pydantic_data_converter.encode(
        [{'response': response, 'events': [event]}, response, {'response': response, 'output_mode': 'tool'}]
    )

    hints = [StreamedModelRequestResult, StreamedModelRequestResult, StreamedModelRequestResult]
    events_shape, bare_shape, resolved_shape = await pydantic_data_converter.decode(payloads, hints)  # pyright: ignore[reportArgumentType]

    assert isinstance(events_shape, StreamedActivityResult)
    assert events_shape.response.parts == [TextPart(content='streamed')]
    assert events_shape.events == [PartStartEvent(index=0, part=TextPart(content='streamed'))]
    assert isinstance(bare_shape, ModelResponse)
    assert bare_shape.parts == [TextPart(content='streamed')]
    assert isinstance(resolved_shape, ResolvedOutputModeResult)
    assert resolved_shape.response.parts == [TextPart(content='streamed')]
    assert resolved_shape.output_mode == 'tool'


_buffered_stream_agent = Agent(
    TestModel(custom_output_text='hello world'),
    name='durability_buffered_streams',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class BufferedStreamDurableAgentWorkflow:
    @workflow.run
    async def run(self) -> tuple[list[str], str, list[str], list[str]]:
        async with _buffered_stream_agent.run_stream('Hello') as stream:
            chunks = [chunk async for chunk in stream.stream_text(debounce_by=None)]
            output = await stream.get_output()

        async with _buffered_stream_agent.run_stream_events('Hello') as event_stream:
            events = [event async for event in event_stream]
        model_event_kinds = [
            type(event).__name__ for event in events if isinstance(event, (PartStartEvent, PartDeltaEvent))
        ]
        text_parts = [
            event.part.content
            for event in events
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart)
        ]
        return chunks, output, text_parts, model_event_kinds


async def test_temporal_durability_buffers_caller_streams(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BufferedStreamDurableAgentWorkflow],
        plugins=[AgentPlugin(_buffered_stream_agent)],
    ):
        result = await client.execute_workflow(
            BufferedStreamDurableAgentWorkflow.run,
            id=BufferedStreamDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert result == (['hello world'], 'hello world', ['hello world'], ['PartStartEvent'])


_workflow_cancel_agent = Agent(
    TestModel(custom_output_text='finished'),
    name='workflow_cancel_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class WorkflowCancelAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        try:
            async with _workflow_cancel_agent.iter(prompt) as agent_run:
                async for node in agent_run:
                    if Agent.is_call_tools_node(node):
                        agent_run.cancel()
        except RunCancelled as exc:
            return f'cancelled:{bool(exc.all_messages())}'
        return 'completed'  # pragma: no cover


async def test_workflow_agent_run_cancel_is_application_outcome_and_replays(client: Client) -> None:
    """Workflow-side first-party cancellation completes normally and remains replay-deterministic."""
    workflow_id = f'{WorkflowCancelAgentWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WorkflowCancelAgentWorkflow],
        plugins=[AgentPlugin(_workflow_cancel_agent)],
    ):
        output = await client.execute_workflow(
            WorkflowCancelAgentWorkflow.run,
            args=['cancel after the first model response'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert output == 'cancelled:True'
    await Replayer(
        workflows=[WorkflowCancelAgentWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)


def _cancel_from_activity(ctx: RunContext[None]) -> str:
    ctx.cancel()
    return 'cancelled'  # pragma: no cover


_activity_cancel_agent = Agent(
    TestModel(call_tools=['_cancel_from_activity']),
    name='activity_cancel_agent',
    deps_type=type(None),
    tools=[_cancel_from_activity],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class ActivityCancelAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _activity_cancel_agent.run(prompt)).output


async def test_run_context_cancel_in_activity_surfaces_user_error(client: Client) -> None:
    """An activity cannot cancel its workflow-side run and fails clearly instead of hanging."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ActivityCancelAgentWorkflow],
        plugins=[AgentPlugin(_activity_cancel_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                ActivityCancelAgentWorkflow.run,
                args=['call the cancellation tool'],
                id=f'{ActivityCancelAgentWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UserError.__name__
    assert cause.message == snapshot(
        '`cancel` is only available during an agent run (from tools, event stream handlers, or capability hooks) '
        'in the same process as the run itself. This `RunContext` has no run to cancel.'
    )


_self_cancelling_sub_agent = Agent(TestModel(), name='self_cancelling_sub_agent')


@_self_cancelling_sub_agent.tool
def _stop_sub_agent(ctx: RunContext[object]) -> str:
    ctx.cancel()
    return 'discarded'


_sub_agent_delegations: list[None] = []


async def _delegate_to_self_cancelling_sub_agent() -> str:
    _sub_agent_delegations.append(None)
    return (await _self_cancelling_sub_agent.run('stop')).output


# Appended to workflow-side, so the workflow reads it back from its own copy of this module.
_sub_agent_cancel_hook_errors: list[str] = []


async def _record_sub_agent_cancel(
    ctx: RunContext[object],
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: dict[str, Any],
    error: Exception,
) -> Any:
    assert isinstance(error, RunCancelled)
    _sub_agent_cancel_hook_errors.append(
        f'{type(error).__name__}: run_id={error.run_id is not None}, '
        f'messages={len(error.all_messages())}, requests={error.usage.requests}'
    )
    raise error


_sub_agent_cancel_agent = Agent(
    TestModel(),
    name='sub_agent_cancel_agent',
    tools=[_delegate_to_self_cancelling_sub_agent],
    capabilities=[Hooks(tool_execute_error=_record_sub_agent_cancel), TemporalDurability()],
)


@workflow.defn
class SubAgentCancelWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[list[str], list[str]]:
        _sub_agent_cancel_hook_errors.clear()
        result = await _sub_agent_cancel_agent.run(prompt)
        tool_returns = [
            f'{part.outcome}: {part.content}'
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        return tool_returns, list(_sub_agent_cancel_hook_errors)


async def test_sub_agent_self_cancel_in_activity_is_a_failed_tool_return(client: Client) -> None:
    """A sub-agent that cancels itself inside a tool activity fails that tool call, as it does in-process.

    The cancellation crosses the activity boundary as a result, so the activity succeeds once
    rather than being retried under the default retry policy until the workflow fails. The
    workflow-side tool-execute hook sees the `RunCancelled`, with its message only: run state does
    not cross the activity boundary.
    """
    _sub_agent_delegations.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SubAgentCancelWorkflow],
        plugins=[AgentPlugin(_sub_agent_cancel_agent)],
    ):
        tool_returns, hook_errors = await client.execute_workflow(
            SubAgentCancelWorkflow.run,
            args=['delegate'],
            id=f'{SubAgentCancelWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )

    assert tool_returns == snapshot(['failed: The sub-agent run was cancelled: The agent run was cancelled.'])
    assert hook_errors == snapshot(['RunCancelled: run_id=False, messages=0, requests=0'])
    assert len(_sub_agent_delegations) == 1


# --- Usage mutated inside an activity ---


def _usage_delegation_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the `delegate` tool once, then finish."""
    for msg in reversed(messages):
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(
                    parts=[TextPart(content=f'Delegate said: {part.content}')],
                    usage=RequestUsage(input_tokens=5, output_tokens=1),
                )
    return ModelResponse(
        parts=[ToolCallPart(tool_name='delegate', args='{}')],
        usage=RequestUsage(input_tokens=5, output_tokens=1),
    )


_usage_delegate_agent = Agent(
    FunctionModel(
        lambda messages, info: ModelResponse(
            parts=[TextPart(content='delegated')],
            usage=RequestUsage(input_tokens=100, output_tokens=10),
        )
    ),
    name='usage_delegate_agent',
)


usage_delegation_agent = Agent(
    FunctionModel(_usage_delegation_model_fn),
    name='usage_delegation_agent',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@usage_delegation_agent.tool
async def delegate(ctx: RunContext[None]) -> str:
    """Delegate to another agent, passing the parent run's usage as the docs recommend."""
    result = await _usage_delegate_agent.run('delegate this', usage=ctx.usage)
    return result.output


@workflow.defn
class UsageDelegationWorkflow:
    @workflow.run
    async def run(self) -> RunUsage:
        result = await usage_delegation_agent.run('delegate please')
        return result.usage


async def test_delegate_agent_usage_is_not_merged_back_from_activity(client: Client):
    """Pins the documented Temporal limitation: `ctx.usage` mutations inside an activity are lost.

    A tool running inside an activity gets a deserialized copy of the run's `RunUsage`, so the
    usage a delegate agent accrues through `usage=ctx.usage` never reaches the workflow-side run:
    the delegate's 100 input tokens, 10 output tokens, and its request are missing from the
    workflow result, while the same agent run in-process (below) counts them.

    See https://github.com/pydantic/pydantic-ai/issues/16262.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UsageDelegationWorkflow],
        plugins=[AgentPlugin(usage_delegation_agent)],
    ):
        workflow_usage = await client.execute_workflow(
            UsageDelegationWorkflow.run,
            id=UsageDelegationWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert workflow_usage == snapshot(RunUsage(input_tokens=10, output_tokens=2, requests=2, tool_calls=1))

    in_process_result = await usage_delegation_agent.run('delegate please')
    assert in_process_result.usage == snapshot(RunUsage(requests=3, input_tokens=110, output_tokens=12, tool_calls=1))


_instruction_values: list[str | None] = []
_instruction_reads: list[str | None] = []


class RecordedInstructions(Capability[None]):
    def __init__(self) -> None:
        super().__init__(id='recorded_instructions')
        self.instructions(name='state', on_change='append')(self.read_state)

    @durable_operation('read_state')
    async def read_state(self, ctx: RunContext[None]) -> str | None:
        assert activity.in_activity()
        value = _instruction_values.pop(0)
        _instruction_reads.append(value)
        return value


_instruction_update_agent = Agent(
    TestModel(custom_output_text='ok'),
    deps_type=type(None),
    name='instruction_updates',
    capabilities=[RecordedInstructions(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class InstructionUpdatesWorkflow:
    @workflow.run
    async def run(self) -> list[ModelMessage]:
        messages: list[ModelMessage] = []
        for _ in range(6):
            result = await _instruction_update_agent.run('Continue.', message_history=messages)
            messages = ModelMessagesTypeAdapter.validate_json(result.all_messages_json())
        # Executed again on replay, so changed history shape cannot hide behind a cached model result.
        assert [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, InstructionDeltaPart)
        ] == ['B', 'A', None, 'C']
        assert {message.instructions for message in messages if isinstance(message, ModelRequest)} == {'A'}
        return messages


async def test_instruction_updates_use_recorded_values_on_temporal_replay(client: Client) -> None:
    _instruction_values[:] = ['A', 'B', 'B', 'A', None, 'C']
    _instruction_reads.clear()
    workflow_id = f'instruction-updates-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[InstructionUpdatesWorkflow],
        plugins=[AgentPlugin(_instruction_update_agent)],
    ):
        messages = await client.execute_workflow(
            InstructionUpdatesWorkflow.run,
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()
    assert _instruction_reads == ['A', 'B', 'B', 'A', None, 'C']
    assert _instruction_values == []
    assert isinstance(messages[0], ModelRequest)
    assert any(isinstance(part, InstructionBaselinePart) for part in messages[0].parts)
    await Replayer(
        workflows=[InstructionUpdatesWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert _instruction_reads == ['A', 'B', 'B', 'A', None, 'C']
