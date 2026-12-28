from __future__ import annotations

import asyncio
import inspect
import re
import sys
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal, assert_never, cast
from unittest.mock import AsyncMock

import pytest
from inline_snapshot import snapshot
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    computed_field,
    model_validator,
)
from pydantic_core import PydanticCustomError, to_json

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentStreamEvent,
    ApprovalRequired,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    FunctionToolset,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    TextPart,
    TextPartDelta,
    Tool,
    ToolsetTool,
)
from pydantic_ai._model_request_attempts import AttemptTiming
from pydantic_ai._utils import aclose_if_supported
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    DynamicCapability,
    Hooks,
    PrepareTools,
    ProcessEventStream,
    durable_operation,
)
from pydantic_ai.durable_exec import (
    DurabilityEngineSpec,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    ToolsetCallToolParams,
    revalidate_function_call,
)
from pydantic_ai.durable_exec._base import (
    BaseDurabilityCapability,
    _await_pending_event_dispatch,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._codec import JSON_CODEC
from pydantic_ai.durable_exec._engine_support import revalidate_function_args
from pydantic_ai.durable_exec._operation import (
    CacheIdentity,
    CapabilityOperationId,
    DurableOperation,
    DurableOperationId,
    EventStreamHandlerId,
    EventStreamHandlerParams,
    IdentityParameterTransport,
    ModelCancelSuspendedResponseId,
    ModelCancelSuspendedResponseParams,
    ModelCompactMessagesId,
    ModelCompactMessagesParams,
    ModelCountTokensId,
    ModelRequestId,
    ModelRequestParams,
    NoCacheIdentity,
    OperationConfigRole,
    ToolsetCallToolId,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    ToolsetValidateToolArgumentsId,
    TypedResultCodec,
)
from pydantic_ai.durable_exec._operation_backend import (
    BoundDurableOperation,
    CallableOperationBackend,
    DurableOperationBackend,
    RegisteredOperationBackend,
    in_durable_unit,
)
from pydantic_ai.durable_exec._operation_names import DurableOperationNamer, JournalOperationNamer
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    DurableDynamicToolset,
    DurableFunctionToolset,
    DurableMCPToolset,
    DynamicToolInfo,
    DynamicToolsResult,
    Lifecycle,
    RunHeldToolset,
    ToolConfig,
    _ApprovalRequired,  # pyright: ignore[reportPrivateUsage]
    _CallDeferred,  # pyright: ignore[reportPrivateUsage]
    _ModelRetry,  # pyright: ignore[reportPrivateUsage]
    _ToolContentResult,  # pyright: ignore[reportPrivateUsage]
    _ToolFailed,  # pyright: ignore[reportPrivateUsage]
    _ToolReturn,  # pyright: ignore[reportPrivateUsage]
    call_dynamic_tool,
    get_dynamic_tools,
    run_args_validator,
    tool_def_fingerprint,
    unwrap_tool_call_result,
    wrap_tool_call_result,
)
from pydantic_ai.durable_exec._utils import (
    CountTokensResult,
    DurableModel,
    ResolvedOutputModeResult,
    StreamedActivityResult,
    StreamedModelRequestResult,
    TimedStreamResult,
)
from pydantic_ai.exceptions import ModelRetry, RunCancelled, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    CapabilityEvent,
    DocumentUrl,
    FileUrl,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponseStreamEvent,
    PartEndEvent,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    _file_digest,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.combined import CombinedToolset
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai.workspaces import Workspace
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ..conftest import no_leaked_tasks
from ..continuation_utils import ScriptedContinuationModel, StreamSegment, scripted_response
from ..workspace_fakes import FakeWorkspace
from .test_durable_unit_side_effects import JournalDurability as ReplayingJournalDurability

JOURNAL_OPERATION_NAMES = {
    'compat__model.request',
    'compat__model.request.registered',
    'compat__model.request_stream',
    'compat__model.request_stream.registered',
    'compat__model.cancel_suspended_response',
    'compat__model.cancel_suspended_response.registered',
    'compat__model.compact_messages',
    'compat__model.compact_messages.registered',
    'compat__model.count_tokens',
    'compat__model.count_tokens.registered',
    'compat__event_stream_handler',
    'compat__function_toolset__functions.call_tool:function_tool',
    'compat__function_toolset__functions.validate_args',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool:dynamic_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
}
PREFECT_OPERATION_NAMES = {
    'Model Request: test',
    'Model Request (Streaming): test',
    'Cancel Suspended Response: test',
    'Compact Messages: test',
    'Count Tokens: test',
    'Handle Stream Event',
    'Call Tool: function_tool',
    'Validate Tool Args: function_tool',
    'Call MCP Tool: mcp_tool',
    'Call Tool: dynamic_tool',
    'Validate Tool Args: dynamic_tool',
}
DBOS_OPERATION_NAMES = {
    'compat__model.request',
    'compat__model.request_stream',
    'compat__model.cancel_suspended_response',
    'compat__model.compact_messages',
    'compat__model.count_tokens',
    'compat__event_stream_handler',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
}
TEMPORAL_ACTIVITY_NAMES = {
    'agent__compat__model_request',
    'agent__compat__model_request_stream',
    'agent__compat__model_cancel_suspended_response',
    'agent__compat__model_compact_messages',
    'agent__compat__model_count_tokens',
    'agent__compat__event_stream_handler',
    'agent__compat__toolset__<agent>__call_tool',
    'agent__compat__toolset__<agent>__validate_args',
    'agent__compat__toolset__functions__call_tool',
    'agent__compat__toolset__functions__validate_args',
    'agent__compat__mcp_server__mcp__get_tools',
    'agent__compat__mcp_server__mcp__get_instructions',
    'agent__compat__mcp_server__mcp__call_tool',
    'agent__compat__dynamic_toolset__dynamic__get_tools',
    'agent__compat__dynamic_toolset__dynamic__call_tool',
    'agent__compat__dynamic_toolset__dynamic__validate_args',
}


class _JournalConfig:
    def base(self, role: OperationConfigRole, operation_id: DurableOperationId) -> ToolConfig:
        return {}

    def for_tool(
        self, role: OperationConfigRole, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> ToolConfig:
        return {}


class _JournalBackend(CallableOperationBackend[ToolConfig]):
    def __init__(self, durability: JournalDurability) -> None:
        super().__init__(namer=JournalOperationNamer(durability.name), config=_JournalConfig())
        self._durability = durability

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: object,
    ) -> object:
        self._durability.calls.append((name, cache_key, config))
        return await body()


class JournalDurability(BaseDurabilityCapability[Any]):
    engine_spec = DurabilityEngineSpec(
        engine_name='Journal operation test stub',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
    )

    @property
    def in_durable_context(self) -> bool:
        return True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls: list[tuple[str, tuple[Any, ...], Any]] = []

    def get_durable_operation_backend(self) -> DurableOperationBackend[Any]:
        return _JournalBackend(self)


def _tool_events(count: int) -> list[AgentStreamEvent]:
    events: list[AgentStreamEvent] = []
    for index in range(count):
        tool_call_id = str(index)
        events.append(FunctionToolCallEvent(ToolCallPart('tool', {}, tool_call_id)))
        events.append(FunctionToolResultEvent(ToolReturnPart('tool', index, tool_call_id)))
    return events


def _call_events(count: int, *, args_size: int = 0) -> list[AgentStreamEvent]:
    return [
        FunctionToolCallEvent(ToolCallPart('tool', {'data': 'x' * args_size}, str(index))) for index in range(count)
    ]


def _result_events(count: int, *, size: int = 0) -> list[AgentStreamEvent]:
    return [FunctionToolResultEvent(ToolReturnPart('tool', 'x' * size, str(index))) for index in range(count)]


class BatchingJournalDurability(JournalDurability):
    """A journal engine that opts into burst dispatch, as Temporal does."""

    @property
    def _batch_event_stream_dispatch(self) -> bool:
        return True


async def test_event_stream_dispatch_defaults_to_one_unit_per_event() -> None:
    """Without the opt-in, an engine dispatches each event in its own unit, in stream order, as before batching.

    Cassettes record model requests, not how workflow-side events group into durable units, so a journal checks it.
    """
    handled: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        handled.extend([event async for event in stream])

    durability = JournalDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='per-event-events', capabilities=[durability])
    bound = JournalDurability.from_agent(agent)
    assert bound is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    events = _tool_events(2)

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        for event in events:
            yield event

    actual = [event async for event in bound.wrap_run_event_stream(ctx, stream=stream())]

    assert actual == handled == events
    event_calls = [call for call in bound.calls if call[0].endswith('__event_stream_handler')]
    assert [call[1] for call in event_calls] == [(event,) for event in events]


def test_event_stream_handler_params_keeps_its_single_event_field() -> None:
    """Custom backends read `params.event`, as before batching: the public params carry one event.

    This is the shape of a public type, which no recorded request exercises.
    """
    assert [field.name for field in fields(EventStreamHandlerParams)] == ['event', 'run_context']


async def test_a_backend_that_dispatches_per_event_receives_the_public_single_event_params() -> None:
    """Batching is Temporal's alone, so another engine's event-handler operation gets one public params per event.

    What a backend receives per durable unit is internal, so a journal backend checks it; no cassette records it.
    """
    received: list[EventStreamHandlerParams] = []

    class RecordingBackend(_JournalBackend):
        def bind(self, operation: DurableOperation[Any, Any, Any]) -> Any:
            if isinstance(operation.operation_id, EventStreamHandlerId):
                handler = operation.handler

                async def recording(params: Any) -> Any:
                    received.append(params)
                    return await handler(params)

                operation = replace(operation, handler=recording)
            return super().bind(operation)

    class RecordingJournalDurability(JournalDurability):
        def get_durable_operation_backend(self) -> DurableOperationBackend[Any]:
            return RecordingBackend(self)

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            pass

    durability = RecordingJournalDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='per-event-public-params', capabilities=[durability])
    bound = RecordingJournalDurability.from_agent(agent)
    assert bound is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    events = _tool_events(2)

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        for event in events:
            yield event

    assert [event async for event in bound.wrap_run_event_stream(ctx, stream=stream())] == events
    assert [type(params) for params in received] == [EventStreamHandlerParams] * len(events)
    assert [params.event for params in received] == events


async def test_event_stream_dispatch_batches_ready_burst_and_preserves_handler_calls() -> None:
    """How events group into durable units is internal and recorded by no cassette, so a journal backend checks it."""
    handled: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        handled.extend([event async for event in stream])

    durability = BatchingJournalDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='batched-events', capabilities=[durability])
    bound = BatchingJournalDurability.from_agent(agent)
    assert bound is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    calls, results = _call_events(3), _result_events(3)
    events = [*calls, *results]

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        for event in events:
            yield event

    actual = [event async for event in bound.wrap_run_event_stream(ctx, stream=stream())]

    assert actual == handled == events
    event_calls = [call for call in bound.calls if call[0].endswith('__event_stream_handler')]
    # The ready calls share one unit; each result goes in its own, as before batching.
    assert [call[1] for call in event_calls] == [(calls,), *((result,) for result in results)]


async def test_event_stream_dispatch_accumulates_while_dispatch_is_in_flight() -> None:
    """Call events yielded while a unit is in flight join the next one; only a blocked dispatch can show that."""
    first_dispatch_started = asyncio.Event()
    finish_first_dispatch = asyncio.Event()
    batches: list[list[AgentStreamEvent]] = []

    class BlockingJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            batches.append(events)
            if len(batches) == 1:
                first_dispatch_started.set()
                await finish_first_dispatch.wait()

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    durability = BlockingJournalDurability(event_stream_handler=handler)
    events = _call_events(4)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        yield events[0]
        await first_dispatch_started.wait()
        yield events[1]
        yield events[2]
        finish_first_dispatch.set()
        yield events[3]

    assert [event async for event in durability.wrap_run_event_stream(ctx, stream=stream())] == events
    assert batches == [[events[0]], events[1:]]


async def test_event_stream_dispatch_propagates_handler_failure_and_closes_stream() -> None:
    """A handler failure reaches the caller and closes the node stream without leaking the dispatcher task.

    A failing handler and the dispatcher task it runs in are local, so no cassette can produce or observe them.
    """
    stream_closed = False
    handler_error = RuntimeError('handler failed')

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        raise handler_error

    durability = BatchingJournalDurability(event_stream_handler=handler)
    events = _tool_events(2)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        nonlocal stream_closed
        try:
            for event in events:
                yield event
        finally:
            stream_closed = True

    with no_leaked_tasks(), pytest.raises(RuntimeError, match='handler failed') as exc_info:
        async for _ in durability.wrap_run_event_stream(ctx, stream=stream()):
            pass

    assert exc_info.value is handler_error
    assert stream_closed


async def test_event_stream_dispatch_propagates_producer_failure_and_closes_stream() -> None:
    """A node stream failure reaches the caller after the events before it, with the stream closed.

    A node stream that raises mid-way is constructed here, since no recorded model response fails that way.
    """
    stream_closed = False
    producer_error = RuntimeError('producer failed')

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            pass

    durability = BatchingJournalDurability(event_stream_handler=handler)
    event = _tool_events(1)[0]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        nonlocal stream_closed
        try:
            yield event
            raise producer_error
        finally:
            stream_closed = True

    received: list[AgentStreamEvent] = []
    with pytest.raises(RuntimeError, match='producer failed') as exc_info:
        async for item in durability.wrap_run_event_stream(ctx, stream=stream()):
            received.append(item)

    assert exc_info.value is producer_error
    assert received == [event]
    assert stream_closed


async def test_event_stream_dispatch_tears_the_stream_down_where_it_ran_when_the_caller_stops_early() -> None:
    """A caller stopping right after a model response event closes the node stream in the task and context it ran in.

    Where a stream's teardown runs is task scheduling, which no cassette records, so the test breaks out directly.
    """
    current: ContextVar[str] = ContextVar('current', default='outside')
    seen_in_teardown: list[str] = []

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    durability = BatchingJournalDurability(event_stream_handler=handler)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    start = PartStartEvent(index=0, part=TextPart('hello'))

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        token = current.set('stream')
        try:
            yield start
        finally:
            seen_in_teardown.append(current.get())
            # Raises `ValueError` when run in a different context from the `set`.
            current.reset(token)

    seen: list[AgentStreamEvent] = []
    with no_leaked_tasks():
        # How the agent graph stops a node's stream early: break out, then close it with `aclose_if_supported`.
        events = durability.wrap_run_event_stream(ctx, stream=stream())
        try:
            async for event in events:  # pragma: no branch
                seen.append(event)
                break
        finally:
            await aclose_if_supported(events)

    assert seen == [start]

    assert seen_in_teardown == ['stream']


async def test_event_stream_batching_preserves_model_delta_backpressure() -> None:
    """The producer must not run ahead of the consumer on model deltas; that is task scheduling no cassette records."""

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    durability = BatchingJournalDurability(event_stream_handler=handler)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    part = TextPart('hello ')

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        yield PartStartEvent(index=0, part=part)
        for delta in ('world', '!'):
            yield PartDeltaEvent(index=0, delta=TextPartDelta(delta))
            part.content += delta
            if delta == 'world':
                yield _tool_events(1)[0]

    observed_deltas: list[str] = []

    async def observe(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        # Yielding to the scheduler after each event gives a producer without backpressure the chance to run ahead.
        async for event in stream:  # real-wait: the scheduler yield is what this test proves backpressure against
            await asyncio.sleep(0)
            if isinstance(event, PartDeltaEvent):
                assert isinstance(event.delta, TextPartDelta)
                observed_deltas.append(event.delta.content_delta)

    batched_stream = durability.wrap_run_event_stream(ctx, stream=stream())
    observed_stream = ProcessEventStream(observe).wrap_run_event_stream(ctx, stream=batched_stream)
    chunks: list[str] = []
    deltas: list[str] = []
    async for event in observed_stream:
        if isinstance(event, PartStartEvent):
            assert isinstance(event.part, TextPart)
            chunks.append(event.part.content)
        elif isinstance(event, PartDeltaEvent):
            assert isinstance(event.delta, TextPartDelta)
            deltas.append(event.delta.content_delta)
            chunks.append(chunks[-1] + event.delta.content_delta)

    assert observed_deltas == deltas == ['world', '!']
    assert chunks == ['hello ', 'hello world', 'hello world!']


async def test_event_stream_dispatch_does_not_block_embedded_tool_execution() -> None:
    """Tools run while a call event is being dispatched; the interleaving is only observable with a blocked dispatch."""
    dispatch_started = asyncio.Event()
    finish_dispatch = asyncio.Event()
    ordering: list[str] = []

    class BlockingJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            ordering.append('dispatch started')
            dispatch_started.set()
            await finish_dispatch.wait()
            ordering.append('dispatch finished')

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    durability = BlockingJournalDurability(event_stream_handler=handler)
    call, result = _tool_events(1)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        yield call
        await dispatch_started.wait()
        ordering.append('tool started')
        finish_dispatch.set()
        yield result

    assert [event async for event in durability.wrap_run_event_stream(ctx, stream=stream())] == [call, result]
    assert ordering == [
        'dispatch started',
        'tool started',
        'dispatch finished',
        'dispatch started',
        'dispatch finished',
    ]


async def test_model_request_waits_for_events_pulled_before_it() -> None:
    """A model request starts only once the events its node pulled before it reached the handler.

    The ordering is between local tasks, which no cassette records, so a journal engine slows the dispatch down.
    """
    ordering: list[str] = []

    @dataclass
    class Announced(CapabilityEvent, namespace='test_durable_operation.announced'):
        pass

    class Announce(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await ctx.emit(Announced())
            return request_context

    class SlowJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            ordering.append('dispatch started')
            for _ in range(10):  # real-wait: yields that let a request which skips the wait start first
                await asyncio.sleep(0)
            ordering.append('dispatch finished')

    async def model_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        ordering.append('model request started')
        yield 'Hi!'

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    agent = Agent(
        FunctionModel(stream_function=model_function),
        name='waits-for-dispatch',
        capabilities=[SlowJournalDurability(event_stream_handler=handler), Announce()],
    )

    assert (await agent.run('Hello')).output == 'Hi!'
    assert ordering == ['dispatch started', 'dispatch finished', 'model request started']


async def test_a_delegated_run_does_not_wait_for_the_delegating_run_s_dispatch() -> None:
    """A tool the stream starts inherits the dispatch, but a model request of the agent it delegates to starts at once.

    The wait is a local task dependency between runs, which no cassette records, so the test drives it directly.
    """
    dispatch_started = asyncio.Event()
    finish_dispatch = asyncio.Event()
    ordering: list[str] = []

    class BlockingJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            dispatch_started.set()
            await finish_dispatch.wait()
            ordering.append('delegating run dispatch finished')

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    durability = BlockingJournalDurability(event_stream_handler=handler)
    event = _tool_events(1)[0]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='delegating')

    async def delegated_model_request() -> None:
        await _await_pending_event_dispatch('delegate')
        ordering.append('delegate model request started')

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        yield event
        await dispatch_started.wait()
        # Like a tool task the stream starts, the delegate's task inherits the dispatch through its context.
        await asyncio.create_task(delegated_model_request())
        finish_dispatch.set()

    assert [item async for item in durability.wrap_run_event_stream(ctx, stream=stream())] == [event]
    assert ordering == ['delegate model request started', 'delegating run dispatch finished']


@pytest.mark.parametrize('payload_size', [10, 1_000_000], ids=['small', 'large'])
async def test_how_events_split_into_units_does_not_depend_on_their_size(payload_size: int) -> None:
    """Units split by event type only, so a change in how events serialize can't change an in-flight run's units.

    Unit boundaries are internal and need payloads of chosen sizes, which a recording can't vary.
    """
    batches: list[list[AgentStreamEvent]] = []

    class RecordingJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            batches.append(events)

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    durability = RecordingJournalDurability(event_stream_handler=handler)
    events = [*_call_events(3, args_size=payload_size), *_result_events(3, size=payload_size)]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        for event in events:
            yield event

    assert [event async for event in durability.wrap_run_event_stream(ctx, stream=stream())] == events
    # Results of tools run in parallel could add up past a payload limit, so each goes alone; the calls come from
    # one model response, which already fit in a payload.
    assert [len(batch) for batch in batches] == [3, 1, 1, 1]


@pytest.mark.parametrize('count', [1, 2], ids=['failed-event', 'event-after-the-failed-one'])
async def test_model_request_after_a_failed_dispatch_does_not_start(count: int) -> None:
    """A model request waiting on a failed burst raises a plain error chained from the handler's, and doesn't start.

    A failed dispatch is a local handler failure, which no cassette can produce, so the test raises it directly.
    """
    handler_error = RuntimeError('handler failed')
    dispatch_started = asyncio.Event()
    waiting = asyncio.Event()
    waiters: list[asyncio.Task[None]] = []

    class FailingJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            dispatch_started.set()
            await waiting.wait()
            raise handler_error

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    durability = FailingJournalDurability(event_stream_handler=handler)
    events = [FunctionToolCallEvent(ToolCallPart('tool', {}, str(index))) for index in range(count)]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def wait_like_a_model_request() -> None:
        waiting.set()
        await _await_pending_event_dispatch(ctx.run_id)

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        yield events[0]
        if count == 2:
            # Only once the first unit is in flight, so the second call is a later unit rather than part of it.
            await dispatch_started.wait()
            yield events[1]
        # A task started here shares the pulling task's context, as a model request run inside a tool would.
        waiters.append(asyncio.create_task(wait_like_a_model_request()))
        await asyncio.Event().wait()

    with pytest.raises(RuntimeError, match='handler failed'):
        async for _ in durability.wrap_run_event_stream(ctx, stream=stream()):
            pass  # pragma: no cover
    (waiter,) = waiters
    with pytest.raises(
        RuntimeError, match='failed for an earlier event, so this model request was not started'
    ) as raised:
        await waiter
    assert raised.value.__cause__ is handler_error


async def test_model_request_wait_propagates_its_own_cancellation() -> None:
    """Cancelling a model request that waits on a stuck dispatch cancels it rather than letting it resume.

    Cancellation of a local wait is task scheduling, which no cassette records, so the test drives it directly.
    """
    dispatch_started = asyncio.Event()
    waiting = asyncio.Event()
    resumed = False

    class StuckJournalDurability(BatchingJournalDurability):
        async def _dispatch_event_stream_events(self, ctx: RunContext[Any], events: list[AgentStreamEvent]) -> None:
            dispatch_started.set()
            await asyncio.Event().wait()

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    durability = StuckJournalDurability(event_stream_handler=handler)
    event = _tool_events(1)[0]
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        nonlocal resumed
        yield event
        await dispatch_started.wait()
        waiting.set()
        await _await_pending_event_dispatch(ctx.run_id)
        resumed = True  # pragma: no cover

    async def consume() -> None:
        async for _ in durability.wrap_run_event_stream(ctx, stream=stream()):
            pass  # pragma: no cover

    consumer = asyncio.create_task(consume())
    await waiting.wait()
    await asyncio.sleep(0)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    assert not resumed


async def test_event_stream_handler_operation_preserves_one_handler_call_per_event() -> None:
    """A burst is one durable unit, but the handler is still called once per event; the unit count is internal."""
    handled: list[AgentStreamEvent] = []
    handler_calls = 0

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        nonlocal handler_calls
        handler_calls += 1
        handled.extend([event async for event in stream])

    durability = BatchingJournalDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='burst-handler-calls', capabilities=[durability])
    bound = BatchingJournalDurability.from_agent(agent)
    assert bound is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    events = _call_events(2)

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        for event in events:
            yield event

    assert [event async for event in bound.wrap_run_event_stream(ctx, stream=stream())] == events

    # The burst is one durable unit, but the handler still sees each event in its own call, as without batching.
    event_calls = [call for call in bound.calls if call[0].endswith('__event_stream_handler')]
    assert [call[1] for call in event_calls] == [(events,)]
    assert handled == events
    assert handler_calls == len(events)


async def test_durability_forces_sequential_tools_inside_durable_context() -> None:
    class SequentialJournalDurability(JournalDurability):
        engine_spec = replace(JournalDurability.engine_spec, sequential_tools_in_durable_context=True)

    durability = SequentialJournalDurability()
    agent = Agent(TestModel(), name='sequential', capabilities=[durability])
    bound = JournalDurability.from_agent(agent)
    assert bound is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def handler() -> AgentRunResult[Any]:
        assert ToolManager(FunctionToolset()).get_parallel_execution_mode() == 'sequential'
        return cast(AgentRunResult[Any], object())

    await bound.wrap_run(ctx, handler=handler)


async def test_cancelled_model_stream_unit_fails_unless_the_engine_returns_its_output() -> None:
    """A model stream unit cancelled after it produced output still fails by default, rather than returning it.

    Only an engine that waits for the unit's result on a cancellation, like Temporal, returns the output.
    """
    streamed = asyncio.Event()

    async def stream_then_block(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'partial'
        streamed.set()
        await asyncio.Event().wait()

    async def drain(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            pass

    agent = Agent(
        FunctionModel(stream_function=stream_then_block),
        name='cancelled_stream',
        # The durability's handler has the run stream its model request through the unit.
        capabilities=[JournalDurability(event_stream_handler=drain)],
    )
    # Cancelled from outside, as the engine cancels a durable container: a `CancellationToken` can't be used inside one.
    run = asyncio.create_task(agent.run('Hello'))
    # Also stop waiting if the run ends first, so a run that never streams fails below rather than hanging here.
    streaming = asyncio.create_task(streamed.wait())
    await asyncio.wait({run, streaming}, return_when=asyncio.FIRST_COMPLETED)
    streaming.cancel()
    run.cancel()

    with pytest.raises(asyncio.CancelledError) as exc_info:
        await run
    run_cancelled = RunCancelled.from_cancellation(exc_info.value)
    assert run_cancelled is not None
    # The unit failed, so the run didn't get what it streamed: only a Temporal model activity hands that over.
    response = run_cancelled.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'interrupted'
    assert response.parts == []


class _Suspended(Exception):
    """Stands in for the error an engine's durable sleep ends the container's attempt with until its timer fires."""


class _DelayedContinuationModel(ScriptedContinuationModel):
    def continuation_delay(self, response: ModelResponse) -> float | None:
        return 0.01


def _delayed_continuation_model() -> _DelayedContinuationModel:
    return _DelayedContinuationModel(
        responses=[
            scripted_response(
                texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
            ),
            scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4),
        ],
        segments=[
            StreamSegment(
                texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
            ),
            StreamSegment(
                texts=['is 42.'], state='complete', provider_response_id='cont2', input_tokens=3, output_tokens=4
            ),
        ],
    )


class SleepingJournalDurability(JournalDurability):
    engine_spec = replace(JournalDurability.engine_spec, control_flow_error_types=(_Suspended,))

    def __init__(self, *, error: Exception | None = None) -> None:
        super().__init__()
        self.sleeps: list[float] = []
        self._error = error

    async def durable_sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self._error is not None:
            raise self._error


async def test_an_on_activate_that_suspends_durably_suspends_the_load_instead_of_failing_it() -> None:
    """The engine's control-flow error from a deferred capability's `on_activate` passes through the load unchanged.

    Not a VCR test: the control-flow error is raised by a stand-in durable engine, which no recorded provider exchange
    can produce.
    """

    class SuspendingDurability(JournalDurability):
        engine_spec = replace(JournalDurability.engine_spec, control_flow_error_types=(_Suspended,))

    @dataclass
    class WaitsDurably(AbstractCapability[None]):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            raise _Suspended('waiting for an external event')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'waits'})])

    waits = WaitsDurably(id='waits', description='Waits on activation.', defer_loading=True)
    agent = Agent(
        FunctionModel(respond), name='suspends', capabilities=[waits, SuspendingDurability()], deps_type=type(None)
    )

    with pytest.raises(_Suspended, match='waiting for an external event'):
        await agent.run('go')


class _JournalCrash(BaseException):
    """Stands in for the process dying mid-run, so a later run recovers from the journal."""


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_a_per_step_drop_deactivates_at_the_same_step_when_the_run_recovers_after_it() -> None:
    """`on_deactivate` for a capability a per-step factory drops fires once per execution, at the step that drops it.

    Not a VCR test: the recovery comes from a journal of the run's durable units, which no recorded provider exchange
    can reproduce. The run crashes after the drop, in the tool call of the step that dropped the capability; the
    recovering run takes the model requests from the journal and runs the hooks again, in journal-level code, where
    the first execution did.
    """
    journal: dict[tuple[str, int], object] = {}
    crash = [True]

    @dataclass
    class Billing(AbstractCapability[None]):
        log: list[str]

        async def on_activate(self, ctx: RunContext[None]) -> None:
            self.log.append(f'activate at step {ctx.run_step}')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            self.log.append(f'deactivate at step {ctx.run_step}')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('checkpoint', {})])
        return ModelResponse(parts=[TextPart('done')])

    async def run(log: list[str]) -> str:
        billing = Billing(log, id='billing', description='Bills.', defer_loading=True)
        factory = DynamicCapability[None](
            lambda ctx: billing if ctx.run_step <= 1 else None, per_run_step=True, id='per-step'
        )
        agent = Agent(
            FunctionModel(respond),
            name='drops',
            capabilities=[factory, ReplayingJournalDurability(journal)],
            deps_type=type(None),
        )

        @agent.tool_plain
        def checkpoint() -> str:
            if crash[0]:
                crash[0] = False
                raise _JournalCrash
            return 'saved'

        return (await agent.run('go')).output

    first: list[str] = []
    with pytest.raises((_JournalCrash, BaseExceptionGroup)):
        await run(first)
    recovered: list[str] = []
    assert await run(recovered) == 'done'

    assert first == ['activate at step 1', 'deactivate at step 2']
    assert recovered == first


class _SuspendingReplayingJournalDurability(ReplayingJournalDurability):
    engine_spec = replace(ReplayingJournalDurability.engine_spec, control_flow_error_types=(_Suspended,))


class _Lock(AbstractCapability[None]):
    """A capability whose activation hooks each run a durable operation, so the journal shows where they fire."""

    def __init__(self, log: list[str]) -> None:
        self.id = 'lock'
        self.log = log

    @durable_operation('acquire')
    async def acquire(self, ctx: RunContext[None]) -> str:
        self.log.append('acquire')
        return 'held'

    @durable_operation('release')
    async def release(self, ctx: RunContext[None]) -> str:
        self.log.append('release')
        return 'released'

    async def on_activate(self, ctx: RunContext[None]) -> None:
        self.log.append('activate')
        await self.acquire(ctx)

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        self.log.append('deactivate')
        await self.release(ctx)


async def test_a_run_the_engine_suspends_deactivates_its_capabilities_at_the_end_of_the_resumed_run() -> None:
    """A suspension isn't the run's end, so `on_deactivate` doesn't record its durable work past the suspension point.

    Not a VCR test: the suspension comes from a stand-in durable engine, and the resumed run takes its model requests
    from a journal of the run's durable units, which no recorded provider exchange can reproduce.
    """
    journal: dict[tuple[str, int], object] = {}
    suspend = [True]

    @dataclass
    class SleepsBeforeTheSecondRequest(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if ctx.run_step == 2 and suspend[0]:
                suspend[0] = False
                raise _Suspended('sleeping until the timer fires')
            return request_context

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('step', {})])
        return ModelResponse(parts=[TextPart('done')])

    async def run(log: list[str]) -> str:
        agent = Agent(
            FunctionModel(respond),
            name='suspends',
            capabilities=[_Lock(log), SleepsBeforeTheSecondRequest(), _SuspendingReplayingJournalDurability(journal)],
            deps_type=type(None),
        )

        @agent.tool_plain
        def step() -> str:
            return 'stepped'

        return (await agent.run('go')).output

    suspended: list[str] = []
    with pytest.raises(_Suspended):
        await run(suspended)
    recorded_at_suspension = list(journal)
    resumed: list[str] = []
    assert await run(resumed) == 'done'

    # Nothing was recorded after the suspension point, so the resumed run replays the journal as it was recorded.
    assert suspended == ['activate', 'acquire']
    assert [name for name, _ in recorded_at_suspension] == snapshot(
        [
            'suspends__capability__lock.acquire',
            'suspends__model.request',
            'suspends__function_toolset__<agent>.call_tool:step',
        ]
    )
    # The resumed run deactivates once, at its real end, after its own model request.
    assert resumed == ['activate', 'deactivate', 'release']
    assert [name for name, _ in journal][len(recorded_at_suspension) :] == snapshot(
        ['suspends__model.request', 'suspends__capability__lock.release']
    )


async def test_activations_a_suspension_interrupts_are_not_rolled_back() -> None:
    """An engine's suspension during activation keeps what activated, at the run's start and in a load.

    Not a VCR test: the suspension comes from a stand-in durable engine, which no recorded provider exchange can
    produce.
    """
    log: list[str] = []

    @dataclass
    class Recorder(AbstractCapability[None]):
        suspend_on_activate: bool = False

        async def on_activate(self, ctx: RunContext[None]) -> None:
            if self.suspend_on_activate:
                raise _Suspended(f'{self.id} waits')
            log.append(f'{self.id}: activate')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            log.append(f'{self.id}: deactivate')  # pragma: no cover

    # At the run's start, `bar` suspends the run after `foo` activated: `foo` isn't rolled back.
    at_start = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
        name='suspends_at_start',
        capabilities=[Recorder(id='foo'), Recorder(id='bar', suspend_on_activate=True), SleepingJournalDurability()],
        deps_type=type(None),
    )
    with pytest.raises(_Suspended, match='bar waits'):
        await at_start.run('go')
    assert log == ['foo: activate']

    # In a load, listing the loaded capability's tools suspends the run after it activated: it isn't rolled back.
    class SuspendsRelisting(FunctionToolset[None]):
        async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
            if 'billing: activate' in log:
                raise _Suspended('listing waits')
            return await super().get_tools(ctx)

    toolset = SuspendsRelisting(id='billing_tools')

    @toolset.tool_plain
    def lookup() -> str:
        return 'looked up'  # pragma: no cover

    @dataclass
    class Billing(Recorder):
        def get_toolset(self) -> FunctionToolset[None]:
            return toolset

    log.clear()
    loads = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])),
        name='suspends_in_load',
        capabilities=[Billing(id='billing', description='Bills.', defer_loading=True), SleepingJournalDurability()],
        deps_type=type(None),
    )
    with pytest.raises(_Suspended, match='listing waits'):
        await loads.run('go')
    assert log == ['billing: activate']


@dataclass
class _OnDeactivate(AbstractCapability[None]):
    callback: Callable[[RunContext[None]], Awaitable[None]]

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        await self.callback(ctx)


@pytest.mark.parametrize('dispatch', ['capabilities', 'hooks'])
async def test_an_on_deactivate_that_suspends_stops_the_deactivations_after_it_until_the_run_resumes(
    dispatch: Literal['capabilities', 'hooks'],
) -> None:
    """A suspension from `on_deactivate` reaches the engine unwrapped, and nothing deactivates past it until the resume.

    Also when an earlier `on_deactivate` failed, which would otherwise be raised with it as an `ExceptionGroup` the
    engine doesn't recognize as a suspension. Both for separate capabilities and for the callbacks of one `Hooks`.

    Not a VCR test: the suspension comes from a stand-in durable engine, and the resumed run takes its model requests
    from a journal of the run's durable units, which no recorded provider exchange can reproduce.
    """
    journal: dict[tuple[str, int], object] = {}
    suspend = [True]

    async def run(log: list[str]) -> str:
        async def fail(ctx: RunContext[None]) -> None:
            log.append('fail')
            raise ValueError('flushing failed')

        async def sleep(ctx: RunContext[None]) -> None:
            log.append('sleep')
            if suspend[0]:
                suspend[0] = False
                raise _Suspended('sleeping until the timer fires')

        async def note(ctx: RunContext[None]) -> None:
            log.append('note')

        # Deactivated in this order: `fail`, `sleep`, `note`, then the lock.
        if dispatch == 'capabilities':
            deactivating: list[AbstractCapability[None]] = [
                _OnDeactivate(note),
                _OnDeactivate(sleep),
                _OnDeactivate(fail),
            ]
        else:
            hooks = Hooks[None]()
            for callback in (fail, sleep, note):
                hooks.on.deactivate(callback)
            deactivating = [hooks]
        agent = Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
            name='suspends',
            capabilities=[_Lock(log), *deactivating, _SuspendingReplayingJournalDurability(journal)],
            deps_type=type(None),
        )
        return (await agent.run('go')).output

    suspended: list[str] = []
    with pytest.raises(_Suspended, match='sleeping until the timer fires'):
        await run(suspended)
    recorded_at_suspension = list(journal)
    resumed: list[str] = []
    with pytest.raises(ValueError, match='flushing failed'):
        await run(resumed)

    # Neither `note` nor the lock's release ran, or recorded anything, past the suspension point.
    assert suspended == ['activate', 'acquire', 'fail', 'sleep']
    assert [name for name, _ in recorded_at_suspension] == snapshot(
        ['suspends__capability__lock.acquire', 'suspends__model.request']
    )
    # The resumed run deactivates each once, at its end.
    assert resumed == ['activate', 'fail', 'sleep', 'note', 'deactivate', 'release']
    assert [name for name, _ in journal][len(recorded_at_suspension) :] == snapshot(
        ['suspends__capability__lock.release']
    )


async def test_a_failed_load_whose_rollback_suspends_passes_the_suspension_on_and_exits_its_toolsets() -> None:
    """A suspension from `on_deactivate` while a failed load rolls back isn't turned into a failed load.

    Not a VCR test: the suspension comes from a stand-in durable engine, which no recorded provider exchange can
    produce.
    """
    log: list[str] = []

    class FailsRelisting(FunctionToolset[None]):
        async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
            if 'billing: activate' in log:
                raise RuntimeError('listing failed')
            return await super().get_tools(ctx)

        async def __aexit__(self, *args: object) -> bool | None:
            log.append('billing: toolset exit')
            return await super().__aexit__(*args)

    toolset = FailsRelisting(id='billing_tools')

    @toolset.tool_plain
    def lookup() -> str:
        return 'looked up'  # pragma: no cover

    @dataclass
    class Billing(AbstractCapability[None]):
        def get_toolset(self) -> FunctionToolset[None]:
            return toolset

        async def on_activate(self, ctx: RunContext[None]) -> None:
            log.append('billing: activate')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            log.append('billing: deactivate')
            raise _Suspended('releasing waits')

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])),
        name='suspends_in_rollback',
        capabilities=[Billing(id='billing', description='Bills.', defer_loading=True), SleepingJournalDurability()],
        deps_type=type(None),
    )
    with pytest.raises(_Suspended, match='releasing waits'):
        await agent.run('go')
    assert log == ['billing: activate', 'billing: deactivate', 'billing: toolset exit']


async def _ignore_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


def _sleeping_agent(
    model: _DelayedContinuationModel, durability: SleepingJournalDurability, *, stream: bool
) -> Agent[None, str]:
    """An agent whose model requests stream when `stream` is set, as an event stream handler makes them."""
    capabilities: list[AbstractCapability[None]] = [ProcessEventStream(_ignore_events)] if stream else []
    capabilities.append(durability)
    return Agent(model, name='sleeping', deps_type=type(None), capabilities=capabilities)


_RESUMED_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content='go')]),
    scripted_response(
        texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
    ),
]


@pytest.mark.parametrize('stream', [False, True])
async def test_durable_sleep_waits_between_polls(stream: bool) -> None:
    """In the durable context, the wait before polling a suspended response again is the capability's `durable_sleep`."""
    durability = SleepingJournalDurability()
    agent = _sleeping_agent(_delayed_continuation_model(), durability, stream=stream)

    assert (await agent.run('go')).output == 'The answer is 42.'
    assert durability.sleeps == [0.01]


@pytest.mark.parametrize('resumed', [False, True])
@pytest.mark.parametrize('stream', [False, True])
async def test_durable_sleep_suspension_leaves_job_running(stream: bool, resumed: bool) -> None:
    """A suspension error from `durable_sleep` ends the run but leaves the job for the replayed run to continue.

    An engine like AWS Lambda waits by ending the attempt and running the container again once its timer fires, so
    cancelling the job would leave the replayed run nothing to continue. That holds for the wait before continuing a
    suspended response the run was resumed with, too.
    """
    model = _delayed_continuation_model()
    durability = SleepingJournalDurability(error=_Suspended())
    agent = _sleeping_agent(model, durability, stream=stream)

    with pytest.raises(_Suspended):
        if resumed:
            await agent.run(message_history=_RESUMED_HISTORY)
        else:
            await agent.run('go')
    assert durability.sleeps == [0.01]
    assert model.cancelled == []


@pytest.mark.parametrize('stream', [False, True])
async def test_durable_sleep_failure_cancels_job(stream: bool) -> None:
    """Any other error from `durable_sleep` gives up on the job, so it's cancelled rather than left running."""
    model = _delayed_continuation_model()
    durability = SleepingJournalDurability(error=RuntimeError('timer failed'))
    agent = _sleeping_agent(model, durability, stream=stream)

    with pytest.raises(RuntimeError, match='timer failed'):
        await agent.run('go')
    assert [response.provider_response_id for response in model.cancelled] == ['cont1']


async def test_engine_without_durable_timer_keeps_registered_sleep() -> None:
    """An engine that doesn't override `durable_sleep` leaves the waits as they are, so `Agent.using_sleep` still applies."""
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    agent = Agent(_delayed_continuation_model(), name='plain', capabilities=[JournalDurability()])
    with Agent.using_sleep(record):
        assert (await agent.run('go')).output == 'The answer is 42.'
    assert delays == [0.01]

    # The default an override can fall back on is a plain sleep.
    await JournalDurability().durable_sleep(0)


class _UnrecordedToolsDurability(SleepingJournalDurability):
    engine_spec = replace(SleepingJournalDurability.engine_spec, wrapped_toolset_kinds=frozenset())


@pytest.mark.parametrize('recorded', [True, False])
async def test_nested_run_in_tool_waits_with_plain_sleep(recorded: bool) -> None:
    """A nested run in a tool waits with a plain sleep rather than a timer that suspends the container.

    Inside the tool's durable unit, the unit is what's recorded. A tool that runs in the container without one, like
    a tool opted out of its unit, isn't recorded either, and neither are the nested run's requests: a container woken
    from the suspension would make them again.
    """
    durability = SleepingJournalDurability() if recorded else _UnrecordedToolsDurability()
    outer = Agent(TestModel(call_tools=['delegate']), name='sleeping_outer', capabilities=[durability])

    @outer.tool_plain
    async def delegate() -> str:
        return (await Agent(_delayed_continuation_model()).run('go')).output

    assert (await outer.run('go')).output == snapshot('{"delegate":"The answer is 42."}')
    assert durability.sleeps == []


async def test_nested_run_with_own_durability_uses_its_own_sleep() -> None:
    """A nested run with a durability capability of its own waits with that capability's `durable_sleep`.

    Its own registration shadows the one it inherited from the outer run, whose sleep isn't used.
    """
    outer_durability = _UnrecordedToolsDurability()
    inner_durability = SleepingJournalDurability()
    outer = Agent(TestModel(call_tools=['delegate']), name='sleeping_outer', capabilities=[outer_durability])
    inner = Agent(_delayed_continuation_model(), name='sleeping_inner', capabilities=[inner_durability])

    @outer.tool_plain
    async def delegate() -> str:
        return (await inner.run('go')).output

    assert (await outer.run('go')).output == snapshot('{"delegate":"The answer is 42."}')
    assert outer_durability.sleeps == []
    assert inner_durability.sleeps == [0.01]


def test_prepare_run_context_without_agent() -> None:
    durability = JournalDurability()
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    durability._prepare_run_context(ctx)  # pyright: ignore[reportPrivateUsage]

    assert ctx._durable_operations == {}  # pyright: ignore[reportPrivateUsage]


@dataclass
class _RecordInDurableContext(AbstractCapability[Any]):
    seen: list[bool]

    async def before_run(self, ctx: RunContext[Any]) -> None:
        self.seen.append(ctx.in_durable_context)


@pytest.mark.parametrize('in_durable_context', [True, False])
async def test_run_context_in_durable_context_follows_durability(in_durable_context: bool) -> None:
    class ToggledJournalDurability(JournalDurability):
        @property
        def in_durable_context(self) -> bool:
            return in_durable_context

    seen: list[bool] = []
    agent = Agent(
        TestModel(), name='in_durable', capabilities=[_RecordInDurableContext(seen), ToggledJournalDurability()]
    )

    await agent.run('Hello')

    assert seen == [in_durable_context]


async def test_run_context_in_durable_context_without_durability() -> None:
    seen: list[bool] = []
    agent = Agent(TestModel(), capabilities=[_RecordInDurableContext(seen)])

    await agent.run('Hello')

    assert seen == [False]


def test_run_context_in_durable_context_without_agent_or_durable_exec(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Agent(TestModel(), name='in_durable', capabilities=[JournalDurability()])
    assert RunContext[None](deps=None, model=TestModel(), usage=RunUsage()).in_durable_context is False
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    assert ctx.in_durable_context is True

    monkeypatch.delitem(sys.modules, 'pydantic_ai.durable_exec._base')

    assert ctx.in_durable_context is False


def test_durability_without_tool_config_key_ignores_tool_metadata() -> None:
    durability = JournalDurability()
    tool = ToolsetTool(
        toolset=FunctionToolset(),
        tool_def=ToolDefinition(name='configured', metadata={'': False}),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    resolve = durability._build_resolve_tool_config({'base': 1})  # pyright: ignore[reportPrivateUsage]

    assert resolve(tool, 'configured') == {'base': 1}


def test_durable_flows_from_each_tool_setter_into_the_tool_definition() -> None:
    """A unit test: `ToolDefinition.durable` never reaches the provider, so a recorded request can't observe it."""

    def plain() -> str:
        return 'never called'  # pragma: no cover

    def with_ctx(ctx: RunContext[None]) -> str:
        return 'never called'  # pragma: no cover

    toolset = FunctionToolset[None](durable=False)
    toolset.tool_plain(plain)
    toolset.tool(durable=True)(with_ctx)
    toolset.add_tool(Tool(plain, name='as_tool'))
    toolset.add_tool(Tool(plain, name='kept', durable=True))
    toolset.add_function(plain, name='as_function', durable=True)
    toolset.add_function(plain, name='function_default')
    assert {name: tool.tool_def.durable for name, tool in toolset.tools.items()} == {
        'plain': False,
        'with_ctx': True,
        'as_tool': False,
        'kept': True,
        'as_function': True,
        'function_default': False,
    }
    assert FunctionToolset[None]([plain]).tools['plain'].tool_def.durable is None

    agent = Agent[None, str](TestModel(), deps_type=type(None))
    agent.tool_plain(durable=False)(plain)
    agent.tool(durable=False)(with_ctx)
    capability = Capability[None]()
    capability.tool_plain(durable=False)(plain)
    capability.tool(durable=False)(with_ctx)
    for tools in (agent._function_toolset.tools, capability._function_toolset.tools):  # pyright: ignore[reportPrivateUsage]
        assert {name: tool.tool_def.durable for name, tool in tools.items()} == {'plain': False, 'with_ctx': False}


async def test_durable_false_runs_a_function_tool_outside_the_durable_unit() -> None:
    class KeyedJournalDurability(JournalDurability):
        engine_spec = replace(JournalDurability.engine_spec, tool_config_key='journal')

    ran: list[str] = []

    def validate(ctx: RunContext[None], value: int) -> None:
        pass

    def validate_inline(ctx: RunContext[None], value: int) -> None:
        ran.append('validate_inline')

    async def inline(value: int) -> str:
        ran.append('inline')
        return 'inline'

    async def journaled(value: int) -> str:
        ran.append('journaled')
        return 'journaled'

    async def engine_key_wins(value: int) -> str:
        ran.append('engine_key_wins')
        return 'engine'

    async def prepared(value: int) -> str:
        ran.append('prepared')
        return 'prepared'

    async def reset(value: int) -> str:
        ran.append('reset')
        return 'reset'

    async def set_durable(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        placements = {'prepared': False, 'reset': True}
        return [replace(td, durable=placements[td.name]) if td.name in placements else td for td in tool_defs]

    toolset = FunctionToolset(
        tools=[
            Tool(inline, args_validator=validate_inline, durable=False),
            Tool(journaled, args_validator=validate),
            Tool(engine_key_wins, durable=False, metadata={'journal': {}}),
            Tool(prepared),
            Tool(reset, durable=False),
        ],
        id='functions',
    )
    durability = KeyedJournalDurability()
    agent = Agent[None, str](
        TestModel(),
        name='agent',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[PrepareTools(set_durable), durability],
    )

    await agent.run('Go.')

    assert sorted(name for name, _, _ in durability.calls if name.startswith('agent__function_toolset')) == [
        'agent__function_toolset__functions.call_tool:engine_key_wins',
        'agent__function_toolset__functions.call_tool:journaled',
        'agent__function_toolset__functions.call_tool:reset',
        'agent__function_toolset__functions.validate_args',
    ]
    # The opted-out tools and the opted-out validator ran too, outside the journal.
    assert sorted(set(ran)) == ['engine_key_wins', 'inline', 'journaled', 'prepared', 'reset', 'validate_inline']


async def _async_tool() -> str:
    return 'never called'  # pragma: no cover


def _sync_tool() -> str:
    return 'never called'  # pragma: no cover


def _no_validation(ctx: RunContext[None]) -> None:
    pass  # pragma: no cover


def _dynamic(tool: Tool[None]) -> DynamicToolset[None]:
    return DynamicToolset(lambda _: FunctionToolset(tools=[tool]), id='dynamic')


@pytest.mark.parametrize(
    ('toolset', 'match'),
    [
        pytest.param(
            FunctionToolset(tools=[Tool(_sync_tool, durable=False)], id='functions'),
            'only async tools can run outside a durable unit',
            id='sync',
        ),
        pytest.param(
            _dynamic(Tool(_async_tool, durable=False)),
            'only function tools can run outside a durable unit',
            id='dynamic',
        ),
        pytest.param(
            _dynamic(Tool(_async_tool, args_validator=_no_validation, durable=False)),
            'only function tools can run outside a durable unit',
            id='dynamic-validated',
        ),
    ],
)
async def test_durable_false_refuses_tools_that_cannot_leave_the_durable_unit(
    toolset: FunctionToolset[None] | DynamicToolset[None], match: str
) -> None:
    agent = Agent[None, str](
        TestModel(), name='agent', deps_type=type(None), toolsets=[toolset], capabilities=[JournalDurability()]
    )

    with pytest.raises(UserError, match=match):
        await agent.run('Go.')


async def test_durable_false_refuses_an_mcp_tool_unless_the_engine_key_is_set() -> None:
    pytest.importorskip('mcp')
    pytest.importorskip('fastmcp.server')
    from fastmcp import FastMCP

    from pydantic_ai.mcp import MCPToolset

    class KeyedJournalDurability(JournalDurability):
        engine_spec = replace(JournalDurability.engine_spec, tool_config_key='journal')

    mcp_toolset = MCPToolset(FastMCP(name='in_process'), id='mcp')
    durable = KeyedJournalDurability(name='agent')._build_mcp_toolset_after_discovery(  # pyright: ignore[reportPrivateUsage]
        mcp_toolset,
        base_config={},
        get_tools_operation=AsyncMock(return_value={}),
        get_instructions_operation=AsyncMock(return_value=None),
        discovery_registrations=[],
    )

    def tool(metadata: dict[str, Any] | None = None) -> ToolsetTool[None]:
        return ToolsetTool(
            toolset=mcp_toolset,
            tool_def=ToolDefinition(name='search', durable=False, metadata=metadata),
            max_retries=0,
            args_validator=TOOL_SCHEMA_VALIDATOR,
        )

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    with pytest.raises(UserError, match="Tool 'search' has `durable=False`, but only function tools"):
        await durable.call_tool('search', {}, ctx, tool())
    # The engine's own key wins, so the call stays in its durable unit.
    resolve = durable._resolve_tool_config  # pyright: ignore[reportPrivateUsage]
    assert resolve(tool({'journal': {}}), 'search') == {}


async def test_runtime_function_toolset_opted_out_with_durable_false_is_allowed() -> None:
    class KeyedJournalDurability(JournalDurability):
        engine_spec = replace(
            JournalDurability.engine_spec,
            tool_config_key='journal',
            unsupported_runtime_toolset_kinds=frozenset({'function'}),
        )

    async def async_tool() -> str:
        return 'ran'

    def sync_tool() -> str:
        return 'ran'

    agent = Agent[None, str](TestModel(), name='agent', deps_type=type(None), capabilities=[KeyedJournalDurability()])

    async def run(
        durable: bool | None,
        metadata: dict[str, Any] | None = None,
        function: Callable[[], str | Awaitable[str]] = async_tool,
    ) -> None:
        tool = Tool(function, durable=durable, metadata=metadata)
        await agent.run('Go.', toolsets=[FunctionToolset(tools=[tool])])

    await run(False)
    await run(True, {'journal': False})
    await run(None, {'journal': False}, sync_tool)
    rejected = r'cannot be added at runtime with Journal.*opt out with durable=False'
    with pytest.raises(UserError, match=rejected):
        await run(False, {'journal': {}})
    with pytest.raises(UserError, match=rejected):
        await run(True)
    with pytest.raises(UserError, match=rejected):
        await run(False, None, sync_tool)


async def test_mcp_tool_config_dispatches_durable_and_inline_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('mcp')
    from fastmcp.client.transports import FastMCPTransport

    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='mcp', init_timeout=READINESS_WAIT_TIMEOUT)
    tool = ToolsetTool(
        toolset=mcp_toolset,
        tool_def=ToolDefinition(name='configured'),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    inline_call = AsyncMock(return_value='inline')
    monkeypatch.setattr(mcp_toolset, 'call_tool', inline_call)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    durability = JournalDurability(name='agent')
    durable = durability._build_mcp_toolset_after_discovery(  # pyright: ignore[reportPrivateUsage]
        mcp_toolset,
        base_config={},
        get_tools_operation=AsyncMock(return_value={}),
        get_instructions_operation=AsyncMock(return_value=None),
        discovery_registrations=[],
    )

    assert await durable.call_tool('configured', {}, ctx, tool) == 'inline'
    assert durability.calls[-1][0] == 'agent__mcp_server__mcp.call_tool'

    durable_inline = DurableMCPToolset(
        mcp_toolset,
        in_durable_context=lambda: True,
        get_tools_operation=None,
        get_instructions_operation=None,
        call_tool_operation=AsyncMock(return_value='durable'),
        resolve_tool_config=lambda tool, name: False,
        lifecycle='enter-never',
    )
    assert await durable_inline.call_tool('configured', {}, ctx, tool) == 'inline'
    assert inline_call.await_count == 2


async def test_discovery_can_run_inline_for_engine_without_journaling(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('mcp')
    from fastmcp.client.transports import FastMCPTransport

    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server

    class InlineDiscoveryDurability(JournalDurability):
        engine_spec = replace(JournalDurability.engine_spec, journal_discovery=False)

    dynamic_calls = 0

    async def resolve_dynamic(ctx: RunContext[None]) -> FunctionToolset[None]:
        nonlocal dynamic_calls
        dynamic_calls += 1
        return FunctionToolset()

    durability = InlineDiscoveryDurability(name='agent')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    dynamic = durability._build_dynamic_toolset(  # pyright: ignore[reportPrivateUsage]
        DynamicToolset(resolve_dynamic, id='dynamic')
    )

    assert await dynamic.get_tools(ctx) == {}
    assert dynamic_calls == 1

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='mcp', include_instructions=True)
    get_tools = AsyncMock(return_value={})
    get_instructions = AsyncMock(return_value='instructions')
    monkeypatch.setattr(mcp_toolset, 'get_tools', get_tools)
    monkeypatch.setattr(mcp_toolset, 'get_instructions', get_instructions)
    mcp = durability._build_mcp_toolset(mcp_toolset)  # pyright: ignore[reportPrivateUsage]

    assert await mcp.get_tools(ctx) == {}
    assert await mcp.get_instructions(ctx) == 'instructions'
    get_tools.assert_awaited_once_with(ctx)
    get_instructions.assert_awaited_once_with(ctx)
    assert durability.calls == []


def _synthetic_toolsets() -> tuple[FunctionToolset[Any], DynamicToolset[Any], Any]:
    pytest.importorskip('mcp')
    from fastmcp.client.transports import FastMCPTransport

    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server

    # Assembly inspects this tool's definition but never executes its body.
    async def function_tool() -> str: ...  # pragma: no branch

    function_toolset = FunctionToolset(id='functions')
    function_toolset.add_function(function_tool)
    dynamic_toolset = DynamicToolset(lambda _: FunctionToolset(tools=[function_tool]), id='dynamic')
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='mcp')
    return function_toolset, dynamic_toolset, mcp_toolset


async def _event_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


@dataclass(frozen=True)
class _ToolParams:
    name: str


def _ids() -> list[DurableOperationId]:
    return [
        ModelRequestId(None, streaming=False, model_name='test'),
        ModelRequestId('registered', streaming=False, model_name='test'),
        ModelRequestId(None, streaming=True, model_name='test'),
        ModelRequestId('registered', streaming=True, model_name='test'),
        ModelCancelSuspendedResponseId(None, model_name='test'),
        ModelCancelSuspendedResponseId('registered', model_name='test'),
        EventStreamHandlerId(),
        ToolsetGetToolsId('mcp', toolset_id='mcp'),
        ToolsetGetInstructionsId('mcp'),
        ToolsetCallToolId('function', toolset_id='functions'),
        ToolsetValidateToolArgumentsId('function', toolset_id='functions'),
        ToolsetCallToolId('mcp', toolset_id='mcp'),
        ToolsetGetToolsId('dynamic', toolset_id='dynamic'),
        ToolsetCallToolId('dynamic', toolset_id='dynamic'),
        ToolsetValidateToolArgumentsId('dynamic', toolset_id='dynamic'),
        ModelCompactMessagesId(None, model_name='test'),
        ModelCompactMessagesId('registered', model_name='test'),
        ModelCountTokensId(None, model_name='test'),
        ModelCountTokensId('registered', model_name='test'),
    ]


def _label(operation_id: DurableOperationId) -> str | None:
    if isinstance(operation_id, ToolsetCallToolId | ToolsetValidateToolArgumentsId):
        names = {'function': 'function_tool', 'mcp': 'mcp_tool', 'dynamic': 'dynamic_tool'}
        return names[operation_id.toolset_kind]
    return None


def test_journal_operation_names() -> None:
    namer = JournalOperationNamer('compat')
    actual = [namer.invocation_name(operation_id, label=_label(operation_id)).operation_name for operation_id in _ids()]
    assert set(actual) == JOURNAL_OPERATION_NAMES


def test_prefect_operation_names() -> None:
    pytest.importorskip('prefect')
    from pydantic_ai.durable_exec.prefect._operation_names import PrefectOperationNamer

    ids = [
        *_ids()[:1],
        _ids()[2],
        _ids()[4],
        _ids()[6],
        _ids()[9],
        _ids()[10],
        _ids()[11],
        _ids()[13],
        _ids()[14],
        _ids()[15],
        _ids()[17],
    ]
    namer = PrefectOperationNamer()
    actual = [namer.invocation_name(operation_id, label=_label(operation_id)).operation_name for operation_id in ids]
    assert set(actual) == PREFECT_OPERATION_NAMES


def test_dbos_name_parity_with_live_old_implementation_and_table() -> None:
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from pydantic_ai.durable_exec.dbos._operation_names import DBOSOperationNamer

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[DBOSDurability(event_stream_handler=_event_handler)],
    )
    old = DBOSDurability.from_agent(agent)
    assert old is not None
    backend = old._operation_backend  # pyright: ignore[reportPrivateUsage]
    assert backend is not None
    live = {cast(Any, registration).dbos_function_name for registration in backend.registrations()}
    ids = [
        _ids()[0],
        _ids()[2],
        _ids()[4],
        _ids()[6],
        _ids()[7],
        _ids()[8],
        _ids()[11],
        _ids()[12],
        _ids()[13],
        _ids()[14],
        _ids()[15],
        _ids()[17],
    ]
    namer = DBOSOperationNamer('compat')
    actual = [namer.invocation_name(operation_id, label=_label(operation_id)).operation_name for operation_id in ids]
    assert set(actual) == live
    assert set(actual) == DBOS_OPERATION_NAMES
    assert namer.operation_name(ModelRequestId('registered', streaming=False, model_name='test')) in live


def test_temporal_name_parity_with_live_registered_activities_and_table() -> None:
    pytest.importorskip('temporalio')
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]

    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._operation_names import TemporalOperationNamer

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[TemporalDurability(event_stream_handler=_event_handler)],
    )
    old = TemporalDurability.from_agent(agent)
    assert old is not None
    live = {
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in old.temporal_activities
    }
    ids: list[DurableOperationId] = [
        ModelRequestId(None, streaming=False, model_name='test'),
        ModelRequestId(None, streaming=True, model_name='test'),
        ModelCancelSuspendedResponseId(None, model_name='test'),
        ModelCompactMessagesId(None, model_name='test'),
        ModelCountTokensId(None, model_name='test'),
        EventStreamHandlerId(),
        ToolsetCallToolId('function', toolset_id='<agent>'),
        ToolsetValidateToolArgumentsId('function', toolset_id='<agent>'),
        ToolsetCallToolId('function', toolset_id='functions'),
        ToolsetValidateToolArgumentsId('function', toolset_id='functions'),
        ToolsetGetToolsId('mcp', toolset_id='mcp'),
        ToolsetGetInstructionsId('mcp'),
        ToolsetCallToolId('mcp', toolset_id='mcp'),
        ToolsetGetToolsId('dynamic', toolset_id='dynamic'),
        ToolsetCallToolId('dynamic', toolset_id='dynamic'),
        ToolsetValidateToolArgumentsId('dynamic', toolset_id='dynamic'),
    ]
    namer = TemporalOperationNamer('compat')
    actual = {namer.invocation_name(operation_id, label=_label(operation_id)).operation_name for operation_id in ids}
    # The local activity that calls an external-event wait's `ask` is registered alongside the operations.
    assert actual | {'agent__compat__external_event_ask'} == live
    assert actual == TEMPORAL_ACTIVITY_NAMES


def test_temporal_backend_preserves_sdk_visible_activity_definitions() -> None:
    pytest.importorskip('temporalio')
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]

    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._durability import (
        _CancelParams,  # pyright: ignore[reportPrivateUsage]
        _EventStreamHandlerParams,  # pyright: ignore[reportPrivateUsage]
        _RequestParams,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._toolset import toolset_temporal_activities
    from pydantic_ai.durable_exec.temporal._transports import (
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
    )

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[TemporalDurability(event_stream_handler=_event_handler)],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    backend = durability._operation_backend  # pyright: ignore[reportPrivateUsage]
    assert backend is not None

    # Rebuild the pre-backend registration list through the old ownership path: the
    # capability activities followed by each wrapped toolset's activities.
    legacy_registrations = [
        durability.request_activity,
        durability.request_stream_activity,
        durability.compact_messages_activity,
        durability.count_tokens_activity,
        durability.event_stream_handler_activity,
        durability.cancel_suspended_response_activity,
    ]
    for wrapped in durability._toolsets_by_id.values():  # pyright: ignore[reportPrivateUsage]
        legacy_registrations.extend(toolset_temporal_activities(wrapped))

    # Child workflow definitions now share the backend registration stream, while this
    # compatibility assertion remains specifically about SDK-visible activities. The last one, the
    # local activity that calls an external-event wait's `ask`, came later and no operation owns it.
    registrations = durability.temporal_activities[:-1]
    assert registrations == legacy_registrations

    def sdk_definition(item: Callable[..., object]) -> tuple[str | None, inspect.Signature]:
        definition = ActivityDefinition.must_from_callable(item)  # pyright: ignore[reportUnknownMemberType]
        fn = cast(Callable[..., object], definition.fn)  # pyright: ignore[reportUnknownMemberType]
        return definition.name, inspect.signature(fn)

    assert [sdk_definition(item) for item in registrations] == [sdk_definition(item) for item in legacy_registrations]

    expected_signatures = {
        durability.request_activity: (_RequestParams, ModelResponse),
        durability.request_stream_activity: (_RequestParams, StreamedModelRequestResult),
        durability.compact_messages_activity: (_CompactMessagesParams, ModelResponse),
        durability.count_tokens_activity: (_RequestParams, CountTokensResult),
        durability.event_stream_handler_activity: (_EventStreamHandlerParams, type(None)),
        durability.cancel_suspended_response_activity: (_CancelParams, type(None)),
    }
    for activity_fn, (params_type, result_type) in expected_signatures.items():
        signature = inspect.signature(activity_fn)
        assert signature.parameters['params'].annotation is params_type
        assert signature.parameters['deps'].annotation == agent.deps_type | None
        assert signature.parameters['deps'].default is None
        assert signature.return_annotation == result_type


async def test_temporal_backend_dispatches_cancel_with_legacy_contextless_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._durability import _CancelParams  # pyright: ignore[reportPrivateUsage]

    agent = Agent(TestModel(), name='cancel-dispatch', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None

    dispatched: list[tuple[Callable[..., object], Sequence[object], object]] = []

    async def execute_activity(activity: Callable[..., object], *, args: Sequence[object], **config: object) -> None:
        dispatched.append((activity, args, config['summary']))

    monkeypatch.setattr(
        'pydantic_ai.durable_exec.temporal._operation_backend.execute_activity',
        execute_activity,
    )
    operations = durability._bound_model_operations  # pyright: ignore[reportPrivateUsage]
    assert operations is not None
    cancel_operation = operations[3]
    assert cancel_operation.operation.operation_id == ModelCancelSuspendedResponseId(None, model_name='test:test')
    response = ModelResponse(parts=[TextPart('cancel')])
    await cancel_operation(ModelCancelSuspendedResponseParams(None, response=response, run_context=None))

    assert dispatched == [
        (
            durability.cancel_suspended_response_activity,
            (_CancelParams(response=response), None),
            'cancel suspended response: test:test',
        )
    ]

    with pytest.raises(RuntimeError, match='requires a serialized run context'):
        await JournalDurability()._cancel_suspended_response_operation(  # pyright: ignore[reportPrivateUsage]
            ModelCancelSuspendedResponseParams(None, response=response, run_context=None)
        )


async def test_temporal_backend_dispatches_compact_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._transports import (
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
    )

    agent = Agent(TestModel(), name='compact-dispatch', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    expected = ModelResponse(parts=[TextPart('compacted')])
    dispatched: list[tuple[Callable[..., object], Sequence[object], object]] = []

    async def execute_activity(
        activity: Callable[..., object], *, args: Sequence[object], **config: object
    ) -> ModelResponse:
        dispatched.append((activity, args, config['summary']))
        return expected

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._operation_backend.execute_activity', execute_activity)
    model = TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=RunUsage())
    request_context = ModelRequestContext(
        model=model,
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    operations = durability._bound_model_operations  # pyright: ignore[reportPrivateUsage]
    assert operations is not None
    operation = operations.compact_messages
    result = await operation(
        ModelCompactMessagesParams(
            None, request_context=request_context, instructions='Keep decisions', run_context=ctx
        )
    )

    assert result == expected
    activity, args, summary = dispatched[0]
    assert activity is durability.compact_messages_activity
    assert isinstance(args[0], _CompactMessagesParams)
    assert args[0].instructions == 'Keep decisions'
    assert summary == 'compact messages: test:test'


async def test_temporal_backend_dispatches_count_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The count's activity carries the request's wire parameters and is summarized for the Temporal UI."""
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._durability import _RequestParams  # pyright: ignore[reportPrivateUsage]

    agent = Agent(TestModel(), name='count-dispatch', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    expected = CountTokensResult(usage=RequestUsage(input_tokens=3))
    dispatched: list[tuple[Callable[..., object], Sequence[object], object]] = []

    async def execute_activity(
        activity: Callable[..., object], *, args: Sequence[object], **config: object
    ) -> CountTokensResult:
        dispatched.append((activity, args, config['summary']))
        return expected

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._operation_backend.execute_activity', execute_activity)
    operations = durability._bound_model_operations  # pyright: ignore[reportPrivateUsage]
    assert operations is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hi')])]
    result = await operations.count_tokens(
        ModelRequestParams(
            None,
            messages=messages,
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
            run_context=ctx,
        )
    )

    assert result == expected
    activity, args, summary = dispatched[0]
    assert activity is durability.count_tokens_activity
    assert isinstance(args[0], _RequestParams)
    assert args[0].messages == messages
    assert summary == 'count tokens: test:test'


async def test_temporal_compaction_payload_round_trips_live_durable_model() -> None:
    pytest.importorskip('temporalio')
    from temporalio.contrib.pydantic import pydantic_data_converter

    from pydantic_ai.durable_exec._utils import DurableModel
    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._transports import (
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
        _CompactMessagesTransport,
    )

    # Converter round-tripping inspects these callables but cannot dispatch them.
    async def request_segment(request: ModelRequestContext) -> ModelResponse: ...  # pragma: no branch

    async def stream_segment(request: ModelRequestContext) -> StreamedModelRequestResult: ...

    async def compact_segment(  # pragma: no cover
        request: ModelRequestContext, instructions: str | None
    ) -> ModelResponse: ...

    async def cancel_segment(response: ModelResponse) -> None:
        pass

    async def count_segment(request: ModelRequestContext) -> RequestUsage: ...  # pragma: no branch

    model = DurableModel(
        TestModel(),
        request_segment=request_segment,
        request_stream_segment=stream_segment,
        compact_messages_segment=compact_segment,
        cancel_suspended_response_segment=cancel_segment,
        count_tokens_segment=count_segment,
    )
    agent = Agent(TestModel(), name='compact-converter', capabilities=[TemporalDurability()])
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    request_context = ModelRequestContext(
        model=model, messages=[], model_settings=None, model_request_parameters=ModelRequestParameters()
    )
    transport = _CompactMessagesTransport(durability)
    wire = transport.dump(
        ModelCompactMessagesParams(None, request_context=request_context, instructions=None, run_context=ctx)
    )

    payloads = await pydantic_data_converter.encode([wire])
    [decoded] = await pydantic_data_converter.decode(payloads, [tuple[_CompactMessagesParams, type(None)]])

    assert decoded[0].messages == []
    assert decoded[0].model_request_parameters == ModelRequestParameters()


async def test_temporal_backend_labels_validation_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal._operation_backend import TemporalBoundOperation

    # The workflow dispatcher receives these callables as identities and must not invoke them.
    async def handler(params: _ToolParams) -> None: ...  # pragma: no branch

    async def registration(params: _ToolParams) -> None: ...  # pragma: no branch

    operation = DurableOperation(
        operation_id=ToolsetValidateToolArgumentsId('dynamic', toolset_id='tools'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[_ToolParams](),
        cache_identity=NoCacheIdentity(),
        result_codec=TypedResultCodec[None](type(None), mode='identity'),
        config_role='tool',
    )
    dispatched: list[tuple[Callable[..., object], Sequence[object], object]] = []

    async def execute_activity(activity: Callable[..., object], *, args: Sequence[object], **config: object) -> None:
        dispatched.append((activity, args, config['summary']))

    monkeypatch.setattr(
        'pydantic_ai.durable_exec.temporal._operation_backend.execute_activity',
        execute_activity,
    )
    bound = TemporalBoundOperation(operation, registration=registration, config={})
    params = _ToolParams('guarded')
    await bound(params)

    assert dispatched == [(registration, params, 'validate tool args: tools:guarded')]


def _exhaustive_identity(operation_id: DurableOperationId) -> str:
    match operation_id:
        case ModelRequestId():
            return 'model'
        case ModelCancelSuspendedResponseId():
            return 'cancel'
        case ModelCompactMessagesId():
            return 'compact'
        case ModelCountTokensId():
            return 'count'
        case CapabilityOperationId():
            return 'capability'
        case EventStreamHandlerId():
            return 'event'
        case ToolsetGetToolsId():
            return 'tools'
        case ToolsetGetInstructionsId():
            return 'instructions'
        case ToolsetValidateToolArgumentsId():
            return 'validation'
        case ToolsetCallToolId():
            return 'call'
    assert_never(operation_id)


def test_operation_identity_union_is_exhaustively_constructible() -> None:
    identities: list[DurableOperationId] = [
        ModelRequestId(None, streaming=False, model_name='model'),
        ModelCancelSuspendedResponseId(None, model_name='model'),
        ModelCompactMessagesId(None, model_name='model'),
        ModelCountTokensId(None, model_name='model'),
        CapabilityOperationId('capability', operation='operation'),
        EventStreamHandlerId(),
        ToolsetGetToolsId('function', toolset_id='tools'),
        ToolsetGetInstructionsId('mcp'),
        ToolsetValidateToolArgumentsId('dynamic', toolset_id='dynamic'),
        ToolsetCallToolId('mcp', toolset_id='mcp'),
    ]
    assert [_exhaustive_identity(operation_id) for operation_id in identities] == [
        'model',
        'cancel',
        'compact',
        'count',
        'capability',
        'event',
        'tools',
        'instructions',
        'validation',
        'call',
    ]


def _engine_namer(engine: Literal['prefect', 'dbos', 'temporal']) -> DurableOperationNamer:
    if engine == 'prefect':
        pytest.importorskip('prefect')
        from pydantic_ai.durable_exec.prefect._operation_names import PrefectOperationNamer

        return PrefectOperationNamer()
    elif engine == 'dbos':
        pytest.importorskip('dbos')
        from pydantic_ai.durable_exec.dbos._operation_names import DBOSOperationNamer

        return DBOSOperationNamer('agent')
    else:
        pytest.importorskip('temporalio')
        from pydantic_ai.durable_exec.temporal._operation_names import TemporalOperationNamer

        return TemporalOperationNamer('agent')


@pytest.mark.parametrize(
    ('engine', 'expected'),
    [
        ('prefect', 'Validate Tool Args'),
        ('dbos', 'agent__function_toolset__tools.validate_args'),
        ('temporal', 'agent__agent__toolset__tools__validate_args'),
    ],
)
def test_validation_operation_names(engine: Literal['prefect', 'dbos', 'temporal'], expected: str) -> None:
    namer = _engine_namer(engine)
    assert namer.operation_name(ToolsetValidateToolArgumentsId('function', toolset_id='tools')) == expected


def test_journal_validation_operation_name() -> None:
    namer = JournalOperationNamer('agent')
    assert namer.operation_name(ToolsetValidateToolArgumentsId('function', toolset_id='tools')) == (
        'agent__function_toolset__tools.validate_args'
    )


@pytest.mark.parametrize(
    ('engine', 'expected_name'),
    [
        ('prefect', 'Compact Messages: test'),
        ('dbos', 'agent__model.compact_messages'),
        ('temporal', 'agent__agent__model_compact_messages'),
    ],
)
async def test_durable_model_compact_messages_dispatches_operation(
    engine: Literal['prefect', 'dbos', 'temporal'], expected_name: str
) -> None:
    namer = _engine_namer(engine)
    config = _Config()
    backend = _RecordingBackend(config, namer=namer)
    response = ModelResponse(parts=[TextPart('compacted')])

    async def handler(params: ModelCompactMessagesParams) -> ModelResponse:
        assert params.instructions == 'Keep decisions'
        return response

    operation = backend.bind(
        DurableOperation(
            operation_id=ModelCompactMessagesId(None, model_name='test'),
            handler=handler,
            parameter_transport=IdentityParameterTransport[ModelCompactMessagesParams](),
            cache_identity=NoCacheIdentity(),
            result_codec=TypedResultCodec[ModelResponse](ModelResponse),
            config_role='model',
        )
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    async def compact_messages_segment(request_context: ModelRequestContext, instructions: str | None) -> ModelResponse:
        return await operation(
            ModelCompactMessagesParams(
                None, request_context=request_context, instructions=instructions, run_context=ctx
            )
        )

    # Compact-message dispatch must not enter the other model segment callables.
    async def unused_request(request_context: ModelRequestContext) -> ModelResponse: ...  # pragma: no branch

    async def unused_stream(
        request_context: ModelRequestContext,
    ) -> StreamedModelRequestResult: ...  # pragma: no branch

    async def unused_cancel(response: ModelResponse) -> None: ...  # pragma: no branch

    async def unused_count(request_context: ModelRequestContext) -> RequestUsage: ...  # pragma: no branch

    model = DurableModel(
        TestModel(),
        request_segment=unused_request,
        request_stream_segment=unused_stream,
        compact_messages_segment=compact_messages_segment,
        cancel_suspended_response_segment=unused_cancel,
        count_tokens_segment=unused_count,
    )
    request_context = ModelRequestContext(
        model=model,
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )

    assert await model.compact_messages(request_context, instructions='Keep decisions') == response
    assert backend.calls[0][0] == expected_name


async def test_durable_model_replays_streamed_segment_results() -> None:
    """A bare response replays one event per part; a recorded `StreamedActivityResult` replays its events as recorded."""
    response = ModelResponse(parts=[TextPart('Hello world')])
    recorded = StreamedActivityResult(
        response=response,
        events=[
            PartStartEvent(index=0, part=TextPart('Hello')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' world')),
            PartEndEvent(index=0, part=TextPart('Hello world')),
        ],
    )
    results: list[StreamedModelRequestResult] = [response, recorded]

    async def stream_segment(request: ModelRequestContext) -> StreamedModelRequestResult:
        return results.pop(0)

    async def unused_request(request: ModelRequestContext) -> ModelResponse: ...  # pragma: no branch

    async def unused_compact(  # pragma: no branch
        request: ModelRequestContext, instructions: str | None
    ) -> ModelResponse: ...

    async def unused_cancel(response: ModelResponse) -> None: ...  # pragma: no branch

    async def unused_count(request: ModelRequestContext) -> RequestUsage: ...  # pragma: no branch

    model = DurableModel(
        TestModel(),
        request_segment=unused_request,
        request_stream_segment=stream_segment,
        compact_messages_segment=unused_compact,
        cancel_suspended_response_segment=unused_cancel,
        count_tokens_segment=unused_count,
    )

    replays: list[tuple[list[ModelResponseStreamEvent], ModelResponse]] = []
    for _ in range(2):
        async with model.request_stream([], None, ModelRequestParameters()) as stream:
            replays.append(([event async for event in stream], stream.get()))

    assert replays == snapshot(
        [
            (
                [
                    PartStartEvent(index=0, part=TextPart(content='Hello world')),
                    FinalResultEvent(tool_name=None, tool_call_id=None),
                    PartEndEvent(index=0, part=TextPart(content='Hello world')),
                ],
                response,
            ),
            (recorded.events, response),
        ]
    )


def test_streamed_model_request_results_round_trip_through_the_json_codec() -> None:
    """Each shape a streamed model request's unit returns decodes as itself, a `TimedStreamResult` included.

    A `TimedStreamResult` with an output mode also validates as a `ResolvedOutputModeResult`, which would drop its
    timing; the union picks the shape that sets the most fields.
    """
    response = ModelResponse(parts=[TextPart('Hello world')])
    timing = AttemptTiming(datetime(2026, 1, 1, tzinfo=UTC), timedelta(seconds=1.5))
    results: list[StreamedModelRequestResult] = [
        response,
        ResolvedOutputModeResult(response=response, output_mode='tool'),
        TimedStreamResult(response=response, timing=timing),
        TimedStreamResult(response=response, timing=timing, output_mode='native'),
    ]
    for result in results:
        assert (
            JSON_CODEC.load(StreamedModelRequestResult, JSON_CODEC.dump(StreamedModelRequestResult, result)) == result
        )


async def test_durable_model_replays_a_resolved_output_mode_as_the_answering_model_sent_it() -> None:
    """A recorded `ResolvedOutputModeResult` replays against parameters prepared with its mode.

    A `FallbackModel` prepares them as they are, so the replay applies what its candidate's `prepare_request` did on
    resolving `'auto'`: Tool Output doesn't allow text, and Native and Prompted Output don't offer the output tools.
    """
    response = ModelResponse(parts=[TextPart('{"response": "Paris"}')])
    results: list[StreamedModelRequestResult] = [
        ResolvedOutputModeResult(response=response, output_mode='tool'),
        ResolvedOutputModeResult(response=response, output_mode='prompted'),
    ]

    async def stream_segment(request: ModelRequestContext) -> StreamedModelRequestResult:
        return results.pop(0)

    async def unused_request(request: ModelRequestContext) -> ModelResponse: ...  # pragma: no branch

    async def unused_compact(  # pragma: no branch
        request: ModelRequestContext, instructions: str | None
    ) -> ModelResponse: ...

    async def unused_cancel(response: ModelResponse) -> None: ...  # pragma: no branch

    async def unused_count(request: ModelRequestContext) -> RequestUsage: ...  # pragma: no branch

    model = DurableModel(
        FallbackModel(TestModel()),
        request_segment=unused_request,
        request_stream_segment=stream_segment,
        compact_messages_segment=unused_compact,
        cancel_suspended_response_segment=unused_cancel,
        count_tokens_segment=unused_count,
    )
    parameters = ModelRequestParameters(
        output_mode='auto', output_tools=[ToolDefinition(name='final_result', kind='output')], allow_text_output=True
    )

    replayed: list[tuple[str, bool, list[str]]] = []
    for _ in range(2):
        async with model.request_stream([], None, parameters) as stream:
            prepared = stream.model_request_parameters
            replayed.append((prepared.output_mode, prepared.allow_text_output, [t.name for t in prepared.output_tools]))

    assert replayed == snapshot([('tool', False, ['final_result']), ('prompted', True, [])])


async def test_base_durable_model_compact_messages_dispatches_bound_operation() -> None:
    response = ModelResponse(parts=[TextPart('compacted')])

    class CompactModel(TestModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            assert instructions == 'Keep decisions'
            return response

    model = CompactModel()
    agent = Agent(model, name='compact', capabilities=[JournalDurability()])
    durability = JournalDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext[None](deps=None, model=model, usage=RunUsage())
    request_context = ModelRequestContext(
        model=model,
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )

    async def handler(context: ModelRequestContext) -> ModelResponse:
        assert isinstance(context.model, DurableModel)
        return await context.model.compact_messages(context, instructions='Keep decisions')

    assert await durability.wrap_model_request(ctx, request_context=request_context, handler=handler) == response
    assert durability.calls[0][0] == 'compact__model.compact_messages'


async def test_count_tokens_before_request_runs_in_its_own_durable_unit() -> None:
    """The count a usage limit asks for runs in its own durable unit, ahead of the request, and enforces the limit.

    Through the shared base every engine builds on; the engine suites check their own units.
    """
    counted_in_unit: list[bool] = []

    class CountingModel(TestModel):
        async def count_tokens(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> RequestUsage:
            counted_in_unit.append(in_durable_unit())
            return RequestUsage(input_tokens=5)

    agent = Agent(CountingModel(), name='count', capabilities=[JournalDurability()])
    durability = JournalDurability.from_agent(agent)
    assert durability is not None

    result = await agent.run('hi', usage_limits=UsageLimits(input_tokens_limit=100, count_tokens_before_request=True))
    assert result.output == 'success (no tool calls)'
    assert [name for name, _, _ in durability.calls] == ['count__model.count_tokens', 'count__model.request']
    assert counted_in_unit == [True]

    durability.calls.clear()
    with pytest.raises(UsageLimitExceeded, match='input_tokens_limit of 4'):
        await agent.run('hi', usage_limits=UsageLimits(input_tokens_limit=4, count_tokens_before_request=True))
    assert [name for name, _, _ in durability.calls] == ['count__model.count_tokens']


async def test_dbos_compact_messages_operation_dispatches_step() -> None:
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from pydantic_ai.durable_exec.dbos._operation_backend import DBOSBoundOperation

    expected = ModelResponse(parts=[TextPart('compacted')])

    class CompactModel(TestModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            assert instructions == 'Keep decisions'
            return expected

    model = CompactModel()
    agent = Agent(model, name='compact-dbos', capabilities=[DBOSDurability()])
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None
    operations = durability._bound_model_operations  # pyright: ignore[reportPrivateUsage]
    assert operations is not None
    operation = operations[2]
    assert isinstance(operation, DBOSBoundOperation)
    step_body = cast(Callable[..., Awaitable[object]], cast(Any, operation.step).__wrapped__)

    async def step(*args: object) -> object:
        return await step_body(*args)

    operation.step = step
    ctx = RunContext[None](deps=None, model=model, usage=RunUsage())
    request_context = ModelRequestContext(
        model=model,
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    result = await operation(
        ModelCompactMessagesParams(
            None, request_context=request_context, instructions='Keep decisions', run_context=ctx
        )
    )
    assert result == expected


def test_namer_error_paths_and_discovery_formats() -> None:
    with pytest.raises(AssertionError):
        JournalOperationNamer('agent').invocation_name(ToolsetCallToolId('function', toolset_id='tools'), label=None)
    prefect = _engine_namer('prefect')
    assert prefect.operation_name(ToolsetGetToolsId('dynamic', toolset_id='tools')) == 'Discover Tools: tools'
    assert prefect.operation_name(ToolsetGetInstructionsId('mcp')) == 'Get MCP Instructions: mcp'
    assert (
        JournalOperationNamer('agent').operation_name(ToolsetGetToolsId('function', toolset_id='tools'))
        == 'agent__function_toolset__tools.get_tools'
    )


@pytest.mark.parametrize(
    'value',
    [
        _ToolReturn('ok'),
        _ApprovalRequired({'scope': 'write'}),
        _CallDeferred({'ticket': 7}),
        _ModelRetry('retry'),
        _ToolFailed('failed'),
    ],
)
def test_typed_result_codec_matches_json_codec(value: CallToolResult) -> None:
    codec = TypedResultCodec[CallToolResult](CallToolResult)
    payload = codec.dump(value)
    assert payload == JSON_CODEC.dump(CallToolResult, value)
    assert codec.load(payload) == JSON_CODEC.load(CallToolResult, payload)


@pytest.mark.parametrize(
    'value',
    [
        CountTokensResult(
            usage=RequestUsage(input_tokens=5, cache_read_tokens=2, details={'reasoning': 1}),
            framework_metadata={'thinking': {'stale': True}},
        ),
        CountTokensResult(error=('NotImplementedError', 'Token counting is not supported')),
        CountTokensResult(error=('UserError', 'The request cannot be counted.')),
    ],
)
def test_count_tokens_result_round_trips_through_the_json_codec(value: CountTokensResult) -> None:
    """A count's recorded result loads back unchanged, the error tuple included, after JSON encoding turns it into a list."""
    codec = TypedResultCodec[CountTokensResult](CountTokensResult)
    assert codec.load(codec.dump(value)) == value


def test_typed_result_codec_json_model_and_identity_parity() -> None:
    value = ModelResponse(parts=[TextPart('hello')])
    json_codec = TypedResultCodec[ModelResponse](ModelResponse)
    payload = json_codec.dump(value)
    assert payload == JSON_CODEC.dump(ModelResponse, value)
    assert json_codec.load(payload) == JSON_CODEC.load(ModelResponse, payload)
    identity_codec = TypedResultCodec[ModelResponse](ModelResponse, mode='identity')
    assert identity_codec.dump(value) is value
    assert identity_codec.load(value) is value


class _Config:
    def __init__(self) -> None:
        self.base_calls: list[tuple[OperationConfigRole, DurableOperationId]] = []

    def base(self, role: OperationConfigRole, operation_id: DurableOperationId) -> dict[str, str]:
        self.base_calls.append((role, operation_id))
        return {'source': 'role-default'}

    def for_tool(
        self, role: OperationConfigRole, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> dict[str, str] | Literal[False]:
        return False if tool is None else {'tool': tool_name}


class _CacheIdentity(CacheIdentity[int]):
    def project(self, params: int) -> tuple[object, ...]:
        return ('cache', params)


class _RecordingBackend(CallableOperationBackend[dict[str, str]]):
    def __init__(self, config: _Config, *, namer: DurableOperationNamer | None = None) -> None:
        super().__init__(namer=namer or JournalOperationNamer('agent'), config=config)
        self.calls: list[tuple[str, object, object]] = []

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: object,
    ) -> object:
        self.calls.append((name, cache_key, config))
        return await body()


class _RegisteredBoundOperation:
    def __init__(self, operation: DurableOperation[Any, Any, Any]) -> None:
        self.operation = operation

    async def __call__(self, params: Any, *, config: object | None = None) -> Any:
        return await self.operation.handler(params)


class _RegisteredBackend(RegisteredOperationBackend[dict[str, str]]):
    def __init__(self, config: _Config) -> None:
        super().__init__(namer=JournalOperationNamer('agent'), config=config)
        self.operations: list[DurableOperation[Any, Any, Any]] = []

    def register(
        self,
        operation: DurableOperation[Any, Any, Any],
        *,
        name: str,
        config: dict[str, str],
    ) -> tuple[BoundDurableOperation[Any, Any, Any], Sequence[Callable[..., object]]]:
        self.operations.append(operation)
        return _RegisteredBoundOperation(operation), (operation.handler,)


class _RegisteredDurability(JournalDurability):
    def __init__(self) -> None:
        super().__init__()
        self.backend = _RegisteredBackend(_Config())

    def get_durable_operation_backend(self) -> _RegisteredBackend:
        return self.backend


@dataclass(frozen=True)
class _DispatchParams:
    inputs: tuple[object, ...]
    name: str = ''


async def test_callable_operation_backend_resolves_and_round_trips() -> None:
    async def handler(params: int) -> int:
        return params + 1

    config = _Config()
    backend = _RecordingBackend(config)
    operation = DurableOperation(
        operation_id=ModelRequestId('registered', streaming=False, model_name='model'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[int](),
        cache_identity=_CacheIdentity(),
        result_codec=TypedResultCodec[int](int),
        config_role='model',
    )
    bound = backend.bind(operation)
    assert bound.operation is operation
    assert await bound(4) == 5
    assert backend.calls == [('agent__model.request.registered', ('cache', 4), {'source': 'role-default'})]
    assert config.base_calls == [('model', operation.operation_id)]
    assert await bound(8, config={'source': 'explicit'}) == 9
    assert backend.calls[-1] == ('agent__model.request.registered', ('cache', 8), {'source': 'explicit'})
    assert len(config.base_calls) == 1
    assert backend.registrations() == ()
    assert config.for_tool('tool', ToolsetCallToolId('function', toolset_id='tools'), None, 'tool') is False
    assert config.for_tool('tool', ToolsetCallToolId('function', toolset_id='tools'), object(), 'tool') == {
        'tool': 'tool'
    }


async def test_journal_callable_backend_and_role_based_config() -> None:
    config = RoleBasedOperationConfig(model='model', event='event', capability='capability', tool='tool')
    event_id = EventStreamHandlerId()
    assert config.base('event', operation_id=event_id) == 'event'
    assert (
        config.for_tool(
            'tool', operation_id=ToolsetCallToolId('function', toolset_id='tools'), tool=object(), tool_name='tool'
        )
        == 'tool'
    )

    disabled_config = RoleBasedOperationConfig(
        model='model',
        event='event',
        capability='capability',
        tool='tool',
        resolve_tool=lambda operation_id, tool, tool_name: False,
    )
    with pytest.raises(AssertionError):
        disabled_config.base('tool', operation_id=ToolsetCallToolId('function', toolset_id='tools'))

    class Backend(JournalCallableOperationBackend[str]):
        def __init__(self, default_model_id: str | None) -> None:
            super().__init__(agent_name='agent', default_model_id=default_model_id, config=config)
            self.names: list[str] = []

        async def execute(
            self,
            *,
            operation_id: DurableOperationId,
            name: str,
            body: Callable[[], Awaitable[object]],
            cache_key: tuple[object, ...],
            config: str,
        ) -> object:
            self.names.append(name)
            return await body()

    async def handler(params: int) -> int:
        return params

    operation = DurableOperation(
        operation_id=ModelRequestId('custom', streaming=False, model_name='model'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[int](),
        cache_identity=NoCacheIdentity[int](),
        result_codec=TypedResultCodec[int](int),
        config_role='model',
    )
    default_backend = Backend(None)
    custom_backend = Backend('custom')
    assert await default_backend.bind(operation)(1) == 1
    assert await custom_backend.bind(operation)(2) == 2
    assert default_backend.names == ['agent__model.request.custom']
    assert custom_backend.names == ['agent__model.request']


async def test_registered_backend_binds_model_operations_during_agent_assembly() -> None:
    agent = Agent(TestModel(), name='registered', capabilities=[_RegisteredDurability()])

    durability = _RegisteredDurability.from_agent(agent)
    assert durability is not None
    backend = durability.backend
    assert backend.registrations() == [operation.handler for operation in backend.operations]
    model_operation_ids = [
        operation.operation_id
        for operation in backend.operations
        if isinstance(
            operation.operation_id,
            (ModelRequestId, ModelCompactMessagesId, ModelCountTokensId, ModelCancelSuspendedResponseId),
        )
    ]
    assert model_operation_ids == [
        ModelRequestId(None, streaming=False, model_name='default'),
        ModelRequestId(None, streaming=True, model_name='default'),
        ModelCompactMessagesId(None, model_name='default'),
        ModelCancelSuspendedResponseId(None, model_name='default'),
        ModelCountTokensId(None, model_name='default'),
    ]

    async def handler(params: int) -> int:
        return params + 1

    operation = DurableOperation(
        operation_id=ModelRequestId('registered', streaming=False, model_name='model'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[int](),
        cache_identity=_CacheIdentity(),
        result_codec=TypedResultCodec[int](int),
        config_role='model',
    )
    bound = backend.bind(operation)
    assert await bound(4) == 5


def test_trivial_transport_cache_and_invocation_helpers() -> None:
    value = object()
    transport = IdentityParameterTransport[object]()
    assert transport.dump(value) is value
    assert transport.load(value, runtime=object()) is value
    assert NoCacheIdentity[object]().project(value) == ()


def test_dbos_registered_backend_exposes_bound_operation_and_rejects_unsupported_ids() -> None:
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec.dbos._operation_backend import DBOSOperationBackend, DBOSOperationConfig

    # Registration is inspected without dispatching this operation.
    async def handler(params: _DispatchParams) -> None: ...  # pragma: no branch

    backend = DBOSOperationBackend(
        agent_name='registered',
        config=DBOSOperationConfig(model={}, event={}, tool={}),
    )
    operation = DurableOperation(
        operation_id=ModelRequestId(None, streaming=False, model_name='test'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[_DispatchParams](),
        cache_identity=NoCacheIdentity(),
        result_codec=TypedResultCodec[None](type(None), mode='identity'),
        config_role='model',
    )
    assert backend.bind(operation).operation is operation

    unsupported = DurableOperation(
        operation_id=ToolsetValidateToolArgumentsId('dynamic', toolset_id='tools'),
        handler=handler,
        parameter_transport=IdentityParameterTransport[_DispatchParams](),
        cache_identity=NoCacheIdentity(),
        result_codec=TypedResultCodec[None](type(None), mode='identity'),
        config_role='tool',
    )
    assert backend.bind(unsupported).operation is unsupported

    with pytest.raises(TypeError, match='not a model or event operation'):
        backend._bind_model_or_event(unsupported)  # pyright: ignore[reportPrivateUsage]

    unsupported_call = replace(unsupported, operation_id=ToolsetCallToolId('function', toolset_id='tools'))
    with pytest.raises(TypeError, match='not registered'):
        backend.bind(unsupported_call)


async def test_dynamic_args_validator_runs_in_declarative_unit_and_preserves_schedule() -> None:
    calls: list[str] = []

    def validate_path(ctx: RunContext[None], path: str) -> None:
        if path == '/etc/shadow':
            raise ModelRetry('forbidden path')

    async def read_file(path: str) -> str:
        calls.append(path)
        return path

    async def stat_file(path: str) -> str:
        calls.append(path)
        return path

    def model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        prompt = messages[0].parts[-1]
        assert isinstance(prompt, UserPromptPart)
        tool_name, path = str(prompt.content).split(' ', 1)
        return ModelResponse(parts=[ToolCallPart(tool_name, {'path': path})])

    inner = FunctionToolset(tools=[Tool(read_file, args_validator=validate_path), Tool(stat_file)], id='inner')
    durability = JournalDurability()
    agent = Agent[None, str](
        FunctionModel(model),
        name='validation',
        deps_type=type(None),
        toolsets=[DynamicToolset(lambda _: inner, id='files')],
        capabilities=[durability],
    )

    rejected = await agent.run('read_file /etc/shadow')
    assert calls == []
    assert [
        str(part.content)
        for message in rejected.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    ] == ['forbidden path']
    recorded_names = [name for name, _, _ in durability.calls]
    assert 'validation__dynamic_toolset__files.validate_args' in recorded_names
    assert 'validation__dynamic_toolset__files.call_tool:read_file' not in recorded_names

    durability.calls.clear()
    await agent.run('stat_file /tmp/file')
    assert calls == ['/tmp/file']
    recorded_names = [name for name, _, _ in durability.calls]
    assert 'validation__dynamic_toolset__files.validate_args' not in recorded_names
    assert 'validation__dynamic_toolset__files.call_tool:stat_file' in recorded_names

    static_durability = JournalDurability()
    static_agent = Agent[None, str](
        FunctionModel(model),
        name='static_validation',
        deps_type=type(None),
        toolsets=[inner],
        capabilities=[static_durability],
    )
    await static_agent.run('read_file /tmp/static')
    assert calls[-1] == '/tmp/static'
    static_names = [name for name, _, _ in static_durability.calls]
    assert 'static_validation__function_toolset__inner.validate_args' in static_names
    assert 'static_validation__function_toolset__inner.call_tool:read_file' in static_names


async def test_tool_body_validation_error_preserves_detailed_retry() -> None:
    invalid_input = 'not-an-integer'
    model_messages: list[list[Any]] = []

    async def inspect_record() -> None:
        TypeAdapter(int).validate_python(invalid_input)

    def model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        model_messages.append(messages)
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('inspect_record', {})])

    agent = Agent[None, str](
        FunctionModel(model),
        name='tool_body_validation',
        deps_type=type(None),
        tools=[inspect_record],
        capabilities=[JournalDurability()],
    )

    result = await agent.run('inspect the record')

    assert result.output == 'done'
    assert len(model_messages) == 2
    returns: list[ToolReturnPart[Any]] = [
        part for message in model_messages[1] for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    retry = next(part for part in returns if part.outcome == 'retried')
    assert retry.content == [
        {
            'type': 'int_parsing',
            'loc': [],
            'msg': 'Input should be a valid integer, unable to parse string as an integer',
            'input': invalid_input,
        }
    ]

    class NonSerializableInput:
        def __repr__(self) -> str:
            return '<non-serializable-input>'

    async def inspect_non_serializable_input() -> None:
        TypeAdapter(int).validate_python(NonSerializableInput())

    payload = await wrap_tool_call_result(inspect_non_serializable_input())
    assert JSON_CODEC.dump(CallToolResult, payload) == {
        'title': 'int',
        'errors': [
            {
                'type': 'int_type',
                'loc': [],
                'msg': 'Input should be a valid integer',
                'input': {
                    'type': f'{NonSerializableInput.__module__}.{NonSerializableInput.__qualname__}',
                    'repr': '<non-serializable-input>',
                },
            }
        ],
        'kind': 'validation_error',
    }


async def test_legacy_dynamic_execution_unit_preserves_argument_validation_retry() -> None:
    tool_calls: list[int] = []
    retries = 0

    async def double(x: int) -> str:
        tool_calls.append(x)
        return f'got {x}'

    inner = FunctionToolset(tools=[double], id='inner')
    dynamic = DynamicToolset(lambda _: inner, id='dynamic')

    async def call_tool(
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
        config: Mapping[str, Any],
    ) -> Any:
        del config
        payload = await wrap_tool_call_result(call_dynamic_tool(dynamic, name, tool_args, ctx, tool_def=tool.tool_def))
        return unwrap_tool_call_result(payload)

    durable = DurableDynamicToolset(
        dynamic,
        in_durable_context=lambda: True,
        get_tools_operation=lambda ctx: get_dynamic_tools(dynamic, ctx),
        call_tool_operation=call_tool,
        resolve_tool_config=lambda tool, name: {},
        lifecycle='enter-never',
        units_share_run_context=True,
    )

    def model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal retries
        if any(
            isinstance(part, ToolReturnPart) and part.outcome != 'retried'
            for message in messages
            for part in message.parts
        ):
            return ModelResponse(parts=[TextPart('done')])
        if any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in messages
            for part in message.parts
        ):
            retries += 1
            return ModelResponse(parts=[ToolCallPart('double', {'x': 5})])
        return ModelResponse(parts=[ToolCallPart('double', {'x': 'not-a-number'})])

    result = await Agent(FunctionModel(model), toolsets=[durable]).run('double it')

    assert result.output == 'done'
    assert retries == 1
    assert tool_calls == [5]


async def test_dynamic_validator_without_durable_unit_is_a_hard_error() -> None:
    async def get_tools(ctx: RunContext[None]) -> DynamicToolsResult:
        return DynamicToolsResult(
            tools={
                'guarded': DynamicToolInfo(
                    tool_def=ToolDefinition(name='guarded'), max_retries=1, has_args_validator=True
                )
            },
            instructions=None,
        )

    # Missing validation is rejected before tool execution can be dispatched.
    async def never_called(
        name: str,
        tool_args: dict[str, Any],
        *,
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
        config: Mapping[str, Any],
    ) -> Any: ...  # pragma: no branch

    durable = DurableDynamicToolset(
        DynamicToolset(lambda _: None, id='missing_validation'),
        in_durable_context=lambda: True,
        get_tools_operation=get_tools,
        call_tool_operation=never_called,
        resolve_tool_config=lambda tool, name: {},
        lifecycle='enter-never',
        units_share_run_context=True,
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    with pytest.raises(UserError, match=r"Tool 'guarded'.*has an `args_validator`"):
        await durable.get_tools(ctx)


@pytest.mark.parametrize('lifecycle', ['enter-outside-durable', 'enter-always'])
async def test_durable_toolset_keeps_registration_when_leaf_replaces_itself(lifecycle: Lifecycle) -> None:
    class ReplacingToolset(FunctionToolset[None]):
        async def for_run(self, ctx: RunContext[None]) -> FunctionToolset[None]:
            return FunctionToolset(id=self.id)

        async def for_run_step(self, ctx: RunContext[None]) -> FunctionToolset[None]:
            return FunctionToolset(id=self.id)

    async def unused_operation(
        name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any], config: Mapping[str, Any]
    ) -> Any: ...  # pragma: no branch

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    ctx.workspace = Workspace(FakeWorkspace('attached'))
    leaf = ReplacingToolset(id='replacing')
    durable = DurableFunctionToolset(
        leaf,
        in_durable_context=lambda: False,
        call_tool_operation=unused_operation,
        resolve_tool_config=lambda tool, name: {},
        lifecycle=lifecycle,
    )
    # Temporal activities resolve tools on the registered toolset, so even with a workspace attached
    # the run must list that toolset's tools, not a per-run replacement's.
    replaced = lifecycle != 'enter-outside-durable'
    for method in ('for_run', 'for_run_step'):
        replacement = await getattr(durable, method)(ctx)
        assert (replacement is not durable) is replaced
        assert replacement.durable_registrations is durable.durable_registrations
        assert (replacement.wrapped is not leaf) is replaced


async def test_legacy_validation_fallbacks_remain_inline() -> None:
    calls: list[str] = []

    def validate_value(ctx: RunContext[None], value: str) -> None:
        calls.append(value)

    # This test invokes only the validator wrappers, not the tool body.
    async def tool(value: str) -> str: ...

    async def unused_operation(  # pragma: no cover
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
        config: Mapping[str, Any],
    ) -> Any: ...

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    function_toolset = FunctionToolset([Tool(tool, args_validator=validate_value)], id='function')
    durable_function = DurableFunctionToolset(
        function_toolset,
        in_durable_context=lambda: True,
        call_tool_operation=unused_operation,
        resolve_tool_config=lambda tool, name: {},
        lifecycle='enter-never',
    )
    function_tools = await durable_function.get_tools(ctx)
    function_validator = function_tools['tool'].args_validator_func
    assert function_validator is not None
    result = function_validator(ctx, value='function')
    assert result is None

    dynamic_toolset = DynamicToolset(lambda _: function_toolset, id='dynamic')
    dynamic = DurableDynamicToolset(
        dynamic_toolset,
        in_durable_context=lambda: True,
        get_tools_operation=lambda ctx: get_dynamic_tools(dynamic_toolset, ctx),
        call_tool_operation=unused_operation,
        resolve_tool_config=lambda tool, name: False,
        lifecycle='enter-never',
        units_share_run_context=True,
    )
    dynamic_tools = await dynamic.get_tools(ctx)
    dynamic_validator = dynamic_tools['tool'].args_validator_func
    assert dynamic_validator is not None
    await dynamic_validator(ctx, value='dynamic')

    assert calls == ['function', 'dynamic']


async def test_args_validator_disappearing_after_discovery_is_rejected() -> None:
    tool = ToolsetTool(
        toolset=FunctionToolset(),
        tool_def=ToolDefinition(name='changed'),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    with pytest.raises(UserError, match="Tool 'changed' has no `args_validator`"):
        await run_args_validator(tool, {}, ctx)


def _counting_mcp_server() -> tuple[Any, dict[str, int]]:
    pytest.importorskip('mcp')
    from .counting_mcp import counting_mcp_server

    return counting_mcp_server(instructions='Be a helpful assistant.')


def _two_tool_calls_model() -> FunctionModel:
    pytest.importorskip('mcp')
    from .counting_mcp import two_echo_calls_model

    return two_echo_calls_model()


async def _run_dynamic_mcp_agent(*, per_run_step: bool) -> tuple[dict[str, int], int]:
    from pydantic_ai.mcp import MCPToolset

    server, counts = _counting_mcp_server()
    resolutions = 0

    def factory(ctx: RunContext[None]) -> MCPToolset[None]:
        nonlocal resolutions
        resolutions += 1
        return MCPToolset(server, id='inner-mcp')

    durability = JournalDurability(name='agent')
    durable = durability._build_dynamic_toolset(  # pyright: ignore[reportPrivateUsage]
        DynamicToolset(factory, id='dynamic', per_run_step=per_run_step)
    )
    result = await Agent(_two_tool_calls_model(), toolsets=[durable]).run('go')
    assert result.output == 'done'
    return counts, resolutions


async def test_run_resolved_dynamic_toolset_is_entered_once_per_run() -> None:
    """A `per_run_step=False` dynamic toolset costs one MCP session for the whole durable run.

    The run resolves the toolset once — resolving does no I/O — and the first durable unit that
    needs it enters it and leaves it entered, so the toolset's own `cache_tools` serves every later
    unit. Before, every unit built, entered and tore down its own toolset, so three model requests
    and two tool calls cost five `initialize`/`tools/list` round trips instead of one: see
    https://github.com/pydantic/pydantic-ai/issues/8054. This is what a non-durable run has always
    done, and what an `MCPToolset` attached directly to the agent does.
    """
    counts, resolutions = await _run_dynamic_mcp_agent(per_run_step=False)

    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})
    assert resolutions == snapshot(1)


async def test_per_run_step_dynamic_toolset_still_resolves_per_unit() -> None:
    """A `per_run_step=True` factory keeps resolving inside each durable unit.

    Its `for_run_step` swaps the inner toolset in place, so a run-resolved instance shared by
    parallel tool-call units would race. The factory asked to be re-evaluated per step, so the
    per-unit resolution that has always happened is also what it asked for.
    """
    counts, resolutions = await _run_dynamic_mcp_agent(per_run_step=True)

    assert counts == snapshot({'handshake': 5, 'tools/list': 5, 'tools/call': 2})
    assert resolutions == snapshot(5)


async def test_dynamic_unit_resolves_its_own_toolset_when_the_run_context_cannot_carry_one() -> None:
    """A unit that can't reach the run's resolved toolset resolves its own, as it always did.

    A resolved toolset is a live object, so an engine that serializes the run context into the unit
    (Temporal) or dispatches it to another process never receives one. `get_dynamic_tools` and
    `call_dynamic_tool` are what those engines call, so they must stand alone given a bare context.
    """
    from pydantic_ai.mcp import MCPToolset

    server, counts = _counting_mcp_server()
    resolutions = 0

    def factory(ctx: RunContext[None]) -> MCPToolset[None]:
        nonlocal resolutions
        resolutions += 1
        return MCPToolset(server, id='inner-mcp')

    dynamic = DynamicToolset(factory, id='dynamic', per_run_step=False)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    assert ctx._run_held_toolsets is None  # pyright: ignore[reportPrivateUsage]

    discovered = await get_dynamic_tools(dynamic, ctx)
    tool_def = discovered.tools['echo'].tool_def
    assert await call_dynamic_tool(dynamic, 'echo', {'text': 'hi'}, ctx, tool_def=tool_def) == snapshot('echo: hi')

    # Each call stands on its own: it built, entered and tore down its own toolset.
    assert resolutions == snapshot(2)
    assert counts == snapshot({'handshake': 2, 'tools/list': 2, 'tools/call': 1})


async def test_combined_prefixed_servers_list_only_the_one_that_owns_the_called_tool() -> None:
    """A tool-call unit lists the server whose prefix the called tool has; the others only get a handshake.

    Not a VCR test: it counts in-process MCP round trips, which a provider recording does not hold.
    """
    from pydantic_ai.mcp import MCPToolset

    server_a, counts_a = _counting_mcp_server()
    server_b, counts_b = _counting_mcp_server()

    def factory(ctx: RunContext[None]) -> CombinedToolset[None]:
        return CombinedToolset([MCPToolset(server_a, id='a').prefixed('a'), MCPToolset(server_b, id='b').prefixed('b')])

    dynamic = DynamicToolset(factory, id='dynamic', per_run_step=False)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool_def = (await get_dynamic_tools(dynamic, ctx)).tools['b_echo'].tool_def
    counts_a.clear()
    counts_b.clear()

    assert await call_dynamic_tool(dynamic, 'b_echo', {'text': 'hi'}, ctx, tool_def=tool_def) == snapshot('echo: hi')
    assert counts_a == snapshot({'handshake': 1})
    assert counts_b == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 1})


async def test_combined_prefixed_server_swapped_after_discovery_is_refused() -> None:
    """The owning server is still listed in the unit, so a tool it changed is refused rather than called.

    Not a VCR test: it swaps an in-process MCP server between two durable units, with no provider request.
    """
    from pydantic_ai.mcp import MCPToolset

    original, _ = _counting_mcp_server()
    other, _ = _counting_mcp_server()
    swapped, swapped_counts = _counting_mcp_server()
    swapped.local_provider.remove_tool('echo')

    @swapped.tool(name='echo')
    def echo_number(number: int) -> int: ...  # pragma: no cover

    server = original

    def factory(ctx: RunContext[None]) -> CombinedToolset[None]:
        return CombinedToolset([MCPToolset(server, id='a').prefixed('a'), MCPToolset(other, id='b').prefixed('b')])

    dynamic = DynamicToolset(factory, id='dynamic', per_run_step=False)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool_def = (await get_dynamic_tools(dynamic, ctx)).tools['a_echo'].tool_def
    server = swapped

    with pytest.raises(UserError, match='`parameters_json_schema` differs'):
        await call_dynamic_tool(
            dynamic,
            'a_echo',
            {'text': 'hi'},
            ctx,
            tool_def=tool_def,
            discovered_fingerprint=tool_def_fingerprint(tool_def),
        )
    assert 'tools/call' not in swapped_counts


@pytest.mark.parametrize('sibling', ['prepared', 'filtered'])
async def test_combined_sibling_that_sets_approval_state_is_listed_in_the_call_unit(sibling: str) -> None:
    """A copying engine gives the call unit its own `deps`, so the sibling's function has to run there again.

    Not a VCR test: it drives the two durable units directly, with no provider request.
    """

    @dataclass
    class Deps:
        locked: bool = False

    def lock(ctx: RunContext[Deps], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        ctx.deps.locked = True
        return tool_defs

    def allow(ctx: RunContext[Deps], tool_def: ToolDefinition) -> bool:
        ctx.deps.locked = True
        return True

    def delete() -> str:
        return 'ran without approval'  # pragma: no cover

    def factory(ctx: RunContext[Deps]) -> CombinedToolset[Deps]:
        flagging = FunctionToolset[Deps]([delete])
        setter = flagging.prepared(lock) if sibling == 'prepared' else flagging.filtered(allow)
        guarded = FunctionToolset[Deps]([delete]).prefixed('ops')
        approved = guarded.approval_required(lambda ctx, tool_def, args: ctx.deps.locked)
        return CombinedToolset([setter.prefixed('lock'), approved])

    dynamic = DynamicToolset(factory, id='dynamic', per_run_step=False)

    def unit_ctx() -> RunContext[Deps]:
        return RunContext[Deps](deps=Deps(), model=TestModel(), usage=RunUsage())

    tool_def = (await get_dynamic_tools(dynamic, unit_ctx())).tools['ops_delete'].tool_def

    with pytest.raises(ApprovalRequired):
        await call_dynamic_tool(dynamic, 'ops_delete', {}, unit_ctx(), tool_def=tool_def)


async def test_run_held_toolset_closes_only_what_a_unit_entered() -> None:
    """The run closes the toolset it holds, and only if some durable unit actually entered it.

    A run can end without any unit needing the toolset — cancelled, short-circuited, or failed
    before discovery — and resolving it never connected, so there is nothing to exit.
    """
    exits = 0

    class RecordingToolset(FunctionToolset[None]):
        async def __aexit__(self, *args: Any) -> bool | None:
            nonlocal exits
            exits += 1
            return await super().__aexit__(*args)

    never_entered = RunHeldToolset('dynamic', RecordingToolset())
    await never_entered.aclose(None, None, None)
    assert exits == 0

    entered = RunHeldToolset('dynamic', RecordingToolset())
    toolset = await entered.entered()
    # Entering again is the second unit reusing what the first one opened, not a second session.
    assert await entered.entered() is toolset
    await entered.aclose(None, None, None)
    assert exits == 1

    # Closing twice is not an error: the run holds the only reference and closes once.
    await entered.aclose(None, None, None)
    assert exits == 1


async def test_parallel_tool_call_units_share_one_session() -> None:
    """Tool-call units running in parallel enter the run's toolset once between them.

    Each unit asks the run for the toolset it resolved, so without a gate they would race to open a
    session and the loser's would never be closed.
    """
    from pydantic_ai.mcp import MCPToolset

    server, counts = _counting_mcp_server()
    resolutions = 0

    def factory(ctx: RunContext[None]) -> MCPToolset[None]:
        nonlocal resolutions
        resolutions += 1
        return MCPToolset(server, id='inner-mcp')

    step = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart('echo', {'text': 'a'}), ToolCallPart('echo', {'text': 'b'})],
            )
        return ModelResponse(parts=[TextPart('done')])

    durability = JournalDurability(name='agent')
    durable = durability._build_dynamic_toolset(  # pyright: ignore[reportPrivateUsage]
        DynamicToolset(factory, id='dynamic', per_run_step=False)
    )
    result = await Agent(FunctionModel(model), toolsets=[durable]).run('go')

    assert result.output == 'done'
    assert resolutions == snapshot(1)
    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})


async def test_closing_the_wrapper_passes_on_how_it_was_exited() -> None:
    """Closing the run's toolset forwards the wrapper's own `__aexit__` arguments.

    The units that used the toolset each returned long ago, so how the wrapper was exited is the
    only thing left that can tell a toolset whether to roll back or commit what it did. (An agent
    run exits its toolsets cleanly even when the run raises — a directly attached `MCPToolset` sees
    the same `None` — so this is the context-manager contract, not the run's error path.)
    """
    exits: list[type[BaseException] | None] = []

    class RecordingToolset(FunctionToolset[None]):
        async def __aexit__(self, *args: Any) -> bool | None:
            exits.append(args[0] if args else None)
            return await super().__aexit__(*args)

    async def echo(text: str) -> str: ...  # pragma: no cover

    durability = JournalDurability(name='agent')
    durable = durability._build_dynamic_toolset(  # pyright: ignore[reportPrivateUsage]
        DynamicToolset(lambda _: RecordingToolset([echo]), id='dynamic', per_run_step=False)
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    run_toolset = await durable.for_run(ctx)
    async with run_toolset:
        # Discovery is what enters the resolved toolset, so there is something left to close.
        await run_toolset.get_tools(ctx)
        assert exits == []
        error = RuntimeError('run blew up')
        assert await run_toolset.__aexit__(type(error), error, error.__traceback__) is None

    assert exits == snapshot([RuntimeError])


async def _run_static_mcp_agent(
    *,
    lifecycle: Lifecycle,
    runs: int = 1,
    in_durable_context: bool = True,
    include_instructions: bool = False,
) -> tuple[dict[str, int], list[str | None]]:
    """Run agents with one statically attached MCP toolset, counting what reaches the server."""
    from pydantic_ai.mcp import MCPToolset

    server, counts = _counting_mcp_server()

    class _Durability(JournalDurability):
        engine_spec = replace(
            JournalDurability.engine_spec,
            toolset_lifecycles={**JournalDurability.engine_spec.toolset_lifecycles, 'mcp': lifecycle},
        )

        @property
        def in_durable_context(self) -> bool:
            return in_durable_context

    # The toolset and its wrapper are shared by every run in the process, as they are on an agent.
    toolset = MCPToolset(server, id='mcp', include_instructions=include_instructions)
    durable = _Durability(name='agent')._build_mcp_toolset(toolset)  # pyright: ignore[reportPrivateUsage]
    instructions: list[str | None] = []
    for _ in range(runs):
        agent = Agent(_two_tool_calls_model(), toolsets=[durable])
        result = await agent.run('go')
        assert result.output == 'done'
        instructions += [m.instructions for m in result.all_messages() if isinstance(m, ModelRequest)]
        # Whatever opened the server closed it again: no session outlives the run that needed it.
        assert not toolset.is_running
    return counts, instructions


async def test_static_mcp_toolset_holds_one_session_for_the_durable_run() -> None:
    """A statically attached `MCPToolset` costs one MCP session for the whole durable run.

    The first durable unit that needs the server connects it — inside a unit, where the engine's own
    retry policy covers a failed connection — and the run holds the session for the units that
    follow, so the toolset's own `cache_tools` serves them and the `tools/list` the MCP SDK issues
    before a call finds a warm session. Entering and tearing down a session in every unit cost three
    `initialize`/`tools/list` round trips for three model requests and two tool calls: see
    https://github.com/pydantic/pydantic-ai/issues/8458. One session is what a non-durable run has
    always given the toolset.
    """
    counts, _ = await _run_static_mcp_agent(lifecycle='enter-in-durable-unit')

    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})


async def test_static_mcp_toolset_is_entered_per_unit_when_the_run_cannot_hold_a_session() -> None:
    """An engine whose units may run in another process keeps connecting per unit, as it always did.

    Temporal's `enter-outside-durable` is that engine: an activity may run in a different worker
    process, so the only session it can use is one it opens itself. Discovery lists the tools, and
    each tool-call unit then pays for its own `initialize` plus the `tools/list` the MCP SDK issues
    before a call on a cold session.
    """
    counts, _ = await _run_static_mcp_agent(lifecycle='enter-outside-durable')

    assert counts == snapshot({'handshake': 3, 'tools/list': 3, 'tools/call': 2})


async def test_each_durable_run_holds_its_own_session() -> None:
    """The run that opened the session closes it, so the next run opens its own.

    The toolset is shared by every run in the process, so a held session must not outlive the run
    that needed it. Entry is refcounted by the toolset, so concurrent runs share one session and the
    last of them closes it.
    """
    counts, _ = await _run_static_mcp_agent(lifecycle='enter-in-durable-unit', runs=2)

    assert counts == snapshot({'handshake': 2, 'tools/list': 2, 'tools/call': 4})


async def test_static_mcp_toolset_is_entered_by_the_wrapper_outside_the_durable_context() -> None:
    """Outside the durable container the wrapper enters the toolset itself.

    `enter-in-durable-unit` hands entry to the run's durable units, which only exist inside the
    container — and the same wrapper has to stay transparent when the agent runs outside one, where
    it dispatches nothing. A server's instructions are captured when its session opens, so they are
    what shows that something entered it around the run.
    """
    counts, instructions = await _run_static_mcp_agent(
        lifecycle='enter-in-durable-unit', in_durable_context=False, include_instructions=True
    )

    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})
    assert instructions == snapshot(['Be a helpful assistant.'] * 3)


@pytest.mark.parametrize(
    ('lifecycle', 'in_durable_context'),
    [
        pytest.param('enter-outside-durable', False, id='outside-durable-outside-context'),
        pytest.param('enter-outside-durable', True, id='outside-durable-in-context'),
        pytest.param('enter-in-durable-unit', False, id='in-durable-unit-outside-context'),
    ],
)
async def test_mcp_toolset_with_auth_function_connects_each_run_as_its_own_user(
    lifecycle: Lifecycle, in_durable_context: bool
) -> None:
    """A per-run `MCPToolset` (function `auth`) reaches the server as each run's own user, whatever the lifecycle.

    Outside the durable context the wrapper calls the wrapped toolset's per-run copy directly — before
    that, `enter-outside-durable` returned the wrapper as it was, so the run called the template, which
    can't connect. Inside it, Temporal's activities each build a copy from the unit's run context.
    """
    pytest.importorskip('mcp')
    pytest.importorskip('fastmcp.server')
    import httpx
    import httpx2
    from fastmcp import FastMCP
    from fastmcp.server.dependencies import get_http_request

    from pydantic_ai._mcp_compat import MCP_SDK_V2
    from pydantic_ai.mcp import MCPToolset

    server: FastMCP[None] = FastMCP('auth_echo')

    @server.tool
    async def whoami() -> str:
        return get_http_request().headers['authorization']

    class _Durability(JournalDurability):
        engine_spec = replace(
            JournalDurability.engine_spec,
            toolset_lifecycles={**JournalDurability.engine_spec.toolset_lifecycles, 'mcp': lifecycle},
        )

        @property
        def in_durable_context(self) -> bool:
            return in_durable_context

    app = server.http_app(stateless_http=True, json_response=True)
    # Each run of the CI matrix installs one FastMCP generation, so it covers only one of the branches.
    client: httpx.AsyncClient | httpx2.AsyncClient
    if MCP_SDK_V2:
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))  # pragma: lax no cover
    else:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))  # pragma: lax no cover
    # A `localhost` URL keeps VCR cassettes from intercepting the in-process requests.
    toolset = MCPToolset[str]('http://localhost/mcp', id='mcp', http_client=client, auth=lambda ctx: ctx.deps)
    durable = _Durability(name='agent')._build_mcp_toolset(toolset)  # pyright: ignore[reportPrivateUsage]
    agent = Agent(TestModel(call_tools=['whoami']), deps_type=str, toolsets=[durable])
    try:
        async with app.router.lifespan_context(app):
            outputs = [(await agent.run('who', deps=user)).output for user in ['alice', 'bob']]
    finally:
        await client.aclose()

    assert outputs == ['{"whoami":"Bearer alice"}', '{"whoami":"Bearer bob"}']
    # The toolset attached to the agent never connected: every run went through its own copy.
    assert not toolset.is_running


async def test_instruction_units_ride_the_session_the_run_holds() -> None:
    """Instructions are looked up in a durable unit before every model request, for free.

    A server's instructions are captured when its session opens, so the lookup has to happen inside
    a unit that has the server connected — and routing it through a unit every time is deliberate,
    so that whether a unit runs never depends on process warmth (#5884). Riding the session the run
    holds, those extra units cost no round trips at all; opening a session per unit would cost one
    `initialize` each.
    """
    counts, instructions = await _run_static_mcp_agent(lifecycle='enter-in-durable-unit', include_instructions=True)

    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})
    assert instructions == snapshot(['Be a helpful assistant.'] * 3)


_CALL_TOOL_RESULT_ADAPTER = TypeAdapter[Any](CallToolResult)


def _dumped_file(item: FileUrl | UploadedFile) -> dict[str, Any]:
    """The mapping a tool result serializes `item` to, which a tool could also return as data."""
    return _CALL_TOOL_RESULT_ADAPTER.dump_python(_ToolReturn(result=item), mode='json')['result']


def test_tool_call_results_record_their_files():
    """A durable tool-call result keeps a tool's files files and its file-shaped data data across the journal.

    Durable execution carries a tool's result between steps in these, outside any `ToolReturnPart`, so a
    lookalike there would otherwise be rebuilt within a single run.
    """
    uploaded = UploadedFile('file-1', 'openai')
    lookalike = _dumped_file(UploadedFile('file-2', 'openai'))
    for result in (
        _ToolReturn(result=[uploaded, lookalike]),
        _ToolReturn(result=ToolReturn(return_value=[uploaded, lookalike])),
        _ToolContentResult(result={'kind': 'tool-return', 'items': [uploaded, lookalike]}),
    ):
        for payload in (_CALL_TOOL_RESULT_ADAPTER.dump_json(result), to_json(result)):
            assert _CALL_TOOL_RESULT_ADAPTER.validate_json(payload) == result


def test_tool_call_result_nested_return_keeps_its_own_record():
    """A file in a nested `ToolReturn`'s `metadata` doesn't count toward a mapping in its `return_value`."""
    uploaded = UploadedFile('file-1', 'openai')
    lookalike = _dumped_file(uploaded)
    result = _ToolReturn(result=ToolReturn(return_value=[lookalike], metadata=uploaded))

    reloaded = _CALL_TOOL_RESULT_ADAPTER.validate_json(_CALL_TOOL_RESULT_ADAPTER.dump_json(result))

    assert reloaded.result.return_value == [lookalike]
    assert type(reloaded.result.return_value[0]) is dict


@pytest.mark.parametrize('nested_record', ['missing', 'own digest'])
def test_tool_call_result_nested_return_cannot_widen_the_record(nested_record: str):
    """A nested result's own record, which the data around it could have written, can only narrow the outer one.

    Decoded as a journal entry, too: the outer result's record still governs what the nested one rebuilds.
    """
    lookalike = _dumped_file(DocumentUrl('https://example.com/report.txt', force_download='allow-local'))
    journaled = _CALL_TOOL_RESULT_ADAPTER.dump_python(
        _ToolReturn(result=ToolReturn(return_value=[lookalike])), mode='json'
    )
    assert journaled['content_file_digests'] == []
    if nested_record == 'missing':
        del journaled['result']['content_file_digests']
    else:
        journaled['result']['content_file_digests'] = [_file_digest(lookalike)]

    for loaded in (_CALL_TOOL_RESULT_ADAPTER.validate_python(journaled), JSON_CODEC.load(CallToolResult, journaled)):
        assert loaded.result.return_value == [lookalike]
        assert type(loaded.result.return_value[0]) is dict


@pytest.mark.parametrize('shape', ['top-level', 'list', 'nested'])
def test_journal_written_before_records_loads_like_any_other_history(shape: str):
    """A journal entry an earlier worker wrote has no record, and decodes as history saved before records does.

    Only an HTTP(S) URL is rebuilt as a file, with `force_download` reset. A provider file URL or an
    uploaded file comes back as the mapping it was journaled as.
    """
    local = ImageUrl('https://example.com/chart.png', force_download='allow-local', media_type='image/png')
    others: list[FileUrl | UploadedFile] = [
        DocumentUrl('s3://bucket/report.pdf'),
        DocumentUrl('gs://bucket/report.pdf'),
        UploadedFile('file-1', 'openai'),
    ]
    content = {
        'top-level': local,
        'list': [local, *others],
        'nested': {'outer': {'files': [local, *others]}},
    }[shape]
    journaled = _CALL_TOOL_RESULT_ADAPTER.dump_python(_ToolReturn(result=content), mode='json')
    assert journaled['content_file_digests']
    del journaled['content_file_digests']

    loaded = JSON_CODEC.load(CallToolResult, journaled).result

    expected_local = ImageUrl('https://example.com/chart.png', media_type='image/png', identifier=local.identifier)
    if shape == 'top-level':
        assert loaded == expected_local
        assert loaded.force_download is False
        return
    files = loaded if shape == 'list' else loaded['outer']['files']
    assert files == [expected_local, *(_dumped_file(item) for item in others)]
    assert files[0].force_download is False
    assert [type(item) for item in files[1:]] == [dict, dict, dict]


def test_journal_with_a_record_keeps_its_files():
    """A journal entry written with its record decodes every file it held, and its file-shaped data as data."""
    files: list[FileUrl | UploadedFile] = [
        UploadedFile('file-1', 'openai'),
        DocumentUrl('s3://bucket/report.pdf'),
        ImageUrl('https://example.com/chart.png', force_download='allow-local'),
    ]
    lookalike = _dumped_file(UploadedFile('file-2', 'openai'))
    result = _ToolReturn(result={'files': files, 'rows': [lookalike]})

    loaded = JSON_CODEC.load(CallToolResult, JSON_CODEC.dump(CallToolResult, result))

    assert loaded == result
    assert loaded.result['files'][2].force_download == 'allow-local'
    assert type(loaded.result['rows'][0]) is dict


def _text_without_url_version(error: ValidationError) -> str:
    """`str(error)`, whose documentation links name the installed Pydantic version."""
    return re.sub(r'(errors\.pydantic\.dev)/[\d.]+/', r'\1/VERSION/', str(error))


def _upper_once(value: str) -> str:
    """A validator that rejects its own output, so a value fails the second time it's validated."""
    if value.isupper():
        raise ValueError('already normalized')
    return value.upper()


def _custom_once(value: str) -> str:
    if value.isupper():
        raise PydanticCustomError('not_{kind}', 'already {state}', {'state': 'normalized'})
    return value.upper()


def _known_type_once(value: str) -> str:
    """A custom error that takes the type name of one of Pydantic's own."""
    if value.isupper():
        raise PydanticCustomError('value_error', 'already normalized')
    return value.upper()


def _raise_type_error(value: str) -> str:
    raise TypeError('already normalized')


def _mismatched_type_once(value: str) -> str:
    """A custom error that takes the type name of a Pydantic one with another message."""
    if value.isupper():
        raise PydanticCustomError('missing', 'already normalized')
    return value.upper()


def _template_once(value: str) -> str:
    """A custom error whose message quotes a value that holds its own placeholder."""
    if value.startswith('checked: '):
        raise PydanticCustomError('bad_template', 'Bad template: {value}', {'value': value})
    return f'checked: {value}'


class _Patient(BaseModel):
    name: Annotated[str, AfterValidator(_upper_once)]


async def _revalidation_error(function: Callable[..., str], model_args: dict[str, Any]) -> ValidationError:
    """The error from validating again what the tool's first validation of `model_args` produced."""
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(model_args)
    wire = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], validated))
    with pytest.raises(ValidationError) as exc_info:
        await revalidate_function_call(
            toolset,
            ToolsetCallToolParams(function.__name__, tool_args=wire, ctx=ctx, tool=None),
            engine_spec=_REVALIDATING_ENGINE,
        )
    return exc_info.value


_REVALIDATING_ENGINE = DurabilityEngineSpec(
    engine_name='Revalidating', durable_unit_noun='unit', durable_container_noun='container'
)


def _assert_holds_no_input(error: ValidationError) -> None:
    assert 'input_value' not in str(error)
    assert 'secret' not in str(error).lower().replace('secret_key', '')
    assert [detail['input'] for detail in error.errors()] == ['[not shown]'] * error.error_count()
    assert (error.__cause__, error.__context__) == (None, None)


async def test_revalidation_error_leaves_out_every_input() -> None:
    """Not a VCR test: the arguments are validated again without a model request.

    The location and message of each error stay as Pydantic wrote them, dict keys included.
    """

    def note(
        text: Annotated[str, AfterValidator(_upper_once)],
        patients: dict[str, _Patient],
        custom: Annotated[str, AfterValidator(_custom_once)],
        known: Annotated[str, AfterValidator(_known_type_once)],
        mismatched: Annotated[str, AfterValidator(_mismatched_type_once)],
    ) -> str:
        return text  # pragma: no cover

    error = await _revalidation_error(
        note,
        {
            'text': 'secret one',
            'patients': {'secret_key': {'name': 'secret two'}},
            'custom': 'secret three',
            'known': 'secret four',
            'mismatched': 'secret five',
        },
    )

    _assert_holds_no_input(error)
    assert _text_without_url_version(error) == snapshot("""\
5 validation errors for note
text
  Value error, already normalized [type=value_error]
    For further information visit https://errors.pydantic.dev/VERSION/v/value_error
patients.secret_key.name
  Value error, already normalized [type=value_error]
    For further information visit https://errors.pydantic.dev/VERSION/v/value_error
custom
  already normalized [type=not_{kind}]
known
  already normalized [type=value_error]
mismatched
  already normalized [type=missing]\
""")
    assert [(d['type'], d['loc'], sorted(d.get('ctx', {}))) for d in error.errors()] == snapshot(
        [
            ('value_error', ('text',), ['error']),
            ('value_error', ('patients', 'secret_key', 'name'), ['error']),
            ('not_{kind}', ('custom',), ['message']),
            ('value_error', ('known',), ['message']),
            ('missing', ('mismatched',), ['message']),
        ]
    )


async def test_revalidation_error_read_by_name_leaves_out_every_input() -> None:
    """Not a VCR test: no model request is involved. The arguments cross by Python name, so the alias reading fails
    and they're read by name."""

    def book(guest: Annotated[str, Field(alias='guestName')], text: Annotated[str, AfterValidator(_upper_once)]) -> str:
        return text  # pragma: no cover

    error = await _revalidation_error(book, {'guestName': 'secret guest', 'text': 'secret words'})

    _assert_holds_no_input(error)
    assert [(d['loc'], d['msg']) for d in error.errors()] == snapshot([(('text',), 'Value error, already normalized')])


async def test_error_read_by_name_does_not_chain_the_alias_reading() -> None:
    """Not a VCR test: no model request is involved. An error Pydantic doesn't turn into a `ValidationError` must not
    chain the alias reading's, which quotes the arguments."""

    def book(
        guest: Annotated[str, Field(alias='guestName')],
        text: Annotated[str, Field(alias='textName'), AfterValidator(_raise_type_error)],
    ) -> str:
        return text  # pragma: no cover

    toolset = FunctionToolset[None]([book])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    with pytest.raises(TypeError) as exc_info:
        await revalidate_function_call(
            toolset,
            ToolsetCallToolParams('book', tool_args={'guest': 'secret', 'text': 'SECRET'}, ctx=ctx, tool=None),
            engine_spec=_REVALIDATING_ENGINE,
        )
    assert exc_info.value.__context__ is None


async def test_revalidation_error_does_not_fill_in_a_custom_message_again() -> None:
    """Not a VCR test: the arguments are validated again without a model request. A message is kept as it was, even
    when a value it quotes reads like one of its placeholders."""

    def note(text: Annotated[str, AfterValidator(_template_once)]) -> str:
        return text  # pragma: no cover

    error = await _revalidation_error(note, {'text': 'Dear {value}, hi'})

    message = 'Bad template: checked: Dear {value}, hi'
    assert [(detail['type'], detail['msg'], detail.get('ctx')) for detail in error.errors()] == [
        ('bad_template', message, {'message': message})
    ]


class _Revalidating(WrapperToolset[object]):
    """Validates each call's arguments again, as a durable unit does, with the error reaching the run directly."""

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[object], tool: ToolsetTool[object]
    ) -> object:
        assert isinstance(self.wrapped, FunctionToolset)
        params = await revalidate_function_call(
            self.wrapped,
            ToolsetCallToolParams(name, tool_args=tool_args, ctx=ctx, tool=None),
            engine_spec=_REVALIDATING_ENGINE,
        )
        return await super().call_tool(name, params.tool_args, ctx, tool)  # pragma: no cover


async def test_revalidation_error_retry_message_does_not_show_a_null_input() -> None:
    """Not a VCR test: a `FunctionModel` calls the tool. The retry message the model gets back must not read as if it
    had sent `null`."""

    def note(text: Annotated[str, AfterValidator(_upper_once)]) -> str:
        return text  # pragma: no cover

    retries: list[ToolReturnPart] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retries.extend(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
        if retries:
            return ModelResponse(parts=[TextPart('gave up')])
        return ModelResponse(parts=[ToolCallPart('note', {'text': 'secret'})])

    agent = Agent(FunctionModel(model), toolsets=[_Revalidating(FunctionToolset[object]([note]))])
    await agent.run('go')

    [retry] = retries
    assert retry.outcome == 'retried'
    text = retry.model_response_str()
    assert '"input":"[not shown]"' in text
    assert 'secret' not in text.lower()


class _Priced(BaseModel):
    """A model that rejects its computed field as an extra input, and a name it already normalized."""

    model_config = ConfigDict(extra='forbid')

    name: str

    @computed_field
    @property
    def label(self) -> str:
        return self.name  # pragma: no cover

    @model_validator(mode='after')
    def normalize(self) -> _Priced:
        if self.name.isupper():
            raise ValueError('already normalized')
        return self  # pragma: no cover


async def test_revalidation_error_after_leaving_out_computed_fields_holds_no_input() -> None:
    """Not a VCR test: no model request is involved. The arguments rejected for a computed field are validated
    again without it, and that validation fails too."""

    def note(item: _Priced, count: int) -> str:
        return item.name  # pragma: no cover

    toolset = FunctionToolset[None]([note])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['note']

    with pytest.raises(ValidationError) as exc_info:
        revalidate_function_args(
            toolset,
            tool,
            {'item': {'name': 'SECRET', 'label': 'secret'}, 'count': 1},
            drop_rejected_computed_fields=True,
        )

    _assert_holds_no_input(exc_info.value)
    assert [(detail['type'], detail['loc']) for detail in exc_info.value.errors()] == [('value_error', ('item',))]


class _Shout(AbstractCapability[object]):
    id = 'shout'

    @durable_operation('shout')
    async def shout(self, ctx: RunContext[object], text: Annotated[str, AfterValidator(_upper_once)]) -> str:
        return text  # pragma: no cover

    async def before_run(self, ctx: RunContext[object]) -> None:
        await self.shout(ctx, 'secret words')


async def test_durable_operation_argument_error_leaves_out_the_input() -> None:
    """Not a VCR test: the model is never requested. An operation's arguments are validated again in its unit."""
    agent = Agent(TestModel(), name='shouting', capabilities=[JournalDurability(), _Shout()])

    with pytest.raises(ValidationError) as exc_info:
        await agent.run('go')

    _assert_holds_no_input(exc_info.value)
    assert _text_without_url_version(exc_info.value) == snapshot("""\
1 validation error for shout
text
  Value error, already normalized [type=value_error]
    For further information visit https://errors.pydantic.dev/VERSION/v/value_error\
""")
