"""`HatchetDurability` against a real Hatchet engine, run embedded in the test process's machine.

One engine and one worker serve the whole module: the worker runs its tasks in a thread of this process, so the
agents, models and tools defined in `_build_app` are the ones the durable tasks and their child tasks run.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import queue
import re
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self, cast

import anyio
import pytest
from pydantic import BaseModel, ConfigDict, Json, ValidationError, computed_field

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    AgentStreamEvent,
    FinalResultEvent,
    FunctionToolResultEvent,
    ImageUrl,
    InstrumentationSettings,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseRejectedEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    TextPart,
    Tool,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._model_request_attempts import AttemptTiming, attempt_timing, mark_attempt_timing
from pydantic_ai.capabilities import (
    Capability,
    DurableTraits,
    DynamicCapability,
    Instrumentation,
    LocalWorkspace,
    ModelFallback,
    RetryOnModelErrors,
    Toolset,
    WrapModelRequestHandler,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import AbstractCapability, leaf_capabilities
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.durable_exec._utils import (
    mark_resolved_output_mode,
    mark_streamed_before_failing,
    resolved_output_mode,
    streamed_before_failing,
)
from pydantic_ai.durable_exec.conformance import Support
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    ModelServerError,
    RetryModelRequest,
    RunCancelled,
    SkipModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import StructuredOutputMode
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import DynamicToolset, FunctionToolset
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai.workspaces import (
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

from .._inline_snapshot import snapshot
from .._timeouts import READINESS_WAIT_TIMEOUT
from ..capability_cases import (
    FILE_SHAPED_DATA_KEPT,
    engine_table,
    file_shaped_data_model,
    file_shaped_data_tool,
    refusing_file_downloads,
)
from ..conftest import try_import
from ..continuation_utils import ScriptedContinuationModel, scripted_response
from .revalidation_errors import assert_holds_no_input

with try_import() as imports_successful:
    import grpc
    import tenacity
    from fastmcp.client.transports import FastMCPTransport
    from hatchet_sdk import (
        DurableContext,
        Hatchet,
        Standalone,
        TTLBasedIdempotencyConfig,
    )
    from hatchet_sdk.contracts import workflows_pb2
    from hatchet_sdk.exceptions import NonDeterminismError, TaskRunError
    from hatchet_sdk.features.streams import StreamEvent
    from hatchet_sdk.runnables.workflow import TaskRunRef
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from pydantic_ai.durable_exec._engine_support import dump_function_call_args
    from pydantic_ai.durable_exec._operation import (
        DynamicToolsetCallToolParams,
        ModelCancelSuspendedResponseParams,
        ToolsetCallToolParams,
    )
    from pydantic_ai.durable_exec.hatchet import (
        HatchetAgentRunEvents,
        HatchetDurability,
        HatchetEventStream,
        HatchetRunContext,
        _event_stream,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.hatchet._event_stream import task_event_stream_handler
    from pydantic_ai.durable_exec.hatchet._operation_backend import (
        _model_error_message,  # pyright: ignore[reportPrivateUsage]
        _rebuild_error,  # pyright: ignore[reportPrivateUsage]
        _summary_metadata,  # pyright: ignore[reportPrivateUsage]
        hatchet_task_name,
    )
    from pydantic_ai.durable_exec.hatchet._run_context import stable_capability_ids
    from pydantic_ai.durable_exec.hatchet._spec import (
        HATCHET_ENGINE_SPEC,
        _serialization_failure,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.hatchet._transports import (
        HatchetParameterTransports,
        _RequestWire,  # pyright: ignore[reportPrivateUsage]
        _sort_sets,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai_harness.repo_context import RepoContext
    from pydantic_ai_harness.system_reminders import (
        GeneratedReminder,
        LLMReminder,
        SystemReminders,
        _capability as _system_reminders_capability,
    )
    from tests.durable_exec.mcp_app_scenario import mcp_app_model, mcp_app_toolset
    from tests.mcp_server import mcp as test_mcp_server
    from tests.workspace_fakes import LoggedWorkspace

    from .hatchet_worker import (
        OutputT,
        Prompt,
        durable_event_log,
        embedded_hatchet_worker,
        finished_in_olap,
        one_run_per_prompt,
        start,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk not installed'),
    pytest.mark.xdist_group(name='hatchet'),
]


class RunOutput(BaseModel):
    output: str
    run_id: str


@dataclass
class Deps:
    city_prefix: str


class StrictDeps(BaseModel, strict=True):
    day: date


@dataclass
class Calls:
    """What the models and tools saw, in the worker that ran them."""

    model_requests: int = 0
    tools: list[str] = field(default_factory=list[str])


def _weather_model(calls: Calls, *, tool_rounds: int = 1) -> FunctionModel:
    """Call `get_weather` in `tool_rounds` rounds, then answer with what it last returned."""

    def tool_returns(messages: list[ModelMessage]) -> int:
        return sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.model_requests += 1
        if tool_returns(messages) < tool_rounds:
            return ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Paris'})])
        tool_return = messages[-1].parts[0]
        assert isinstance(tool_return, ToolReturnPart)
        return ModelResponse(parts=[TextPart(f'Answer: {tool_return.content}')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        calls.model_requests += 1
        if tool_returns(messages) < tool_rounds:
            yield {0: DeltaToolCall(name='get_weather', json_args='{"city": "Paris"}')}
            return
        for chunk in ['It is ', 'sunny.']:
            yield chunk

    return FunctionModel(respond, stream_function=stream)


@dataclass
class Scenario:
    """A durable task running an agent, what its model or tools saw, and the tasks a worker needs to serve it."""

    run: Standalone[Prompt, dict[str, Any]]
    calls: list[str]
    workflows: list[Any]
    outputs: queue.Queue[dict[str, Any]] = field(default_factory=queue.Queue[dict[str, Any]])
    """What each execution of the durable task returned, so a test can wait for a replay to finish."""


@dataclass
class StreamScenario:
    """A durable task running an agent that publishes its events, and the tasks a worker needs to serve it."""

    run: Standalone[Prompt, dict[str, Any]]
    durability: HatchetDurability[Any]
    workflows: list[Any]


@dataclass
class RetriedScenario(StreamScenario):
    """A `StreamScenario` whose tool records each attempt of the durable task that reached it."""

    attempts: list[int]


@dataclass
class ContentFlagScenario:
    """A durable task whose tool records the content flag it's handed and traces on the worker's tracer."""

    run: Standalone[Prompt, dict[str, Any]]
    workflows: list[Any]
    flags: list[bool]
    exporter: InMemorySpanExporter


@dataclass
class App:
    hatchet: Hatchet
    calls: Calls
    durability: HatchetDurability[Deps]
    streaming_durability: HatchetDurability[Any]
    failing_durability: HatchetDurability[Any]
    run_weather: Standalone[Prompt, RunOutput]
    run_streaming: Standalone[Prompt, RunOutput]
    run_failing_model: Standalone[Prompt, dict[str, str]]
    run_inline_tool: Standalone[Prompt, dict[str, bool]]
    inline_tool_contexts: list[str]
    inline_in_flight_errors: list[str]
    after_run_durability: HatchetDurability[Any]
    run_after_run_failing: Standalone[Prompt, dict[str, str]]
    unserializable: Scenario
    late_stream_failure: Scenario
    fallback: Scenario
    retrying: Scenario
    cancelling: StreamScenario
    parallel: StreamScenario
    unretryable: Scenario
    retried_run: RetriedScenario
    scenarios: dict[str, Scenario]
    streams: dict[str, StreamScenario]
    content_flags: dict[bool, ContentFlagScenario]
    cut_short: Scenario
    replay_patch: Scenario
    run_scoped_goal: Scenario
    run_scoped_goal_subclass: Scenario
    run_scoped_goal_hook: Scenario


def _build_app(hatchet: Hatchet, workspace_dir: Path) -> tuple[App, list[Any]]:
    calls = Calls()

    durability = HatchetDurability[Deps](hatchet)
    weather_agent = Agent(_weather_model(calls), name='weather', deps_type=Deps, capabilities=[durability])

    @weather_agent.tool
    async def get_weather(ctx: RunContext[Deps], city: str) -> str:
        calls.tools.append(city)
        return f'sunny in {ctx.deps.city_prefix}{city}'

    @hatchet.durable_task(name='pydantic_ai_test_weather', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def run_weather(input: Prompt, ctx: DurableContext) -> RunOutput:
        result = await weather_agent.run(input.prompt, deps=Deps(city_prefix='downtown '), timeout=60)
        return RunOutput(output=result.output, run_id=result.run_id)

    streaming_durability = HatchetDurability[Any](hatchet, event_stream=HatchetEventStream())
    streaming_agent = Agent(
        _weather_model(Calls(), tool_rounds=2), name='streaming', capabilities=[streaming_durability]
    )

    @streaming_agent.tool_plain(name='get_weather')
    async def get_weather_plain(city: str) -> str:
        return f'sunny in {city}'

    @hatchet.durable_task(name='pydantic_ai_test_streaming', input_validator=Prompt)
    async def run_streaming(input: Prompt, ctx: DurableContext) -> RunOutput:
        result = await streaming_agent.run(input.prompt)
        return RunOutput(output=result.output, run_id=result.run_id)

    def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        raise ModelHTTPError(status_code=400, model_name='rejecting', body={'error': 'bad request'})

    async def reject_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(status_code=400, model_name='rejecting', body={'error': 'bad request'})
        yield  # pragma: no cover

    failing_durability = HatchetDurability[Any](hatchet, event_stream=True)
    failing_agent = Agent(
        FunctionModel(reject, stream_function=reject_stream), name='failing', capabilities=[failing_durability]
    )

    @hatchet.durable_task(name='pydantic_ai_test_failing_model', input_validator=Prompt)
    async def run_failing_model(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        try:
            await failing_agent.run(input.prompt)
        except ModelHTTPError as error:
            return {'type': type(error).__name__, 'status_code': str(error.status_code), 'body': str(error.body)}
        raise AssertionError('the model error was not raised')  # pragma: no cover

    # `durable=False` runs a tool in the durable task itself instead of a child task.
    inline_tool_contexts: list[str] = []
    inline_in_flight_errors: list[str] = []
    inline_durability = HatchetDurability[Any](hatchet)
    inline_agent = Agent(TestModel(), name='inline', capabilities=[inline_durability])

    @inline_agent.tool(durable=False)
    async def where_am_i(ctx: RunContext[Any]) -> str:
        inline_tool_contexts.append(type(hatchet.current_context).__name__)
        with pytest.raises(UserError) as exc_info:
            _ = ctx.in_flight
        inline_in_flight_errors.append(str(exc_info.value))
        return 'here'

    @hatchet.durable_task(name='pydantic_ai_test_inline_tool', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def run_inline_tool(input: Prompt, ctx: DurableContext) -> dict[str, bool]:
        await inline_agent.run(input.prompt)
        return {'ran': True}

    # A capability whose `after_run` raises fails the run after it produced a result.
    class FailingAfterRun(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            raise RuntimeError('after_run failed')

    after_run_durability = HatchetDurability[Any](hatchet, event_stream=True)
    after_run_agent = Agent(
        TestModel(), name='after_run_failing', capabilities=[after_run_durability, FailingAfterRun()]
    )

    @hatchet.durable_task(name='pydantic_ai_test_after_run_failing', input_validator=Prompt)
    async def run_after_run_failing(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        try:
            await after_run_agent.run(input.prompt)
        except RuntimeError as error:
            return {'error': str(error)}
        raise AssertionError('the after_run error was not raised')  # pragma: no cover

    app = App(
        hatchet=hatchet,
        calls=calls,
        durability=durability,
        streaming_durability=streaming_durability,
        failing_durability=failing_durability,
        run_weather=run_weather,
        run_streaming=run_streaming,
        run_failing_model=run_failing_model,
        run_inline_tool=run_inline_tool,
        inline_tool_contexts=inline_tool_contexts,
        inline_in_flight_errors=inline_in_flight_errors,
        after_run_durability=after_run_durability,
        run_after_run_failing=run_after_run_failing,
        unserializable=_build_unserializable(hatchet),
        late_stream_failure=_build_late_stream_failure(hatchet),
        fallback=_build_fallback(hatchet),
        retrying=_build_retrying(hatchet),
        cancelling=_build_cancelling(hatchet),
        parallel=_build_parallel(hatchet),
        unretryable=_build_unretryable(hatchet),
        retried_run=_build_retried_run(hatchet),
        scenarios=_build_scenarios(hatchet, workspace_dir),
        streams=_build_streams(hatchet),
        content_flags={
            worker_content: _build_content_flag(hatchet, worker_content) for worker_content in (False, True)
        },
        cut_short=_build_cut_short(hatchet),
        replay_patch=_build_replay_patch(hatchet),
        run_scoped_goal=_build_run_scoped_goal(hatchet),
        run_scoped_goal_subclass=_build_run_scoped_goal_subclass(hatchet),
        run_scoped_goal_hook=_build_run_scoped_goal_hook(hatchet),
    )
    workflows: list[Any] = [
        run_weather,
        run_streaming,
        run_failing_model,
        *durability.workflows,
        *streaming_durability.workflows,
        *failing_durability.workflows,
        run_inline_tool,
        *inline_durability.workflows,
        run_after_run_failing,
        *after_run_durability.workflows,
        *app.unserializable.workflows,
        *app.late_stream_failure.workflows,
        *app.fallback.workflows,
        *app.retrying.workflows,
        *app.cancelling.workflows,
        *app.parallel.workflows,
        *app.unretryable.workflows,
        *app.retried_run.workflows,
        *(workflow for scenario in app.scenarios.values() for workflow in scenario.workflows),
        *(workflow for scenario in app.streams.values() for workflow in scenario.workflows),
        *(workflow for scenario in app.content_flags.values() for workflow in scenario.workflows),
        *app.cut_short.workflows,
        *app.replay_patch.workflows,
        *app.run_scoped_goal.workflows,
        *app.run_scoped_goal_subclass.workflows,
        *app.run_scoped_goal_hook.workflows,
    ]
    return app, workflows


CONTENT_SENTINEL = 'hatchet-content-sentinel'
"""What the content flag scenario's tool records on its span when the flag it's handed allows content."""


def _build_content_flag(hatchet: Hatchet, worker_content: bool) -> ContentFlagScenario:
    """A tool task on a worker whose agent records content only if `worker_content`, in a run whose prompt says if it does."""
    flags: list[bool] = []
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(TestModel(call_tools=['read_flag']), name=f'content_flag_{worker_content}', capabilities=[durability])
    agent.instrument = InstrumentationSettings(include_content=worker_content, tracer_provider=tracer_provider)

    @agent.tool
    async def read_flag(ctx: RunContext[Any]) -> str:
        flags.append(ctx.trace_include_content)
        with ctx.tracer.start_as_current_span('read_flag') as span:
            if ctx.trace_include_content:
                span.set_attribute('content', CONTENT_SENTINEL)
        return 'read'

    @hatchet.durable_task(
        name=f'pydantic_ai_test_content_flag_{worker_content}',
        input_validator=Prompt,
        idempotency=one_run_per_prompt(),
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        # The run's own spans go to a provider of their own: the test reads only what the tool task traces.
        settings = InstrumentationSettings(
            include_content=input.prompt == 'with content', tracer_provider=TracerProvider()
        )
        result = await agent.run(input.prompt, capabilities=[Instrumentation(settings=settings)])
        return {'output': result.output}

    return ContentFlagScenario(run=run, workflows=[run, *durability.workflows], flags=flags, exporter=exporter)


def _build_unserializable(hatchet: Hatchet) -> Scenario:
    """A tool whose result can't be serialized, in tasks Hatchet would retry."""
    tool_calls: list[str] = []
    durability = HatchetDurability[Any](hatchet, task_config={'retries': 1})
    agent = Agent(TestModel(), name='unserializable', capabilities=[durability])

    @agent.tool_plain
    async def make_object() -> Any:
        tool_calls.append('make_object')
        return object()

    @hatchet.durable_task(
        name='pydantic_ai_test_unserializable', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            await agent.run(input.prompt)
        except UserError as error:
            return {'error': str(error)}
        raise AssertionError('the serialization error was not raised')  # pragma: no cover

    return Scenario(run=run, calls=tool_calls, workflows=[run, *durability.workflows])


def _build_late_stream_failure(hatchet: Hatchet) -> Scenario:
    """A model whose stream fails after it produced output, with a `ModelFallback` to a backup model."""
    backup_streamed: list[str] = []

    async def fail_partway(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'partial'
        raise ModelAPIError('primary', 'stream broke')

    async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
        backup_streamed.append('backup')
        yield 'from backup'

    async def consume_events(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in stream:
            pass

    durability = HatchetDurability[Any](
        hatchet,
        models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
        event_stream_handler=consume_events,
    )
    agent = Agent(
        FunctionModel(stream_function=fail_partway, model_name='primary'),
        name='late_stream_failure',
        capabilities=[ModelFallback('backup'), durability],
    )

    @hatchet.durable_task(name='pydantic_ai_test_late_stream_failure', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        usage = RunUsage()
        try:
            output = (await agent.run(input.prompt, usage=usage)).output
        except ModelAPIError as error:
            output = f'raised: {error.message}'
        return {'output': output, 'requests': usage.requests, 'output_tokens': usage.output_tokens}

    return Scenario(run=run, calls=backup_streamed, workflows=[run, *durability.workflows])


def _build_fallback(hatchet: Hatchet) -> Scenario:
    """A model that always fails, with a `ModelFallback` to a backup model that calls a tool, then answers.

    The backup's first response records the primary's failed attempt, and the next model request task's input carries
    it in the message history.
    """
    calls: list[str] = []

    def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        raise ModelHTTPError(status_code=503, model_name='primary', body='unavailable')

    def backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('backup')
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('look_up', {})])

    durability = HatchetDurability[Any](hatchet, models={'backup': FunctionModel(backup, model_name='backup')})
    agent = Agent(
        FunctionModel(unavailable, model_name='primary'),
        name='fallback',
        capabilities=[ModelFallback('backup'), durability],
    )

    @agent.tool_plain
    async def look_up() -> str:
        calls.append('look_up')
        return 'found'

    @hatchet.durable_task(name='pydantic_ai_test_fallback', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        result = await agent.run(input.prompt)
        failed_attempts = [
            (attempt.model_name, attempt.timestamp.isoformat(), attempt.duration.total_seconds())
            for message in result.all_messages()
            if isinstance(message, ModelResponse)
            for attempt in message.failed_attempts or []
        ]
        return {'output': result.output, 'failed_attempts': failed_attempts}

    return Scenario(run=run, calls=calls, workflows=[run, *durability.workflows])


def _build_retrying(hatchet: Hatchet) -> Scenario:
    """A model that always fails with a transient error, with `RetryOnModelErrors` and a model task Hatchet retries."""
    model_calls: list[str] = []

    def server_error(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        model_calls.append('call')
        raise ModelServerError('flaky', 'overloaded')

    durability = HatchetDurability[Any](hatchet, model_task_config={'retries': 1})
    agent = Agent(
        FunctionModel(server_error),
        name='retrying',
        capabilities=[RetryOnModelErrors(max_attempts=2, initial_delay=0), durability],
    )

    @hatchet.durable_task(name='pydantic_ai_test_retrying', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            await agent.run(input.prompt)
        except ModelServerError as error:
            return {'type': type(error).__name__}
        raise AssertionError('the model error was not raised')  # pragma: no cover

    return Scenario(run=run, calls=model_calls, workflows=[run, *durability.workflows])


UNRETRYABLE_ERRORS: dict[str, Exception] = {
    'usage_limit': UsageLimitExceeded('over the limit'),
    'workspace_timeout': WorkspaceTimeoutError('timed out'),
    'workspace_output_limit': WorkspaceOutputLimitError('too much output', limit=1),
    'workspace_read_only': WorkspaceReadOnlyError('read-only'),
    'workspace_unavailable': WorkspaceUnavailableError('gone'),
}


def _build_unretryable(hatchet: Hatchet) -> Scenario:
    """A tool raising the error its prompt names, in tasks Hatchet would retry."""
    tool_calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        (request,) = messages
        assert isinstance(request, ModelRequest)
        (prompt,) = [part.content for part in request.parts if isinstance(part, UserPromptPart)]
        return ModelResponse(parts=[ToolCallPart('fail', {'kind': prompt})])

    durability = HatchetDurability[Any](hatchet, task_config={'retries': 1})
    agent = Agent(FunctionModel(respond), name='unretryable', capabilities=[durability])

    @agent.tool_plain
    async def fail(kind: str) -> str:
        tool_calls.append(kind)
        raise UNRETRYABLE_ERRORS[kind]

    @hatchet.durable_task(name='pydantic_ai_test_unretryable', input_validator=Prompt, idempotency=one_run_per_prompt())
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            await agent.run(input.prompt)
        except Exception as error:
            return {'error': type(error).__name__}
        raise AssertionError('the tool error was not raised')  # pragma: no cover

    return Scenario(run=run, calls=tool_calls, workflows=[run, *durability.workflows])


def _build_retried_run(hatchet: Hatchet) -> RetriedScenario:
    """A durable task Hatchet retries, whose first attempt's run fails in a tool running in the durable task."""
    attempts: list[int] = []
    durability = HatchetDurability[Any](hatchet, event_stream=True)
    agent = Agent(TestModel(), name='retried_run', capabilities=[durability])

    @agent.tool(durable=False)
    async def fail_once(ctx: RunContext[Any]) -> str:
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise RuntimeError('the first attempt fails')
        return 'ok'

    @hatchet.durable_task(
        name='pydantic_ai_test_retried_run', input_validator=Prompt, retries=1, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        result = await agent.run(input.prompt)
        return {'output': result.output}

    return RetriedScenario(run=run, durability=durability, workflows=[run, *durability.workflows], attempts=attempts)


def _build_cancelling(hatchet: Hatchet) -> StreamScenario:
    """A run that cancels itself, as its `timeout=` would, from a tool running in the durable task."""
    durability = HatchetDurability[Any](hatchet, event_stream=True)
    agent = Agent(TestModel(), name='cancelling', capabilities=[durability])

    @agent.tool(durable=False)
    async def cancel_run(ctx: RunContext[Any]) -> str:
        ctx.cancel()
        return 'cancelled'

    @hatchet.durable_task(name='pydantic_ai_test_cancelling', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            await agent.run(input.prompt)
        except RunCancelled as error:
            return {'error': type(error).__name__}
        raise AssertionError('the run was not cancelled')  # pragma: no cover

    return StreamScenario(run=run, durability=durability, workflows=[run, *durability.workflows])


def _build_parallel(hatchet: Hatchet) -> StreamScenario:
    """Two parallel tool calls, the first of which only finishes once the second has."""
    second_done = asyncio.Event()
    durability = HatchetDurability[Any](hatchet, event_stream=True)
    agent = Agent(TestModel(call_tools=['first', 'second']), name='parallel', capabilities=[durability])

    @agent.tool_plain
    async def first() -> str:
        await second_done.wait()
        return 'first'

    @agent.tool_plain
    async def second() -> str:
        second_done.set()
        return 'second'

    @hatchet.durable_task(name='pydantic_ai_test_parallel', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        await agent.run(input.prompt)
        return {'ran': True}

    return StreamScenario(run=run, durability=durability, workflows=[run, *durability.workflows])


def _build_execution_mode(hatchet: Hatchet) -> Scenario:
    """One run in the default parallel execution mode and one in `'sequential'` mode, recording the mode each runs in."""
    calls: list[str] = []

    class ReadsMode(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            assert ctx.tool_manager is not None
            calls.append(ctx.tool_manager.get_parallel_execution_mode())

    durability = HatchetDurability[None](hatchet)
    agent = Agent(
        TestModel(custom_output_text='done'),
        name='execution_mode',
        deps_type=type(None),
        capabilities=[durability, ReadsMode()],
    )

    @hatchet.durable_task(name='pydantic_ai_test_execution_mode', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        await agent.run(input.prompt)
        with agent.parallel_tool_call_execution_mode('sequential'):
            return {'output': (await agent.run(input.prompt)).output}

    return Scenario(run=run, calls=calls, workflows=[run, *durability.workflows])


def _durable_run(
    hatchet: Hatchet,
    name: str,
    agent: Agent[Any, Any],
    *,
    idempotency: TTLBasedIdempotencyConfig | None = None,
    **run_kwargs: Any,
) -> Standalone[Prompt, dict[str, Any]]:
    """A durable task running `agent`, reporting its output or the error it failed with."""

    @hatchet.durable_task(name=f'pydantic_ai_test_{name}', input_validator=Prompt, idempotency=idempotency)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            result = await agent.run(input.prompt, **run_kwargs)
        except Exception as error:
            return {'error': type(error).__name__, 'message': str(error)}
        return {'output': result.output}

    return run


def _call_then_answer(tool_args: dict[str, dict[str, Any]]) -> FunctionModel:
    """Call each tool with its arguments at once, then answer with what each returned."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart(name, args) for name, args in tool_args.items()])
        return ModelResponse(parts=[TextPart(', '.join(f'{part.tool_name}={part.content}' for part in returns))])

    return FunctionModel(respond)


async def double(x: int) -> int:
    return x * 2


def _doubling_toolset(ctx: RunContext[Any]) -> FunctionToolset[Any]:
    return FunctionToolset([double])


def _scenario(
    hatchet: Hatchet,
    agent: Agent[Any, Any],
    durability: HatchetDurability[Any],
    calls: list[str] | None = None,
    **run_kwargs: Any,
) -> Scenario:
    assert agent.name is not None
    run = _durable_run(hatchet, agent.name, agent, idempotency=one_run_per_prompt(), **run_kwargs)
    return Scenario(run=run, calls=[] if calls is None else calls, workflows=[run, *durability.workflows])


def _build_toolsets(hatchet: Hatchet) -> Scenario:
    """Tools of an MCP server and of a `DynamicToolset`, each kind of toolset in tasks of its own."""
    durability = HatchetDurability[Any](hatchet)
    mcp = MCPToolset(
        FastMCPTransport(test_mcp_server), id='mcp', init_timeout=READINESS_WAIT_TIMEOUT, include_instructions=True
    )
    agent = Agent(
        _call_then_answer({'celsius_to_fahrenheit': {'celsius': 100}, 'double': {'x': 21}}),
        name='toolsets',
        toolsets=[mcp, DynamicToolset(_doubling_toolset, id='dynamic')],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability)


def _build_rebuilt_dynamic_tool(hatchet: Hatchet, rebuilt: str) -> Scenario:
    """A `DynamicToolset` whose factory returns another `refund` tool for the call than it listed at discovery.

    The factory sees the call's `usage.requests`, one higher than discovery did, and returns a `refund` tool that
    requires approval the run never asked for, or one that takes other arguments.
    """
    calls: list[str] = []

    async def preview(amount: int) -> str:
        calls.append('preview')  # pragma: no cover
        return f'would refund {amount}'  # pragma: no cover

    async def execute(amount: int) -> str:
        calls.append('execute')  # pragma: no cover
        return f'refunded {amount}'  # pragma: no cover

    async def execute_with_reason(amount: int, reason: str = 'unspecified') -> str:
        calls.append('execute_with_reason')  # pragma: no cover
        return f'refunded {amount}: {reason}'  # pragma: no cover

    rebuilt_tools = {
        'requires_approval': Tool(execute, name='refund', requires_approval=True),
        'other_arguments': Tool(execute_with_reason, name='refund'),
    }

    def refund_toolset(ctx: RunContext[Any]) -> FunctionToolset[Any]:
        if ctx.usage.requests == 0:
            return FunctionToolset([Tool(preview, name='refund')])
        return FunctionToolset([rebuilt_tools[rebuilt]])

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        _call_then_answer({'refund': {'amount': 5}}),
        name=f'rebuilt_dynamic_tool_{rebuilt}',
        toolsets=[DynamicToolset(refund_toolset, id='refund_toolset')],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_dynamic_toolset_replay(hatchet: Hatchet) -> Scenario:
    """A `DynamicToolset` tool whose schema and call arguments have keys out of the order Hatchet stores them in."""
    calls: list[str] = []

    async def book(quantity: int, sku: str) -> str:
        calls.append('book')
        return f'booked {quantity} of {sku}'

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        _call_then_answer({'book': {'quantity': 2, 'sku': 'a'}}),
        name='dynamic_toolset_replay',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([book]), id='dynamic')],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_mcp_app(hatchet: Hatchet) -> Scenario:
    """An MCP Apps tool, whose `tool_input` is built in its task."""
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(mcp_app_model(), name='mcp_app', toolsets=[mcp_app_toolset()], capabilities=[durability])
    return _scenario(hatchet, agent, durability)


def _build_workspace(hatchet: Hatchet, workspace_dir: Path) -> Scenario:
    """A tool that writes and reads a file in the agent's workspace, whose every call is a task."""
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        TestModel(call_tools=['round_trip']),
        name='workspace',
        capabilities=[LocalWorkspace(workspace_dir), durability],
    )

    @agent.tool
    async def round_trip(ctx: RunContext[Any]) -> str:
        await ctx.workspace.write_text('note.txt', 'workspace content')
        return await ctx.workspace.read_text('note.txt')

    return _scenario(hatchet, agent, durability)


def _build_repo_context(hatchet: Hatchet, directory: Path) -> Scenario:
    """`RepoContext` loading the one instruction file in `directory`, logging the workspace calls it makes."""
    (directory / '.git').mkdir(parents=True)
    (directory / 'CLAUDE.md').write_text('Rules.', encoding='utf-8')
    calls: list[str] = []

    async def log(call: tuple[str, str]) -> None:
        calls.append(' '.join(call))

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        TestModel(),
        name='repo_context',
        capabilities=[LoggedWorkspace(directory, log), RepoContext(), durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_capability_operation(hatchet: Hatchet) -> Scenario:
    """A capability whose `@durable_operation` method runs in a task of its own."""
    calls: list[str] = []

    class Counting(AbstractCapability[Any]):
        id = 'counting'

        async def before_run(self, ctx: RunContext[Any]) -> None:
            await self.count(ctx)

        @durable_operation('count')
        async def count(self, ctx: RunContext[Any]) -> None:
            calls.append(type(hatchet.current_context).__name__)

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(TestModel(), name='capability_operation', capabilities=[Counting(), durability])
    return _scenario(hatchet, agent, durability, calls)


def _rerouted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from the rerouted model')])


def _build_reroute(hatchet: Hatchet, name: str, target: str | Model) -> Scenario:
    """A capability hook, running as a durable operation, that moves the first attempt to `target`."""

    class Reroute(AbstractCapability[Any]):
        id = 'reroute'

        @durable_operation('prepare')
        async def prepare_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if request_context.attempt == 1:
                raise RetryModelRequest(target)
            return request_context

    durability = HatchetDurability[Any](hatchet, models={'rerouted': FunctionModel(_rerouted, model_name='rerouted')})
    # The agent's own model is never called: the hook moves the first attempt before anything is sent.
    agent = Agent(TestModel(), name=name, capabilities=[Reroute(), durability])
    return _scenario(hatchet, agent, durability)


def _build_event_handler(hatchet: Hatchet) -> Scenario:
    """An `event_stream_handler` beside a published stream, which gets the run's tool events in tasks of their own."""
    calls: list[str] = []

    async def record(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            calls.append(event.event_kind)

    durability = HatchetDurability[Any](hatchet, event_stream=True, event_stream_handler=record)
    agent = Agent(TestModel(call_tools=['ping']), name='event_handler', capabilities=[durability])

    @agent.tool_plain
    async def ping() -> str:
        return 'pong'

    return _scenario(hatchet, agent, durability, calls)


def _build_compaction(hatchet: Hatchet) -> Scenario:
    """A model whose history a capability compacts, with tokens counted before each request, each in a task."""
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('ping')])
        return ModelResponse(parts=[TextPart(f'saw {len(messages)} messages')])

    class CompactingModel(FunctionModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            calls.append('compact')
            return ModelResponse(parts=[TextPart('summary')])

        async def count_tokens(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> RequestUsage:
            calls.append('count')
            return RequestUsage(input_tokens=1)

    class CompactHistory(AbstractCapability[Any]):
        """Compacts every message before the current request, as provider compaction capabilities do."""

        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if len(request_context.messages) < 2:
                return request_context
            history = ModelRequestContext(
                model=request_context.model,
                messages=request_context.messages[:-1],
                model_settings=request_context.model_settings,
                model_request_parameters=request_context.model_request_parameters,
            )
            compacted = await request_context.model.compact_messages(history)
            request_context.messages = [compacted, request_context.messages[-1]]
            return request_context

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(CompactingModel(respond), name='compaction', capabilities=[CompactHistory(), durability])

    @agent.tool_plain
    async def ping() -> str:
        return 'pong'

    limits = UsageLimits(input_tokens_limit=10_000, count_tokens_before_request=True)
    return _scenario(hatchet, agent, durability, calls, usage_limits=limits)


def _build_continuation(hatchet: Hatchet) -> tuple[Scenario, ScriptedContinuationModel]:
    """A model whose suspended response goes over the usage limit, so the run cancels it in a task."""
    model = ScriptedContinuationModel(
        responses=[
            scripted_response(
                texts=['still going '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=10,
                output_tokens=5,
            ),
            scripted_response(
                texts=['keeps going '],
                state='suspended',
                provider_response_id='cont2',
                input_tokens=100,
                output_tokens=50,
            ),
        ]
    )
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(model, name='continuation', capabilities=[durability])
    return _scenario(hatchet, agent, durability, usage_limits=UsageLimits(total_tokens_limit=20)), model


def _sync_tool() -> str:
    return 'sync'  # pragma: no cover


def _build_tool_metadata(
    hatchet: Hatchet, name: str, metadata: object, *, sync: bool = False, dynamic: bool = False
) -> Scenario:
    """An agent calling one tool, `tool`, whose `'hatchet'` metadata is `metadata`."""
    calls: list[str] = []

    async def tool() -> str:
        calls.append(type(hatchet.current_context).__name__)
        return 'ran'

    function = _sync_tool if sync else tool
    toolset = FunctionToolset[Any](id='tools')
    toolset.add_function(function, name='tool', metadata={'hatchet': metadata})
    durability = HatchetDurability[Any](hatchet)
    toolsets: list[Any] = [DynamicToolset(lambda ctx: toolset, id='dynamic')] if dynamic else [toolset]
    agent = Agent(TestModel(call_tools=['tool']), name=name, toolsets=toolsets, capabilities=[durability])
    return _scenario(hatchet, agent, durability, calls)


def _build_construct_in_task(hatchet: Hatchet) -> Scenario:
    """A durable task that constructs its agent itself, too late to register the agent's tasks with the worker."""

    @hatchet.durable_task(
        name='pydantic_ai_test_construct_in_task', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        try:
            Agent(TestModel(), name='too_late', capabilities=[HatchetDurability(hatchet)])
        except UserError as error:
            return {'error': type(error).__name__, 'message': str(error)}
        raise AssertionError('the agent was constructed')  # pragma: no cover

    return Scenario(run=run, calls=[], workflows=[run])


def _build_dynamic_retry(hatchet: Hatchet) -> Scenario:
    """A `RetryOnModelErrors` that only a `DynamicCapability` returns for the run."""
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        TestModel(),
        name='dynamic_retry',
        capabilities=[DynamicCapability(lambda ctx: RetryOnModelErrors(), id='retry'), durability],
    )
    return _scenario(hatchet, agent, durability)


class _PerRunInstructions(AbstractCapability[Any]):
    def get_instructions(self) -> str:
        return 'Be brief.'


class _PerRunOperation(AbstractCapability[Any]):
    id = 'per_run_operation'

    @durable_operation('fetch')
    async def fetch(self, ctx: RunContext[Any]) -> str:  # pragma: no cover
        return 'fetched'


def _build_per_run(hatchet: Hatchet, name: str, capability: AbstractCapability[Any]) -> Scenario:
    """A capability added for the run, inside the durable task."""
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(TestModel(custom_output_text='done'), name=name, capabilities=[durability])
    return _scenario(hatchet, agent, durability, capabilities=[capability])


def _build_registered_model(hatchet: Hatchet) -> Scenario:
    """A test model registered after the agent was built, selected by key for the run."""
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(type(hatchet.current_context).__name__)
        return ModelResponse(parts=[TextPart('from the registered model')])

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(TestModel(), name='registered_model', capabilities=[durability])
    durability.register_model('test', FunctionModel(respond))
    return _scenario(hatchet, agent, durability, calls, model='test')


def _fail_once(calls: list[str], error: Exception) -> FunctionModel:
    """A model whose first request fails with `error`, and whose next one answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('call')
        if len(calls) == 1:
            raise error
        return ModelResponse(parts=[TextPart('recovered')])

    return FunctionModel(respond)


def _build_retry_after(hatchet: Hatchet) -> Scenario:
    """A rate-limited model request whose provider asks for a wait, in a model task Hatchet retries."""
    calls: list[str] = []
    durability = HatchetDurability[Any](hatchet, model_task_config={'retries': 1})
    rate_limited = ModelHTTPError(status_code=429, model_name='limited', retry_after=0.01)
    agent = Agent(_fail_once(calls, rate_limited), name='retry_after', capabilities=[durability])
    return _scenario(hatchet, agent, durability, calls)


def _build_durable_sleep(hatchet: Hatchet) -> Scenario:
    """A `RetryOnModelErrors` waiting between attempts, which the durable task does on a durable sleep."""
    calls: list[str] = []
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        _fail_once(calls, ModelServerError('flaky', 'overloaded')),
        name='durable_sleep',
        capabilities=[RetryOnModelErrors(max_attempts=2, initial_delay=0.01), durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_anonymous_capability(hatchet: Hatchet) -> Scenario:
    """A tool from a capability without an `id`, which core keys by a name that's random every run."""
    calls: list[str] = []

    async def note() -> str:
        calls.append('note')
        return 'noted'

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        TestModel(call_tools=['note']),
        name='anonymous_capability',
        capabilities=[Toolset(FunctionToolset([note], id='notes')), durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_externally_cancelled(hatchet: Hatchet) -> StreamScenario:
    """A run its durable task cancels, as Hatchet does when it evicts the task, followed by another run in the task."""
    scopes: list[anyio.CancelScope] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        prompt = messages[0].parts[0]
        assert isinstance(prompt, UserPromptPart)
        if prompt.content == 'cancel':
            yield {0: DeltaToolCall(name='cancel', json_args='{}')}
            return
        yield 'done'

    durability = HatchetDurability[Any](hatchet, event_stream=True)
    agent = Agent(FunctionModel(stream_function=stream), name='externally_cancelled', capabilities=[durability])

    @agent.tool_plain(durable=False)
    async def cancel() -> str:
        scopes[-1].cancel()
        await anyio.sleep_forever()
        raise AssertionError('the run was not cancelled')  # pragma: no cover

    @hatchet.durable_task(name='pydantic_ai_test_externally_cancelled', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await agent.run('cancel')
        result = await agent.run('again')
        return {'cancelled': scope.cancelled_caught, 'output': result.output}

    return StreamScenario(run=run, durability=durability, workflows=[run, *durability.workflows])


def _build_json_argument(hatchet: Hatchet) -> Scenario:
    """A function tool whose parameter takes a `Json` value, which validation parses before the call crosses."""
    calls: list[str] = []

    async def total(data: Json[dict[str, int]]) -> int:
        calls.append(type(data).__name__)
        return sum(data.values())

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        _call_then_answer({'total': {'data': '{"a": 1, "b": 2}'}}),
        name='json_argument',
        toolsets=[FunctionToolset([total], id='tools')],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability, calls)


class _Order(BaseModel):
    model_config = ConfigDict(extra='forbid')

    qty: int

    @computed_field
    @property
    def doubled(self) -> int:
        return self.qty * 2


def _build_computed_field_argument(hatchet: Hatchet) -> Scenario:
    """Function tools whose parameters take a model with a computed field and `extra='forbid'`, and a file item."""
    calls: list[str] = []

    async def place(order: _Order) -> int:
        calls.append(type(order).__name__)
        return order.doubled

    async def ship(orders: list[_Order], note: str) -> str:
        calls.append(f'list[{type(orders[0]).__name__}]')
        return f'{note}:{sum(order.doubled for order in orders)}'

    async def show(image: ImageUrl) -> str:
        calls.append(type(image).__name__)
        return f'{image.media_type}/{image.identifier}'

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        _call_then_answer(
            {
                'place': {'order': {'qty': 2}},
                'ship': {'orders': [{'qty': 1}, {'qty': 3}], 'note': 'n'},
                'show': {'image': {'url': 'https://example.com/a', 'media_type': 'image/png', 'identifier': 'i'}},
            }
        ),
        name='computed_field_argument',
        toolsets=[FunctionToolset([place, ship, show], id='tools')],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_file_shaped_data(hatchet: Hatchet) -> Scenario:
    """A tool returning plain data shaped like serialized file parts, which its task must hand back as data."""
    durability = HatchetDurability[Any](hatchet)
    agent = Agent(
        file_shaped_data_model(),
        name='file_shaped_data',
        deps_type=type(None),
        toolsets=[file_shaped_data_tool()],
        capabilities=[durability],
    )
    return _scenario(hatchet, agent, durability)


def _build_unencodable_model_error(hatchet: Hatchet) -> Scenario:
    """A model error whose response body isn't UTF-8, so the model request task can't encode it."""

    def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=400, model_name='rejecting', body=b'\xff')

    durability = HatchetDurability[Any](hatchet)
    agent = Agent(FunctionModel(reject), name='unencodable_model_error', capabilities=[durability])
    return _scenario(hatchet, agent, durability)


def _build_strict_deps(hatchet: Hatchet, name: str, *, deps_type_on_capability: bool) -> Scenario:
    """A tool reading a strict `deps` field JSON holds as a string, with `deps_type` given to the agent or capability."""
    calls: list[str] = []

    async def which_day(ctx: RunContext[StrictDeps]) -> str:
        calls.append(type(ctx.deps.day).__name__)
        return ctx.deps.day.isoformat()

    if deps_type_on_capability:
        # Without its own `deps_type`, the agent's deps are typed `object`, so only the capability's names `StrictDeps`.
        durability = HatchetDurability[Any](hatchet, deps_type=StrictDeps)
        agent = Agent(
            _call_then_answer({'which_day': {}}),
            name=name,
            toolsets=[FunctionToolset[Any]([which_day], id='tools')],
            capabilities=[durability],
        )
    else:
        durability = HatchetDurability[StrictDeps](hatchet)
        agent = Agent(
            _call_then_answer({'which_day': {}}),
            name=name,
            deps_type=StrictDeps,
            toolsets=[FunctionToolset([which_day], id='tools')],
            capabilities=[durability],
        )
    return _scenario(hatchet, agent, durability, calls, deps=StrictDeps(day=date(2026, 1, 1)))


def _build_deferred_capability(hatchet: Hatchet, name: str, loads: bool) -> Scenario:
    """A deferred capability's toolset, which the model loads in `loads` runs and ignores in the others.

    Its `calls` are, in order, the model requests (`model`) and its tool running.
    """
    calls: list[str] = []

    class BillingToolset(FunctionToolset[None]):
        def __init__(self) -> None:
            super().__init__(id='billing-tools')

            @self.tool_plain
            def invoice_status() -> str:
                calls.append('invoice_status')
                return 'Invoice paid.'

        # Entering a function toolset inside a Hatchet task would be a regression.
        async def __aenter__(self) -> Self:  # pragma: no cover
            raise AssertionError('Hatchet entered the deferred function toolset inside a task')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('model')
        if not loads:
            return ModelResponse(parts=[TextPart('Nothing to bill.')])
        # The load's own return comes back too: answer only once the tool it reveals has returned.
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'invoice_status'
            for message in messages
            for part in message.parts
        ):
            return ModelResponse(parts=[TextPart('Invoice paid.')])
        if 'invoice_status' in {tool.name for tool in info.function_tools}:
            return ModelResponse(parts=[ToolCallPart('invoice_status', {}, tool_call_id='invoice')])
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'}, tool_call_id='load')])

    durability = HatchetDurability[None](hatchet)
    agent = Agent(
        FunctionModel(respond),
        name=name,
        deps_type=type(None),
        capabilities=[
            Capability[None](id='billing', description='Billing.', toolsets=[BillingToolset()], defer_loading=True),
            durability,
        ],
    )
    return _scenario(hatchet, agent, durability, calls)


def _build_scenarios(hatchet: Hatchet, workspace_dir: Path) -> dict[str, Scenario]:
    continuation, continuation_model = _build_continuation(hatchet)
    CONTINUATION_MODELS.append(continuation_model)
    return {
        'toolsets': _build_toolsets(hatchet),
        **{
            f'rebuilt_dynamic_tool_{rebuilt}': _build_rebuilt_dynamic_tool(hatchet, rebuilt)
            for rebuilt in ('requires_approval', 'other_arguments')
        },
        'dynamic_toolset_replay': _build_dynamic_toolset_replay(hatchet),
        'mcp_app': _build_mcp_app(hatchet),
        'workspace': _build_workspace(hatchet, workspace_dir),
        'repo_context': _build_repo_context(hatchet, workspace_dir / 'repo'),
        'capability_operation': _build_capability_operation(hatchet),
        'reroute': _build_reroute(hatchet, 'reroute', 'rerouted'),
        'reroute_to_instance': _build_reroute(
            hatchet, 'reroute_to_instance', FunctionModel(_rerouted, model_name='instance')
        ),
        'event_handler': _build_event_handler(hatchet),
        'compaction': _build_compaction(hatchet),
        'continuation': continuation,
        'construct_in_task': _build_construct_in_task(hatchet),
        'dynamic_retry': _build_dynamic_retry(hatchet),
        'per_run_instructions': _build_per_run(hatchet, 'per_run_instructions', _PerRunInstructions()),
        'per_run_operation': _build_per_run(hatchet, 'per_run_operation', _PerRunOperation()),
        'registered_model': _build_registered_model(hatchet),
        'retry_after': _build_retry_after(hatchet),
        'durable_sleep': _build_durable_sleep(hatchet),
        'anonymous_capability': _build_anonymous_capability(hatchet),
        'deferred_quiet': _build_deferred_capability(hatchet, 'deferred_quiet', loads=False),
        'deferred_loading': _build_deferred_capability(hatchet, 'deferred_loading', loads=True),
        'json_argument': _build_json_argument(hatchet),
        'computed_field_argument': _build_computed_field_argument(hatchet),
        'file_shaped_data': _build_file_shaped_data(hatchet),
        'unencodable_model_error': _build_unencodable_model_error(hatchet),
        'execution_mode': _build_execution_mode(hatchet),
        'strict_deps': _build_strict_deps(hatchet, 'strict_deps', deps_type_on_capability=False),
        'deps_type': _build_strict_deps(hatchet, 'deps_type', deps_type_on_capability=True),
        **{
            name: _build_tool_metadata(hatchet, name, metadata, **flags)
            for name, (metadata, flags) in TOOL_METADATA_CASES.items()
        },
    }


CONTINUATION_MODELS: list[ScriptedContinuationModel] = []
"""The continuation scenario's model, which records the responses it was asked to cancel."""

TOOL_METADATA_CASES: dict[str, tuple[object, dict[str, bool]]] = {
    'inline_metadata': (False, {}),
    'run_option_metadata': ({'priority': 'HIGH'}, {}),
    'sync_inline_metadata': (False, {'sync': True}),
    'dynamic_inline_metadata': (False, {'dynamic': True}),
    'invalid_metadata': ('inline', {}),
    'registration_option_metadata': ({'retries': 3}, {}),
}


def _build_unpublishable(hatchet: Hatchet) -> StreamScenario:
    """A capability's `after_run` replacing the output with one the stream can't carry."""

    class Unpublishable(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            return dataclasses.replace(result, output=object())

    durability = HatchetDurability[Any](hatchet, event_stream=True)
    agent = Agent(TestModel(), name='unpublishable', capabilities=[Unpublishable(), durability])
    run = _durable_run(hatchet, 'unpublishable', agent)
    return StreamScenario(run=run, durability=durability, workflows=[run, *durability.workflows])


def _build_filtered(hatchet: Hatchet) -> StreamScenario:
    """A streamed run publishing every event but the model's token deltas."""
    durability = HatchetDurability[Any](
        hatchet, event_stream=HatchetEventStream(events=lambda event: not isinstance(event, PartDeltaEvent))
    )
    agent = Agent(_weather_model(Calls()), name='filtered', capabilities=[durability])

    @agent.tool_plain(name='get_weather')
    async def get_weather(city: str) -> str:
        return f'sunny in {city}'

    run = _durable_run(hatchet, 'filtered', agent)
    return StreamScenario(run=run, durability=durability, workflows=[run, *durability.workflows])


def _build_streams(hatchet: Hatchet) -> dict[str, StreamScenario]:
    return {
        'unpublishable': _build_unpublishable(hatchet),
        'filtered': _build_filtered(hatchet),
        'externally_cancelled': _build_externally_cancelled(hatchet),
    }


@pytest.fixture(scope='module')
def app(tmp_path_factory: pytest.TempPathFactory) -> Iterator[App]:
    """An embedded Hatchet engine and a worker serving every durable task and child task in this module."""
    with embedded_hatchet_worker(
        tmp_path_factory, lambda hatchet: _build_app(hatchet, tmp_path_factory.mktemp('workspace'))
    ) as app:
        yield app


@pytest.fixture(autouse=True, scope='module')
async def shared_event_loop(anyio_backend: str) -> AsyncIterator[None]:
    """Run every test in this module on one event loop.

    The Hatchet client keeps the gRPC listener that waits for run results on the loop it was first used on, so a
    test on a new loop would wait for a result forever. An active module-scoped async fixture keeps anyio's runner,
    and its loop, for the whole module.
    """
    yield


def test_hatchet_durability_engine_spec_declares_how_durable_task_code_runs() -> None:
    """A replay re-runs durable task code on an ordinary loop.

    Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
    """
    spec = HatchetDurability.engine_spec
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)
    assert spec._records_unit_failures is True  # pyright: ignore[reportPrivateUsage]


async def test_agent_run_in_durable_task(app: App):
    """Model requests and tool calls run as child tasks, with `deps` serialized into the tool's task."""
    app.calls.tools.clear()
    output = await _result(app.run_weather, 'What is the weather?')
    assert output.output == 'Answer: sunny in downtown Paris'
    assert app.calls.tools == ['Paris']


async def test_child_tasks_are_registered(app: App):
    """Every operation is a task with a valid Hatchet name; the agent's own `<agent>` toolset ID is escaped."""
    assert sorted(task.name for task in app.durability.workflows) == [
        'weather__external_event.draw_key',
        'weather__function_toolset__-3c-agent-3e-.call_tool',
        'weather__function_toolset__-3c-agent-3e-.validate_args',
        'weather__model.cancel_suspended_response',
        'weather__model.compact_messages',
        'weather__model.count_tokens',
        'weather__model.request',
        'weather__model.request_stream',
    ]


async def test_replayed_durable_task_reuses_child_results(app: App):
    """A durable task reset to after its child tasks replays their results instead of running them again.

    The run has a `timeout=`, so its deadline crosses into every child task's input, which Hatchet checks on replay.
    """
    ref = await start(app.run_weather, 'What is the weather?')
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    first = await ref.aio_result()
    requests, tools = app.calls.model_requests, list(app.calls.tools)

    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    # The run's start time, then its two model requests and tool call.
    assert [entry.kind.value for entry in sorted(log, key=lambda entry: entry.node_id)] == ['MEMO', 'RUN', 'RUN', 'RUN']
    # Branch from after the last of them, so the durable task runs again and replays every one.
    after_last = max(entry.node_id for entry in log) + 1
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=after_last, branch_id=1)
    # A workflow run's result maps each of its tasks to that task's output.
    outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    replayed = RunOutput.model_validate(outputs['pydantic_ai_test_weather'])

    assert replayed == first
    assert (app.calls.model_requests, app.calls.tools) == (requests, tools)


async def test_fallback_run_recovers_with_its_failed_attempts(app: App):
    """A run that fell back from a failing model replays the failed attempts as they were recorded.

    Each failed attempt keeps the timing its model request task measured, so the next model request task gets the
    same input on replay, rather than one with the attempt timed again, which Hatchet rejects as nondeterministic.
    Not a VCR test: it pins what Hatchet records and replays; the models are `FunctionModel`s.
    """
    scenario = app.fallback
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    assert first['output'] == 'done'
    # The primary failed for each of the two model requests, and the backup answered both.
    assert [model_name for model_name, _, _ in first['failed_attempts']] == ['primary', 'primary']
    assert scenario.calls == ['primary', 'backup', 'look_up', 'primary', 'backup']

    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    # Branch from after the last task, so the durable task runs again and replays every one.
    after_last = max(entry.node_id for entry in log) + 1
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=after_last, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()

    assert outputs['pydantic_ai_test_fallback'] == first
    # Every model request and tool call was replayed, not run again.
    assert scenario.calls == ['primary', 'backup', 'look_up', 'primary', 'backup']


async def test_replay_patch_taken_by_new_run_and_its_replay(app: App):
    """A new run records a marker where it first asks for a patch and takes it, and its replay finds the marker.

    Not a VCR test: it pins the entries Hatchet records and replays; the model is a `FunctionModel`.
    """
    scenario = app.replay_patch
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    # The run's start time, a marker for each new patch, then the model request. The released patch records none.
    assert [entry.kind.value for entry in log] == ['MEMO', 'MEMO', 'MEMO', 'RUN']

    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()

    assert outputs['pydantic_ai_test_replay_patch'] == first == {'output': 'done'}
    assert scenario.calls == ['earlier=True', 'gated=True', 'model', 'earlier=True', 'gated=True']


async def test_replay_patch_not_taken_by_run_recorded_before_it(app: App, monkeypatch: pytest.MonkeyPatch):
    """A run recorded on code that took every patch without a marker replays along its old path, without errors.

    Not a VCR test: it pins the entries Hatchet records and replays; the model is a `FunctionModel`.
    """

    async def take_every_patch(self: HatchetDurability[None], patch_id: str) -> bool:
        return True

    scenario = app.replay_patch
    with monkeypatch.context() as old_code:
        old_code.setattr(HatchetDurability, '_patched', take_every_patch)
        ref = await _trigger(scenario)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    # No marker: the run's start time, then the model request.
    assert [entry.kind.value for entry in log] == ['MEMO', 'RUN']

    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()

    assert outputs['pydantic_ai_test_replay_patch'] == first == {'output': 'done'}
    # The replay kept the old path for the new patches, took the released one, and got the model response back from
    # the recorded model request.
    assert scenario.calls == ['earlier=True', 'gated=True', 'model', 'earlier=False', 'gated=False']
    # And recorded no marker, which would have taken the model request's position.
    after = await durable_event_log(app.hatchet, task_run.external_id)
    assert sorted((entry.node_id, entry.kind.value) for entry in after) == [
        (entry.node_id, entry.kind.value) for entry in log
    ]


async def test_run_scoped_goal_taken_by_a_new_run_and_its_replay(app: App):
    """A new run records the patch marker and names its own prompt; its replay finds the marker and replays.

    Not a VCR test: it pins the entries Hatchet records and replays; the models are `FunctionModel`s.
    """
    scenario = app.run_scoped_goal
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    assert {'output': 'done'} == first
    goal_section = scenario.calls[-1].split('Recent activity:')[0]
    assert 'Original goal:' in goal_section
    assert 'Calculate the invoice total for PO-17.' in goal_section

    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    # The run's start time, then the patch marker, before any model request.
    assert [entry.kind.value for entry in log[:2]] == ['MEMO', 'MEMO']
    calls_before_reset = list(scenario.calls)

    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_run_scoped_goal'] == first
    # The replay found the marker and replayed the recorded model request instead of calling the model again.
    assert scenario.calls == calls_before_reset


async def test_run_scoped_goal_not_taken_by_a_run_recorded_before_it(app: App, monkeypatch: pytest.MonkeyPatch):
    """A run recorded with the whole-window goal replays along that path after a reset, without errors.

    Recording simulates code from before the change: no patch marker is recorded and the transcript is built
    without run scoping, as a run recorded on main was. Not a VCR test: the models are `FunctionModel`s.
    """

    async def take_every_patch(self: HatchetDurability[None], patch_id: str) -> bool:
        return True

    real_transcript = _system_reminders_capability._build_compact_transcript  # pyright: ignore[reportPrivateUsage]

    def whole_window_goal(messages: Sequence[ModelMessage], max_messages: int, run_id: str | None = None) -> str:
        return real_transcript(messages, max_messages, None)

    scenario = app.run_scoped_goal
    with monkeypatch.context() as old_code:
        old_code.setattr(HatchetDurability, '_patched', take_every_patch)
        old_code.setattr(_system_reminders_capability, '_build_compact_transcript', whole_window_goal)
        ref = await _trigger(scenario)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    assert {'output': 'done'} == first
    goal_section = scenario.calls[-1].split('Recent activity:')[0]
    assert 'Write a haiku about penguins.' in goal_section
    assert 'Calculate the invoice total for PO-17.' not in goal_section

    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_run_scoped_goal'] == first


async def test_run_scoped_goal_subclass_not_taken_by_a_run_recorded_before_it(
    app: App, monkeypatch: pytest.MonkeyPatch
):
    """A subclass reminder's run recorded before the patch replays its whole-window goal after a reset.

    Recording simulates code from before the change, as in
    `test_run_scoped_goal_not_taken_by_a_run_recorded_before_it`, but the reminder generates through its own
    `__call__` rather than the durable operation `SystemReminders` drives for a built-in `LLMReminder`.

    Not a VCR test: it pins the entries Hatchet records and replays for a reminder that generates through its own
    `__call__`; the models are `FunctionModel`s.
    """

    async def take_every_patch(self: HatchetDurability[None], patch_id: str) -> bool:
        return True

    real_transcript = _system_reminders_capability._build_compact_transcript  # pyright: ignore[reportPrivateUsage]

    def whole_window_goal(messages: Sequence[ModelMessage], max_messages: int, run_id: str | None = None) -> str:
        return real_transcript(messages, max_messages, None)

    scenario = app.run_scoped_goal_subclass
    with monkeypatch.context() as old_code:
        old_code.setattr(HatchetDurability, '_patched', take_every_patch)
        old_code.setattr(_system_reminders_capability, '_build_compact_transcript', whole_window_goal)
        ref = await _trigger(scenario)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    assert {'output': 'done'} == first
    goal_section = scenario.calls[-1].split('Recent activity:')[0]
    assert 'Write a haiku about penguins.' in goal_section
    assert 'Calculate the invoice total for PO-17.' not in goal_section

    calls_before_reset = len(scenario.calls)
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_run_scoped_goal_subclass'] == first
    # The replay regenerates the reminder inline (it is no durable operation), so its prompts are recorded
    # anew: each must still name the window goal the run recorded before the patch.
    replay_prompts = scenario.calls[calls_before_reset:]
    assert replay_prompts
    for prompt in replay_prompts:
        replay_goal_section = prompt.split('Recent activity:')[0]
        assert 'Write a haiku about penguins.' in replay_goal_section
        assert 'Calculate the invoice total for PO-17.' not in replay_goal_section


async def test_run_scoped_goal_hook_not_taken_by_a_run_recorded_before_it(app: App, monkeypatch: pytest.MonkeyPatch):
    """A direct `LLMReminder` call outside `SystemReminders` replays its whole-window goal after a reset.

    Recording simulates code from before the change: the transcript is built without run scoping, as a run
    recorded on `main` was. On the candidate the direct call reads no published answer, so it keeps that goal.

    Not a VCR test: it pins the entries Hatchet records and replays for a direct reminder call; the models are
    `FunctionModel`s.
    """
    real_transcript = _system_reminders_capability._build_compact_transcript  # pyright: ignore[reportPrivateUsage]

    def whole_window_goal(messages: Sequence[ModelMessage], max_messages: int, run_id: str | None = None) -> str:
        return real_transcript(messages, max_messages, None)

    scenario = app.run_scoped_goal_hook
    with monkeypatch.context() as old_code:
        old_code.setattr(_system_reminders_capability, '_build_compact_transcript', whole_window_goal)
        ref = await _trigger(scenario)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    assert {'output': 'done'} == first
    goal_section = scenario.calls[-1].split('Recent activity:')[0]
    assert 'Write a haiku about penguins.' in goal_section
    assert 'Calculate the invoice total for PO-17.' not in goal_section

    calls_before_reset_hook = len(scenario.calls)
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_run_scoped_goal_hook'] == first
    # The replay calls the reminder inline again (it is no durable operation), so its prompts are recorded
    # anew: each must still name the window goal the run recorded before the patch.
    replay_prompts = scenario.calls[calls_before_reset_hook:]
    assert replay_prompts
    for prompt in replay_prompts:
        replay_goal_section = prompt.split('Recent activity:')[0]
        assert 'Write a haiku about penguins.' in replay_goal_section
        assert 'Calculate the invoice total for PO-17.' not in replay_goal_section


async def test_replay_patch_added_before_a_recorded_marker_is_not_taken(app: App, monkeypatch: pytest.MonkeyPatch):
    """A patch asked just before one whose marker a run recorded finds that other marker there and is not taken.

    The run was recorded on code that asked only `REPLAY_PATCH`, so at the position `EARLIER_PATCH` now asks for its
    marker the engine holds `REPLAY_PATCH`'s: a memo of the same kind with another key. Not a VCR test: it pins the
    entries Hatchet records and replays; the model is a `FunctionModel`.
    """
    real_patched = HatchetDurability._patched  # pyright: ignore[reportPrivateUsage]

    async def without_earlier_patch(self: HatchetDurability[object], patch_id: str) -> bool:
        return True if patch_id == EARLIER_PATCH else await real_patched(self, patch_id)

    scenario = app.replay_patch
    with monkeypatch.context() as old_code:
        old_code.setattr(HatchetDurability, '_patched', without_earlier_patch)
        ref = await _trigger(scenario)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = sorted(await durable_event_log(app.hatchet, task_run.external_id), key=lambda entry: entry.node_id)
    # The run's start time, `REPLAY_PATCH`'s marker, then the model request.
    assert [entry.kind.value for entry in log] == ['MEMO', 'MEMO', 'RUN']

    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=log[-1].node_id + 1, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()

    assert outputs['pydantic_ai_test_replay_patch'] == first == {'output': 'done'}
    # The engine refused `EARLIER_PATCH`'s marker for the other key, and `REPLAY_PATCH` then found its own.
    assert scenario.calls == ['earlier=True', 'gated=True', 'model', 'earlier=False', 'gated=True']
    after = await durable_event_log(app.hatchet, task_run.external_id)
    assert sorted((entry.node_id, entry.kind.value) for entry in after) == [
        (entry.node_id, entry.kind.value) for entry in log
    ]


async def test_model_error_keeps_its_type(app: App):
    """A model error raised in a model request task reaches the durable task as the error the model raised."""
    assert await app.run_failing_model.aio_run(Prompt(prompt='hi')) == {
        'type': 'ModelHTTPError',
        'status_code': '400',
        'body': "{'error': 'bad request'}",
    }


async def test_event_stream(app: App):
    """Tool events and the result are published from the durable task, and model token deltas from the model task."""
    ref = await app.run_streaming.aio_run(Prompt(prompt='What is the weather?'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        result = await ref.aio_result()
    # The topic keeps the run's events after it ends, so subscribing afterwards reads them all.
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = [event async for event in app.streaming_durability.stream_agent_events(ref.workflow_run_id)]

    assert [type(event).__name__ for event in events if not isinstance(event, PartDeltaEvent)] == [
        'PartStartEvent',
        'PartEndEvent',
        'FunctionToolCallEvent',
        'FunctionToolResultEvent',
        'PartStartEvent',
        'PartEndEvent',
        'FunctionToolCallEvent',
        'FunctionToolResultEvent',
        'PartStartEvent',
        'FinalResultEvent',
        'PartEndEvent',
        'AgentRunResultEvent',
    ]
    assert any(isinstance(event, PartDeltaEvent) for event in events)
    terminal = events[-1]
    assert isinstance(terminal, AgentRunResultEvent)
    assert terminal.result.output == RunOutput.model_validate(result).output == 'It is sunny.'


async def test_event_stream_of_failed_run(app: App):
    """A run that fails publishes no result, so its subscription ends early with the failure instead of waiting."""
    ref = await app.run_failing_model.aio_run(Prompt(prompt='hi'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = app.failing_durability.stream_agent_events(ref.workflow_run_id)
        assert [event async for event in events] == []
    assert events.result is None
    # Only the type: the stream may reach end users, and the message can carry the provider's error body.
    assert events.error == 'ModelHTTPError'


async def test_event_stream_ends_when_after_run_fails(app: App):
    """A capability's `after_run` failing the run still ends the subscription, though no `on_run_error` runs."""
    ref = await app.run_after_run_failing.aio_run(Prompt(prompt='hi'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'error': 'after_run failed'}
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = app.after_run_durability.stream_agent_events(ref.workflow_run_id)
        published = [type(event).__name__ async for event in events]
    assert 'AgentRunResultEvent' not in published
    assert events.error == 'RuntimeError'


async def test_event_stream_of_cancelled_run(app: App):
    """A run that cancels itself, as its `timeout=` does, ends the subscription with `RunCancelled`."""
    ref = await app.cancelling.run.aio_run(Prompt(prompt='hi'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'error': 'RunCancelled'}
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = app.cancelling.durability.stream_agent_events(ref.workflow_run_id)
        async for _event in events:
            pass
    assert events.error == 'RunCancelled'


async def test_event_stream_of_retried_run_ends_with_its_result(app: App):
    """A failed attempt that Hatchet retries publishes no error, so subscribers get the retry's result."""
    app.retried_run.attempts.clear()
    ref = await start(app.retried_run.run)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = app.retried_run.durability.stream_agent_events(ref.workflow_run_id)
        async for _event in events:
            pass
    assert app.retried_run.attempts == [0, 1]
    assert events.error is None
    assert events.result is not None


async def test_parallel_tool_results_are_published_in_call_order(app: App):
    """Parallel tool calls publish their results in call order, which a replay reproduces, not the order they finished in."""
    ref = await app.parallel.run.aio_run(Prompt(prompt='hi'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = [event async for event in app.parallel.durability.stream_agent_events(ref.workflow_run_id)]
    results = [event.part.tool_name for event in events if isinstance(event, FunctionToolResultEvent)]
    assert results == ['first', 'second']


async def test_a_sequential_run_stays_sequential(app: App):
    """A durable task orders a run's tool events by call, unless the run executes its tool calls one at a time."""
    assert await _run(app, 'execution_mode') == {'output': 'done'}
    assert app.scenarios['execution_mode'].calls == ['parallel_ordered_events', 'sequential']


async def test_strict_deps_cross_the_task_boundary(app: App):
    """`deps` cross as JSON, so a strict model's fields that JSON holds as strings, like a date, are read back."""
    assert await _run(app, 'strict_deps') == {'output': 'which_day=2026-01-01'}
    assert app.scenarios['strict_deps'].calls == ['date']


def test_request_sets_cross_sorted():
    """A set crosses as a sorted list, as its iteration order changes with the hash seed of the worker replaying it.

    A unit test: a run has one hash seed, so it can't show a replaying worker dumping the set in another order.
    """
    parameters = ModelRequestParameters(revealed_tool_names={'charlie', 'alpha', 'bravo'})
    payload = _sort_sets(
        _RequestWire, {'model_request_parameters': {'revealed_tool_names': list(parameters.revealed_tool_names)}}
    )
    assert payload == {'model_request_parameters': {'revealed_tool_names': ['alpha', 'bravo', 'charlie']}}


def test_engine_spec_names_hatchet_nondeterminism_error():
    """The engine spec names Hatchet's error for a replay that diverged from the event log as a nondeterminism error.

    That's what lets the shared durable layer let it fail the run, even raised in a Code Mode sandbox.
    A unit test: Hatchet only raises it on a replay that diverged, which a run of unchanged code doesn't make.
    """
    assert HATCHET_ENGINE_SPEC.nondeterminism_error_types == (NonDeterminismError,)


async def test_model_error_with_unencodable_body_crosses_as_text(app: App):
    """A model error whose body isn't UTF-8 crosses as its message instead of failing the task with an encoding error.

    The durable task can't rebuild an error that crossed as text, so the run fails with Hatchet's `TaskRunError`.
    """
    error = ModelHTTPError(status_code=400, model_name='rejecting', body=b'\xff')
    output = await _run(app, 'unencodable_model_error')
    assert output['error'] == 'TaskRunError'
    assert output['message'].startswith(f'_RetryableModelError: {error}\n')
    assert 'UnicodeDecodeError' not in output['message']


@pytest.mark.parametrize('kind', list(UNRETRYABLE_ERRORS))
async def test_errors_a_retry_cannot_fix_are_not_retried(app: App, kind: str):
    """A usage limit or workspace error fails a task the same way on every attempt, so it isn't retried."""
    app.unretryable.calls.clear()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await _result(app.unretryable.run, kind)
    assert app.unretryable.calls == [kind]


async def test_unserializable_tool_result_is_not_retried(app: App):
    """A tool result that can't be serialized fails the run with a `UserError`, without running the tool again."""
    app.unserializable.calls.clear()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await _result(app.unserializable.run)
    assert 'failed to be serialized' in output['error']
    assert app.unserializable.calls == ['make_object']


async def test_stream_failing_after_output_does_not_fall_back(app: App):
    """A stream that fails after producing output in its task is raised, not fallen back from, and its usage counts.

    The model request task delivers the output to the event handler before the durable task sees the stream, so the
    error crosses with what the stream produced, as outside durable execution, where only a stream that fails before
    its first event falls back.
    """
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await app.late_stream_failure.run.aio_run(Prompt(prompt='hello'))
    assert output == {'output': 'raised: stream broke', 'requests': 1, 'output_tokens': 1}
    assert app.late_stream_failure.calls == []


async def test_retry_on_model_errors_replaces_task_retries(app: App):
    """With `RetryOnModelErrors`, a failing model is retried as often as the capability says, not times the task's `retries`."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await _result(app.retrying.run) == {'type': 'ModelServerError'}
    assert app.retrying.calls == ['call', 'call']


async def test_non_durable_tool_runs_in_the_durable_task(app: App):
    """A tool with `durable=False` runs in the durable task's own code, not in a child task, where `ctx.in_flight` is refused."""
    assert await _result(app.run_inline_tool) == {'ran': True}
    assert app.inline_tool_contexts == ['DurableContext']
    # Hatchet identifies child tasks by spawn order, so work running alongside the run is refused (see #16537).
    assert app.inline_in_flight_errors == snapshot(
        [
            '`ctx.in_flight` is not supported in Hatchet runs yet: Hatchet identifies each recorded task by the order it starts in, so on recovery work running alongside the run could start its tasks in a different order and read the recorded result of another task (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.'
        ]
    )


async def test_outside_durable_task_is_transparent(app: App):
    """Outside a durable task the agent runs in-process, without spawning tasks, `timeout=` included."""
    agent = Agent(TestModel(), name='transparent', capabilities=[HatchetDurability(app.hatchet)])
    result = await agent.run('hi', timeout=60)
    assert result.output == 'success (no tool calls)'


def test_hatchet_task_name_escapes_invalid_characters():
    """Hatchet names allow letters, digits, `.`, `-` and `_`; everything else is escaped deterministically.

    A unit test: a run registers only the names its agents give, so it can't show every character escaped.
    """
    assert hatchet_task_name('my agent__function_toolset__<agent>.call_tool') == (
        'my-20-agent__function_toolset__-3c-agent-3e-.call_tool'
    )


def test_hatchet_task_names_never_collide():
    """`-` introduces an escape and is escaped itself, so different names never become the same task name.

    A unit test: a run registers only the names its agents give, so it can't show that no two names collide.
    """
    names = ['toolset__a/b', 'toolset__a-2f-b', 'toolset__a_x2f_b', 'toolset__a-b']
    assert len({hatchet_task_name(name) for name in names}) == len(names)


def test_invalid_task_config(app: App):
    """An unknown task config key fails when the capability is created, not when the task runs."""
    with pytest.raises(UserError, match=r"`task_config` has unknown Hatchet task config keys: \['timeout'\]"):
        HatchetDurability(app.hatchet, task_config={'timeout': 1})  # pyright: ignore[reportArgumentType]


def test_stream_agent_events_needs_event_stream(app: App):
    with pytest.raises(UserError, match='has no `event_stream`'):
        app.durability.stream_agent_events('run-id')


async def _result(run: Standalone[Prompt, OutputT], prompt: str = 'hi') -> OutputT:
    ref = await start(run, prompt)
    return await ref.aio_result()


async def _trigger(scenario: Scenario) -> TaskRunRef[Prompt, dict[str, Any]]:
    """Forget what `scenario` saw and start one run of its durable task."""
    scenario.calls.clear()
    return await start(scenario.run)


async def _run(app: App, name: str) -> dict[str, Any]:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        ref = await _trigger(app.scenarios[name])
        return await ref.aio_result()


async def test_mcp_and_dynamic_toolset_tools_run_in_tasks(app: App):
    """Tools of an MCP server and of a `DynamicToolset` are listed and called from tasks, and their results return."""
    assert await _run(app, 'toolsets') == {'output': 'celsius_to_fahrenheit=212, double=42'}


@pytest.mark.parametrize(
    ('rebuilt', 'difference'),
    [
        pytest.param('requires_approval', "`kind` is 'unapproved' rather than 'function'", id='requires_approval'),
        pytest.param('other_arguments', '`parameters_json_schema` differs', id='other_arguments'),
    ],
)
async def test_refuses_dynamic_tool_rebuilt_differently_in_task(app: App, rebuilt: str, difference: str):
    """A tool the factory rebuilds differently in the call's task is refused, not run under the dispatched definition."""
    assert await _run(app, f'rebuilt_dynamic_tool_{rebuilt}') == {
        'error': 'UserError',
        'message': (
            "Tool 'refund' in dynamic toolset 'refund_toolset' was rebuilt inside the durable unit differently from "
            f'the definition it was discovered with: {difference}. The dynamic toolset function returned a different '
            'tool for the call than at discovery, so the call was refused rather than run under a definition it does '
            'not match. Make the function return the same tool for a given name regardless of call-time context such '
            'as `ctx.usage`, which differs between discovery and the call.'
        ),
    }
    assert app.scenarios[f'rebuilt_dynamic_tool_{rebuilt}'].calls == []


async def test_only_dynamic_tool_call_task_inputs_carry_the_discovered_fingerprint(app: App):
    """A function tool call's task input has no `discovered_fingerprint` key, so it's what it was before the key existed.

    A dynamic tool call's input recorded before the key existed decodes with no fingerprint, which runs the call
    unchecked, as it did then.
    """
    transports = HatchetParameterTransports(_bound_durability(app, 'fingerprint_inputs'))
    toolset = FunctionToolset[Any]([double], id='tools')
    dynamic = DynamicToolset[Any](lambda ctx: toolset, id='dynamic')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['double']
    function_input = transports.function_call(toolset).dump(
        ToolsetCallToolParams('double', tool_args={'x': 1}, ctx=ctx, tool=tool)
    )
    assert isinstance(function_input.params, dict)
    assert 'discovered_fingerprint' not in function_input.params

    dynamic_transport = transports.dynamic_call(dynamic)
    dynamic_input = dynamic_transport.dump(
        DynamicToolsetCallToolParams(
            'double', tool_args={'x': 1}, ctx=ctx, tool_def=tool.tool_def, discovered_fingerprint='fingerprint'
        )
    )
    assert isinstance(dynamic_input.params, dict)
    assert dynamic_transport.load(dynamic_input, runtime=None).discovered_fingerprint == 'fingerprint'

    del dynamic_input.params['discovered_fingerprint']
    assert dynamic_transport.load(dynamic_input, runtime=None).discovered_fingerprint is None


async def test_capability_operation_task_input_from_2_82_decodes_without_the_history_processed_flag(app: App):
    """A task input dispatched by 2.82.0 carries a `_history_processed` flag, which never reaches the run context.

    Not a VCR test: the claim is about decoding a task input, which only a 2.82.0 worker or a hand-built one carries,
    and no provider request is involved.
    """
    from pydantic_ai.durable_exec._capability_operation import CapabilityOperationParams

    class BeforeModelRequest(AbstractCapability[Any]):
        id = 'before'

        @durable_operation('before_model_request')
        async def before_model_request(  # pragma: no cover - only its declaration is used
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            return request_context

    durability = HatchetDurability[Any](app.hatchet)
    agent = Agent(TestModel(), name='history_processed_inputs', capabilities=[BeforeModelRequest(), durability])
    bound = next(cap for cap in leaf_capabilities(agent.root_capability) if isinstance(cap, HatchetDurability))
    declaration = bound._capability_declarations[('before', 'before_model_request')]  # pyright: ignore[reportPrivateUsage]
    transport = HatchetParameterTransports(bound).capability_operation(declaration)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)

    task_input = transport.dump(CapabilityOperationParams(ctx, arguments={}, model_id='test'))
    assert isinstance(task_input.params, dict)
    serialized_run_context = task_input.params['serialized_run_context']
    assert isinstance(serialized_run_context, dict)
    assert '_history_processed' not in serialized_run_context
    serialized_run_context['_history_processed'] = True

    params = transport.load(task_input, runtime=None)

    assert (params.run_context.run_id, params.run_context.run_step, params.model_id) == ('run', 1, 'test')
    assert not hasattr(params.run_context, '_history_processed')
    assert not params.history_processed


async def test_mcp_app_tool_input_crosses_into_its_task(app: App):
    """The task has no message history, and `tool_input` still holds the model's arguments, not the hook's."""
    assert await _run(app, 'mcp_app') == {'output': "{'city': 'a'}"}


async def test_json_tool_argument_crosses_into_its_task(app: App):
    """A `Json` argument crosses as JSON text again, so the tool's task validates it back to the parsed value."""
    assert await _run(app, 'json_argument') == {'output': 'total=3'}
    assert app.scenarios['json_argument'].calls == ['dict']


async def test_computed_field_tool_argument_crosses_into_its_task(app: App):
    """A model argument with a computed field and `extra='forbid'` revalidates in the tool's task.

    A file item keeps the `media_type` and `identifier` its caller set.
    """
    assert await _run(app, 'computed_field_argument') == snapshot({'output': 'place=4, ship=n:8, show=image/png/i'})
    assert sorted(app.scenarios['computed_field_argument'].calls) == snapshot(['ImageUrl', '_Order', 'list[_Order]'])


async def test_computed_field_tool_argument_task_input_is_unchanged(app: App):
    """The task input of a call whose argument has computed fields still carries them, as it did before they were
    left out at revalidation, so a durable task recorded before that replays its child task with the same input.

    Not a VCR test: no model request is involved, only the transport's dump of a call's arguments.
    """

    async def place(order: _Order) -> int:  # pragma: no cover - only its schema is used
        return order.doubled

    transports = HatchetParameterTransports(_bound_durability(app, 'computed_field_inputs'))
    toolset = FunctionToolset[Any]([place], id='tools')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['place']
    tool_args = dump_function_call_args(transports, toolset, tool, {'order': _Order(qty=2)})
    task_input = transports.function_call(toolset).dump(
        ToolsetCallToolParams('place', tool_args=tool_args, ctx=ctx, tool=tool)
    )
    assert isinstance(task_input.params, dict)
    assert task_input.params['tool_args'] == {'order': {'qty': 2, 'doubled': 4}}

    # Arguments the schema rejects for anything but a computed field fail the task as they did, as do ones of a call
    # whose task input didn't carry the tool's definition.
    # Neither way does the error hold or chain the arguments.
    for args, call_tool in [
        ({'order': {'qty': 'secret', 'doubled': 4}}, tool),
        ({'order': {'qty': 'secret'}}, tool),
        ({'order': {'qty': 2, 'doubled': 4}}, None),
    ]:
        with pytest.raises(ValidationError) as exc_info:
            await transports.prepare_function_call(
                toolset, ToolsetCallToolParams('place', tool_args=args, ctx=ctx, tool=call_tool)
            )
        assert_holds_no_input(exc_info.value)


async def test_file_shaped_tool_data_comes_back_as_data(app: App):
    """`FunctionToolset.returns_file_shaped_data`: the tool's task hands its plain data back unchanged, with no file
    part in the request after it and no file downloaded, as in process. Hatchet's support table lists the cell."""
    with refusing_file_downloads() as attempted:
        assert await _run(app, 'file_shaped_data') == {'output': FILE_SHAPED_DATA_KEPT}
    assert attempted == []
    assert engine_table('hatchet').support.get('FunctionToolset.returns_file_shaped_data') == Support('supported')


async def test_lost_trigger_reply_starts_one_run(app: App, monkeypatch: pytest.MonkeyPatch):
    """A scenario's task runs once even when the client can't read the reply to its trigger and sends it again."""
    # gRPC has no public hook that damages a reply after the server has handled the request, so patch where it parses one.
    deserialize: Callable[[bytes, object], object] = grpc._common.deserialize  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    lost: list[bytes] = []

    def lose_first_trigger_reply(serialized: bytes, deserializer: object) -> object:
        if not lost and getattr(deserializer, '__self__', None) is workflows_pb2.TriggerWorkflowResponse:
            lost.append(serialized)
            serialized = b'\xff'
        return deserialize(serialized, deserializer)  # pyright: ignore[reportUnknownVariableType]

    monkeypatch.setattr('grpc._common.deserialize', lose_first_trigger_reply)
    monkeypatch.setattr(app.hatchet.config.tenacity, 'wait', tenacity.wait_none)
    assert await _run(app, 'json_argument') == {'output': 'total=3'}
    assert len(lost) == 1
    assert app.scenarios['json_argument'].calls == ['dict']


async def test_workspace_calls_run_in_tasks(app: App):
    """A tool's calls on the agent's workspace cross into tasks and back."""
    assert await _run(app, 'workspace') == {'output': '{"round_trip":"workspace content"}'}


async def test_repo_context_makes_its_calls_one_at_a_time(app: App, monkeypatch: pytest.MonkeyPatch):
    """Hatchet can't scope concurrent tasks, so a load makes the calls it made before it could make them together.

    Without `AGENTS.md`, asking ahead would also ask where it leads. Not a VCR test: it counts workspace calls.
    """
    patched = HatchetDurability._patched  # pyright: ignore[reportPrivateUsage]

    async def before_the_patch(self: HatchetDurability[object], patch_id: str) -> bool:
        return patch_id != 'pydantic_ai_harness:repo_context_look_ahead' and await patched(self, patch_id)

    calls = app.scenarios['repo_context'].calls
    with monkeypatch.context() as before_upgrade:
        before_upgrade.setattr(HatchetDurability, '_patched', before_the_patch)
        await _run(app, 'repo_context')
    before = list(calls)
    calls.clear()
    await _run(app, 'repo_context')
    assert calls == before
    assert 'stat AGENTS.md' in before and 'realpath AGENTS.md' not in before


async def test_capability_durable_operation_runs_in_a_task(app: App):
    """A capability's `@durable_operation` method runs in a child task, not in the durable task."""
    assert await _run(app, 'capability_operation') == {'output': 'success (no tool calls)'}
    assert app.scenarios['capability_operation'].calls == ['Context']


async def test_durable_hook_can_reroute_the_request(app: App):
    """A `RetryModelRequest` a hook raises in its task reaches the attempt loop, which moves to the named model."""
    assert await _run(app, 'reroute') == {'output': 'from the rerouted model'}


async def test_durable_hook_cannot_reroute_to_a_model_instance(app: App):
    """A model instance can't cross out of a hook's task, so naming one fails the run with a `UserError`."""
    output = await _run(app, 'reroute_to_instance')
    assert output['error'] == 'UserError'
    assert 'can only name the model to attempt by its name' in output['message']


async def test_event_stream_handler_gets_tool_events(app: App):
    """The `event_stream_handler` gets the events the durable task produces, like tool calls and their results."""
    assert await _run(app, 'event_handler') == {'output': '{"ping":"pong"}'}
    assert {'function_tool_call', 'function_tool_result'} <= set(app.scenarios['event_handler'].calls)


async def test_compaction_and_token_counting_run_in_tasks(app: App):
    """A capability compacting the history and a usage limit counting tokens each call the model from a task."""
    assert await _run(app, 'compaction') == {'output': 'saw 2 messages'}
    assert sorted(app.scenarios['compaction'].calls) == ['compact', 'count', 'count']


async def test_suspended_response_over_the_limit_is_cancelled(app: App):
    """A suspended response that takes the run over its usage limit is cancelled at the provider before the run fails."""
    (model,) = CONTINUATION_MODELS
    model.cancelled.clear()
    output = await _run(app, 'continuation')
    assert output['error'] == 'UsageLimitExceeded'
    assert [response.provider_response_id for response in model.cancelled] == ['cont2']


async def test_agent_constructed_in_a_durable_task_is_refused(app: App):
    """An agent constructed inside a durable task can't register its tasks with the running worker."""
    output = await _run(app, 'construct_in_task')
    assert output['error'] == 'UserError'
    assert 'must be constructed outside of a Hatchet durable task' in output['message']


async def test_retry_on_model_errors_added_for_the_run_is_refused(app: App):
    """A `RetryOnModelErrors` that only a `DynamicCapability` returns fails the run, as the model task would retry too."""
    output = await _run(app, 'dynamic_retry')
    assert output['error'] == 'UserError'
    assert 'must be one of the capabilities the agent is built with' in output['message']


async def test_per_run_capability_adding_only_instructions_is_allowed(app: App):
    assert await _run(app, 'per_run_instructions') == {'output': 'done'}


async def test_per_run_capability_with_durable_operation_is_refused(app: App):
    output = await _run(app, 'per_run_operation')
    assert output['error'] == 'UserError'
    assert 'not supported: _PerRunOperation' in output['message']


async def test_model_registered_after_construction_runs_in_the_model_task(app: App):
    assert await _run(app, 'registered_model') == {'output': 'from the registered model'}
    assert app.scenarios['registered_model'].calls == ['Context']


async def test_tool_with_false_metadata_runs_in_the_durable_task(app: App):
    """An async function tool with `'hatchet': False` metadata runs in the durable task, not in a child task."""
    assert await _run(app, 'inline_metadata') == {'output': '{"tool":"ran"}'}
    assert app.scenarios['inline_metadata'].calls == ['DurableContext']


async def test_tool_metadata_can_set_run_options(app: App):
    """A tool's `'hatchet'` metadata can set the options of each run of its task, like its priority."""
    assert await _run(app, 'run_option_metadata') == {'output': '{"tool":"ran"}'}
    assert app.scenarios['run_option_metadata'].calls == ['Context']


@pytest.mark.parametrize(
    'name, message',
    [
        pytest.param('sync_inline_metadata', 'non-async tools run in threads', id='sync-tool'),
        pytest.param('dynamic_inline_metadata', 'only function tools can run outside a task', id='dynamic-tool'),
        pytest.param('invalid_metadata', "invalid `'hatchet'` metadata: expected a dict or `False`", id='not-a-dict'),
        pytest.param(
            'registration_option_metadata', "Hatchet task options ['retries'] are fixed", id='registration-key'
        ),
    ],
)
async def test_invalid_tool_metadata_fails_the_run(app: App, name: str, message: str):
    """Tool `'hatchet'` metadata that Hatchet can't honour fails the run with a `UserError` naming the problem."""
    output = await _run(app, name)
    assert output['error'] == 'UserError'
    assert message in output['message']


async def _stream_run(app: App, name: str) -> tuple[dict[str, Any], HatchetAgentRunEvents[Any], list[Any]]:
    scenario = app.streams[name]
    ref = await scenario.run.aio_run(Prompt(prompt='What is the weather?'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with scenario.durability.stream_agent_events(ref.workflow_run_id) as events:
            published = [event async for event in events]
    return output, events, published


async def test_result_the_stream_cannot_carry_ends_the_stream(app: App):
    """A result that can't be published fails the run and ends the subscription with the error, not a result."""
    output, events, published = await _stream_run(app, 'unpublishable')
    assert output['error'] == 'PydanticSerializationError'
    assert not any(isinstance(event, AgentRunResultEvent) for event in published)
    assert events.error == 'PydanticSerializationError'


async def test_event_stream_publishes_only_selected_events(app: App):
    """`HatchetEventStream(events=...)` selects the model task's events to publish, here all but token deltas."""
    _, events, published = await _stream_run(app, 'filtered')
    assert published
    assert not any(isinstance(event, PartDeltaEvent) for event in published)
    assert isinstance(published[-1], AgentRunResultEvent)
    assert events.result is not None


async def test_event_stream_resumes_after_its_cursor(app: App):
    """A subscription resumed from the cursor of the last event read yields the events after it."""
    scenario = app.streams['filtered']
    ref = await scenario.run.aio_run(Prompt(prompt='What is the weather?'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        everything = [event async for event in scenario.durability.stream_agent_events(ref.workflow_run_id)]
        async with scenario.durability.stream_agent_events(ref.workflow_run_id) as first_read:
            first = await anext(first_read)
        resumed = scenario.durability.stream_agent_events(ref.workflow_run_id, cursor=first_read.cursor)
        rest = [event async for event in resumed]
    assert [first, *rest] == everything


async def test_event_stream_resubscribes_when_the_server_hangs_up(app: App, monkeypatch: pytest.MonkeyPatch):
    """A subscription the server hangs up before the run ends is picked up again after the last event read.

    The server hangs up a subscription after it has been idle for a while; the SDK's subscription is replaced by one
    that hangs up after each event, so the test doesn't wait that long.
    """
    scenario = app.streams['filtered']
    ref = await scenario.run.aio_run(Prompt(prompt='What is the weather?'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        everything = [event async for event in scenario.durability.stream_agent_events(ref.workflow_run_id)]
    subscribe = app.hatchet.streams.aio_subscribe
    subscriptions: list[str | None] = []

    async def hang_up_after_one(topic: str, *, namespace: str = '', cursor: str | None = None) -> AsyncIterator[Any]:
        subscriptions.append(cursor)
        async for item in subscribe(topic, namespace=namespace, cursor=cursor):  # pragma: no branch
            yield item
            return

    monkeypatch.setattr(app.hatchet.streams, 'aio_subscribe', hang_up_after_one)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        resubscribed = [event async for event in scenario.durability.stream_agent_events(ref.workflow_run_id)]
    assert resubscribed == everything
    assert len(subscriptions) == len(everything)


def _scripted_subscriptions(
    script: list[list[str]], subscriptions: list[str | None]
) -> Callable[[str | None], AsyncIterator[StreamEvent]]:
    """A subscription factory whose Nth subscription yields the Nth script entry's message IDs, then ends.

    An ID starting with `error` publishes a terminal error message, which ends the iterator.
    """
    remaining = iter(script)

    async def subscription(ids: list[str]) -> AsyncIterator[StreamEvent]:
        for message_id in ids:
            message = {'id': message_id, 'error': 'Boom'} if message_id.startswith('error') else {'id': message_id}
            yield StreamEvent(payload=json.dumps(message).encode(), cursor=f'cursor-{message_id}')

    def subscribe(cursor: str | None) -> AsyncIterator[StreamEvent]:
        subscriptions.append(cursor)
        return subscription(next(remaining))

    return subscribe


def _record_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(_event_stream, 'anyio', SimpleNamespace(sleep=sleep))
    return sleeps


async def test_event_stream_backs_off_while_subscriptions_end_without_a_message(monkeypatch: pytest.MonkeyPatch):
    """A subscription that ends at once without a message is retried after a growing wait, reset by a message.

    A subscription that delivered a message, even one already yielded, is picked up again at once, as before.
    """
    sleeps = _record_sleeps(monkeypatch)
    subscriptions: list[str | None] = []
    script = [[], [], [], [], ['seen'], ['seen'], [], [], ['error']]
    events = HatchetAgentRunEvents(_scripted_subscriptions(script, subscriptions), topic='topic', output_type=str)
    events._seen.add('seen')  # pyright: ignore[reportPrivateUsage]
    assert [event async for event in events] == []
    assert events.error == 'Boom'
    assert sleeps == [0.1, 0.2, 0.4, 0.8, 0.1, 0.2]
    assert subscriptions == [None] * 5 + ['cursor-seen'] * 4


async def test_event_stream_gives_up_after_too_many_empty_subscriptions(monkeypatch: pytest.MonkeyPatch):
    """Subscriptions that keep ending at once without a message, as when durable streams are off, raise an error."""
    sleeps = _record_sleeps(monkeypatch)
    subscriptions: list[str | None] = []
    events = HatchetAgentRunEvents(_scripted_subscriptions([[]] * 20, subscriptions), topic='my-topic', output_type=str)
    with pytest.raises(UserError, match="topic 'my-topic' ended without a message 20 times in a row"):
        await anext(events)
    assert sleeps == [0.1, 0.2, 0.4, 0.8, 1.6, 3.2] + [5.0] * 13
    assert len(subscriptions) == 20
    assert [event async for event in events] == []


async def test_event_stream_idle_hang_up_without_a_message_is_not_backed_off(monkeypatch: pytest.MonkeyPatch):
    """A subscription hung up for being idle, like one waiting on a long tool call, is picked up again at once."""
    sleeps = _record_sleeps(monkeypatch)
    monkeypatch.setattr(_event_stream, '_IDLE_HANGUP_SECONDS', 0.0)
    subscriptions: list[str | None] = []
    script: list[list[str]] = [[] for _ in range(30)]
    script.append(['error'])
    events = HatchetAgentRunEvents(_scripted_subscriptions(script, subscriptions), topic='topic', output_type=str)
    assert [event async for event in events] == []
    assert events.error == 'Boom'
    assert sleeps == []
    assert len(subscriptions) == 31


@pytest.mark.parametrize(
    'code, error',
    [
        pytest.param(grpc.StatusCode.PERMISSION_DENIED, 'UserError', id='durable-streams-disabled'),
        pytest.param(grpc.StatusCode.INTERNAL, 'TaskRunError', id='other-error'),
    ],
)
async def test_event_stream_publish_failure_fails_the_run(
    app: App, monkeypatch: pytest.MonkeyPatch, code: grpc.StatusCode, error: str
):
    """A tenant without durable streams fails the run with a `UserError` saying so; another publish error fails it too.

    The model request task publishes the first events, so any other error reaches the durable task as its failure.

    The embedded engine enables durable streams for its only tenant, so the SDK's publish is replaced by one that
    fails as the engine does for a tenant without them.
    """

    async def fail(*args: Any, **kwargs: Any) -> None:
        raise grpc.aio.AioRpcError(code, grpc.aio.Metadata(), grpc.aio.Metadata(), details='durable streams')

    monkeypatch.setattr(app.hatchet.streams, 'aio_publish', fail)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await app.streams['filtered'].run.aio_run(Prompt(prompt='What is the weather?'))
    assert output['error'] == error


@pytest.mark.parametrize('fails', [False, True])
async def test_event_stream_outside_durable_task_publishes_nothing(
    app: App, monkeypatch: pytest.MonkeyPatch, fails: bool
):
    """Outside a durable task, an agent with `event_stream` streams to its handler in-process, succeeding or failing."""

    async def publish(*args: Any, **kwargs: Any) -> None:
        raise AssertionError('published outside a durable task')  # pragma: no cover

    monkeypatch.setattr(app.hatchet.streams, 'aio_publish', publish)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if fails:
            raise ModelHTTPError(status_code=400, model_name='rejecting')
        return ModelResponse(parts=[TextPart('in-process')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        respond(messages, info)
        yield 'in-process'

    async def consume(ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in events:
            pass

    agent = Agent(
        FunctionModel(respond, stream_function=stream),
        name='outside',
        capabilities=[HatchetDurability(app.hatchet, event_stream=True, event_stream_handler=consume)],
    )
    if fails:
        with pytest.raises(ModelHTTPError):
            await agent.run('hi')
    else:
        assert (await agent.run('hi')).output == 'in-process'


def test_backend_needs_an_agent(app: App):
    """A `HatchetDurability` registers its tasks when attached to an agent, so it has none to run before that."""
    with pytest.raises(UserError, match='must be attached to an agent before its tasks are used'):
        HatchetDurability(app.hatchet).get_durable_operation_backend()


def test_stream_agent_events_needs_one_agent(app: App):
    """The stream to read is the agent's, so the capability must be attached to one agent, or be given a `name`."""
    unattached = HatchetDurability(app.hatchet, event_stream=True)
    with pytest.raises(UserError, match='must be attached to an agent before its events can be streamed'):
        unattached.stream_agent_events('run-id')
    shared = HatchetDurability(app.hatchet, event_stream=True)
    Agent(TestModel(), name='first', capabilities=[shared])
    Agent(TestModel(), name='second', capabilities=[shared])
    with pytest.raises(UserError, match=r"attached to agents \['first', 'second'\]"):
        shared.stream_agent_events('run-id')


def test_stream_agent_events_of_named_capability(app: App):
    """A capability given a `name` reads that agent's stream without being attached to it."""
    assert HatchetDurability(app.hatchet, event_stream=True, name='named').stream_agent_events('run-id').cursor is None


async def test_deps_type_given_to_the_capability(app: App):
    """A `deps_type` given to the capability of an agent without one is what `deps` cross a task boundary as."""
    assert await _run(app, 'deps_type') == {'output': 'which_day=2026-01-01'}
    assert app.scenarios['deps_type'].calls == ['date']


def test_non_retryable_model_errors_are_ignored_with_retry_on_model_errors(app: App):
    """`RetryOnModelErrors` does the retrying of model errors, so a custom `non_retryable_model_errors` is ignored."""
    durability = HatchetDurability(app.hatchet, non_retryable_model_errors=(ModelHTTPError,))
    with pytest.warns(UserWarning, match='`non_retryable_model_errors` is ignored'):
        Agent(TestModel(), name='ignored_errors', capabilities=[RetryOnModelErrors(), durability])


async def test_provider_retry_after_is_waited_before_the_retry(app: App):
    """A model error asking for a wait fails its task with Hatchet's `RetryAfterError`, and the retry recovers."""
    assert await _run(app, 'retry_after') == {'output': 'recovered'}
    assert app.scenarios['retry_after'].calls == ['call', 'call']


async def test_retry_on_model_errors_waits_on_a_durable_sleep(app: App):
    """`RetryOnModelErrors` waits between attempts in the durable task, which a replay doesn't wait again."""
    assert await _run(app, 'durable_sleep') == {'output': 'recovered'}
    assert app.scenarios['durable_sleep'].calls == ['call', 'call']


async def test_tools_of_capability_without_id_replay(app: App):
    """A tool from a capability without an `id` crosses under a key a replay reproduces, so its result is replayed."""
    scenario = app.scenarios['anonymous_capability']
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    await app.hatchet.runs.aio_reset_durable_task(
        task_run.external_id, node_id=max(entry.node_id for entry in log) + 1, branch_id=1
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_anonymous_capability'] == first == {'output': '{"note":"noted"}'}
    assert scenario.calls == ['note']


async def test_dynamic_toolset_tools_replay(app: App):
    """A durable task whose agent uses a `DynamicToolset` replays its child tasks' results after a reset.

    The dynamic tool's schema reaches the model request's input from the discovery task's result, and the call's
    arguments from the model request's result, so they only match the recorded inputs if both come out the same
    whether read live or back from Hatchet's storage.
    """
    scenario = app.scenarios['dynamic_toolset_replay']
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    await app.hatchet.runs.aio_reset_durable_task(
        task_run.external_id, node_id=max(entry.node_id for entry in log) + 1, branch_id=1
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_dynamic_toolset_replay'] == first == {'output': 'book=booked 2 of a'}
    assert scenario.calls == ['book']


async def _child_task_count(app: App, scenario: Scenario) -> int:
    """How many child tasks a run of `scenario`'s durable task started, from the durable task's event log."""
    ref = await _trigger(scenario)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await ref.aio_result()
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    return sum(entry.kind.value == 'RUN' for entry in log)


async def test_deferred_capability_toolset_runs_in_tasks_only_once_loaded(app: App):
    """Hatchet runs the tool only after the capability loads.

    A provider cassette can't show which child tasks Hatchet records or whether a task enters the toolset.
    """
    quiet, loading = app.scenarios['deferred_quiet'], app.scenarios['deferred_loading']

    # Only the model request, as a child task: nothing was listed, entered or run for the unloaded toolset.
    assert await _child_task_count(app, quiet) == 1
    assert quiet.calls == ['model']

    loading_tasks = await _child_task_count(app, loading)
    # The request that loads the capability comes before the toolset is entered or listed, and the tool, which only the
    # load makes visible, runs after it.
    assert loading.calls[0] == 'model'
    assert loading.calls.count('invoice_status') == 1
    # Three model requests (the load, the tool call, the answer) and the tool call's task, which the quiet run has none of.
    assert loading_tasks >= 4


async def test_run_cancelled_from_outside_publishes_no_outcome(app: App):
    """A run cancelled by its durable task, not by itself, publishes no error: Hatchet may yet resume an evicted task.

    The durable task runs the agent again afterwards, on the same topic, so the subscription ends with that run's
    result, which it would not if the cancelled run had published an error.
    """
    scenario = app.streams['externally_cancelled']
    ref = await scenario.run.aio_run(Prompt(prompt='hi'), wait_for_result=False)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'cancelled': True, 'output': 'done'}
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        events = scenario.durability.stream_agent_events(ref.workflow_run_id)
        async for _event in events:
            pass
    assert events.error is None
    assert events.result is not None
    assert events.result.output == 'done'


def test_one_capability_on_agents_of_one_name_streams_that_name(app: App):
    """Agents of the same name share a topic, so a capability attached to each still knows whose stream to read."""
    shared = HatchetDurability(app.hatchet, event_stream=True)
    Agent(TestModel(), name='twin', capabilities=[shared])
    Agent(TestModel(), name='twin', capabilities=[shared])
    assert shared.stream_agent_events('run-id').cursor is None


def test_context_rebuilt_in_a_task_has_no_capability_keys(app: App):
    """A run context rebuilt inside a task has no capability registry, so reading one says what's missing.

    A unit test: no task dumps the context it was handed into another task, so no run reaches the empty
    replacements through a task boundary.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    rebuilt = HatchetRunContext.deserialize_run_context(HatchetRunContext.serialize_run_context(ctx), deps=None)
    with pytest.raises(UserError, match="is not available on 'HatchetRunContext' inside a Hatchet task"):
        rebuilt.capabilities
    assert stable_capability_ids(rebuilt) == {}


async def test_tool_capability_without_an_id_serializes_its_stable_key():
    """The capability a tool call's payload names gets the same stable key as the capability sets do.

    A capability with no `id` is keyed with a random suffix every run, which a replayed child task's input would not
    match. A unit test: it checks the payload, which every task run would only show by its replay passing.
    """
    payloads: list[dict[str, Any]] = []
    owner = Capability[None]()

    @owner.tool
    def owned(ctx: RunContext[None]) -> str:
        payloads.append(HatchetRunContext.serialize_run_context(ctx))
        return 'ok'

    await Agent(TestModel(), deps_type=type(None), capabilities=[owner]).run('hello')
    [payload] = payloads
    assert re.fullmatch(r'<[a-z0-9_]+:0>', payload['_tool_capability_id'])
    assert payload['_tool_capability_id'] in payload['active_capability_ids']


def _bound_durability(app: App, agent_name: str) -> HatchetDurability[Any]:
    agent = Agent(TestModel(), name=agent_name, capabilities=[HatchetDurability(app.hatchet)])
    return next(cap for cap in leaf_capabilities(agent.root_capability) if isinstance(cap, HatchetDurability))


async def test_tool_removed_during_the_run_fails_its_task(app: App):
    """A tool call whose tool the worker's toolset no longer has fails with a `UserError` saying why.

    A unit test: the worker and the durable task share one process here, so their toolsets can't differ in a run.
    """
    transports = HatchetParameterTransports(_bound_durability(app, 'removed_tool'))
    before = FunctionToolset[Any]([double], id='tools')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await before.get_tools(ctx))['double']
    payload = transports.function_call(before).dump(
        ToolsetCallToolParams('double', tool_args={'x': 1}, ctx=ctx, tool=tool)
    )
    with pytest.raises(UserError, match="Tool 'double' not found in toolset 'tools'"):
        transports.function_call(FunctionToolset[Any](id='tools')).load(payload, runtime=None)


def test_cancel_without_run_context_crosses_without_one(app: App):
    """Cancelling a suspended response needs no run context, so one without crosses into its task as is.

    A unit test: a run always cancels with its context, so only a direct call crosses without one.
    """
    transport = HatchetParameterTransports(_bound_durability(app, 'cancel_without_context')).cancel_suspended_response()
    response = ModelResponse(parts=[TextPart('suspended')], provider_response_id='job')
    params = ModelCancelSuspendedResponseParams('model', response=response, run_context=None)
    loaded = transport.load(transport.dump(params), runtime=None)
    assert (loaded.model_id, loaded.response, loaded.run_context) == ('model', response, None)


@pytest.mark.parametrize(
    'message',
    [
        pytest.param('pydantic_ai_error:{"kind": "user_error"', id='cut-short'),
        pytest.param('pydantic_ai_error:{"kind": "unknown"}', id='unknown-kind'),
    ],
)
def test_task_failure_that_cannot_be_rebuilt_crosses_as_itself(message: str):
    """A task failure whose encoded error is cut short or of a kind it doesn't know is raised as Hatchet's own error.

    A unit test: every task encodes its errors in full, with a kind this version rebuilds.
    """
    error = TaskRunError(message, 'NonRetryableError', '', None)
    assert _rebuild_error(error) is None


@pytest.mark.parametrize(
    'output_mode',
    [pytest.param(None, id='response'), pytest.param('tool', id='response-with-output-mode')],
)
def test_model_error_keeps_what_its_stream_produced(output_mode: StructuredOutputMode | None):
    """A streamed model request's failure crosses the task with what it produced, and its resolved output mode.

    A unit test: a `FallbackModel` stream that fails partway marks the error with the mode the answering model
    resolved, and the run needs it back to replay the partial response; an error without one still loads.
    """
    streamed = ModelResponse(parts=[TextPart('partial')], model_name='backup')
    error = ModelHTTPError(status_code=500, model_name='backup', body='boom')
    mark_streamed_before_failing(error, streamed)
    if output_mode is not None:
        mark_resolved_output_mode(error, output_mode)
    rebuilt = _rebuild_error(TaskRunError(_model_error_message(error), 'NonRetryableError', '', None))
    assert rebuilt is not None
    assert streamed_before_failing(rebuilt) == streamed
    assert resolved_output_mode(rebuilt) == output_mode


def test_model_error_keeps_its_attempt_timing():
    """A model error crosses the task with the timing of the request it ended, which the run records on the attempt.

    A unit test: `test_fallback_run_recovers_with_its_failed_attempts` shows a replay needs it, and an error a task
    encoded before the timing was carried, which no run of this version can produce, still rebuilds without it.
    """
    timing = AttemptTiming(datetime(2026, 12, 23, 12, 0, tzinfo=UTC), timedelta(milliseconds=250))
    error = ModelHTTPError(status_code=503, model_name='primary', body='unavailable')
    mark_attempt_timing(error, timing)
    message = _model_error_message(error)
    rebuilt = _rebuild_error(TaskRunError(message, 'NonRetryableError', '', None))
    assert rebuilt is not None
    assert attempt_timing(rebuilt) == timing

    prefix, _, encoded = message.partition(':')
    payload = json.loads(encoded)
    del payload['payload']['attempt_timing']
    older = _rebuild_error(TaskRunError(f'{prefix}:{json.dumps(payload)}', 'NonRetryableError', '', None))
    assert isinstance(older, ModelHTTPError)
    assert attempt_timing(older) is None


def test_operation_unknown_to_this_version_has_no_summary_metadata():
    """An operation kind added to core after this backend gets no dashboard metadata rather than failing.

    A unit test: the union of operation IDs has no kind this backend doesn't summarize yet.
    """
    assert _summary_metadata(cast(Any, object()), None) == {}


def test_error_other_than_serialization_is_left_as_is():
    """Only a failure to serialize a task's input or output is replaced by a `UserError` explaining JSON payloads.

    A unit test: the serializers only raise serialization errors.
    """
    error = ValueError('unrelated')
    assert _serialization_failure(error) is error


@pytest.mark.parametrize(
    'run_content, worker_content',
    [
        pytest.param(False, True, id='run-redacts'),
        pytest.param(True, False, id='worker-redacts'),
        pytest.param(True, True, id='both-allow'),
    ],
)
async def test_a_tool_task_records_content_only_if_the_run_and_worker_allow_it(
    app: App, run_content: bool, worker_content: bool
):
    """The run's content flag crosses into the tool's task, but its spans go to the worker's tracer.

    So the task records content only if the worker's instrumentation allows it too, as model requests do.
    """
    scenario = app.content_flags[worker_content]
    scenario.flags.clear()
    scenario.exporter.clear()
    prompt = 'with content' if run_content else 'without content'
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await _result(scenario.run, prompt) == {'output': '{"read_flag":"read"}'}
    expected = run_content and worker_content
    assert scenario.flags == [expected]
    (span,) = [span for span in scenario.exporter.get_finished_spans() if span.name == 'read_flag']
    assert (CONTENT_SENTINEL in (span.attributes or {}).values()) is expected


async def test_model_stream_outside_a_task_passes_through(app: App):
    """Outside a task spawned by a durable task there's no run topic, so the model stream reaches the handler as is.

    A unit test: a durable task always runs its model requests in tasks it spawns.
    """
    received: list[AgentStreamEvent] = []

    async def record(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        received.extend([event async for event in stream])

    async def events() -> AsyncIterator[AgentStreamEvent]:
        yield FinalResultEvent(tool_name=None, tool_call_id=None)

    handler = task_event_stream_handler(app.hatchet, HatchetEventStream(), 'outside', handler=record)
    await handler(RunContext[None](deps=None, model=TestModel(), usage=RunUsage()), events())
    assert received == [FinalResultEvent(tool_name=None, tool_call_id=None)]


@dataclass
class _CutShortState:
    """What one execution of the cut short scenario's durable task saw."""

    cut: bool
    first_part_seen: asyncio.Event = field(default_factory=asyncio.Event)
    stream_cut: asyncio.Event = field(default_factory=asyncio.Event)
    rejected: list[str] = field(default_factory=list[str])


EARLIER_PATCH = 'pydantic_ai_test:earlier_change'
REPLAY_PATCH = 'pydantic_ai_test:gated_change'
# Released before Hatchet versioning, so runs recorded before then took it without a marker.
RELEASED_PATCH = 'pydantic_ai:compacted_size'


def _build_replay_patch(hatchet: Hatchet) -> Scenario:
    """A run whose capability asks for `EARLIER_PATCH`, `REPLAY_PATCH` and `RELEASED_PATCH`, then makes a model request."""
    calls: list[str] = []

    class Gated(AbstractCapability[None]):
        def durable_traits(self) -> DurableTraits:
            return DurableTraits(replay_patches=(EARLIER_PATCH, REPLAY_PATCH, RELEASED_PATCH))

        async def before_run(self, ctx: RunContext[None]) -> None:
            calls.append(f'earlier={await replay_patched(ctx, EARLIER_PATCH)}')
            calls.append(f'gated={await replay_patched(ctx, REPLAY_PATCH)}')
            if not await replay_patched(ctx, RELEASED_PATCH):  # pragma: no cover
                calls.append('released patch refused')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('model')
        return ModelResponse(parts=[TextPart('done')])

    durability = HatchetDurability[None](hatchet)
    agent = Agent(FunctionModel(respond), name='replay_patch', deps_type=type(None), capabilities=[Gated(), durability])

    @hatchet.durable_task(
        name='pydantic_ai_test_replay_patch', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        return {'output': (await agent.run(input.prompt)).output}

    return Scenario(run=run, calls=calls, workflows=[run, *durability.workflows])


def _build_run_scoped_goal(hatchet: Hatchet) -> Scenario:
    """Two chained runs; the second run's reminder transcript names a goal, recorded in `calls`."""
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    def remind(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(
            ' '.join(
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
        )
        return ModelResponse(parts=[TextPart('refocus')])

    durability = HatchetDurability[None](hatchet)
    agent = Agent(
        FunctionModel(respond),
        name='run_scoped_goal',
        deps_type=type(None),
        capabilities=[
            SystemReminders[None](dynamic_reminders=[LLMReminder(interval=1, model=FunctionModel(remind))]),
            durability,
        ],
    )

    @hatchet.durable_task(
        name='pydantic_ai_test_run_scoped_goal', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        first = await agent.run('Write a haiku about penguins.')
        second = await agent.run('Calculate the invoice total for PO-17.', message_history=first.all_messages())
        return {'output': second.output}

    return Scenario(run=run, calls=prompts, workflows=[run, *durability.workflows])


def _build_run_scoped_goal_subclass(hatchet: Hatchet) -> Scenario:
    """Like `_build_run_scoped_goal`, but the reminder is an `LLMReminder` subclass with its own `__call__`."""
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    def remind(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(
            ' '.join(
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
        )
        return ModelResponse(parts=[TextPart('refocus')])

    class OwnCall(LLMReminder[None]):
        async def __call__(self, ctx: RunContext[None]) -> str | GeneratedReminder | None:
            return await super().__call__(ctx)

    durability = HatchetDurability[None](hatchet)
    agent = Agent(
        FunctionModel(respond),
        name='run_scoped_goal_subclass',
        deps_type=type(None),
        capabilities=[
            SystemReminders[None](dynamic_reminders=[OwnCall(interval=1, model=FunctionModel(remind))]),
            durability,
        ],
    )

    @hatchet.durable_task(
        name='pydantic_ai_test_run_scoped_goal_subclass', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        first = await agent.run('Write a haiku about penguins.')
        second = await agent.run('Calculate the invoice total for PO-17.', message_history=first.all_messages())
        return {'output': second.output}

    return Scenario(run=run, calls=prompts, workflows=[run, *durability.workflows])


def _build_run_scoped_goal_hook(hatchet: Hatchet) -> Scenario:
    """Like `_build_run_scoped_goal`, but the user's own capability awaits an `LLMReminder` directly."""
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    def remind(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(
            ' '.join(
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
        )
        return ModelResponse(parts=[TextPart('refocus')])

    direct = LLMReminder[None](interval=1, model=FunctionModel(remind))

    @dataclass
    class OwnHook(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await direct(ctx)
            return request_context

    durability = HatchetDurability[None](hatchet)
    agent = Agent(
        FunctionModel(respond),
        name='run_scoped_goal_hook',
        deps_type=type(None),
        capabilities=[OwnHook(id='own_hook'), durability],
    )

    @hatchet.durable_task(
        name='pydantic_ai_test_run_scoped_goal_hook', input_validator=Prompt, idempotency=one_run_per_prompt()
    )
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
        first = await agent.run('Write a haiku about penguins.')
        second = await agent.run('Calculate the invoice total for PO-17.', message_history=first.all_messages())
        return {'output': second.output}

    return Scenario(run=run, calls=prompts, workflows=[run, *durability.workflows])


def _build_cut_short(hatchet: Hatchet) -> Scenario:
    """A `wrap_model_request` that cuts the model's stream short once it showed its first part, unless told to finish.

    The model stream runs to completion in its child task, so the cut happens while the durable task replays the
    completed stream. The event stream handler's child task is handed the `ModelResponseRejectedEvent` that reports it.
    """
    states: list[_CutShortState] = []
    handled: list[str] = []

    class CutShort(AbstractCapability[Any]):
        async def wrap_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            state = states[-1]
            if not state.cut:
                return await handler(request_context)
            handler_task = asyncio.ensure_future(handler(request_context))
            await state.first_part_seen.wait()
            handler_task.cancel()
            await asyncio.gather(handler_task, return_exceptions=True)
            state.stream_cut.set()
            raise SkipModelRequest(ModelResponse(parts=[TextPart(content='Blocked.')]))

        async def wrap_run_event_stream(
            self, ctx: RunContext[Any], *, stream: AsyncIterable[AgentStreamEvent]
        ) -> AsyncIterable[AgentStreamEvent]:
            state = states[-1]
            async for event in stream:
                if isinstance(event, ModelResponseRejectedEvent):
                    state.rejected.append(repr(event.reason))
                yield event
                if state.cut and isinstance(event, PartStartEvent) and not state.first_part_seen.is_set():
                    state.first_part_seen.set()
                    # Before the next part, as the cut leaves it unsent.
                    await state.stream_cut.wait()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Leaked '
        yield 'answer.'

    async def record(ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, ModelResponseRejectedEvent):
                handled.append(repr(event.reason))

    durability = HatchetDurability[Any](hatchet, event_stream_handler=record)
    agent = Agent(FunctionModel(stream_function=stream), name='cut_short', capabilities=[CutShort(), durability])
    outputs: queue.Queue[dict[str, Any]] = queue.Queue()

    @hatchet.durable_task(name='pydantic_ai_test_cut_short', input_validator=Prompt)
    async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        states.append(_CutShortState(cut=input.prompt != 'finish'))
        result = await agent.run(input.prompt)
        output = {'output': result.output, 'rejected': states[-1].rejected}
        outputs.put(output)
        return output

    return Scenario(run=run, calls=handled, workflows=[run, *durability.workflows], outputs=outputs)


async def _replay_cut_short(app: App, workflow_run_id: str) -> dict[str, Any]:
    """Reset the cut short scenario's durable task to after its last child task, and return what the replay returns.

    It waits for the replay itself to finish: the run's result reference can still hold the first run's result, so a
    test waiting on it could end before the replay started, and the replay would then run alongside the next test's
    run of this durable task and take its place as the latest state, cutting that run's stream short.

    Callers call `finished_in_olap` before `aio_result()`, while the run still has its child tasks to go: opened
    afterwards its stream ends at once, and the event log read below can still 404 in OLAP (#19684).
    """
    outputs = app.cut_short.outputs
    # Every earlier execution put its output before it returned, so these are all from runs that finished.
    while not outputs.empty():
        outputs.get_nowait()
    details = await app.hatchet.runs.aio_get_details(workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    await app.hatchet.runs.aio_reset_durable_task(
        task_run.external_id, node_id=max(entry.node_id for entry in log) + 1, branch_id=1
    )
    # A thread blocked on `Queue.get` can't be cancelled, so the queue itself times out.
    return await anyio.to_thread.run_sync(lambda: outputs.get(timeout=READINESS_WAIT_TIMEOUT))


async def test_replay_past_cut_short_stream_rejection(app: App):
    """A replay past a stream `wrap_model_request` cut short hands the event stream handler the same rejection.

    The rejection's attempt is timed by the model stream's child task, whose recorded result the replay hands over, so
    the event stream handler's child task gets the input Hatchet recorded for it (#15349).
    """
    scenario = app.cut_short
    scenario.calls.clear()
    ref = await scenario.run.aio_run(Prompt(prompt='cut'), wait_for_result=False)
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        first = await ref.aio_result()
    assert first['output'] == 'Blocked.'
    assert len(first['rejected']) == 1

    assert await _replay_cut_short(app, ref.workflow_run_id) == first
    # The handler ran once: the replay reused its child task's recorded result.
    assert scenario.calls == first['rejected']


async def test_replay_of_stream_recorded_without_its_timing(app: App, monkeypatch: pytest.MonkeyPatch):
    """A durable task whose model stream's child task returned no timing, as before #15349, replays on this release."""
    scenario = app.cut_short
    with monkeypatch.context() as patch:
        patch.setattr(HatchetDurability, '_times_streamed_responses', False)
        ref = await scenario.run.aio_run(Prompt(prompt='finish'), wait_for_result=False)
        await finished_in_olap(app.hatchet, ref.workflow_run_id)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            first = await ref.aio_result()
    assert first == {'output': 'Leaked answer.', 'rejected': []}

    assert await _replay_cut_short(app, ref.workflow_run_id) == first
