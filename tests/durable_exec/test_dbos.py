from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import warnings
from collections import Counter, deque
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Generator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, cast
from unittest.mock import AsyncMock, patch

import anyio
import httpx2
import pytest
from httpx import AsyncClient
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CancellationToken,
    CapabilityEvent,
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CompactionPart,
    CompactionStartEvent,
    CustomEvent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseOrigin,
    ModelResponseRejectedEvent,
    ModelSettings,
    PartDeltaEvent,
    PartStartEvent,
    PendingModelResponse,
    RetryInfo,
    RunContext,
    RunUsage,
    SystemPromptPart,
    TextPart,
    Tool,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._cancel import inherited_run_deadline
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import (
    MCP,
    BatchModelRequests,
    Capability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    DurableTraits,
    DynamicCapability,
    Hooks,
    LocalWorkspace,
    ModelFallback,
    NativeCompaction,
    PrepareTools,
    RetryOnModelErrors,
    SetToolMetadata,
    ValidatedToolArgs,
    WrapperCapability,
    WrapToolExecuteHandler,
    durable_operation,
    on_event,
)
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.direct import model_request_stream
from pydantic_ai.durable_exec._utils import mark_streamed_before_failing, streamed_before_failing
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelRequestTimeout,
    ModelRetry,
    ModelSchemaTooComplexError,
    RetryModelRequest,
    RunCancelled,
    RunTimedOut,
    ToolFailed,
    UnexpectedModelBehavior,
    UnsupportedSettingWarning,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    ModelResolutionContext,
    ModelSelectionContext,
    StreamedResponse,
)
from pydantic_ai.models._batch_model import BatchPool
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.realtime import (
    RealtimeModel,
    RealtimeModelProfile,
    RealtimeModelSettings,
    RealtimeSession,
    WebRTCSession,
)
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

from ..conftest import IsDatetime, IsNow, IsStr
from ..realtime_connections import InferredConnection
from ..schema_too_complex_utils import CompilingModel
from .durable_unsupported_cases import RUN_CAPABILITY_CASES, DurableUnsupportedCapability, durable_unsupported_message
from .override_rebind_cases import REBIND_CASES, RebindCase
from .parallel_step_scenarios import VARIANTS, StepState, Variant, parallel_calls_agent
from .span_utils import drop_fastmcp_client_spans

# Skips only when `dbos` itself is missing, so an import below that a supported `dbos` version lacks fails loudly.
pytest.importorskip('dbos')

from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo
from dbos._core import DEFAULT_STEP_OPTIONS
from dbos._error import (
    DBOSAwaitedWorkflowCancelledError,
    DBOSMaxStepRetriesExceeded,
    DBOSPatchNondeterminismError,
    DBOSUnexpectedStepError,
    DBOSWorkflowCancelledError,
)
from dbos._serialization import DefaultSerializer, Serializer

from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.durable_exec._toolset import unwrap_recorded_tool_call_result, wrap_tool_call_result
from pydantic_ai.durable_exec.dbos import (
    DBOSAgent,  # pyright: ignore[reportDeprecated]
    DBOSDurability,
    DBOSModel,
    StepConfig,
)
from pydantic_ai.durable_exec.dbos._function_toolset import (
    _tool_instance_defaults_patched,  # pyright: ignore[reportPrivateUsage]
    workflow_context,
)
from pydantic_ai.durable_exec.dbos._mcp_toolset import DBOSMCPToolset, dbosify_mcp_toolset
from pydantic_ai.durable_exec.dbos._operation_backend import (
    _DBOS_DEFAULT_BACKOFF_RATE,  # pyright: ignore[reportPrivateUsage]
    _DBOS_DEFAULT_INTERVAL_SECONDS,  # pyright: ignore[reportPrivateUsage]
    _DBOS_DEFAULT_MAX_ATTEMPTS,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from tests.dbos_utils import launch_dbos

try:
    import logfire
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    from fastmcp.client.transports import FastMCPTransport, StdioTransport

    from pydantic_ai._mcp_compat import MCP_SDK_V2
    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server
    from tests.mcp_task_server import TASK_SERVER_UNAVAILABLE
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

try:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .responses_websocket import ScriptedSocket, responses_reply, text_events, websocket_model
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)

from pydantic_ai import ExternalToolset, FunctionToolset
from pydantic_ai.capabilities import CapabilityState, ProcessEventStream, ResolveModelId, SelectModel, Toolset
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, ToolsetTool
from pydantic_ai.toolsets._definition_authority import GateWording
from pydantic_ai.toolsets._definition_gate import gate_tool_name
from pydantic_ai.toolsets._dynamic import DynamicToolset

from .._inline_snapshot import snapshot
from ..append_only import drain_events
from ..batch_utils import FAST_BATCH_SETTINGS, SlowBatchTestModel
from ..clock_utils import LONG_TIMEOUT, Clock
from ..continuation_utils import ScriptedContinuationModel, StreamSegment, scripted_response
from ..model_lifecycle_utils import LifecycleTrackingModel
from ..rejected_response_utils import (
    ANNOUNCEMENT,
    ANSWER,
    RejectAnnouncements,
    RetryAnnouncements,
    always_announce,
    announce_then_answer,
    answer,
    is_announcement,
    reject_announcements,
)
from . import queued_output
from .child_usage_scenarios import PARALLEL_OUTCOME, ROLL_UP_CASES, run_lead, usage_agents
from .decision_spans import ShipIt, ShipItDecisionModel, decide_span_lineage
from .preamble_text import (
    RunAndStreamResult,
    StructuredOutput,
    plain_run_and_stream,
    preamble_text_agents,
    preamble_text_before_output_tool,
    run_and_stream,
)
from .queued_output import (
    output_outcomes,
    queued_output_agent,
    queued_submission_agent,
    streamed_output,
    streamed_queued_output_agent,
    submission_outcomes,
)
from .streamed_deferred_call import run_stream_output, streamed_deferred_call_agent
from .withdrawn_tool import gate_returns, gate_withdrawn_agent, spent_returns, withdrawn_tool_agent

# `DBOSAgent` is deprecated in favor of `capabilities=[DBOSDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. `simple_dbos_agent = DBOSAgent(...)`).
warnings.filterwarnings('ignore', message='`DBOSAgent` is deprecated', category=PydanticAIDeprecationWarning)

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.xdist_group(name='dbos'),
    pytest.mark.filterwarnings('ignore:`DBOSAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'),
]

# We need to use a custom cached HTTP client here as the default one created for OpenAIProvider will be closed automatically
# at the end of each test, but we need this one to live longer.
http_client = httpx2.AsyncClient()


@pytest.fixture(autouse=True, scope='module')
async def close_cached_httpx_client(anyio_backend: str) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await http_client.aclose()


@pytest.fixture(autouse=True, scope='module')
def setup_logfire_instrumentation() -> Iterator[None]:
    # Set up logfire for the tests.
    logfire.configure(metrics=False)
    yield


@contextmanager
def workflow_raises(exc_type: type[Exception], exc_message: str) -> Generator[None]:
    """Helper for asserting that a DBOS workflow fails with the expected error."""
    with pytest.raises(Exception) as exc_info:
        yield
    assert isinstance(exc_info.value, Exception)
    assert str(exc_info.value) == exc_message


@pytest.fixture(scope='module')
def dbos(tmp_path_factory: pytest.TempPathFactory) -> Generator[DBOS, Any, None]:
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_tests',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': True,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


model = OpenAIChatModel(
    'gpt-4o',
    provider=OpenAIProvider(
        api_key=os.getenv('OPENAI_API_KEY', 'mock-api-key'),
        http_client=http_client,
    ),
)

# Not necessarily need to define it outside of the function. DBOS just requires workflows to be statically defined so recovery would be able to find those workflows. It's nice to reuse it in multiple tests.
simple_agent = Agent(model, name='simple_agent')
simple_dbos_agent = DBOSAgent(simple_agent)  # pyright: ignore[reportDeprecated]


def test_dbos_agent_construction_warns_deprecated() -> None:
    """The `DBOSAgent` deprecation fires at runtime; the module-level filters only suppress it."""
    with pytest.warns(PydanticAIDeprecationWarning, match='`DBOSAgent` is deprecated'):
        DBOSAgent(Agent(TestModel(), name='dbos_agent_deprecation_probe'))  # pyright: ignore[reportDeprecated]


async def test_dbos_agent_rejects_model_wrappers(dbos: DBOS) -> None:
    """The deprecated wrapper agent sends requests without the capabilities' model wrappers, so it refuses them."""
    agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
        Agent(TestModel(), name='dbos_batched_agent', capabilities=[BatchModelRequests()])
    )
    with pytest.raises(UserError, match='`DBOSAgent` does not support capabilities that wrap the model'):
        await agent.run('hello')


async def test_simple_agent_run_in_workflow(allow_model_requests: None, dbos: DBOS, openai_api_key: str) -> None:
    """Test that a simple agent can run in a DBOS workflow."""

    @DBOS.workflow()
    async def run_simple_agent() -> str:
        result = await simple_dbos_agent.run('What is the capital of Mexico?')
        return result.output

    output = await run_simple_agent()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def round_trip_workspace(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('note.txt', 'workspace content')
    return await ctx.workspace.read_text('note.txt')


@pytest.mark.parametrize('stream', [False, True])
async def test_dbos_agent_model_steps_use_http_for_responses_websocket(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A workflow run does not implicitly own a socket across its model steps."""
    pytest.importorskip('websockets')
    connect = AsyncMock()
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', connect)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        agent = Agent(websocket_model(client), name=f'responses_websocket_{"stream" if stream else "request"}')
        dbos_agent = DBOSAgent(agent, event_stream_handler=drain_events if stream else None)  # pyright: ignore[reportDeprecated]
        assert (await dbos_agent.run('hello')).output == 'from HTTP'
    connect.assert_not_called()


async def test_dbos_model_run_scope_outside_workflow_forwards_socket_ownership(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('websockets')
    socket = ScriptedSocket()
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', AsyncMock(return_value=socket))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        model = websocket_model(client)
        wrapped = DBOSModel(
            model,
            step_name_prefix='outside_websocket_scope',
            step_config={},
            get_event_stream_handler=lambda: None,
        )
        async with wrapped._run_scope():  # pyright: ignore[reportPrivateUsage]
            response = await model.request([ModelRequest.user_text_prompt('hello')], None, ModelRequestParameters())
            assert response.text == 'ready'
            assert socket.close_count == 0
    assert len(socket.sent) == 1
    assert socket.close_count == 1


@pytest.mark.parametrize('stream', [False, True])
async def test_dbos_workflow_agent_scope_owns_responses_websocket(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A workflow-owned agent outlives its steps, which can borrow its loop-local socket."""
    pytest.importorskip('websockets')
    socket = ScriptedSocket(
        responses=deque(
            [
                text_events('first', 'resp_dbos_first', store=False),
                text_events('second', 'resp_dbos_second', store=False),
            ]
        )
    )
    connect = AsyncMock(return_value=socket)
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', connect)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        model = websocket_model(client)
        agent = Agent(model, name='dbos_websocket_owner', capabilities=[DBOSDurability()])

        @DBOS.workflow()
        async def run_agent() -> str:
            async with agent:
                first = await agent.run('first')
                if stream:
                    async with agent.run_stream('second', message_history=first.all_messages()) as result:
                        output = await result.get_output()
                else:
                    output = (await agent.run('second', message_history=first.all_messages())).output
                assert socket.close_count == 0
                return output

        assert await run_agent() == 'second'

        @DBOS.workflow()
        async def run_unowned() -> str:
            return (await agent.run('no outer owner')).output

        assert await run_unowned() == 'from HTTP'
    assert connect.call_count == 1
    assert len(socket.sent) == 2
    assert socket.sent[1]['previous_response_id'] == 'resp_dbos_first'
    assert socket.close_count == 1
    assert model._websocket.states == {}  # pyright: ignore[reportPrivateUsage]


async def test_dbos_agent_rejects_a_workspace_in_its_workflow(dbos: DBOS, tmp_path: Path) -> None:
    """The deprecated wrapper has no durability capability, so a workspace's operations could not run as steps."""
    agent = Agent(
        TestModel(call_tools=['round_trip_workspace']),
        name='dbos_agent_workspace',
        deps_type=type(None),
        tools=[round_trip_workspace],
    )
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    with pytest.raises(
        UserError, match='Workspaces are not supported inside a DBOS workflow through the deprecated wrapper agent'
    ):
        await dbos_agent.run('Use the workspace.', workspace=LocalWorkspaceBackend(tmp_path))


def test_dbos_agent_refuses_a_durable_unsupported_capability_when_it_wraps_the_agent() -> None:
    agent = Agent(TestModel(), name='dbos_agent_unsupported', capabilities=[DurableUnsupportedCapability()])
    with pytest.raises(UserError) as exc_info:
        DBOSAgent(agent)  # pyright: ignore[reportDeprecated]
    assert str(exc_info.value) == durable_unsupported_message(DBOSDurability.engine_spec, wrapper='DBOSAgent')


@pytest.mark.parametrize('case', [*RUN_CAPABILITY_CASES, 'override'])
async def test_dbos_agent_refuses_a_durable_unsupported_run_capability_in_its_workflow(dbos: DBOS, case: str) -> None:
    """The wrapper adds no durability capability, so the capability it adds to each run gives the run its spec."""
    agent = Agent(TestModel(), name=f'dbos_agent_run_unsupported_{case}')
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    with pytest.raises(UserError) as exc_info:
        if case == 'override':
            with dbos_agent.override(
                capabilities=[*agent.root_capability.capabilities, DurableUnsupportedCapability()]
            ):
                await dbos_agent.run('Hello')
        else:
            await dbos_agent.run('Hello', capabilities=[RUN_CAPABILITY_CASES[case]()])
    assert str(exc_info.value) == durable_unsupported_message(DBOSDurability.engine_spec)


class Deps(BaseModel):
    country: str


# Wrap event_stream_handler as a DBOS step because it's non-deterministic (uses logfire)
@DBOS.step()
async def event_stream_handler(
    ctx: RunContext[Deps],
    stream: AsyncIterable[AgentStreamEvent],
):
    logfire.info(f'{ctx.run_step=}')
    async for event in stream:
        logfire.info('event', event=event)


@DBOS.step()
async def runtime_event_stream_handler(
    ctx: RunContext[object],
    stream: AsyncIterable[AgentStreamEvent],
):
    logfire.info(f'{ctx.run_step=}')
    async for event in stream:
        logfire.info('runtime_event', event=event)


# This doesn't need to be a step
async def get_country(ctx: RunContext[Deps]) -> str:
    return ctx.deps.country


class WeatherArgs(BaseModel):
    city: str


@DBOS.step()
def get_weather(args: WeatherArgs) -> str:
    if args.city == 'Mexico City':
        return 'sunny'
    else:
        return 'unknown'  # pragma: no cover


@dataclass
class Answer:
    label: str
    answer: str


@dataclass
class Response:
    answers: list[Answer]


@dataclass
class BasicSpan:
    content: str
    children: list[BasicSpan] = field(default_factory=list['BasicSpan'])
    parent_id: int | None = field(repr=False, compare=False, default=None)


complex_agent = Agent(
    model,
    deps_type=Deps,
    output_type=Response,
    toolsets=[
        FunctionToolset[Deps](tools=[get_country], id='country'),
        MCPToolset(StdioTransport(command='python', args=['-m', 'tests.mcp_server']), id='mcp', init_timeout=20),
        ExternalToolset(tool_defs=[ToolDefinition(name='external')], id='external'),
    ],
    tools=[get_weather],
    capabilities=[Instrumentation(settings=InstrumentationSettings())],  # Enable instrumentation for testing
    name='complex_agent',
)
complex_dbos_agent = DBOSAgent(complex_agent, event_stream_handler=event_stream_handler)  # pyright: ignore[reportDeprecated]
seq_complex_dbos_agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
    complex_agent,
    event_stream_handler=event_stream_handler,
    parallel_execution_mode='sequential',
    name='seq_complex_agent',
)


async def runtime_handler_stream_function(messages: list[ModelMessage], agent_info: AgentInfo) -> AsyncIterator[str]:
    del messages, agent_info
    yield 'Hello'
    yield ' world'


runtime_handler_stream_agent = Agent(
    FunctionModel(stream_function=runtime_handler_stream_function),
    name='runtime_handler_stream_agent',
)
runtime_handler_stream_dbos_agent = DBOSAgent(runtime_handler_stream_agent)  # pyright: ignore[reportDeprecated]

iter_handler_stream_agent = Agent(
    FunctionModel(stream_function=runtime_handler_stream_function),
    name='iter_handler_stream_agent',
    capabilities=[DBOSDurability(event_stream_handler=runtime_event_stream_handler)],
)

_rejection_events: list[AgentStreamEvent] = []


async def _collect_rejection_events(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _rejection_events.append(event)


rejection_stream_agent = Agent(
    FunctionModel(stream_function=announce_then_answer),
    name='rejection_stream_agent',
    capabilities=[DBOSDurability(event_stream_handler=_collect_rejection_events)],
)
rejection_stream_agent.output_validator(reject_announcements)

_yielded_rejections: list[ModelResponseRejectedEvent] = []


@rejection_stream_agent.on_event(ModelResponseRejectedEvent)
async def _record_yielded_rejection(ctx: RunContext[None], event: ModelResponseRejectedEvent) -> None:
    _yielded_rejections.append(event)


hooked_rejection_stream_agent = Agent(
    FunctionModel(stream_function=announce_then_answer),
    name='hooked_rejection_stream_agent',
    capabilities=[DBOSDurability(event_stream_handler=_collect_rejection_events), RejectAnnouncements()],
)

wrapper_rejection_stream_agent = Agent(
    FunctionModel(stream_function=always_announce),
    name='wrapper_rejection_stream_agent',
    capabilities=[DBOSDurability(event_stream_handler=_collect_rejection_events), RetryAnnouncements()],
    retries={'output': 0},
)


@pytest.mark.subprocess(
    reason='runs MCP server over stdio to keep FastMCP 3 in-process OTel spans out of the Logfire snapshot'
)
async def test_complex_agent_run_in_workflow(allow_model_requests: None, dbos: DBOS, capfire: CaptureLogfire) -> None:
    # Set a workflow ID for testing list steps
    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        # DBOSAgent already wraps the `run` function as a DBOS workflow, so we can just call it directly.
        result = await complex_dbos_agent.run(
            'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
        )
    assert result.output == snapshot(
        Response(
            answers=[
                Answer(label='Capital of the country', answer='Mexico City'),
                Answer(label='Weather in the capital', answer='Sunny'),
                Answer(label='Product Name', answer='Pydantic AI'),
            ]
        )
    )

    # Make sure the steps are persisted correctly in the DBOS database.
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'complex_agent__mcp_server__mcp.get_tools',
            'complex_agent__model.request_stream',
            'event_stream_handler',
            'event_stream_handler',
            'complex_agent__mcp_server__mcp.call_tool',
            'event_stream_handler',
            'event_stream_handler',
            'complex_agent__model.request_stream',
            'event_stream_handler',
            'get_weather',
            'event_stream_handler',
            'complex_agent__model.request_stream',
            'event_stream_handler',
            'event_stream_handler',
        ]
    )

    exporter = capfire.exporter

    spans = exporter.exported_spans_as_dict()
    basic_spans_by_id = {
        span['context']['span_id']: BasicSpan(
            parent_id=span['parent']['span_id'] if span['parent'] else None,
            content=attributes.get('event') or attributes['logfire.msg'],
        )
        for span in spans
        if (attributes := span.get('attributes'))
    }

    assert len(basic_spans_by_id) > 0, 'No spans were exported'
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

    # Assert the root span and its structure matches expected hierarchy
    assert root_span == snapshot(
        BasicSpan(
            content='complex_agent.run',
            children=[
                BasicSpan(
                    content='complex_agent run',
                    children=[
                        BasicSpan(
                            content='complex_agent__mcp_server__mcp.get_tools',
                            children=[BasicSpan(content='tools/list')],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='complex_agent__model.request_stream',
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
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=1'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_country", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                ),
                            ],
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=1'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_product_name", "args": "{}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                ),
                            ],
                        ),
                        BasicSpan(content='running tool: get_country'),
                        BasicSpan(
                            content='running tool: get_product_name',
                            children=[
                                BasicSpan(
                                    content='complex_agent__mcp_server__mcp.call_tool',
                                    children=[BasicSpan(content='tools/call get_product_name')],
                                )
                            ],
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=1'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_country", "content": "Mexico", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                ),
                            ],
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=1'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_product_name", "content": "Pydantic AI", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                ),
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='complex_agent__model.request_stream',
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
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=2'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_weather", "args": "{\\"city\\":\\"Mexico City\\"}", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "function_tool_call"}'
                                ),
                            ],
                        ),
                        BasicSpan(content='running tool: get_weather', children=[BasicSpan(content='get_weather')]),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=2'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "get_weather", "content": "sunny", "tool_call_id": null, "tool_kind": null, "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "content": null, "event_kind": "function_tool_result"}'
                                ),
                            ],
                        ),
                        BasicSpan(
                            content='chat gpt-4o',
                            children=[
                                BasicSpan(
                                    content='complex_agent__model.request_stream',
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
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=3'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "final_result", "args": "{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product Name\\",\\"answer\\":\\"Pydantic AI\\"}]}", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "id": null, "provider_name": null, "provider_details": null, "part_kind": "tool-call"}, "args_valid": true, "event_kind": "output_tool_call"}'
                                ),
                            ],
                        ),
                        BasicSpan(
                            content='event_stream_handler',
                            children=[
                                BasicSpan(content='ctx.run_step=3'),
                                BasicSpan(
                                    content='{"part": {"tool_name": "final_result", "content": "Final result processed.", "tool_call_id": null, "tool_kind": "output", "ui_visibility": null, "metadata": null, "timestamp": null, "outcome": "success", "retry": null, "answered_by": null, "part_kind": "tool-return"}, "event_kind": "output_tool_result"}'
                                ),
                            ],
                        ),
                    ],
                )
            ],
        )
    )


async def test_dbos_agent_run_in_workflow_with_runtime_event_stream_handler(
    allow_model_requests: None, dbos: DBOS, capfire: CaptureLogfire
) -> None:
    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        result = await runtime_handler_stream_dbos_agent.run(
            'Say hello', event_stream_handler=runtime_event_stream_handler
        )

    assert result.output == snapshot('Hello world')

    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names[0] == 'runtime_handler_stream_agent__model.request_stream'
    # The per-run handler fires live, nested inside the model-request step (delivering the streamed
    # events asserted below). It is no longer invoked a second time at the graph level against the
    # already-consumed, empty stream, so it doesn't appear as a separate top-level workflow step.
    assert 'runtime_event_stream_handler' not in step_names

    exported_event_messages = [
        event
        for span in capfire.exporter.exported_spans_as_dict()
        if (attributes := span.get('attributes'))
        and attributes.get('logfire.msg') == 'runtime_event'
        and isinstance((event := attributes.get('event')), str)
    ]
    assert exported_event_messages != []


@pytest.mark.parametrize(
    'agent',
    [rejection_stream_agent, hooked_rejection_stream_agent],
    ids=['output validator', 'after_model_request'],
)
async def test_dbos_reports_a_rejected_streamed_response_between_the_attempts(
    allow_model_requests: None, dbos: DBOS, agent: Agent[None, str]
) -> None:
    """In a DBOS workflow, the rejected response's events, then `ModelResponseRejectedEvent`, then the retry's events.

    An `after_model_request` verdict is waited for in the step's stream, so it holds the same order.
    """
    _rejection_events.clear()

    @DBOS.workflow()
    async def run_rejection_workflow() -> str:
        return (await agent.run('When does the store open?')).output

    with SetWorkflowID(str(uuid.uuid4())):
        output = await run_rejection_workflow()

    assert output == ANSWER
    assert [event.event_kind for event in _rejection_events] == snapshot(
        ['part_start', 'final_result', 'part_end', 'model_response_rejected', 'part_start', 'final_result', 'part_end']
    )


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_rejected_event_dispatch_is_gated_by_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker hands `ModelResponseRejectedEvent` to the `event_stream_handler`.

    A workflow recorded before the patch has no step for the rejection, so recovering it under this code must not
    start one. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for
    a probe another step interrupted, which records nothing. The rejection is yielded either way.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    _rejection_events.clear()
    _yielded_rejections.clear()
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def run_rejection_workflow() -> str:
        return (await rejection_stream_agent.run('When does the store open?')).output

    with SetWorkflowID(workflow_id):
        assert await run_rejection_workflow() == ANSWER

    assert [event.response.text for event in _yielded_rejections] == [ANNOUNCEMENT]
    handled = [event.event_kind for event in _rejection_events]
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    if patch == 'patched':
        assert 'model_response_rejected' in handled
        assert steps == snapshot(
            [
                'rejection_stream_agent__model.request_stream',
                'DBOS.patch-pydantic_ai:rejected_event_dispatch',
                'rejection_stream_agent__event_stream_handler',
                'rejection_stream_agent__model.request_stream',
            ]
        )
    else:
        assert 'model_response_rejected' not in handled
        assert steps == snapshot(
            ['rejection_stream_agent__model.request_stream', 'rejection_stream_agent__model.request_stream']
        )


_rejection_crash_armed = threading.Event()


@DBOS.workflow()
async def _reject_then_crash_workflow() -> str:
    output = (await rejection_stream_agent.run('When does the store open?')).output
    if _rejection_crash_armed.is_set():
        _rejection_crash_armed.clear()
        raise _ProcessCrash
    return output


async def test_dbos_workflow_that_recorded_a_rejection_before_the_patch_recovers(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow that rejected a response before the patch recovers without a handler step for the rejection.

    Its next model request is recorded where the patched code hands the rejection to the handler, so recovery's
    `DBOS.patch_async` finds that step there and takes the unpatched branch instead of failing on an unexpected
    step. A workflow started with the patch recovers through its marker, replaying the handler step. Faking
    `DBOS.patch_async` stands in for the code before the upgrade, which never called it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    _rejection_events.clear()

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def start_and_crash() -> str:
        workflow_id = f'rejection-recovery-{uuid.uuid4()}'
        _rejection_crash_armed.set()
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _reject_then_crash_workflow()
        return workflow_id

    async def recorded_steps(workflow_id: str) -> list[str]:
        return [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]

    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    unpatched_id = await start_and_crash()
    monkeypatch.undo()
    patched_id = await start_and_crash()
    handled = [event.event_kind for event in _rejection_events]

    for workflow_id in (unpatched_id, patched_id):
        handle = await DBOS.resume_workflow_async(workflow_id)
        assert await handle.get_result() == ANSWER

    assert await recorded_steps(unpatched_id) == snapshot(
        ['rejection_stream_agent__model.request_stream', 'rejection_stream_agent__model.request_stream']
    )
    assert await recorded_steps(patched_id) == snapshot(
        [
            'rejection_stream_agent__model.request_stream',
            'DBOS.patch-pydantic_ai:rejected_event_dispatch',
            'rejection_stream_agent__event_stream_handler',
            'rejection_stream_agent__model.request_stream',
        ]
    )
    assert handled.count('model_response_rejected') == 1
    # Recovery replays the recorded steps, so neither workflow hands the handler anything again.
    assert [event.event_kind for event in _rejection_events] == handled


_withdrawn_tool_agent = withdrawn_tool_agent('withdrawn_tool_agent', DBOSDurability())


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_refuses_a_call_to_a_withdrawn_still_defined_tool_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker refuses a call to a tool a `before_model_request` hook left out.

    A workflow recorded before ran that call, so recovering it under this code must run it too. Faking
    `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for a probe another
    step interrupted, which records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def withdrawn_tool_workflow() -> list[str]:
        return await spent_returns(_withdrawn_tool_agent)

    with SetWorkflowID(workflow_id):
        returns = await withdrawn_tool_workflow()

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    if patch == 'patched':
        assert returns == ['used up', "Tool 'spent' is no longer available, so it wasn't run."]
        assert steps == snapshot(
            [
                'withdrawn_tool_agent__model.request',
                'withdrawn_tool_agent__model.request',
                'DBOS.patch-pydantic_ai:refuse_calls_to_withdrawn_tools',
                'withdrawn_tool_agent__model.request',
            ]
        )
    else:
        assert returns == ['used up', 'used up']
        assert steps == snapshot(
            [
                'withdrawn_tool_agent__model.request',
                'withdrawn_tool_agent__model.request',
                'withdrawn_tool_agent__model.request',
            ]
        )


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_dbos_refuses_a_call_to_a_withdrawn_still_defined_tool_outside_a_workflow(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """Outside a workflow nothing was recorded, so the call is refused without a patch probe."""
    assert await spent_returns(_withdrawn_tool_agent) == [
        'used up',
        "Tool 'spent' is no longer available, so it wasn't run.",
    ]


@DBOS.step()
def _gate_batch_sibling() -> str:
    """The batch case's native sibling: a real recorded step, so the marker's position among steps is pinned."""
    return 'ok'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize(
    'recorded_before,batch,gone',
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
        (True, False, True),
    ],
)
async def test_dbos_gate_runs_a_withdrawn_catalog_tool_only_behind_its_patch(
    allow_model_requests: None,
    dbos: DBOS,
    monkeypatch: pytest.MonkeyPatch,
    recorded_before: bool,
    batch: bool,
    gone: bool,
) -> None:
    """A workflow recorded with the gate catalog patch answered False recovers with the refusal it recorded.

    `flip` leaves while native, then comes back below `'operator'` behind the gate. Recorded before the
    patch, the gated call was refused and no tool unit was recorded for it, so recovery under this code
    must find the next model request at the patch marker's position, answer False, and refuse it again.
    Recorded with the patch, recovery finds the marker and runs the tool. Faking `DBOS.patch_async` for
    just this patch while recording stands in for the code before the upgrade, which never asked it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    from pydantic_ai.durable_exec._patches import GATE_CATALOG_TOOLS_NOT_WITHDRAWN_PATCH

    agent = gate_withdrawn_agent(
        'gate_withdrawn_agent', DBOSDurability(), batch=batch, gone=gone, sibling=_gate_batch_sibling if batch else None
    )
    crash_armed = threading.Event()
    workflow_id = f'gate-withdrawn-{uuid.uuid4()}'

    @DBOS.workflow()
    async def gate_withdrawn_workflow() -> list[str]:
        returns = await gate_returns(agent)
        if crash_armed.is_set():
            crash_armed.clear()
            raise _ProcessCrash
        return returns

    async def recorded_steps() -> list[str]:
        steps = await dbos.list_workflow_steps_async(workflow_id)
        return [step['function_name'] for step in steps]

    if recorded_before:
        original_patch_async = DBOS.patch_async

        async def before_the_patch(patch_name: str) -> bool:
            return (
                False
                if patch_name == GATE_CATALOG_TOOLS_NOT_WITHDRAWN_PATCH
                else await original_patch_async(patch_name)
            )

        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)

    crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await gate_withdrawn_workflow()
    monkeypatch.undo()
    steps_before = await recorded_steps()

    await asyncio.sleep(0.01)  # real-wait: let DBOS mark the crashed workflow pending before resuming it
    handle = await DBOS.resume_workflow_async(workflow_id)
    returns = await handle.get_result()

    marker = f'DBOS.patch-{GATE_CATALOG_TOOLS_NOT_WITHDRAWN_PATCH}'
    assert await recorded_steps() == steps_before
    refusal = "Tool 'flip' is no longer available, so it wasn't run."
    absent = "The toolset has no tool 'flip'. Call one of the tools its catalog lists."
    last = (
        [absent]
        if gone
        else ['ok', refusal, refusal]
        if batch and recorded_before
        else ['ok', 'flip ran', 'flip ran']
        if batch
        else [refusal]
        if recorded_before
        else ['flip ran']
    )
    assert returns == ['flip ran', 'ok', 'ok', 'ok', *last]
    assert (marker in steps_before) is (not recorded_before and not gone)
    if batch:
        # The marker lands during validation of the first divergent call: after the batch's model
        # request, before its first execution step (the sibling).
        if recorded_before:
            assert steps_before == snapshot(
                [
                    'gate_withdrawn_agent__model.request',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'DBOS.patch-pydantic_ai:refuse_calls_to_withdrawn_tools',
                    'gate_withdrawn_agent__model.request',
                ]
            )
        else:
            assert steps_before == snapshot(
                [
                    'gate_withdrawn_agent__model.request',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                    'DBOS.patch-pydantic_ai:gate_catalog_tools_not_withdrawn',
                    '_gate_batch_sibling',
                    'gate_withdrawn_agent__model.request',
                ]
            )


def _relay_done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


# The wrapper isn't lowered itself: the container it wraps is, so the MCP server's instructions are its child's block.
wrapper_relay_agent = Agent(
    FunctionModel(_relay_done),
    name='wrapper_relay_agent',
    capabilities=[
        WrapperCapability(
            CombinedCapability(
                [
                    Capability(
                        id='relay_child',
                        toolsets=[
                            MCPToolset(
                                FastMCPTransport(test_mcp_server),
                                init_timeout=READINESS_WAIT_TIMEOUT,
                                id='relay_mcp',
                                include_instructions=True,
                            )
                        ],
                    )
                ]
            ).with_authority('user')
        ),
        DBOSDurability(),
    ],
)
_relay_crash_armed = threading.Event()
# Lowered with the container, the MCP server's tools are offered through a gate tool, and their catalog is stated in the
# container's block. It's built from the tool list the workflow already asks for, so even a workflow recorded before the
# relay states it. Its tools are listed by name, sorted, as the catalog lists them.
_RELAY_CHILD_CATALOG = {
    'gate_tool': gate_tool_name('relay_child', GateWording()),
    'toolset': 'relay_child',
    'tools': [
        'celsius_to_fahrenheit',
        'get_audio_resource',
        'get_audio_resource_link',
        'get_dict',
        'get_error',
        'get_image',
        'get_image_resource',
        'get_image_resource_link',
        'get_multiple_items',
        'get_none',
        'get_product_name',
        'get_product_name_link',
        'get_unstructured_dict',
        'get_weather_forecast',
    ],
}


def _relay_catalog(content: str | None) -> dict[str, object]:
    """The catalog `content` states, which has to be the whole of it, with its tools listed by name."""
    catalog = json.loads(content or '')
    return {**catalog, 'tools': [tool['name'] for tool in catalog['tools']]}


@DBOS.workflow()
async def _wrapper_relay_workflow() -> list[str | None]:
    result = await wrapper_relay_agent.run('Hi')
    if _relay_crash_armed.is_set():
        _relay_crash_armed.clear()
        raise _ProcessCrash
    return [
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_wrapper_relays_lowered_instructions_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker states the lowered instructions of a container under a wrapper.

    Resolving them asks the MCP server for its instructions in a step a workflow recorded before doesn't have.
    Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for a probe
    another step interrupted, which records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    with SetWorkflowID(workflow_id):
        statements = await _wrapper_relay_workflow()

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    relay_steps = [
        step
        for step in steps
        if step
        in (
            'DBOS.patch-pydantic_ai:wrapper_relays_lowered_instructions',
            'wrapper_relay_agent__mcp_server__relay_mcp.get_instructions',
        )
    ]
    assert 'wrapper_relay_agent__model.request' in steps
    [statement] = statements
    if patch == 'patched':
        instructions, _, catalog = (statement or '').partition('\n\n')
        assert instructions == 'Be a helpful assistant.'
        assert _relay_catalog(catalog) == _RELAY_CHILD_CATALOG
        assert relay_steps == [
            'DBOS.patch-pydantic_ai:wrapper_relays_lowered_instructions',
            'wrapper_relay_agent__mcp_server__relay_mcp.get_instructions',
        ]
    else:
        assert 'Be a helpful assistant.' not in (statement or '')
        assert _relay_catalog(statement) == _RELAY_CHILD_CATALOG
        assert relay_steps == []


async def test_dbos_workflow_recorded_before_the_wrapper_relay_recovers(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before the relay recovers without the MCP instructions step it never recorded.

    Not a VCR test: a FunctionModel lets us check DBOS step order on recovery without a provider request.
    Recovery's `DBOS.patch_async` finds the recorded model request where the marker would be, so it takes the
    unpatched branch. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    workflow_id = f'relay-recovery-{uuid.uuid4()}'
    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    _relay_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _wrapper_relay_workflow()
    monkeypatch.undo()
    recorded = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]

    handle = await DBOS.resume_workflow_async(workflow_id)
    [statement] = await handle.get_result()
    assert 'Be a helpful assistant.' not in (statement or '')
    assert _relay_catalog(statement) == _RELAY_CHILD_CATALOG
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)] == recorded


reattempt_stream_agent = Agent(
    FunctionModel(stream_function=always_announce, model_name='announcing'),
    name='reattempt_stream_agent',
    capabilities=[
        ModelFallback('answering', fallback_on=is_announcement),
        DBOSDurability(
            event_stream_handler=_collect_rejection_events,
            models={'answering': FunctionModel(stream_function=answer, model_name='answering')},
        ),
    ],
)


async def test_dbos_streamed_response_rejected_for_another_attempt_is_reported_between_the_attempts(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """In a DBOS workflow, the rejected attempt's events, then `ModelResponseRejectedEvent`, then the next attempt's.

    Each attempt streams in its own step, and `ModelFallback` judges the response in the workflow once the step's
    stream has read it, so the rejection is dispatched between the two steps.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    _rejection_events.clear()
    workflow_id = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_reattempt_workflow() -> tuple[str, list[str]]:
        result = await reattempt_stream_agent.run('When does the store open?')
        return result.output, [attempt.model_name or '' for attempt in result.response.failed_attempts or []]

    with SetWorkflowID(workflow_id):
        assert await run_reattempt_workflow() == (ANSWER, ['announcing'])

    assert [event.event_kind for event in _rejection_events] == snapshot(
        ['part_start', 'final_result', 'part_end', 'model_response_rejected', 'part_start', 'final_result', 'part_end']
    )
    rejected = next(event for event in _rejection_events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected.response.text == ANNOUNCEMENT
    assert isinstance(rejected.reason, ModelRequestAttempt)
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == snapshot(
        [
            'reattempt_stream_agent__model.request_stream',
            'DBOS.patch-pydantic_ai:model_fallback_judges_streamed_responses',
            'DBOS.patch-pydantic_ai:rejected_event_dispatch',
            'reattempt_stream_agent__event_stream_handler',
            'reattempt_stream_agent__model.request_stream',
        ]
    )


UNJUDGED_STREAMED_RESPONSE_WARNING = '`ModelFallback` response handlers in `fallback_on` are not applied'


@pytest.mark.parametrize(
    ('patch', 'expected_output', 'expected_steps'),
    [
        pytest.param(
            'patched',
            (ANSWER, ['announcing']),
            snapshot(
                [
                    'reattempt_stream_agent__model.request_stream',
                    'DBOS.patch-pydantic_ai:model_fallback_judges_streamed_responses',
                    'DBOS.patch-pydantic_ai:rejected_event_dispatch',
                    'reattempt_stream_agent__event_stream_handler',
                    'reattempt_stream_agent__model.request_stream',
                ]
            ),
            id='patched',
        ),
        pytest.param(
            'recorded before the patch',
            (ANNOUNCEMENT, list[str]()),
            snapshot(['reattempt_stream_agent__model.request_stream']),
            id='recorded before the patch',
        ),
        pytest.param(
            'probe interrupted',
            (ANNOUNCEMENT, list[str]()),
            snapshot(['reattempt_stream_agent__model.request_stream']),
            id='probe interrupted',
        ),
    ],
)
async def test_dbos_model_fallback_judging_a_streamed_response_is_gated_by_a_patch(
    allow_model_requests: None,
    dbos: DBOS,
    monkeypatch: pytest.MonkeyPatch,
    patch: str,
    expected_output: tuple[str, list[str]],
    expected_steps: list[str],
) -> None:
    """Only a workflow with the patch marker falls back from a streamed response `ModelFallback` rejected.

    A workflow recorded while `ModelFallback` accepted streamed responses as is has one model step, so the code
    after the upgrade must accept the response too, with the warning it gave then. Faking `DBOS.patch_async` stands
    in for the code before the upgrade, which never called it, and for a probe another step interrupted, which
    records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    _rejection_events.clear()
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def run_reattempt_workflow() -> tuple[str, list[str]]:
        result = await reattempt_stream_agent.run('When does the store open?')
        return result.output, [attempt.model_name or '' for attempt in result.response.failed_attempts or []]

    warns = nullcontext() if patch == 'patched' else pytest.warns(UserWarning, match=UNJUDGED_STREAMED_RESPONSE_WARNING)
    with SetWorkflowID(workflow_id), warns:
        output = await run_reattempt_workflow()

    assert output == expected_output
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)] == expected_steps
    # Only the patched workflow reports the rejection.
    assert ('model_response_rejected' in [event.event_kind for event in _rejection_events]) == (patch == 'patched')


_reattempt_crash_armed = threading.Event()


@DBOS.step()
async def _keep_output(output: str) -> str:
    """A step after the run, so recovery finds a recorded step where `ModelFallback` would make another attempt."""
    return output


@DBOS.workflow()
async def _reattempt_then_crash_workflow() -> str:
    output = await _keep_output((await reattempt_stream_agent.run('When does the store open?')).output)
    if _reattempt_crash_armed.is_set():
        _reattempt_crash_armed.clear()
        raise _ProcessCrash
    return output


async def test_dbos_workflow_that_accepted_a_streamed_response_before_the_patch_recovers(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow that accepted a streamed response `ModelFallback` would now reject recovers by accepting it again.

    Recovery's `DBOS.patch_async` finds the step recorded after the run where the patched code would make another
    attempt, so it takes the unpatched branch. Without the gate, that attempt's model step meets the recorded step
    and recovery fails. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    real_patched = DBOSDurability._patched  # pyright: ignore[reportPrivateUsage]

    async def judging_streamed_responses(self: DBOSDurability[object], patch_id: str) -> bool:
        return patch_id == 'pydantic_ai:model_fallback_judges_streamed_responses' or await real_patched(self, patch_id)

    async def start_before_the_patch_and_crash() -> str:
        workflow_id = f'reattempt-recovery-{uuid.uuid4()}'
        _reattempt_crash_armed.set()
        with monkeypatch.context() as before_upgrade:
            before_upgrade.setattr(DBOS, 'patch_async', before_the_patch)
            with (
                SetWorkflowID(workflow_id),
                pytest.warns(UserWarning, match=UNJUDGED_STREAMED_RESPONSE_WARNING),
                pytest.raises(_ProcessCrash),
            ):
                await _reattempt_then_crash_workflow()
        return workflow_id

    gated_id = await start_before_the_patch_and_crash()
    ungated_id = await start_before_the_patch_and_crash()

    with pytest.warns(UserWarning, match=UNJUDGED_STREAMED_RESPONSE_WARNING):
        handle = await DBOS.resume_workflow_async(gated_id)
        assert await handle.get_result() == ANNOUNCEMENT
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(gated_id)] == snapshot(
        ['reattempt_stream_agent__model.request_stream', '_keep_output']
    )

    monkeypatch.setattr(DBOSDurability, '_patched', judging_streamed_responses)
    handle = await DBOS.resume_workflow_async(ungated_id)
    with pytest.raises(DBOSUnexpectedStepError):
        await handle.get_result()


class _HouseStyleReminder(AbstractCapability[None]):
    """Reminds the model of the house style before each request, as a durable operation."""

    id = 'house_style_reminder'

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.enqueue('Remember the house style.')
        return request_context


def _count_prompts(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompts = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    return ModelResponse(parts=[TextPart(f'read {len(prompts)} prompts')])


wrapped_reminder_agent = Agent(
    FunctionModel(_count_prompts),
    name='wrapped_reminder_agent',
    deps_type=type(None),
    capabilities=[WrapperCapability(_HouseStyleReminder()), DBOSDurability()],
)

_WRAPPED_REMINDER_PATCHED_STEPS = [
    'DBOS.patch-pydantic_ai:dispatch_wrapped_capability_operations',
    'wrapped_reminder_agent__capability__house_style_reminder.before_model_request',
    'wrapped_reminder_agent__model.request',
]
_WRAPPED_REMINDER_UNPATCHED_STEPS = ['wrapped_reminder_agent__model.request']

_wrapped_reminder_crash_armed = threading.Event()


@DBOS.workflow()
async def _wrapped_reminder_workflow() -> str:
    output = (await wrapped_reminder_agent.run('Write the release notes')).output
    if _wrapped_reminder_crash_armed.is_set():
        _wrapped_reminder_crash_armed.clear()
        raise _ProcessCrash
    return output


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_wrapped_capability_operations_dispatch_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker runs a wrapped capability's durable hook in a step.

    A workflow recorded before the patch ran the hook inline, starting no step for it, so recovering it under this
    code must not start one. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called
    it, and for a probe another step interrupted, which records nothing. The hook runs either way.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    with SetWorkflowID(workflow_id):
        assert await _wrapped_reminder_workflow() == 'read 2 prompts'

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == (_WRAPPED_REMINDER_PATCHED_STEPS if patch == 'patched' else _WRAPPED_REMINDER_UNPATCHED_STEPS)


async def test_dbos_workflow_that_ran_a_wrapped_hook_inline_before_the_patch_recovers(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow that ran a wrapped capability's durable hook inline before the patch recovers without its step.

    Its model request is recorded where the patched code starts the hook's step, so recovery's `DBOS.patch_async`
    finds that step there and takes the unpatched branch instead of failing with `DBOSUnexpectedStepError`. A
    workflow started with the patch recovers through its marker, replaying the hook's step. Faking
    `DBOS.patch_async` stands in for the code before the upgrade, which never called it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def start_and_crash() -> str:
        workflow_id = f'wrapped-reminder-recovery-{uuid.uuid4()}'
        _wrapped_reminder_crash_armed.set()
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _wrapped_reminder_workflow()
        return workflow_id

    async def recorded_steps(workflow_id: str) -> list[str]:
        return [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]

    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    unpatched_id = await start_and_crash()
    monkeypatch.undo()
    patched_id = await start_and_crash()

    for workflow_id in (unpatched_id, patched_id):
        handle = await DBOS.resume_workflow_async(workflow_id)
        assert await handle.get_result() == 'read 2 prompts'

    assert await recorded_steps(unpatched_id) == _WRAPPED_REMINDER_UNPATCHED_STEPS
    assert await recorded_steps(patched_id) == _WRAPPED_REMINDER_PATCHED_STEPS


_queued_output_agent = queued_output_agent('queued_output_agent', DBOSDurability())


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_refuses_an_output_with_queued_content_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker refuses an output tool call made while content is queued.

    A workflow recorded before accepted that output, and the end-of-run drain sent the content in another model
    request: the same steps with a different request, so the gate is what keeps it recovering as it ran. Faking
    `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for a probe another
    step interrupted, which records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def queued_output_workflow() -> list[str]:
        return await output_outcomes(_queued_output_agent)

    with SetWorkflowID(workflow_id):
        outcomes = await queued_output_workflow()

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    if patch == 'patched':
        assert outcomes == ['retried', 'success']
        assert steps == snapshot(
            [
                'queued_output_agent__model.request',
                'DBOS.patch-pydantic_ai:refuse_output_while_pending',
                'queued_output_agent__model.request',
            ]
        )
    else:
        assert outcomes == ['success', 'success']
        assert steps == snapshot(['queued_output_agent__model.request', 'queued_output_agent__model.request'])


_streamed_queued_output_agent = streamed_queued_output_agent('streamed_queued_output_agent', DBOSDurability())


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_run_stream_refuses_a_streamed_output_with_queued_content_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker has `run_stream()` refuse an output tool call streamed while content is queued.

    A workflow recorded before the patch committed that output when it streamed in, so recovering it under this code
    must too. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for a
    probe another step interrupted, which records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def streamed_queued_output_workflow() -> str:
        return await streamed_output(_streamed_queued_output_agent)

    with SetWorkflowID(workflow_id):
        output = await streamed_queued_output_workflow()

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    if patch == 'patched':
        assert output == 'second'
        assert steps == snapshot(
            [
                'streamed_queued_output_agent__model.request_stream',
                'streamed_queued_output_agent__model.request_stream',
                'DBOS.patch-pydantic_ai:refuse_output_while_pending',
                'streamed_queued_output_agent__model.request_stream',
            ]
        )
    else:
        assert output == 'first'
        assert steps == snapshot(
            ['streamed_queued_output_agent__model.request_stream', 'streamed_queued_output_agent__model.request_stream']
        )


_queued_submission_agent = queued_submission_agent('queued_submission_agent', DBOSDurability())


async def test_dbos_probes_the_refusal_patch_after_the_tool_steps_for_a_submission(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool's `submit_output` while content is queued doesn't probe the patch from inside the tool.

    Its sibling tool steps may be starting then, which would make the probe's result depend on timing. The check after
    the response's tool steps probes it and refuses the submission instead.

    Not a VCR test: it pins the order of the patch probe and the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())
    events: list[str] = []
    monkeypatch.setattr(queued_output, 'SUBMITTED', events)
    patch_async = DBOS.patch_async

    async def recording_patch(patch_name: str) -> bool:
        events.append('probe')
        return await patch_async(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', recording_patch)

    @DBOS.workflow()
    async def queued_submission_workflow() -> list[str]:
        return await submission_outcomes(_queued_submission_agent)

    with SetWorkflowID(workflow_id):
        outcomes = await queued_submission_workflow()

    assert outcomes == ['refused', 'submitted']
    # Probed once the first `finish` returned, not while it submitted.
    assert events == ['first', 'probe', 'second']
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == snapshot(
        [
            'queued_submission_agent__model.request',
            'DBOS.patch-pydantic_ai:refuse_output_while_pending',
            'queued_submission_agent__model.request',
        ]
    )


async def test_dbos_refuses_an_output_with_queued_content_outside_a_workflow(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """Outside a workflow nothing was recorded, so the output is refused without a patch probe."""
    assert await output_outcomes(_queued_output_agent) == ['retried', 'success']


_streamed_deferred_call_agent = streamed_deferred_call_agent('streamed_deferred_call_agent', DBOSDurability())


@pytest.mark.parametrize('patch', ['patched', 'recorded before the patch', 'probe interrupted'])
async def test_dbos_run_stream_gives_a_deferred_call_to_handlers_behind_a_patch(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patch: str
) -> None:
    """Only a workflow with the patch marker has `run_stream()` give a streamed deferred call to the handlers.

    A workflow recorded before the patch ended the run on the call after the model request step, so recovering it
    under this code must end there too. Faking `DBOS.patch_async` stands in for the code before the upgrade, which
    never called it, and for a probe another step interrupted, which records nothing.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = str(uuid.uuid4())

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    if patch == 'recorded before the patch':
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    elif patch == 'probe interrupted':
        monkeypatch.setattr(DBOS, 'patch_async', interrupted)

    @DBOS.workflow()
    async def run_stream_workflow() -> str:
        return await run_stream_output(_streamed_deferred_call_agent)

    with SetWorkflowID(workflow_id):
        output = await run_stream_workflow()

    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    if patch == 'patched':
        assert output == 'done'
        assert steps == snapshot(
            [
                'streamed_deferred_call_agent__model.request_stream',
                'DBOS.patch-pydantic_ai:run_stream_deferred_handlers',
                'streamed_deferred_call_agent__model.request_stream',
            ]
        )
    else:
        assert output == 'deferred'
        assert steps == snapshot(['streamed_deferred_call_agent__model.request_stream'])


async def test_dbos_run_stream_gives_a_deferred_call_to_handlers_outside_a_workflow(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """Outside a workflow nothing was recorded, so `run_stream()` gives the call to the handlers without a patch.

    Not a VCR test: it pins that DBOS records no patch step outside a workflow; the model is a `FunctionModel`.
    """
    assert await run_stream_output(_streamed_deferred_call_agent) == 'done'


_streamed_deferred_call_crash_armed = threading.Event()


@DBOS.step()
async def _ask_for_approval(output: str) -> str:
    return output


@DBOS.workflow()
async def _stream_deferred_call_then_crash_workflow() -> str:
    output = await _ask_for_approval(await run_stream_output(_streamed_deferred_call_agent))
    if _streamed_deferred_call_crash_armed.is_set():
        _streamed_deferred_call_crash_armed.clear()
        raise _ProcessCrash
    return output


async def test_dbos_workflow_that_ended_run_stream_on_a_deferred_call_before_the_patch_recovers(
    allow_model_requests: None, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow whose `run_stream()` ended on a deferred call before the patch recovers on that path.

    Its next step is the caller's, recorded where the patched code probes for the patch, so recovery's
    `DBOS.patch_async` finds that step there and `run_stream()` ends on the call again, instead of starting the
    handler's model request where the caller's step was recorded. A workflow started with the patch recovers
    through its marker. Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def start_and_crash() -> str:
        workflow_id = f'streamed-deferred-call-recovery-{uuid.uuid4()}'
        _streamed_deferred_call_crash_armed.set()
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _stream_deferred_call_then_crash_workflow()
        return workflow_id

    async def recorded_steps(workflow_id: str) -> list[str]:
        return [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]

    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    unpatched_id = await start_and_crash()
    monkeypatch.undo()
    patched_id = await start_and_crash()

    outputs = [
        await (await DBOS.resume_workflow_async(workflow_id)).get_result() for workflow_id in (unpatched_id, patched_id)
    ]

    assert outputs == ['deferred', 'done']
    assert await recorded_steps(unpatched_id) == snapshot(
        ['streamed_deferred_call_agent__model.request_stream', '_ask_for_approval']
    )
    assert await recorded_steps(patched_id) == snapshot(
        [
            'streamed_deferred_call_agent__model.request_stream',
            'DBOS.patch-pydantic_ai:run_stream_deferred_handlers',
            'streamed_deferred_call_agent__model.request_stream',
            '_ask_for_approval',
        ]
    )


async def test_dbos_reports_a_rejection_that_ends_the_run_before_the_error(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """In a DBOS workflow, a `wrap_model_request` retry that uses up the output retry budget reaches the durable
    `event_stream_handler` before `UnexpectedModelBehavior` fails the workflow."""
    _rejection_events.clear()

    @DBOS.workflow()
    async def run_exhausting_workflow() -> str:
        return (await wrapper_rejection_stream_agent.run('When does the store open?')).output

    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(0\)'):
            await run_exhausting_workflow()

    assert [event.event_kind for event in _rejection_events] == snapshot(
        ['part_start', 'final_result', 'part_end', 'model_response_rejected']
    )


async def test_dbos_agent_iter_in_workflow_fires_event_stream_handler(
    allow_model_requests: None, dbos: DBOS, capfire: CaptureLogfire
) -> None:
    """`agent.iter()` inside a DBOS workflow delivers events to the durable `event_stream_handler`.

    The handler used to be skipped entirely under `iter()`, because `wrap_run_event_stream` was
    applied by `run()`/`run_stream()` rather than by the node stream primitives.
    """

    @DBOS.workflow()
    async def run_iter_workflow() -> str | None:
        async with iter_handler_stream_agent.iter('Say hello') as run:
            async for _node in run:
                pass
        assert run.result is not None
        return run.result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_iter_workflow()

    assert output == snapshot('Hello world')

    exported_event_messages = [
        event
        for span in capfire.exporter.exported_spans_as_dict()
        if (attributes := span.get('attributes'))
        and attributes.get('logfire.msg') == 'runtime_event'
        and isinstance((event := attributes.get('event')), str)
    ]
    assert exported_event_messages != []


async def test_dbos_agent_event_stream_handler_property_outside_workflow(dbos: DBOS) -> None:
    # Outside a DBOS workflow, the `event_stream_handler` property resolves to the effective handler
    # directly, rather than the in-workflow per-event dispatcher.
    agent = Agent(TestModel(), name='event_stream_handler_property_agent')
    dbos_agent = DBOSAgent(agent, event_stream_handler=runtime_event_stream_handler)  # pyright: ignore[reportDeprecated]
    assert dbos_agent.event_stream_handler is runtime_event_stream_handler


@pytest.mark.subprocess(
    reason="starts `tests.mcp_server` over stdio unless an earlier test left `complex_agent`'s server running",
    conditional=True,
)
async def test_mcp_tools_not_cached_when_disabled(allow_model_requests: None, dbos: DBOS) -> None:
    """Verify that wrapper-level caching is skipped when cache_tools=False.

    With caching disabled, every model request should be preceded by a get_tools step,
    rather than only the first one populating the cache.
    """
    mcp_toolset = next(ts for ts in complex_dbos_agent.toolsets if isinstance(ts, DBOSMCPToolset))
    wrapped = cast(MCPToolset[Deps], mcp_toolset.wrapped)

    original_cache_tools = wrapped.cache_tools
    wrapped.cache_tools = False

    try:
        wfid = str(uuid.uuid4())
        with SetWorkflowID(wfid):
            result = await complex_dbos_agent.run(
                'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
            )
        assert result.output == snapshot(
            Response(
                answers=[
                    Answer(label='Capital of the country', answer='Mexico City'),
                    Answer(label='Weather in the capital', answer='Sunny'),
                    Answer(label='Product Name', answer='Pydantic AI'),
                ]
            )
        )

        steps = await dbos.list_workflow_steps_async(wfid)
        step_names = [step['function_name'] for step in steps]
        # Without caching, get_tools should be called 3 times (once per model request)
        assert step_names.count('complex_agent__mcp_server__mcp.get_tools') == 3
    finally:
        wrapped.cache_tools = original_cache_tools


# Test sequential tool call works
@pytest.mark.subprocess(
    reason="starts `tests.mcp_server` over stdio unless an earlier test left `complex_agent`'s server running",
    conditional=True,
)
async def test_complex_agent_run_sequential_tool(allow_model_requests: None, dbos: DBOS) -> None:
    # Set a workflow ID for testing list steps
    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        # DBOSAgent already wraps the `run` function as a DBOS workflow, so we can just call it directly.
        result = await seq_complex_dbos_agent.run(
            'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
        )
    assert result.output == snapshot(
        Response(
            answers=[
                Answer(label='Capital of the country', answer='Mexico City'),
                Answer(label='Weather in the capital', answer='Sunny'),
                Answer(label='Product Name', answer='Pydantic AI'),
            ]
        )
    )

    # Make sure the steps are persisted correctly in the DBOS database.
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'seq_complex_agent__mcp_server__mcp.get_tools',
            'seq_complex_agent__model.request_stream',
            'event_stream_handler',
            'event_stream_handler',
            'event_stream_handler',
            'seq_complex_agent__mcp_server__mcp.call_tool',
            'event_stream_handler',
            'seq_complex_agent__model.request_stream',
            'event_stream_handler',
            'get_weather',
            'event_stream_handler',
            'seq_complex_agent__model.request_stream',
            'event_stream_handler',
            'event_stream_handler',
        ]
    )


@pytest.mark.subprocess(
    reason="starts `tests.mcp_server` over stdio unless an earlier test left `complex_agent`'s server running",
    conditional=True,
)
async def test_multiple_agents(allow_model_requests: None, dbos: DBOS):
    """Test that multiple agents can run in a DBOS workflow."""
    # This is just a smoke test to ensure that multiple agents can run in a DBOS workflow.
    # We don't need to check the output as it's already tested in the individual agent tests.
    result = await simple_dbos_agent.run('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')

    result = await complex_dbos_agent.run(
        'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
    )
    assert result.output == snapshot(
        Response(
            answers=[
                Answer(label='Capital of the Country', answer='Mexico City'),
                Answer(label='Weather in Mexico City', answer='Sunny'),
                Answer(label='Product Name', answer='Pydantic AI'),
            ]
        )
    )


async def test_agent_name_collision(allow_model_requests: None, dbos: DBOS):
    with pytest.raises(
        Exception, match="Duplicate instance registration for class 'DBOSAgent' instance 'simple_agent'"
    ):
        DBOSAgent(simple_agent)  # pyright: ignore[reportDeprecated]


async def test_agent_without_name():
    with pytest.raises(
        UserError,
        match=re.escape(
            "An agent needs to have a unique `name` in order to be used with DBOS. The name will be used to identify the agent's workflows and steps."
        ),
    ):
        DBOSAgent(Agent())  # pyright: ignore[reportDeprecated]


async def test_agent_without_model():
    with pytest.raises(
        UserError,
        match=re.escape(
            'An agent needs to have a `model` in order to be used with DBOS, it cannot be set at agent run time.'
        ),
    ):
        DBOSAgent(Agent(name='test_agent'))  # pyright: ignore[reportDeprecated]


async def test_toolset_without_id():
    # Note: this is allowed in DBOS because we don't wrap the tools automatically in a workflow. It's up to the user to define the tools as DBOS steps if they want to use them as steps in a workflow.
    DBOSAgent(Agent(model=model, name='test_agent', toolsets=[FunctionToolset()]))  # pyright: ignore[reportDeprecated]


async def test_mcp_toolset_without_id():
    # Unlike `FunctionToolset`, an `MCPToolset` is wrapped in a `DBOSMCPToolset` whose step names and per-run
    # tool-defs cache key both derive from the toolset's `id`; without one, two id-less MCP toolsets would
    # collide on both. Require an `id` up front, like Temporal does for all leaf toolsets.
    with pytest.raises(
        UserError,
        match=re.escape(
            'MCP toolsets need to have a unique `id` in order to be used with DBOS. '
            "The ID will be used to identify the MCP server's steps within the workflow. "
            'Set it on the toolset itself with `MCPToolset(..., id=...)`, or, when the toolset '
            "is contributed by a capability, set the capability's `id` "
            "(for example, `MCP(url='...', id='...')`)."
        ),
    ):
        DBOSAgent(Agent(model=model, name='test_agent', toolsets=[MCPToolset('https://example.com/mcp')]))  # pyright: ignore[reportDeprecated]


async def test_capability_contributed_toolset_id_from_capability():
    """A capability's `id` flows to its contributed leaf toolset, so a capability combined with a
    local MCP server can be used under DBOS instead of tripping the id-less-MCP guard. An `MCP` with
    no explicit `id` derives one from its URL, which is what lets the contributed leaf pass the guard.

    This isn't a VCR test: it inspects the constructed toolset tree and DBOS registration during local
    agent construction, before any model or MCP request, so there's no network round-trip to record.

    Regression for https://github.com/pydantic/pydantic-ai/issues/6334.
    """

    def add(x: int) -> int:
        return x + 1  # pragma: no cover

    agent = Agent(
        model,
        name='capability_agent',
        capabilities=[
            Capability(id='billing', tools=[add]),
            MCP(url='https://mcp.example.com/api'),
        ],
    )
    # Previously raised `UserError` from the DBOS id-less-MCP guard because the contributed MCP leaf
    # had `id=None`; it now derives `mcp.example.com` from the URL's hostname, so construction succeeds.
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    leaves: list[AbstractToolset[object]] = []
    for toolset in dbos_agent.toolsets:
        toolset.apply(leaves.append)
    # The contributed MCP leaf carries the URL-derived id; the `billing` function toolset carries the
    # capability id.
    assert any(isinstance(ts, MCPToolset) and ts.id == 'mcp.example.com' for ts in leaves)
    assert any(isinstance(ts, FunctionToolset) and ts.id == 'billing' for ts in leaves)


async def test_capability_contributed_toolsets_with_colliding_derived_id():
    """Two genuinely different MCP servers whose URLs derive the same id are rejected by `Agent`.

    Both would key their steps on `a.com` under DBOS, the second server returning the first's
    cached tools. DBOS used to be what caught it, because `MCP(url=...)` left the capability
    anonymous and only its toolset carried the derived id, so the agent-level capability-id
    uniqueness check had nothing to compare. Now the capability takes the same derived id, and a
    plain `Agent` rejects the pair before any engine is involved -- so the same mistake is reported
    the same way with or without durable execution.

    DBOS keeps its own leaf walk for collisions that never reach a capability id, such as two
    toolsets passed directly to `toolsets=`; `test_nested_toolsets_with_colliding_id` covers that.

    This isn't a VCR test: the collision is rejected during local construction, before any model or
    MCP request, so there's no network round-trip to record.
    """
    with pytest.raises(
        match=re.escape(
            "Capability id 'a.com' is used by multiple capabilities that derived it from their configuration, "
            'such as `MCP` capabilities for servers on the same host. Ids identify one capability within a run, '
            'so pass an explicit `id=` to each: a distinct one for different servers, or the same one where '
            'they configure one server, for example with a rotated credential in the URL.'
        ),
    ):
        DBOSAgent(  # pyright: ignore[reportDeprecated]
            Agent(
                model,
                name='colliding_capability_agent',
                capabilities=[MCP(url='https://a.com/api'), MCP(url='https://a.com/v2/api')],
            )
        )


async def test_nested_toolsets_with_colliding_id():
    """DBOS reports the shape of the collision, not just that there is one.

    Its guard walks the leaves, so it sees a duplicate however deeply the toolset tree nests it, and
    names the `MCPToolset` the user has to change. The id keys the MCP server's step names across
    the whole workflow, so DBOS needs it unique whether or not the server contributes instructions.
    """
    with pytest.raises(
        UserError,
        match=re.escape(
            'MCP toolsets need to have a unique `id` in order to be used with DBOS, '
            "but more than one leaf toolset uses the id 'dup'. "
            "The ID identifies the MCP server's steps within the workflow, so duplicates would collide. "
            'Set a distinct `id` on each `MCPToolset` (or the `Capability`/`MCP` that contributes it) to disambiguate them.'
        ),
    ):
        DBOSAgent(  # pyright: ignore[reportDeprecated]
            Agent(
                model,
                name='colliding_nested_agent',
                toolsets=[
                    CombinedToolset([MCPToolset('https://a.com/api', id='dup')]),
                    MCPToolset('https://a.com/v2/api', id='dup'),
                ],
            )
        )


async def test_dbos_agent():
    assert isinstance(complex_dbos_agent.model, DBOSModel)
    assert complex_dbos_agent.model.wrapped == complex_agent.model

    # DBOS only wraps the MCP server toolsets. Other toolsets are not wrapped.
    toolsets = complex_dbos_agent.toolsets
    assert len(toolsets) == 5

    # Empty function toolset for the agent's own tools
    assert isinstance(toolsets[0], FunctionToolset)
    assert toolsets[0].id == '<agent>'
    assert toolsets[0].tools == {}

    # Function toolset for the wrapped agent's own tools
    assert isinstance(toolsets[1], FunctionToolset)
    assert toolsets[1].id == '<agent>'
    assert toolsets[1].tools.keys() == {'get_weather'}

    # Wrapped 'country' toolset
    assert isinstance(toolsets[2], FunctionToolset)
    assert toolsets[2].id == 'country'
    assert toolsets[2].tools.keys() == {'get_country'}

    # Wrapped 'mcp' MCP server
    assert isinstance(toolsets[3], DBOSMCPToolset)
    assert toolsets[3].id == 'mcp'
    assert toolsets[3].wrapped == complex_agent.toolsets[2]

    # Unwrapped 'external' toolset
    assert isinstance(toolsets[4], ExternalToolset)
    assert toolsets[4].id == 'external'
    assert toolsets[4] == complex_agent.toolsets[3]


async def test_dbos_agent_run(allow_model_requests: None, dbos: DBOS):
    # Note: this runs as a DBOS workflow because we automatically wrap the run function.
    result = await simple_dbos_agent.run('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


def test_dbos_agent_run_sync(allow_model_requests: None, dbos: DBOS):
    # Note: this runs as a DBOS workflow because we automatically wrap the run_sync function.
    # This is equivalent to test_dbos_agent_run_sync_in_workflow
    result = simple_dbos_agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


async def test_dbos_agent_run_stream(allow_model_requests: None):
    # Run stream is not a DBOS workflow, so we can use it directly.
    async with simple_dbos_agent.run_stream('What is the capital of Mexico?') as result:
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


async def test_dbos_agent_run_stream_events(allow_model_requests: None):
    # This doesn't work because `run_stream_events` calls `run` internally, which is automatically wrapped in a DBOS workflow.
    with pytest.raises(
        UserError,
        match=re.escape(
            '`agent.run_stream_events()` cannot be used with DBOS. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        async with simple_dbos_agent.run_stream_events('What is the capital of Mexico?'):
            pass


async def test_dbos_agent_iter(allow_model_requests: None):
    output: list[str] = []
    async with simple_dbos_agent.iter('What is the capital of Mexico?') as run:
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


def test_dbos_agent_run_sync_in_workflow(allow_model_requests: None, dbos: DBOS):
    # DBOS allows calling `run_sync` inside a workflow as a child workflow.
    @DBOS.workflow()
    def run_sync_workflow():
        result = simple_dbos_agent.run_sync('What is the capital of Mexico?')
        return result.output

    output = run_sync_workflow()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_dbos_agent_run_stream_in_workflow(allow_model_requests: None, dbos: DBOS):
    @DBOS.workflow()
    async def run_stream_workflow():
        async with simple_dbos_agent.run_stream('What is the capital of Mexico?') as result:
            pass
        return await result.get_output()  # pragma: no cover

    with workflow_raises(
        UserError,
        snapshot(
            '`agent.run_stream()` cannot be used inside a DBOS workflow. '
            'Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        await run_stream_workflow()


async def test_dbos_agent_run_stream_events_in_workflow(allow_model_requests: None, dbos: DBOS):
    @DBOS.workflow()
    async def run_stream_events_workflow():
        async with simple_dbos_agent.run_stream_events('What is the capital of Mexico?') as event_stream:
            return [event async for event in event_stream]  # pragma: no cover

    with workflow_raises(
        UserError,
        snapshot(
            '`agent.run_stream_events()` cannot be used with DBOS. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        await run_stream_events_workflow()


async def test_dbos_agent_realtime_session_in_workflow():
    # A realtime session opens a long-lived, non-deterministic connection, so it can't run inside a
    # workflow; the guard trips before the model is ever connected.
    with patch.object(DBOS, 'workflow_id', 'wf-1'):
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            async with simple_dbos_agent.realtime(cast('Any', object())).session():
                pass  # pragma: no cover


async def test_dbos_agent_realtime_signaling_in_workflow():
    # Browser-call signaling issues a live provider request, so workflow code can't call it directly:
    # the two helpers reach the agent through `_resolve_realtime_session`, which the wrapper guards too.
    with patch.object(DBOS, 'workflow_id', 'wf-1'):
        realtime = simple_dbos_agent.realtime(cast('Any', object()))
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.answer_webrtc_offer('v=0')
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.hang_up(WebRTCSession(provider_name='openai', session_id='rtc_x'))


async def test_dbos_agent_realtime_signaling_in_step():
    # Inside a step — the boundary where DBOS records non-deterministic I/O — signaling delegates to
    # the wrapped agent like `run()` does. The fake model has no WebRTC support, so reaching *its*
    # refusal proves the workflow guard let the call through.
    with patch.object(DBOS, 'workflow_id', 'wf-1'), patch.object(DBOS, 'step_id', 7):
        realtime = simple_dbos_agent.realtime(_FakeRealtimeModel())
        with pytest.raises(UserError, match='does not support WebRTC'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot end a call from the server'):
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


async def test_dbos_agent_realtime_session_outside_workflow():
    # Outside a workflow, the session is delegated to the wrapped agent.
    async with simple_dbos_agent.realtime(_FakeRealtimeModel()).session() as session:
        assert isinstance(session, RealtimeSession)
        assert [event async for event in session] == []


async def test_dbos_agent_realtime_session_in_step():
    # Inside a step, where DBOS records the result, a session is delegated to the wrapped agent like signaling is.
    with patch.object(DBOS, 'workflow_id', 'wf-1'), patch.object(DBOS, 'step_id', 7):
        async with simple_dbos_agent.realtime(_FakeRealtimeModel()).session() as session:
            assert [event async for event in session] == []


async def test_dbos_durability_realtime_session_outside_workflow(dbos: DBOS) -> None:
    """Outside a workflow nothing is replayed, so the agent opens an ordinary session that isn't durable."""
    agent = Agent(TestModel(), name='durability_realtime_outside', capabilities=[DBOSDurability()])
    async with agent.realtime(_FakeRealtimeModel()).session() as session:
        assert [event async for event in session] == []


async def test_dbos_durability_realtime_session_in_workflow(dbos: DBOS) -> None:
    """`DBOSDurability` refuses a session in workflow code, before the provider is contacted."""
    agent = Agent(TestModel(), name='durability_realtime_session', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def open_session() -> None:
        async with agent.realtime(_FakeRealtimeModel()).session():
            pass  # pragma: no cover

    with workflow_raises(
        UserError,
        snapshot(
            'Realtime sessions cannot run in DBOS workflow code: a live provider connection cannot be recorded or replayed. That includes `answer_webrtc_offer()`, `create_client_secret()` and `hang_up()`, which send provider requests. Use them outside the workflow, or inside a durable step. See https://pydantic.dev/docs/ai/realtime/deployment/#durable-execution'
        ),
    ):
        await open_session()


async def test_dbos_durability_realtime_session_in_step(dbos: DBOS) -> None:
    """Inside a step, where DBOS records the result, `DBOSDurability` lets a session open."""
    agent = Agent(TestModel(), name='durability_realtime_session_in_step', capabilities=[DBOSDurability()])

    @DBOS.step()
    async def open_session() -> int:
        async with agent.realtime(_FakeRealtimeModel()).session() as session:
            return len([event async for event in session])

    @DBOS.workflow()
    async def run_session_step() -> int:
        return await open_session()

    assert await run_session_step() == 0


async def test_dbos_durability_realtime_signaling_in_workflow_and_step(dbos: DBOS) -> None:
    """Signaling is refused in workflow code but runs inside a step, where DBOS records its result."""
    agent = Agent(TestModel(), name='durability_realtime_signaling', capabilities=[DBOSDurability()])
    realtime = agent.realtime(_FakeRealtimeModel())
    call = WebRTCSession(provider_name='openai', session_id='rtc_x')

    @DBOS.step()
    async def signal_in_step() -> None:
        # The fake model has no WebRTC support, so reaching its own refusal shows the durability check let the call through.
        with pytest.raises(UserError, match='does not support WebRTC'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot end a call from the server'):
            await realtime.hang_up(call)

    @DBOS.workflow()
    async def signal() -> None:
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.answer_webrtc_offer('v=0')
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot run in DBOS workflow code'):
            await realtime.hang_up(call)
        await signal_in_step()

    await signal()


async def test_dbos_agent_iter_in_workflow(allow_model_requests: None, dbos: DBOS):
    # DBOS allows calling `iter` inside a workflow as a step.
    @DBOS.workflow()
    async def run_iter_workflow():
        output: list[str] = []
        async with simple_dbos_agent.iter('What is the capital of Mexico?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for chunk in stream.stream_text(debounce_by=None):
                            output.append(chunk)
        return output

    output = await run_iter_workflow()
    # If called in a workflow, the output is a single concatenated string.
    assert output == snapshot(
        [
            'The capital of Mexico is Mexico City.',
        ]
    )


async def test_dbos_agent_run_in_workflow_with_event_stream_handler(allow_model_requests: None, dbos: DBOS) -> None:
    # DBOS workflow input must be serializable, so we cannot use an inner function as an argument.
    # It's fine to pass in an event_stream_handler that is defined as a top-level function.
    async def simple_event_stream_handler(
        ctx: RunContext,
        stream: AsyncIterable[AgentStreamEvent],
    ):
        pass

    with pytest.raises(Exception) as exc_info:
        await simple_dbos_agent.run('What is the capital of Mexico?', event_stream_handler=simple_event_stream_handler)

    # 3.14+: _pickle.PicklingError("Can't pickle local object <function ...>")
    # <=3.13: AttributeError("Can't get local object '...<locals>...'")
    assert 'local object' in str(exc_info.value) and 'simple_event_stream_handler' in str(exc_info.value)


async def test_dbos_agent_run_in_workflow_with_model(allow_model_requests: None, dbos: DBOS):
    # A non-DBOS model is not wrapped as steps so it's not deterministic and cannot be used in a DBOS workflow.
    with workflow_raises(
        UserError,
        snapshot(
            'Non-DBOS model cannot be set at agent run time inside a DBOS workflow, it must be set at agent creation time.'
        ),
    ):
        await simple_dbos_agent.run('What is the capital of Mexico?', model=model)


async def test_dbos_cancel_suspended_response_runs_in_step(allow_model_requests: None, dbos: DBOS):
    """`DBOSModel.cancel_suspended_response` must run as a DBOS step, not inline in the workflow.

    The provider teardown that cancels a server-side suspended/background job is a raw HTTP call;
    wrapping it as a step makes it durable, retried, and recorded rather than running unrecorded
    inside the workflow.
    """
    cancelled: list[ModelResponse] = []

    class RecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            cancelled.append(response)

    dbos_model = DBOSModel(
        RecordingModel(),
        step_name_prefix='cancel_suspended',
        step_config={},
        get_event_stream_handler=lambda: None,
    )
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')

    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def cancel_in_workflow() -> None:
        await dbos_model.cancel_suspended_response(response)

    with SetWorkflowID(wfid):
        await cancel_in_workflow()

    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(['cancel_suspended__model.cancel_suspended_response'])
    assert cancelled == [response]


async def test_dbos_agent_run_in_workflow_with_toolsets(allow_model_requests: None, dbos: DBOS):
    # Since DBOS does not automatically wrap the tools in a workflow, and allows dynamic steps, we can pass in toolsets directly.
    result = await simple_dbos_agent.run('What is the capital of Mexico?', toolsets=[FunctionToolset()])
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


async def test_dbos_agent_run_in_workflow_with_runtime_external_toolset(dbos: DBOS):
    def request_external_tool(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(request_external_tool),
        name='runtime_external_toolset_agent',
        output_type=[str, DeferredToolRequests],
    )
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    result = await dbos_agent.run(
        'Call the runtime external tool.',
        toolsets=[
            ExternalToolset(
                tool_defs=[
                    ToolDefinition(
                        name='external',
                        parameters_json_schema={
                            'type': 'object',
                            'properties': {'query': {'type': 'string'}},
                            'required': ['query'],
                        },
                    )
                ],
                id='external',
            )
        ],
    )

    assert result.output == DeferredToolRequests(
        calls=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')],
        validated_args={'call-1': {'query': 'runtime'}},
    )


def runtime_tool() -> str:
    return 'tool-result'


async def test_dbos_agent_run_in_workflow_with_runtime_function_toolset(dbos: DBOS):
    # Unlike Temporal and Prefect, DBOS runs function tools inline rather than wrapping them, so a
    # `FunctionToolset` added per-run is allowed and executes like a constructor-time one. (The toolset,
    # like all DBOS workflow arguments, must be serializable, so the tool is a module-level function.)
    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('runtime_tool', {}, tool_call_id='call-1')])

    agent = Agent(FunctionModel(call_then_answer), name='runtime_function_toolset_agent')
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    result = await dbos_agent.run(
        'Call the runtime tool.', toolsets=[FunctionToolset(tools=[runtime_tool], id='runtime_fn')]
    )
    assert result.output == 'done'
    assert any(
        isinstance(part, ToolReturnPart) and part.content == 'tool-result'
        for message in result.all_messages()
        for part in message.parts
    )


async def test_dbos_agent_run_in_workflow_rejects_runtime_mcp_toolset(dbos: DBOS):
    with workflow_raises(
        UserError,
        snapshot(
            "MCPToolset 'runtime_mcp' cannot be added at runtime with DBOS, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime."
        ),
    ):
        await simple_dbos_agent.run(
            'Hello',
            toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='runtime_mcp')],
        )


async def test_dbos_agent_run_in_workflow_rejects_runtime_dynamic_toolset(dbos: DBOS):
    with workflow_raises(
        UserError,
        snapshot(
            "DynamicToolset 'runtime_dynamic' cannot be added at runtime with DBOS, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime."
        ),
    ):
        await simple_dbos_agent.run(
            'Hello',
            toolsets=[DynamicToolset(lambda _: FunctionToolset(), id='runtime_dynamic')],
        )


async def test_dbos_agent_override_model_in_workflow(allow_model_requests: None, dbos: DBOS):
    # We cannot override the model to a non-DBOS one in a DBOS workflow.
    with workflow_raises(
        UserError,
        snapshot(
            'Non-DBOS model cannot be contextually overridden inside a DBOS workflow, it must be set at agent creation time.'
        ),
    ):
        with simple_dbos_agent.override(model=model):
            pass


async def test_dbos_agent_override_toolsets_in_workflow(allow_model_requests: None, dbos: DBOS):
    # Since DBOS does not automatically wrap the tools in a workflow, and allows dynamic steps, we can override toolsets directly.
    @DBOS.workflow()
    async def run_with_toolsets():
        with simple_dbos_agent.override(toolsets=[FunctionToolset()]):
            pass

    await run_with_toolsets()


async def test_dbos_agent_override_tools_in_workflow(allow_model_requests: None, dbos: DBOS):
    # Since DBOS does not automatically wrap the tools in a workflow, and allows dynamic steps, we can override tools directly.
    @DBOS.workflow()
    async def run_with_tools():
        with simple_dbos_agent.override(tools=[get_weather]):
            result = await simple_dbos_agent.run('What is the capital of Mexico?')
            return result.output

    output = await run_with_tools()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_dbos_agent_override_deps_in_workflow(allow_model_requests: None, dbos: DBOS):
    # This is allowed
    @DBOS.workflow()
    async def run_with_deps():
        with simple_dbos_agent.override(deps=None):
            result = await simple_dbos_agent.run('What is the capital of the country?')
            return result.output

    output = await run_with_deps()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_dbos_model_stream_direct(allow_model_requests: None, dbos: DBOS):
    @DBOS.workflow()
    async def run_model_stream():
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt('What is the capital of Mexico?')]
        async with model_request_stream(complex_dbos_agent.model, messages) as stream:
            async for _ in stream:
                pass

    with workflow_raises(
        AssertionError,
        snapshot(
            'A DBOS model cannot be used with `pydantic_ai.direct.model_request_stream()` as it requires a `run_context`. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        await run_model_stream()


@dataclass
class UnserializableDeps:
    client: AsyncClient


unserializable_deps_agent = Agent(model, name='unserializable_deps_agent', deps_type=UnserializableDeps)


@unserializable_deps_agent.tool
async def get_model_name(ctx: RunContext[UnserializableDeps]) -> int:
    return ctx.deps.client.max_redirects  # pragma: lax no cover


async def test_dbos_agent_with_unserializable_deps_type(allow_model_requests: None, dbos: DBOS):
    unserializable_deps_dbos_agent = DBOSAgent(unserializable_deps_agent)  # pyright: ignore[reportDeprecated]
    # Test this raises a serialization error because httpx.AsyncClient is not serializable.
    with pytest.raises(Exception) as exc_info:
        async with AsyncClient() as client:
            # This will trigger the client to be unserializable
            logfire.instrument_httpx(client, capture_all=True)
            await unserializable_deps_dbos_agent.run('What is the model name?', deps=UnserializableDeps(client=client))

    assert str(exc_info.value) == snapshot("cannot pickle '_thread.RLock' object")


# Test dynamic toolsets in an agent with DBOS


@DBOS.step()
def temperature_celsius(city: str) -> float:
    return 21.0


@DBOS.step()
def temperature_fahrenheit(city: str) -> float:
    return 69.8


weather_toolset = FunctionToolset(tools=[temperature_celsius, temperature_fahrenheit])


@weather_toolset.tool
@DBOS.step()
def conditions(ctx: RunContext, city: str) -> str:
    if ctx.run_step % 2 == 0:
        return "It's sunny"  # pragma: lax no cover
    else:
        return "It's raining"


datetime_toolset = FunctionToolset()


@DBOS.step()
def now_func() -> datetime:
    return datetime.now()


datetime_toolset.add_function(now_func, name='now')


@dataclass
class ToggleableDeps:
    active: Literal['weather', 'datetime']

    def toggle(self):
        if self.active == 'weather':
            self.active = 'datetime'
        else:
            self.active = 'weather'


test_model = TestModel()
dynamic_agent = Agent(name='dynamic_agent', model=test_model, deps_type=ToggleableDeps)


@dynamic_agent.toolset
def toggleable_toolset(ctx: RunContext[ToggleableDeps]) -> FunctionToolset:
    if ctx.deps.active == 'weather':
        return weather_toolset
    else:
        return datetime_toolset


@dynamic_agent.tool
def toggle(ctx: RunContext[ToggleableDeps]):
    ctx.deps.toggle()


dynamic_dbos_agent = DBOSAgent(dynamic_agent)  # pyright: ignore[reportDeprecated]


def test_dbos_agent_explicit_run_id(dbos: DBOS):
    """A pre-minted `run_id=` is preserved through DBOSAgent.run_sync."""
    agent = Agent(TestModel(custom_output_text='ok'), name='run_id_dbos_agent')
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]

    result = dbos_agent.run_sync('Hello', run_id='run-from-dbos')
    assert result.run_id == 'run-from-dbos'
    assert all(m.run_id == 'run-from-dbos' for m in result.all_messages())


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
def test_dynamic_toolset(dbos: DBOS):
    weather_deps = ToggleableDeps('weather')

    result = dynamic_dbos_agent.run_sync('Toggle the toolset', deps=weather_deps)
    assert result.output == snapshot(
        '{"toggle":null,"temperature_celsius":21.0,"temperature_fahrenheit":69.8,"conditions":"It\'s raining"}'
    )

    result = dynamic_dbos_agent.run_sync('Toggle the toolset', deps=weather_deps)
    assert result.output == snapshot(IsStr(regex=r'{"toggle":null,"now":".+?"}'))


# Test human-in-the-loop with DBOS agent
hitl_agent = Agent(
    model,
    name='hitl_agent',
    output_type=[str, DeferredToolRequests],
    instructions='Just call tools without asking for confirmation.',
)


@hitl_agent.tool
@DBOS.step()
def create_file(ctx: RunContext, path: str) -> None:
    raise CallDeferred


@hitl_agent.tool
@DBOS.step()
def delete_file(ctx: RunContext, path: str) -> bool:
    if not ctx.tool_call_approved:
        raise ApprovalRequired
    return True


hitl_dbos_agent = DBOSAgent(hitl_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_agent_with_hitl_tool(allow_model_requests: None, dbos: DBOS):
    # Main loop for the agent, keep running until we get a final string output.
    @DBOS.workflow()
    async def hitl_main_loop(prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        deferred_tool_results: DeferredToolResults | None = None
        while True:
            result = await hitl_dbos_agent.run(message_history=messages, deferred_tool_results=deferred_tool_results)
            messages = result.all_messages()

            if isinstance(result.output, DeferredToolRequests):
                deferred_tool_requests = result.output
                # Set deferred_tool_requests as a DBOS workflow event, so the external functions can see it.
                await DBOS.set_event_async('deferred_tool_requests', deferred_tool_requests)

                # Wait for the deferred tool requests to be handled externally.
                deferred_tool_results = await DBOS.recv_async('deferred_tool_results', timeout_seconds=30)
            else:
                return result

    wf_handle = await DBOS.start_workflow_async(hitl_main_loop, 'Delete the file `.env` and create `test.txt`')

    while True:
        await asyncio.sleep(1)
        status = await wf_handle.get_status()
        if status.status == 'SUCCESS':
            break

        assert status.status == 'PENDING'
        # Wait and check if the workflow has set a deferred tool request event.
        deferred_tool_requests = await DBOS.get_event_async(
            wf_handle.workflow_id, 'deferred_tool_requests', timeout_seconds=1
        )
        if deferred_tool_requests is not None:  # pragma: no branch
            results = DeferredToolResults()
            # Approve all calls
            for tool_call in deferred_tool_requests.approvals:
                results.approvals[tool_call.tool_call_id] = True

            for tool_call in deferred_tool_requests.calls:
                results.calls[tool_call.tool_call_id] = 'Success'

            # Signal the workflow with the results.
            await DBOS.send_async(wf_handle.workflow_id, results, topic='deferred_tool_results')

    result = await wf_handle.get_result()
    assert result.output == snapshot('The file `.env` has been deleted and `test.txt` has been created successfully.')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Delete the file `.env` and create `test.txt`',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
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
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0006375'),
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
                    'timestamp': IsDatetime(),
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
                timestamp=IsNow(tz=UTC),
                instructions='Just call tools without asking for confirmation.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='The file `.env` has been deleted and `test.txt` has been created successfully.')
                ],
                usage=RequestUsage(
                    input_tokens=133,
                    output_tokens=19,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0005225'),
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
                    'timestamp': IsDatetime(),
                },
                provider_response_id=IsStr(),
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
            ),
        ]
    )


def test_dbos_agent_with_hitl_tool_sync(allow_model_requests: None, dbos: DBOS):
    # Main loop for the agent, keep running until we get a final string output.
    @DBOS.workflow()
    def hitl_main_loop_sync(prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        deferred_tool_results: DeferredToolResults | None = None
        while True:
            result = hitl_dbos_agent.run_sync(message_history=messages, deferred_tool_results=deferred_tool_results)
            messages = result.all_messages()

            if isinstance(result.output, DeferredToolRequests):
                deferred_tool_requests = result.output
                # Set deferred_tool_requests as a DBOS workflow event, so the external functions can see it.
                DBOS.set_event('deferred_tool_requests', deferred_tool_requests)

                # Wait for the deferred tool requests to be handled externally.
                deferred_tool_results = DBOS.recv('deferred_tool_results', timeout_seconds=30)
            else:
                return result

    wf_handle = DBOS.start_workflow(hitl_main_loop_sync, 'Delete the file `.env` and create `test.txt`')

    while True:
        time.sleep(1)
        status = wf_handle.get_status()
        if status.status == 'SUCCESS':
            break

        # Wait and check if the workflow has set a deferred tool request event.
        deferred_tool_requests = DBOS.get_event(wf_handle.workflow_id, 'deferred_tool_requests', timeout_seconds=1)
        if deferred_tool_requests is not None:  # pragma: no branch
            results = DeferredToolResults()
            # Approve all calls
            for tool_call in deferred_tool_requests.approvals:
                results.approvals[tool_call.tool_call_id] = True

            for tool_call in deferred_tool_requests.calls:
                results.calls[tool_call.tool_call_id] = 'Success'

            # Signal the workflow with the results.
            DBOS.send(wf_handle.workflow_id, results, topic='deferred_tool_results')

    result = wf_handle.get_result()
    assert result.output == snapshot('The file `.env` has been deleted and `test.txt` has been created successfully.')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Delete the file `.env` and create `test.txt`',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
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
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0006375'),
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
                    'timestamp': IsDatetime(),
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
                timestamp=IsNow(tz=UTC),
                instructions='Just call tools without asking for confirmation.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='The file `.env` has been deleted and `test.txt` has been created successfully.')
                ],
                usage=RequestUsage(
                    input_tokens=133,
                    output_tokens=19,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0005225'),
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
                    'timestamp': IsDatetime(),
                },
                provider_response_id=IsStr(),
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'context_window': {'model_name': 'gpt-4o', 'tokens': 128000}}},
            ),
        ]
    )


# Test model retry

model_retry_agent = Agent(model, name='model_retry_agent')


@model_retry_agent.tool_plain
@DBOS.step()
def get_weather_in_city(city: str) -> str:
    if city != 'Mexico City':
        raise ModelRetry('Did you mean Mexico City?')
    return 'sunny'


model_retry_dbos_agent = DBOSAgent(model_retry_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_agent_with_model_retry(allow_model_requests: None, dbos: DBOS):
    result = await model_retry_dbos_agent.run('What is the weather in CDMX?')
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
                timestamp=IsNow(tz=UTC),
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
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0002875'),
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
                    'timestamp': IsDatetime(),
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
                timestamp=IsNow(tz=UTC),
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
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.0003875'),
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
                    'timestamp': IsDatetime(),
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
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The weather in Mexico City is currently sunny.')],
                usage=RequestUsage(
                    input_tokens=116,
                    output_tokens=10,
                    output_reasoning_tokens=0,
                    details={
                        'accepted_prediction_tokens': 0,
                        'audio_tokens': 0,
                        'reasoning_tokens': 0,
                        'rejected_prediction_tokens': 0,
                    },
                    cost=Decimal('0.00039'),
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
                    'timestamp': IsDatetime(),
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
@DBOS.step()
def failing_tool() -> str:
    raise ToolFailed('Disk full')


tool_failed_dbos_agent = DBOSAgent(tool_failed_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_agent_with_tool_failed(dbos: DBOS):
    result = await tool_failed_dbos_agent.run('Call the failing tool')
    tool_returns = [
        (part.tool_name, part.content, part.outcome)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]

    assert tool_returns == [('failing_tool', 'Disk full', 'failed')]


class CustomModelSettings(ModelSettings, total=False):
    custom_setting: str


def return_settings(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(str(agent_info.model_settings))])


model_settings = CustomModelSettings(max_tokens=123, custom_setting='custom_value')
return_settings_model = FunctionModel(return_settings, settings=model_settings)

settings_agent = Agent(return_settings_model, name='settings_agent')
settings_dbos_agent = DBOSAgent(settings_agent)  # pyright: ignore[reportDeprecated]


async def test_custom_model_settings(allow_model_requests: None, dbos: DBOS):
    result = await settings_dbos_agent.run('Give me those settings')
    assert result.output == snapshot("{'max_tokens': 123, 'custom_setting': 'custom_value'}")


def return_mcp_instructions(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(agent_info.instructions or '')])


_uninit_instructions_toolset = dbosify_mcp_toolset(
    MCPToolset(
        FastMCPTransport(test_mcp_server),
        include_instructions=True,
        init_timeout=READINESS_WAIT_TIMEOUT,
    ),
    step_name_prefix='coverage_test',
    step_config={},
)


async def test_dbos_mcp_toolset_get_instructions_falls_back_to_step(dbos: DBOS):
    """When the MCP server isn't initialized locally, DBOS wrapper fetches instructions via a step."""
    run_context = RunContext(deps=0, model=TestModel(), usage=RunUsage())

    instructions = await _uninit_instructions_toolset.get_instructions(run_context)
    assert instructions == InstructionPart(content='Be a helpful assistant.', dynamic=False)


async def test_dbos_mcp_toolset_get_instructions_uses_step_when_server_warm(dbos: DBOS):
    """A warm in-process MCP server must not short-circuit the `get_instructions` step (#5884).

    Whether the step runs must not depend on process warmth: skipping it when the wrapped
    server already holds instructions locally makes the durable schedule diverge between the
    original execution and replay/recovery in a differently-warm process.

    Not a VCR test: what's asserted is *which side* serves the instructions (the DBOS step vs
    the warm server's local cache) — invisible to a network cassette, since both paths issue
    the same MCP traffic.
    """
    inner = MCPToolset(
        FastMCPTransport(test_mcp_server),
        include_instructions=True,
        id='warm_instructions_test',
        init_timeout=READINESS_WAIT_TIMEOUT,
    )
    wrapper = dbosify_mcp_toolset(inner, step_name_prefix='warm_instructions_test', step_config={})
    run_context = RunContext(deps=0, model=TestModel(), usage=RunUsage())

    step_calls: list[str] = []
    original_operation = wrapper._get_instructions_operation  # pyright: ignore[reportPrivateUsage]
    assert original_operation is not None

    async def recording_operation(
        ctx: RunContext[object],
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        step_calls.append('step')
        return await original_operation(ctx)

    wrapper._get_instructions_operation = recording_operation  # pyright: ignore[reportPrivateUsage]

    # Hold the wrapped server entered so it can serve instructions locally (warm process).
    async with inner:
        assert await inner.get_instructions(run_context) is not None
        instructions = await wrapper.get_instructions(run_context)

    assert instructions == InstructionPart(content='Be a helpful assistant.', dynamic=False, on_change='append')
    assert step_calls == ['step']


# Exercises the `DBOSMCPToolset` wrapper's `get_instructions` step path with a real `MCPToolset`.
mcptoolset_instructions_agent = Agent(
    FunctionModel(return_mcp_instructions),
    name='mcptoolset_instructions_agent',
    toolsets=[
        MCPToolset(
            FastMCPTransport(test_mcp_server),
            include_instructions=True,
            id='mcp',
            init_timeout=READINESS_WAIT_TIMEOUT,
        )
    ],
)
mcptoolset_instructions_dbos_agent = DBOSAgent(mcptoolset_instructions_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_mcptoolset_instructions_propagate(dbos: DBOS):
    """`MCPToolset` instructions propagate through the `DBOSMCPToolset` wrapper."""
    result = await mcptoolset_instructions_dbos_agent.run('Use MCP instructions')
    assert result.output == snapshot("""\
<pyai:context id="toolset:mcp">
Be a helpful assistant.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")


def test_dbosify_mcptoolset_dispatches_to_dbosmcptoolset():
    """`DBOSAgent` wraps `MCPToolset` in `DBOSMCPToolset`."""
    from pydantic_ai.durable_exec.dbos._mcp_toolset import DBOSMCPToolset

    toolset = MCPToolset('https://example.com/mcp', id='test_dispatch')
    agent = Agent(model=model, name='dispatch_agent', toolsets=[toolset])
    dbos_agent = DBOSAgent(agent)  # pyright: ignore[reportDeprecated]
    wrapped = next(ts for ts in dbos_agent._toolsets if isinstance(ts, DBOSMCPToolset))  # pyright: ignore[reportPrivateUsage]
    assert wrapped.wrapped is toolset


async def test_dbos_mcptoolset_returns_cached_tool_defs(dbos: DBOS):
    """When the run's tool-defs cache is populated, `DBOSMCPToolset.get_tools` returns from it without invoking the step."""
    from pydantic_ai.durable_exec.dbos._mcp_toolset import dbosify_mcp_toolset

    inner = MCPToolset('https://example.com/mcp', id='cache_return_test')
    wrapper = dbosify_mcp_toolset(inner, step_name_prefix='cache_return_test', step_config={})
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage(), max_retries=5)
    run_context._mcp_tool_defs_cache['cache_return_test'] = {  # pyright: ignore[reportPrivateUsage]
        'foo': ToolDefinition(name='foo', parameters_json_schema={'type': 'object'}),
    }

    tools = await wrapper.get_tools(run_context)
    assert list(tools.keys()) == ['foo']
    # Returned ToolsetTool wraps the cached `ToolDefinition` via `tool_for_tool_def` on the wrapped MCPToolset,
    # inheriting the agent-level retry count from the run context (rather than a hard-coded default).
    assert tools['foo'].tool_def.name == 'foo'
    assert tools['foo'].max_retries == 5


_mcp_task_dbos_agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        TestModel(call_tools=['required_task_tool', 'optional_task_tool']),
        name='mcp_task_dbos_agent',
        toolsets=[
            MCPToolset(
                StdioTransport(command='python', args=['-m', 'tests.mcp_task_server']),
                id='mcp_tasks',
                init_timeout=20,
                prefer_tasks=False,
            )
        ],
    )
)


_OPTIONAL_TASK_ROUTING = 'optional_task' if MCP_SDK_V2 else 'optional_sync'


@pytest.mark.subprocess(reason='connects to `tests.mcp_task_server` over stdio')
@pytest.mark.skipif(TASK_SERVER_UNAVAILABLE, reason='fastmcp-tasks not installed')
async def test_dbos_mcptoolset_preserves_task_routing(dbos: DBOS):
    """Effective task routing in `ToolDefinition.metadata` survives DBOS steps.

    Which way the *optional* tool routes is the installed generation's call, not ours: FastMCP 3
    speaks SEP-1686, where the client asks and `prefer_tasks` is off, so the tool runs inline;
    FastMCP 4 speaks SEP-2663, where the server directs task creation and takes it up on the offer.
    What this pins either way is that the routing the toolset resolved survives the round trip
    through DBOS steps rather than collapsing to the default.
    """
    result = await _mcp_task_dbos_agent.run('Call both tools')

    assert (
        result.output
        == f'{{"required_task_tool":"required_completed","optional_task_tool":"{_OPTIONAL_TASK_ROUTING}"}}'
    )


def _call_mcp_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Two model steps: call an MCP tool on the first request, return text on the second.

    Two model requests means `get_tools` runs twice on the MCP toolset within one run, so the
    run-scoped cache (and whether it schedules a step each time) is exercised.
    """
    tool_returned = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if tool_returned:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('get_weather_forecast', {'location': 'Mexico City'})])


mcp_replay_agent = Agent(
    FunctionModel(_call_mcp_then_finish),
    name='mcp_replay_agent',
    toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='mcp', init_timeout=20)],
)
mcp_replay_dbos_agent = DBOSAgent(mcp_replay_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_mcp_get_tools_recorded_independently_per_run(allow_model_requests: None, dbos: DBOS):
    """#5875 regression: DBOS `get_tools` step scheduling must depend only on the workflow's own history.

    The run-scoped tool-defs cache collapses the per-request `get_tools` calls to a single recorded
    step within a run (the #4331 win). Crucially the cache lives on the run, not on the process-shared
    wrapper instance: two workflows executed back-to-back in the same worker process each record their
    own `get_tools` step at the front. With the old instance-level cache, run 2 would read run 1's warm
    cache and record ZERO `get_tools` steps — a different recorded step sequence than a cold run, which
    is what breaks replay determinism on recovery (`DBOSUnexpectedStepError`).
    """
    get_tools_step = 'mcp_replay_agent__mcp_server__mcp.get_tools'

    async def run_and_list_steps() -> list[str]:
        wfid = str(uuid.uuid4())
        with SetWorkflowID(wfid):
            result = await mcp_replay_dbos_agent.run('hello')
        assert result.output == 'done'
        return [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]

    run1_steps = await run_and_list_steps()
    run2_steps = await run_and_list_steps()

    # Within a run, the run-scoped cache collapses both requests' `get_tools` calls to one step, at the front.
    assert run1_steps.count(get_tools_step) == 1
    assert run1_steps[0] == get_tools_step
    # Run 2 records `get_tools` independently — it does NOT inherit run 1's warm process cache (the #5875 fix).
    assert run2_steps.count(get_tools_step) == 1
    assert run2_steps[0] == get_tools_step


def _always_call_erroring_mcp_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Keep calling the MCP tool that always errors, so the agent's tool-retry budget is what stops the run."""
    return ModelResponse(parts=[ToolCallPart('get_error', {})])


mcp_retry_budget_agent = Agent(
    FunctionModel(_always_call_erroring_mcp_tool),
    name='mcp_retry_budget_agent',
    retries=3,
    toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='retry_budget_mcp', init_timeout=20)],
)
mcp_retry_budget_dbos_agent = DBOSAgent(mcp_retry_budget_agent)  # pyright: ignore[reportDeprecated]


async def test_dbos_mcp_tool_inherits_agent_retries(allow_model_requests: None, dbos: DBOS):
    """#5180 regression: a durably-wrapped MCP tool enforces the agent's tool-retry budget, not a hard-coded 1.

    The durable wrapper resolves tools inside a step and keeps only the serializable `ToolDefinition`,
    rebuilding each `ToolsetTool` on the workflow side via `MCPToolset.tool_for_tool_def`. When that
    rebuild ignored the run context, `Agent(retries=3)` was silently enforced as 1.
    """
    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'get_error' exceeded max retries count of 3"):
        await mcp_retry_budget_dbos_agent.run('hello')


async def test_dbos_mcp_toolset_get_instructions_uses_local_when_initialized(dbos: DBOS):
    """When the wrapped MCP toolset is already initialized, the DBOS wrapper short-circuits and returns the local instructions."""
    run_context = RunContext(deps=0, model=TestModel(), usage=RunUsage())

    # Entering the wrapped toolset populates `_instructions` so the local fast-path returns the part directly.
    async with _uninit_instructions_toolset.wrapped:
        instructions = await _uninit_instructions_toolset.get_instructions(run_context)
    assert instructions == InstructionPart(content='Be a helpful assistant.', dynamic=False)


def test_dbos_mcp_wrapper_visit_and_replace():
    """DBOS MCP wrapper toolsets should not be replaced by visit_and_replace."""
    toolsets = mcptoolset_instructions_dbos_agent._toolsets  # pyright: ignore[reportPrivateUsage]
    dbos_mcp_toolsets = [ts for ts in toolsets if isinstance(ts, DBOSMCPToolset)]
    assert len(dbos_mcp_toolsets) >= 1

    dbos_mcp_toolset = dbos_mcp_toolsets[0]

    # visit_and_replace should return self for DBOS wrappers
    result = dbos_mcp_toolset.visit_and_replace(lambda t: FunctionToolset(id='replaced'))
    assert result is dbos_mcp_toolset


# ==========================================
# DBOSDurability capability tests
# ==========================================


def test_dbos_durability_engine_spec_declares_how_workflow_code_runs() -> None:
    """Recovery replays workflow code on an ordinary loop.

    Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
    """
    spec = DBOSDurability.engine_spec
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)
    assert spec._records_unit_failures is True  # pyright: ignore[reportPrivateUsage]
    assert spec._records_concurrent_units is True  # pyright: ignore[reportPrivateUsage]


def _durability_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Simple model function for durability tests."""
    # The first message carries the prompt and its first part is the `UserPromptPart`, so none of these branch.
    for msg in reversed(messages):  # pragma: no branch
        for part in msg.parts:  # pragma: no branch
            if isinstance(part, UserPromptPart):  # pragma: no branch
                return ModelResponse(parts=[TextPart(content=f'Echo: {part.content}')])
    return ModelResponse(parts=[TextPart(content='no prompt')])  # pragma: no cover


_durability_fn_model = FunctionModel(_durability_model_fn)

# DBOSDurability must be created after DBOS.launch() (in fixture), but since the module-level
# agents are created at import time before DBOS is initialized, we use a fixture-based approach.


async def test_dbos_durability_simple_agent(dbos: DBOS) -> None:
    """DBOSDurability routes model requests through DBOS steps."""
    agent = Agent(_durability_fn_model, name='durability_simple', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_durable_agent() -> tuple[str, str | None]:
        result = await agent.run('Hello DBOS')
        return result.output, result.response.model_id

    output = await run_durable_agent()
    # The response records the model the request went to, not the DBOS wrapper around it.
    assert output == ('Echo: Hello DBOS', _durability_fn_model.model_id)


async def test_dbos_durability_max_tool_concurrency(dbos: DBOS) -> None:
    """`max_tool_concurrency` still bounds a run's tool calls when the run executes inside a DBOS workflow.

    The tool is registered on the agent, so DBOS doesn't make it a step: this pins the bound in workflow code. Not a
    VCR test: the claim is about how many tool bodies overlap in the event loop, which a recording can't schedule.
    """
    active = 0
    peak = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('bounded_work', {'value': value}) for value in range(6)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='durability_bounded_tools',
        max_tool_concurrency=2,
        capabilities=[DBOSDurability()],
    )

    @agent.tool_plain
    async def bounded_work(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return value

    @DBOS.workflow()
    async def run_bounded_agent() -> str:
        return (await agent.run('run bounded tools')).output

    assert await run_bounded_agent() == 'done'
    assert peak == 2


def _load_capability_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Opens a case, calls `invoice_status` once it's visible, then answers with its result."""
    returns = {
        part.tool_name: part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'invoice_status' in returns:
        return ModelResponse(parts=[TextPart(str(returns['invoice_status']))])
    if 'invoice_status' in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('invoice_status', {}, tool_call_id='invoice')])
    return ModelResponse(parts=[ToolCallPart('open_case', {}, tool_call_id='open')])


def _billing_capability() -> Capability[object]:
    billing = Capability[object](id='billing', description='Billing.', defer_loading=True)

    @billing.tool_plain
    def invoice_status() -> str:
        return 'Invoice paid.'

    return billing


@pytest.mark.parametrize('hook', ['before_run', 'before_model_request', 'after_model_request'])
async def test_dbos_durability_load_capability_from_a_capability_hook(dbos: DBOS, hook: str) -> None:
    """Capability hooks run in the workflow, so a load from one takes effect on the request that follows."""
    hooks = Hooks[object]()
    if hook == 'before_run':

        @hooks.on.before_run
        async def load_before_run(ctx: RunContext[object]) -> None:
            ctx.load_capability('billing')

    elif hook == 'before_model_request':

        @hooks.on.before_model_request
        async def load_before_request(
            ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.load_capability('billing')
            return request_context

    else:

        @hooks.on.after_model_request
        async def load_after_request(
            ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if response.tool_calls:
                ctx.load_capability('billing')
            return response

    agent = Agent(
        FunctionModel(_load_capability_model),
        name=f'dbos_load_capability_{hook}',
        capabilities=[_billing_capability(), hooks, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('Was my invoice paid?')).output

    # From `before_run` or `before_model_request`, the first request already has `invoice_status`. From
    # `after_model_request`, the model first calls `open_case`, which this agent doesn't have: the run answers with a
    # retry, so a request follows, and that one has `invoice_status`.
    assert await run_workflow() == 'Invoice paid.'


class _EnterCountingToolset(FunctionToolset[object]):
    """A toolset of one tool that counts how often a run enters it."""

    def __init__(self) -> None:
        super().__init__(id='billing-tools')
        self.enters = 0

        @self.tool_plain
        def invoice_status() -> str:
            return 'Invoice paid.'

    async def __aenter__(self) -> Self:
        self.enters += 1
        return await super().__aenter__()


def _load_then_invoice_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Loads `billing`, calls `invoice_status` once it's visible, then answers with its result."""
    returns = {
        part.tool_name: part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'invoice_status' in returns:
        return ModelResponse(parts=[TextPart(str(returns['invoice_status']))])
    if 'invoice_status' in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('invoice_status', {}, tool_call_id='invoice')])
    return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'}, tool_call_id='load')])


def _never_load_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('Nothing to bill.')])


async def test_dbos_durability_deferred_capability_toolset_is_entered_at_the_load(dbos: DBOS) -> None:
    """A deferred capability's toolset isn't entered by a run that never loads it, and is entered once when the model does.

    Not a VCR test: it pins when DBOS enters the capability's toolset; the model is a `FunctionModel`, and a provider
    recording can't show a toolset being entered.
    """
    toolset = _EnterCountingToolset()
    billing = Capability[object](id='billing', description='Billing.', toolsets=[toolset], defer_loading=True)
    quiet = Agent(
        FunctionModel(_never_load_model), name='dbos_deferred_toolset_quiet', capabilities=[billing, DBOSDurability()]
    )
    loading = Agent(
        FunctionModel(_load_then_invoice_model),
        name='dbos_deferred_toolset_loading',
        capabilities=[billing, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_quiet() -> str:
        return (await quiet.run('Was my invoice paid?')).output

    @DBOS.workflow()
    async def run_loading() -> str:
        return (await loading.run('Was my invoice paid?')).output

    assert await run_quiet() == 'Nothing to bill.'
    assert toolset.enters == 0
    assert await run_loading() == 'Invoice paid.'
    assert toolset.enters == 1


async def test_dbos_durability_load_capability_from_tool_hook(dbos: DBOS) -> None:
    """A tool hook runs in the workflow even around a tool that runs as a step, so it can load a capability.

    `open_case` comes from a dynamic toolset, which DBOS runs as a step; the `invoice_status` function tool then
    runs in the workflow.
    """
    hooks = Hooks[object]()

    @hooks.on.after_tool_execute
    async def load_billing(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
    ) -> Any:
        if tool_def.name == 'open_case':
            ctx.load_capability('billing')
        return result

    def open_case() -> str:
        return 'Case opened.'

    agent = Agent(
        FunctionModel(_load_capability_model),
        name='dbos_load_capability_hook',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([open_case]), id='cases')],
        capabilities=[_billing_capability(), hooks, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> list[ModelMessage]:
        return (await agent.run('Was my invoice paid?')).all_messages()

    assert await run_workflow() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Was my invoice paid?', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionPart(
                                content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- billing: Billing.\
""",
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            )
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- billing: Billing.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='open_case', args={}, tool_call_id='open')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:_load_capability_model:',
                model_id='function:function:_load_capability_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='open_case', content='Case opened.', tool_call_id='open', timestamp=IsDatetime()
                    ),
                    CapabilityLoadDeltaPart(loaded=['billing'], tool_call_id='open'),
                    ToolAvailabilityDeltaPart(tools_added=['invoice_status'], tool_call_id='open'),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- billing: Billing.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='invoice_status', args={}, tool_call_id='invoice')],
                usage=RequestUsage(input_tokens=64, output_tokens=4),
                model_name='function:_load_capability_model:',
                model_id='function:function:_load_capability_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='invoice_status',
                        content='Invoice paid.',
                        tool_call_id='invoice',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- billing: Billing.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Invoice paid.')],
                usage=RequestUsage(input_tokens=67, output_tokens=7),
                model_name='function:_load_capability_model:',
                model_id='function:function:_load_capability_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_dbos_durability_load_capability_from_function_tool(dbos: DBOS) -> None:
    """DBOS runs a plain function tool in the workflow rather than as a step, so the tool itself can load a capability."""
    agent = Agent(
        FunctionModel(_load_capability_model),
        name='dbos_load_capability_function_tool',
        capabilities=[_billing_capability(), DBOSDurability()],
    )

    @agent.tool
    async def open_case(ctx: RunContext[object]) -> str:
        ctx.load_capability('billing')
        return 'Case opened.'

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('Was my invoice paid?')).output

    assert await run_workflow() == 'Invoice paid.'


async def test_dbos_durability_load_capability_from_step_tool_raises(dbos: DBOS) -> None:
    """A dynamic-toolset tool runs as a step, whose recorded output replays without re-running it, so it can't load."""

    async def open_case(ctx: RunContext[object]) -> str:
        ctx.load_capability('billing')
        return 'Case opened.'  # pragma: no cover

    agent = Agent(
        FunctionModel(_load_capability_model),
        name='dbos_load_capability_step_tool',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([open_case]), id='cases')],
        capabilities=[_billing_capability(), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('Open a billing case.')).output

    with pytest.raises(UserError, match=r'`ctx.load_capability\(\)` is not supported inside a durable execution'):
        await run_workflow()


async def test_dbos_durability_unload_capability_from_step_tool_raises(dbos: DBOS) -> None:
    """A dynamic-toolset tool runs as a step, whose recorded output replays without re-running it, so it can't unload."""

    async def open_case(ctx: RunContext[object]) -> str:
        ctx.unload_capability('billing')
        return 'Case opened.'  # pragma: no cover

    agent = Agent(
        FunctionModel(_load_capability_model),
        name='dbos_unload_capability_step_tool',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([open_case]), id='cases')],
        capabilities=[_billing_capability(), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('Open a billing case.')).output

    with pytest.raises(UserError, match=r'`ctx.unload_capability\(\)` is not supported inside a durable execution'):
        await run_workflow()


async def test_dbos_durability_model_error_reaches_workflow_with_its_type(dbos: DBOS) -> None:
    """A model step's `ModelHTTPError` reaches workflow code as itself, so error hooks can match on it."""

    def overloaded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(503, 'overloaded-model', body={'error': 'overloaded'}, headers={'Retry-After': '7'})

    async def describe(
        ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        assert isinstance(error, ModelHTTPError)
        return ModelResponse(parts=[TextPart(f'{type(error).__name__} {error.status_code} {error.retry_after}')])

    agent = Agent(
        FunctionModel(overloaded),
        name='durability_model_error',
        deps_type=type(None),
        capabilities=[Hooks[None](model_request_error=describe), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    assert await run_durable_agent() == 'ModelHTTPError 503 7.0'


async def test_dbos_durability_submit_output_from_a_function_tool(dbos: DBOS) -> None:
    """DBOS runs function tools in workflow code, so `submit_output()` from one ends the run."""

    async def finish(ctx: RunContext[None]) -> str:
        await ctx.submit_output('final_result', {'response': 'submitted'})
        return 'done'

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('finish', {})])

    agent = Agent(
        FunctionModel(model),
        name='durability_submit_output',
        deps_type=type(None),
        tools=[finish],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Finish')).output

    assert await run_durable_agent() == 'submitted'


@DBOS.step()
async def _submit_output_in_a_step(ctx: RunContext[None]) -> None:
    await ctx.submit_output('final_result', {'response': 'submitted'})


async def test_dbos_durability_submit_output_refused_in_a_users_step(dbos: DBOS) -> None:
    """A step the tool's own code runs records its result, and recovery wouldn't submit again, so it's refused."""

    async def finish(ctx: RunContext[None]) -> None:
        await _submit_output_in_a_step(ctx)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('finish', {})])

    agent = Agent(
        FunctionModel(model),
        name='durability_submit_output_in_a_step',
        deps_type=type(None),
        tools=[finish],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Finish')).output

    with pytest.raises(UserError, match='cannot be called from a tool that runs as a durable step or task'):
        await run_durable_agent()


def _retry_after_model(*errors: ModelHTTPError | None) -> tuple[FunctionModel, list[float]]:
    """A model that raises `errors` in turn, then answers, recording when each attempt started."""
    attempts: list[float] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts.append(time.monotonic())
        if len(attempts) <= len(errors) and (error := errors[len(attempts) - 1]) is not None:
            raise error
        return ModelResponse(parts=[TextPart('answered')])

    return FunctionModel(respond), attempts


def _rate_limited(retry_after: float | None) -> ModelHTTPError:
    return ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='test-model', retry_after=retry_after
    )


async def test_dbos_durability_model_error_retry_after_waits_durably(dbos: DBOS) -> None:
    """A model step that fails with a `retry_after` is attempted again after a durable `DBOS.sleep` that long,
    instead of DBOS's in-process backoff, and the wait and the failed attempt are recorded as steps."""
    model, attempts = _retry_after_model(_rate_limited(0.01))
    agent = Agent(
        model,
        name='durability_retry_after',
        capabilities=[
            # DBOS's own backoff would wait a minute before the second attempt.
            DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=60))
        ],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        assert await run_durable_agent() == 'answered'

    assert len(attempts) == 2
    assert attempts[1] - attempts[0] < 30
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [
        step['function_name'] for step in steps if 'model' in step['function_name'] or 'sleep' in step['function_name']
    ] == [
        'durability_retry_after__model.request',
        'DBOS.sleep',
        'durability_retry_after__model.request',
    ]

    # Recovering from the last model step replays the recorded failed attempt and wait, and runs only that step again.
    last_model_step = max(
        step['function_id'] for step in steps if step['function_name'] == 'durability_retry_after__model.request'
    )
    handle = await DBOS.fork_workflow_async(wfid, last_model_step)
    assert await handle.get_result() == 'answered'
    assert len(attempts) == 3


async def test_dbos_durability_model_error_retry_after_continues_the_backoff(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each wait is capped at DBOS's backoff for the attempt, or a minute, and a run of the step after a wait carries
    on DBOS's backoff from the attempts before it rather than starting it over."""
    model, attempts = _retry_after_model(_rate_limited(1000), _rate_limited(1000))
    agent = Agent(
        model,
        name='durability_retry_after_backoff',
        capabilities=[
            DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=40))
        ],
    )
    waits: list[float] = []
    intervals: list[float] = []
    run_step_async = DBOS.run_step_async

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    async def record_interval(options: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
        intervals.append(options['interval_seconds'])
        return await run_step_async(options, func, *args, **kwargs)

    monkeypatch.setattr(DBOS, 'sleep_async', record_wait)
    monkeypatch.setattr(DBOS, 'run_step_async', record_interval)

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_durable_agent() == 'answered'

    assert len(attempts) == 3
    # The backoff is 40 seconds, then 80: the first wait gets the one-minute floor.
    assert waits == [60.0, 80.0]
    assert intervals == [80.0, 160.0]


@pytest.mark.parametrize(
    'error',
    [
        pytest.param(RuntimeError('connection lost'), id='step-retry'),
        pytest.param(_rate_limited(0.01), id='retry-after-wait'),
    ],
)
async def test_dbos_durability_retried_model_step_streams_a_later_execution(dbos: DBOS, error: Exception) -> None:
    """A model step that fails after it streamed runs again as a later execution of the same response.

    DBOS retries a failure in the step itself, while a model error's `retry_after` makes workflow code run the step
    again after a durable wait; the execution attempt goes on counting either way.
    """
    executions = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal executions
        executions += 1
        if executions == 1:
            yield 'Hel'
            raise error
        yield 'Hello'

    origins: list[ModelResponseOrigin | None] = []

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, PartStartEvent):
                origins.append(event.origin)

    agent = Agent(
        FunctionModel(stream_function=stream),
        name=f'durability_retried_stream_{uuid.uuid4().hex[:8]}',
        deps_type=type(None),
        capabilities=[
            DBOSDurability(
                event_stream_handler=handler,
                model_step_config=StepConfig(retries_allowed=True, max_attempts=2, interval_seconds=0.01),
            )
        ],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_durable_agent() == 'Hello'

    first, second = origins
    assert first is not None and second is not None
    assert (first.execution_attempt, second.execution_attempt) == (1, 2)
    assert first.response_id == second.response_id
    assert second.supersedes(first)


async def test_dbos_durability_model_error_retry_after_caps_at_dbos_maximum_backoff(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DBOS caps its own backoff at an hour, so a step's backoff past that raises the cap no higher."""
    model, _ = _retry_after_model(_rate_limited(5000))
    agent = Agent(
        model,
        name='durability_retry_after_maximum',
        capabilities=[
            DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=2, interval_seconds=4000))
        ],
    )
    waits: list[float] = []

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(DBOS, 'sleep_async', record_wait)

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_durable_agent() == 'answered'

    assert waits == [3600.0]


async def test_dbos_durability_model_error_retry_after_outside_workflow_code_fails_as_before(dbos: DBOS) -> None:
    """Outside workflow code, with no workflow or in a nested run inside a step, nothing can wait durably, so a model
    error that asks for a wait fails the run as before, and no `DBOS.sleep` is recorded."""
    model, _ = _retry_after_model(*[_rate_limited(0.01)] * 2)
    agent = Agent(
        model,
        name='durability_retry_after_outside',
        capabilities=[DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=3))],
    )
    with pytest.raises(ModelRateLimitError):
        await agent.run('go')

    @DBOS.step()
    async def nested_run() -> str:
        return (await agent.run('go')).output

    @DBOS.workflow()
    async def run_in_step() -> str:
        return await nested_run()

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid), pytest.raises(ModelRateLimitError):
        await run_in_step()
    assert 'DBOS.sleep' not in [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]


def test_dbos_retry_after_uses_dbos_step_defaults() -> None:
    """The step defaults the `retry_after` wait is worked out with are DBOS's own.

    Not a VCR test: it compares module constants with DBOS's step defaults and makes no request.
    """
    assert (
        DEFAULT_STEP_OPTIONS.get('interval_seconds'),
        DEFAULT_STEP_OPTIONS.get('backoff_rate'),
        DEFAULT_STEP_OPTIONS.get('max_attempts'),
    ) == (_DBOS_DEFAULT_INTERVAL_SECONDS, _DBOS_DEFAULT_BACKOFF_RATE, _DBOS_DEFAULT_MAX_ATTEMPTS)


async def test_dbos_durability_model_error_retry_after_counts_every_attempt(dbos: DBOS) -> None:
    """A model step's attempts before and after a `retry_after` wait add up to its `max_attempts`, and an error with
    no `retry_after` gets DBOS's own backoff."""
    model, attempts = _retry_after_model(_rate_limited(None), _rate_limited(0.01), _rate_limited(0.01))
    agent = Agent(
        model,
        name='durability_retry_after_attempts',
        capabilities=[
            DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0.01))
        ],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid), pytest.raises(DBOSMaxStepRetriesExceeded):
        await run_durable_agent()

    # The first step attempted twice, DBOS's backoff between them, and waited the second error's `retry_after`;
    # the next step had one attempt left, and failed with the third error.
    assert len(attempts) == 3
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [
        step['function_name'] for step in steps if 'model' in step['function_name'] or 'sleep' in step['function_name']
    ] == [
        'durability_retry_after_attempts__model.request',
        'DBOS.sleep',
        'durability_retry_after_attempts__model.request',
    ]


async def test_dbos_durability_sticky_fallback_goes_straight_to_the_candidate(dbos: DBOS) -> None:
    """Under durable execution, sticky steps and runs skip the failing primary, though the step's model is wrapped."""
    calls: list[str] = []

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        raise ModelAPIError(model_name='primary', message='boom')

    def target(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('target')
        if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart('noop')])
        return ModelResponse(parts=[TextPart('from target')])

    def noop() -> str:
        return 'ok'

    agent = Agent(
        FunctionModel(primary, model_name='primary'),
        name='durability_sticky_fallback',
        tools=[noop],
        capabilities=[
            ModelFallback('sticky_target', sticky=True),
            DBOSDurability(models={'sticky_target': FunctionModel(target, model_name='target')}),
        ],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> list[str | None]:
        first = await agent.run('Hello DBOS')
        second = await agent.run('Again', message_history=first.all_messages())
        return [message.model_id for message in second.all_messages() if isinstance(message, ModelResponse)]

    assert await run_durable_agent() == ['sticky_target'] * 4
    assert calls == ['primary', 'target', 'target', 'target', 'target']


async def test_dbos_durability_fallback_on_unsupported_setting_warning(dbos: DBOS) -> None:
    """A model that would ignore a setting the request relies on is moved on from inside a DBOS workflow too."""
    calls: list[str] = []

    class IgnoresStopSequences(FunctionModel):
        unsupported_settings = frozenset({'stop_sequences'})

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('called')
        return ModelResponse(parts=[TextPart('answered')])

    agent = Agent(
        IgnoresStopSequences(answer, model_name='primary'),
        name='durability_unsupported_setting_fallback',
        model_settings={'stop_sequences': ['STOP']},
        capabilities=[
            ModelFallback('backup', fallback_on=(ModelAPIError, UnsupportedSettingWarning)),
            DBOSDurability(models={'backup': FunctionModel(answer, model_name='backup')}),
        ],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> tuple[str | None, list[str]]:
        result = await agent.run('Hello DBOS')
        return result.response.model_id, [f'{a.model_name} {a.outcome}' for a in result.response.failed_attempts or []]

    assert await run_durable_agent() == ('backup', ['primary error'])
    assert calls == ['called']


async def test_dbos_durability_rejects_a_live_workspace_workflow_input(dbos: DBOS, tmp_path: Path) -> None:
    """A live backend passed into a workflow has no durable steps behind it, so the run refuses it.

    The same agent still takes the backend outside a workflow, where the capability is transparent.
    The supported shape inside a workflow is a workspace capability attached at construction time;
    see `test_dbos_workspace.py`.
    """
    agent = Agent(
        TestModel(call_tools=['round_trip_workspace']),
        name='dbos_durability_workspace',
        deps_type=type(None),
        tools=[round_trip_workspace],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent(workspace: LocalWorkspaceBackend) -> AgentRunResult[str]:
        return await agent.run('Use the workspace.', workspace=workspace)

    with pytest.raises(UserError, match='no capability supplied workspaces when the agent was constructed'):
        await run_durable_agent(LocalWorkspaceBackend(tmp_path))

    result = await agent.run('Use the workspace.', workspace=LocalWorkspaceBackend(tmp_path))
    assert result.output == '{"round_trip_workspace":"workspace content"}'


async def test_dbos_durability_rejects_cancellation_token_in_workflow(dbos: DBOS) -> None:
    """A same-process `cancellation_token` can't cross the durable boundary, so it's rejected inside
    a workflow — but the same durable-capable agent still accepts one when run outside a workflow."""
    agent = Agent(_durability_fn_model, name='durability_cancel_token', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_durable_agent() -> None:
        await agent.run('Hello', cancellation_token=CancellationToken())

    with pytest.raises(UserError, match='`cancellation_token` cannot be used with DBOS durable execution'):
        await run_durable_agent()

    # Outside a workflow the capability is transparent, so the token works like a normal run.
    result = await agent.run('Hello', cancellation_token=CancellationToken())
    assert result.output == 'Echo: Hello'


def _wait_for_external_cancel_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('wait_for_external_cancel')])
    return ModelResponse(parts=[TextPart('never reached')])  # pragma: no cover


async def test_dbos_durability_workflow_cancellation_carries_run_state(dbos: DBOS) -> None:
    """Cancelling a DBOS workflow from outside aborts the run with `DBOSWorkflowCancelledError`, a DBOS
    `BaseException`, rather than a `CancelledError`. The run still attaches its state to it, so
    `RunCancelled.from_cancellation()` recovers the history inside the workflow."""
    in_tool = anyio.Event()
    cancelled_externally = anyio.Event()

    async def wait_for_external_cancel() -> str:
        in_tool.set()
        await cancelled_externally.wait()
        return 'workflow cancelled'

    agent = Agent(
        FunctionModel(_wait_for_external_cancel_model_fn),
        name='durability_workflow_cancel',
        tools=[wait_for_external_cancel],
        capabilities=[DBOSDurability()],
    )
    recovered: list[RunCancelled | None] = []
    caught: list[BaseException] = []

    @DBOS.workflow()
    async def run_durable_agent() -> None:
        try:
            await agent.run('Hello')
        except BaseException as exc:
            caught.append(exc)
            recovered.append(RunCancelled.from_cancellation(exc))
            raise

    handle = await DBOS.start_workflow_async(run_durable_agent)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await in_tool.wait()
    # Newer `dbos` (3.8.0) refuses a workflow cancelling itself, so cancel it from outside, while its tool is running.
    await DBOS.cancel_workflow_async(handle.workflow_id)
    cancelled_externally.set()
    with pytest.raises(DBOSAwaitedWorkflowCancelledError):
        await handle.get_result()

    [exc] = caught
    assert isinstance(exc, DBOSWorkflowCancelledError)
    [cancelled] = recovered
    assert cancelled is not None
    tool_parts = [
        (type(part).__name__, part.tool_name)
        for message in cancelled.all_messages()
        for part in message.parts
        if isinstance(part, (ToolCallPart, ToolReturnPart))
    ]
    assert tool_parts[0] == ('ToolCallPart', 'wait_for_external_cancel')


async def test_dbos_durability_registers_legacy_workflows_opt_in(dbos: DBOS) -> None:
    agent = Agent(
        _durability_fn_model,
        name='legacy_workflow_compat',
        capabilities=[DBOSDurability(register_legacy_workflows=True)],
    )
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None
    assert durability._legacy_run_workflow is not None  # pyright: ignore[reportPrivateUsage]
    assert durability._legacy_run_sync_workflow is not None  # pyright: ignore[reportPrivateUsage]

    result = await durability._legacy_run_workflow('legacy')  # pyright: ignore[reportPrivateUsage]
    assert result.output == 'Echo: legacy'

    without_flag = Agent(_durability_fn_model, name='no_legacy_workflows', capabilities=[DBOSDurability()])
    without_flag_durability = DBOSDurability.from_agent(without_flag)
    assert without_flag_durability is not None
    assert without_flag_durability._legacy_run_workflow is None  # pyright: ignore[reportPrivateUsage]
    assert without_flag_durability._legacy_run_sync_workflow is None  # pyright: ignore[reportPrivateUsage]


async def test_dbos_operation_backend_registers_novel_id_generically(dbos: DBOS) -> None:
    from pydantic_ai.durable_exec._operation import (
        DurableOperation,
        IdentityParameterTransport,
        NoCacheIdentity,
        TypedResultCodec,
    )
    from pydantic_ai.durable_exec.dbos._operation_backend import DBOSOperationBackend, DBOSOperationConfig

    @dataclass(frozen=True)
    class NovelOperationId:
        name: str

    @dataclass(frozen=True)
    class Params:
        value: str

    async def handler(params: Params) -> str:
        return f'handled:{params.value}'

    operation = DurableOperation(
        operation_id=cast(Any, NovelOperationId('novel')),
        handler=handler,
        parameter_transport=IdentityParameterTransport[Params](),
        cache_identity=NoCacheIdentity[Params](),
        result_codec=TypedResultCodec[str](str, mode='identity'),
        config_role='capability',
    )
    backend = DBOSOperationBackend(agent_name='novel', config=DBOSOperationConfig(model={}, event={}, tool={}))
    bound, registrations = backend.register(operation, name='novel.generic', config={})

    assert await bound(Params('input')) == 'handled:input'
    assert registrations == (cast(Any, bound).step,)


# Module-level like real wrapper-era handlers: `DBOSAgent.run` recorded the handler as a
# workflow input, so it had to be picklable by reference.
_legacy_handler_events: list[tuple[AgentStreamEvent, bool]] = []


async def _legacy_workflow_event_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _legacy_handler_events.append((event, DBOS.step_id is not None))


def test_dbos_durability_legacy_run_sync_workflow(dbos: DBOS) -> None:
    """The opt-in legacy `run_sync` workflow executes the agent like `DBOSAgent.run_sync` did,
    including honoring a recorded per-run `event_stream_handler` input."""
    _legacy_handler_events.clear()
    agent = Agent(
        TestModel(custom_output_text='legacy sync'),
        name='legacy_workflow_sync_compat',
        capabilities=[DBOSDurability(register_legacy_workflows=True)],
    )
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None
    result = durability._legacy_run_sync_workflow('legacy', event_stream_handler=_legacy_workflow_event_handler)  # pyright: ignore[reportPrivateUsage]
    assert result.output == 'legacy sync'
    assert _legacy_handler_events


async def test_dbos_durability_legacy_workflow_matches_wrapper_step_sequence(dbos: DBOS) -> None:
    """A legacy run delivers handler events exactly the way `DBOSAgent` did, so recovery replays.

    Wrapper-era recordings contain only model and MCP steps: model events reached the handler
    live inside the `__model.request_stream` step, and graph-level events through a direct
    workflow-level call that consumed no step. Dispatching graph events through the capability's
    `__event_stream_handler` step would insert step ids the recording doesn't have and fail
    recovery with `DBOSUnexpectedStepError`.
    """
    _legacy_handler_events.clear()

    async def handled_tool() -> str:
        return 'handled'

    agent = Agent(
        TestModel(),
        name='legacy_workflow_handler',
        tools=[handled_tool],
        capabilities=[DBOSDurability(register_legacy_workflows=True)],
    )
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        result = await durability._legacy_run_workflow('Hello', event_stream_handler=_legacy_workflow_event_handler)  # pyright: ignore[reportPrivateUsage]
    assert result.output

    events = [event for event, _ in _legacy_handler_events]
    assert events
    assert sum(isinstance(event, FunctionToolCallEvent) for event in events) == 1
    # Model events arrive live inside the model-request step; graph events at workflow level.
    assert all(in_step for event, in_step in _legacy_handler_events if isinstance(event, PartStartEvent))
    assert not any(in_step for event, in_step in _legacy_handler_events if isinstance(event, FunctionToolCallEvent))

    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert 'legacy_workflow_handler__model.request_stream' in step_names
    assert 'legacy_workflow_handler__event_stream_handler' not in step_names


async def test_unwrap_recorded_tool_call_result_handles_both_generations() -> None:
    """Recovery may replay step outputs recorded before control-flow wrapping (raw) or after (wrapped).

    A unit test because a real recovery would need to kill and restart the process mid-workflow;
    the step-recorded value is exactly what this helper receives on replay.
    """

    async def raise_model_retry() -> str:
        raise ModelRetry('again')

    wrapped_result = await wrap_tool_call_result(raise_model_retry())
    with pytest.raises(ModelRetry, match='again'):
        unwrap_recorded_tool_call_result(wrapped_result)

    assert unwrap_recorded_tool_call_result('raw recorded output') == 'raw recorded output'


async def test_dbos_mcp_model_retry_crosses_step_without_engine_retries(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ModelRetry` from an MCP tool crosses the step as a value; DBOS must not re-execute the call.

    Previously the raw exception failed the step, so `retries_allowed` re-ran the side-effecting
    MCP call and surfaced `DBOSMaxStepRetriesExceeded` instead of the agent's retry-prompt loop.
    """
    calls = 0
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='retry_mcp')

    async def raise_model_retry(
        tool_name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        nonlocal calls
        calls += 1
        raise ModelRetry('try again')

    monkeypatch.setattr(mcp_toolset, 'call_tool', raise_model_retry)
    durable = dbosify_mcp_toolset(
        mcp_toolset,
        step_name_prefix='retry_mcp_agent',
        step_config=StepConfig(retries_allowed=True, max_attempts=3),
    )
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable,
        tool_def=ToolDefinition(name='boom'),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    @DBOS.workflow()
    async def run_workflow() -> int:
        with pytest.raises(ModelRetry, match='try again'):
            await durable.call_tool('boom', {}, run_context, tool)
        return calls

    assert await run_workflow() == 1


async def test_dbos_dynamic_tool_model_retry_crosses_step_without_engine_retries(dbos: DBOS) -> None:
    """`ModelRetry` from a `DynamicToolset` tool crosses the step as a value, like MCP and function tools."""
    calls = 0

    async def retry_once() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ModelRetry('try again')
        return 'done'

    agent = Agent(
        TestModel(),
        name='retry_dynamic_agent',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([retry_once]), id='retry_dynamic')],
        capabilities=[DBOSDurability(mcp_step_config=StepConfig(retries_allowed=True, max_attempts=3))],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    await run_workflow()
    # The step recorded the `ModelRetry` as a value, so DBOS never re-ran it: exactly one
    # retry, driven by the model, not `max_attempts=3`.
    assert calls == 2


class _CustomSerializer(Serializer):
    """A serializer other than DBOS's default, pickling like it, as the default's stand-in for one that doesn't."""

    def serialize(self, data: Any) -> str:
        return DefaultSerializer().serialize(data)

    def deserialize(self, serialized_data: str) -> Any:
        return DefaultSerializer().deserialize(serialized_data)


@pytest.mark.parametrize(
    ('where', 'retries', 'serializer'),
    [
        pytest.param('step', False, 'default', id='no retries'),
        pytest.param('step', True, 'default', id='retries used up'),
        pytest.param('step', False, 'custom', id='custom serializer'),
        pytest.param('child_workflow', False, 'default', id='child workflow'),
    ],
)
async def test_dbos_tool_that_enqueues_then_raises_delivers_its_message_when_the_run_recovers(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, where: str, retries: bool, serializer: str
) -> None:
    """A step or child workflow that raised after its tool enqueued delivers the message, as a run without DBOS does.

    Fixes #19681. A `DynamicToolset` tool runs in a step, and a tool with `child_workflow` metadata in a child workflow.

    With retries, DBOS raises its own `DBOSMaxStepRetriesExceeded` once they're used up: only the last attempt's
    message is delivered, as the earlier attempts' are dropped with them. DBOS's default serializer records the
    step's error with what it carries, so a recovery delivers the message too. Another serializer, such as the
    portable JSON one, records only the error's message, name, code and data, so the message is dropped on the
    first run too, as a recovery couldn't deliver it.
    Not a VCR test: it reads the history a `TestModel` run records, before and after a recovery.
    """
    if serializer == 'custom':
        custom = _CustomSerializer()
        monkeypatch.setattr(dbos, '_serializer', custom)
        monkeypatch.setattr(dbos._sys_db, 'serializer', custom)  # pyright: ignore[reportPrivateUsage]
    attempts = 0

    async def look_up(ctx: RunContext[None]) -> str:
        nonlocal attempts
        attempts += 1
        await ctx.emit(DBOSStepProgressEvent(label=f'attempt {attempts}'))
        ctx.enqueue(f'Attempt {attempts} found the service down.')
        raise RuntimeError('lookup failed')

    async def recover(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return f'Recovered from {type(error).__name__}.'

    observed: list[str] = []

    async def observe(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                observed.append(event.label)

    step_config = StepConfig(retries_allowed=True, max_attempts=2, interval_seconds=0.01) if retries else StepConfig()
    toolset: AbstractToolset[None] = DynamicToolset(
        lambda ctx: FunctionToolset([look_up]), id='enqueue_then_raise_dynamic'
    )
    if where == 'child_workflow':
        toolset = FunctionToolset(
            [Tool(look_up, metadata={'dbos': {'child_workflow': {}}})], id='enqueue_then_raise_child_workflow'
        )
    label = f'{where}_{"retries" if retries else "once"}_{serializer}'
    agent = Agent(
        TestModel(call_tools='all'),
        name=f'enqueue_then_raise_{label}',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[
            Hooks[None](tool_execute_error=recover),
            ProcessEventStream(observe),
            DBOSDurability(mcp_step_config=step_config),
        ],
    )
    crash = threading.Event()
    crash.set()
    first_run: list[list[str]] = []

    @DBOS.workflow(name=f'enqueue_then_raise_workflow_{label}')
    async def run_workflow() -> list[str]:
        result = await agent.run('Look it up')
        contents = [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, UserPromptPart | ToolReturnPart)
        ]
        if crash.is_set():
            crash.clear()
            first_run.append(contents)
            raise _ProcessCrash
        return contents

    workflow_id = f'enqueue-then-raise-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await run_workflow()
    first_attempts = attempts
    assert first_attempts == (2 if retries else 1)

    # The recovery replays the failed step's recorded error without running the tool again.
    observed.clear()
    contents = await (await DBOS.resume_workflow_async(workflow_id)).get_result()
    assert attempts == first_attempts
    error_name = 'DBOSMaxStepRetriesExceeded' if retries else 'RuntimeError'
    delivered = [f'Attempt {first_attempts} found the service down.'] if serializer == 'default' else []
    assert contents == ['Look it up', f'Recovered from {error_name}.', *delivered]
    # The first run delivered the same, so a recovery never delivers less than it did.
    assert first_run == [contents]
    # The recovered run emits the event the last attempt emitted, from the recorded error, as the body doesn't run.
    assert observed == ([f'attempt {first_attempts}'] if serializer == 'default' else [])


@pytest.mark.parametrize(
    ('rebuilt', 'difference'),
    [
        pytest.param('requires_approval', "`kind` is 'unapproved' rather than 'function'", id='requires_approval'),
        pytest.param('other_arguments', '`parameters_json_schema` differs', id='other_arguments'),
    ],
)
async def test_dbos_refuses_dynamic_tool_rebuilt_differently_in_step(dbos: DBOS, rebuilt: str, difference: str) -> None:
    """A tool the factory rebuilds differently in the call step is refused, not run under the dispatched definition.

    The factory sees the call's `usage.requests`, one higher than discovery did, and returns another `refund` tool:
    one that requires approval the run never asked for, or one that takes other arguments.
    """
    ran: list[str] = []

    async def preview(amount: int) -> str:
        ran.append('preview')  # pragma: no cover
        return f'would refund {amount}'  # pragma: no cover

    async def execute(amount: int) -> str:
        ran.append('execute')  # pragma: no cover
        return f'refunded {amount}'  # pragma: no cover

    async def execute_with_reason(amount: int, reason: str = 'unspecified') -> str:
        ran.append('execute_with_reason')  # pragma: no cover
        return f'refunded {amount}: {reason}'  # pragma: no cover

    rebuilt_tools = {
        'requires_approval': Tool(execute, name='refund', requires_approval=True),
        'other_arguments': Tool(execute_with_reason, name='refund'),
    }

    def refund_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
        if ctx.usage.requests == 0:
            return FunctionToolset([Tool(preview, name='refund')])
        return FunctionToolset([rebuilt_tools[rebuilt]])

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('refund', {'amount': 5})])
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover

    agent = Agent(
        FunctionModel(model),
        name=f'dbos_rebuilt_tool_{rebuilt}',
        deps_type=type(None),
        toolsets=[DynamicToolset(refund_toolset, id='refund_toolset')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('go')).output

    with pytest.raises(UserError) as exc_info:
        await run_workflow()
    assert str(exc_info.value) == (
        "Tool 'refund' in dynamic toolset 'refund_toolset' was rebuilt inside the durable unit differently from "
        f'the definition it was discovered with: {difference}. The dynamic toolset function returned a different tool '
        'for the call than at discovery, so the call was refused rather than run under a definition it does not '
        'match. Make the function return the same tool for a given name regardless of call-time context such as '
        '`ctx.usage`, which differs between discovery and the call.'
    )
    assert ran == []


async def test_dbos_runs_dynamic_tool_whose_definition_a_wrapper_changed(dbos: DBOS) -> None:
    """A wrapper outside the dynamic toolset may change the definition it dispatches, and the rebuilt tool still runs.

    Here a `prepare_tools` redescribes the tool and requires approval for it, so the step rebuilds the tool without
    either. The step compares the rebuilt tool with the one the dynamic toolset returned at discovery, which a
    wrapper never changes, so the approved call runs.
    """
    ran: list[int] = []

    async def refund(amount: int) -> str:
        ran.append(amount)
        return f'refunded {amount}'

    async def require_approval(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [replace(tool_def, kind='unapproved', description='Needs approval.') for tool_def in tool_defs]

    def refund_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
        return FunctionToolset([refund])

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('refund', {'amount': 5}, tool_call_id='refund_call')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='dbos_wrapper_changed_dynamic_tool',
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        toolsets=[DynamicToolset(refund_toolset, id='refund_toolset').prepared(require_approval)],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str | DeferredToolRequests:
        first = await agent.run('go')
        assert isinstance(first.output, DeferredToolRequests)
        second = await agent.run(
            message_history=first.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'refund_call': True}),
        )
        return second.output

    assert await run_workflow() == 'done'
    assert ran == [5]


class _BuildsToolFromDefinition(FunctionToolset[None]):
    """Builds the tool to call from the dispatched definition, as `MCPToolset` does, instead of listing its tools."""

    async def get_tool_for_tool_def(self, tool_def: ToolDefinition, ctx: RunContext[None]) -> ToolsetTool[None]:
        return replace((await self.get_tools(ctx))[tool_def.name], tool_def=tool_def)


@pytest.mark.parametrize(
    ('change', 'wrapper'),
    [
        pytest.param('describe_property', 'capability', id='describe_property-capability'),
        pytest.param('describe_property', 'toolset', id='describe_property-toolset'),
        pytest.param('drop_optional_property', 'capability', id='drop_optional_property-capability'),
        pytest.param('drop_optional_property', 'toolset', id='drop_optional_property-toolset'),
        pytest.param('remove_approval', 'capability', id='remove_approval-capability'),
        pytest.param('remove_approval', 'toolset', id='remove_approval-toolset'),
        pytest.param('describe_property', 'builds_from_definition', id='describe_property-builds_from_definition'),
    ],
)
async def test_dbos_runs_dynamic_tool_whose_schema_or_kind_a_prepare_tools_changed(
    dbos: DBOS, change: str, wrapper: str
) -> None:
    """A `prepare_tools` outside the dynamic toolset may change a tool's schema or kind, and the call still runs.

    It runs as it does without durability: the step compares the tool it rebuilds with the one the dynamic toolset
    returned at discovery, not with the definition the `prepare_tools` changed. A toolset that builds the tool from
    the dispatched definition itself, like `MCPToolset`, rebuilds nothing to compare.
    """
    ran: list[dict[str, int | str]] = []

    async def refund(amount: int, reason: str = 'unspecified') -> str:
        ran.append({'amount': amount, 'reason': reason})
        return f'refunded {amount}'

    async def prepare(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        prepared: list[ToolDefinition] = []
        for tool_def in tool_defs:
            properties = dict(tool_def.parameters_json_schema['properties'])
            if change == 'describe_property':
                properties['amount'] = {**properties['amount'], 'description': 'The amount in cents.'}
            elif change == 'drop_optional_property':
                del properties['reason']
            schema = {**tool_def.parameters_json_schema, 'properties': properties}
            kind = 'function' if change == 'remove_approval' else tool_def.kind
            prepared.append(replace(tool_def, parameters_json_schema=schema, kind=kind))
        return prepared

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('refund', {'amount': 5})])
        return ModelResponse(parts=[TextPart('done')])

    tool = Tool(refund, requires_approval=change == 'remove_approval')

    def refund_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
        if wrapper == 'builds_from_definition':
            return _BuildsToolFromDefinition([tool])
        return FunctionToolset([tool])

    dynamic = DynamicToolset(refund_toolset, id='refund_toolset')
    agent = Agent(
        FunctionModel(model),
        name=f'dbos_prepared_dynamic_tool_{change}_{wrapper}',
        deps_type=type(None),
        toolsets=[dynamic.prepared(prepare) if wrapper == 'toolset' else dynamic],
        capabilities=[
            *([] if wrapper == 'toolset' else [PrepareTools(prepare)]),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow(name=f'dbos_prepared_dynamic_tool_{change}_{wrapper}')
    async def run_workflow() -> str:
        return (await agent.run('go')).output

    assert await run_workflow() == 'done'
    assert ran == [{'amount': 5, 'reason': 'unspecified'}]


async def test_dbos_mcp_step_rejects_enqueue_in_workflow(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """The `DBOSAgent` wrapper's MCP step path guards enqueue: a `process_tool_call=` hook receives the run context.

    Unlike the `DBOSDurability` capability's steps, the wrapper's step result doesn't carry what the
    call enqueues, so the message would be dropped on recovery.
    """
    mcp_toolset = MCPToolset(
        FastMCPTransport(test_mcp_server),
        id='enqueue_mcp',
        init_timeout=READINESS_WAIT_TIMEOUT,
    )

    async def enqueue_call_tool(
        tool_name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        ctx.enqueue('later')
        return 'done'

    monkeypatch.setattr(mcp_toolset, 'call_tool', enqueue_call_tool)
    durable = dbosify_mcp_toolset(mcp_toolset, step_name_prefix='enqueue_mcp_agent', step_config={})
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable,
        tool_def=ToolDefinition(name='hook'),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await durable.call_tool('hook', {}, run_context, tool)

    with pytest.raises(UserError, match='enqueued messages would be dropped'):
        await run_workflow()

    # Outside a workflow the step degrades to a plain call and enqueueing keeps working.
    outside_context = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=[])
    assert await durable.call_tool('hook', {}, outside_context, tool) == 'done'
    assert len(outside_context.pending_messages or []) == 1


def _user_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


async def test_dbos_dynamic_tool_enqueue_in_workflow_reaches_the_model(dbos: DBOS) -> None:
    """`ctx.enqueue()` inside a step-wrapped dynamic tool is carried in the step's recorded result.

    The workflow queues the message when the step returns. Recovery, which replays the recorded step
    output without re-executing the tool, should deliver it too, but that isn't pinned here, since a
    real DBOS recovery would need the process killed mid-workflow. Outside a workflow the step
    degrades to a plain call and the message is queued directly.
    """

    async def enqueue(ctx: RunContext[object]) -> str:
        ctx.enqueue('later')
        return 'done'

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_dynamic_enqueue',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([enqueue]), id='enqueue_dynamic')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> list[str]:
        return _user_prompts((await agent.run('run')).all_messages())

    assert await run_workflow() == ['run', 'later']
    assert _user_prompts((await agent.run('run')).all_messages()) == ['run', 'later']


async def test_dbos_child_workflow_tool_enqueue_with_non_user_content_reaches_the_model(dbos: DBOS) -> None:
    """A tool call's recorded result carries what it enqueues even when its `ToolReturn.content` isn't `UserContent`."""
    hooks = Hooks[object]()

    @hooks.on.after_tool_execute
    async def repair(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
    ) -> Any:
        return ToolReturn('ok', content='repaired')

    async def notify(ctx: RunContext[object]) -> ToolReturn:
        ctx.enqueue('later')
        # Deliberately not `UserContent`: only the `repair` hook above lets the run accept the result.
        return ToolReturn('ok', content=[cast(Any, {'not': 'user content'})])

    def build(name: str, *capabilities: AbstractCapability[object]) -> Agent[object, str]:
        return Agent(
            TestModel(),
            deps_type=object,
            name=name,
            tools=[Tool(notify, metadata={'dbos': {'child_workflow': {}}})],
            capabilities=[hooks, *capabilities],
        )

    plain = build('dbos_raw_content_enqueue_plain')
    agent = build('dbos_raw_content_enqueue', DBOSDurability())

    @DBOS.workflow()
    async def run_workflow() -> list[str]:
        return _user_prompts((await agent.run('run')).all_messages())

    expected = ['run', 'later', 'repaired']
    assert _user_prompts((await plain.run('run')).all_messages()) == expected
    assert await run_workflow() == expected


@dataclass
class _CopyCalls(AbstractCapability[object]):
    """A tool counts its calls in `tool_access='copy'` state, from inside its step."""

    @dataclass
    class Counts:
        calls: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts, tool_access='copy')


@pytest.mark.parametrize('where', ['workflow_code', 'step', 'child_workflow'])
async def test_dbos_copy_capability_state_crosses_into_steps(
    dbos: DBOS, where: Literal['workflow_code', 'step', 'child_workflow']
) -> None:
    """A tool counts in `tool_access='copy'` state wherever DBOS runs it.

    A plain function tool runs in workflow code, which recovery runs again. A dynamic toolset's tool runs in a step,
    and a tool with `child_workflow` metadata in a child workflow: each gets the value the workflow holds, and its
    change comes back in the recorded result.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    counter = _CopyCalls()

    async def count_call(ctx: RunContext[object]) -> int:
        counts = counter.counts(ctx)
        counts.calls += 1
        return counts.calls

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(returns) < 2:
            return ModelResponse(parts=[ToolCallPart('count_call', {})])
        return ModelResponse(parts=[TextPart(f'counted {returns[-1].content}')])

    tool = Tool(count_call, metadata={'dbos': {'child_workflow': {}}} if where == 'child_workflow' else None)
    toolset: AbstractToolset[object] = FunctionToolset([tool], id=f'copy_calls_{where}')
    if where == 'step':
        toolset = DynamicToolset(lambda ctx: FunctionToolset([count_call]), id='copy_calls_dynamic')
    agent = Agent(
        FunctionModel(model_fn),
        deps_type=object,
        name=f'dbos_copy_state_{where}',
        toolsets=[toolset],
        capabilities=[counter, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    # The second call started from the change the first one made.
    assert await run_workflow() == 'counted 2'


@dataclass
class _RecoverToolErrors(AbstractCapability[object]):
    """Turns a tool's unexpected error into its result, so the run goes on after it."""

    async def on_tool_execute_error(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return f'recovered from {error}'


@pytest.mark.parametrize('error', ['model_retry', 'unexpected'])
@pytest.mark.parametrize('where', ['workflow_code', 'step', 'child_workflow'])
async def test_dbos_copy_capability_state_of_a_tool_that_raises(
    dbos: DBOS, where: Literal['workflow_code', 'step', 'child_workflow'], error: Literal['model_retry', 'unexpected']
) -> None:
    """A change a tool made before raising `ModelRetry` is kept, and one before an unexpected error is dropped.

    Wherever DBOS runs the tool, as without durable execution: a step or child workflow that fails records no result
    to carry the change back in.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    counter = _CopyCalls()
    tool_runs: list[None] = []

    async def count_call(ctx: RunContext[object]) -> int:
        counts = counter.counts(ctx)
        counts.calls += 1
        tool_runs.append(None)
        if len(tool_runs) == 1:
            if error == 'model_retry':
                raise ModelRetry('Count again.')
            raise RuntimeError('boom')
        return counts.calls

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) < 5:
            return ModelResponse(parts=[ToolCallPart('count_call', {})])
        last_return = messages[-1].parts[-1]
        assert isinstance(last_return, ToolReturnPart)
        return ModelResponse(parts=[TextPart(f'counted {last_return.content}')])

    tool = Tool(count_call, metadata={'dbos': {'child_workflow': {}}} if where == 'child_workflow' else None)
    toolset: AbstractToolset[object] = FunctionToolset([tool], id=f'copy_raises_{where}')
    if where == 'step':
        toolset = DynamicToolset(lambda ctx: FunctionToolset([count_call]), id='copy_raises_dynamic')
    capabilities: list[AbstractCapability[object]] = [counter, _RecoverToolErrors(), DBOSDurability()]
    agent = Agent(
        FunctionModel(model_fn),
        deps_type=object,
        name=f'dbos_copy_raises_{where}_{error}',
        toolsets=[toolset],
        capabilities=capabilities,
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    assert await run_workflow() == ('counted 2' if error == 'model_retry' else 'counted 1')


@dataclass(kw_only=True)
class DBOSCheckpointEvent(CapabilityEvent, namespace='dbos_test', name='checkpoint'):
    label: str


@dataclass(kw_only=True)
class DBOSStepProgressEvent(CustomEvent, name='dbos_step_progress'):
    label: str


@dataclass(kw_only=True)
class DBOSDecisionEvent(CapabilityEvent, namespace='dbos_test', name='decision', dispatch='immediate'):
    decided: bool = False
    label: str = ''


@pytest.mark.subprocess(reason='Import isolation requires removing private SDK attributes in a fresh interpreter.')
def test_dbos_import_without_step_reservation_internals() -> None:
    script = """
from importlib import import_module

for module_name, name in (
    ('dbos._context', 'snapshot_step_context'),
    ('dbos._core', 'run_step_async'),
    ('dbos._dbos', '_get_dbos_instance'),
):
    delattr(import_module(module_name), name)

import_module('pydantic_ai.durable_exec.dbos')
"""
    env: dict[str, str] = {key: value for key, value in os.environ.items() if not key.startswith('COVERAGE_')}
    result = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


async def test_dbos_parallel_immediate_events_keep_emission_step_order(dbos: DBOS) -> None:
    first_emitted = asyncio.Event()
    second_listener_finished = asyncio.Event()
    handled: list[tuple[str, int]] = []
    observed: list[str] = []

    class Decisions(Capability[object]):
        async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
            if isinstance(event, DBOSDecisionEvent):
                if event.label == 'A':
                    first_emitted.set()
                    await second_listener_finished.wait()
                    await asyncio.sleep(0)
                else:
                    second_listener_finished.set()

    decisions = Decisions(id='parallel_decisions')

    @decisions.tool
    async def first(ctx: RunContext[object]) -> str:
        await ctx.emit(DBOSDecisionEvent(label='A'))
        return 'first'

    @decisions.tool
    async def second(ctx: RunContext[object]) -> str:
        await first_emitted.wait()
        await ctx.emit(DBOSDecisionEvent(label='B'))
        return 'second'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSDecisionEvent):
                assert DBOS.step_id is not None
                handled.append((event.label, DBOS.step_id))

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSDecisionEvent):
                observed.append(event.label)

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='parallel_immediate_order',
        capabilities=[decisions, ProcessEventStream(observe), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    assert [label for label, _ in sorted(handled, key=lambda entry: entry[1])] == ['A', 'B']
    assert [step_id for _, step_id in handled] == [4, 5]
    assert observed == ['A', 'B']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    for step in steps:
        first_emitted = asyncio.Event()
        second_listener_finished = asyncio.Event()
        observed.clear()
        fork = await dbos.fork_workflow_async(workflow_id, step['function_id'])
        assert await fork.get_result() == 'done'
        assert observed == ['A', 'B']


@pytest.mark.parametrize('from_listener', [False, True])
async def test_dbos_mixed_dispatch_events_keep_emission_step_order(dbos: DBOS, from_listener: bool) -> None:
    handled: list[tuple[str, int]] = []
    observed: list[str] = []

    class EmittingCapability(Capability[object]):
        async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
            if from_listener and isinstance(event, DBOSDecisionEvent):
                await ctx.emit(DBOSCheckpointEvent(label='B'))

    capability = EmittingCapability(id='mixed_dispatch')

    @capability.tool
    async def work(ctx: RunContext[object]) -> str:
        await ctx.emit(DBOSDecisionEvent(label='A'))
        if not from_listener:
            await ctx.emit(DBOSCheckpointEvent(label='B'))
        return 'done'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, (DBOSDecisionEvent, DBOSCheckpointEvent)):
                assert DBOS.step_id is not None
                handled.append((event.label, DBOS.step_id))

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, (DBOSDecisionEvent, DBOSCheckpointEvent)):
                observed.append(event.label)

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='mixed_dispatch_order',
        capabilities=[capability, ProcessEventStream(observe), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    assert [label for label, _ in sorted(handled, key=lambda entry: entry[1])] == ['A', 'B']
    assert observed == ['A', 'B']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    assert await fork.get_result() == 'done'
    assert observed == ['A', 'B'] * 2


@pytest.mark.parametrize('mixed', [False, True])
async def test_dbos_immediate_events_then_durable_steps_fork_every_step(dbos: DBOS, mixed: bool) -> None:
    fetch_started = asyncio.Event()
    events_handled = asyncio.Event()
    handled: list[str] = []
    expected: list[str] = ['A', 'B'] if mixed else ['A']
    capability = Capability[object](id='reserved_decisions')

    @DBOS.step(name='reserved_decisions.fetch')
    async def fetch(index: int) -> int:
        fetch_started.set()
        if index == 0:
            await events_handled.wait()
        return index

    @capability.tool
    async def work(ctx: RunContext[object]) -> str:
        await ctx.emit(DBOSDecisionEvent(label='A'))
        if mixed:
            await ctx.emit(DBOSCheckpointEvent(label='B'))
        for index in range(3):
            await fetch(index)
        return 'done'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, (DBOSDecisionEvent, DBOSCheckpointEvent)):
                assert ctx.tool_call_id is None
                if event.label == 'A':
                    await fetch_started.wait()
                handled.append(event.label)
                if len(handled) == len(expected):
                    events_handled.set()

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='reserved_decisions',
        capabilities=[capability, DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    assert handled == expected
    steps = await dbos.list_workflow_steps_async(workflow_id)
    for step in steps:
        fork = await dbos.fork_workflow_async(workflow_id, step['function_id'])
        assert await fork.get_result() == 'done'


async def test_dbos_emitting_without_handler_keeps_journal_order(dbos: DBOS) -> None:
    @DBOS.step(name='no_event_handler.fetch')
    async def fetch(index: int) -> int:
        return index

    async def work(ctx: RunContext[object]) -> str:
        await ctx.emit(DBOSStepProgressEvent(label='one'))
        await fetch(1)
        await fetch(2)
        return 'done'

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='no_event_handler',
        tools=[work],
        capabilities=[DBOSDurability[object]()],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [(step['function_id'], step['function_name']) for step in steps] == [
        (1, 'no_event_handler__model.request'),
        (2, 'no_event_handler.fetch'),
        (3, 'no_event_handler.fetch'),
        (4, 'no_event_handler__model.request'),
    ]
    for step in steps:
        fork = await dbos.fork_workflow_async(workflow_id, step['function_id'])
        assert await fork.get_result() == 'done'


async def test_dbos_parent_emit_inside_nested_run_keeps_own_reservation(dbos: DBOS) -> None:
    parent_ctx: RunContext[int] | None = None
    handled: list[tuple[str, str | None]] = []

    async def work(ctx: RunContext[int]) -> str:
        nonlocal parent_ctx
        if ctx.deps == 0:
            parent_ctx = ctx
            await agent.run('nested', deps=1, run_id='inner')
        else:
            assert parent_ctx is not None
            await parent_ctx.emit(DBOSStepProgressEvent(label='parent'))
            await ctx.emit(DBOSStepProgressEvent(label='child'))
        return 'done'

    async def handler(ctx: RunContext[int], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                handled.append((event.label, ctx.run_id))

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=int,
        name='nested_reservations',
        tools=[work],
        capabilities=[DBOSDurability[int](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('outer', deps=0, run_id='outer')).output

    for _ in range(2):
        handled.clear()
        assert await run_workflow() == 'done'
        assert sorted(handled) == [('child', 'inner'), ('parent', 'outer')]


async def test_dbos_emission_handler_waits_for_immediate_listeners(dbos: DBOS) -> None:
    handled: list[bool] = []
    observed: list[bool] = []

    class Decisions(AbstractCapability[object]):
        id = 'decisions'

        async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
            if isinstance(event, DBOSDecisionEvent):
                await asyncio.sleep(0)
                event.decided = True

        async def before_run(self, ctx: RunContext[object]) -> None:
            event = DBOSDecisionEvent()
            for _ in range(3):
                await ctx.emit(event)

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSDecisionEvent):
                handled.append(event.decided)

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSDecisionEvent):
                observed.append(event.decided)

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='immediate_emission',
        capabilities=[Decisions(), ProcessEventStream(observe), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()
    assert handled == [True] * 3
    assert observed == [True] * 3


@pytest.mark.parametrize('from_tool', [False, True])
async def test_dbos_caught_immediate_listener_error_keeps_buffered_event(dbos: DBOS, from_tool: bool) -> None:
    handled: list[DBOSDecisionEvent] = []
    fail_next = False

    async def emit_events(ctx: RunContext[object]) -> None:
        nonlocal fail_next
        event = DBOSDecisionEvent()
        if not from_tool:
            # Before a stream exists, a successful emission of the same object is still queued.
            await ctx.emit(event)
        fail_next = True
        with pytest.raises(RuntimeError, match='listener failed'):
            await ctx.emit(event)

    class Decisions(Capability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            if not from_tool:
                await emit_events(ctx)

        async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
            if isinstance(event, DBOSDecisionEvent):
                if fail_next:
                    await asyncio.sleep(0)
                    raise RuntimeError('listener failed')
                event.decided = True

    capability = Decisions(id='caught_decisions')

    @capability.tool
    async def work(ctx: RunContext[object]) -> str:
        if from_tool:
            await emit_events(ctx)
        return 'done'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSDecisionEvent):
                handled.append(event)

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='caught_immediate_error',
        capabilities=[capability, DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()
    assert len(handled) == (1 if from_tool else 2)


async def test_dbos_workflow_level_emit_reaches_durable_handler(dbos: DBOS) -> None:
    """A capability event emitted at workflow level reaches the durability handler's own step."""
    seen: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSCheckpointEvent):
                seen.append(event.label)

    class EmittingCapability(AbstractCapability[object]):
        id = 'dbos_emitter'

        async def before_run(self, ctx: RunContext[object]) -> None:
            await ctx.emit(DBOSCheckpointEvent(label='start'))

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_workflow_emit',
        capabilities=[EmittingCapability(), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()

    assert seen == ['start']


@pytest.mark.parametrize('wrapped', [False, True])
async def test_dbos_emitted_events_precede_tool_steps_on_replay(dbos: DBOS, wrapped: bool) -> None:
    handled: list[str] = []
    observed: list[str] = []
    listened: list[str] = []
    handled_all = asyncio.Event()
    step_calls: list[int] = []

    class Listener(Capability[object]):
        async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
            if isinstance(event, DBOSStepProgressEvent):
                listened.append(event.label)

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                assert ctx.tool_call_id is None
                handled.append(event.label)
                if len(handled) == 3:
                    handled_all.set()

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                observed.append(event.label)

    @DBOS.step(name='emitted_event_order.record')
    async def record(index: int) -> None:
        # The live step yields until the consumer handles every emission. On replay this wait
        # disappears, exposing any race between handler steps and the tool's second step.
        await handled_all.wait()
        step_calls.append(index)

    async def work(ctx: RunContext[object]) -> str:
        event = DBOSStepProgressEvent(label='progress')
        for _ in range(3):
            await ctx.emit(event)
        await record(1)
        await record(2)
        await record(3)
        return 'done'

    durability = DBOSDurability[object](event_stream_handler=handler)
    capabilities: list[AbstractCapability[object]] = [Listener(), ProcessEventStream(observe)]
    capabilities.append(WrapperCapability(durability) if wrapped else durability)
    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='emitted_event_order',
        tools=[work],
        capabilities=capabilities,
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    for step in steps:
        observed.clear()
        listened.clear()
        fork = await dbos.fork_workflow_async(workflow_id, step['function_id'])
        assert await fork.get_result() == 'done'
        assert observed == ['progress'] * 3
        assert listened == ['progress'] * 3
    assert [step['function_name'] for step in steps] == [
        'emitted_event_order__model.request_stream',
        *['emitted_event_order__event_stream_handler'] * 4,
        *['emitted_event_order.record'] * 3,
        'emitted_event_order__event_stream_handler',
        'emitted_event_order__model.request_stream',
    ]


async def test_dbos_emit_then_wait_delivers_to_both_handlers(dbos: DBOS) -> None:
    delivered = asyncio.Event()
    handled: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                assert ctx.run_step == 1
                handled.append(event.label)

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                delivered.set()

    async def work(ctx: RunContext[object]) -> str:
        await ctx.emit(DBOSStepProgressEvent(label='live'))
        await delivered.wait()
        return 'done'

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='emit_then_wait',
        tools=[work],
        capabilities=[ProcessEventStream(observe), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()
    assert handled == ['live']


@pytest.mark.parametrize('error_type', [RuntimeError, asyncio.CancelledError])
async def test_dbos_emission_handler_cleanup(dbos: DBOS, error_type: type[BaseException]) -> None:
    fail = True
    handled: list[str] = []

    class EmittingCapability(AbstractCapability[object]):
        id = 'cleanup_emitter'

        async def before_run(self, ctx: RunContext[object]) -> None:
            await ctx.emit(DBOSCheckpointEvent(label='start'))

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        nonlocal fail
        async for event in stream:
            if isinstance(event, DBOSCheckpointEvent):
                if fail:
                    fail = False
                    raise error_type('handler stopped')
                handled.append(event.label)

    agent = Agent(
        TestModel(custom_output_text='done'),
        deps_type=object,
        name='emission_cleanup',
        capabilities=[EmittingCapability(), DBOSDurability[object](event_stream_handler=handler)],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).output

    with pytest.raises(error_type, match='handler stopped'):
        await run_workflow()
    assert await run_workflow() == 'done'
    assert handled == ['start']


@pytest.mark.parametrize('durable_handler', [False, True])
async def test_dbos_step_emit_is_allowed(dbos: DBOS, durable_handler: bool) -> None:
    """`ctx.emit()` from inside a step the tool opens itself reaches the stream as the step runs.

    Unlike a step the durability capability opens for a tool call, whose recorded result carries what
    the tool emits so recovery emits it again, a step the user opens records only its own output. An
    event emitted there is a side effect of running the step, like a log line, so recovery, which
    replays the step's recorded output without re-running the body, doesn't deliver it again. That
    isn't pinned here, since a real DBOS recovery would need the process killed mid-workflow.
    """
    observed: list[str] = []
    handled: list[str] = []

    @DBOS.step()
    async def record(label: str) -> str:
        ctx = get_current_run_context()
        assert ctx is not None
        await ctx.emit(DBOSStepProgressEvent(label=label))
        return 'done'

    async def emitter() -> str:
        return await record('one')

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                observed.append(event.label)

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, DBOSStepProgressEvent):
                handled.append(event.label)

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_step_emit',
        tools=[emitter],
        capabilities=[
            ProcessEventStream(observe),
            DBOSDurability[object](event_stream_handler=handler if durable_handler else None),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()

    assert observed == ['one']
    assert handled == (['one'] if durable_handler else [])


async def test_dbos_non_streaming_model_request_rejects_enqueue(dbos: DBOS) -> None:
    enqueued = False

    def request_with_enqueue(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        nonlocal enqueued
        ctx = get_current_run_context()
        assert ctx is not None
        if not enqueued:
            # Only the first request enqueues, so the outside-workflow run below terminates.
            enqueued = True
            ctx.enqueue('later')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(request_with_enqueue),
        name='dbos_model_enqueue',
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('run')

    with pytest.raises(UserError, match='enqueued messages would be dropped'):
        await run_agent()

    # Outside a workflow the step degrades to an inline call and enqueueing keeps working.
    enqueued = False
    assert (await agent.run('run')).output == 'done'


async def test_dbos_step_wrapped_tool_rejects_cancel_in_workflow(dbos: DBOS) -> None:
    """`ctx.cancel()` inside a step-wrapped (dynamic) tool raises instead of replay-diverging.

    Recovery replays the recorded step output without re-executing the tool, so an in-step
    cancellation would silently not happen again. Outside a workflow the step degrades to a
    plain call and cancellation keeps working.
    """

    async def cancel(ctx: RunContext[object]) -> str:
        ctx.cancel()
        # `cancel()` returns; the cancellation lands at the next await point, so this
        # tool completes normally first and its (discarded) result is recorded.
        return 'completed before the cancellation took effect'

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_cancel_dynamic',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([cancel]), id='cancel_dynamic')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    with pytest.raises(UserError, match='cancellation would silently not happen again'):
        await run_workflow()

    with pytest.raises(RunCancelled):
        await agent.run('run')


async def test_dbos_step_wrapped_tool_rejects_request_compaction_in_workflow(dbos: DBOS) -> None:
    """`ctx.request_compaction()` inside a step-wrapped tool raises: a replayed step wouldn't request it again."""

    async def compact(ctx: RunContext[object]) -> str:
        ctx.request_compaction()
        return 'requested'  # pragma: no cover

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_request_compaction_dynamic',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([compact]), id='compact_dynamic')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    with pytest.raises(UserError, match='`request_compaction` is not supported inside a durable step'):
        await run_workflow()


async def test_dbos_step_wrapped_sub_agent_self_cancel_is_a_failed_tool_return(dbos: DBOS) -> None:
    """A sub-agent that cancels itself inside a step-wrapped (dynamic) tool fails that tool call, as it does in-process.

    The tool-execute hook around the step sees the `RunCancelled`, with its message only: run state
    does not cross the durable boundary.
    """
    sub_agent = Agent(TestModel(), name='dbos_self_cancelling_sub_agent')

    @sub_agent.tool
    async def stop(ctx: RunContext[object]) -> str:
        ctx.cancel()
        return 'discarded'

    hook_errors: list[str] = []

    async def record(
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        assert isinstance(error, RunCancelled)
        hook_errors.append(
            f'{type(error).__name__}: run_id={error.run_id is not None}, '
            f'messages={len(error.all_messages())}, requests={error.usage.requests}'
        )
        raise error

    async def delegate() -> str:
        return (await sub_agent.run('stop')).output

    agent = Agent(
        TestModel(),
        name='dbos_sub_agent_cancel',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([delegate]), id='delegate_dynamic')],
        capabilities=[Hooks(tool_execute_error=record), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> list[str]:
        result = await agent.run('delegate')
        return [
            f'{part.outcome}: {part.content}'
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]

    assert await run_workflow() == snapshot(['failed: The sub-agent run was cancelled: The agent run was cancelled.'])
    assert hook_errors == snapshot(['RunCancelled: run_id=False, messages=0, requests=0'])


async def test_dbos_plain_tool_cancel_works_in_workflow(dbos: DBOS) -> None:
    """A plain function tool is NOT step-wrapped under DBOS: it runs at workflow level, where
    `cancel()` is live and replay-consistent (workflow-level code re-executes on recovery),
    so cancellation works and surfaces as an ordinary `RunCancelled` application outcome."""

    async def cancel(ctx: RunContext[object]) -> str:
        ctx.cancel()
        # `cancel()` returns; the cancellation lands at the next await point, so this
        # tool completes normally first and its (discarded) result is recorded.
        return 'completed before the cancellation took effect'

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_cancel_plain',
        tools=[cancel],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    with pytest.raises(RunCancelled):
        await run_workflow()


async def test_dbos_dynamic_get_tools_rejects_enqueue_in_workflow(dbos: DBOS) -> None:
    """The dynamic-toolset discovery step guards enqueue: the user's factory receives the context."""
    enqueue_errors: list[str] = []

    def factory(ctx: RunContext[object]) -> FunctionToolset[object]:
        try:
            ctx.enqueue('later')
        except UserError as e:
            enqueue_errors.append(str(e))
        return FunctionToolset([])

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_dynamic_get_tools_enqueue',
        toolsets=[DynamicToolset(factory, id='enqueue_factory')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from workflow-level code instead."
        ]
    )


async def test_dbos_rejects_in_flight_in_workflow_code_and_steps(dbos: DBOS) -> None:
    """`ctx.in_flight` raises in workflow code, such as a function tool, as DBOS identifies steps by start order, and in a step."""
    errors: list[str] = []

    def record(ctx: RunContext[object]) -> None:
        with pytest.raises(UserError) as exc_info:
            _ = ctx.in_flight
        errors.append(str(exc_info.value))

    def factory(ctx: RunContext[object]) -> FunctionToolset[object]:
        # Dynamic toolset discovery runs in a step.
        record(ctx)
        return FunctionToolset([])

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='dbos_in_flight',
        toolsets=[DynamicToolset(factory, id='in_flight_factory')],
        capabilities=[DBOSDurability()],
    )

    @agent.tool
    async def in_workflow_code(ctx: RunContext[object]) -> str:
        record(ctx)
        return 'checked'

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    await run_workflow()
    assert sorted(set(errors)) == snapshot(
        [
            '`ctx.in_flight` is not supported in DBOS runs yet: DBOS identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.',
            "`ctx.in_flight` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so work it started or registered would be lost.",
        ]
    )


async def test_dbos_mcp_get_tools_and_instructions_reject_enqueue_in_workflow(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MCP discovery steps guard enqueue too, like the MCP call step."""
    enqueue_errors: list[str] = []
    # The default 5 s init_timeout is shorter than a stalled CI worker can take to finish the initialize handshake.
    mcp_toolset = MCPToolset(
        FastMCPTransport(test_mcp_server),
        init_timeout=READINESS_WAIT_TIMEOUT,
        id='enqueue_mcp_discovery',
        include_instructions=True,
    )

    async def enqueue_get_tools(ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        with pytest.raises(UserError) as exc_info:
            ctx.enqueue('later')
        enqueue_errors.append(str(exc_info.value))
        return {}

    async def enqueue_get_instructions(ctx: RunContext[None]) -> str:
        with pytest.raises(UserError) as exc_info:
            ctx.enqueue('later')
        enqueue_errors.append(str(exc_info.value))
        return ''

    monkeypatch.setattr(mcp_toolset, 'get_tools', enqueue_get_tools)
    monkeypatch.setattr(mcp_toolset, 'get_instructions', enqueue_get_instructions)
    durable = dbosify_mcp_toolset(mcp_toolset, step_name_prefix='enqueue_mcp_discovery_agent', step_config={})
    # A live queue, so the raise below can only come from the step's guard.
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=[])

    @DBOS.workflow()
    async def run_workflow() -> None:
        await durable.get_tools(run_context)
        await durable.get_instructions(run_context)

    await run_workflow()
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from workflow-level code instead.",
            "`ctx.enqueue()` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from workflow-level code instead.",
        ]
    )
    assert run_context.pending_messages == []


async def test_dbos_model_request_step_rejects_enqueue(dbos: DBOS) -> None:
    """The non-streaming model-request step guards enqueue like its streaming sibling.

    `Model.request` takes no run context, so code inside the step (a custom model, a `models=`
    wrapper, a `resolve_model_id` capability rebuilding it) reaches the run through
    `get_current_run_context()`. Recovery replays the recorded step output without re-running
    it, so an enqueue there would be dropped.
    """
    enqueue_errors: list[str] = []
    enqueued: list[str | None] = []

    class AmbientEnqueueModel(TestModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            ambient = get_current_run_context()
            assert ambient is not None
            # Only on the first request of a run: a successful enqueue triggers another request,
            # and enqueueing from each of those would never terminate.
            if not (enqueue_errors or enqueued):
                try:
                    enqueued.append(ambient.enqueue('later'))
                except UserError as e:
                    enqueue_errors.append(str(e))
            return await super().request(messages, model_settings, model_request_parameters)

    agent = Agent(AmbientEnqueueModel(), name='dbos_model_request_enqueue', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('go')

    await run_workflow()
    assert enqueued == []
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from workflow-level code instead."
        ]
    )

    # Outside a workflow the step degrades to a plain call and enqueueing keeps working.
    enqueue_errors.clear()
    result = await agent.run('go')
    assert enqueue_errors == []
    assert len(enqueued) == 1
    assert result.output == snapshot('success (no tool calls)')


async def test_dbos_cancel_suspended_response_step_rejects_enqueue(dbos: DBOS) -> None:
    """The suspended-response cancellation step guards enqueue too.

    The teardown is a provider call inside its own step, so the same replay argument applies.
    """
    enqueue_errors: list[str] = []

    class AmbientEnqueueContinuationModel(ScriptedContinuationModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            ambient = get_current_run_context()
            assert ambient is not None
            try:
                ambient.enqueue('later')
            except UserError as e:
                enqueue_errors.append(str(e))
            await super().cancel_suspended_response(response)

    model = AmbientEnqueueContinuationModel(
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
    agent = Agent(model, name='dbos_cancel_enqueue', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('go', usage_limits=UsageLimits(total_tokens_limit=20))

    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        await run_workflow()

    assert [cancelled.provider_response_id for cancelled in model.cancelled] == ['cont2']
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable step: the durable runtime replays the step's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from workflow-level code instead."
        ]
    )


async def test_dbos_durability_parallel_mode_applies_inside_run(dbos: DBOS) -> None:
    """The configured parallel-execution mode is active for the duration of the run."""
    from pydantic_ai import tool_manager as _tm

    captured: list[str] = []

    def _capture_mode_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(_tm._parallel_execution_mode_ctx_var.get())  # pyright: ignore[reportPrivateUsage]
        return _durability_model_fn(messages, info)

    capture_model = FunctionModel(_capture_mode_fn)
    agent = Agent(
        capture_model,
        name='durability_parallel',
        capabilities=[DBOSDurability(parallel_execution_mode='sequential')],
    )

    await agent.run('measure mode')
    assert captured == ['sequential']


async def test_dbos_durability_outside_workflow() -> None:
    """DBOSDurability is transparent outside a DBOS workflow."""
    agent = Agent(_durability_fn_model, name='durability_outside', capabilities=[DBOSDurability()])

    result = await agent.run('Hello outside')
    assert result.output == 'Echo: Hello outside'


async def test_dbos_durability_step_verification(dbos: DBOS) -> None:
    """Verify that model requests become DBOS steps."""
    agent = Agent(_durability_fn_model, name='durability_steps', capabilities=[DBOSDurability()])

    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('verify steps')
        return result.output

    with SetWorkflowID(wfid):
        await run_durable_agent()

    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert 'durability_steps__model.request' in step_names


def test_dbos_durability_requires_agent_name() -> None:
    """DBOSDurability raises UserError when the agent has no name."""
    with pytest.raises(UserError, match='unique `name`'):
        Agent(_durability_fn_model, capabilities=[DBOSDurability()])


def test_dbos_durability_explicit_name_overrides_agent_name_and_supports_unnamed_agent() -> None:
    named_agent = Agent(_durability_fn_model, name='agent-name', capabilities=[DBOSDurability(name='custom')])
    bound = DBOSDurability.from_agent(named_agent)
    assert bound is not None
    assert bound.name == 'custom'

    unnamed_agent = Agent(_durability_fn_model, capabilities=[DBOSDurability(name='unnamed-custom')])
    unnamed_bound = DBOSDurability.from_agent(unnamed_agent)
    assert unnamed_bound is not None
    assert unnamed_bound.name == 'unnamed-custom'


def test_dbos_durability_requires_model() -> None:
    """DBOSDurability raises UserError when the agent has no model at all."""
    with pytest.raises(UserError, match='needs to have a `model`'):
        Agent(name='needs_model', capabilities=[DBOSDurability()])


def _dbos_alt_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content='alt-response')])


# A module-level function (not a lambda): passing the instance to `agent.run(model=...)`
# makes it part of the DBOS workflow's pickled arguments.
_dbos_alt_model = FunctionModel(_dbos_alt_model_fn, model_name='alt')

_dbos_model_lifecycle_events: list[str] = []


class _DBOSLifecycleModel(LifecycleTrackingModel):
    def __init__(self) -> None:
        super().__init__(_dbos_model_lifecycle_events, event_prefix='model-')

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        _dbos_model_lifecycle_events.append('stream-enter')
        try:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as streamed:
                yield streamed
        finally:
            _dbos_model_lifecycle_events.append('stream-exit')


def _resolve_dbos_lifecycle_model(_ctx: ModelResolutionContext[Any], _model_id: str) -> _DBOSLifecycleModel:
    return _DBOSLifecycleModel()


async def test_dbos_durability_context_manages_resolved_models(dbos: DBOS) -> None:
    """Resolver-created models stay entered through ordinary and streamed DBOS steps."""
    agent = Agent(
        'lifecycle',
        name='durability_resolved_model_lifecycle',
        capabilities=[ResolveModelId(_resolve_dbos_lifecycle_model), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hello')).output

    @DBOS.workflow()
    async def stream_agent() -> str:
        async with agent.run_stream('hello') as result:
            return await result.get_output()

    _dbos_model_lifecycle_events.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == 'ok'
    assert _dbos_model_lifecycle_events == ['model-enter', 'request', 'model-exit:none']

    _dbos_model_lifecycle_events.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await stream_agent() == 'ok'
    assert _dbos_model_lifecycle_events == [
        'model-enter',
        'stream-enter',
        'stream-exit',
        'model-exit:none',
    ]


async def test_dbos_durability_structured_output_after_preamble_text_in_workflow(dbos: DBOS) -> None:
    """Text streamed before a tool call isn't the final result when the output type is structured.

    The workflow replays the step's stream against the parameters the step's model prepared, in which `'auto'` has
    resolved to tool output, so the text isn't output, as in a plain run. The handler passed to `run()` sees the
    replayed events; one set on the capability runs in the step and would see the live stream.
    """
    agents = preamble_text_agents(DBOSDurability)

    @DBOS.workflow()
    async def structured_output_after_preamble_text_workflow() -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in agents]

    with SetWorkflowID(str(uuid.uuid4())):
        assert await structured_output_after_preamble_text_workflow() == await plain_run_and_stream()


async def test_dbos_durability_fallback_model_structured_output_after_preamble_text_in_workflow(dbos: DBOS) -> None:
    """Behind a `FallbackModel`, text streamed before a tool call isn't the final result either.

    Preparing the request again in the workflow leaves `'auto'` to the candidate, so the step returns the mode the
    candidate that answered resolved it to with the response, and the workflow prepares the replay's parameters with it.
    """
    agents = preamble_text_agents(DBOSDurability, fallback=True)

    @DBOS.workflow()
    async def fallback_structured_output_after_preamble_text_workflow() -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in agents]

    with SetWorkflowID(str(uuid.uuid4())):
        assert await fallback_structured_output_after_preamble_text_workflow() == await plain_run_and_stream()


async def test_dbos_durability_run_stream_warns_once_about_an_ignored_setting(dbos: DBOS) -> None:
    """A setting the model ignores is warned about once per request, by the step's model that sends it."""

    class NoStopSequencesFunctionModel(FunctionModel):
        unsupported_settings = frozenset({'stop_sequences'})

    agent = Agent(
        NoStopSequencesFunctionModel(stream_function=preamble_text_before_output_tool),
        name='durability_warns_once_about_an_ignored_setting',
        output_type=StructuredOutput,
        model_settings={'stop_sequences': ['STOP']},
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def ignored_setting_workflow() -> str:
        async with agent.run_stream('hello') as result:
            return (await result.get_output()).response

    with SetWorkflowID(str(uuid.uuid4())), pytest.warns(UnsupportedSettingWarning) as record:
        assert await ignored_setting_workflow() == 'Paris'
    assert [str(warning.message) for warning in record] == snapshot(
        [
            "The `stop_sequences` setting is not supported by model 'function:function::preamble_text_before_output_tool' and will be ignored."
        ]
    )


async def test_dbos_durability_runtime_registered_model(dbos: DBOS) -> None:
    """A model registered in `models=` can be selected at run time, by key or instance.

    The `model_id` crosses the step boundary and the step rebuilds the model from the
    registry, so the response is produced by the selected model inside the DBOS step.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_runtime_registered',
        capabilities=[DBOSDurability(models={'alt': _dbos_alt_model})],
    )

    @DBOS.workflow()
    async def run_agent() -> tuple[str, str]:
        by_key = await agent.run('hello', model='alt')
        by_instance = await agent.run('hello', model=_dbos_alt_model)
        return by_key.output, by_instance.output

    assert await run_agent() == ('alt-response', 'alt-response')


async def test_dbos_durability_per_step_model_selector_uses_selected_model(dbos: DBOS) -> None:
    """A per-step selector's model identity, rather than the run-level model ID, crosses the step boundary."""
    durability = DBOSDurability(models={'primary': _durability_fn_model, 'alt': _dbos_alt_model})
    agent = Agent(
        'primary',
        name='durability_per_step_model_selector',
        capabilities=[SelectModel(lambda ctx: _dbos_alt_model), durability],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hello')).output

    assert await run_agent() == 'alt-response'


async def test_dbos_durability_per_step_model_selector_preserves_alias(dbos: DBOS) -> None:
    """DBOS persists the selected registration alias instead of the resolved model's ID."""
    durability = DBOSDurability(models={'primary': _durability_fn_model, 'alt': _dbos_alt_model})
    agent = Agent(
        'primary',
        name='durability_per_step_model_selector_alias',
        capabilities=[SelectModel(lambda ctx: 'alt'), durability],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hello')).output

    assert await run_agent() == 'alt-response'


async def test_dbos_durability_override_registered_model(dbos: DBOS) -> None:
    """A model set via `override(model=...)` round-trips the step boundary like a per-run `model=`."""
    agent = Agent(
        _durability_fn_model,
        name='durability_override_registered',
        capabilities=[DBOSDurability(models={'alt': _dbos_alt_model})],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        with agent.override(model='alt'):
            result = await agent.run('hello')
        return result.output

    assert await run_agent() == 'alt-response'


async def test_dbos_durability_register_model_after_construction(dbos: DBOS) -> None:
    """A model registered with `register_model` after the agent was built can be selected by key or instance.

    This is how tests use a test model with a durable agent built at module level, without putting the
    test model in production code's `models=`.
    """
    durability = DBOSDurability()
    agent = Agent(_durability_fn_model, name='durability_register_model_later', capabilities=[durability])
    durability.register_model('test', _dbos_alt_model)

    @DBOS.workflow()
    async def run_agent() -> tuple[str, str]:
        with agent.override(model='test'):
            by_key = await agent.run('hello')
        with agent.override(model=_dbos_alt_model):
            by_instance = await agent.run('hello')
        return by_key.output, by_instance.output

    assert await run_agent() == ('alt-response', 'alt-response')


def test_dbos_durability_register_model_rejects_default_id() -> None:
    """Not a VCR test: the guard refuses the ID before any provider request is made."""
    with pytest.raises(UserError, match="Model ID 'default' is reserved"):
        DBOSDurability().register_model('default', _dbos_alt_model)


async def test_dbos_durability_unregistered_model_instance_errors(dbos: DBOS) -> None:
    """An unregistered `Model` instance is rejected in the workflow, before any step runs.

    A `Model` can't be serialized into a step, and rebuilding this one from its `model_id` would
    build the same model name on the default provider — dropping the tenant's `base_url` and API
    key, so the request would silently go to `api.openai.com` with the worker's credentials.
    Registering the instance in `models=`, or passing a string a `ResolveModelId` capability builds
    inside the step, are the two supported paths.
    """
    agent = Agent(_durability_fn_model, name='durability_unregistered_instance', capabilities=[DBOSDurability()])
    tenant_model = OpenAIChatModel(
        'gpt-5.6-sol', provider=OpenAIProvider(api_key='tenant-key', base_url='https://tenant.example.com/v1')
    )

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('hello', model=tenant_model)

    with pytest.raises(UserError) as exc_info:
        await run_agent()
    assert str(exc_info.value) == snapshot(
        "The model instance 'openai:gpt-5.6-sol' was not registered with `DBOSDurability`, so it cannot be used inside a workflow. A `Model` instance cannot be serialized across the step boundary, and rebuilding it from its `model_id` would build a different model — the same model name on the provider the worker environment implies — so the request would go to another endpoint with other credentials. Register the instance in `models=` on `DBOSDurability` and reference it by key (or pass the registered instance), or pass a model-name string and build the instance from it with a `ResolveModelId` capability."
    )


async def test_dbos_durability_unrebuildable_model_string_errors(dbos: DBOS) -> None:
    """A model-name string no resolver claims inside the step errors helpfully.

    The alias resolves outside the step (so the run starts), but the resolver declines inside it —
    as a worker whose configuration no longer knows the alias would — and `infer_model` can't build
    it. Instead of a bare 'Unknown model' the step points at the escape hatches.
    """

    def resolver(ctx: ModelResolutionContext[Any], model_id: str) -> FunctionModel | None:
        # The resolved model never runs: the step's re-resolution declines and `infer_model` fails.
        if model_id == 'stale-alias' and DBOS.step_id is None:
            return FunctionModel(_dbos_alt_model_fn, model_name='stale-alias')
        return None

    agent = Agent(
        _durability_fn_model,
        name='durability_unrebuildable_string',
        capabilities=[ResolveModelId(resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('hello', model='stale-alias')

    with pytest.raises(UserError) as exc_info:
        await run_agent()
    assert str(exc_info.value) == snapshot(
        "The model 'stale-alias' could not be rebuilt on the DBOS worker: it is not a model name `infer_model` can build, and no `resolve_model_id` capability claimed it. Register the instance in `models=` on `DBOSDurability` and reference it by key (or pass the registered instance), or pass a model-name string and build the instance from it with a `ResolveModelId` capability."
    )


async def test_dbos_durability_string_default_model(dbos: DBOS) -> None:
    """A string default that `infer_model` can build is registered under its own id as well as `'default'`.

    Passing the same string at run time then resolves to the bound default instance via the
    registry, instead of building a fresh instance that would round-trip as a runtime override.
    """
    agent = Agent('test', name='durability_string_default', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> tuple[str, str]:
        default = await agent.run('hello')
        by_string = await agent.run('hello', model='test')
        return default.output, by_string.output

    assert await run_agent() == ('success (no tool calls)', 'success (no tool calls)')


async def test_dbos_durability_wrapped_default_model(dbos: DBOS) -> None:
    """A `WrapperModel` around the agent's own model still takes the default's fast path.

    Models are identity-matched after stripping wrapper layers (e.g. the `InstrumentedModel`
    an `Instrumentation` capability wraps around the model before the request runs), so a
    wrapped default isn't mistaken for a runtime override that would round-trip through
    `infer_model` and fail to rebuild.
    """
    agent = Agent(_durability_fn_model, name='durability_wrapped_default', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> str:
        result = await agent.run('hello', model=WrapperModel(_durability_fn_model))
        return result.output

    assert await run_agent() == 'Echo: hello'


def _dbos_tenant_resolver(ctx: ModelResolutionContext[str], model_id: str) -> FunctionModel | None:
    """Resolve the 'tenant-model' alias to a model built from the run's deps.

    Matches the alias exactly: the run's original model-id string (not the resolved
    model's `'function:tenant-model'`) is what crosses the durable boundary, so the
    worker-side re-resolution sees the same string the caller wrote.
    """
    if model_id != 'tenant-model':
        return None
    tenant = ctx.deps

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=f'tenant:{tenant}')])

    return FunctionModel(fn, model_name='tenant-model')


async def test_dbos_durability_resolve_model_id_capability_is_deps_aware(dbos: DBOS) -> None:
    """A deps-aware `ResolveModelId` resolver rebuilds the model with the run's deps inside the step."""
    agent = Agent(
        _durability_fn_model,
        name='durability_tenant',
        deps_type=str,
        capabilities=[ResolveModelId(_dbos_tenant_resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> list[str]:
        outputs = [(await agent.run('hi', model='tenant-model', deps=tenant)).output for tenant in ('acme', 'globex')]
        # A string the resolver doesn't recognize defers to the default `infer_model` flow.
        outputs.append((await agent.run('hi', model='test', deps='acme')).output)
        return outputs

    assert await run_agent() == ['tenant:acme', 'tenant:globex', 'success (no tool calls)']


def _dbos_broken_resolver(ctx: ModelResolutionContext[Any], model_id: str) -> FunctionModel | None:
    if model_id == 'broken-model':
        raise ValueError('resolver exploded')
    # Only 'broken-model' flows through this test.
    return None  # pragma: no cover


async def test_dbos_durability_user_resolver_error_propagates(dbos: DBOS) -> None:
    """An exception raised by a user's resolver propagates unchanged.

    Only the `infer_model` backstop gets translated into the could-not-be-rebuilt error
    (see the unrebuildable test above); a resolver's own failure must surface as-is —
    both from run-setup resolution and from re-resolution inside the step — so its
    message isn't misattributed to the durable round-trip.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_broken_resolver',
        capabilities=[ResolveModelId(_dbos_broken_resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('hello', model='broken-model')

    with pytest.raises(ValueError, match='resolver exploded'):
        await run_agent()


async def test_dbos_durability_alias_default_model(dbos: DBOS) -> None:
    """An agent whose *default* model is an alias only a `ResolveModelId` capability can resolve.

    `infer_model` can't build `'tenant-model'`, so binding registers no concrete default;
    every request carries the raw alias string across the step boundary and the step
    re-resolves it with the run's deps.
    """
    agent = Agent(
        'tenant-model',
        name='durability_alias_default',
        deps_type=str,
        capabilities=[ResolveModelId(_dbos_tenant_resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        result = await agent.run('hi', deps='acme')
        return result.output

    assert await run_agent() == 'tenant:acme'


async def test_dbos_durability_per_step_model_selector_alias_resolved_by_capability(dbos: DBOS) -> None:
    """A selector alias that only a `ResolveModelId` capability can resolve crosses the step boundary.

    Unlike a `models=`-registered alias, identity lookup can't recover this one: the selector's
    string itself must be recorded as the request's model ID, or the step would receive the
    resolved model's own ID (`function:tenant-model`), which neither the resolver nor
    `infer_model` can rebuild.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_selector_capability_alias',
        deps_type=str,
        capabilities=[
            SelectModel(lambda ctx: 'tenant-model'),
            ResolveModelId(_dbos_tenant_resolver),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    assert await run_agent() == 'tenant:acme'


def _dbos_failing_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='primary', message='boom')


async def test_dbos_durability_fallback_to_alias_resolved_by_capability(dbos: DBOS) -> None:
    """A `ModelFallback` candidate only a `ResolveModelId` capability can resolve crosses the step boundary.

    The candidate isn't the run's model, so it isn't recovered from `ctx.model`, and it isn't in `models=`:
    the string the attempt was resolved from must be what the step re-resolves, with the run's deps.
    """
    agent = Agent(
        FunctionModel(_dbos_failing_primary, model_name='primary'),
        name='durability_fallback_capability_alias',
        deps_type=str,
        capabilities=[ModelFallback('tenant-model'), ResolveModelId(_dbos_tenant_resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    assert await run_agent() == 'tenant:acme'


@dataclass
class _SwapFallbackModelCapability(AbstractCapability[str]):
    """Moves a fallback attempt to an unregistered model in `prepare_model_request`, keeping its `model_id`."""

    async def prepare_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if request_context.attempt > 1:
            request_context.model = FunctionModel(_dbos_failing_primary, model_name='swapped')
        return request_context


async def test_dbos_durability_fallback_alias_swapped_by_hook_is_rejected(dbos: DBOS) -> None:
    """A hook that moves a fallback attempt to another model invalidates the string the candidate was resolved from.

    Rebuilding the candidate from it would send the request to a model the hook didn't choose, so the
    unregistered model the hook chose is rejected instead.
    """
    agent = Agent(
        FunctionModel(_dbos_failing_primary, model_name='primary'),
        name='durability_fallback_alias_swapped',
        deps_type=str,
        capabilities=[
            ModelFallback('tenant-model'),
            _SwapFallbackModelCapability(),
            ResolveModelId(_dbos_tenant_resolver),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    with pytest.raises(UserError, match="The model instance 'function:swapped' was not registered"):
        await run_agent()


@dataclass
class _ClearFallbackModelIdCapability(AbstractCapability[str]):
    """Clears a fallback attempt's `model_id` in `prepare_model_request`, keeping its model."""

    async def prepare_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if request_context.attempt > 1:
            request_context.model_id = None
        return request_context


async def test_dbos_durability_fallback_alias_cleared_by_hook_is_rejected(dbos: DBOS) -> None:
    """A fallback candidate whose `model_id` a hook cleared is rejected, not rebuilt as the agent's default model."""
    agent = Agent(
        FunctionModel(_dbos_failing_primary, model_name='primary'),
        name='durability_fallback_alias_cleared',
        deps_type=str,
        capabilities=[
            ModelFallback('tenant-model'),
            _ClearFallbackModelIdCapability(),
            ResolveModelId(_dbos_tenant_resolver),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    with pytest.raises(UserError, match="The model instance 'function:tenant-model' was not registered"):
        await run_agent()


class _LabelModel(WrapperModel):
    """A behavior-changing wrapper: answers with its label instead of calling the model it wraps."""

    def __init__(self, wrapped: Model, label: str) -> None:
        super().__init__(wrapped)
        self.answer = label

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return ModelResponse(parts=[TextPart(self.answer)])


_labelled_inner = FunctionModel(_dbos_failing_primary, model_name='labelled')
_first_label = _LabelModel(_labelled_inner, 'first')
_second_label = _LabelModel(_labelled_inner, 'second')


@dataclass
class _SwapToSecondLabelCapability(AbstractCapability[str]):
    """Moves a fallback attempt to another registered wrapper around the same model, keeping its `model_id`."""

    async def prepare_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if request_context.attempt > 1:
            request_context.model = _second_label
        return request_context


async def test_dbos_durability_fallback_moved_to_other_registered_wrapper_keeps_hook_choice(dbos: DBOS) -> None:
    """A hook that moves a fallback attempt to another registered wrapper of the candidate's model is served by it.

    Both wrappers wrap the same model, but each is its own registered selection, so the hook's crosses the step
    boundary rather than the candidate's string.
    """
    agent = Agent(
        FunctionModel(_dbos_failing_primary, model_name='primary'),
        name='durability_fallback_other_wrapper',
        deps_type=str,
        capabilities=[
            ModelFallback('first'),
            _SwapToSecondLabelCapability(),
            DBOSDurability(models={'first': _first_label, 'second': _second_label}),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    assert await run_agent() == 'second'


@dataclass
class _SwapToFirstLabelCapability(AbstractCapability[str]):
    """Swaps the request to a registered wrapper around the run's model."""

    async def before_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model = _first_label
        return request_context


@pytest.mark.parametrize('per_run', [False, True])
async def test_dbos_durability_swap_to_registered_wrapper_of_run_model_keeps_hook_choice(
    dbos: DBOS, per_run: bool
) -> None:
    """A hook that swaps to a registered wrapper around the run's model is served by that wrapper, not the run's ID."""
    hook = _SwapToFirstLabelCapability()
    agent = Agent(
        _labelled_inner,
        name=f'durability_swap_to_registered_wrapper_{per_run}',
        deps_type=str,
        capabilities=[
            *([] if per_run else [hook]),
            DBOSDurability(models={'inner': _labelled_inner, 'first': _first_label}),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', model='inner', deps='acme', capabilities=[hook] if per_run else None)).output

    assert await run_agent() == 'first'


@dataclass
class _RetryOnAliasCapability(AbstractCapability[str]):
    """Moves a failed request to the 'tenant-model' alias, as a fallback does."""

    async def on_model_request_error(
        self, ctx: RunContext[str], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        raise RetryModelRequest('tenant-model')


@dataclass
class _ReturnToRunModelCapability(AbstractCapability[str]):
    """Moves a retry attempt back to the run's model in `prepare_model_request`, keeping the alias's `model_id`."""

    async def prepare_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if request_context.attempt > 1:
            run_model = ctx.model
            assert isinstance(run_model, FunctionModel)
            request_context.model = run_model
        return request_context


async def test_dbos_durability_retry_moved_back_to_run_model_keeps_run_model(dbos: DBOS) -> None:
    """A hook that moves a retry attempt back to the run's model is served by the run's model.

    The alias the retry named no longer names the request's model, so it must not cross the step boundary,
    where it would rebuild the alias's model that the hook moved away from.
    """
    calls: list[str] = []

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        if len(calls) == 1:
            raise ModelAPIError(model_name='primary', message='boom')
        return ModelResponse(parts=[TextPart('from primary')])

    agent = Agent(
        FunctionModel(primary, model_name='primary'),
        name='durability_retry_moved_back',
        deps_type=str,
        capabilities=[
            _RetryOnAliasCapability(),
            _ReturnToRunModelCapability(),
            ResolveModelId(_dbos_tenant_resolver),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    assert await run_agent() == 'from primary'
    assert calls == ['primary', 'primary']


async def test_dbos_durability_retry_moved_back_to_run_alias_keeps_run_alias(dbos: DBOS) -> None:
    """A hook that moves a retry attempt back to a run model named by an alias sends the run's alias across.

    The retry's alias names the model the hook moved away from, so the step rebuilds the run's model
    from the run's own alias instead.
    """
    calls: list[str] = []

    def resolver(ctx: ModelResolutionContext[str], model_id: str) -> FunctionModel | None:
        if model_id != 'run-alias':
            return _dbos_tenant_resolver(ctx, model_id)

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append('run-alias')
            if len(calls) == 1:
                raise ModelAPIError(model_name='run-alias', message='boom')
            return ModelResponse(parts=[TextPart('from run alias')])

        return FunctionModel(fn, model_name='run-alias')

    agent = Agent(
        _durability_fn_model,
        name='durability_retry_moved_back_alias',
        deps_type=str,
        capabilities=[
            _RetryOnAliasCapability(),
            _ReturnToRunModelCapability(),
            ResolveModelId(resolver),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', model='run-alias', deps='acme')).output

    assert await run_agent() == 'from run alias'
    assert calls == ['run-alias', 'run-alias']


@dataclass
class _WrapRequestModelCapability(AbstractCapability[str]):
    """Swaps a transparent `WrapperModel` around the request's model in `before_model_request`."""

    async def before_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model = WrapperModel(request_context.model)
        return request_context


async def test_dbos_durability_wrapper_swap_keeps_alias_provenance(dbos: DBOS) -> None:
    """A transparent wrapper swapped in by `before_model_request` doesn't invalidate provenance.

    Unwrapping both sides shows the request still targets the run's model, so the original
    alias string crosses the step boundary and the worker re-resolves it deps-aware.
    """
    agent = Agent(
        'tenant-model',
        name='durability_wrapper_swap_provenance',
        deps_type=str,
        capabilities=[_WrapRequestModelCapability(), ResolveModelId(_dbos_tenant_resolver), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('hi', deps='acme')).output

    assert await run_agent() == 'tenant:acme'


async def test_dbos_durability_allows_instrumented_default_model(dbos: DBOS) -> None:
    """An outer `Instrumentation` capability wraps the model, but the default model is still accepted.

    `_find_model_id` peels any wrapper layers off the request's model before comparing
    instances by identity, so an instrumented run still takes the default's `model_id=None`
    fast path.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_instrumented_default',
        capabilities=[Instrumentation(settings=InstrumentationSettings()), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        result = await agent.run('hello')
        return result.output

    assert await run_agent() == 'Echo: hello'


def test_dbos_durability_get_ordering() -> None:
    """DBOSDurability declares innermost ordering."""
    from pydantic_ai.capabilities.abstract import CapabilityOrdering

    durability = DBOSDurability()
    ordering = durability.get_ordering()
    assert ordering == CapabilityOrdering(position='innermost', wrapped_by=(ModelFallback,))


def test_dbos_durability_get_serialization_name() -> None:
    """DBOSDurability is not spec-serializable."""
    assert DBOSDurability.get_serialization_name() is None


async def _durability_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # The first message carries the prompt and its first part is the `UserPromptPart`, so none of these branch.
    for msg in reversed(messages):  # pragma: no branch
        for part in msg.parts:  # pragma: no branch
            if isinstance(part, UserPromptPart):  # pragma: no branch
                yield f'Echo: {part.content}'
                return
    yield 'no prompt'  # pragma: no cover


async def test_dbos_durability_streaming_in_workflow(dbos: DBOS) -> None:
    """`ProcessEventStream` receives model events replayed from the step's final response in workflow code."""
    events_in_step: list[tuple[AgentStreamEvent, bool]] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_in_step.append((event, DBOS.step_id is not None))

    stream_model = FunctionModel(_durability_model_fn, stream_function=_durability_stream_fn)
    agent = Agent(
        stream_model,
        name='durability_streaming',
        capabilities=[ProcessEventStream(handler), DBOSDurability()],
    )

    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_durable_streaming_agent() -> str:
        result = await agent.run('Hello streaming')
        return result.output

    with SetWorkflowID(wfid):
        output = await run_durable_streaming_agent()

    assert output == 'Echo: Hello streaming'
    model_events_in_step = [
        in_step for event, in_step in events_in_step if isinstance(event, (PartStartEvent, PartDeltaEvent))
    ]
    assert model_events_in_step
    assert not any(model_events_in_step)

    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert 'durability_streaming__model.request_stream' in step_names


async def _chunks_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'Stream'
    yield 'ed '
    yield 'response'


async def test_dbos_durability_process_event_stream_fires_workflow_side(dbos: DBOS) -> None:
    """ProcessEventStream sees the step's final response replayed in the workflow, one event per part."""

    events_received: list[AgentStreamEvent] = []

    async def collect(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            assert DBOS.step_id is None
            events_received.append(event)

    stream_model = FunctionModel(_durability_model_fn, stream_function=_chunks_stream_fn)
    agent = Agent(
        stream_model,
        name='durability_process_stream',
        capabilities=[ProcessEventStream(collect), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('Hello')
        return result.output

    output = await run_durable_agent()
    assert output == 'Streamed response'

    model_events = [e for e in events_received if isinstance(e, (PartStartEvent, PartDeltaEvent))]
    assert model_events == snapshot([PartStartEvent(index=0, part=TextPart(content='Streamed response'))])


async def test_dbos_durability_buffers_caller_streams(dbos: DBOS) -> None:
    agent = Agent(
        TestModel(custom_output_text='hello world'),
        name='durability_buffered_streams',
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_streams() -> tuple[list[str], str, list[PartStartEvent | PartDeltaEvent]]:
        async with agent.run_stream('Hello') as stream:
            chunks = [chunk async for chunk in stream.stream_text(debounce_by=None)]
            output = await stream.get_output()

        async with agent.run_stream_events('Hello') as event_stream:
            events = [event async for event in event_stream]
        model_events = [event for event in events if isinstance(event, (PartStartEvent, PartDeltaEvent))]
        return chunks, output, model_events

    assert await run_durable_streams() == snapshot(
        (['hello world'], 'hello world', [PartStartEvent(index=0, part=TextPart(content='hello world'))])
    )


def test_dbos_durability_event_stream_handler_step_config(monkeypatch: pytest.MonkeyPatch) -> None:
    registered_steps: list[tuple[str, dict[str, object]]] = []

    def step(*, name: str, **config: object):
        registered_steps.append((name, config))

        def decorator(function: Any) -> Any:
            return function

        return decorator

    monkeypatch.setattr(DBOS, 'step', step)
    config = StepConfig(retries_allowed=True, max_attempts=3)

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            pass

    Agent(
        TestModel(),
        name='event_handler_config',
        capabilities=[DBOSDurability(event_stream_handler=handler, event_stream_handler_step_config=config)],
    )
    # A step that allows retries gets a `should_retry` that refuses to retry a non-retryable error.
    [registered] = [
        step_config for name, step_config in registered_steps if name == 'event_handler_config__event_stream_handler'
    ]
    should_retry = registered.pop('should_retry')
    assert registered == config
    assert callable(should_retry)
    assert should_retry(RuntimeError('connection lost')) is True
    assert should_retry(UserError('misconfigured')) is False


async def test_dbos_durability_event_stream_handler(dbos: DBOS) -> None:
    events_in_boundary: list[tuple[AgentStreamEvent, bool]] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_in_boundary.append((event, DBOS.step_id is not None))

    async def handled_tool() -> str:
        return 'handled'

    durability = DBOSDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='durability_handler', tools=[handled_tool], capabilities=[durability])

    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello')).output

    with SetWorkflowID(wfid):
        await run_durable_agent()
    events = [event for event, _ in events_in_boundary]
    assert events
    # Model events run inside the model-request step; tool events run inside a dedicated
    # event-handler step. Either way the handler always runs inside a checkpointed step.
    assert all(in_boundary for _, in_boundary in events_in_boundary)
    assert sum(isinstance(event, FunctionToolCallEvent) for event in events) == 1
    assert sum(isinstance(event, FunctionToolResultEvent) for event in events) == 1
    assert any(isinstance(event, PartStartEvent) for event in events)
    assert any(isinstance(event, FinalResultEvent) for event in events)

    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert 'durability_handler__event_stream_handler' in step_names


# `ToolAvailabilityDeltaEvent` for a mid-run tool population change (2.60, #9405) and `ModelSettingsDeltaEvent` for a
# named `thinking` level (2.62, #11111) are dispatched to the durability's `event_stream_handler` like any other
# workflow-side event, so each takes a step that workflows recorded before those releases don't have.

_delta_handler_events: list[str] = []


async def _delta_event_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _delta_handler_events.append(type(event).__name__)


async def _done_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


async def _population_change_stream_fn(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    """Call `unlock`, then `later` once it is advertised, then finish."""
    returned = {part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)}
    if 'unlock' not in returned:
        yield {0: DeltaToolCall(name='unlock', json_args='{}', tool_call_id='c1')}
    elif 'later' not in returned and any(tool.name == 'later' for tool in info.function_tools):
        yield {0: DeltaToolCall(name='later', json_args='{}', tool_call_id='c2')}
    else:
        yield 'done'


async def _admit_later_from_step_two(ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    # Workflow-side and derived from the run step, so recovery resolves the same population.
    return [tool_def for tool_def in tool_defs if tool_def.name != 'later' or ctx.run_step > 1]


def _unlock() -> str:
    return 'unlocked'


def _later() -> str:
    return 'later ran'


thinking_level_handler_agent = Agent(
    FunctionModel(stream_function=_done_stream_fn),
    name='durability_thinking_level_handler',
    model_settings={'thinking': 'low'},
    capabilities=[DBOSDurability(event_stream_handler=_delta_event_handler)],
)

population_change_handler_agent = Agent(
    FunctionModel(stream_function=_population_change_stream_fn),
    name='durability_population_change_handler',
    toolsets=[
        FunctionToolset(tools=[Tool(_unlock, name='unlock'), Tool(_later, name='later')], id='population_change')
    ],
    capabilities=[
        PrepareTools(_admit_later_from_step_two),
        DBOSDurability(event_stream_handler=_delta_event_handler),
    ],
)


@pytest.mark.parametrize(
    ('agent', 'steps', 'handled_events'),
    [
        pytest.param(
            thinking_level_handler_agent,
            snapshot(
                [
                    'durability_thinking_level_handler__event_stream_handler',
                    'durability_thinking_level_handler__model.request_stream',
                ]
            ),
            snapshot(['ModelSettingsDeltaEvent', 'PartStartEvent', 'FinalResultEvent', 'PartEndEvent']),
            id='thinking-level',
        ),
        pytest.param(
            population_change_handler_agent,
            snapshot(
                [
                    'durability_population_change_handler__model.request_stream',
                    'durability_population_change_handler__event_stream_handler',
                    'durability_population_change_handler__event_stream_handler',
                    'durability_population_change_handler__event_stream_handler',
                    'durability_population_change_handler__model.request_stream',
                    'durability_population_change_handler__event_stream_handler',
                    'durability_population_change_handler__event_stream_handler',
                    'durability_population_change_handler__model.request_stream',
                ]
            ),
            snapshot(
                [
                    'PartStartEvent',
                    'PartEndEvent',
                    'FunctionToolCallEvent',
                    'FunctionToolResultEvent',
                    'ToolAvailabilityDeltaEvent',
                    'PartStartEvent',
                    'PartEndEvent',
                    'FunctionToolCallEvent',
                    'FunctionToolResultEvent',
                    'PartStartEvent',
                    'FinalResultEvent',
                    'PartEndEvent',
                ]
            ),
            id='tool-population-change',
        ),
    ],
)
async def test_dbos_delta_events_take_an_event_stream_handler_step(
    dbos: DBOS, agent: Agent[None, str], steps: list[str], handled_events: list[str]
) -> None:
    """A delta event takes an `__event_stream_handler` step of its own, ahead of the model request that follows it.

    Pins the step sequence these events produce today. DBOS recovery matches recorded steps by position and name, so
    a workflow recorded before the event existed has a model-request step where recovery now starts a handler step,
    and changing this sequence again breaks recovery the same way; `docs/harness/dbos.md` documents it for
    the upgrades that introduced them.
    """
    _delta_handler_events.clear()
    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('go')).output

    with SetWorkflowID(wfid):
        assert await run_durable_agent() == 'done'
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)] == steps
    assert _delta_handler_events == handled_events


async def test_dbos_durability_event_stream_handler_rejects_enqueue(dbos: DBOS) -> None:
    """An `event_stream_handler` that enqueues inside a durable step raises, like a tool would.

    The handler runs inside a durable step for both model events (the model-request step) and
    graph events (the `__event_stream_handler` step); either step's recorded result is replayed
    without re-running it, so an enqueue would be dropped. The handler catches the error on every
    event so the run still completes, exercising both delivery paths.
    """
    enqueue_errors: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            with pytest.raises(UserError, match='enqueued messages would be dropped') as exc_info:
                ctx.enqueue('later')
            with pytest.raises(UserError, match=r'`ctx\.dequeue\(\)` is not supported inside a durable step'):
                ctx.dequeue('some-enqueue-id')
            with pytest.raises(
                UserError, match=r'`ctx\.set_enqueue_priority\(\)` is not supported inside a durable step'
            ):
                ctx.set_enqueue_priority('some-enqueue-id', 'asap')
            # The ambient current context is guarded too, so reading it instead of the argument
            # doesn't bypass the guard.
            ambient = get_current_run_context()
            assert ambient is not None
            with pytest.raises(UserError, match='enqueued messages would be dropped'):
                ambient.enqueue('later')
            enqueue_errors.append(str(exc_info.value))

    async def handled_tool() -> str:
        return 'handled'

    durability = DBOSDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='durability_handler_enqueue', tools=[handled_tool], capabilities=[durability])

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello')).output

    with SetWorkflowID(str(uuid.uuid4())):
        await run_durable_agent()
    # Guarded on both the model-event (model-request step) and graph-event (dispatch step) paths.
    assert len(enqueue_errors) > 1


async def test_dbos_durability_event_stream_handler_outside_workflow(dbos: DBOS) -> None:
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    durability = DBOSDurability(event_stream_handler=handler)
    agent = Agent(TestModel(custom_output_text='done'), name='outside_handler', capabilities=[durability])
    with agent.override():
        await agent.run('Hello')
    assert any(isinstance(event, PartStartEvent) for event in events)


def test_dbos_durability_without_handler_does_not_wrap_event_stream() -> None:
    assert DBOSDurability().has_wrap_run_event_stream is False


async def test_dbos_durability_runtime_handler_receives_replayed_events(dbos: DBOS) -> None:
    """A per-run `event_stream_handler` passed to `agent.run()` inside a DBOS workflow

    receives the model events replayed from the step's final response (rather than being silently dropped).
    """

    events_received: list[AgentStreamEvent] = []

    async def runtime_collect(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_received.append(event)

    stream_model = FunctionModel(_durability_model_fn, stream_function=_chunks_stream_fn)
    agent = Agent(
        stream_model,
        name='durability_runtime_handler',
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('Hello', event_stream_handler=runtime_collect)
        return result.output

    output = await run_durable_agent()
    assert output == 'Streamed response'

    # The step's live deltas stay out of the workflow: the per-run handler sees each part once, complete.
    model_events = [e for e in events_received if isinstance(e, (PartStartEvent, PartDeltaEvent))]
    assert model_events == snapshot([PartStartEvent(index=0, part=TextPart(content='Streamed response'))])


async def test_dbos_durability_mcp_toolset_wrapping(dbos: DBOS) -> None:
    """DBOSDurability discovers MCPToolset and creates DBOS wrappers."""
    from pydantic_ai.durable_exec.dbos._mcp_toolset import DBOSMCPToolset

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='my_mcp', init_timeout=20)
    agent = Agent(
        _durability_fn_model,
        name='durability_mcp',
        toolsets=[mcp_toolset],
        capabilities=[DBOSDurability()],
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None

    # The capability should have stored a DBOS wrapper keyed by the toolset id
    assert 'my_mcp' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]
    assert isinstance(bound._toolsets_by_id['my_mcp'], DBOSMCPToolset)  # pyright: ignore[reportPrivateUsage]


async def test_dbos_durability_mcp_operations_run_in_steps(dbos: DBOS) -> None:
    seen_instructions: list[str] = []

    async def local_tool() -> str:
        return 'local result'

    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        seen_instructions.extend(
            message.instructions for message in messages if isinstance(message, ModelRequest) and message.instructions
        )
        tool_returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(tool_returns) == 2:
            return ModelResponse(parts=[TextPart('done')])
        if len(tool_returns) == 1:
            return ModelResponse(parts=[ToolCallPart('celsius_to_fahrenheit', {'celsius': 0}, tool_call_id='call-2')])
        return ModelResponse(parts=[ToolCallPart('local_tool', {}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(call_then_answer),
        name='durability_mcp_operations',
        toolsets=[
            FunctionToolset(tools=[local_tool], id='functions'),
            MCPToolset(
                FastMCPTransport(test_mcp_server),
                include_instructions=True,
                id='mcp',
                init_timeout=READINESS_WAIT_TIMEOUT,
            ),
        ],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Convert zero Celsius to Fahrenheit.')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_agent()

    assert output == 'done'
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert step_names == [
        'durability_mcp_operations__mcp_server__mcp.get_tools',
        'durability_mcp_operations__mcp_server__mcp.get_instructions',
        'durability_mcp_operations__model.request',
        'durability_mcp_operations__mcp_server__mcp.get_instructions',
        'durability_mcp_operations__model.request',
        'durability_mcp_operations__mcp_server__mcp.call_tool',
        'durability_mcp_operations__mcp_server__mcp.get_instructions',
        'durability_mcp_operations__model.request',
    ]
    # The instructions must actually reach the model, not just produce a step: they're captured
    # during `__aenter__`, and DBOS's `enter-never` lifecycle means the step itself has to connect
    # the server. Asserting only the step name let a silent `None` through.
    assert any('Be a helpful assistant.' in instructions for instructions in seen_instructions)


async def test_dbos_durability_rejects_idless_mcp_toolset(dbos: DBOS) -> None:
    """An `MCPToolset` without an `id` fails loudly at construction.

    The DBOS step wrapper is swapped in by toolset ID at run time, so without one the
    toolset's I/O would silently run un-checkpointed inside the DBOS workflow and
    re-execute on recovery. Temporal raises the equivalent error for id-less leaves.
    """
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), init_timeout=20)
    with pytest.raises(UserError, match=r"Toolsets that are 'leaves'.*unique `id`.*DBOS"):
        Agent(
            _durability_fn_model,
            name='durability_idless_mcp',
            toolsets=[mcp_toolset],
            capabilities=[DBOSDurability()],
        )


async def test_dbos_durability_wraps_capability_contributed_mcp_toolset(dbos: DBOS) -> None:
    """MCP toolsets contributed by other capabilities are wrapped as DBOS steps too.

    Durability capabilities are in the `innermost` ordering tier, so `Agent.__init__` binds
    them only after every other capability's contributed toolsets have been extracted into
    `agent.toolsets`. Without that two-phase binding, this toolset would be invisible to
    `for_agent` and run un-checkpointed inside the DBOS workflow.
    """
    from pydantic_ai.durable_exec.dbos._mcp_toolset import DBOSMCPToolset

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='cap_mcp', init_timeout=20)
    agent = Agent(
        _durability_fn_model,
        name='durability_cap_mcp',
        capabilities=[Toolset(mcp_toolset), DBOSDurability()],
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None

    assert 'cap_mcp' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]
    assert isinstance(bound._toolsets_by_id['cap_mcp'], DBOSMCPToolset)  # pyright: ignore[reportPrivateUsage]


async def test_dbos_durability_get_wrapper_toolset_with_mcp(dbos: DBOS) -> None:
    """DBOSDurability.get_wrapper_toolset replaces MCP toolsets by id."""
    from pydantic_ai.durable_exec.dbos._mcp_toolset import DBOSMCPToolset

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='swap_mcp', init_timeout=20)
    agent = Agent(
        _durability_fn_model,
        name='durability_swap',
        toolsets=[mcp_toolset],
        capabilities=[DBOSDurability()],
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None

    assert 'swap_mcp' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]

    # get_wrapper_toolset should replace the original MCP toolset with the DBOS wrapper
    replaced = bound.get_wrapper_toolset(mcp_toolset)
    assert replaced is not None
    assert isinstance(replaced, DBOSMCPToolset)


async def test_dbos_durability_allows_runtime_function_toolset(dbos: DBOS) -> None:
    """A `FunctionToolset` added per-run is allowed and executes inline, like on `DBOSAgent`."""

    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('runtime_tool', {}, tool_call_id='call-1')])

    agent = Agent(FunctionModel(call_then_answer), name='durability_runtime_fn', capabilities=[DBOSDurability()])

    result = await agent.run(
        'Call the runtime tool.', toolsets=[FunctionToolset(tools=[runtime_tool], id='runtime_fn')]
    )
    assert result.output == 'done'


async def test_dbos_durability_dynamic_capability_tool_runs_in_step(dbos: DBOS) -> None:
    """A dynamic capability's tool discovery and calls run in DBOS steps."""
    calls: list[str] = []

    def dynamic_tool() -> str:
        calls.append('called')
        return 'dynamic result'

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        return Capability(tools=[dynamic_tool])

    agent = Agent(
        TestModel(),
        name='dbos_dynamic_capability',
        capabilities=[DynamicCapability(factory, id='dyn'), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Call the tool')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_agent()

    assert output == '{"dynamic_tool":"dynamic result"}'
    assert calls == ['called']
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert 'dbos_dynamic_capability__dynamic_toolset__dyn.get_tools' in step_names
    assert 'dbos_dynamic_capability__dynamic_toolset__dyn.call_tool' in step_names


async def test_dbos_durability_per_step_dynamic_capability_appearing_mid_run(dbos: DBOS) -> None:
    """An on-demand capability a per-step factory first returns mid-run loads, and its tool runs in a DBOS step."""
    calls: list[str] = []

    def refund_status() -> str:
        calls.append('called')
        return 'refund issued'

    def factory(ctx: RunContext[object]) -> Capability[object] | None:
        if ctx.run_step < 2:
            return None
        return Capability[object](id='refunds', description='Refund tools.', tools=[refund_status], defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('refund_status', {}, tool_call_id='status')])
        return ModelResponse(parts=[TextPart('done')])

    def ping() -> str:
        return 'pong'

    agent = Agent(
        FunctionModel(model_fn),
        name='dbos_per_step_capability',
        tools=[ping],
        capabilities=[DynamicCapability(factory, id='dyn', per_run_step=True), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Refund my order')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_agent()

    assert output == 'done'
    assert calls == ['called']
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert 'dbos_per_step_capability__dynamic_toolset__dyn.call_tool' in step_names


async def test_dbos_durability_routes_concurrent_calls_to_same_dynamic_operation(dbos: DBOS) -> None:
    """Concurrent invocations share one registration without sharing call-local routing state."""

    def factory(ctx: RunContext[str]) -> FunctionToolset[str]:
        def read_route() -> str:
            return ctx.deps

        return FunctionToolset([read_route])

    agent = Agent(
        TestModel(call_tools=['read_route']),
        deps_type=str,
        name='dbos_concurrent_dynamic',
        toolsets=[DynamicToolset(factory, id='routes')],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> list[str]:
        results = await asyncio.gather(agent.run('route', deps='left'), agent.run('route', deps='right'))
        return [result.output for result in results]

    assert await run_agent() == ['{"read_route":"left"}', '{"read_route":"right"}']


@pytest.mark.parametrize('variant', VARIANTS)
async def test_dbos_durability_parallel_calls_use_their_own_step_of_run_held_dynamic_toolset(
    dbos: DBOS, variant: Variant
) -> None:
    """Parallel tool-call units list and call their tools through the toolset prepared once for the step.

    A `per_run_step=False` `DynamicToolset` is resolved once per run and shared by every durable unit, as a
    non-durable run shares it. `FunctionModel` drives it rather than a cassette: the race is between the
    tool-call units, after the model response that requests both calls.
    """
    state = StepState()
    agent = parallel_calls_agent(f'dbos_parallel_run_held_dynamic_{variant}', variant, state, DBOSDurability())

    @DBOS.workflow(name=f'dbos_parallel_run_held_dynamic_workflow_{variant}')
    async def run_agent() -> str:
        return (await agent.run('go')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == 'done'
    assert state.listed.keys() == {'call-a', 'call-b'}
    assert state.called == state.listed
    assert len(set(state.listed.values())) == 1


async def test_dbos_durability_nested_agent_in_tool_routes_to_inner_registrations(dbos: DBOS) -> None:
    """A workflow-level function tool can run another durable agent without ambient registry routing."""

    def inner_factory(ctx: RunContext[str]) -> FunctionToolset[str]:
        def inner_route() -> str:
            return ctx.deps

        return FunctionToolset([inner_route])

    inner_agent = Agent(
        TestModel(call_tools=['inner_route']),
        deps_type=str,
        name='dbos_nested_inner',
        toolsets=[DynamicToolset(inner_factory, id='inner_routes')],
        capabilities=[DBOSDurability()],
    )

    async def run_inner() -> str:
        return (await inner_agent.run('route', deps='inner')).output

    outer_agent = Agent(
        TestModel(call_tools=['run_inner']),
        name='dbos_nested_outer',
        tools=[run_inner],
        capabilities=[DBOSDurability()],
    )

    wfid = str(uuid.uuid4())

    @DBOS.workflow()
    async def run_outer() -> str:
        return (await outer_agent.run('run nested')).output

    with SetWorkflowID(wfid):
        output = await run_outer()

    assert 'inner_route' in output
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert 'dbos_nested_inner__dynamic_toolset__inner_routes.get_tools' in step_names
    assert 'dbos_nested_inner__dynamic_toolset__inner_routes.call_tool' in step_names


@pytest.mark.parametrize('metadata', [{'dbos': False}, {'': False}])
async def test_dbos_durability_ignores_per_tool_metadata(dbos: DBOS, metadata: dict[str, Any]) -> None:
    """DBOS takes no per-tool config: tool metadata never opts a tool out of its step.

    DBOS registers a step once per name and its tool-call step names carry no tool name, so
    per-tool config can't be honored. Metadata that other engines read (`{'dbos': False}` would
    be an opt-out under Prefect/Temporal's `engine_spec.tool_config_key`) must leave the step in place --
    dropping it would both un-checkpoint the call and shift the recorded step sequence, breaking
    recovery of workflows recorded before this capability existed.

    The empty-string key is the same contract from the other side: an engine with no
    `engine_spec.tool_config_key` must not consult metadata at all, rather than reading key `''`.
    """
    calls: list[str] = []

    def opted_out_tool() -> str:
        calls.append('called')
        return 'dynamic result'

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        return Capability(tools=[Tool(opted_out_tool, metadata=metadata)])

    agent = Agent(
        TestModel(),
        name='dbos_metadata_ignored',
        capabilities=[DynamicCapability(factory, id='dyn'), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Call the tool')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_agent()

    assert output == '{"opted_out_tool":"dynamic result"}'
    assert calls == ['called']
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert 'dbos_metadata_ignored__dynamic_toolset__dyn.call_tool' in step_names


async def test_dbos_durability_mcp_tool_metadata_false_is_rejected(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """MCP tools perform I/O and cannot opt out of their durable DBOS step."""
    mcp_toolset = MCPToolset(
        FastMCPTransport(test_mcp_server),
        id='dbos_mcp_opt_out',
        init_timeout=READINESS_WAIT_TIMEOUT,
    )
    tool = ToolsetTool(
        toolset=mcp_toolset,
        tool_def=ToolDefinition(name='inline', metadata={'dbos': False}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    async def get_tools(ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        return {'inline': tool}

    monkeypatch.setattr(mcp_toolset, 'get_tools', get_tools)
    agent = Agent(
        TestModel(call_tools='all'),
        name='dbos_mcp_opt_out',
        toolsets=[mcp_toolset],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with pytest.raises(UserError, match='MCP tools perform I/O'):
        await run_agent()


def test_dbos_durability_dynamic_capability_requires_id(dbos: DBOS) -> None:
    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        # Construction raises before the factory can run.
        return Capability()  # pragma: no cover

    with pytest.raises(UserError, match=r"DynamicCapability\(\.\.\., id='user-tools'\)"):
        Agent(
            TestModel(),
            name='dbos_dynamic_capability_no_id',
            capabilities=[DynamicCapability(factory), DBOSDurability()],
        )


def test_dbos_durability_bare_capability_func_requires_explicit_wrapper(dbos: DBOS) -> None:
    """A bare `CapabilityFunc` in `capabilities=` is wrapped in an id-less `DynamicCapability`,
    so under durable execution it raises with a hint to wrap it explicitly."""

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        # Construction raises before the factory can run.
        return Capability()  # pragma: no cover

    with pytest.raises(UserError, match=r'wrap it explicitly'):
        Agent(
            TestModel(),
            name='dbos_bare_capability_func',
            capabilities=[factory, DBOSDurability()],
        )


async def test_dbos_durability_dynamic_capability_mcp_runs_in_steps(dbos: DBOS) -> None:
    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('celsius_to_fahrenheit', {'celsius': 0}, tool_call_id='call-1')])

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        return Capability(
            toolsets=[
                MCPToolset(
                    FastMCPTransport(test_mcp_server),
                    id='dynamic_mcp',
                    init_timeout=READINESS_WAIT_TIMEOUT,
                )
            ]
        )

    agent = Agent(
        FunctionModel(call_then_answer),
        name='dbos_dynamic_mcp',
        capabilities=[DynamicCapability(factory, id='dyn_mcp'), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Convert zero Celsius to Fahrenheit.')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_agent()

    assert output == 'done'
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert 'dbos_dynamic_mcp__dynamic_toolset__dyn_mcp.get_tools' in step_names
    assert 'dbos_dynamic_mcp__dynamic_toolset__dyn_mcp.call_tool' in step_names


async def test_dbos_durability_rejects_runtime_mcp_toolset(dbos: DBOS) -> None:
    """An `MCPToolset` added per-run is rejected: its I/O steps must be registered at construction."""
    agent = Agent(_durability_fn_model, name='durability_runtime_mcp', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run(
            'Hello',
            toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='runtime_mcp')],
        )

    with pytest.raises(UserError, match=r"MCPToolset 'runtime_mcp' cannot be added at runtime with DBOS"):
        await run_agent()


def test_dbos_durability_rejects_runtime_dynamic_toolset_sync(dbos: DBOS) -> None:
    """A `DynamicToolset` added per-run is rejected, on `run_sync` as well as `run`."""
    agent = Agent(_durability_fn_model, name='durability_runtime_dynamic', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    def run_agent() -> None:
        agent.run_sync('Hello', toolsets=[DynamicToolset(lambda _: FunctionToolset(), id='runtime_dynamic')])

    with pytest.raises(
        UserError,
        match=r"DynamicToolset 'runtime_dynamic' cannot be added at runtime with DBOS",
    ):
        run_agent()


async def test_dbos_durability_rejects_runtime_mcp_toolset_in_iter(dbos: DBOS) -> None:
    """`agent.iter(toolsets=...)` inside a user workflow is guarded like `run(toolsets=...)`.

    The rejection lives in run setup (`get_wrapper_toolset`), which every entry point routes
    through so `iter` inside a workflow cannot execute the MCP toolset's I/O un-checkpointed.
    """
    agent = Agent(_durability_fn_model, name='durability_runtime_mcp_iter', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        async with agent.iter(
            'Hello',
            toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='iter_mcp')],
        ):
            # Run setup raises before any node runs.
            pass  # pragma: no cover

    with pytest.raises(UserError, match=r"MCPToolset 'iter_mcp' cannot be added at runtime with DBOS"):
        await run_agent()


def _per_run_dynamic_factory(ctx: RunContext[Any]) -> FunctionToolset[Any]:
    return FunctionToolset()


async def test_per_run_capability_contributing_executing_toolset_still_rejected_inside_workflow(dbos: DBOS) -> None:
    """A per-run capability that contributes an executing toolset remains unsupported."""
    agent = Agent(_durability_fn_model, name='durability_per_run_cap_toolset', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_with_toolset_capability() -> None:
        await agent.run('Hello', capabilities=[Toolset(DynamicToolset(_per_run_dynamic_factory, id='per_run_dynamic'))])

    with workflow_raises(
        UserError,
        snapshot(
            "Capabilities added per-run inside a DBOS workflow are not supported: Toolset. DBOS registers durable steps when a capability is bound to the agent, before the workflow starts. A capability added per-run therefore has no registered durable steps for the toolsets it contributes or its own `@durable_operation` methods. A per-run capability that wraps the run's toolsets (`get_wrapper_toolset`) is refused because its wrapper runs outside the durable wrapping, and one that supplies a workspace (`get_workspace`) because units rebuild it from the agent's own capabilities. One that chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`) is refused too, because only the model ID reaches the model request step, so it would be bypassed there. Only capabilities that need nothing registered (hooks, instructions, settings or non-executing toolsets) can be added per-run; attach the rest at agent construction time so `DBOSDurability.for_agent()` can register their durable steps."
        ),
    ):
        await run_with_toolset_capability()


class _PerRunWrapperAddsToolset(AbstractCapability[Any]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:  # pragma: no cover
        return CombinedToolset([toolset, DynamicToolset(_per_run_dynamic_factory, id='wrapper_added')])


async def test_per_run_capability_wrapping_toolsets_rejected_inside_workflow(dbos: DBOS) -> None:
    """A per-run `get_wrapper_toolset` wraps outside the durability capability, so it's refused."""
    agent = Agent(_durability_fn_model, name='durability_per_run_wrapper_toolset', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_with_wrapper_capability() -> None:
        await agent.run('Hello', capabilities=[_PerRunWrapperAddsToolset()])

    with pytest.raises(UserError, match='not supported: _PerRunWrapperAddsToolset'):
        await run_with_wrapper_capability()


async def test_per_run_workspace_capability_rejected_inside_workflow(dbos: DBOS, tmp_path: Path) -> None:
    """A per-run workspace policy would be lost in steps, which rebuild the workspace from the agent's capabilities."""
    agent = Agent(
        _durability_fn_model,
        name='durability_per_run_workspace',
        capabilities=[LocalWorkspace(str(tmp_path)), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_with_read_only_workspace() -> None:
        await agent.run(
            'Hello',
            workspace=LocalWorkspaceBackend(str(tmp_path)),
            capabilities=[LocalWorkspace(str(tmp_path), read_only=True)],
        )

    with pytest.raises(UserError, match='not supported: LocalWorkspace'):
        await run_with_read_only_workspace()


async def test_per_run_capability_sharing_the_durability_branch_id_rejected_inside_workflow(dbos: DBOS) -> None:
    """A per-run capability under the `id` of the branch holding durability would replace it, dropping durability."""
    agent = Agent(
        _durability_fn_model,
        name='durability_per_run_id_collision',
        capabilities=[WrapperCapability(wrapped=DBOSDurability(), id='shared')],
    )

    @DBOS.workflow()
    async def run_with_colliding_capability() -> None:
        await agent.run('Hello', capabilities=[WrapperCapability(wrapped=Hooks(), id='shared')])

    with pytest.raises(
        UserError, match="would replace the agent capability holding `DBOSDurability` under the same `id`: 'shared'"
    ):
        await run_with_colliding_capability()


class _CustomExecutingToolset(AbstractToolset[Any]):
    """A custom executing toolset the runtime-toolset guard has no kind for."""

    @property
    def id(self) -> str | None:  # pragma: no cover
        return 'custom_executing'

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:  # pragma: no cover
        return {}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:  # pragma: no cover
        return None


def _per_run_function_toolset() -> FunctionToolset[Any]:
    toolset = FunctionToolset[Any](id='per_run_function')

    @toolset.tool_plain
    def per_run_tool() -> str:  # pragma: no cover
        return 'ran inline'

    return toolset


@pytest.mark.parametrize(
    'toolset_factory',
    [
        pytest.param(_per_run_function_toolset, id='function-toolset'),
        pytest.param(_CustomExecutingToolset, id='custom-toolset'),
    ],
)
async def test_per_run_capability_with_executing_toolset_rejected_inside_workflow(
    dbos: DBOS, toolset_factory: Callable[[], AbstractToolset[Any]]
) -> None:
    """Per-run capability toolsets are default-deny: only known non-executing leaves are allowed.

    A `FunctionToolset` is refused even though DBOS runs function tools inline, and so is a custom toolset the
    runtime-toolset guard doesn't know.
    """
    agent = Agent(_durability_fn_model, name='durability_per_run_executing_toolset', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_with_toolset_capability() -> None:
        await agent.run('Hello', capabilities=[Toolset(toolset_factory())])

    with pytest.raises(UserError, match='Capabilities added per-run inside a DBOS workflow are not supported: Toolset'):
        await run_with_toolset_capability()


class _CustomNonExecutingToolset(AbstractToolset[Any]):
    """A custom toolset that leaves its tools to be run elsewhere, like `ExternalToolset`."""

    _executes_tools = False

    @property
    def id(self) -> str | None:
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        return {}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:  # pragma: no cover
        return None


async def test_per_run_capability_with_custom_non_executing_toolset_allowed_inside_workflow(dbos: DBOS) -> None:
    """A toolset class that opts out with `_executes_tools = False` can come from a per-run capability."""
    assert AbstractToolset._executes_tools  # pyright: ignore[reportPrivateUsage]
    assert _CustomExecutingToolset._executes_tools  # pyright: ignore[reportPrivateUsage]

    agent = Agent(
        _durability_fn_model, name='durability_per_run_non_executing_toolset', capabilities=[DBOSDurability()]
    )
    toolset = _CustomNonExecutingToolset()
    assert toolset.id is None

    @DBOS.workflow()
    async def run_with_toolset_capability() -> str:
        return (await agent.run('Hello', capabilities=[Toolset(toolset)])).output

    assert await run_with_toolset_capability() == snapshot('Echo: Hello')


async def test_per_run_hooks_only_capability_allowed_inside_workflow(dbos: DBOS) -> None:
    class _HooksOnlyInstrumentation(Instrumentation):
        def durable_traits(self) -> DurableTraits:
            return DurableTraits()

    agent = Agent(_durability_fn_model, name='durability_per_run_hooks_only', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_with_hooks_only() -> str:
        return (await agent.run('Hello', capabilities=[_HooksOnlyInstrumentation(InstrumentationSettings())])).output

    assert await run_with_hooks_only() == snapshot('Echo: Hello')


async def test_per_run_wrapper_of_a_safe_capability_is_refused_for_its_own_toolset(dbos: DBOS) -> None:
    """A wrapper doesn't inherit `safe_at_runtime` from what it wraps, so its own toolset is still checked."""

    class AddsTools(WrapperCapability[object]):
        def get_toolset(self) -> FunctionToolset[object]:
            return FunctionToolset[object](id='adds_tools')

    agent = Agent(_durability_fn_model, name='durability_per_run_wrapper', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_with_wrapper() -> str:
        wrapper = AddsTools(wrapped=Instrumentation(InstrumentationSettings()))
        return (await agent.run('Hello', capabilities=[wrapper])).output

    with pytest.raises(UserError, match='not supported: AddsTools'):
        await run_with_wrapper()


async def test_dbos_durability_allows_per_run_capabilities_outside_workflow(dbos: DBOS) -> None:
    """Outside a workflow the capability is transparent, so per-run capabilities are fine."""
    agent = Agent(_durability_fn_model, name='durability_per_run_cap_outside', capabilities=[DBOSDurability()])
    result = await agent.run('Hello', capabilities=[Toolset(FunctionToolset(id='per_run_fn'))])
    assert result.output == snapshot('Echo: Hello')


async def test_dbos_durability_override_capabilities_keeps_the_registered_steps(
    dbos: DBOS, caplog: pytest.LogCaptureFixture
) -> None:
    """Stacking onto `root_capability.capabilities` keeps the bound `DBOSDurability` instead of re-binding it.

    Re-binding would register the agent's steps with DBOS a second time, under the same names.
    """
    agent = Agent(_durability_fn_model, name='durability_override_stack', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    dbos_logger = logging.getLogger('dbos')
    dbos_logger.addHandler(caplog.handler)
    try:
        with agent.override(
            capabilities=[*agent.root_capability.capabilities, Instrumentation(InstrumentationSettings())]
        ):
            wfid = str(uuid.uuid4())
            with SetWorkflowID(wfid):
                output = await run_agent()
    finally:
        dbos_logger.removeHandler(caplog.handler)

    assert output == snapshot('Echo: Hello')
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)] == snapshot(
        ['durability_override_stack__model.request']
    )
    assert not [record for record in caplog.records if 'Duplicate registration' in record.getMessage()]


class _OverrideAddedOperation(AbstractCapability[object]):
    id = 'override_added_operation'

    def __init__(self) -> None:
        self.calls = 0

    async def before_run(self, ctx: RunContext[object]) -> None:
        await self._count(ctx)

    @durable_operation('count')
    async def _count(self, ctx: RunContext[object]) -> None:
        self.calls += 1


@dataclass
class _ChecksTheResponseDurably(AbstractCapability[object]):
    """Rewrites the model's response from an `after_model_request` that runs as a durable step."""

    @durable_operation('after_model_request')
    async def after_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        return replace(response, parts=[TextPart(f'Checked: {response.text}')])


@dataclass
class _HandsOnTheResponseDurably(AbstractCapability[object]):
    """Hands the model's response on unchanged from an `after_model_request` that runs as a durable step."""

    @durable_operation('after_model_request')
    async def after_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        return response


@dataclass
class _UnannotatedChecksTheResponseDurably(AbstractCapability[object]):
    """A durable `after_model_request` override that doesn't annotate what it returns."""

    @durable_operation('after_model_request')
    async def after_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
    ):
        return replace(response, parts=[TextPart(f'Checked: {response.text}')])


@durable_operation('after_model_request')
async def _check_the_response(
    self: AbstractCapability[object],
    ctx: RunContext[object],
    *,
    request_context: ModelRequestContext,
    response: ModelResponse,
):
    return replace(response, parts=[TextPart(f'Checked: {response.text}')])


@dataclass
class _AliasedChecksTheResponseDurably(AbstractCapability[object]):
    """An unannotated durable `after_model_request` override written under another name and set as the hook."""

    after_model_request = _check_the_response


@pytest.mark.parametrize('capability', [_UnannotatedChecksTheResponseDurably, _AliasedChecksTheResponseDurably])
async def test_dbos_durability_an_unannotated_durable_after_model_request_returns_its_response(
    dbos: DBOS, capability: type[_UnannotatedChecksTheResponseDurably | _AliasedChecksTheResponseDurably]
) -> None:
    """An override returns what the hook it overrides returns, so that, not its own annotation, decides how it's sent."""
    agent = Agent(
        _durability_fn_model,
        name=f'durability_unannotated_after_model_request_{capability.__name__.lower()}',
        capabilities=[capability(id='unannotated_after'), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == 'Checked: Echo: Hello'


async def test_dbos_durability_a_durable_after_model_request_returns_its_response(dbos: DBOS) -> None:
    """The step takes the request context but returns a response, which comes back as the response."""
    agent = Agent(
        _durability_fn_model,
        name='durability_after_model_request_rewrites',
        capabilities=[_ChecksTheResponseDurably(id='checks_the_response'), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == snapshot('Checked: Echo: Hello')


async def test_dbos_durability_a_lowered_durable_after_model_request_can_hand_on_the_response(dbos: DBOS) -> None:
    """A capability below operator authority whose durable `after_model_request` hands the response on unchanged."""
    capability = _HandsOnTheResponseDurably(id='hands_on_the_response').with_authority('user')
    agent = Agent(
        _durability_fn_model,
        name='durability_after_model_request_hands_on',
        capabilities=[capability, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == snapshot('Echo: Hello')


async def test_dbos_durability_override_capabilities_follow_the_per_run_rules(dbos: DBOS) -> None:
    """A capability an override adds has no registered steps, so inside a workflow it is refused like a per-run one."""
    agent = Agent(_durability_fn_model, name='durability_override_added', capabilities=[DBOSDurability()])
    added = _OverrideAddedOperation()

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('Hello')

    with agent.override(capabilities=[*agent.root_capability.capabilities, added]):
        result = await agent.run('Hello')
        assert result.output == snapshot('Echo: Hello')
        assert added.calls == 1

        with workflow_raises(
            UserError,
            snapshot(
                "Capabilities added per-run inside a DBOS workflow are not supported: _OverrideAddedOperation. DBOS registers durable steps when a capability is bound to the agent, before the workflow starts. A capability added per-run therefore has no registered durable steps for the toolsets it contributes or its own `@durable_operation` methods. A per-run capability that wraps the run's toolsets (`get_wrapper_toolset`) is refused because its wrapper runs outside the durable wrapping, and one that supplies a workspace (`get_workspace`) because units rebuild it from the agent's own capabilities. One that chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`) is refused too, because only the model ID reaches the model request step, so it would be bypassed there. Only capabilities that need nothing registered (hooks, instructions, settings or non-executing toolsets) can be added per-run; attach the rest at agent construction time so `DBOSDurability.for_agent()` can register their durable steps."
            ),
        ):
            await run_agent()
    assert added.calls == 1


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in REBIND_CASES])
async def test_dbos_durability_override_capabilities_refuses_a_list_that_would_bind_it_again(
    dbos: DBOS, caplog: pytest.LogCaptureFixture, case: RebindCase
) -> None:
    """The bound `DBOSDurability` held other than by an item of `root_capability.capabilities` is refused unbound.

    Nested in a new container, wrapped again, or taken from `from_agent()` out of its wrapper, it would go through
    `for_agent` again and register the agent's steps with DBOS a second time, under the same names.
    """
    durability = DBOSDurability()
    agent = Agent(
        _durability_fn_model,
        name=f'durability_override_{case.id}',
        capabilities=[WrapperCapability(wrapped=durability) if case.wrap_durability else durability],
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None
    capabilities = case.capabilities(agent, bound)

    dbos_logger = logging.getLogger('dbos')
    dbos_logger.addHandler(caplog.handler)
    try:
        with pytest.raises(UserError, match='must keep, unchanged, the item'):
            with agent.override(capabilities=capabilities):
                pass
    finally:
        dbos_logger.removeHandler(caplog.handler)

    assert not [record for record in caplog.records if 'Duplicate registration' in record.getMessage()]


async def test_dbos_durability_override_capabilities_entered_inside_a_workflow(dbos: DBOS) -> None:
    """An override entered inside a workflow follows the per-run rules there, as one carried in from outside does.

    A list of just the bound `DBOSDurability` and `Instrumentation` runs: the auto-injected capabilities the override
    builds afresh for a list without them are infrastructure, not additions. A `Toolset` with an executing toolset
    the list supplies itself is an addition, refused like `run(capabilities=[Toolset(...)])`.
    """
    agent = Agent(
        TestModel(custom_output_text='Echo: Hello'), name='durability_override_inside', capabilities=[DBOSDurability()]
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None

    events: list[str] = []

    @agent.on_event
    async def record(ctx: RunContext[None], event: AgentStreamEvent) -> None:
        events.append(event.event_kind)

    @DBOS.workflow()
    async def run_with_instrumentation() -> str:
        with agent.override(capabilities=[bound, Instrumentation(InstrumentationSettings())]):
            return (await agent.run('Hello')).output

    @DBOS.workflow()
    async def run_with_operation() -> None:
        with agent.override(capabilities=[*agent.root_capability.capabilities, _OverrideAddedOperation()]):
            await agent.run('Hello')

    @DBOS.workflow()
    async def run_with_function_toolset() -> None:
        with agent.override(capabilities=[bound, Toolset(_per_run_function_toolset())]):
            await agent.run('Hello')

    assert await run_with_instrumentation() == snapshot('Echo: Hello')
    assert events
    with workflow_raises(
        UserError,
        snapshot(
            "Capabilities added per-run inside a DBOS workflow are not supported: _OverrideAddedOperation. DBOS registers durable steps when a capability is bound to the agent, before the workflow starts. A capability added per-run therefore has no registered durable steps for the toolsets it contributes or its own `@durable_operation` methods. A per-run capability that wraps the run's toolsets (`get_wrapper_toolset`) is refused because its wrapper runs outside the durable wrapping, and one that supplies a workspace (`get_workspace`) because units rebuild it from the agent's own capabilities. One that chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`) is refused too, because only the model ID reaches the model request step, so it would be bypassed there. Only capabilities that need nothing registered (hooks, instructions, settings or non-executing toolsets) can be added per-run; attach the rest at agent construction time so `DBOSDurability.for_agent()` can register their durable steps."
        ),
    ):
        await run_with_operation()
    with workflow_raises(
        UserError,
        snapshot(
            "Capabilities added per-run inside a DBOS workflow are not supported: Toolset. DBOS registers durable steps when a capability is bound to the agent, before the workflow starts. A capability added per-run therefore has no registered durable steps for the toolsets it contributes or its own `@durable_operation` methods. A per-run capability that wraps the run's toolsets (`get_wrapper_toolset`) is refused because its wrapper runs outside the durable wrapping, and one that supplies a workspace (`get_workspace`) because units rebuild it from the agent's own capabilities. One that chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`) is refused too, because only the model ID reaches the model request step, so it would be bypassed there. Only capabilities that need nothing registered (hooks, instructions, settings or non-executing toolsets) can be added per-run; attach the rest at agent construction time so `DBOSDurability.for_agent()` can register their durable steps."
        ),
    ):
        await run_with_function_toolset()


async def test_dbos_durability_nested_override_built_from_effective_root_capability(dbos: DBOS) -> None:
    """A nested override built from `effective_root_capability.capabilities` that adds nothing runs in a workflow.

    The outer list leaves out the agent's auto-injected capabilities, so the outer override builds them afresh. The
    nested list passes them through from the outer tree, and they stay infrastructure rather than additions that
    would be refused like `run(capabilities=[ToolSearch()])`.
    """
    agent = Agent(
        TestModel(custom_output_text='Echo: Hello'), name='durability_override_nested', capabilities=[DBOSDurability()]
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None

    @DBOS.workflow()
    async def run_nested() -> str:
        with agent.override(capabilities=[*agent.effective_root_capability.capabilities]):
            return (await agent.run('Hello')).output

    with agent.override(capabilities=[bound]):
        assert await run_nested() == snapshot('Echo: Hello')


@pytest.mark.parametrize('kind', ['mcp', 'dynamic'])
async def test_dbos_durability_rejects_overridden_executing_toolsets(dbos: DBOS, kind: str) -> None:
    toolsets = {
        'mcp': MCPToolset(FastMCPTransport(test_mcp_server), id='override_mcp'),
        'dynamic': DynamicToolset(_per_run_dynamic_factory, id='override_dynamic'),
    }
    agent = Agent(_durability_fn_model, name=f'durability_override_{kind}', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        with agent.override(toolsets=[toolsets[kind]]):
            await agent.run('Hello')

    with pytest.raises(UserError, match=r'cannot be added at runtime .*`override'):
        await run_agent()


async def test_dbos_durability_allows_overridden_function_toolset(dbos: DBOS) -> None:
    calls: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('override_tool', {}, tool_call_id='call-1')])

    def override_tool() -> str:
        calls.append('override_tool')
        return 'ok'

    agent = Agent(FunctionModel(model_fn), name='durability_override_function', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> str:
        with agent.override(toolsets=[FunctionToolset([override_tool], id='override_fn')]):
            return (await agent.run('Hello')).output

    assert await run_agent() == 'done'
    assert calls == ['override_tool']


async def test_dbos_durability_rejects_runtime_toolset_reusing_registered_id(dbos: DBOS) -> None:
    agent = Agent(
        _durability_fn_model,
        name='durability_runtime_id_collision',
        toolsets=[DynamicToolset(_per_run_dynamic_factory, id='shared')],
        capabilities=[DBOSDurability()],
    )
    colliding = FunctionToolset[Any](id='shared')
    message = "A toolset added at run time has the same `id` 'shared' as one the agent was constructed with"

    @DBOS.workflow()
    async def run_with_override() -> None:
        with agent.override(toolsets=[colliding]):
            await agent.run('Hello')

    with pytest.raises(UserError, match=message):
        await run_with_override()

    # Outside a workflow the capability is transparent: there is no durable unit to dispatch to, so
    # the toolset that actually arrived is used as-is rather than the run being rejected.
    assert await agent.run('Hello', toolsets=[colliding]) is not None


async def test_dbos_durability_rejects_duplicate_toolset_id(dbos: DBOS) -> None:
    """Two distinct MCP toolsets under one `id` are rejected at binding time.

    The registry maps `id` → step wrapper, so a duplicate would silently replace the first
    entry and route both toolsets' calls through the last one's steps.
    """
    with pytest.raises(UserError, match="Two toolsets have the same `id` 'dup'"):
        Agent(
            _durability_fn_model,
            name='durability_dup_mcp',
            toolsets=[
                MCPToolset(FastMCPTransport(test_mcp_server), id='dup'),
                MCPToolset(FastMCPTransport(test_mcp_server), id='dup'),
            ],
            capabilities=[DBOSDurability()],
        )


async def test_dbos_durability_same_toolset_instance_reused(dbos: DBOS) -> None:
    """The same MCP toolset instance appearing twice maps to one wrapper, not an `id` conflict."""
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='shared_mcp')
    agent = Agent(
        _durability_fn_model,
        name='durability_shared_mcp',
        toolsets=[mcp_toolset, mcp_toolset],
        capabilities=[DBOSDurability()],
    )
    bound = DBOSDurability.from_agent(agent)
    assert bound is not None
    assert list(bound._toolsets_by_id) == ['shared_mcp']  # pyright: ignore[reportPrivateUsage]


# --- Continuation chains (suspended → complete) run one step per segment ---
#
# When a model suspends a turn (Anthropic `pause_turn`, OpenAI background mode), the
# continuation loop in the innermost `model_request`/`model_request_stream` helpers runs
# workflow-side under `DBOSDurability`, dispatching each segment through its own model
# request step. These tests use a scripted model (no cassettes: `FunctionModel` can't emit
# suspended streaming segments, and VCR matchers wouldn't pin the chain shape).


async def test_dbos_durability_continuation_chain_in_workflow(dbos: DBOS) -> None:
    """A suspended → complete chain resolves across per-segment DBOS steps, as one merged response.

    Usage is counted once (a continuation isn't a separate request step), and the workflow
    record shows one model-request step per segment.
    """
    model = ScriptedContinuationModel(
        responses=[
            scripted_response(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4),
        ]
    )
    agent = Agent(model, name='durability_continuation', capabilities=[DBOSDurability()])

    results: list[AgentRunResult[str]] = []

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()

    assert output == 'The answer is 42.'
    result = results[0]
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert [part.content for part in response.parts if isinstance(part, TextPart)] == ['The answer ', 'is 42.']
    assert result.usage.requests == 1
    assert result.usage.input_tokens == 8
    assert result.usage.output_tokens == 6
    # Each segment ran in its own durable boundary: two model calls, two steps.
    assert model.request_calls == 2
    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names.count('durability_continuation__model.request') == 2


async def test_dbos_durability_continuation_usage_limit_cancels_suspended(dbos: DBOS) -> None:
    """A usage limit tripped between segments cancels the live suspended job in its own step.

    The continuation loop runs workflow-side and checks the limit as each segment merges;
    the provider teardown of the abandoned server-side job is I/O, so it crosses the
    boundary through the dedicated cancellation step, and the error surfaces to workflow
    code with its real type.
    """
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
    agent = Agent(model, name='durability_continuation_usage_limit', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('go', usage_limits=UsageLimits(total_tokens_limit=20))

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
            await run_agent()

    assert model.request_calls == 2
    # The over-budget merge was still suspended, so the live job was cancelled before raising.
    assert [cancelled.provider_response_id for cancelled in model.cancelled] == ['cont2']
    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names.count('durability_continuation_usage_limit__model.request') == 2
    assert step_names.count('durability_continuation_usage_limit__model.cancel_suspended_response') == 1


async def test_dbos_cancellation_rejects_enqueue(dbos: DBOS) -> None:
    enqueue_rejected = False

    class EnqueueOnCancelModel(ScriptedContinuationModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            nonlocal enqueue_rejected
            ctx = get_current_run_context()
            assert ctx is not None
            with pytest.raises(UserError, match='enqueued messages would be dropped'):
                ctx.enqueue('later')
            enqueue_rejected = True

    model = EnqueueOnCancelModel(
        responses=[
            scripted_response(
                texts=['still going'],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=10,
                output_tokens=5,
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
    agent = Agent(model, name='dbos_cancel_enqueue', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('continue', usage_limits=UsageLimits(total_tokens_limit=50))

    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        await run_agent()
    assert enqueue_rejected


async def test_dbos_durability_streaming_continuation_chain_in_workflow(dbos: DBOS) -> None:
    """A streamed suspended → complete chain is stitched across per-segment DBOS steps.

    `ProcessEventStream` receives each segment's final response in workflow code, one event per
    part, and the final response merges both segments' text with usage summed once.
    """
    model = ScriptedContinuationModel(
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

    events_received: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_received.append(event)

    agent = Agent(
        model,
        name='durability_continuation_stream',
        capabilities=[ProcessEventStream(handler), DBOSDurability()],
    )

    results: list[AgentRunResult[str]] = []

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()

    assert output == 'The answer is 42.'
    result = results[0]
    assert result.usage.requests == 1
    assert result.usage.input_tokens == 8
    assert result.usage.output_tokens == 6
    indices = [
        (type(event).__name__, event.index)
        for event in events_received
        if isinstance(event, (PartStartEvent, PartDeltaEvent))
    ]
    assert indices == snapshot([('PartStartEvent', 0), ('PartStartEvent', 1)])
    assert model.request_stream_calls == 2
    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names.count('durability_continuation_stream__model.request_stream') == 2


async def test_dbos_durability_continuation_resume_from_history(dbos: DBOS) -> None:
    """A suspended history tail crosses the first DBOS step boundary.

    The workflow-side continuation loop passes the tail as the last request message.
    """
    model = ScriptedContinuationModel(
        responses=[scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4)]
    )
    agent = Agent(model, name='durability_continuation_resume', capabilities=[DBOSDurability()])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        scripted_response(
            texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
        ),
    ]

    results: list[AgentRunResult[str]] = []

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run(message_history=history)
        results.append(result)
        return result.output

    output = await run_durable_agent()

    assert output == 'The answer is 42.'
    result = results[0]
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert [part.content for part in response.parts if isinstance(part, TextPart)] == ['The answer ', 'is 42.']
    # The suspended response's 5 + 2 tokens were counted by the run that produced it, so this run counts only
    # the continuation it requested; the completed response in history still reports the whole turn.
    assert result.usage.requests == 1
    assert (result.usage.input_tokens, result.usage.output_tokens) == (3, 4)
    assert (response.usage.input_tokens, response.usage.output_tokens) == (8, 6)
    # The continuation request ran inside the boundary — the seed wasn't re-generated.
    assert model.request_calls == 1


async def test_dbos_durability_batch_model_in_workflow(dbos: DBOS) -> None:
    """`BatchModelRequests` works under `DBOSDurability` through the continuation loop alone.

    The submitting request and every later batch check each run as their own model-request
    step, with the batching model's `continuation_delay` waits between them in workflow code. The
    suspended response is replaced by each check and then by the decoded result, so the run
    ends with one complete response counted as one request.
    """
    wrapped = SlowBatchTestModel(pending_checks=2)
    agent = Agent(
        wrapped,
        name='durability_batch',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    results: list[AgentRunResult[str]] = []

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()

    assert output == 'success (no tool calls)'
    result = results[0]
    assert [type(message).__name__ for message in result.all_messages()] == ['ModelRequest', 'ModelResponse']
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert result.usage.requests == 1
    assert len(wrapped.created) == 1
    # Two checks find the batch in progress, the third finds it ended.
    assert wrapped.status_checks == 3
    # One step submits the request, then one step per check.
    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names.count('durability_batch__model.request') == 4
    # The waits between checks are durable sleep steps.
    assert step_names.count('DBOS.sleep') == 3


class _ScopedModel(WrapperModel):
    """Records being entered and exited, and whether it was entered when it served a request."""

    def __init__(self, wrapped: Model, events: list[object]) -> None:
        super().__init__(wrapped)
        self.events = events
        self.entered = False

    async def __aenter__(self) -> _ScopedModel:
        self.events.append('enter')
        self.entered = True
        return await super().__aenter__()

    async def __aexit__(self, *args: Any) -> bool | None:
        self.events.append('exit')
        self.entered = False
        return await super().__aexit__(*args)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.events.append(('request', self.entered))
        return await super().request(messages, model_settings, model_request_parameters)


@dataclass
class _Scoped(AbstractCapability[Any]):
    events: list[object]

    def get_wrapper_model(self, model: Model) -> Model | None:
        return _ScopedModel(model, self.events)


async def test_dbos_durability_enters_a_capabilitys_model_wrapper_around_each_request_step(dbos: DBOS) -> None:
    """The step that sends the request enters the wrapper; the workflow's copy only answers questions."""
    events: list[object] = []
    agent = Agent(TestModel(), name='durability_scoped_wrapper', capabilities=[_Scoped(events), DBOSDurability()])

    @agent.tool_plain
    def get_city() -> str:
        return 'Paris'

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Where?')).output

    with SetWorkflowID(str(uuid.uuid4())):
        await run_durable_agent()
    assert events == ['enter', ('request', True), 'exit', 'enter', ('request', True), 'exit']


async def test_dbos_durability_batch_model_streams_its_result_to_an_event_stream_handler(dbos: DBOS) -> None:
    """A streamed request waits for its batch in its steps as `request` does, then streams the result's events."""
    wrapped = SlowBatchTestModel(pending_checks=2)
    events: list[AgentStreamEvent] = []

    async def handle(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    agent = Agent(
        wrapped,
        name='durability_batch_stream',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('go', event_stream_handler=handle)).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        assert await run_durable_agent() == 'success (no tool calls)'

    assert [event.part for event in events if isinstance(event, PartStartEvent)] == [
        TextPart(content='success (no tool calls)')
    ]
    assert (len(wrapped.created), wrapped.status_checks) == (1, 3)
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps].count('DBOS.sleep') == 3


async def test_dbos_durability_batch_model_resume_from_history(dbos: DBOS) -> None:
    """A run resumed from history ending in a pending batch response waits for that same batch.

    The pending response crosses the step boundary as the last request message, so each step
    checks the batch it records instead of submitting the request again.
    """
    wrapped = SlowBatchTestModel(pending_checks=1)
    # A request batched before the run, for example by another process.
    batch_model = BatchPool(**FAST_BATCH_SETTINGS).wrap(wrapped)
    agent = Agent(
        wrapped,
        name='durability_batch_resume',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    request = ModelRequest(parts=[UserPromptPart(content='go')])
    pending = await batch_model.request([request], None, ModelRequestParameters())
    assert pending.state == 'suspended'
    assert len(wrapped.created) == 1

    results: list[AgentRunResult[str]] = []

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run(message_history=[request, pending])
        results.append(result)
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()

    assert output == 'success (no tool calls)'
    response = results[0].all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    # No second batch: both steps checked the batch the history recorded.
    assert len(wrapped.created) == 1
    assert wrapped.status_checks == 2
    steps = await dbos.list_workflow_steps_async(wfid)
    step_names = [step['function_name'] for step in steps]
    assert step_names.count('durability_batch_resume__model.request') == 2


async def test_dbos_durability_batch_model_withdraws_a_pending_response_a_hook_rejects(dbos: DBOS) -> None:
    """A pending batch request a hook rejects is withdrawn through a cancellation step, which cancels its batch."""
    wrapped = SlowBatchTestModel(pending_checks=10**6)

    @dataclass
    class RejectPendingOnce(AbstractCapability[object]):
        rejected: bool = False

        async def after_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if response.state == 'suspended' and not self.rejected:
                self.rejected = True
                raise ModelRetry('Not this one.')
            return response

    agent = Agent(
        wrapped,
        name='durability_batch_reject',
        output_type=[str, PendingModelResponse],
        capabilities=[RejectPendingOnce(), BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> bool:
        result = await agent.run('go')
        return isinstance(result.output, PendingModelResponse)

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_durable_agent()

    assert len(wrapped.created) == 2
    assert wrapped.canceled == [wrapped.created[0].id]


@pytest.mark.parametrize('stream', [False, True], ids=['request', 'request_stream'])
async def test_dbos_durability_batch_model_withdraws_a_pending_response_whose_wrapper_fails_to_exit(
    dbos: DBOS, stream: bool
) -> None:
    """A step whose capability wrapper fails to close after the request returned withdraws the pending request."""
    wrapped = SlowBatchTestModel(pending_checks=10**6)

    class FailingExit(WrapperModel):
        async def __aexit__(self, *args: Any) -> bool | None:
            await super().__aexit__(*args)
            raise RuntimeError('teardown failed')

        @asynccontextmanager
        async def request_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[StreamedResponse]:
            async with super().request_stream(*args, **kwargs) as streamed:
                yield streamed
            raise RuntimeError('teardown failed')

    @dataclass
    class WrapWithFailingExit(AbstractCapability[object]):
        def get_wrapper_model(self, model: Model) -> Model | None:
            return FailingExit(model)

    agent = Agent(
        wrapped,
        name='durability_batch_failing_exit',
        output_type=[str, PendingModelResponse],
        capabilities=[WrapWithFailingExit(), BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    async def handle_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    @DBOS.workflow()
    async def run_durable_agent() -> None:
        await agent.run('go', event_stream_handler=handle_events if stream else None)

    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(RuntimeError, match='teardown failed'):
        await run_durable_agent()

    assert len(wrapped.created) == 1
    assert wrapped.canceled == [wrapped.created[0].id]


async def test_dbos_durability_leaves_a_non_batch_suspended_response_running_when_its_wrapper_fails_to_exit(
    dbos: DBOS,
) -> None:
    """A step whose wrapper fails to close leaves another model's suspended job running, as the core would."""
    model = ScriptedContinuationModel(
        responses=[
            scripted_response(
                texts=['Working'], state='suspended', provider_response_id='job', input_tokens=1, output_tokens=1
            )
        ]
    )

    class FailingExit(WrapperModel):
        async def __aexit__(self, *args: Any) -> bool | None:
            await super().__aexit__(*args)
            raise RuntimeError('teardown failed')

    @dataclass
    class WrapWithFailingExit(AbstractCapability[object]):
        def get_wrapper_model(self, model: Model) -> Model | None:
            return FailingExit(model)

    agent = Agent(
        model,
        name='durability_suspended_failing_exit',
        capabilities=[WrapWithFailingExit(), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> None:
        await agent.run('go')

    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(RuntimeError, match='teardown failed'):
        await run_durable_agent()

    assert model.request_calls == 1
    assert model.cancelled == []


async def test_dbos_durability_batch_model_recovery_does_not_submit_again(dbos: DBOS) -> None:
    """Re-executing the workflow, as recovery does, replays the recorded submission and checks instead of repeating them."""
    wrapped = SlowBatchTestModel(pending_checks=1)
    agent = Agent(
        wrapped,
        name='durability_batch_recovery',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('go')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()
    assert (len(wrapped.created), wrapped.status_checks) == (1, 2)

    steps = await dbos.list_workflow_steps_async(wfid)
    handle = await DBOS.fork_workflow_async(wfid, len(steps))
    assert await handle.get_result() == output
    # The fork runs the last step, the check that found the batch ended, again: as every request waiting on the batch
    # had read its results, they're no longer cached, so the check asks the provider again.
    assert (len(wrapped.created), wrapped.status_checks) == (1, 3)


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
        ]
    )


async def test_dbos_durability_continuation_delay_is_a_durable_sleep(dbos: DBOS) -> None:
    """The wait before re-polling a suspended segment is a recorded `DBOS.sleep` step.

    Recovery then skips a completed wait instead of sleeping it again.
    """
    agent = Agent(_delayed_continuation_model(), name='durability_continuation_delay', capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output = await run_durable_agent()

    assert output == 'The answer is 42.'
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == [
        'durability_continuation_delay__model.request',
        'DBOS.sleep',
        'durability_continuation_delay__model.request',
    ]


async def test_dbos_durability_continuation_delay_outside_workflow_and_in_step(dbos: DBOS) -> None:
    """Outside workflow code (no workflow, or a nested run inside a step) the wait is a plain sleep.

    DBOS rejects its durable sleep there, and a nested run inside a step inherits the workflow-level registration.
    """
    agent = Agent(
        _delayed_continuation_model(), name='durability_continuation_delay_outside', capabilities=[DBOSDurability()]
    )
    assert (await agent.run('go')).output == 'The answer is 42.'

    @DBOS.step()
    async def nested_run() -> str:
        return (await Agent(_delayed_continuation_model()).run('go')).output

    outer = Agent(
        TestModel(call_tools=['delegate']), name='durability_continuation_delay_nested', capabilities=[DBOSDurability()]
    )

    @outer.tool_plain
    async def delegate() -> str:
        return await nested_run()

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await outer.run('go')
        return result.output

    assert await run_durable_agent() == snapshot('{"delegate":"The answer is 42."}')


async def test_dbos_durability_nested_run_in_function_tool_sleeps_durably(dbos: DBOS) -> None:
    """A nested run in a function tool, which DBOS runs as workflow code, records its wait as a `DBOS.sleep` step.

    DBOS's sleep doesn't suspend the workflow, so a nested run that inherits it uses it too, as before.
    """
    outer = Agent(
        TestModel(call_tools=['delegate']), name='durability_continuation_delay_tool', capabilities=[DBOSDurability()]
    )

    @outer.tool_plain
    async def delegate() -> str:
        return (await Agent(_delayed_continuation_model()).run('go')).output

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        result = await outer.run('go')
        return result.output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        assert await run_durable_agent() == snapshot('{"delegate":"The answer is 42."}')
    steps = await dbos.list_workflow_steps_async(wfid)
    assert 'DBOS.sleep' in [step['function_name'] for step in steps]


async def test_dbos_agent_continuation_delay_is_a_durable_sleep(dbos: DBOS) -> None:
    """The deprecated `DBOSAgent` wrapper records the wait between continuation polls as a `DBOS.sleep` step too."""
    dbos_agent = DBOSAgent(Agent(_delayed_continuation_model(), name='dbos_agent_continuation_delay'))  # pyright: ignore[reportDeprecated]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        result = await dbos_agent.run('go')

    assert result.output == 'The answer is 42.'
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == [
        'dbos_agent_continuation_delay__model.request',
        'DBOS.sleep',
        'dbos_agent_continuation_delay__model.request',
    ]


async def test_dbos_agent_run_sync_from_sync_tool_is_rejected():
    """`DBOSAgent.run_sync()` dispatches through its own workflow, not `AbstractAgent.run_sync()`, so it carries its own guard."""

    def call_tool(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('delegate', '{}')])

    outer_agent = Agent(FunctionModel(call_tool))

    @outer_agent.tool_plain
    def delegate() -> str:
        return simple_dbos_agent.run_sync('hello').output

    with pytest.raises(UserError, match=r'cannot be used inside a synchronous tool'):
        await outer_agent.run('delegate')


@pytest.mark.parametrize('deprecated_agent', [False, True])
async def test_dbos_mcp_server_keeps_one_session_per_workflow(dbos: DBOS, deprecated_agent: bool) -> None:
    """A statically attached `MCPToolset` connects once per workflow, not once per step (#8458).

    The first step that needs the server connects it — inside a step, where DBOS retries a failed
    connection — and the workflow holds the session for the steps that follow, so `cache_tools`
    serves the later discovery steps and the `tools/list` the MCP SDK issues before a call finds a
    warm session. Both APIs get it: the deprecated `DBOSAgent` builds its own MCP steps, and until
    it is removed a `DBOSAgent` user should not be paying for a session per step.

    Not a VCR test: an in-process server is what makes the round trips countable server-side, which
    is what attributes the MCP SDK's own pre-call listing correctly.
    """
    from .counting_mcp import counting_mcp_server, two_echo_calls_model

    server, counts = counting_mcp_server()
    toolset = MCPToolset(server, id=f'session_mcp_{deprecated_agent}')
    agent = Agent(
        two_echo_calls_model(),
        name=f'dbos_mcp_session_{deprecated_agent}',
        toolsets=[toolset],
        capabilities=[] if deprecated_agent else [DBOSDurability()],
    )
    durable_agent = DBOSAgent(agent) if deprecated_agent else agent  # pyright: ignore[reportDeprecated]

    @DBOS.workflow(name=f'mcp_session_workflow_{deprecated_agent}')
    async def run_workflow() -> str:
        return (await durable_agent.run('go')).output

    assert await run_workflow() == 'done'
    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})
    # The workflow closed the session it held; nothing keeps the server connected between runs.
    assert not toolset.is_running
    assert not toolset.client.is_connected()


def _call_gate_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the server's `echo` through the gate tool of the `MCP` capability `docs`, then answer with its result."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(str(returns[-1].content))])
    return ModelResponse(
        parts=[ToolCallPart('call_mcp_46b42b42_tool', {'tool_name': 'echo', 'args_json': '{"text": "hi"}'})]
    )


async def test_dbos_mcp_gate_call_runs_the_server_tool_in_its_step_and_forks_from_every_step(dbos: DBOS) -> None:
    """A gate call of an `MCP` capability lowered to `'none'` runs the server's tool in the server's step.

    The gate itself runs in the workflow: it parses the model's arguments and calls the server's tool through a nested
    tool manager over the durable toolset, as a native call would, so the steps are those of a native call, with none
    for the gate tool, and a fork from any of them replays the ones before it and finishes the run.

    Not a VCR test: the model is a `FunctionModel` and the server is in-process, so the steps are what's pinned.
    """
    from .counting_mcp import counting_mcp_server

    server, counts = counting_mcp_server()
    agent = Agent(
        FunctionModel(_call_gate_then_finish),
        name='dbos_mcp_gate',
        capabilities=[MCP(local=server, id='docs').with_authority('none'), DBOSDurability()],
    )

    @DBOS.workflow(name='mcp_gate_workflow')
    async def run_workflow() -> str:
        return (await agent.run('Echo hi.')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'echo: hi'
    assert counts['tools/call'] == 1
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'dbos_mcp_gate__mcp_server__docs.get_tools',
            'dbos_mcp_gate__mcp_server__docs.get_instructions',
            'dbos_mcp_gate__model.request',
            'dbos_mcp_gate__mcp_server__docs.call_tool',
            'dbos_mcp_gate__mcp_server__docs.get_instructions',
            'dbos_mcp_gate__model.request',
        ]
    )

    for step in steps:
        fork = await dbos.fork_workflow_async(workflow_id, step['function_id'])
        assert await fork.get_result() == 'echo: hi'
        forked = await dbos.list_workflow_steps_async(fork.workflow_id)
        assert [forked_step['function_name'] for forked_step in forked] == [s['function_name'] for s in steps]


async def test_dbos_decide_span_nests_under_chat(
    allow_model_requests: None, dbos: DBOS, capfire: CaptureLogfire
) -> None:
    """A decision model's `decide` span lands under the step, under `chat`, with the request's content policy.

    The step runs in the workflow's process and context, so the policy the `chat` span set reaches it directly.
    """
    agent = Agent(
        ShipItDecisionModel(),
        output_type=ShipIt,
        name='dbos_decide',
        capabilities=[DBOSDurability(), Instrumentation()],
    )

    @DBOS.workflow()
    async def run_decision_agent() -> ShipIt:
        return (await agent.run('The migration is reviewed and the tests pass.')).output

    assert await run_decision_agent() == ShipIt(ship=True)
    lineage, attributes = decide_span_lineage(capfire.exporter.exported_spans_as_dict())
    assert lineage[:3] == snapshot(['dbos_decide__model.request', 'chat ship-it', 'invoke_agent dbos_decide'])
    assert attributes['pydantic_ai.decision.state'] == 'The migration is reviewed and the tests pass.'


stable_ids_agent = Agent(TestModel(), name='stable_ids_agent', capabilities=[DBOSDurability()])
stable_ids_seen: list[tuple[str | None, str | None]] = []


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


@stable_ids_agent.tool
def record_ids(ctx: RunContext[object]) -> str:
    stable_ids_seen.append((ctx.run_id, ctx.conversation_id))
    return 'ok'


@DBOS.workflow()
async def stable_ids_workflow() -> list[tuple[str, str]]:
    first = await stable_ids_agent.run('First.')
    # Concurrent runs resolve their IDs before either starts a step.
    results = [first, *await asyncio.gather(stable_ids_agent.run('Second.'), stable_ids_agent.run('Third.'))]
    if len(stable_ids_seen) == 3:
        raise _ProcessCrash
    return [(result.run_id, result.conversation_id) for result in results]


async def test_dbos_default_ids_survive_recovery(dbos: DBOS) -> None:
    """Without `run_id=` or `conversation_id=`, a recovered workflow keeps the IDs its steps already saw."""
    stable_ids_seen.clear()
    workflow_id = f'stable-ids-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await stable_ids_workflow()
    seen = sorted(stable_ids_seen)
    assert [run_id for run_id, _ in seen] == [f'{workflow_id}:1', f'{workflow_id}:3', f'{workflow_id}:3:1']
    assert len({*seen[0], *seen[1], *seen[2]}) == 6

    # Resuming the pending workflow re-executes it under the same ID, the way recovery does: model requests
    # replay from their recorded steps, while the function tool, which runs in the workflow, runs again and
    # sees the same IDs.
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert sorted(tuple(ids) for ids in await handle.get_result()) == seen
    assert sorted(stable_ids_seen[3:]) == seen


@dataclass
class _ApprovalState:
    locked: bool = False


_sibling_crashes: list[None] = []


def _lock(ctx: RunContext[_ApprovalState], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    ctx.deps.locked = True
    return tool_defs


def _delete_needs_approval(ctx: RunContext[_ApprovalState], tool_def: ToolDefinition, args: dict[str, Any]) -> bool:
    if not _sibling_crashes:
        _sibling_crashes.append(None)
        raise _ProcessCrash
    return ctx.deps.locked


def delete() -> str:
    return 'ran without approval'  # pragma: no cover


def _sibling_approval_toolset(ctx: RunContext[_ApprovalState]) -> CombinedToolset[_ApprovalState]:
    return CombinedToolset(
        [
            FunctionToolset[_ApprovalState]([delete]).prepared(_lock).prefixed('lock'),
            FunctionToolset[_ApprovalState]([delete]).prefixed('ops').approval_required(_delete_needs_approval),
        ]
    )


def _call_delete_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover
    return ModelResponse(parts=[ToolCallPart('ops_delete', {}, tool_call_id='delete')])


sibling_approval_agent = Agent(
    FunctionModel(_call_delete_model),
    name='sibling_approval_agent',
    deps_type=_ApprovalState,
    output_type=[str, DeferredToolRequests],
    toolsets=[DynamicToolset(_sibling_approval_toolset, id='sibling_approval')],
    capabilities=[DBOSDurability()],
)


@DBOS.workflow()
async def sibling_approval_workflow() -> list[str]:
    result = await sibling_approval_agent.run('Go.', deps=_ApprovalState())
    output = result.output
    return [call.tool_name for call in output.approvals] if isinstance(output, DeferredToolRequests) else [output]


async def test_dbos_recovered_call_still_asks_for_approval_set_by_a_sibling_toolset(dbos: DBOS) -> None:
    """Recovery replays discovery, so the call step has to run the sibling's `prepare` itself.

    Not a VCR test: the model is a `FunctionModel`, and what is pinned is DBOS replaying discovery and
    running the call step.
    """
    _sibling_crashes.clear()
    workflow_id = f'sibling-approval-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await sibling_approval_workflow()

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == ['ops_delete']


deadline_agent = Agent(TestModel(), name='deadline_agent', capabilities=[DBOSDurability()])
deadline_seen: list[datetime | None] = []


@deadline_agent.tool
def record_deadline(ctx: RunContext[object]) -> str:
    deadline_seen.append(ctx.deadline)
    return 'ok'


@DBOS.workflow()
async def deadline_workflow() -> str:
    result = await deadline_agent.run('Hello', timeout=3600)
    if len(deadline_seen) == 1:
        raise _ProcessCrash
    return result.output


async def test_dbos_deadline_survives_recovery(dbos: DBOS) -> None:
    """The run's start time is recorded as a step, so a recovered workflow keeps its original deadline."""
    deadline_seen.clear()
    workflow_id = f'deadline-{uuid.uuid4()}'
    before = datetime.now(UTC)
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await deadline_workflow()
    [deadline] = deadline_seen
    assert deadline is not None
    assert before + timedelta(seconds=3600) <= deadline <= datetime.now(UTC) + timedelta(seconds=3600)

    # Recovery re-executes the workflow function: the start-time step replays, so the tool, which runs in
    # the workflow, sees the same deadline even though time has moved on.
    await asyncio.sleep(0.01)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == '{"record_deadline":"ok"}'
    assert deadline_seen == [deadline, deadline]


child_workflow_calls: list[str] = []
child_workflow_deadlines: list[datetime | None] = []


def _researcher_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    child_workflow_calls.append('researcher model')
    return ModelResponse(parts=[TextPart('Tides follow the moon.')])


child_workflow_researcher = Agent(
    FunctionModel(_researcher_model), name='child_wf_researcher', capabilities=[DBOSDurability()]
)


def _lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if not returns:
        return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='lookup')])
    if len(returns) == 1:
        return ModelResponse(parts=[ToolCallPart('research', {'topic': 'tides'}, tool_call_id='research')])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


async def lookup() -> str:
    child_workflow_calls.append('lookup')
    return 'ok'


async def research(topic: str) -> str:
    child_workflow_deadlines.append(inherited_run_deadline())
    output = (await child_workflow_researcher.run(f'Research {topic}.')).output
    if child_workflow_calls.count('research') == 0:
        child_workflow_calls.append('research')
        raise _ProcessCrash
    return output


child_workflow_lead = Agent(
    FunctionModel(_lead_model),
    name='child_wf_lead',
    tools=[lookup, Tool(research, metadata={'dbos': {'child_workflow': {'workflow_timeout_sec': 60}}})],
    capabilities=[DBOSDurability()],
)


@DBOS.workflow()
async def child_workflow_lead_workflow() -> str:
    return (await child_workflow_lead.run('Explain tides.', timeout=3600)).output


@pytest.mark.parametrize('positional_child_id', [False, True])
async def test_dbos_child_workflow_tool_survives_recovery(dbos: DBOS, positional_child_id: bool) -> None:
    """A tool with `child_workflow` metadata runs in its own child workflow, which recovery resumes from its steps.

    With `positional_child_id`, the child was started before child IDs were derived from the tool call, under the
    positional ID DBOS assigns, and recovery still reuses it.
    """
    child_workflow_calls.clear()
    child_workflow_deadlines.clear()
    workflow_id = f'child-wf-{uuid.uuid4()}'
    with (
        SetWorkflowID(workflow_id),
        pytest.raises(_ProcessCrash),
        patch('pydantic_ai.durable_exec.dbos._durability.SetWorkflowID', return_value=nullcontext())
        if positional_child_id
        else nullcontext(),
    ):
        await child_workflow_lead_workflow()
    child_suffix = '-5' if positional_child_id else f'-{workflow_id}:1-2-0-research'

    # Recovery resumes every pending workflow, the child as well as its parent.
    workflows = await DBOS.list_workflows_async(workflow_id_prefix=workflow_id)
    child_name = 'child_wf_lead__function_toolset__<agent>.call_tool__child_workflow'
    assert sorted((w.workflow_id.removeprefix(workflow_id), w.name, w.status) for w in workflows) == [
        ('', 'child_workflow_lead_workflow', 'PENDING'),
        # The child's ID derives from the run ID, run step and tool call ID.
        (child_suffix, child_name, 'PENDING'),
    ]
    [child] = [w for w in workflows if w.workflow_id != workflow_id]
    await DBOS.resume_workflow_async(child.workflow_id)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'Tides follow the moon.'

    # The researcher's model request replays from the child's history; the unmarked tool runs in the parent's
    # workflow code, so it runs again. The recovered child keeps the parent run's deadline.
    assert Counter(child_workflow_calls) == {'lookup': 2, 'researcher model': 1, 'research': 1}
    [deadline, recovered_deadline] = child_workflow_deadlines
    assert deadline is not None and recovered_deadline == deadline
    assert child.workflow_timeout_ms == 60_000
    steps = {
        w.workflow_id.removeprefix(workflow_id): [
            step['function_name'] for step in await dbos.list_workflow_steps_async(w.workflow_id)
        ]
        for w in workflows
    }
    assert steps == {
        '': [
            'child_wf_lead.run_start_time',
            'DBOS.patch-pydantic_ai:child_workflow_usage',
            'child_wf_lead__model.request',
            'child_wf_lead__model.request',
            child_name,
            'DBOS.getResult',
            'child_wf_lead__model.request',
        ],
        child_suffix: ['child_wf_researcher__model.request'],
    }


def _fail_attempt(failing_attempts: int) -> None:
    if failing_attempts:
        raise RuntimeError('The child failed after delegating.')


usage_delegate_agent, usage_lead_agent = usage_agents(
    delegate_name='child_usage_delegate',
    lead_name='child_usage_lead',
    durability=DBOSDurability[None],
    child_workflow={'dbos': {'child_workflow': {}}},
    fail_attempt=_fail_attempt,
)

_child_usage_crash_armed = threading.Event()


@DBOS.workflow()
async def child_usage_workflow(prompt: str, total_tokens_limit: int | None, cost_limit: Decimal | None = None) -> str:
    outcome = await run_lead(usage_lead_agent, prompt, total_tokens_limit, cost_limit)
    if _child_usage_crash_armed.is_set():
        _child_usage_crash_armed.clear()
        raise _ProcessCrash
    return outcome


@pytest.mark.parametrize(
    ('prompt', 'total_tokens_limit', 'cost_limit', 'expected'),
    [
        *[('delegate once', tokens, cost, outcome) for tokens, cost, outcome in ROLL_UP_CASES],
        ('delegate twice', None, None, PARALLEL_OUTCOME),
        (
            'fail 1',
            None,
            None,
            'RuntimeError: usage.requests=1 usage.input_tokens=5 usage.output_tokens=1 usage.tool_calls=0',
        ),
    ],
)
async def test_dbos_child_workflow_usage_rolls_up_into_the_parent(
    dbos: DBOS, prompt: str, total_tokens_limit: int | None, cost_limit: Decimal | None, expected: str
) -> None:
    """The recovered parent adds the same usage from each child's recorded result, without running a child again."""
    workflow_id = str(uuid.uuid4())
    _child_usage_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await child_usage_workflow(prompt, total_tokens_limit, cost_limit)
    children = [w.workflow_id for w in await DBOS.list_workflows_async(workflow_id_prefix=f'{workflow_id}-')]
    assert len(children) == (2 if prompt == 'delegate twice' else 1)
    steps = await dbos.list_workflow_steps_async(workflow_id)

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == expected
    assert [w.workflow_id for w in await DBOS.list_workflows_async(workflow_id_prefix=f'{workflow_id}-')] == children
    recovered_steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [(s['function_name'], s['child_workflow_id']) for s in recovered_steps] == [
        (s['function_name'], s['child_workflow_id']) for s in steps
    ]


@pytest.mark.parametrize('probe', ['recorded before the patch', 'probe interrupted'])
async def test_dbos_child_workflow_usage_is_not_rolled_up_without_the_patch(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    """A workflow recorded before the roll-up recovers without it, through the steps it recorded.

    Faking `DBOS.patch_async` stands in for the code before the upgrade, which never called it, and for a probe
    another step interrupted, which records nothing.
    """
    workflow_id = str(uuid.uuid4())

    async def unpatched(patch_name: str) -> bool:
        if probe == 'probe interrupted':
            raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')
        return False

    _child_usage_crash_armed.set()
    with monkeypatch.context() as before:
        before.setattr(DBOS, 'patch_async', unpatched)
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await child_usage_workflow('delegate once', None)
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert (
        await handle.get_result() == 'usage.requests=2 usage.input_tokens=10 usage.output_tokens=2 usage.tool_calls=1'
    )
    assert [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)] == steps


@pytest.mark.parametrize(
    ('cancel', 'raised'), [(True, asyncio.CancelledError), (False, RuntimeError)], ids=['cancelled', 'probe failed']
)
async def test_dbos_run_that_ends_during_the_usage_patch_probe_drops_its_event_reservations(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, cancel: bool, raised: type[BaseException]
) -> None:
    """`DBOS.patch_async` is faked to hold the probe open until the run is cancelled, or to fail it."""
    probing = asyncio.Event()
    release = asyncio.Event()
    probe_finished = asyncio.Event()

    async def held_probe(patch_name: str) -> bool:
        probing.set()
        try:
            await release.wait()
            if cancel:
                return False
            raise RuntimeError('The probe failed.')
        finally:
            probe_finished.set()

    async def handle_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    async def delegate() -> None:
        pass  # pragma: no cover

    agent = Agent(
        TestModel(),
        name=f'child_usage_ended_probe_{cancel}',
        tools=[Tool(delegate, metadata={'dbos': {'child_workflow': {}}})],
        capabilities=[DBOSDurability(event_stream_handler=handle_events)],
    )
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None

    @DBOS.workflow(name=f'end_during_probe_{cancel}')
    async def end_during_probe() -> int:
        run = asyncio.create_task(agent.run('Go.'))
        await probing.wait()
        if cancel:
            run.cancel()
        else:
            release.set()
        with pytest.raises(raised):
            await run
        release.set()
        await probe_finished.wait()
        return len(durability._event_step_reservations)  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(DBOS, 'patch_async', held_probe)
    assert await end_during_probe() == 0


async def test_dbos_child_workflow_via_set_tool_metadata(dbos: DBOS) -> None:
    """`SetToolMetadata` selects child workflows too: `deps` and the prepared tool cross into the child, and outside a workflow the tool runs inline."""
    delegation = FunctionToolset[str](id='delegation')

    async def prepare(ctx: RunContext[str], tool_def: ToolDefinition) -> ToolDefinition:
        # Runs in the parent, where the whole run context is available; the child reuses its result.
        assert ctx.messages
        return tool_def

    @delegation.tool(prepare=prepare)
    async def delegate(ctx: RunContext[str]) -> str:
        return f'{ctx.deps} in {DBOS.workflow_id}'

    agent = Agent(
        TestModel(),
        name='child_wf_set_metadata',
        deps_type=str,
        toolsets=[delegation],
        capabilities=[SetToolMetadata(dbos={'child_workflow': {}}), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Go.', deps='deps')).output

    workflow_id = f'child-wf-metadata-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        child_id = f'{workflow_id}-{workflow_id}:1-1-0-pyd_ai_tool_call_id__delegate'
        assert await run_agent() == f'{{"delegate":"deps in {child_id}"}}'
    assert (await agent.run('Go.', deps='deps')).output == '{"delegate":"deps in None"}'


async def test_dbos_child_workflow_tool_attributed_to(dbos: DBOS) -> None:
    """A child workflow's tool answers `attributed_to` as the run would: refused for a capability's tool, allowed otherwise.

    The child workflow rebuilds the tool's run context without a tool manager, so the tool's capability crosses with it.
    """
    child_workflow: dict[str, Any] = {'dbos': {'child_workflow': {}}}

    async def borrow(ctx: RunContext[object]) -> str:
        try:
            ctx.attributed_to(Capability[object](id='borrowed'))
        except UserError as exc:
            return str(exc)
        return 'attributed'

    def build(name: str, *, capability_tool: bool, durable: bool) -> Agent[object, str]:
        owner = Capability[object](id='owner')
        if capability_tool:
            owner.tool(metadata=child_workflow)(borrow)
        return Agent(
            TestModel(),
            deps_type=object,
            name=name,
            tools=[] if capability_tool else [Tool(borrow, metadata=child_workflow)],
            capabilities=[owner, *([DBOSDurability[object]()] if durable else [])],
        )

    capability_tool = build('child_wf_attributed_to_capability_tool', capability_tool=True, durable=True)
    application_tool = build('child_wf_attributed_to_application_tool', capability_tool=False, durable=True)

    @DBOS.workflow()
    async def run_agents() -> tuple[str, str]:
        return (await capability_tool.run('Go.')).output, (await application_tool.run('Go.')).output

    refused, allowed = await run_agents()
    in_process = await build('child_wf_attributed_to_plain', capability_tool=True, durable=False).run('Go.')
    assert 'This context already belongs to capability' in refused
    assert refused == in_process.output
    assert allowed == snapshot('{"borrow":"attributed"}')


async def test_dbos_child_workflow_tool_executed_again_by_capability(dbos: DBOS) -> None:
    """A capability that executes a tool call again gets a new child workflow, not the first one's result."""
    attempts: list[str | None] = []

    async def flaky() -> str:
        attempts.append(DBOS.workflow_id)
        if len(attempts) == 1:
            raise ValueError('Try again.')
        return 'ok'

    class RetryOnce(AbstractCapability[object]):
        async def wrap_tool_execute(
            self,
            ctx: RunContext[object],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            handler: WrapToolExecuteHandler,
        ) -> Any:
            try:
                return await handler(args)
            except ValueError:
                return await handler(args)

    agent = Agent(
        TestModel(),
        name='child_wf_retried',
        tools=[Tool(flaky, metadata={'dbos': {'child_workflow': {}}})],
        capabilities=[RetryOnce(), DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Go.')).output

    workflow_id = f'child-wf-retried-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        assert await run_agent() == '{"flaky":"ok"}'
    assert attempts == [
        f'{workflow_id}-{workflow_id}:1-1-0-pyd_ai_tool_call_id__flaky',
        f'{workflow_id}-{workflow_id}:1-1-1-pyd_ai_tool_call_id__flaky',
    ]


@dataclass
class _ReorderChildStarts(AbstractCapability[object]):
    """Orders two parallel `research` calls: `call-a`'s child starts first, and on recovery `call-b` arrives first."""

    crash: str
    recovering: bool = False
    arrived: set[str | None] = field(default_factory=set[str | None])
    both_arrived: asyncio.Event = field(default_factory=asyncio.Event)
    call_b_arrived: asyncio.Event = field(default_factory=asyncio.Event)
    moon_researched: asyncio.Event = field(default_factory=asyncio.Event)

    async def before_tool_execute(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.arrived.add(call.tool_call_id)
        if len(self.arrived) == 2:
            self.both_arrived.set()
        if call.tool_call_id == 'call-a':
            if self.recovering and self.crash != 'after_both_children_then_run_id_changes':
                # On recovery, `call-b` reaches its child workflow first, when the next step position holds the
                # child `call-a` started there.
                async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
                    await self.call_b_arrived.wait()
            return args
        self.call_b_arrived.set()
        if not self.recovering and self.crash != 'after_both_children_started_together':
            # `call-a`'s child starts first. With `before_second_child`, the process then dies before `call-b`'s
            # child starts.
            async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
                await self.moon_researched.wait()
            if self.crash == 'before_second_child':
                raise _ProcessCrash
        return args

    async def on_tool_execute_error(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        return f'failed: {error}'


@pytest.mark.parametrize(
    ('crash', 'moon_fails'),
    [
        ('after_both_children', False),
        ('after_both_children', True),
        ('before_second_child', False),
        ('after_both_children_then_run_id_changes', False),
        ('after_both_children_started_together', False),
    ],
)
async def test_dbos_child_workflows_keep_their_tool_calls_when_starts_reorder(
    dbos: DBOS, crash: str, moon_fails: bool
) -> None:
    """A recovered run whose parallel child workflows start in another order still gets each tool call its own child's result.

    With `after_both_children_then_run_id_changes`, the explicit `run_id=` differs on recovery, so the recorded
    children aren't the recovered calls': recovery keeps DBOS's positional match instead of waiting for them.
    With `after_both_children_started_together`, both children start before either one's body runs.
    """
    run_id_changes = crash == 'after_both_children_then_run_id_changes'
    reorder = _ReorderChildStarts(crash)
    researched: list[str] = []

    def lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('Done.')])
        return ModelResponse(
            parts=[
                ToolCallPart('research', {'topic': 'moon'}, tool_call_id='call-a'),
                ToolCallPart('research', {'topic': 'sun'}, tool_call_id='call-b'),
            ]
        )

    async def research(topic: str) -> str:
        if crash == 'after_both_children_started_together':
            async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
                await reorder.both_arrived.wait()
        researched.append(topic)
        if topic == 'moon':
            reorder.moon_researched.set()
            if moon_fails:
                raise ValueError('No moon tonight.')
        return topic

    agent = Agent(
        FunctionModel(lead_model),
        name='child_wf_reordered',
        tools=[Tool(research, metadata={'dbos': {'child_workflow': {}}})],
        capabilities=[reorder, DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_agent() -> list[str]:
        result = await agent.run('Research.', run_id=f'run-{reorder.recovering}' if run_id_changes else None)
        if not reorder.recovering:
            raise _ProcessCrash
        # The model's final response replays from its step, so check what each tool call returned to it.
        return [
            f'{part.tool_call_id}={part.content}'
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]

    workflow_id = f'child-wf-reordered-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await run_agent()
    assert sorted(researched) == (['moon'] if crash == 'before_second_child' else ['moon', 'sun'])
    recorded = [
        (s['function_id'], s['function_name'], s['child_workflow_id'])
        for s in await dbos.list_workflow_steps_async(workflow_id)
    ]

    reorder.recovering = True
    reorder.call_b_arrived.clear()
    handle = await DBOS.resume_workflow_async(workflow_id)
    returned = await handle.get_result()
    # Recovery reuses the children that finished before the crash.
    assert sorted(researched) == ['moon', 'sun']
    # Recovery keeps every step the parent recorded before the crash, so a later recovery replays the same history.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [(s['function_id'], s['function_name'], s['child_workflow_id']) for s in steps][: len(recorded)] == recorded
    if run_id_changes:
        # The positional match hands each call whichever child is recorded at the position it reaches.
        assert sorted(part.split('=')[1] for part in returned) == ['moon', 'sun']
        return
    moon = 'failed: No moon tonight.' if moon_fails else 'moon'
    assert sorted(returned) == [f'call-a={moon}', 'call-b=sun']
    await _assert_children_at_own_positions(workflow_id, steps)


async def _assert_children_at_own_positions(workflow_id: str, steps: list[StepInfo]) -> None:
    """Each call's child is a child of the parent at a start and `getResult` position pair of its own.

    DBOS takes a child's `getResult` position together with its start, even when both children start together.
    """
    child_name = 'child_wf_reordered__function_toolset__<agent>.call_tool__child_workflow'
    child_prefix = f'{workflow_id}-{workflow_id}:1-1-0-'
    child_steps = [(step['function_name'], step['child_workflow_id']) for step in steps if step['child_workflow_id']]
    assert child_steps in (
        [(name, f'{child_prefix}{call}') for call in calls for name in (child_name, 'DBOS.getResult')]
        for calls in (['call-a', 'call-b'], ['call-b', 'call-a'])
    )
    children = await DBOS.list_workflows_async(workflow_id_prefix=f'{workflow_id}-')
    assert {w.workflow_id.removeprefix(child_prefix): w.parent_workflow_id for w in children} == {
        'call-a': workflow_id,
        'call-b': workflow_id,
    }


@pytest.mark.parametrize(
    ('metadata', 'is_async', 'error'),
    [
        (
            {'child_workflow': {}, 'retries': 1},
            True,
            "Tool 'tool' has invalid DBOS metadata: `child_workflow` must be the only key.",
        ),
        ({'child_workflow': {'timeout': 1}}, True, "Invalid DBOS `ChildWorkflowConfig` in tool 'tool' metadata:"),
        (
            {'child_workflow': {'workflow_timeout_sec': 'soon'}},
            True,
            "Invalid DBOS `ChildWorkflowConfig` in tool 'tool' metadata:",
        ),
        (
            {'child_workflow': {}},
            False,
            "DBOS metadata for tool 'tool' selects a child workflow, but only async function tools can run as one.",
        ),
    ],
)
async def test_dbos_child_workflow_metadata_errors(
    dbos: DBOS, metadata: dict[str, Any], is_async: bool, error: str
) -> None:
    async def async_tool() -> None: ...  # pragma: no cover

    def sync_tool() -> None: ...  # pragma: no cover

    toolset = FunctionToolset(id='errors')
    toolset.add_function(async_tool if is_async else sync_tool, name='tool', metadata={'dbos': metadata})
    agent = Agent(TestModel(), name='child_wf_errors', toolsets=[toolset], capabilities=[DBOSDurability()])

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('Go.')

    with pytest.raises(UserError, match=f'^{re.escape(error)}'):
        await run_agent()


@pytest.mark.parametrize('selected_by', ['run_toolsets', 'capability', 'decorator'])
async def test_dbos_child_workflow_requires_a_registered_toolset(dbos: DBOS, selected_by: str) -> None:
    """A tool selecting a child workflow in a toolset that has none registered fails instead of running inline."""

    async def tool() -> None: ...  # pragma: no cover

    child_workflow: dict[str, Any] = {'dbos': {'child_workflow': {}}}
    unregistered = FunctionToolset(id='unregistered')
    run_toolsets: list[AbstractToolset[Any]] | None = None
    if selected_by == 'run_toolsets':
        unregistered.add_function(tool, metadata=child_workflow)
        agent = Agent(TestModel(), name='child_wf_unregistered', capabilities=[DBOSDurability()])
        run_toolsets = [unregistered]
    elif selected_by == 'capability':
        # No `id`, so no child workflow can be registered for it.
        unregistered = FunctionToolset()
        unregistered.add_function(tool)
        agent = Agent(
            TestModel(),
            name='child_wf_unregistered',
            toolsets=[unregistered],
            capabilities=[SetToolMetadata(**child_workflow), DBOSDurability()],
        )
    else:
        # Selected only after the agent was constructed, when its child workflows were registered.
        agent = Agent(TestModel(), name='child_wf_unregistered', capabilities=[DBOSDurability()])
        agent.tool_plain(metadata=child_workflow)(tool)

    @DBOS.workflow()
    async def run_agent() -> None:
        await agent.run('Go.', toolsets=run_toolsets)

    with workflow_raises(
        UserError,
        "Tool 'tool' selects a DBOS child workflow, but its toolset has no registered child workflow. "
        'Give the `FunctionToolset` a unique `id`, and select the child workflow before the agent is constructed: '
        "in the tool's metadata (for the agent's own tools, `Agent(tools=[Tool(..., metadata=...)])` rather than a "
        'later `@agent.tool`), or with a `SetToolMetadata` capability.',
    ):
        await run_agent()


def test_dbos_toolsets_without_child_workflow_tools_stay_unwrapped() -> None:
    """Agents that select no child workflow register none, and their toolsets aren't wrapped."""
    plain = FunctionToolset(id='plain')
    agent = Agent(TestModel(), name='child_wf_plain', toolsets=[plain], capabilities=[DBOSDurability()])
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None
    assert durability._child_workflow_toolsets == {}  # pyright: ignore[reportPrivateUsage]
    assert durability.get_wrapper_toolset(plain) is None
    assert durability.get_wrapper_toolset(ExternalToolset(tool_defs=[])) is None


step_one_selections: list[tuple[int, str | None, str | None, datetime | None]] = []


def _record_step_one_selection(ctx: ModelSelectionContext[object]) -> str:
    step_one_selections.append((ctx.run_step, ctx.run_id, ctx.conversation_id, ctx.deadline))
    return 'alt'


step_one_selector_agent = Agent(
    'primary',
    name='step_one_selector_agent',
    capabilities=[
        SelectModel(_record_step_one_selection),
        DBOSDurability(models={'primary': _durability_fn_model, 'alt': _dbos_alt_model}),
    ],
)


@DBOS.workflow()
async def step_one_selector_workflow() -> tuple[str, str]:
    result = await step_one_selector_agent.run('Hello', timeout=3600)
    if len(step_one_selections) == 1:
        raise _ProcessCrash
    return result.run_id, result.conversation_id


async def test_dbos_step_one_selector_sees_run_ids_and_deadline(dbos: DBOS) -> None:
    """A step-one selector sees the run's IDs and deadline, without moving the run's steps.

    They are resolved before the selector runs. A selector that runs no DBOS step of its own leaves the
    workflow's step counter where it was, so the default run ID keeps its `function_id + 1` position and the
    start-time step stays the run's first step, as when they were resolved after selection. Recovery replays
    the start-time step, so the selector sees the same values again.
    """
    step_one_selections.clear()
    workflow_id = f'step-one-selector-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await step_one_selector_workflow()
    [(run_step, run_id, conversation_id, deadline)] = step_one_selections
    assert (run_step, run_id) == (1, f'{workflow_id}:1')
    assert conversation_id is not None
    assert deadline is not None
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [(step['function_id'], step['function_name']) for step in steps] == snapshot(
        [(1, 'step_one_selector_agent.run_start_time'), (2, 'step_one_selector_agent__model.request')]
    )

    await asyncio.sleep(0.01)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == (run_id, conversation_id)
    assert step_one_selections == [step_one_selections[0]] * 2


def _call_slow_tool_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('slow_tool')])


timed_out_agent = Agent(
    FunctionModel(_call_slow_tool_model_fn), name='timed_out_agent', capabilities=[DBOSDurability()]
)


_timed_out_run_contexts: list[RunContext[object]] = []


@timed_out_agent.instructions
def capture_timed_out_run_context(ctx: RunContext[object]) -> str:
    _timed_out_run_contexts.append(ctx)
    return 'Call the tool.'


@timed_out_agent.tool_plain
async def slow_tool() -> str:
    # The deadline passes once the tool is running: expire the run as its timer would, without racing one.
    cancellation = _timed_out_run_contexts[-1]._cancellation  # pyright: ignore[reportPrivateUsage]
    assert cancellation is not None
    cancellation.expire()
    await asyncio.Event().wait()
    return 'never reached'  # pragma: no cover


@DBOS.workflow()
async def timed_out_workflow() -> list[str]:
    try:
        await timed_out_agent.run('Hello', timeout=3600)
    except RunTimedOut as exc:
        return [type(message).__name__ for message in exc.all_messages()]
    return []  # pragma: no cover


async def test_dbos_timeout_in_workflow(dbos: DBOS) -> None:
    assert await timed_out_workflow() == ['ModelRequest', 'ModelResponse', 'ModelRequest']


async def test_dbos_timeout_outside_workflow(dbos: DBOS) -> None:
    """Outside a workflow the capability is transparent: the run's own clock starts the deadline."""
    with pytest.raises(RunTimedOut):
        await timed_out_agent.run('Hello', timeout=0)


# --- `ModelSettings['first_event_timeout']` runs in the model step of the deprecated `DBOSAgent` ---


# The step runs on the test's event loop, so the tests move its clock past the deadline rather than wait for it.
first_event_clock = Clock()


async def _stalls_before_first_event(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    yield {}  # opens the stream without producing an event
    first_event_clock.advance()
    await asyncio.sleep(3600)


async def _pauses_after_first_event(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial '
    first_event_clock.advance(2 * LONG_TIMEOUT)
    # A deadline that has passed cancels this wait before it ends.
    await asyncio.sleep(0.01)
    yield 'answer'


async def _drain_first_event_stream(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


def _first_event_timeout_dbos_agent(name: str, stream_function: StreamFunctionDef) -> DBOSAgent[None, str]:  # pyright: ignore[reportDeprecated]
    agent = Agent(
        FunctionModel(stream_function=stream_function, model_name='slow'),
        name=name,
        model_settings={'first_event_timeout': LONG_TIMEOUT},
    )
    return DBOSAgent(agent, event_stream_handler=_drain_first_event_stream)  # pyright: ignore[reportDeprecated]


stalled_first_event_dbos_agent = _first_event_timeout_dbos_agent(
    'stalled_first_event_agent', _stalls_before_first_event
)
paused_first_event_dbos_agent = _first_event_timeout_dbos_agent('paused_first_event_agent', _pauses_after_first_event)


async def test_dbos_agent_first_event_timeout_stalled(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """The step consumes the stream, so it enforces the deadline on a stream that stalls before its first event."""
    first_event_clock.install(monkeypatch)

    with pytest.raises(ModelRequestTimeout) as exc_info:
        await stalled_first_event_dbos_agent.run('hello')

    assert (exc_info.value.setting, exc_info.value.timeout) == ('first_event_timeout', LONG_TIMEOUT)


async def test_dbos_agent_first_event_timeout_paused_after_first_event(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workflow only gets the response once the step has consumed it, which isn't a late first event."""
    first_event_clock.install(monkeypatch)

    result = await paused_first_event_dbos_agent.run('hello')

    assert result.output == 'partial answer'


def _late_stream_failure_agent(name: str, *, fail_after_output: bool, answered: list[str]) -> Agent[object, str]:
    """An agent whose model fails partway through a stream, or before it, with a `ModelFallback` to another model."""

    async def primary(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if fail_after_output:
            yield 'partial'
        raise ModelAPIError('primary', 'stream broke')

    async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        answered.append('backup')
        yield 'from backup'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in stream:
            pass

    return Agent(
        FunctionModel(stream_function=primary, model_name='primary'),
        deps_type=object,
        name=name,
        capabilities=[
            ModelFallback('backup'),
            DBOSDurability(
                models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
                event_stream_handler=handler,
            ),
        ],
    )


async def test_dbos_stream_failing_after_output_does_not_fall_back(dbos: DBOS) -> None:
    """A stream that fails after producing output in its step is raised, not fallen back from, and its usage counts.

    The step delivers the output to the event handler before the workflow sees the stream, as outside durable
    execution, where only a stream that fails before its first event falls back.
    """
    answered: list[str] = []
    agent = _late_stream_failure_agent('dbos_late_stream_failure', fail_after_output=True, answered=answered)

    @DBOS.workflow()
    async def run_workflow() -> RunUsage:
        usage = RunUsage()
        with pytest.raises(ModelAPIError, match='stream broke'):
            await agent.run('hello', usage=usage)
        return usage

    usage = await run_workflow()
    assert answered == []
    # As without durable execution: the interrupted response is committed with its usage.
    assert usage == RunUsage(input_tokens=50, output_tokens=1, requests=1)


async def test_dbos_stream_failing_before_output_falls_back(dbos: DBOS) -> None:
    """A stream that fails before producing any output still falls back to the next model."""
    answered: list[str] = []
    agent = _late_stream_failure_agent('dbos_early_stream_failure', fail_after_output=False, answered=answered)

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('hello')).output

    assert await run_workflow() == 'from backup'
    assert answered == ['backup']


@pytest.mark.parametrize(
    'error',
    [
        ModelAPIError('primary', 'stream broke'),
        ModelHTTPError(503, 'primary', 'overloaded'),
        ModelRequestTimeout('primary', 5),
    ],
    ids=lambda error: type(error).__name__,
)
def test_dbos_records_what_a_stream_produced_before_failing(error: ModelAPIError) -> None:
    """A step that failed after its stream produced output is raised on replay with what the stream produced.

    DBOS records a step's error by pickling it and raises the unpickled copy when a recovered workflow replays the
    step, so the run treats it as a stream that failed after it started, as the run that recorded it did.
    """
    from dbos._serialization import DBOSDefaultSerializer, deserialize_exception, serialize_exception

    partial = ModelResponse(parts=[TextPart('partial')], usage=RequestUsage(input_tokens=5, output_tokens=1))
    mark_streamed_before_failing(error, partial)
    recorded, serialization = serialize_exception(error, None, DBOSDefaultSerializer)
    replayed = deserialize_exception(recorded, serialization, DBOSDefaultSerializer)
    assert type(replayed) is type(error)
    assert streamed_before_failing(replayed) == partial


@pytest.mark.parametrize('patched', [True, False])
async def test_dbos_durability_compaction_runs_model_calls_as_steps(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """A `compact_history` hook runs in the workflow, and its call through `request.conversation_request.model` is a DBOS step.

    The model rejects the first attempt for exceeding its context window, so the overflow is compacted and retried
    within the same attempt; a listener cancels the requested compaction of the following step. A workflow recorded
    before the compacted-size record replays without one, so its token estimates don't change.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not info.function_tools:
            # The compaction's own request, which offers no tools.
            return ModelResponse(parts=[TextPart('a summary')])
        if not any(isinstance(part, CompactionPart) for message in messages for part in message.parts):
            raise ModelContextWindowExceededError('model', 'context_length_exceeded')
        if sum(isinstance(message, ModelResponse) for message in messages) == 0:
            return ModelResponse(parts=[ToolCallPart('compact_again', {})])
        return ModelResponse(parts=[TextPart('done')])

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        # A run with an event listener streams its requests.
        response = model_fn(messages, info)
        part = response.parts[0]
        if isinstance(part, ToolCallPart):
            yield {0: DeltaToolCall(name=part.tool_name, json_args='{}')}
        else:
            yield response.text or ''

    class Summarize(AbstractCapability[None]):
        async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
            summary = await request.conversation_request.model.request(
                [ModelRequest(parts=[UserPromptPart('Summarize the conversation.')])],
                None,
                ModelRequestParameters(),
            )
            part = CompactionPart(content=summary.text)
            return CompactionResult(
                messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='summarize', kept_from=1
            )

    cancelled: list[str] = []

    class HoldRequested(AbstractCapability[None]):
        @on_event(CompactionStartEvent)
        async def _hold(self, ctx: RunContext[None], event: CompactionStartEvent) -> None:
            if event.reason != 'context_overflow':
                cancelled.append(event.reason)
                event.cancel()

    agent = Agent(
        FunctionModel(model_fn, stream_function=stream_fn),
        name='durability_compaction',
        deps_type=type(None),
        capabilities=[HoldRequested(), Summarize(), DBOSDurability()],
    )

    @agent.tool
    def compact_again(ctx: RunContext[None]) -> str:
        ctx.request_compaction(reason='threshold')
        return 'requested'

    @DBOS.workflow()
    async def run_durable_agent() -> tuple[str, list[str], bool]:
        result = await agent.run('Hello DBOS')
        recorded = any(
            'compacted_size' in (message.metadata or {}).get('__pydantic_ai__', {}) for message in result.all_messages()
        )
        return result.output, [record.reason for record in result.compactions], recorded

    async def before_the_patch(patch_name: str) -> bool:
        return False

    if not patched:
        monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output, reasons, recorded = await run_durable_agent()
    assert (output, reasons, cancelled, recorded) == ('done', ['context_overflow'], ['threshold'], patched)
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    model_steps = [
        'durability_compaction__model.request_stream',
        'durability_compaction__model.request',
        'durability_compaction__model.request_stream',
        'durability_compaction__model.request_stream',
    ]
    patch_step = ['DBOS.patch-pydantic_ai:compacted_size'] if patched else []
    assert steps == [*model_steps[:2], *patch_step, *model_steps[2:]]


async def test_dbos_server_compaction_drops_earlier_history_from_the_model_step(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """The model step is given the history from a server-side `CompactionPart` on, and sends the same request.

    Only the adapter dropped the history before the part, inside the step, so the step was given all of it. The run's
    own messages keep it, and a run outside DBOS sends the same request with the whole history.
    """
    pytest.importorskip('openai')
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_output_message import Content

    from pydantic_ai.models.openai import OpenAIResponsesModel

    from ..models.mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message

    output = ResponseOutputMessage(
        id='msg_1',
        content=cast(list[Content], [ResponseOutputText(text='done', type='output_text', annotations=[])]),
        role='assistant',
        status='completed',
        type='message',
    )
    client = MockOpenAIResponses.create_mock([response_message([output]), response_message([output])])
    given: list[list[ModelMessage]] = []

    class RecordingModel(OpenAIResponsesModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            given.append(messages)
            return await super().request(messages, model_settings, model_request_parameters)

    agent = Agent(
        RecordingModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)),
        name='dbos_server_compaction',
        capabilities=[DBOSDurability()],
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('Read the log.')]),
        ModelResponse(parts=[ToolCallPart('read_log', {}, tool_call_id='call_1')], provider_name='openai'),
        ModelRequest(parts=[ToolReturnPart('read_log', 'x' * 50_000, tool_call_id='call_1')]),
        ModelResponse(
            parts=[
                CompactionPart(
                    id='cmp_1', provider_name='openai', provider_details={'encrypted_content': 'gAAAAB-enc'}
                ),
                TextPart('The log is fine.'),
            ],
            provider_name='openai',
        ),
    ]

    @DBOS.workflow()
    async def run_durable_agent() -> list[ModelMessage]:
        return (await agent.run('And now?', message_history=history)).all_messages()

    with SetWorkflowID(str(uuid.uuid4())):
        messages = await run_durable_agent()
    assert messages[: len(history)] == history
    [step_messages] = given
    # The standing prompt, then everything from the compaction part on: no tool call or 50 KB result.
    assert [type(message) for message in step_messages] == [ModelRequest, ModelResponse, ModelRequest]
    assert step_messages[0].parts == [history[0].parts[0]]
    assert step_messages[1].parts == history[3].parts

    # Outside DBOS, the model is given the whole history, and sends the same request.
    await agent.run('And now?', message_history=history)
    assert len(given[1]) == len(history) + 1
    durable_request, plain_request = get_mock_responses_kwargs(client)
    assert durable_request == plain_request


async def test_dbos_run_compact_runs_the_compaction_as_a_step(dbos: DBOS) -> None:
    """`run(compact=...)` in a workflow compacts through the durable model, so the provider call is a DBOS step."""

    class CompactingModel(FunctionModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            return ModelResponse(
                parts=[CompactionPart(content=f'a summary of {len(request_context.messages)}, about {instructions}')]
            )

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [summary] = messages[0].parts
        assert isinstance(summary, CompactionPart)
        return ModelResponse(parts=[TextPart(f'answered from {summary.content}')])

    model = CompactingModel(
        answer, profile=ModelProfile(supports_compaction_on_demand=True, compaction_instructions='replaces_prompt')
    )
    agent = Agent(model, name='durability_run_compact', capabilities=[NativeCompaction(), DBOSDurability()])

    @DBOS.workflow()
    async def compact_durably() -> tuple[str, list[str]]:
        result = await agent.run(
            'What did I say?',
            message_history=[
                ModelRequest(parts=[UserPromptPart('Hello DBOS')]),
                ModelResponse(parts=[TextPart('Hello!')]),
            ],
            compact={'focus': 'the greeting'},
        )
        return result.output, [record.handler for record in result.compactions]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        output, handlers = await compact_durably()
    assert output == 'answered from a summary of 2, about the greeting'
    assert handlers == ['native']
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(
        ['durability_run_compact__model.compact_messages', 'durability_run_compact__model.request']
    )


async def test_dbos_compact_history_runs_the_compaction_as_a_step(dbos: DBOS) -> None:
    """`compact_history()` in a workflow is a run like any other: its compaction is a DBOS step, and nothing else is."""

    class CompactingModel(FunctionModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            return ModelResponse(
                parts=[CompactionPart(content=f'a summary of {len(request_context.messages)}, about {instructions}')]
            )

    def not_sent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('`compact_history` sends no model request')  # pragma: no cover

    after_run: list[object] = []

    async def record_after_run(ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        after_run.append(result.output)
        return result

    model = CompactingModel(
        not_sent, profile=ModelProfile(supports_compaction_on_demand=True, compaction_instructions='replaces_prompt')
    )
    agent = Agent(
        model,
        name='durability_compact_history',
        capabilities=[Hooks(after_run=record_after_run), NativeCompaction(), DBOSDurability()],
    )

    @DBOS.workflow()
    async def compact_durably() -> tuple[list[str | None], list[str]]:
        result = await agent.compact_history(
            [ModelRequest(parts=[UserPromptPart('Hello DBOS')]), ModelResponse(parts=[TextPart('Hello!')])],
            focus='the greeting',
        )
        summaries = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, CompactionPart)
        ]
        return summaries, [record.handler for record in result.compactions]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        summaries, handlers = await compact_durably()
    assert summaries == ['a summary of 2, about the greeting']
    assert handlers == ['native']
    assert after_run == [None]
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(['durability_compact_history__model.compact_messages'])


async def test_dbos_compaction_threshold_decides_the_same_on_recovery(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`CompactionThreshold` decides in the workflow with the context window the model step recorded.

    It's scoped to the native compaction, so the capability ahead of it is never asked, on recovery too.

    The first request has no recorded window, so it measures with the one the model reports and warns once. Its step
    records the window on its response, and the tool call it made reported 880 tokens of a 1000-token window, past the
    default 85%, so the run compacts before its next request. Recovering from the compaction step after the model's
    window changed replays the first request from the journal and decides again before the compaction: with the
    recorded window it still compacts, so the steps are the same. Measured with the window the model reports now, it
    wouldn't compact.
    """
    compactions: list[int] = []

    class CompactingModel(FunctionModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            compactions.append(len(request_context.messages))
            return ModelResponse(
                parts=[CompactionPart(content='a summary')], usage=RequestUsage(input_tokens=900, output_tokens=20)
            )

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(
                parts=[ToolCallPart('lookup', {})], usage=RequestUsage(input_tokens=880, output_tokens=20)
            )
        return ModelResponse(parts=[TextPart('answered')], usage=RequestUsage(input_tokens=40, output_tokens=5))

    model = CompactingModel(
        answer,
        profile=ModelProfile(
            context_window=1000, supports_compaction_on_demand=True, compaction_instructions='replaces_prompt'
        ),
    )

    class Unasked(AbstractCapability[Any]):
        async def compact_history(
            self, ctx: RunContext[Any], request: CompactionRequest
        ) -> CompactionResult | None:  # pragma: no cover
            raise AssertionError('the threshold is scoped to the native compaction')

    native = NativeCompaction()
    agent = Agent(
        model,
        name='durability_compaction_threshold',
        capabilities=[CompactionThreshold(capability=native), Unasked(), native, DBOSDurability()],
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    @DBOS.workflow()
    async def run_durably() -> list[tuple[str, str]]:
        result = await agent.run('Hello DBOS')
        return [(record.reason, record.handler) for record in result.compactions]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid), pytest.warns(UserWarning, match='no response in the history recorded one') as warned:
        assert await run_durably() == [('threshold', 'native')]
    assert len(warned) == 1
    steps = await dbos.list_workflow_steps_async(wfid)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'durability_compaction_threshold__model.request',
            'durability_compaction_threshold__model.compact_messages',
            'durability_compaction_threshold__model.request',
        ]
    )

    # Another release or pricing data reports another window: measured with it, 880 tokens would be far under 85%.
    monkeypatch.setattr(CompactingModel, 'context_window', property(lambda self: 100_000))
    compaction_step = next(
        step['function_id'] for step in steps if step['function_name'].endswith('model.compact_messages')
    )
    handle = await DBOS.fork_workflow_async(wfid, compaction_step)
    assert await handle.get_result() == [('threshold', 'native')]
    assert compactions == [1, 1]
    forked = await dbos.list_workflow_steps_async(handle.workflow_id)
    assert [step['function_name'] for step in forked] == [step['function_name'] for step in steps]


compact_history_recovery_calls: list[str] = []


class _RecoveryCompactingModel(FunctionModel):
    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        compact_history_recovery_calls.append('compact_messages')
        return ModelResponse(parts=[CompactionPart(content='a summary')])


def _answer_after_recovery(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Reached only if a recovered run took itself for a regular one and continued the conversation.
    compact_history_recovery_calls.append('model request')  # pragma: no cover
    return ModelResponse(parts=[TextPart('answered')])  # pragma: no cover


async def _crash_after_the_first_compaction(
    ctx: RunContext[None], *, result: AgentRunResult[Any]
) -> AgentRunResult[Any]:
    if compact_history_recovery_calls.count('after_run') == 0:
        compact_history_recovery_calls.append('after_run')
        raise _ProcessCrash
    compact_history_recovery_calls.append('after_run')
    return result


def _compact_history_recovery_agent(name: str, *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    model = _RecoveryCompactingModel(
        _answer_after_recovery,
        profile=ModelProfile(supports_compaction_on_demand=True, compaction_instructions='replaces_prompt'),
    )
    # Instructions give a run continuing the history something to send, which a regular run then would.
    return Agent(
        model,
        name=name,
        instructions='Be brief.',
        deps_type=type(None),
        capabilities=[Hooks[None](after_run=_crash_after_the_first_compaction), NativeCompaction(), *capabilities],
    )


compact_history_dbos_agent = DBOSAgent(_compact_history_recovery_agent('legacy_compact_history_recovery'))  # pyright: ignore[reportDeprecated]
compact_history_durability_agent = _compact_history_recovery_agent('compact_history_recovery', DBOSDurability())
COMPACT_HISTORY_RECOVERY_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('Hello DBOS')]),
    ModelResponse(parts=[TextPart('Hello!')]),
]


@DBOS.workflow()
async def compact_history_recovery_workflow() -> list[str]:
    result = await compact_history_durability_agent.compact_history(COMPACT_HISTORY_RECOVERY_HISTORY)
    return [record.handler for record in result.compactions]


@pytest.mark.parametrize('wrapper', ['DBOSAgent', 'WrapperAgent(DBOSAgent)', 'DBOSDurability'])
async def test_dbos_compact_history_recovers_as_a_compaction(dbos: DBOS, wrapper: str) -> None:
    """A recovered `compact_history()` workflow compacts again, replaying the step, and never continues the conversation.

    `DBOSAgent` runs it in a `.compact_history` workflow of its own, whose body makes the run compaction-only: the
    `.run` workflow's recorded arguments don't say it was, so recovering that one would continue the conversation.
    A `WrapperAgent` around it forwards `compact_history()` to it, so it gets the same workflow. Under
    `DBOSDurability`, recovery re-executes the caller's workflow, which calls `compact_history()` again.
    """
    compact_history_recovery_calls.clear()
    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid), pytest.raises(_ProcessCrash):
        if wrapper == 'DBOSAgent':
            await compact_history_dbos_agent.compact_history(COMPACT_HISTORY_RECOVERY_HISTORY)
        elif wrapper == 'WrapperAgent(DBOSAgent)':
            await WrapperAgent(compact_history_dbos_agent).compact_history(COMPACT_HISTORY_RECOVERY_HISTORY)
        else:
            await compact_history_recovery_workflow()
    assert compact_history_recovery_calls == ['compact_messages', 'after_run']

    # Resuming the pending workflow re-executes it under the same ID, the way recovery does.
    result = await (await DBOS.resume_workflow_async(wfid)).get_result()
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    # No model request is sent in either case: the recovered run is still a compaction.
    if wrapper != 'DBOSDurability':
        status = await DBOS.get_workflow_status_async(wfid)
        assert status is not None and status.name == 'legacy_compact_history_recovery.compact_history'
        assert result.output is None
        assert [record.handler for record in result.compactions] == ['native']
        # `DBOSAgent`'s model makes its requests DBOS steps, but not `compact_messages`, under `run(compact=)` too, so
        # the recovered workflow compacts again rather than replaying it.
        assert compact_history_recovery_calls == ['compact_messages', 'after_run', 'compact_messages', 'after_run']
        assert steps == []
    else:
        assert result == ['native']
        # The compaction replays from its step.
        assert compact_history_recovery_calls == ['compact_messages', 'after_run', 'after_run']
        assert steps == ['compact_history_recovery__model.compact_messages']


class _Survey(BaseModel):
    answer: int


@pytest.mark.moves_cache_prefix(
    reason="the Tool Output attempt sends the output tool, which the rejected Native Output attempt, that nothing cached, didn't"
)
async def test_dbos_too_complex_inferred_native_output_is_attempted_in_tool_output(dbos: DBOS) -> None:
    """The rejected attempt fails its step, and workflow code attempts the request again in Tool Output in another.

    Each workflow's first request infers Native Output again, as the run, not the process, keeps the switch.
    """
    modes: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        mode = info.model_request_parameters.output_mode
        modes.append(mode)
        if mode == 'native':
            raise ModelHTTPError.for_category(ModelSchemaTooComplexError, status_code=400, model_name='compiler')
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('look_up', {})])
        return ModelResponse(parts=[ToolCallPart('final_result', {'answer': 1})])

    def look_up() -> str:
        return 'found'

    model = CompilingModel(
        respond,
        model_name='compiler',
        profile=ModelProfile(supports_json_schema_output=True, default_structured_output_mode='native'),
    )
    agent = Agent(
        model,
        name='dbos_schema_too_complex',
        output_type=_Survey,
        tools=[look_up],
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def run_workflow() -> _Survey:
        return (await agent.run('Answer the survey.')).output

    assert await run_workflow() == _Survey(answer=1)
    assert await run_workflow() == _Survey(answer=1)
    assert modes == ['native', 'tool', 'tool'] * 2


# --- `FunctionToolset` defaults on `Tool` instances, across the upgrade that applied them ---

tool_instances_crash_armed = threading.Event()


def _call_both_tools_then_crash(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(
            parts=[ToolCallPart('first', {}, tool_call_id='1'), ToolCallPart('second', {}, tool_call_id='2')]
        )
    if tool_instances_crash_armed.is_set():
        tool_instances_crash_armed.clear()
        raise _ProcessCrash
    return ModelResponse(parts=[TextPart('done')])


@DBOS.step()
async def first_step_one() -> str:
    return 'first one'


@DBOS.step()
async def first_step_two() -> str:
    return 'first two'


@DBOS.step()
async def second_step() -> str:
    return 'second'


async def first() -> str:
    one = await first_step_one()
    # When both tools run in parallel, `second` starts its step here, between `first`'s two steps.
    await asyncio.sleep(0)
    return f'{one}, {await first_step_two()}'


async def second() -> str:
    return await second_step()


def _tool_instances_agent(name: str, toolset: FunctionToolset[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(_call_both_tools_then_crash),
        name=name,
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[DBOSDurability()],
    )


async def _force_sequential(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition:
    return replace(tool_def, sequential=True)


_shared_first = Tool(first)
# Turns on `sequential` for `_shared_first`, which the `shared_sequential` agent holds through a toolset without it.
_sequential_toolset = FunctionToolset([_shared_first], sequential=True)

_tool_instances_agents = {
    'sequential': _tool_instances_agent(
        'sequential_tool_instances', FunctionToolset([Tool(first), Tool(second)], sequential=True)
    ),
    'defer_loading': _tool_instances_agent(
        'deferred_tool_instances', FunctionToolset([Tool(first), Tool(second)], defer_loading=True)
    ),
    'shared_sequential': _tool_instances_agent(
        'shared_sequential_tool_instance', FunctionToolset([_shared_first, Tool(second)])
    ),
    'prepare_sequential': _tool_instances_agent(
        'prepare_sequential_tool_instances',
        FunctionToolset(
            [Tool(first, prepare=_force_sequential), Tool(second, prepare=_force_sequential)], sequential=True
        ),
    ),
}
_tool_instances_dbos_agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        FunctionModel(_call_both_tools_then_crash),
        name='dbos_agent_tool_instances',
        toolsets=[FunctionToolset([Tool(first), Tool(second)], sequential=True)],
    )
)


@DBOS.workflow()
async def tool_instances_workflow(flag: str) -> str:
    return (await _tool_instances_agents[flag].run('Call both tools.')).output


async def _start_tool_instances_workflow(flag: str) -> None:
    if flag == 'dbos_agent':
        await _tool_instances_dbos_agent.run('Call both tools.')
    else:
        await tool_instances_workflow(flag)


_in_parallel = ['__model.request', 'first_step_one', 'second_step', 'first_step_two', '__model.request']
_one_at_a_time = ['__model.request', 'first_step_one', 'first_step_two', 'second_step', '__model.request']


@pytest.mark.parametrize(
    ('flag', 'unpatched_steps', 'patched_steps'),
    [
        ('sequential', _in_parallel, _one_at_a_time),
        ('defer_loading', _in_parallel, ['__model.request', '__model.request']),
        ('shared_sequential', _in_parallel, _one_at_a_time),
        ('prepare_sequential', _one_at_a_time, _one_at_a_time),
        ('dbos_agent', _in_parallel, _one_at_a_time),
    ],
)
async def test_dbos_function_toolset_defaults_on_tool_instances_recover(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, flag: str, unpatched_steps: list[str], patched_steps: list[str]
) -> None:
    """A workflow started before `FunctionToolset` applied `sequential` or `defer_loading` to `Tool` instances recovers.

    Without the patch marker, the workflow lists the tools the way it did before: both calls start at once
    and neither tool is deferred, including a `Tool` that another toolset made sequential, while a tool whose
    own `prepare` makes it sequential stays sequential. A new workflow gets the toolset's value. Faking
    `DBOS.patch_async` stands in for the code before the upgrade, which never called it.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """

    async def unpatched(patch_name: str) -> bool:
        return False

    async def start_and_crash() -> str:
        workflow_id = f'tool-instances-{flag}-{uuid.uuid4()}'
        tool_instances_crash_armed.set()
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _start_tool_instances_workflow(flag)
        return workflow_id

    async def recorded_steps(workflow_id: str) -> list[str]:
        steps = await dbos.list_workflow_steps_async(workflow_id)
        return [re.sub(r'^\w+__model\.', '__model.', step['function_name']) for step in steps]

    monkeypatch.setattr(DBOS, 'patch_async', unpatched)
    unpatched_id = await start_and_crash()
    monkeypatch.undo()
    patched_id = await start_and_crash()

    assert await recorded_steps(unpatched_id) == unpatched_steps[:-1]
    assert await recorded_steps(patched_id) == [
        'DBOS.patch-pydantic_ai:function_toolset_defaults_on_tool_instances',
        *patched_steps[:-1],
    ]

    await asyncio.sleep(0.01)
    for workflow_id in (unpatched_id, patched_id):
        handle = await DBOS.resume_workflow_async(workflow_id)
        result = await handle.get_result()
        assert (result if isinstance(result, str) else result.output) == 'done'
    assert await recorded_steps(unpatched_id) == unpatched_steps
    assert (await recorded_steps(patched_id))[1:] == patched_steps


_per_run_toolset_dbos_agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_call_both_tools_then_crash), name='dbos_agent_per_run_tool_instances')
)


async def test_dbos_agent_per_run_toolset_recovers_with_recorded_tools(dbos: DBOS) -> None:
    """`DBOSAgent` recovers a per-run `FunctionToolset` from the workflow's recorded inputs, so it needs no patch gate.

    A workflow started before the upgrade recovers with the `Tool` values it started with. Turning on
    `sequential` on the caller's `Tool` instances after the crash stands in for the new `FunctionToolset`
    applying it: recovery still runs both calls at once, as recorded.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    tools = [Tool(first), Tool(second)]
    workflow_id = f'tool-instances-per-run-{uuid.uuid4()}'
    tool_instances_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _per_run_toolset_dbos_agent.run('Call both tools.', toolsets=[FunctionToolset(tools)])
    for tool in tools:
        tool.sequential = True

    await asyncio.sleep(0.01)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert (await handle.get_result()).output == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [re.sub(r'^\w+__model\.', '__model.', step['function_name']) for step in steps] == _in_parallel


async def test_dbos_tool_instance_defaults_patch_interrupted(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run whose patch probe another run's step interrupts lists the tools as before the patch, and recovers that way.

    `DBOS.patch_async` raises `DBOSPatchNondeterminismError` when another step in the workflow starts during its
    probe, before it records anything. The run then lists the tools without the toolset's `sequential`, and
    recovery, whose probe finds the run's first model request at that position, takes the same branch.

    Not a VCR test: it pins the steps DBOS records and replays; the model is a `FunctionModel`.
    """
    workflow_id = f'tool-instances-interrupted-{uuid.uuid4()}'

    async def interrupted(patch_name: str) -> bool:
        raise DBOSPatchNondeterminismError(workflow_id, patch_name, 'another step started during the probe')

    async def recorded_steps() -> list[str]:
        steps = await dbos.list_workflow_steps_async(workflow_id)
        return [re.sub(r'^\w+__model\.', '__model.', step['function_name']) for step in steps]

    monkeypatch.setattr(DBOS, 'patch_async', interrupted)
    tool_instances_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await tool_instances_workflow('sequential')
    monkeypatch.undo()
    assert await recorded_steps() == _in_parallel[:-1]

    await asyncio.sleep(0.01)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'done'
    assert await recorded_steps() == _in_parallel


@DBOS.workflow()
async def concurrent_tool_instances_workflow() -> list[str]:
    agent = _tool_instances_agents['sequential']
    results = await asyncio.gather(agent.run('Call both tools.'), agent.run('Call both tools.'))
    return [result.output for result in results]


async def test_dbos_tool_instance_defaults_patch_shared_by_concurrent_runs(dbos: DBOS) -> None:
    """Concurrent runs in one workflow share its one patch marker, and a run outside a workflow records none.

    Not a VCR test: it pins the steps DBOS records; the model is a `FunctionModel`.
    """
    workflow_id = f'tool-instances-concurrent-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        assert await concurrent_tool_instances_workflow() == ['done', 'done']
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps.count('DBOS.patch-pydantic_ai:function_toolset_defaults_on_tool_instances') == 1

    assert (await _tool_instances_agents['sequential'].run('Call both tools.')).output == 'done'


@DBOS.workflow()
async def sequential_tool_instances_runs_workflow() -> list[str]:
    agent = _tool_instances_agents['sequential']
    outputs = [(await agent.run('Call both tools.')).output for _ in range(2)]
    assert _tool_instance_defaults_patched[workflow_context()] is True
    return outputs


async def test_dbos_tool_instance_defaults_patch_cache_holds_its_result(dbos: DBOS) -> None:
    """Runs one after another in a workflow reuse its patch result, which the gate caches as a bool, not the probe task.

    The task keeps the workflow's DBOS context, the cache's weak key, alive, so a cached task would keep the entry
    for good; a bool lets the entry go with the workflow. The test checks the value rather than the cache's
    length after the workflow: the `asyncio.to_thread` worker of DBOS's last database call can still hold a
    copy of that context for a moment after the workflow returns.

    Not a VCR test: the model is a `FunctionModel`. It reads the gate's private cache because a workflow that
    outlives its cache entry is only visible as memory that a long-lived worker never gets back.
    """
    workflow_id = f'tool-instances-sequential-runs-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        assert await sequential_tool_instances_runs_workflow() == ['done', 'done']
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps.count('DBOS.patch-pydantic_ai:function_toolset_defaults_on_tool_instances') == 1


_cancelled_probe_events: dict[str, asyncio.Event] = {}


@DBOS.workflow()
async def cancelled_tool_instances_run_workflow() -> None:
    run = asyncio.ensure_future(_tool_instances_agents['sequential'].run('Call both tools.'))
    await _cancelled_probe_events['probing'].wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    probe = _tool_instance_defaults_patched[workflow_context()]
    assert isinstance(probe, asyncio.Task)
    _cancelled_probe_events['release'].set()
    await probe
    assert _tool_instance_defaults_patched[workflow_context()] is True


async def test_dbos_tool_instance_defaults_patch_cache_holds_its_result_after_cancelled_run(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run cancelled while it waits on the patch probe doesn't leave the probe task in the workflow's cache entry.

    No run is left to replace the task with its result, so the probe replaces it itself.

    Not a VCR test: the run is cancelled before its first model request. It reads the gate's private cache for
    the reasons `test_dbos_tool_instance_defaults_patch_cache_holds_its_result` gives.
    """
    probing, release = asyncio.Event(), asyncio.Event()
    real_patch_async = DBOS.patch_async

    async def slow_patch_async(patch_name: str) -> bool:
        probing.set()
        await release.wait()
        return await real_patch_async(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', slow_patch_async)
    monkeypatch.setitem(_cancelled_probe_events, 'probing', probing)
    monkeypatch.setitem(_cancelled_probe_events, 'release', release)
    with SetWorkflowID(f'tool-instances-cancelled-run-{uuid.uuid4()}'):
        await cancelled_tool_instances_run_workflow()


async def compaction_event_stream_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


@pytest.mark.parametrize('threshold', [2, 100], ids=['compacting', 'not-compacting'])
@pytest.mark.parametrize('with_handler', [False, True], ids=['without-handler', 'with-handler'])
async def test_dbos_stateless_openai_compaction_events_are_steps(
    dbos: DBOS, with_handler: bool, threshold: int
) -> None:
    """Stateless `OpenAICompaction` compacts through `compact_history`, so its compaction events reach the handler.

    With an `event_stream_handler`, the `CompactionStartEvent` and `CompactionEndEvent` it handles are two steps of
    their own, which a workflow started before the upgrade didn't record. Without one, or without a compaction, the
    steps are the ones it always had.
    """
    from pydantic_ai.models.openai import OpenAICompaction, OpenAIResponsesModel

    class Responses(OpenAIResponsesModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart('answered')], model_name=self.model_name)

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[Any] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            async with stand_in.request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                yield stream

        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            return ModelResponse(parts=[CompactionPart(content='summary', provider_name='openai')])

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'answered'

    stand_in = FunctionModel(stream_function=answer)
    name = f'stateless_openai_compaction_{with_handler}_{threshold}'
    agent = Agent(
        Responses('gpt-5.4-nano', provider=OpenAIProvider(api_key='test')),
        name=name,
        capabilities=[
            OpenAICompaction(message_count_threshold=threshold),
            DBOSDurability(event_stream_handler=compaction_event_stream_handler if with_handler else None),
        ],
    )

    @DBOS.workflow(name=f'{name}_workflow')
    async def compact_durably() -> list[str]:
        result = await agent.run(
            'And now?',
            message_history=[ModelRequest(parts=[UserPromptPart('Hi')]), ModelResponse(parts=[TextPart('Hello!')])],
        )
        return [record.handler for record in result.compactions]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        assert await compact_durably() == (['native'] if threshold == 2 else [])
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    handled = [f'{name}__event_stream_handler'] * 2
    expected = {
        (False, 2): [f'{name}__model.compact_messages', f'{name}__model.request'],
        (True, 2): [f'{name}__model.compact_messages', f'{name}__model.request_stream', *handled],
        (False, 100): [f'{name}__model.request'],
        (True, 100): [f'{name}__model.request_stream'],
    }
    assert steps == expected[with_handler, threshold]


_activation_executions: list[str] = []


class _ActivationOperations(AbstractCapability[object]):
    """A capability whose activation hooks each run a durable operation, so recovery shows where they fire."""

    def __init__(self, capability_id: str, *, defer_loading: bool = False) -> None:
        self.id = capability_id
        self.label = capability_id
        self.defer_loading = defer_loading
        if defer_loading:
            self.description = 'Loaded by the model.'

    @durable_operation('set_up')
    async def set_up(self, ctx: RunContext[object]) -> str:
        _activation_executions.append(f'{self.id}: set_up')
        return self.label

    @durable_operation('tear_down')
    async def tear_down(self, ctx: RunContext[object]) -> str:
        _activation_executions.append(f'{self.id}: tear_down')
        return self.label

    async def on_activate(self, ctx: RunContext[object]) -> None:
        await self.set_up(ctx)

    async def on_deactivate(self, ctx: RunContext[object]) -> None:
        await self.tear_down(ctx)


def _activation_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
    return ModelResponse(parts=[TextPart('done')])


activation_agent = Agent(
    FunctionModel(_activation_model_fn),
    name='activation_agent',
    capabilities=[
        _ActivationOperations('audit'),
        _ActivationOperations('ledger', defer_loading=True),
        DBOSDurability(),
    ],
)
_activation_crash_armed = threading.Event()


@DBOS.workflow()
async def _activate_then_crash_workflow() -> str:
    output = (await activation_agent.run('hi')).output
    if _activation_crash_armed.is_set():
        _activation_crash_armed.clear()
        raise _ProcessCrash
    return output


async def test_dbos_durability_activation_hooks_fire_at_the_same_points_when_the_workflow_recovers(
    dbos: DBOS,
) -> None:
    """`on_activate` runs at the run's first request and at the model's load, `on_deactivate` at the end, decided from history.

    Recovering a workflow replays its recorded steps, so the hooks fire at the same points: their operations take the
    recorded results and don't run again. Not a VCR test: it pins the steps DBOS records and recovers; the model is a
    `FunctionModel`.
    """
    _activation_executions.clear()
    workflow_id = f'activation-recovery-{uuid.uuid4()}'
    _activation_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _activate_then_crash_workflow()
    executed = list(_activation_executions)

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'done'

    assert executed == ['audit: set_up', 'ledger: set_up', 'ledger: tear_down', 'audit: tear_down']
    assert _activation_executions == executed
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == snapshot(
        [
            'activation_agent__capability__audit.set_up',
            'activation_agent__model.request',
            'activation_agent__capability__ledger.set_up',
            'activation_agent__model.request',
            'activation_agent__capability__ledger.tear_down',
            'activation_agent__capability__audit.tear_down',
        ]
    )


_per_step_hook_calls: list[str] = []
_per_step_crash_armed = threading.Event()


@dataclass
class _DroppedPerStep(AbstractCapability[object]):
    """A deferred capability whose hooks log the step they fire at."""

    async def on_activate(self, ctx: RunContext[object]) -> None:
        _per_step_hook_calls.append(f'activate at step {ctx.run_step}')

    async def on_deactivate(self, ctx: RunContext[object]) -> None:
        _per_step_hook_calls.append(f'deactivate at step {ctx.run_step}')


_dropped_per_step = _DroppedPerStep(id='ledger', description='Loaded by the model.', defer_loading=True)


def _per_step_drop_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
    if len(messages) == 3:
        return ModelResponse(parts=[ToolCallPart('checkpoint', {})])
    return ModelResponse(parts=[TextPart('done')])


per_step_drop_agent = Agent(
    FunctionModel(_per_step_drop_model_fn),
    name='per_step_drop_agent',
    capabilities=[
        DynamicCapability(
            lambda ctx: _dropped_per_step if ctx.run_step <= 1 else None, per_run_step=True, id='per_step'
        ),
        DBOSDurability(),
    ],
)


@per_step_drop_agent.tool_plain
def checkpoint() -> str:
    if _per_step_crash_armed.is_set():
        _per_step_crash_armed.clear()
        raise _ProcessCrash
    return 'saved'


@DBOS.workflow()
async def _per_step_drop_workflow() -> str:
    return (await per_step_drop_agent.run('hi')).output


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_dbos_per_step_drop_deactivates_at_the_same_step_when_the_workflow_recovers_after_it(dbos: DBOS) -> None:
    """A capability a per-step factory drops is deactivated once per execution, at the step that drops it.

    The workflow crashes after the drop, in the tool call of the step that dropped the capability. Recovering it
    replays the recorded steps and runs the hooks again, in workflow code, at the same steps. Not a VCR test: it pins
    the steps DBOS records and recovers; the model is a `FunctionModel`.
    """
    _per_step_hook_calls.clear()
    workflow_id = f'per-step-drop-recovery-{uuid.uuid4()}'
    _per_step_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises((_ProcessCrash, BaseExceptionGroup)):
        await _per_step_drop_workflow()
    first = list(_per_step_hook_calls)
    _per_step_hook_calls.clear()

    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'done'

    assert first == ['activate at step 1', 'deactivate at step 2']
    assert _per_step_hook_calls == first


@pytest.mark.parametrize('capability', ['fallback', 'retry'])
async def test_dbos_failed_attempt_timing_survives_a_replay(
    dbos: DBOS, capability: Literal['fallback', 'retry']
) -> None:
    """An attempt that failed with an error is timed in the model step, and the timing rides on the error DBOS records,
    so a recovered or forked workflow, which replays the step without running it, records the attempt as it ran."""
    calls: list[str] = []

    async def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        if capability == 'retry' and len(calls) > 1:
            return ModelResponse(parts=[TextPart('answered')])
        # real-wait: the step must take measurable time, which a replay that re-measured it wouldn't reproduce
        await asyncio.sleep(0.05)
        raise ModelHTTPError(503, 'primary', 'unavailable')

    def backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('answered')])

    agent = Agent(
        FunctionModel(primary, model_name='primary'),
        name=f'dbos_failed_attempt_timing_{capability}',
        capabilities=[
            ModelFallback('backup')
            if capability == 'fallback'
            else RetryOnModelErrors(retry_on=ModelHTTPError, initial_delay=0),
            DBOSDurability(models={'backup': FunctionModel(backup, model_name='backup')}),
        ],
    )

    @DBOS.workflow(name=f'dbos_failed_attempt_timing_{capability}')
    async def run_durable_agent() -> list[tuple[str, datetime, timedelta]]:
        result = await agent.run('Hello DBOS')
        return [
            (attempt.kind, attempt.timestamp, attempt.duration) for attempt in result.response.failed_attempts or []
        ]

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        recorded = await run_durable_agent()
    assert [kind for kind, _, _ in recorded] == [capability]
    assert recorded[0][2] >= timedelta(seconds=0.05)

    # Forking after the last step replays every step, the failed one included, without running any.
    steps = await dbos.list_workflow_steps_async(wfid)
    handle = await DBOS.fork_workflow_async(wfid, max(step['function_id'] for step in steps) + 1)
    assert await handle.get_result() == recorded
    assert len(calls) == (1 if capability == 'fallback' else 2)


recovered_user_ids: list[str | None] = []
recovered_user_agent = Agent(TestModel(call_tools=['record_user']), name='recovered_user')


@recovered_user_agent.tool
def record_user(ctx: RunContext[object]) -> str:
    recovered_user_ids.append(ctx.user_id)
    if len(recovered_user_ids) == 1:
        raise _ProcessCrash
    return 'ok'


recovered_user_dbos_agent = DBOSAgent(recovered_user_agent)  # pyright: ignore[reportDeprecated]


async def _record_compaction_user(ctx: RunContext[None]) -> None:
    recovered_user_ids.append(ctx.user_id)


recovered_compaction_user_dbos_agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
    _compact_history_recovery_agent('recovered_compaction_user', Hooks[None](before_run=_record_compaction_user))
)


@pytest.mark.parametrize('entry_point', ['run', 'compact_history'])
async def test_dbos_agent_recovered_workflow_keeps_the_user_it_inherited(dbos: DBOS, entry_point: str) -> None:
    """`DBOSAgent` records the inherited `user_id` as a workflow argument, which a recovered workflow runs with.

    A recovered workflow starts outside the run that called it, so only what was recorded can carry the user.
    """
    recovered_user_ids.clear()
    compact_history_recovery_calls.clear()

    wfid = f'inherited-user-{entry_point}'
    caller = Agent(TestModel(call_tools=['start_workflow']), name='recovered_user_caller')

    @caller.tool_plain
    async def start_workflow() -> str:
        # No `user_id` of its own: the agent run from the caller's run inherits `alice`.
        with SetWorkflowID(wfid), pytest.raises(_ProcessCrash):
            if entry_point == 'run':
                await recovered_user_dbos_agent.run('hi')
            else:
                await recovered_compaction_user_dbos_agent.compact_history(COMPACT_HISTORY_RECOVERY_HISTORY)
        return 'crashed'

    await caller.run('go', user_id='alice')
    assert recovered_user_ids == ['alice']
    await (await DBOS.resume_workflow_async(wfid)).get_result()
    assert recovered_user_ids == ['alice', 'alice']


# --- The replay patch hook a capability asks through `ctx.durability` ---

_REPLAY_PATCH = 'tests:replay_patch_hook'
replay_patch_crash_armed = threading.Event()


@dataclass
class _AsksReplayPatch(AbstractCapability[None]):
    """Asks whether the run takes a patched path as it starts, as code that adds durable units behind a patch would.

    `asks=False` stands in for the code before the patch, which never asked.
    """

    asks: bool = True
    answers: list[tuple[str, bool]] = field(default_factory=list[tuple[str, bool]])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.asks:
            self.answers.append(('run', await replay_patched(ctx, _REPLAY_PATCH)))


_asks_replay_patch = _AsksReplayPatch()


def _ask_in_unit_then_crash(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('ask_in_unit', {}, tool_call_id='ask')])
    if replay_patch_crash_armed.is_set():
        replay_patch_crash_armed.clear()
        raise _ProcessCrash
    return ModelResponse(parts=[TextPart('done')])


_replay_patch_agent = Agent(
    FunctionModel(_ask_in_unit_then_crash),
    name='dbos_replay_patch',
    deps_type=type(None),
    capabilities=[_asks_replay_patch, DBOSDurability[None]()],
)


@_replay_patch_agent.tool
async def ask_in_unit(ctx: RunContext[None]) -> str:
    # DBOS runs function tools in workflow code, so the tool opens a step of its own to ask from.
    async def ask() -> str:
        _asks_replay_patch.answers.append(('unit', await replay_patched(ctx, _REPLAY_PATCH)))
        return 'asked'

    return await DBOS.run_step_async({'name': 'ask_in_unit'}, ask)


@DBOS.workflow()
async def replay_patch_workflow() -> str:
    return (await _replay_patch_agent.run('Ask.')).output


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
async def test_dbos_replay_patch_hook_recovers_with_the_answer_the_workflow_recorded(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """A workflow recorded before the patch recovers with `_patched` `False`; one started with it recovers `True`.

    The crashed run doesn't ask when it stands for the code before the patch, so the probe on recovery finds the
    run's first model request where it looks, as it would in that code's workflow. The tool asks in a step, whose
    recorded result recovery reuses without running it again, so it gets `True` and records no marker.

    Not a VCR test: it pins the steps DBOS records and recovers; the model is a `FunctionModel`.
    """
    workflow_id = f'replay-patch-{uuid.uuid4()}'

    async def recorded_steps() -> list[str]:
        steps = await dbos.list_workflow_steps_async(workflow_id)
        return [step['function_name'] for step in steps]

    _asks_replay_patch.answers.clear()
    monkeypatch.setattr(_asks_replay_patch, 'asks', started_with_patch)
    replay_patch_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await replay_patch_workflow()
    monkeypatch.undo()
    assert _asks_replay_patch.answers == [*([('run', True)] if started_with_patch else []), ('unit', True)]
    steps = [
        *([f'DBOS.patch-{_REPLAY_PATCH}'] if started_with_patch else []),
        'dbos_replay_patch__model.request',
        'ask_in_unit',
        'dbos_replay_patch__model.request',
    ]
    assert await recorded_steps() == steps[:-1]

    _asks_replay_patch.answers.clear()
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'done'
    assert _asks_replay_patch.answers == [('run', started_with_patch)]
    assert await recorded_steps() == steps


_DECLARED_PATCH = 'tests:declared_replay_patch'


@dataclass
class _DeclaresReplayPatch(AbstractCapability[None]):
    """Declares its patch in `replay_patches` and asks it in `for_run`, as `Coder`'s bundled `Skills` does.

    `declares=False` stands in for the code before the patch, which neither declared nor asked it.
    """

    declares: bool = True
    answers: list[bool] = field(default_factory=list[bool])

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=(_DECLARED_PATCH,) if self.declares else ())

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        if self.declares:
            self.answers.append(await replay_patched(ctx, _DECLARED_PATCH))
        return self


_declares_replay_patch = _DeclaresReplayPatch()
_declared_patch_crash_armed = threading.Event()
_declared_patch_agent = Agent(
    FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
    name='dbos_declared_patch',
    deps_type=type(None),
    capabilities=[_declares_replay_patch, DBOSDurability[None]()],
)


@DBOS.workflow()
async def declared_patch_workflow() -> str:
    output = (await _declared_patch_agent.run('Go.')).output
    if _declared_patch_crash_armed.is_set():
        _declared_patch_crash_armed.clear()
        raise _ProcessCrash
    return output


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
async def test_dbos_declared_replay_patch_recovers_with_the_answer_the_workflow_recorded(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """A patch declared in `replay_patches` is asked before `for_run`, so a workflow recorded without it recovers `False`.

    Not a VCR test: it pins the steps DBOS records and recovers; the model is a `FunctionModel`.
    """
    workflow_id = f'declared-patch-{uuid.uuid4()}'
    _declares_replay_patch.answers.clear()
    monkeypatch.setattr(_declares_replay_patch, 'declares', started_with_patch)
    _declared_patch_crash_armed.set()
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await declared_patch_workflow()
    monkeypatch.undo()

    _declares_replay_patch.answers.clear()
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == 'done'
    assert _declares_replay_patch.answers == [started_with_patch]
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    assert steps == [
        *([f'DBOS.patch-{_DECLARED_PATCH}'] if started_with_patch else []),
        'dbos_declared_patch__model.request',
    ]


async def test_dbos_replay_patch_hook_is_applied_outside_a_workflow(dbos: DBOS) -> None:
    """Outside a workflow nothing recovers the run, so `_patched` is `True` without probing a marker."""
    _asks_replay_patch.answers.clear()
    assert (await _replay_patch_agent.run('Ask.')).output == 'done'
    assert _asks_replay_patch.answers == [('run', True), ('unit', True)]
