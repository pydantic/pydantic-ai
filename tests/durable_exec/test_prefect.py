from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import threading
import uuid
import warnings
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Callable,
    Generator,
    Iterator,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
from opentelemetry.trace import get_tracer
from packaging.version import Version
from pydantic import BaseModel, Field
from pydantic.errors import PydanticUserError
from pydantic_core import PydanticSerializationError

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentRunResultEvent,
    AgentStreamEvent,
    BinaryContent,
    CachePoint,
    CancellationToken,
    CapabilityEvent,
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CompactionPart,
    CustomEvent,
    ExternalToolset,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    FunctionToolset,
    ImageUrl,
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
    PartEndEvent,
    PartStartEvent,
    RunContext,
    RunTimedOut,
    StructuredContent,
    TextContent,
    TextPart,
    TextPartDelta,
    Tool,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai._capability_state import CapabilityStateValues
from pydantic_ai._instrumentation import include_content_ctx
from pydantic_ai._run_context import AnchoredEvidence, get_current_run_context, set_permission_layers
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    MCP,
    AbstractCapability,
    BatchModelRequests,
    Capability,
    CapabilityState,
    CompactionRequest,
    CompactionResult,
    DynamicCapability,
    Hooks,
    Instrumentation,
    ModelFallback,
    ProcessEventStream,
    ResolveModelId,
    SelectModel,
    Toolset,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapperCapability,
    durable_operation,
)
from pydantic_ai.conversation import Conversation
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.durable_exec._base import (
    BaseDurabilityCapability,
    _DynamicCallToolCacheIdentity,  # pyright: ignore[reportPrivateUsage]
    _ModelRequestCacheIdentity,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._codec import IDENTITY_CODEC, JSON_CODEC
from pydantic_ai.durable_exec._operation import (
    CapabilityOperationId,
    DurableOperationId,
    DynamicToolsetCallToolParams,
    ModelRequestId,
    ModelRequestParams,
    ToolsetCallToolId,
)
from pydantic_ai.durable_exec._toolset import (
    DurableDynamicToolset,
    DurableFunctionToolset,
    DurableMCPToolset,
    tool_def_fingerprint,
    wrap_tool_call_result,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    FallbackExceptionGroup,
    ModelAPIError,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    ModelRequestTimeout,
    ModelRetry,
    RetryModelRequest,
    RunCancelled,
    SkipModelRequest,
    SuspendedResponseExpired,
    ToolFailed,
    UnexpectedModelBehavior,
    UnsupportedSettingWarning,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    AgentInstructionSource,
    AudioUrl,
    Authority,
    CapabilityPart,
    CapabilitySource,
    CompactionSurvival,
    DataCapabilityPart,
    InstructionCapabilityPart,
    LoadCapabilityReturnPart,
    ModelMessagesTypeAdapter,
    OperatorSource,
    OperatorText,
    RunInstructionSource,
    ToolResultSource,
    ToolsetInstructionSource,
    UserSource,
    _CapabilityInstructionPart,  # pyright: ignore[reportPrivateUsage]
    _PreparedToolsRecord,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    ModelResolutionContext,
    ModelSelectionContext,
)
from pydantic_ai.models._batch_model import BatchPool
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel, StreamFunctionDef
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.realtime import (
    RealtimeModel,
    RealtimeModelProfile,
    RealtimeModelSettings,
    RealtimeSession,
    WebRTCSession,
)
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    SpanReference,
    ToolAnnotations,
    ToolDefinition,
)
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets._instruction_collection import flatten_instruction_contributions, make_contribution
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

try:
    from prefect import flow, task
    from prefect.cache_policies import INPUTS, NO_CACHE
    from prefect.context import FlowRunContext, TaskRunContext
    from prefect.utilities.hashing import hash_objects

    from pydantic_ai.durable_exec.prefect import (
        DEFAULT_PYDANTIC_AI_CACHE_POLICY,
        PrefectAgent,  # pyright: ignore[reportDeprecated]
        PrefectDurability,
        PrefectFunctionToolset,  # pyright: ignore[reportDeprecated]
        PrefectMCPToolset,  # pyright: ignore[reportDeprecated]
        PrefectModel,
        TaskConfig,
    )
    from pydantic_ai.durable_exec.prefect._cache_policies import (
        PrefectAgentInputs,
        _cacheable_value,  # pyright: ignore[reportPrivateUsage]
        _replace_run_context,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.prefect._mcp_toolset import prefectify_mcp_toolset
    from pydantic_ai.durable_exec.prefect._operation_backend import PrefectOperationConfig
    from pydantic_ai.durable_exec.prefect._toolset import with_non_retryable_errors
except ImportError:  # pragma: lax no cover
    pytest.skip('Prefect is not installed', allow_module_level=True)

try:
    import logfire
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    from fastmcp import FastMCP
    from fastmcp.client.transports import FastMCPTransport, StdioTransport
    from fastmcp.server.dependencies import get_http_request

    from pydantic_ai._mcp_compat import MCP_SDK_V2
    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server
    from tests.mcp_task_server import TASK_SERVER_UNAVAILABLE
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

try:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .responses_websocket import ScriptedSocket, responses_reply, websocket_model
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)

from .._inline_snapshot import snapshot
from ..append_only import drain_events
from ..batch_utils import FAST_BATCH_SETTINGS, SlowBatchTestModel
from ..clock_utils import LONG_TIMEOUT, Clock
from ..conftest import IsDatetime, IsSameStr, IsStr, legacy_retry_prompt_part
from ..continuation_utils import ScriptedContinuationModel, StreamSegment, scripted_response
from ..model_lifecycle_utils import LifecycleTrackingModel
from ..realtime_connections import InferredConnection
from ..rejected_response_utils import (
    ANNOUNCEMENT,
    ANSWER,
    RejectAnnouncements,
    always_announce,
    announce_then_answer,
    answer,
    is_announcement,
    reject_announcements,
)
from ..workspace_fakes import ref_workspace
from ..wrapped_retry_toolsets import failing_toolset
from .decision_spans import ShipIt, ShipItDecisionModel, decide_span_lineage
from .durable_unsupported_cases import RUN_CAPABILITY_CASES, DurableUnsupportedCapability, durable_unsupported_message
from .override_rebind_cases import REBIND_CASES, RebindCase
from .parallel_step_scenarios import VARIANTS, StepState, Variant, parallel_calls_agent
from .preamble_text import RunAndStreamResult, plain_run_and_stream, preamble_text_agents, run_and_stream
from .span_utils import drop_fastmcp_client_spans

_OPTIONAL_TASK_ROUTING = 'optional_task' if MCP_SDK_V2 else 'optional_sync'


def test_durability_codecs() -> None:
    value = [1, 2]
    assert IDENTITY_CODEC.dump(list[int], value) is value
    assert IDENTITY_CODEC.load(list[int], value) is value
    assert JSON_CODEC.dump(list[int], value) == value
    assert JSON_CODEC.load(list[int], value) == value


def test_prefect_durability_engine_spec_declares_how_flow_code_runs() -> None:
    """Flow code doesn't replay and runs on an ordinary loop.

    Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
    """
    spec = PrefectDurability.engine_spec
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (False, True)


def test_durability_engine_spec_rejects_missing_lifecycle() -> None:
    with pytest.raises(
        UserError,
        match=r"Invalid Test durability engine spec: missing toolset lifecycles for: \['dynamic'\]\.",
    ):
        DurabilityEngineSpec(
            engine_name='Test',
            durable_unit_noun='unit',
            durable_container_noun='container',
            wrapped_toolset_kinds=frozenset({'function', 'dynamic'}),
            toolset_lifecycles={'function': 'enter-always'},
        )


def test_durability_engine_spec_rejects_empty_nouns() -> None:
    with pytest.raises(
        UserError,
        match=(
            r'Invalid Test durability engine spec: `durable_unit_noun` must not be empty; '
            r'`durable_unit_plural` must not be empty; `durable_container_noun` must not be empty\.'
        ),
    ):
        DurabilityEngineSpec(
            engine_name='Test', durable_unit_noun='', durable_unit_plural='', durable_container_noun=''
        )


def test_durability_bound_agent_and_default_model_id_accessors() -> None:
    capability = PrefectDurability(name='accessors')
    assert capability.agent is None
    assert capability.default_model_id is None

    agent = Agent('test', name='accessors', capabilities=[capability])
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    assert bound.agent is agent
    assert bound.default_model_id == 'test'


async def test_durability_base_default_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin base defaults that concrete engines override and that public runs cannot isolate.

    Wrapper assembly, config composition, and serialization hooks are internal extension points.
    Public capability runs exercise each concrete engine's backend and event dispatch.
    """

    class FunctionOnlyDurability(PrefectDurability):
        engine_spec = replace(PrefectDurability.engine_spec, wrapped_toolset_kinds=frozenset({'function'}))

    durability = PrefectDurability(name='base-defaults')
    base = cast(BaseDurabilityCapability[Any], durability)
    function_only = FunctionOnlyDurability()
    assert function_only._wrap_leaf_toolset(FunctionToolset()) is not None  # pyright: ignore[reportPrivateUsage]
    assert function_only._wrap_leaf_toolset(DynamicToolset(lambda _: FunctionToolset())) is None  # pyright: ignore[reportPrivateUsage]
    assert (
        function_only._wrap_leaf_toolset(  # pyright: ignore[reportPrivateUsage]
            MCPToolset(FastMCPTransport(test_mcp_server))
        )
        is None
    )
    assert BaseDurabilityCapability._toolset_base_config(base, 'function') is None  # pyright: ignore[reportPrivateUsage]
    assert BaseDurabilityCapability._normalize_unit_config(base, {'x': 1}) == {'x': 1}  # pyright: ignore[reportPrivateUsage]
    resolve_tool_config = BaseDurabilityCapability._build_resolve_tool_config(base, {'base': 1})  # pyright: ignore[reportPrivateUsage]
    tool = ToolsetTool(
        toolset=FunctionToolset(),
        tool_def=ToolDefinition(name='configured', metadata={'prefect': {'tool': 2}}),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    resolved_config = resolve_tool_config(tool, 'configured')
    assert resolved_config is not False
    assert resolved_config['base'] == 1
    assert resolved_config['tool'] == 2
    assert callable(resolved_config['retry_condition_fn'])
    resolved_without_base = BaseDurabilityCapability._build_resolve_tool_config(base, {})(tool, 'configured')  # pyright: ignore[reportPrivateUsage]
    assert resolved_without_base is not False
    assert resolved_without_base['tool'] == 2
    assert callable(resolved_without_base['retry_condition_fn'])

    inline_tool = ToolsetTool(
        toolset=FunctionToolset(),
        tool_def=ToolDefinition(name='inline', metadata={'prefect': False}),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    assert resolve_tool_config(inline_tool, 'inline') is False

    assert BaseDurabilityCapability._stamp_response(base, ModelResponse(parts=[]), []) is None  # pyright: ignore[reportPrivateUsage]

    async def value() -> str:
        return 'value'

    payload = await wrap_tool_call_result(value())
    with monkeypatch.context() as patch:
        patch.setattr(
            type(durability),
            'engine_spec',
            replace(PrefectDurability.engine_spec, tool_call_result_upgrade_lenient=False),
        )
        assert durability._unwrap_tool_result(payload) == 'value'  # pyright: ignore[reportPrivateUsage]

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    agent = Agent(TestModel(), name='sequential-default', capabilities=[PrefectDurability()])
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    monkeypatch.setattr(
        PrefectDurability,
        'engine_spec',
        replace(PrefectDurability.engine_spec, sequential_tools_in_durable_context=True),
    )

    async def sequential_handler() -> Any:
        assert ToolManager(FunctionToolset()).get_parallel_execution_mode() == 'sequential'
        return object()

    @flow
    async def force_sequential() -> None:
        await bound.wrap_run(ctx, handler=sequential_handler)

    await force_sequential()


async def test_durability_engine_spec_serialization_failure_mapping() -> None:
    class NonRetryableError(Exception):
        pass

    def serialization_failure(exc: Exception) -> BaseException:
        return NonRetryableError(f'non-retryable serialization failure: {exc}')

    class JsonDurability(PrefectDurability[Any]):
        engine_spec = replace(
            PrefectDurability.engine_spec,
            codec=JSON_CODEC,
            serialization_failure=serialization_failure,
        )

    class UnmappedJsonDurability(PrefectDurability[Any]):
        engine_spec = replace(PrefectDurability.engine_spec, codec=JSON_CODEC)

    async def non_serializable() -> object:
        return object()

    mapped = JsonDurability(name='json-durability')
    with pytest.raises(NonRetryableError, match='non-retryable serialization failure') as exc_info:
        mapped._typed_result_codec(object).dump(await non_serializable())  # pyright: ignore[reportPrivateUsage]
    assert isinstance(exc_info.value.__cause__, PydanticSerializationError)

    unmapped = UnmappedJsonDurability(name='json-durability')
    with pytest.raises(PydanticSerializationError, match='Unable to serialize unknown type'):
        unmapped._typed_result_codec(object).dump(await non_serializable())  # pyright: ignore[reportPrivateUsage]

    async def serializable() -> str:
        return 'ok'

    codec = unmapped._typed_result_codec(str)  # pyright: ignore[reportPrivateUsage]
    assert codec.load(codec.dump(await serializable())) == 'ok'


def test_prefect_operation_config_routes_roles_and_tool_kinds() -> None:
    calls: list[tuple[str, object | None, str]] = []

    def tool_config(operation_id: DurableOperationId, tool: object | None, tool_name: str) -> TaskConfig:
        assert isinstance(operation_id, ToolsetCallToolId)
        calls.append((operation_id.toolset_kind, tool, tool_name))
        return TaskConfig(timeout_seconds=3)

    config = PrefectOperationConfig(
        model=TaskConfig(timeout_seconds=1),
        event=TaskConfig(timeout_seconds=2),
        capability=TaskConfig(timeout_seconds=4),
        tool=TaskConfig(timeout_seconds=5),
        resolve_tool=tool_config,
    )
    model_id = ModelRequestId(None, streaming=False, model_name='test')
    call_id = ToolsetCallToolId('function', toolset_id='tools')
    assert config.base('model', operation_id=model_id) == {'timeout_seconds': 1}
    assert config.base('event', operation_id=model_id) == {'timeout_seconds': 2}
    assert config.base('capability', operation_id=CapabilityOperationId('capability', operation='operation')) == {
        'timeout_seconds': 4
    }
    assert config.base('tool', operation_id=call_id) == {'timeout_seconds': 3}
    marker = object()
    assert config.for_tool('tool', operation_id=call_id, tool=marker, tool_name='tool') == {'timeout_seconds': 3}
    assert calls == [('function', None, ''), ('function', marker, 'tool')]


# `PrefectAgent` is deprecated in favor of `capabilities=[PrefectDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warnings here
# rather than globally in `pyproject.toml`. The `pytestmark` entries below cover warnings
# emitted *inside* test functions; the `filterwarnings` calls below cover warnings emitted
# at module import time (e.g. module-level construction of `PrefectAgent`).
warnings.filterwarnings('ignore', message='`PrefectAgent` is deprecated', category=PydanticAIDeprecationWarning)

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.filterwarnings(
        'ignore:`PrefectAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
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


@pytest.fixture(autouse=True)
def setup_logfire_instrumentation() -> Iterator[None]:
    # Set up logfire for the tests. Prefect sets the `traceparent` header, so we explicitly enable
    # distributed tracing the tests to avoid the warning.
    logfire.configure(metrics=False, distributed_tracing=False)

    yield


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect's `@flow` constructor synchronously inspects its decorated function's source."""
    return ('pydantic_ai.durable_exec.prefect',)


@contextmanager
def flow_raises(exc_type: type[Exception], exc_message: str) -> Generator[None]:
    """Helper for asserting that a Prefect flow fails with the expected error."""
    with pytest.raises(Exception) as exc_info:
        yield
    assert isinstance(exc_info.value, Exception)
    assert str(exc_info.value) == exc_message


model = OpenAIChatModel(
    'gpt-4o',
    provider=OpenAIProvider(
        api_key=os.getenv('OPENAI_API_KEY', 'mock-api-key'),
        http_client=http_client,
    ),
)

# Simple agent for basic testing
simple_agent = Agent(model, name='simple_agent')
simple_prefect_agent = PrefectAgent(simple_agent)  # pyright: ignore[reportDeprecated]


@pytest.mark.parametrize('stream', [False, True])
async def test_prefect_agent_model_tasks_use_http_for_responses_websocket(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A flow run does not implicitly own a socket across its model tasks."""
    pytest.importorskip('websockets')
    connect = AsyncMock()
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', connect)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        agent = Agent(websocket_model(client), name=f'responses_websocket_{"stream" if stream else "request"}')
        prefect_agent = PrefectAgent(agent, event_stream_handler=drain_events if stream else None)  # pyright: ignore[reportDeprecated]
        assert (await prefect_agent.run('hello')).output == 'from HTTP'
    connect.assert_not_called()


async def test_prefect_model_run_scope_outside_flow_forwards_socket_ownership(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('websockets')
    socket = ScriptedSocket()
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', AsyncMock(return_value=socket))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        model = websocket_model(client)
        wrapped = PrefectModel(model, task_config={}, get_event_stream_handler=lambda: None)
        async with wrapped._run_scope():  # pyright: ignore[reportPrivateUsage]
            response = await model.request([ModelRequest.user_text_prompt('hello')], None, ModelRequestParameters())
            assert response.text == 'ready'
            assert socket.close_count == 0
    assert len(socket.sent) == 1
    assert socket.close_count == 1


async def test_prefect_agent_rejects_a_workspace_inside_a_flow(tmp_path: Path) -> None:
    """The deprecated wrapper has no durability capability, so a workspace's operations could not run as tasks."""

    @flow
    async def run_agent() -> None:
        await simple_prefect_agent.run('Hello', workspace=LocalWorkspaceBackend(tmp_path))

    with pytest.raises(
        UserError, match='Workspaces are not supported inside a Prefect flow through the deprecated wrapper agent'
    ):
        await run_agent()


def test_prefect_agent_refuses_a_durable_unsupported_capability_when_it_wraps_the_agent() -> None:
    agent = Agent(TestModel(), name='prefect_agent_unsupported', capabilities=[DurableUnsupportedCapability()])
    with pytest.raises(UserError) as exc_info:
        PrefectAgent(agent)  # pyright: ignore[reportDeprecated]
    assert str(exc_info.value) == durable_unsupported_message(PrefectDurability.engine_spec, wrapper='PrefectAgent')


@pytest.mark.parametrize('case', [*RUN_CAPABILITY_CASES, 'override'])
async def test_prefect_agent_refuses_a_durable_unsupported_run_capability_inside_a_flow(case: str) -> None:
    """The wrapper adds no durability capability, so the capability it adds to each run gives the run its spec."""

    @flow
    async def run_agent() -> None:
        if case == 'override':
            with simple_prefect_agent.override(
                capabilities=[*simple_agent.root_capability.capabilities, DurableUnsupportedCapability()]
            ):
                await simple_prefect_agent.run('Hello')
        else:
            await simple_prefect_agent.run('Hello', capabilities=[RUN_CAPABILITY_CASES[case]()])

    with pytest.raises(UserError) as exc_info:
        await run_agent()
    assert str(exc_info.value) == durable_unsupported_message(PrefectDurability.engine_spec)


async def test_prefect_agent_rejects_cancellation_token() -> None:
    """A same-process `cancellation_token` can't cross the Prefect durable boundary, so the deprecated
    wrapper rejects it up front."""
    with pytest.raises(UserError, match='`cancellation_token` cannot be used with Prefect durable execution'):
        await simple_prefect_agent.run('Hello', cancellation_token=CancellationToken())


def test_prefect_agent_construction_warns_deprecated() -> None:
    """The `PrefectAgent` deprecation fires at runtime; the module-level filters only suppress it."""
    with pytest.warns(PydanticAIDeprecationWarning, match='`PrefectAgent` is deprecated'):
        PrefectAgent(Agent(TestModel(), name='prefect_agent_deprecation_probe'))  # pyright: ignore[reportDeprecated]


async def test_prefect_agent_rejects_model_wrappers() -> None:
    """The deprecated wrapper agent sends requests without the capabilities' model wrappers, so it refuses them."""
    agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(TestModel(), name='prefect_batched_agent', capabilities=[BatchModelRequests()])
    )
    with pytest.raises(UserError, match='`PrefectAgent` does not support capabilities that wrap the model'):
        await agent.run('hello')


@pytest.mark.parametrize('blockbuster_enabled', [False])
@pytest.mark.parametrize('flow_retries', [0, 1], ids=['first-attempt', 'retried'])
async def test_prefect_agent_compact_history_compacts_in_its_flow(blockbuster_enabled: bool, flow_retries: int) -> None:
    """`PrefectAgent.compact_history()` runs through the wrapper's run flow and ends after compacting, also when retried.

    Prefect retries a flow in the context it ran in, so the run claims the compaction-only flag only until it ends:
    the retry's run is compaction-only too. Blockbuster is off as for the other tests that start a `PrefectAgent`
    flow from async code: `@flow` inspects the decorated function's source file.
    """
    from prefect.settings import PREFECT_FLOWS_DEFAULT_RETRIES, temporary_settings

    assert blockbuster_enabled is False
    calls: list[str] = []

    class Summarize(AbstractCapability[None]):
        async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
            flow_run = FlowRunContext.get()
            calls.append(f'compact in {flow_run.flow.name if flow_run is not None and flow_run.flow else None}')
            if len(calls) <= flow_retries:
                raise RuntimeError('compaction failed')
            part = CompactionPart(content='a summary')
            return CompactionResult(messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='s')

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('model request')  # pragma: no cover
        return ModelResponse(parts=[TextPart('answered')])  # pragma: no cover

    agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            FunctionModel(answer),
            name='prefect_compact_history',
            instructions='Be brief.',
            deps_type=type(None),
            capabilities=[Summarize()],
        )
    )
    with temporary_settings({PREFECT_FLOWS_DEFAULT_RETRIES: flow_retries}):
        result = await agent.compact_history(
            [ModelRequest(parts=[UserPromptPart('Hello')]), ModelResponse(parts=[TextPart('Hello!')])]
        )
    assert calls == ['compact in prefect_compact_history Run'] * (flow_retries + 1)
    assert result.all_messages() == [ModelRequest(parts=[CompactionPart(content='a summary')])]


async def test_simple_agent_run_in_flow(allow_model_requests: None) -> None:
    """Test that a simple agent can run in a Prefect flow."""

    @flow(name='test_simple_agent_run_in_flow')
    async def run_simple_agent() -> str:
        result = await simple_prefect_agent.run('What is the capital of Mexico?')
        return result.output

    output = await run_simple_agent()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_prefect_durability_model_error_reaches_flow_with_its_type() -> None:
    """A model task's `ModelHTTPError` reaches flow code as itself, so error hooks can match on it."""

    def overloaded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(503, 'overloaded-model', body={'error': 'overloaded'}, headers={'Retry-After': '7'})

    async def describe(
        ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        assert isinstance(error, ModelHTTPError)
        return ModelResponse(parts=[TextPart(f'{type(error).__name__} {error.status_code} {error.retry_after}')])

    agent = Agent(
        FunctionModel(overloaded),
        name='prefect_durability_model_error',
        deps_type=type(None),
        capabilities=[Hooks[None](model_request_error=describe), PrefectDurability()],
    )

    @flow(name='test_prefect_durability_model_error')
    async def run_durable_agent() -> str:
        return (await agent.run('Hello Prefect')).output

    assert await run_durable_agent() == 'ModelHTTPError 503 7.0'


async def test_prefect_durability_retried_model_task_streams_a_later_execution() -> None:
    """A model task that fails after it streamed runs again as a later execution of the same response."""
    executions = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal executions
        executions += 1
        if executions == 1:
            yield 'Hel'
            raise RuntimeError('connection lost')
        yield 'Hello'

    origins: list[ModelResponseOrigin | None] = []

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, PartStartEvent):
                origins.append(event.origin)

    agent = Agent(
        FunctionModel(stream_function=stream),
        name='prefect_durability_retried_stream',
        deps_type=type(None),
        capabilities=[
            PrefectDurability(
                event_stream_handler=handler, model_task_config=TaskConfig(retries=1, retry_delay_seconds=0)
            )
        ],
    )

    @flow(name='test_prefect_durability_retried_model_task_streams_a_later_execution')
    async def run_durable_agent() -> str:
        return (await agent.run('Hello Prefect')).output

    assert await run_durable_agent() == 'Hello'

    first, second = origins
    assert first is not None and second is not None
    assert (first.execution_attempt, second.execution_attempt) == (1, 2)
    assert first.response_id == second.response_id
    assert second.supersedes(first)


class _RetryBadResponse(AbstractCapability[object]):
    """Rejects a `BAD` response with a same-model `RetryModelRequest()`."""

    async def after_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if response.text == 'BAD':
            raise RetryModelRequest()
        return response


async def test_prefect_same_model_retry_model_request_gets_a_new_response() -> None:
    """A same-model `RetryModelRequest()` gets a new model call under Prefect, not the cached rejected response.

    The rejected response never enters the history, so the second attempt's messages are the first's: only its
    attempt number distinguishes its Prefect task from the first attempt's cached one.

    Not a VCR test: it pins the tasks Prefect caches and replays; the model is a `FunctionModel`.
    """
    calls = 0

    def first_bad(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart('BAD' if calls == 1 else 'good')])

    agent = Agent(
        FunctionModel(first_bad),
        name='prefect_same_model_retry',
        capabilities=[PrefectDurability(), _RetryBadResponse()],
    )

    @flow(name='test_prefect_same_model_retry_model_request')
    async def run_flow() -> str:
        return (await agent.run('hi')).output

    assert await run_flow() == 'good'
    assert calls == 2


async def test_prefect_streamed_same_model_retry_model_request_gets_a_new_response() -> None:
    """A streamed same-model `RetryModelRequest()` gets a new streamed model call under Prefect.

    Not a VCR test: it pins the tasks Prefect caches and replays; the model is a `FunctionModel`.
    """
    calls = 0

    async def first_bad_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'BAD' if calls == 1 else 'good'

    agent = Agent(
        FunctionModel(stream_function=first_bad_stream),
        name='prefect_streamed_same_model_retry',
        capabilities=[PrefectDurability(event_stream_handler=drain_events), _RetryBadResponse()],
    )

    @flow(name='test_prefect_streamed_same_model_retry_model_request')
    async def run_flow() -> str:
        return (await agent.run('hi')).output

    assert await run_flow() == 'good'
    assert calls == 2


async def test_prefect_retry_model_request_to_another_model_gets_its_response() -> None:
    """A `RetryModelRequest()` cycle through another model back to the first gets a fresh response under Prefect.

    The move itself changes `model_id`, so this pins only that a named-model cycle works end-to-end under
    Prefect — the first model is called again after the cycle and answers. The attempt key itself is pinned
    by the same-model tests and the projection unit test.

    Not a VCR test: it pins the tasks Prefect caches and replays; the models are `FunctionModel`s.
    """
    first_calls = 0
    answering_calls = 0

    def first_bad_then_good(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal first_calls
        first_calls += 1
        return ModelResponse(parts=[TextPart('BAD' if first_calls == 1 else 'good')])

    def answering_bad(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal answering_calls
        answering_calls += 1
        return ModelResponse(parts=[TextPart('BAD')])

    class CycleModels(AbstractCapability[object]):
        async def after_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if response.text == 'BAD':
                raise RetryModelRequest('answering' if request_context.attempt == 1 else 'first')
            return response

    agent = Agent(
        'first',
        name='prefect_retry_cycle',
        capabilities=[
            PrefectDurability(
                models={
                    'first': FunctionModel(first_bad_then_good, model_name='first'),
                    'answering': FunctionModel(answering_bad, model_name='answering'),
                }
            ),
            CycleModels(),
        ],
    )

    @flow(name='test_prefect_retry_model_request_to_another_model')
    async def run_flow() -> str:
        return (await agent.run('hi')).output

    assert await run_flow() == 'good'
    assert first_calls == 2
    assert answering_calls == 1


async def test_prefect_retried_flow_replays_a_later_attempt_without_new_model_calls() -> None:
    """A retried flow recomputes attempt 2's key and hits its own cached task, with no further model calls.

    The first flow attempt completes the run (`BAD` rejected, `good` answered) and then fails, so Prefect
    retries the flow. On the retry the first attempt's cached `BAD` replays and is rejected again, and the
    second attempt's recomputed key must hit the second attempt's cached `good` task.

    Not a VCR test: it pins the tasks Prefect caches and replays; the model is a `FunctionModel`.
    """
    calls = 0
    flow_attempts = 0

    def first_bad(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart('BAD' if calls == 1 else 'good')])

    agent = Agent(
        FunctionModel(first_bad),
        name='prefect_retried_flow_same_model_retry',
        capabilities=[PrefectDurability(), _RetryBadResponse()],
    )

    @flow(retries=1, name='test_prefect_retried_flow_same_model_retry')
    async def run_flow() -> str:
        nonlocal flow_attempts
        flow_attempts += 1
        output = (await agent.run('hi')).output
        if flow_attempts == 1:
            raise RuntimeError('retry the flow')
        return output

    assert await run_flow() == 'good'
    assert flow_attempts == 2
    assert calls == 2


@pytest.mark.parametrize('where', ['tool-task', 'user-task', 'flow-code'])
async def test_prefect_durability_submit_output_needs_the_tool_in_flow_code(where: str) -> None:
    """`submit_output()` is refused in a task, whose recorded result a retry replays, and works in flow code.

    That includes a task the tool's own code runs, not only the one the agent runs the tool in.
    """

    @task(cache_policy=NO_CACHE)
    async def submit_in_a_task(ctx: RunContext[None]) -> None:
        await ctx.submit_output('final_result', {'response': 'submitted'})

    async def finish(ctx: RunContext[None]) -> str:
        if where == 'user-task':
            await submit_in_a_task(ctx)
        else:
            await ctx.submit_output('final_result', {'response': 'submitted'})
        return 'done'

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('finish', {})])

    toolset = FunctionToolset[None](id='submit-tools')
    toolset.add_function(finish, metadata=None if where == 'tool-task' else {'prefect': False})
    agent = Agent(
        FunctionModel(model),
        name=f'prefect_durability_submit_output_{where}',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[PrefectDurability()],
    )

    @flow(name=f'test_prefect_durability_submit_output_{where}')
    async def run_durable_agent() -> str:
        return (await agent.run('Finish')).output

    if where == 'flow-code':
        assert await run_durable_agent() == 'submitted'
    else:
        with pytest.raises(UserError, match='cannot be called from a tool that runs as a durable step or task'):
            await run_durable_agent()


class _CopyCalls(AbstractCapability[None]):
    """A tool counts its calls in `tool_access='copy'` state, from inside its task."""

    counts: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], tool_access='copy')


async def test_prefect_durability_copy_capability_state_survives_cached_tool_tasks() -> None:
    """Each tool task gets the value the flow holds, and its change comes back in its result, cached ones included.

    Not a VCR test: it pins the tasks Prefect caches and replays; the model is a `FunctionModel`.
    """
    counter = _CopyCalls()
    tool_runs: list[int] = []

    async def count_call(ctx: RunContext[None]) -> int:
        counts = counter.counts(ctx)
        counts.append('call')
        tool_runs.append(len(counts))
        return len(counts)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(returns) < 2:
            return ModelResponse(parts=[ToolCallPart('count_call', {}, tool_call_id=f'call-{len(returns)}')])
        return ModelResponse(parts=[TextPart(f'counted {returns[-1].content}')])

    agent = Agent(
        FunctionModel(model),
        name='prefect_durability_copy_state',
        deps_type=type(None),
        tools=[count_call],
        # Cached by input alone, so a second flow run replays each tool task's result.
        capabilities=[counter, PrefectDurability(tool_task_config=TaskConfig(cache_policy=PrefectAgentInputs()))],
    )
    prompt = f'Count {uuid.uuid4()}'

    @flow(name='test_prefect_durability_copy_state')
    async def run_durable_agent() -> str:
        return (await agent.run(prompt)).output

    # The second task started from the change the first one recorded.
    assert await run_durable_agent() == 'counted 2'
    assert tool_runs == [1, 2]
    # A second flow run with the same inputs gets each task's result from the cache, change included.
    assert await run_durable_agent() == 'counted 2'
    assert tool_runs == [1, 2]


async def test_prefect_durability_a_tool_call_made_inside_a_task_records_its_state_change_in_that_task() -> None:
    """A tool task's call through the run's tool manager records its change in that task's result.

    So a flow run that takes the outer task from the cache, without running it or the nested call, has the change. The
    nested call starts from the outer task's own change, so the two don't conflict on the first run either.

    Not a VCR test: it pins the tasks Prefect caches and replays; the model is a `FunctionModel`.
    """
    counter = _CopyCalls()
    inner_runs: list[str] = []

    async def outer(ctx: RunContext[None]) -> str:
        counter.counts(ctx).append('outer')
        assert ctx.tool_manager is not None
        await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested'))
        return 'outer done'

    async def inner(ctx: RunContext[None]) -> str:
        inner_runs.append('inner')
        counter.counts(ctx).append('inner')
        return 'inner done'

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('outer', {}, tool_call_id='call-outer')])
        return ModelResponse(parts=[TextPart('done')])

    class _Reports(AbstractCapability[None]):
        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            reports.append(list(counter.counts(ctx)))
            return result

    reports: list[list[str]] = []
    agent = Agent(
        FunctionModel(model),
        name='prefect_durability_nested_copy_state',
        deps_type=type(None),
        tools=[outer, inner],
        capabilities=[
            counter,
            _Reports(),
            PrefectDurability(tool_task_config=TaskConfig(cache_policy=PrefectAgentInputs())),
        ],
    )
    prompt = f'Nest {uuid.uuid4()}'

    @flow(name='test_prefect_durability_nested_copy_state')
    async def run_durable_agent() -> str:
        return (await agent.run(prompt)).output

    assert await run_durable_agent() == 'done'
    assert reports == [['outer', 'inner']]
    assert inner_runs == ['inner']
    # The second flow run takes the outer task's result from the cache, the nested call's change included.
    assert await run_durable_agent() == 'done'
    assert reports == [['outer', 'inner']] * 2
    assert inner_runs == ['inner']


@pytest.mark.parametrize(
    ('rebuilt', 'difference'),
    [
        pytest.param('requires_approval', "`kind` is 'unapproved' rather than 'function'", id='requires_approval'),
        pytest.param('other_arguments', '`parameters_json_schema` differs', id='other_arguments'),
    ],
)
async def test_prefect_durability_refuses_dynamic_tool_rebuilt_differently_in_task(
    rebuilt: str, difference: str
) -> None:
    """A tool the factory rebuilds differently in the call task is refused, not run under the dispatched definition.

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
        name=f'prefect_durability_rebuilt_tool_{rebuilt}',
        deps_type=type(None),
        toolsets=[DynamicToolset(refund_toolset, id='refund_toolset')],
        capabilities=[PrefectDurability()],
    )

    @flow(name=f'test_prefect_durability_rebuilt_tool_{rebuilt}')
    async def run_durable_agent() -> str:
        return (await agent.run('go')).output

    with pytest.raises(UserError) as exc_info:
        await run_durable_agent()
    assert str(exc_info.value) == (
        "Tool 'refund' in dynamic toolset 'refund_toolset' was rebuilt inside the durable unit differently from "
        f'the definition it was discovered with: {difference}. The dynamic toolset function returned a different tool '
        'for the call than at discovery, so the call was refused rather than run under a definition it does not '
        'match. Make the function return the same tool for a given name regardless of call-time context such as '
        '`ctx.usage`, which differs between discovery and the call.'
    )
    assert ran == []


class Deps(BaseModel):
    country: str


async def event_stream_handler(
    ctx: RunContext[Deps],
    stream: AsyncIterable[AgentStreamEvent],
):
    logfire.info(f'{ctx.run_step=}')
    async for event in stream:
        logfire.info('event', event=event)


async def runtime_event_stream_handler(
    ctx: RunContext[object],
    stream: AsyncIterable[AgentStreamEvent],
):
    logfire.info(f'{ctx.run_step=}')
    async for event in stream:
        logfire.info('runtime_event', event=event)


async def get_country(ctx: RunContext[Deps]) -> str:
    return ctx.deps.country


class WeatherArgs(BaseModel):
    city: str


@task(name='get_weather')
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
    capabilities=[Instrumentation(settings=InstrumentationSettings())],
    name='complex_agent',
)
complex_prefect_agent = PrefectAgent(complex_agent, event_stream_handler=event_stream_handler)  # pyright: ignore[reportDeprecated]


async def runtime_handler_stream_function(messages: list[ModelMessage], agent_info: AgentInfo) -> AsyncIterator[str]:
    del messages, agent_info
    yield 'Hello'
    yield ' world'


runtime_handler_stream_agent = Agent(
    FunctionModel(stream_function=runtime_handler_stream_function),
    name='runtime_handler_stream_agent',
)
runtime_handler_stream_prefect_agent = PrefectAgent(runtime_handler_stream_agent)  # pyright: ignore[reportDeprecated]


@pytest.mark.subprocess(
    reason='runs MCP server over stdio to keep FastMCP 3 in-process OTel spans out of the Logfire snapshot'
)
async def test_complex_agent_run_in_flow(allow_model_requests: None, capfire: CaptureLogfire) -> None:
    """Test a complex agent with tools, MCP servers, and event stream handler."""

    @flow(name='test_complex_agent_run_in_flow')
    async def run_complex_agent() -> Response:
        # Use sequential tool calls to avoid flaky test due to non-deterministic ordering
        with Agent.parallel_tool_call_execution_mode('sequential'):
            result = await complex_prefect_agent.run(
                'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
            )
        return result.output

    # Prefect sets the `traceparent` header, so we explicitly disable distributed tracing for the tests to avoid the warning,
    # but we can't set that configuration for the capfire fixture, so we ignore the warning here.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        output = await run_complex_agent()
    assert output == snapshot(
        Response(
            answers=[
                Answer(label='Capital of the country', answer='Mexico City'),
                Answer(label='Weather in the capital', answer='Sunny'),
                Answer(label='Product name', answer='Pydantic AI'),
            ]
        )
    )

    # Verify logfire instrumentation with full span tree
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
    root_span = None
    for basic_span in basic_spans_by_id.values():
        if basic_span.parent_id is None:
            root_span = basic_span
        else:
            parent_id = basic_span.parent_id
            parent_span = basic_spans_by_id[parent_id]
            parent_span.children.append(basic_span)

    assert root_span is not None
    drop_fastmcp_client_spans(root_span)

    assert root_span == snapshot(
        BasicSpan(
            content=IsStr(regex=r'\w+-\w+'),  # Random Prefect flow run name
            children=[
                BasicSpan(
                    # logfire < 5.5 says 'trace context'
                    content=IsStr(regex=r'Found propagated (trace )?context\. See .+')
                ),
                BasicSpan(
                    content=IsStr(regex=r'\w+-\w+'),  # Random Prefect flow run name
                    children=[
                        BasicSpan(
                            content='complex_agent run',
                            children=[
                                BasicSpan(content='tools/list'),
                                BasicSpan(
                                    content='chat gpt-4o',
                                    children=[
                                        BasicSpan(
                                            content=IsStr(regex=r'Model Request \(Streaming\): gpt-4o-\w+'),
                                            children=[
                                                BasicSpan(content='ctx.run_step=1'),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"get_country","args":"","tool_call_id":"call_rI3WKPYvVwlOgCGRjsPP2hEx","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"previous_part_kind":null,"canonical_system":null,"event_kind":"part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"{}","tool_call_id":"call_rI3WKPYvVwlOgCGRjsPP2hEx","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"get_country","args":"{}","tool_call_id":"call_rI3WKPYvVwlOgCGRjsPP2hEx","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"next_part_kind":null,"canonical_system":null,"event_kind":"part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content='{"part":{"tool_name":"get_country","args":"{}","tool_call_id":"call_rI3WKPYvVwlOgCGRjsPP2hEx","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"args_valid":true,"event_kind":"function_tool_call"}'
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content='running tool: get_country',
                                    children=[BasicSpan(content=IsStr(regex=r'Call Tool: get_country-\w+'))],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=1'),
                                        BasicSpan(
                                            content=IsStr(
                                                regex=r'\{"part":\{"tool_name":"get_country","content":"Mexico","tool_call_id":"call_rI3WKPYvVwlOgCGRjsPP2hEx","tool_kind":null,"ui_visibility":null,"metadata":null,"timestamp":"[^"]+","outcome":"success","retry":null,"answered_by":null,"part_kind":"tool-return"\},"content":null,"event_kind":"function_tool_result"\}'
                                            )
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content='chat gpt-4o',
                                    children=[
                                        BasicSpan(
                                            content=IsStr(regex=r'Model Request \(Streaming\): gpt-4o-\w+'),
                                            children=[
                                                BasicSpan(content='ctx.run_step=2'),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"get_weather","args":"","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"previous_part_kind":null,"canonical_system":null,"event_kind":"part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"{\\"ci","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"ty\\": ","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\"Mexic","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"o Ci","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"ty\\"}","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"get_weather","args":"{\\"city\\": \\"Mexico City\\"}","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"next_part_kind":"tool-call","canonical_system":null,"event_kind":"part_end"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":1,"part":{"tool_name":"get_product_name","args":"","tool_call_id":"call_SkGkkGDvHQEEk0CGbnAh2AQw","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"previous_part_kind":"tool-call","canonical_system":null,"event_kind":"part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":1,"delta":{"tool_name_delta":null,"args_delta":"{}","tool_call_id":"call_SkGkkGDvHQEEk0CGbnAh2AQw","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":1,"part":{"tool_name":"get_product_name","args":"{}","tool_call_id":"call_SkGkkGDvHQEEk0CGbnAh2AQw","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"next_part_kind":null,"canonical_system":null,"event_kind":"part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part":{"tool_name":"get_weather","args":"{\\"city\\": \\"Mexico City\\"}","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"args_valid":true,"event_kind":"function_tool_call"}'
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content='{"part":{"tool_name":"get_product_name","args":"{}","tool_call_id":"call_SkGkkGDvHQEEk0CGbnAh2AQw","tool_kind":null,"ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"args_valid":true,"event_kind":"function_tool_call"}'
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content='running tool: get_weather',
                                    children=[
                                        BasicSpan(
                                            content=IsStr(regex=r'Call Tool: get_weather-\w+'),
                                            children=[BasicSpan(content=IsStr(regex=r'get_weather-\w+'))],
                                        )
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content=IsStr(
                                                regex=r'\{"part":\{"tool_name":"get_weather","content":"sunny","tool_call_id":"call_NS4iQj14cDFwc0BnrKqDHavt","tool_kind":null,"ui_visibility":null,"metadata":null,"timestamp":"[^"]+","outcome":"success","retry":null,"answered_by":null,"part_kind":"tool-return"\},"content":null,"event_kind":"function_tool_result"\}'
                                            )
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content='running tool: get_product_name',
                                    children=[
                                        BasicSpan(
                                            content=IsStr(regex=r'Call MCP Tool: get_product_name-\w+'),
                                            children=[BasicSpan(content='tools/call get_product_name')],
                                        )
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=2'),
                                        BasicSpan(
                                            content=IsStr(
                                                regex=r'\{"part":\{"tool_name":"get_product_name","content":"Pydantic AI","tool_call_id":"call_SkGkkGDvHQEEk0CGbnAh2AQw","tool_kind":null,"ui_visibility":null,"metadata":null,"timestamp":"[^"]+","outcome":"success","retry":null,"answered_by":null,"part_kind":"tool-return"\},"content":null,"event_kind":"function_tool_result"\}'
                                            )
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content='chat gpt-4o',
                                    children=[
                                        BasicSpan(
                                            content=IsStr(regex=r'Model Request \(Streaming\): gpt-4o-\w+'),
                                            children=[
                                                BasicSpan(content='ctx.run_step=3'),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"final_result","args":"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","tool_kind":"output","ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"previous_part_kind":null,"canonical_system":null,"event_kind":"part_start"}'
                                                ),
                                                BasicSpan(
                                                    content='{"tool_name":"final_result","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","event_kind":"final_result"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"{\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"answers","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":[","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"{\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"label","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"Capital","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" of","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" the","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" country","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\",\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"answer","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"Mexico","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" City","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\"},{\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"label","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"Weather","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" in","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" the","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" capital","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\",\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"answer","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"Sunny","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\"},{\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"label","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"Product","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" name","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\",\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"answer","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\":\\"","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"P","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"yd","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"antic","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":" AI","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"\\"}","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"delta":{"tool_name_delta":null,"args_delta":"]}","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","provider_name":null,"provider_details":null,"part_delta_kind":"tool_call"},"event_kind":"part_delta"}'
                                                ),
                                                BasicSpan(
                                                    content='{"index":0,"part":{"tool_name":"final_result","args":"{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product name\\",\\"answer\\":\\"Pydantic AI\\"}]}","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","tool_kind":"output","ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"next_part_kind":null,"canonical_system":null,"event_kind":"part_end"}'
                                                ),
                                            ],
                                        )
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content='{"part":{"tool_name":"final_result","args":"{\\"answers\\":[{\\"label\\":\\"Capital of the country\\",\\"answer\\":\\"Mexico City\\"},{\\"label\\":\\"Weather in the capital\\",\\"answer\\":\\"Sunny\\"},{\\"label\\":\\"Product name\\",\\"answer\\":\\"Pydantic AI\\"}]}","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","tool_kind":"output","ui_visibility":null,"id":null,"provider_name":null,"provider_details":null,"part_kind":"tool-call"},"args_valid":true,"event_kind":"output_tool_call"}'
                                        ),
                                    ],
                                ),
                                BasicSpan(
                                    content=IsStr(regex=r'Handle Stream Event-\w+'),
                                    children=[
                                        BasicSpan(content='ctx.run_step=3'),
                                        BasicSpan(
                                            content=IsStr(
                                                regex=r'\{"part":\{"tool_name":"final_result","content":"Final result processed\.","tool_call_id":"call_QcKhHXwXzqOXJUUHJb1TB2V5","tool_kind":"output","ui_visibility":null,"metadata":null,"timestamp":"[^"]+","outcome":"success","retry":null,"answered_by":null,"part_kind":"tool-return"\},"event_kind":"output_tool_result"\}'
                                            )
                                        ),
                                    ],
                                ),
                            ],
                        )
                    ],
                ),
            ],
        )
    )


@pytest.mark.subprocess(
    reason="runs `complex_agent`'s stdio `tests.mcp_server` transport",
    conditional=True,
)
async def test_multiple_agents(allow_model_requests: None) -> None:
    """Test that multiple agents can run in a Prefect flow."""

    @flow(name='test_multiple_agents')
    async def run_multiple_agents() -> tuple[str, Response]:
        result1 = await simple_prefect_agent.run('What is the capital of Mexico?')
        result2 = await complex_prefect_agent.run(
            'Tell me: the capital of the country; the weather there; the product name', deps=Deps(country='Mexico')
        )
        return result1.output, result2.output

    output1, output2 = await run_multiple_agents()
    assert output1 == snapshot('The capital of Mexico is Mexico City.')
    assert output2 == snapshot(
        Response(
            answers=[
                Answer(label='Capital of the Country', answer='The capital of Mexico is Mexico City.'),
                Answer(label='Weather in the Capital', answer='The weather in Mexico City is currently sunny.'),
                Answer(label='Product Name', answer='The product name is Pydantic AI.'),
            ]
        )
    )


async def test_prefect_agent_run_in_flow_with_runtime_event_stream_handler(
    allow_model_requests: None, capfire: CaptureLogfire
) -> None:
    @flow(name='test_prefect_agent_run_in_flow_with_runtime_event_stream_handler')
    async def run_agent() -> AgentRunResult[str]:
        return await runtime_handler_stream_prefect_agent.run(
            'Say hello', event_stream_handler=runtime_event_stream_handler
        )

    result = await run_agent()
    assert result.output == snapshot('Hello world')

    exported_messages = [
        attributes['logfire.msg']
        for span in capfire.exporter.exported_spans_as_dict()
        if (attributes := span.get('attributes')) and attributes.get('logfire.msg') == 'runtime_event'
    ]
    assert exported_messages != []


async def test_prefect_agent_iter_in_flow_fires_event_stream_handler(
    allow_model_requests: None, capfire: CaptureLogfire
) -> None:
    """`agent.iter()` inside a Prefect flow delivers events to the durable `event_stream_handler`.

    The handler used to be skipped entirely under `iter()`, because `wrap_run_event_stream` was
    applied by `run()`/`run_stream()` rather than by the node stream primitives.
    """
    agent = Agent(
        FunctionModel(stream_function=runtime_handler_stream_function),
        name='iter_handler_stream_agent',
        capabilities=[PrefectDurability(event_stream_handler=runtime_event_stream_handler)],
    )

    @flow(name='test_prefect_agent_iter_in_flow_fires_event_stream_handler')
    async def run_iter_flow() -> str | None:
        async with agent.iter('Say hello') as run:
            async for _node in run:
                pass
        assert run.result is not None
        return run.result.output

    assert await run_iter_flow() == snapshot('Hello world')

    exported_messages = [
        attributes['logfire.msg']
        for span in capfire.exporter.exported_spans_as_dict()
        if (attributes := span.get('attributes')) and attributes.get('logfire.msg') == 'runtime_event'
    ]
    assert exported_messages != []


_rejection_events: list[AgentStreamEvent] = []


async def _collect_rejection_events(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _rejection_events.append(event)


@pytest.mark.parametrize('source', ['output validator', 'after_model_request'])
async def test_prefect_reports_a_rejected_streamed_response_between_the_attempts(
    allow_model_requests: None, source: str
) -> None:
    """In a Prefect flow, the rejected response's events, then `ModelResponseRejectedEvent`, then the retry's events.

    Each event reaches the handler in a task of its own, so the order is the order the flow dispatches them in. An
    `after_model_request` verdict is waited for in the step's stream, so it holds the same order.
    """
    _rejection_events.clear()
    durability = PrefectDurability(event_stream_handler=_collect_rejection_events)
    agent = Agent(
        FunctionModel(stream_function=announce_then_answer),
        name='rejection_stream_agent',
        capabilities=[durability, RejectAnnouncements()] if source == 'after_model_request' else [durability],
    )
    if source == 'output validator':
        agent.output_validator(reject_announcements)

    @flow(name='test_prefect_reports_a_rejected_streamed_response_between_the_attempts')
    async def run_flow() -> str:
        return (await agent.run('When does the store open?')).output

    assert await run_flow() == ANSWER
    assert [event.event_kind for event in _rejection_events] == snapshot(
        ['part_start', 'final_result', 'part_end', 'model_response_rejected', 'part_start', 'final_result', 'part_end']
    )


async def test_prefect_streamed_response_rejected_for_another_attempt_is_reported_between_the_attempts(
    allow_model_requests: None,
) -> None:
    """In a Prefect flow, the rejected attempt's events, then `ModelResponseRejectedEvent`, then the next attempt's.

    Each attempt streams in its own task, and `ModelFallback` judges the response in the flow once the step's stream
    has read it, so the rejection is dispatched between the two tasks.

    Not a VCR test: it pins the tasks Prefect runs; the model is a `FunctionModel`.
    """
    _rejection_events.clear()
    stream_task_names: list[str] = []

    async def announce_in_task(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        stream_task_names.append(task_run_context.task.name)
        async for chunk in always_announce(messages, info):
            yield chunk

    async def answer_in_task(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        stream_task_names.append(task_run_context.task.name)
        async for chunk in answer(messages, info):
            yield chunk

    agent = Agent(
        FunctionModel(stream_function=announce_in_task, model_name='announcing'),
        name='reattempt_stream_agent',
        capabilities=[
            ModelFallback('answering', fallback_on=is_announcement),
            PrefectDurability(
                event_stream_handler=_collect_rejection_events,
                models={'answering': FunctionModel(stream_function=answer_in_task, model_name='answering')},
            ),
        ],
    )

    @flow(name='test_prefect_streamed_response_rejected_for_another_attempt')
    async def run_flow() -> tuple[str, list[str]]:
        result = await agent.run('When does the store open?')
        return result.output, [attempt.model_name or '' for attempt in result.response.failed_attempts or []]

    assert await run_flow() == (ANSWER, ['announcing'])
    assert stream_task_names == snapshot(
        ['Model Request (Streaming): announcing', 'Model Request (Streaming): answering']
    )
    assert [event.event_kind for event in _rejection_events] == snapshot(
        ['part_start', 'final_result', 'part_end', 'model_response_rejected', 'part_start', 'final_result', 'part_end']
    )
    rejected = next(event for event in _rejection_events if isinstance(event, ModelResponseRejectedEvent))
    assert rejected.response.text == ANNOUNCEMENT
    assert isinstance(rejected.reason, ModelRequestAttempt)


async def _announce_then_look_up(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """Announce a lookup, look it up once asked again, then answer."""
    if len(messages) == 1:
        yield ANNOUNCEMENT
    elif any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        yield ANSWER
    else:
        yield {0: DeltaToolCall(name='look_up_opening_hours', json_args='{}', tool_call_id='look_up')}


async def test_prefect_flow_retry_after_the_rejection_dispatch_appears_replays_the_later_event_handlers(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flow first run by a release that didn't dispatch `ModelResponseRejectedEvent` replays its later events.

    The rejection's dispatch counts on its own sequence key, so it doesn't shift the shared event counter that the
    later events' task keys carry. On the retry the rejection reaches the handler for the first time, and the tool
    events after it replay their recorded handler runs instead of running the handler again.
    """
    handled: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            handled.append(event.event_kind)

    agent = Agent(
        FunctionModel(stream_function=_announce_then_look_up),
        name='rejection_upgrade_replay_agent',
        capabilities=[PrefectDurability[object](event_stream_handler=handler)],
    )
    agent.output_validator(reject_announcements)

    @agent.tool_plain
    def look_up_opening_hours() -> str:
        return '9 am'

    dispatch = PrefectDurability._dispatch_event_stream_event  # pyright: ignore[reportPrivateUsage]
    attempts = 0

    async def dispatch_as_released_before_the_event(
        self: PrefectDurability[object], ctx: RunContext[object], event: AgentStreamEvent
    ) -> None:
        if attempts == 1 and isinstance(event, ModelResponseRejectedEvent):
            return
        await dispatch(self, ctx, event)

    monkeypatch.setattr(PrefectDurability, '_dispatch_event_stream_event', dispatch_as_released_before_the_event)

    @flow(retries=1, name='test_prefect_flow_retry_after_the_rejection_dispatch_appears')
    async def upgraded_between_attempts() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('When does the store open?')
        if attempts == 1:
            raise RuntimeError('retried by the upgraded release')
        return result.output

    assert await upgraded_between_attempts() == ANSWER
    assert attempts == 2
    assert [kind for kind in handled if not kind.startswith('part_') and kind != 'final_result'] == snapshot(
        ['function_tool_call', 'function_tool_result', 'model_response_rejected']
    )


async def test_prefect_flow_retry_past_a_cut_short_stream_replays_the_rejection_handler(
    allow_model_requests: None,
) -> None:
    """A flow retry past a stream `wrap_model_request` cut short replays the handler run for its rejection (#15349).

    The model task streams to completion, so the cut happens while the flow replays the completed stream. The
    rejection's attempt is timed by the model task, whose cached result the retry hands over, so the rejection's
    handler task gets the same cache key.
    """
    # Per flow attempt: the first part was seen, and the stream was cut short.
    attempts: list[tuple[asyncio.Event, asyncio.Event]] = []
    handled: list[str] = []

    class CutShort(AbstractCapability[object]):
        async def wrap_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            first_part_seen, stream_cut = attempts[-1]
            handler_task = asyncio.ensure_future(handler(request_context))
            await first_part_seen.wait()
            handler_task.cancel()
            await asyncio.gather(handler_task, return_exceptions=True)
            stream_cut.set()
            raise SkipModelRequest(ModelResponse(parts=[TextPart(content='Blocked.')]))

        async def wrap_run_event_stream(
            self, ctx: RunContext[object], *, stream: AsyncIterable[AgentStreamEvent]
        ) -> AsyncIterable[AgentStreamEvent]:
            first_part_seen, stream_cut = attempts[-1]
            async for event in stream:
                yield event
                if isinstance(event, PartStartEvent) and not first_part_seen.is_set():
                    first_part_seen.set()
                    # Before the next part, as the cut leaves it unsent.
                    await stream_cut.wait()

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Leaked '
        yield 'answer.'

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, ModelResponseRejectedEvent):
                handled.append(repr(event.reason))

    agent = Agent(
        FunctionModel(stream_function=stream_function),
        name='cut_short_retry_agent',
        capabilities=[CutShort(), PrefectDurability[object](event_stream_handler=handler)],
    )

    @flow(retries=1, name='test_prefect_flow_retry_past_a_cut_short_stream')
    async def retried_after_the_cut() -> str:
        attempts.append((asyncio.Event(), asyncio.Event()))
        result = await agent.run('When does the store open?')
        if len(attempts) == 1:
            raise RuntimeError('retried')
        return result.output

    assert await retried_after_the_cut() == 'Blocked.'
    assert len(attempts) == 2
    assert len(handled) == 1


async def test_event_stream_handler_property_outside_flow() -> None:
    # Outside a Prefect flow, the `event_stream_handler` property resolves to the effective handler
    # directly, rather than the in-flow per-event dispatcher.
    agent = Agent(TestModel(), name='event_stream_handler_property_agent')
    prefect_agent = PrefectAgent(agent, event_stream_handler=runtime_event_stream_handler)  # pyright: ignore[reportDeprecated]
    assert prefect_agent.event_stream_handler is runtime_event_stream_handler


async def test_agent_requires_name() -> None:
    """Test that PrefectAgent requires a name."""
    agent_without_name = Agent(model)

    with pytest.raises(UserError) as exc_info:
        PrefectAgent(agent_without_name)  # pyright: ignore[reportDeprecated]

    assert 'unique' in str(exc_info.value).lower() and 'name' in str(exc_info.value).lower()


async def test_agent_requires_model_at_creation() -> None:
    """Test that PrefectAgent requires model to be set at creation time."""
    agent_without_model = Agent(name='test_agent')

    with pytest.raises(UserError) as exc_info:
        PrefectAgent(agent_without_model)  # pyright: ignore[reportDeprecated]

    assert 'model' in str(exc_info.value).lower()


async def test_toolset_without_id():
    """Test that agents can be created with toolsets without IDs."""
    # This is allowed in Prefect
    PrefectAgent(Agent(model=model, name='test_agent', toolsets=[FunctionToolset()]))  # pyright: ignore[reportDeprecated]


async def test_prefect_toolset_legacy_constructors() -> None:
    """The deprecated legacy Prefect toolset classes retain wrapping, IDs, and retry configuration."""
    calls = 0

    async def fail() -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError('failed')

    function_toolset = FunctionToolset()
    function_toolset.add_function(fail)
    with pytest.warns(PydanticAIDeprecationWarning, match='PrefectFunctionToolset'):
        wrapped_function = PrefectFunctionToolset(  # pyright: ignore[reportDeprecated]
            function_toolset,
            task_config=TaskConfig(retries=1, retry_delay_seconds=0),
            tool_task_config={},
        )
    assert wrapped_function.wrapped is function_toolset
    assert wrapped_function.id is None

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = (await wrapped_function.get_tools(ctx))['fail']
    with pytest.warns(UserWarning, match='without a flow run id'):
        with pytest.raises(RuntimeError, match='failed'):
            await wrapped_function.call_tool('fail', {}, ctx, tool)
    assert calls == 2

    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server))
    with pytest.warns(PydanticAIDeprecationWarning, match='PrefectMCPToolset'):
        wrapped_mcp = PrefectMCPToolset(mcp_toolset, task_config={})  # pyright: ignore[reportDeprecated]
    assert wrapped_mcp.wrapped is mcp_toolset
    assert wrapped_mcp.id is None


def test_prefect_mcp_wrappers_of_same_host_servers_keep_their_derived_id() -> None:
    """Two legacy Prefect wrappers of id-less servers on one host give way on the shared key instead of colliding.

    The wrapper forwards the server's `id`; forwarding whether it was chosen too keeps the hostname derived.
    """
    with pytest.warns(PydanticAIDeprecationWarning, match='PrefectMCPToolset'):
        wrappers = [
            PrefectMCPToolset(MCPToolset(f'https://prefect-same-host.example.com/{path}'), task_config={})  # pyright: ignore[reportDeprecated]
            for path in ('a', 'b')
        ]
    part = InstructionPart(content='Guidance.', on_change='append')
    with pytest.warns(UserWarning, match=re.escape("derive the `id` 'prefect-same-host.example.com'")):
        parts = flatten_instruction_contributions([make_contribution(wrapper, part) for wrapper in wrappers])
    assert parts == [InstructionPart(content='Guidance.', on_change='rewrite')] * 2


@pytest.mark.subprocess(reason='connects to `tests.mcp_task_server` over stdio')
@pytest.mark.skipif(TASK_SERVER_UNAVAILABLE, reason='fastmcp-tasks not installed')
async def test_prefect_mcptoolset_preserves_task_routing() -> None:
    """Effective task routing forwards through Prefect task wrappers end-to-end.

    Unlike Temporal/DBOS, Prefect passes live `ToolsetTool` objects through without serializing
    `ToolDefinition`, so this pins wrapper forwarding rather than serialization round-tripping.

    `prefer_tasks=False` is the client's say under FastMCP 3's SEP-1686, so the optional tool runs
    inline there; FastMCP 4's SEP-2663 hands that decision to the server, which takes it up."""
    agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            TestModel(call_tools=['required_task_tool', 'optional_task_tool']),
            name='mcp_task_prefect_agent',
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

    @flow(name='test_prefect_mcptoolset_preserves_task_routing')
    async def run_agent() -> str:
        return (await agent.run('Call both tools')).output

    assert (
        await run_agent()
        == f'{{"required_task_tool":"required_completed","optional_task_tool":"{_OPTIONAL_TASK_ROUTING}"}}'
    )


async def test_capability_contributed_toolset_id_from_capability():
    """A capability's `id` flows to its contributed leaf toolset, so a capability combined with a
    local MCP server is swapped for its Prefect task wrapper under a stable id. An `MCP` with no
    explicit `id` derives one from its URL.

    This isn't a VCR test: it inspects the constructed toolset tree during local agent construction,
    before any model or MCP request, so there's no network round-trip to record.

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
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

    leaves: list[AbstractToolset[object]] = []
    for toolset in prefect_agent.toolsets:
        toolset.apply(leaves.append)
    # The contributed MCP leaf carries the URL-derived id, so its durable Prefect wrapper is built
    # under a stable id; the `billing` function toolset carries the capability id.
    assert any(isinstance(ts, MCPToolset) and ts.id == 'mcp.example.com' for ts in leaves)
    assert any(isinstance(ts, FunctionToolset) and ts.id == 'billing' for ts in leaves)


async def test_prefect_agent():
    """Test that PrefectAgent properly wraps model and toolsets."""
    assert isinstance(complex_prefect_agent.model, PrefectModel)
    assert complex_prefect_agent.model.wrapped == complex_agent.model

    # Prefect wraps MCP servers and function toolsets
    toolsets = complex_prefect_agent.toolsets
    # Note: toolsets include the output toolset which is not wrapped
    assert len(toolsets) >= 4

    # Find the wrapped toolsets (skip the internal output toolset)
    prefect_function_toolsets = [ts for ts in toolsets if isinstance(ts, DurableFunctionToolset)]
    prefect_mcp_toolsets = [ts for ts in toolsets if isinstance(ts, DurableMCPToolset)]
    external_toolsets = [ts for ts in toolsets if isinstance(ts, ExternalToolset)]

    # Verify we have the expected wrapped toolsets
    assert len(prefect_function_toolsets) >= 2  # agent tools + country toolset
    assert len(prefect_mcp_toolsets) == 1  # mcp toolset
    assert len(external_toolsets) == 1  # external toolset

    # Verify MCP toolset is wrapped (complex_agent.toolsets[1] is the `MCPToolset` for mcp).
    mcp_toolset = prefect_mcp_toolsets[0]
    assert mcp_toolset.id == 'mcp'
    assert isinstance(mcp_toolset.wrapped, MCPToolset)

    # Verify external toolset is NOT wrapped (passed through)
    external_toolset = external_toolsets[0]
    assert external_toolset.id == 'external'


def test_prefect_wrapper_visit_and_replace():
    """Prefect wrapper toolsets should not be replaced by visit_and_replace."""
    toolsets = complex_prefect_agent.toolsets
    prefect_function_toolsets = [ts for ts in toolsets if isinstance(ts, DurableFunctionToolset)]
    assert len(prefect_function_toolsets) >= 1

    prefect_toolset = prefect_function_toolsets[0]

    # visit_and_replace should return self for Prefect wrappers
    result = prefect_toolset.visit_and_replace(lambda t: FunctionToolset(id='replaced'))
    assert result is prefect_toolset


async def test_prefect_agent_run(allow_model_requests: None) -> None:
    """Test that agent.run() works (auto-wrapped as flow)."""
    result = await simple_prefect_agent.run('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


def test_prefect_agent_run_sync(allow_model_requests: None):
    """Test that agent.run_sync() works."""
    result = simple_prefect_agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot('The capital of Mexico is Mexico City.')


async def test_prefect_agent_run_stream(allow_model_requests: None):
    """Test that agent.run_stream() works outside of flows."""
    async with simple_prefect_agent.run_stream('What is the capital of Mexico?') as result:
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


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_agent_run_stream_events(allow_model_requests: None, blockbuster_enabled: bool):
    """Test that agent.run_stream_events() works."""
    assert blockbuster_enabled is False
    async with simple_prefect_agent.run_stream_events('What is the capital of Mexico?') as event_stream:
        events = [event async for event in event_stream]
    assert events == snapshot(
        [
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
            AgentRunResultEvent(result=AgentRunResult(output='The capital of Mexico is Mexico City.')),
        ]
    )


async def test_prefect_agent_iter(allow_model_requests: None):
    """Test that agent.iter() works."""
    outputs: list[str] = []
    async with simple_prefect_agent.iter('What is the capital of Mexico?') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for chunk in stream.stream_text(debounce_by=None):
                        outputs.append(chunk)
    assert outputs == snapshot(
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


def test_run_sync_in_flow(allow_model_requests: None) -> None:
    """Test that run_sync works inside a Prefect flow."""

    @flow(name='test_run_sync_in_flow')
    def run_simple_agent_sync() -> str:
        result = simple_prefect_agent.run_sync('What is the capital of Mexico?')
        return result.output

    output = run_simple_agent_sync()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_run_stream_in_flow(allow_model_requests: None) -> None:
    """Test that run_stream errors when used inside a Prefect flow."""

    @flow(name='test_run_stream_in_flow')
    async def run_stream_workflow():
        async with simple_prefect_agent.run_stream('What is the capital of Mexico?') as result:
            return await result.get_output()  # pragma: no cover

    with flow_raises(
        UserError,
        snapshot(
            '`agent.run_stream()` cannot be used inside a Prefect flow. '
            'Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        await run_stream_workflow()


async def test_run_stream_events_in_flow(allow_model_requests: None) -> None:
    """Test that run_stream_events errors when used inside a Prefect flow."""

    @flow(name='test_run_stream_events_in_flow')
    async def run_stream_events_workflow():
        async with simple_prefect_agent.run_stream_events('What is the capital of Mexico?') as event_stream:
            return [event async for event in event_stream]  # pragma: no cover

    with flow_raises(
        UserError,
        snapshot(
            '`agent.run_stream_events()` cannot be used inside a Prefect flow. '
            'Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
        ),
    ):
        await run_stream_events_workflow()


async def test_realtime_session_in_flow() -> None:
    """Realtime sessions open a long-lived, non-deterministic connection, so they can't run in a flow."""
    with patch.object(FlowRunContext, 'get', return_value=object()):
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            async with simple_prefect_agent.realtime(cast('Any', object())).session():
                pass  # pragma: no cover


async def test_realtime_signaling_in_flow() -> None:
    """Browser-call signaling issues a live provider request, so it is guarded like a session."""
    with patch.object(FlowRunContext, 'get', return_value=object()):
        realtime = simple_prefect_agent.realtime(cast('Any', object()))
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.answer_webrtc_offer('v=0')
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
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


async def test_realtime_session_outside_flow() -> None:
    """Outside a flow, the session is delegated to the wrapped agent."""
    async with simple_prefect_agent.realtime(_FakeRealtimeModel()).session() as session:
        assert isinstance(session, RealtimeSession)
        assert [event async for event in session] == []


async def test_realtime_session_with_durability_capability_outside_flow() -> None:
    """Outside a flow the durability capability's model-request hooks pass through, so a session doesn't warn about them."""
    agent = Agent(TestModel(), name='realtime_durability', capabilities=[PrefectDurability()])
    async with agent.realtime(_FakeRealtimeModel()).session() as session:
        assert [event async for event in session] == []


async def test_realtime_signaling_in_task() -> None:
    """Inside a task, where Prefect records the result, signaling is delegated to the wrapped agent."""
    with (
        patch.object(FlowRunContext, 'get', return_value=object()),
        patch.object(TaskRunContext, 'get', return_value=object()),
    ):
        realtime = simple_prefect_agent.realtime(_FakeRealtimeModel())
        # The fake model has no WebRTC support, so reaching its own refusal shows the flow guard let the call through.
        with pytest.raises(UserError, match='does not support WebRTC'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot end a call from the server'):
            await realtime.hang_up(WebRTCSession(provider_name='openai', session_id='rtc_x'))


async def test_realtime_session_in_task() -> None:
    """Inside a task, where Prefect records the result, a session is delegated to the wrapped agent."""
    with (
        patch.object(FlowRunContext, 'get', return_value=object()),
        patch.object(TaskRunContext, 'get', return_value=object()),
    ):
        async with simple_prefect_agent.realtime(_FakeRealtimeModel()).session() as session:
            assert [event async for event in session] == []


async def test_realtime_session_with_durability_capability_in_task() -> None:
    """Inside a task, where Prefect records the result, `PrefectDurability` lets a session open."""
    agent = Agent(TestModel(), name='realtime_durability_in_task', capabilities=[PrefectDurability()])

    @task(cache_policy=NO_CACHE)
    async def open_session() -> int:
        async with agent.realtime(_FakeRealtimeModel()).session() as session:
            return len([event async for event in session])

    @flow(name='test_realtime_session_with_durability_capability_in_task')
    async def run_session_task() -> int:
        return await open_session()

    assert await run_session_task() == 0


async def test_realtime_session_with_durability_capability_in_flow() -> None:
    """`PrefectDurability` refuses a session in flow code, before the provider is contacted."""
    agent = Agent(TestModel(), name='realtime_durability_in_flow', capabilities=[PrefectDurability()])

    @flow(name='test_realtime_session_with_durability_capability_in_flow')
    async def open_session() -> None:
        async with agent.realtime(_FakeRealtimeModel()).session():
            pass  # pragma: no cover

    with pytest.raises(UserError) as exc_info:
        await open_session()
    assert str(exc_info.value) == snapshot(
        'Realtime sessions cannot run in Prefect flow code: a live provider connection cannot be recorded or replayed. That includes `answer_webrtc_offer()`, `create_client_secret()` and `hang_up()`, which send provider requests. Use them outside the flow, or inside a durable task. See https://pydantic.dev/docs/ai/realtime/deployment/#durable-execution'
    )


async def test_realtime_with_per_call_durability_capability_in_flow() -> None:
    """A durability capability passed for one call refuses in flow code too, though the agent has none."""
    agent = Agent(TestModel(), name='realtime_per_call_durability')
    realtime = agent.realtime(_FakeRealtimeModel(), capabilities=[PrefectDurability()])

    @flow(name='test_realtime_with_per_call_durability_capability_in_flow')
    async def call() -> None:
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            async with realtime.session():
                pass  # pragma: no cover
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.hang_up(WebRTCSession(provider_name='openai', session_id='rtc_x'))

    await call()


async def test_realtime_signaling_with_durability_capability_in_flow_and_task() -> None:
    """Signaling is refused in flow code but runs inside a task, where Prefect records its result."""
    agent = Agent(TestModel(), name='realtime_signaling_in_flow', capabilities=[PrefectDurability()])
    realtime = agent.realtime(_FakeRealtimeModel())
    call = WebRTCSession(provider_name='openai', session_id='rtc_x')

    @task(cache_policy=NO_CACHE)
    async def signal_in_task() -> None:
        # The fake model has no WebRTC support, so reaching its own refusal shows the durability check let the call through.
        with pytest.raises(UserError, match='does not support WebRTC'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot end a call from the server'):
            await realtime.hang_up(call)

    @flow(name='test_realtime_signaling_with_durability_capability_in_flow_and_task')
    async def signal() -> None:
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.answer_webrtc_offer('v=0')
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.create_client_secret()
        with pytest.raises(UserError, match='cannot run in Prefect flow code'):
            await realtime.hang_up(call)
        await signal_in_task()

    await signal()


async def test_iter_in_flow(allow_model_requests: None) -> None:
    """Test that iter works inside a Prefect flow."""

    @flow(name='test_iter_in_flow')
    async def run_iter_workflow():
        outputs: list[str] = []
        async with simple_prefect_agent.iter('What is the capital of Mexico?') as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for chunk in stream.stream_text(debounce_by=None):
                            outputs.append(chunk)
        return outputs

    outputs = await run_iter_workflow()
    # If called in a workflow, the output is a single concatenated string.
    assert outputs == snapshot(
        [
            'The capital of Mexico is Mexico City.',
        ]
    )


async def test_prefect_agent_run_with_model(allow_model_requests: None) -> None:
    """Test that passing model at runtime errors appropriately."""
    with flow_raises(
        UserError,
        snapshot(
            'Non-Prefect model cannot be set at agent run time inside a Prefect flow, it must be set at agent creation time.'
        ),
    ):
        await simple_prefect_agent.run('What is the capital of Mexico?', model=model)


async def test_prefect_cancel_suspended_response_runs_in_task(allow_model_requests: None) -> None:
    """`PrefectModel.cancel_suspended_response` must run inside a Prefect task, not inline in the flow.

    The provider teardown that cancels a server-side suspended/background job is a raw HTTP call;
    wrapping it as a task makes it durable and retried. We assert a `TaskRunContext` is active when
    the wrapped model's cancel runs, proving it executed inside a task rather than inline.
    """
    ran_in_task: list[bool] = []

    class RecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            ran_in_task.append(TaskRunContext.get() is not None)

    prefect_model = PrefectModel(
        RecordingModel(),
        task_config=TaskConfig(),
        get_event_stream_handler=lambda: None,
    )
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')

    @flow(name='test_cancel_suspended_response')
    async def cancel_in_flow() -> None:
        await prefect_model.cancel_suspended_response(response)

    await cancel_in_flow()
    assert ran_in_task == [True]


async def test_prefect_agent_override_model() -> None:
    """Test that overriding model in a flow context errors."""

    @flow(name='test_override_model')
    async def override_model_flow():
        with simple_prefect_agent.override(model=model):
            pass

    with flow_raises(
        UserError,
        snapshot(
            'Non-Prefect model cannot be contextually overridden inside a Prefect flow, it must be set at agent creation time.'
        ),
    ):
        await override_model_flow()


async def test_prefect_agent_override_toolsets(allow_model_requests: None) -> None:
    """Test that overriding toolsets works."""

    @flow(name='test_override_toolsets')
    async def override_toolsets_flow():
        with simple_prefect_agent.override(toolsets=[FunctionToolset()]):
            result = await simple_prefect_agent.run('What is the capital of Mexico?')
            return result.output

    output = await override_toolsets_flow()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_prefect_agent_run_with_runtime_external_toolset() -> None:
    def request_external_tool(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(request_external_tool),
        name='runtime_external_toolset_prefect_agent',
        output_type=[str, DeferredToolRequests],
    )
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

    result = await prefect_agent.run(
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


class CustomLabelFunctionToolset(FunctionToolset):
    @property
    def label(self) -> str:
        return f'custom function toolset {self.id!r}'


class CustomLabelMCPToolset(MCPToolset[Any]):
    @property
    def label(self) -> str:
        return 'custom MCP toolset'


@dataclass(frozen=True)
class RuntimeToolsetRejectionCase:
    id: str
    toolsets: tuple[AbstractToolset[Any], ...]
    expected: str


RUNTIME_TOOLSET_REJECTION_CASES = [
    RuntimeToolsetRejectionCase(
        id='multiple-named',
        toolsets=(FunctionToolset(id='search-tools'), FunctionToolset(id='billing-tools')),
        expected=snapshot(
            "FunctionToolset 'search-tools', FunctionToolset 'billing-tools' cannot be added at runtime with Prefect, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'prefect': False}, which takes precedence when set) to be allowed at runtime."
        ),
    ),
    RuntimeToolsetRejectionCase(
        id='anonymous',
        toolsets=(FunctionToolset(),),
        expected=snapshot(
            "FunctionToolset cannot be added at runtime with Prefect, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'prefect': False}, which takes precedence when set) to be allowed at runtime."
        ),
    ),
    RuntimeToolsetRejectionCase(
        id='anonymous-mcp',
        toolsets=(MCPToolset(FastMCPTransport(test_mcp_server)),),
        expected=snapshot(
            'MCPToolset cannot be added at runtime with Prefect, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime.'
        ),
    ),
    RuntimeToolsetRejectionCase(
        id='anonymous-custom-mcp',
        toolsets=(CustomLabelMCPToolset(FastMCPTransport(test_mcp_server)),),
        expected=snapshot(
            'custom MCP toolset cannot be added at runtime with Prefect, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime.'
        ),
    ),
    RuntimeToolsetRejectionCase(
        id='mixed-custom-and-anonymous',
        toolsets=(CustomLabelFunctionToolset(id='named'), FunctionToolset()),
        expected=snapshot(
            "custom function toolset 'named', FunctionToolset cannot be added at runtime with Prefect, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'prefect': False}, which takes precedence when set) to be allowed at runtime."
        ),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in RUNTIME_TOOLSET_REJECTION_CASES])
async def test_prefect_agent_run_rejection_identifies_every_runtime_toolset(
    case: RuntimeToolsetRejectionCase,
) -> None:
    """The guard raises before any model request, so a VCR test cannot exercise it."""
    prefect_agent = PrefectAgent(Agent(TestModel(), name=f'reject_identity_{case.id}'))  # pyright: ignore[reportDeprecated]

    with pytest.raises(UserError) as exc_info:
        await prefect_agent.run('Hello', toolsets=case.toolsets)

    assert str(exc_info.value) == case.expected


@pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
async def test_prefect_agent_run_rejects_executing_runtime_toolsets(kind: str) -> None:
    # Prefect wraps both function tools and MCP servers in tasks registered up front, and dynamic toolsets
    # can't be introspected ahead of time, so none of them can be added per-run.
    toolset_factories = {
        'function': lambda: FunctionToolset(),
        'mcp': lambda: MCPToolset(FastMCPTransport(test_mcp_server), id='runtime_mcp'),
        'dynamic': lambda: DynamicToolset(lambda _: FunctionToolset(), id='runtime_dynamic'),
    }
    labels = {'function': 'FunctionToolset', 'mcp': 'MCPToolset', 'dynamic': 'DynamicToolset'}

    prefect_agent = PrefectAgent(Agent(TestModel(), name=f'reject_{kind}_prefect_agent'))  # pyright: ignore[reportDeprecated]
    with pytest.raises(UserError, match=f'{labels[kind]} .*cannot be added at runtime with '):
        await prefect_agent.run('Hello', toolsets=[toolset_factories[kind]()])


async def test_prefect_agent_override_tools(allow_model_requests: None) -> None:
    """Test that overriding tools works."""

    @flow(name='test_override_tools')
    async def override_tools_flow():
        with simple_prefect_agent.override(tools=[get_weather]):
            result = await simple_prefect_agent.run('What is the capital of Mexico?')
            return result.output

    output = await override_tools_flow()
    assert output == snapshot('The capital of Mexico is Mexico City.')


async def test_prefect_agent_override_deps(allow_model_requests: None) -> None:
    """Test that overriding deps works."""

    @flow(name='test_override_deps')
    async def override_deps_flow():
        with simple_prefect_agent.override(deps=None):
            result = await simple_prefect_agent.run('What is the capital of Mexico?')
            return result.output

    output = await override_deps_flow()
    assert output == snapshot('The capital of Mexico is Mexico City.')


# Test human-in-the-loop with HITL tool
hitl_agent = Agent(
    model,
    name='hitl_agent',
    output_type=[str, DeferredToolRequests],
    instructions='Just call tools without asking for confirmation.',
)


@task(name='create_file')
@hitl_agent.tool
def create_file(ctx: RunContext, path: str) -> None:
    raise CallDeferred


@task(name='delete_file')
@hitl_agent.tool
def delete_file(ctx: RunContext, path: str) -> bool:
    if not ctx.tool_call_approved:
        raise ApprovalRequired
    return True


hitl_prefect_agent = PrefectAgent(hitl_agent)  # pyright: ignore[reportDeprecated]


async def test_prefect_agent_with_hitl_tool(allow_model_requests: None) -> None:
    """Test human-in-the-loop with deferred tool calls and approvals."""

    @flow(name='test_hitl_tool')
    async def hitl_main_loop(prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        deferred_tool_results: DeferredToolResults | None = None

        result = await hitl_prefect_agent.run(message_history=messages, deferred_tool_results=deferred_tool_results)
        messages = result.all_messages()

        if isinstance(result.output, DeferredToolRequests):  # pragma: no branch
            # Handle deferred requests
            results = DeferredToolResults()
            for tool_call in result.output.approvals:
                results.approvals[tool_call.tool_call_id] = True
            for tool_call in result.output.calls:
                results.calls[tool_call.tool_call_id] = 'Success'

            # Second run with results
            result = await hitl_prefect_agent.run(message_history=messages, deferred_tool_results=results)

        return result

    result = await hitl_main_loop('Delete the file `.env` and create `test.txt`')
    assert isinstance(result.output, str)
    assert 'deleted' in result.output.lower() or 'created' in result.output.lower()


def test_prefect_agent_with_hitl_tool_sync(allow_model_requests: None) -> None:
    """Test human-in-the-loop with sync version."""

    @flow(name='test_hitl_tool_sync')
    def hitl_main_loop_sync(prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        deferred_tool_results: DeferredToolResults | None = None

        result = hitl_prefect_agent.run_sync(message_history=messages, deferred_tool_results=deferred_tool_results)
        messages = result.all_messages()

        if isinstance(result.output, DeferredToolRequests):  # pragma: no branch
            results = DeferredToolResults()
            for tool_call in result.output.approvals:
                results.approvals[tool_call.tool_call_id] = True
            for tool_call in result.output.calls:
                results.calls[tool_call.tool_call_id] = 'Success'

            result = hitl_prefect_agent.run_sync(message_history=messages, deferred_tool_results=results)

        return result

    result = hitl_main_loop_sync('Delete the file `.env` and create `test.txt`')
    assert isinstance(result.output, str)


# Test model retry
model_retry_agent = Agent(model, name='model_retry_agent')


@task(name='get_weather_in_city')
@model_retry_agent.tool_plain
def get_weather_in_city(city: str) -> str:
    if city != 'Mexico City':
        raise ModelRetry('Did you mean Mexico City?')
    return 'sunny'


model_retry_prefect_agent = PrefectAgent(model_retry_agent)  # pyright: ignore[reportDeprecated]


async def test_prefect_agent_with_model_retry(allow_model_requests: None) -> None:
    """Test that ModelRetry works correctly."""
    result = await model_retry_prefect_agent.run('What is the weather in CDMX?')
    assert 'sunny' in result.output.lower() or 'mexico city' in result.output.lower()


tool_failed_agent = Agent(TestModel(call_tools=['failing_tool']), name='tool_failed_agent')


@tool_failed_agent.tool_plain
def failing_tool() -> str:
    raise ToolFailed('Disk full')


tool_failed_prefect_agent = PrefectAgent(tool_failed_agent)  # pyright: ignore[reportDeprecated]


async def test_prefect_agent_with_tool_failed() -> None:
    result = await tool_failed_prefect_agent.run('Call the failing tool')

    tool_returns = [
        (part.tool_name, part.content, part.outcome)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert tool_returns == [('failing_tool', 'Disk full', 'failed')]


# Test dynamic toolsets
@dataclass
class ToggleableDeps:
    active: Literal['weather', 'datetime']

    def toggle(self):
        if self.active == 'weather':
            self.active = 'datetime'
        else:
            self.active = 'weather'


@task(name='temperature_celsius')
def temperature_celsius(city: str) -> float:
    return 21.0


@task(name='temperature_fahrenheit')
def temperature_fahrenheit(city: str) -> float:
    return 69.8


@task(name='conditions')
def conditions(city: str) -> str:
    # Simplified version without RunContext
    return "It's raining"


weather_toolset = FunctionToolset(tools=[temperature_celsius, temperature_fahrenheit, conditions])

datetime_toolset = FunctionToolset()


@task(name='now')
def now_func() -> datetime:
    return datetime.now()


datetime_toolset.add_function(now_func, name='now')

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


dynamic_prefect_agent = PrefectAgent(dynamic_agent)  # pyright: ignore[reportDeprecated]


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
def test_dynamic_toolset():
    """Test that dynamic toolsets work correctly."""
    weather_deps = ToggleableDeps('weather')

    result = dynamic_prefect_agent.run_sync('Toggle the toolset', deps=weather_deps)
    assert isinstance(result.output, str)

    result = dynamic_prefect_agent.run_sync('Toggle the toolset', deps=weather_deps)
    assert isinstance(result.output, str)


async def test_prefectify_dynamic_toolset_runs_args_validator_in_task() -> None:
    from pydantic_ai import Tool
    from pydantic_ai.durable_exec.prefect._dynamic_toolset import prefectify_dynamic_toolset

    validated: list[int] = []

    # This test dispatches only the validator task, not the tool body.
    async def tool(value: int) -> None: """Declaration used only to attach the validator."""  # fmt: skip  # pragma: no branch

    def validator(ctx: RunContext[None], value: int) -> None:
        validated.append(value)

    dynamic = DynamicToolset(
        lambda ctx: FunctionToolset([Tool(tool, args_validator=validator)]), id='legacy-validation'
    )
    durable = prefectify_dynamic_toolset(dynamic, task_config={}, tool_task_config={})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    @flow
    async def run() -> None:
        run_toolset = await durable.for_run(ctx)
        resolved = next(iter((await run_toolset.get_tools(ctx)).values()))
        assert resolved.args_validator_func is not None
        await resolved.args_validator_func(ctx, value=1)

    await run()
    assert validated == [1]


async def test_deprecated_agent_wraps_identified_dynamic_toolset():
    """The deprecated `PrefectAgent` runs *identified* dynamic toolsets in Prefect tasks.

    Anonymous ones stay inline (covered by `test_dynamic_toolset`); the capability path validates
    ids before wrapping, but `PrefectAgent` accepts either and only wraps the identified ones.
    """

    async def get_price() -> str:
        return '42'

    agent = Agent(
        TestModel(),
        name='deprecated_identified_dynamic',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([get_price]), id='deprecated_dyn')],
    )
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]
    assert any(
        isinstance(toolset, DurableDynamicToolset)
        for toolset in prefect_agent._toolsets  # pyright: ignore[reportPrivateUsage]
    )

    result = await prefect_agent.run('Get the price')
    assert '42' in str(result.output)


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_deprecated_agent_executes_identified_dynamic_toolset_task(blockbuster_enabled: bool) -> None:
    """The deprecated wrapper's identified dynamic-tool path still executes its Prefect task."""
    assert blockbuster_enabled is False
    calls: list[TaskRunContext[Any] | None] = []

    async def get_price() -> str:
        calls.append(TaskRunContext.get())
        return '42'

    agent = Agent(
        TestModel(),
        name='deprecated_identified_dynamic_task',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([get_price]), id='deprecated_dyn_task')],
    )
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

    result = await prefect_agent.run('Get the price')

    assert '42' in str(result.output)
    assert len(calls) == 1
    assert calls[0] is not None


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_deprecated_agent_holds_per_run_step_false_dynamic_toolset_for_the_run(blockbuster_enabled: bool) -> None:
    """The deprecated wrapper resolves and enters an identified `per_run_step=False` dynamic toolset once per run.

    Its tasks run in the flow's process, so they reuse the toolset the run holds, as under `PrefectDurability`,
    instead of each building and entering their own.
    """
    assert blockbuster_enabled is False
    counts = {'factory': 0, 'enter': 0}

    class CountingToolset(FunctionToolset[None]):
        async def __aenter__(self) -> Self:
            counts['enter'] += 1
            return await super().__aenter__()

    async def get_price() -> str:
        return '42'

    def build(ctx: RunContext[None]) -> FunctionToolset[None]:
        counts['factory'] += 1
        return CountingToolset([get_price])

    agent = Agent(
        TestModel(),
        name='deprecated_run_held_dynamic',
        deps_type=type(None),
        toolsets=[DynamicToolset(build, per_run_step=False, id='deprecated_held')],
    )
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

    result = await prefect_agent.run('Get the price')

    assert '42' in str(result.output)
    assert counts == {'factory': 1, 'enter': 1}


# Test cache policies
async def test_cache_policy_default():
    """Test that the default cache policy is set correctly."""
    assert DEFAULT_PYDANTIC_AI_CACHE_POLICY is not None
    # It's a CompoundCachePolicy instance with policies attribute
    assert hasattr(DEFAULT_PYDANTIC_AI_CACHE_POLICY, 'policies')


def projected_cache_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """The projection of `inputs` that `PrefectAgentInputs.compute_key` hands Prefect's `INPUTS` policy to hash.

    Asserting on the projection pins what a key is made of; two digests only show whether they match.
    """
    hashed: list[dict[str, Any]] = []

    def record(task_ctx: TaskRunContext, inputs: dict[str, Any], flow_parameters: dict[str, Any], **kwargs: Any) -> str:
        hashed.append(inputs)
        return 'key'

    with patch.object(INPUTS, 'compute_key', record):
        PrefectAgentInputs().compute_key(task_ctx=MagicMock(), inputs=inputs, flow_parameters={})
    [projected] = hashed
    return projected


async def test_cache_policy_custom():
    """
    Test that custom cache policy PrefectAgentInputs works.
    Timestamps must be excluded from computed cache keys to avoid
    duplicate calls when runs are restarted.
    """
    cache_policy = PrefectAgentInputs()

    # Create two sets of messages with same content but different timestamps
    time1 = datetime.now()
    time2 = time1 + timedelta(minutes=5)

    # First set of messages
    messages1 = [
        ModelRequest(
            parts=[UserPromptPart(content='What is the capital of France?', timestamp=time1)], timestamp=IsDatetime()
        ),
        ModelResponse(
            parts=[TextPart(content='The capital of France is Paris.')],
            usage=RequestUsage(input_tokens=10, output_tokens=10),
            model_name='test-model',
            timestamp=time1,
        ),
    ]

    # Second set of messages - same content, different timestamps
    messages2 = [
        ModelRequest(
            parts=[UserPromptPart(content='What is the capital of France?', timestamp=time2)], timestamp=IsDatetime()
        ),
        ModelResponse(
            parts=[TextPart(content='The capital of France is Paris.')],
            usage=RequestUsage(input_tokens=10, output_tokens=10),
            model_name='test-model',
            timestamp=time2,
        ),
    ]

    mock_task_ctx = MagicMock()

    # Compute hashes using the cache policy
    hash1 = cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={'messages': messages1},
        flow_parameters={},
    )

    hash2 = cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={'messages': messages2},
        flow_parameters={},
    )

    # The hashes should be the same since timestamps are excluded
    assert hash1 == hash2

    # Also test that different content produces different hashes
    messages3 = [
        ModelRequest(
            parts=[UserPromptPart(content='What is the capital of Spain?', timestamp=time1)], timestamp=IsDatetime()
        ),
        ModelResponse(
            parts=[TextPart(content='The capital of Spain is Madrid.')],
            usage=RequestUsage(input_tokens=10, output_tokens=10),
            model_name='test-model',
            timestamp=time1,
        ),
    ]

    hash3 = cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={'messages': messages3},
        flow_parameters={},
    )

    # This hash should be different from the others
    assert hash3 != hash1


async def test_cache_policy_per_run_ids_excluded_but_dict_keys_kept():
    """Per-run message fields must not fork the cache key, but identically named plain dict keys must.

    `ModelRequest`/`ModelResponse` grow a fresh `run_id`/`conversation_id` per run, so two runs with
    identical content would never share a cache entry if those fields were hashed. Plain dict keys
    with the same names are a different story: they are user or provider data (tool args,
    `provider_details['conversation_id']` used for OpenAI server-side continuation) where the value
    is meaningful and must fork the key. Unit test because key stability across separately
    constructed inputs can't be observed through a recorded run.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def messages_with_ids(run_id: str, conversation_id: str) -> list[ModelMessage]:
        return [
            ModelRequest(
                parts=[UserPromptPart(content='What is 2+2?')],
                timestamp=IsDatetime(),
                run_id=run_id,
                conversation_id=conversation_id,
            ),
            ModelResponse(
                parts=[TextPart(content='4')],
                usage=RequestUsage(input_tokens=10, output_tokens=10),
                model_name='test-model',
                run_id=run_id,
                conversation_id=conversation_id,
            ),
        ]

    hash1 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'messages': messages_with_ids('run-1', 'conv-1')}, flow_parameters={}
    )
    hash2 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'messages': messages_with_ids('run-2', 'conv-2')}, flow_parameters={}
    )
    assert hash1 == hash2

    def messages_with_provider_details(conversation_id: str) -> list[ModelMessage]:
        return [
            ModelResponse(
                parts=[TextPart(content='4')],
                usage=RequestUsage(input_tokens=10, output_tokens=10),
                model_name='test-model',
                provider_details={'conversation_id': conversation_id},
            ),
        ]

    provider_hash1 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'messages': messages_with_provider_details('conv-a')}, flow_parameters={}
    )
    provider_hash2 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'messages': messages_with_provider_details('conv-b')}, flow_parameters={}
    )
    assert provider_hash1 != provider_hash2

    tool_args_hash1 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'tool_args': {'conversation_id': 'conv-a'}}, flow_parameters={}
    )
    tool_args_hash2 = cache_policy.compute_key(
        task_ctx=mock_task_ctx, inputs={'tool_args': {'conversation_id': 'conv-b'}}, flow_parameters={}
    )
    assert tool_args_hash1 != tool_args_hash2


def test_cache_policy_keeps_user_dataclass_fields():
    """Cache projection preserves user dependency fields that share internal context names.

    A dataclass class, unlike an instance, is kept as is rather than expanded into its fields.
    """

    @dataclass
    class CacheOutput:
        answer: str

    @dataclass
    class CacheDeps:
        timestamp: str
        run_id: str
        conversation_id: str
        tool_call_id: str
        output_type: type[CacheOutput] = CacheOutput

    deps = CacheDeps(
        timestamp='user-time',
        run_id='user-run',
        conversation_id='user-conversation',
        # A user field whose value happens to look framework-generated must not be normalized.
        tool_call_id='pyd_ai_user_value',
    )
    ctx = RunContext(deps=deps, model=TestModel(), usage=RunUsage())

    projected = projected_cache_inputs({'ctx': ctx})

    assert projected['ctx']['deps'] == {
        'timestamp': 'user-time',
        'run_id': 'user-run',
        'conversation_id': 'user-conversation',
        'tool_call_id': 'pyd_ai_user_value',
        'output_type': CacheOutput,
    }


def test_cache_policy_keys_answered_by_only_when_set():
    """`answered_by` stays out of a tool return's key while unset, so keys of runs that don't use it are unchanged, and
    is part of the key when set, so a result cached for one answerer isn't replayed for another.

    A unit test, because the claim is what the cache key is made of: no model request carries the field, so a
    recorded run can't show the key forking on it.
    """

    def projected_part(answered_by: str | None) -> dict[str, Any]:
        part = ToolReturnPart('approve', 'approved', tool_call_id='call-1', answered_by=answered_by)
        [projected] = projected_cache_inputs({'messages': [ModelRequest(parts=[part])]})['messages']
        return projected['parts'][0]

    assert 'answered_by' not in projected_part(None)
    assert projected_part('alice')['answered_by'] == 'alice'


def test_cache_policy_keys_a_lowered_system_prompts_newer_fields_only_when_set():
    """A lowered system prompt's `dynamic_ref` and `forwarded` stay out of its key while unset, so keys from before
    they were added are unchanged, and are part of it when set, since `ReinjectSystemPrompt` replaces or removes the
    part by them.

    A unit test, because the claim is what the cache key is made of.
    """

    def projected_part(*, dynamic_ref: str | None = None, forwarded: bool = False) -> dict[str, Any]:
        part = _CapabilityInstructionPart(
            content=OperatorText('Be brief.'), source=UserSource(), dynamic_ref=dynamic_ref, forwarded=forwarded
        )
        [projected] = projected_cache_inputs({'messages': [ModelRequest(parts=[part])]})['messages']
        return projected['parts'][0]

    unset = projected_part()
    assert 'dynamic_ref' not in unset
    assert 'forwarded' not in unset
    assert projected_part(dynamic_ref='instructions')['dynamic_ref'] == 'instructions'
    assert projected_part(forwarded=True)['forwarded'] is True


def test_cache_policy_excludes_timestamps_on_parts_outside_messages_module():
    """Framework parts outside `pydantic_ai.messages` still exclude per-run fields.

    Otherwise deferred-capability and tool-search histories bust the cache on flow retry.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    time1 = datetime.now()
    time2 = time1 + timedelta(minutes=5)

    def key_for(timestamp: datetime) -> str | None:
        part = LoadCapabilityReturnPart(
            content={'instructions': 'Use the loaded capability.'},
            tool_call_id='load-capability-1',
            timestamp=timestamp,
        )
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'messages': [part]}, flow_parameters={})

    assert key_for(time1) == key_for(time2)


def test_cache_policy_excludes_a_capability_parts_per_record_fields():
    """A capability part's `record_id`, `timestamp` and a run's synthetic `capability_id` never reach the model.

    Its content and an `id` the application chose still fork the key. Unit test because key stability across separately
    constructed inputs can't be observed through a recorded run.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(content: str = 'Page text.', capability_id: str = '<reporter:abc123>') -> str | None:
        part = _CachedPagePart(
            content=content, source=CapabilitySource(capability_id, authority='none'), capability_id=capability_id
        )
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'messages': [ModelRequest(parts=[part])]}, flow_parameters={}
        )

    assert key_for() == key_for() == key_for(capability_id='<reporter:def456>')
    assert key_for() != key_for(content='Other text.')
    assert key_for(capability_id='reporter') != key_for(capability_id='budget')


def test_cache_policy_key_of_a_capability_part_without_a_survival_policy_is_pinned():
    """A part with no `compaction_survival` keys as before the field existed, so a flow retried across the upgrade hits.

    The digest for Prefect before 3.9.3 comes from main after the rendering change in #14477, before
    `compaction_survival` was added. Prefect 3.9.3 and later tag tuples before hashing
    (https://github.com/PrefectHQ/prefect/pull/23818), so the same projection has a different digest there.
    A set policy stays in the key.

    A unit test, because the claim is what the cache key is made of: a recorded run can't expose a key's digest, so the
    key is computed directly to pin it across the upgrade.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(part: CapabilityPart) -> str | None:
        request = ModelRequest(parts=[part], timestamp=datetime(2026, 1, 1, tzinfo=UTC))
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'messages': [request]}, flow_parameters={})

    part = _CachedPagePart(
        content='Page text.', source=CapabilitySource('reporter', authority='none'), capability_id='reporter'
    )
    assert key_for(part) == (
        snapshot('7b00e8580d4e8e5a381daa9b001d4096')
        if Version(importlib.metadata.version('prefect')) >= Version('3.9.3')
        else snapshot('193d7a543120168544c75c9d202d7a08')
    )
    surviving = replace(part, compaction_survival=CompactionSurvival(keep_latest_by=()))
    assert key_for(surviving) != key_for(part)
    # A part kept only for its run keys apart from one kept for the conversation, but the run a compaction stamped
    # on it never reaches the model, so it doesn't fork the key.
    per_run = replace(part, compaction_survival=CompactionSurvival(keep_latest_by=(), lifetime='run'))
    assert key_for(per_run) != key_for(surviving)
    assert key_for(replace(per_run, origin_run_id='first')) == key_for(per_run)

    # The default lifetime stays out of the projected policy, so a part kept for the conversation keys as it did
    # before `lifetime` existed; only `keep_latest_by` is in it.
    def projected_policy(part: CapabilityPart) -> dict[str, Any]:
        [projected] = projected_cache_inputs({'messages': [ModelRequest(parts=[part])]})['messages']
        return projected['parts'][0]['compaction_survival']

    assert projected_policy(surviving) == {'keep_latest_by': ()}
    assert projected_policy(per_run) == {'keep_latest_by': (), 'lifetime': 'run'}


def test_cache_policy_normalizes_a_synthetic_capability_id_on_a_source():
    """A run's synthetic `capability_id` on a part's source doesn't fork the key, even when the part's own id is set.

    An id the application chose on the source still does.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(source_capability_id: str) -> str | None:
        part = _CachedPagePart(
            content='Page text.',
            source=CapabilitySource(source_capability_id, authority='none'),
            capability_id='reporter',
        )
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'messages': [ModelRequest(parts=[part])]}, flow_parameters={}
        )

    assert key_for('<fetcher:abc123>') == key_for('<fetcher:def456>')
    assert key_for('fetcher') != key_for('crawler')


def test_cache_policy_keys_for_instruction_ids_are_pinned():
    """Instruction sources' `kind` tag stays out of the key, so a flow retried across the upgrade that added it hits.

    The digests were computed before the tag existed; a model request's parameters carry its instruction parts' ids.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    ids = [
        InstructionId(AgentInstructionSource(), name='persona'),
        InstructionId(RunInstructionSource(), name='task'),
        InstructionId(ToolsetInstructionSource('memory')),
        InstructionId(CapabilityInstructionSource('memory'), name='usage'),
    ]
    part = InstructionPart(content='Keep notes short.', id=InstructionId(CapabilityInstructionSource('memory')))
    parameters = ModelRequestParameters(instruction_parts=[part])

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(part) == snapshot('371a510820fa52497114a702b5fe1bcf')
    assert key_for(parameters) == snapshot('a7303d336722ed24df27df4bca54d50f')
    assert [key_for(id) for id in ids] == snapshot(
        [
            '5006ff5014df6944343041dd24711207',
            'c71eb5db3f64fbc25e31531a0433cd26',
            '0888bba0476c0180b3f2a7766bd379b7',
            'd080d54547ecfe63be80e0edb1942c8c',
        ]
    )


def test_cache_policy_keys_for_unset_unforced_tool_choice_are_pinned():
    """An unset `_unforced_tool_choice` stays out of the key, so a flow retried across the upgrade that added it hits.

    The digest was computed before the field existed. A run that unforced its tool choice sends a different request, so
    the flag forks the key once set. Unit test because the key is computed from separately constructed
    `ModelRequestParameters` that no recorded exchange carries, so the unset and set digests can only be pinned here.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object'})
    parameters = ModelRequestParameters(function_tools=[tool_def])

    def key_for(value: ModelRequestParameters) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(parameters) == snapshot('feac05e3f14461938e4e34e24d9c1493')
    assert key_for(replace(parameters, _unforced_tool_choice=True)) == snapshot('4a482cb5a4b8ae4b60edd010a6ed042d')


def test_cache_policy_keys_for_workspace_calls_without_a_destination_are_pinned():
    """An unset `WorkspaceCall.destination` stays out of the key, so a flow retried across the upgrade that added it
    hits for every workspace call other than `move` and `copy`.

    The digests were computed before the field existed.
    """
    from pydantic_ai.durable_exec._workspace import WorkspaceCall

    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: WorkspaceCall) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(WorkspaceCall(method='read_bytes', path='a.txt')) == snapshot('77de69984577c5c5c67721a018bb986f')
    assert key_for(WorkspaceCall(method='write_bytes', path='a.txt', data=b'x')) == snapshot(
        'adafb8e0986c982b7c2b6b9d43c640f8'
    )
    move = WorkspaceCall(method='move', path='a.txt', destination='b.txt')
    assert key_for(move) != key_for(replace(move, destination='c.txt'))


def test_cache_policy_key_for_an_operator_instruction_change_is_pinned():
    """An instruction change's default `authority` stays out of the key, so a flow retried across the upgrade that added it hits.

    The digest was computed before the field existed. A lowered authority changes how the block is rendered, so it
    still forks the key. A unit test, since a recorded run can't show that a key matches one computed by an earlier
    version.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(authority: Authority) -> str | None:
        change = InstructionDeltaPart(
            id=InstructionId(CapabilityInstructionSource('notes')),
            content='Keep notes short.',
            source=OperatorSource()
            if authority == 'operator'
            else CapabilitySource(capability_id='notes', authority=authority),
        )
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'messages': [ModelRequest(parts=[change])]}, flow_parameters={}
        )

    # The digest the part had before `authority` existed: it changes if an operator source is keyed.
    assert key_for('operator') == snapshot('b490880dd502839ab7a05e30c97de020')
    assert key_for('none') != key_for('operator')
    assert key_for('user') not in {key_for('operator'), key_for('none')}


def test_cache_policy_keys_for_unset_ui_visibility_are_pinned():
    """An unset `ui_visibility` stays out of the key, so a flow retried across the upgrade that added it hits.

    The digests were computed before the field existed. A set stamp stays in the key: the model task's cached response
    carries it.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object'})
    history: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart(tool_name='get_weather', args='{}', tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='get_weather', content='sunny', tool_call_id='call_1')]),
    ]

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(tool_def) == snapshot('cc5bcf7fd396f7c465b0f76f152dd958')
    assert key_for(ModelRequestParameters(function_tools=[tool_def])) == snapshot('feac05e3f14461938e4e34e24d9c1493')
    assert key_for(history) == snapshot('b738f0514ffcdc82afbe3d15062093a1')
    assert key_for(replace(tool_def, ui_visibility='private')) != key_for(tool_def)
    # Left out of the key only while unset: a set annotation is keyed, so tools that differ only in it don't share a
    # cached result.
    annotated = replace(tool_def, annotations=ToolAnnotations(long_running=True))
    assert key_for(annotated) != key_for(tool_def)
    assert key_for(ModelRequestParameters(function_tools=[annotated])) != key_for(
        ModelRequestParameters(function_tools=[tool_def])
    )
    stamped_history: list[ModelMessage] = [
        ModelResponse(
            parts=[ToolCallPart(tool_name='get_weather', args='{}', tool_call_id='call_1', ui_visibility='private')]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='get_weather', content='sunny', tool_call_id='call_1', ui_visibility='private')
            ]
        ),
    ]
    assert key_for(stamped_history) != key_for(history)


def test_cache_policy_keys_for_an_empty_unloaded_are_pinned():
    """An empty `CapabilityLoadDeltaPart.unloaded` stays out of the key, so a flow retried across the upgrade that added it hits.

    The digests were computed before the field existed. An unload stays in the key, and so does the record of the
    tools it kept, `_prepared_tools`, once set. A unit test, as a recorded run can't show a key matching one computed
    before a field existed.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    load = CapabilityLoadDeltaPart(loaded=['refunds'], tool_call_id='load')
    history: list[ModelMessage] = [ModelResponse(parts=[TextPart('hi')]), ModelRequest(parts=[load])]

    def key_for(value: CapabilityLoadDeltaPart | list[ModelMessage]) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(load) == snapshot('9ae38b6fa104f2d29261acaeba06bfd4')
    assert key_for(history) == snapshot('7ea0fd75bd622bad710f9378c64e65fe')
    assert key_for(replace(load, unloaded=['refunds'])) != key_for(load)
    assert key_for(replace(load, unloaded=['refunds'], reloadable=True)) != key_for(replace(load, unloaded=['refunds']))
    unload = replace(load, unloaded=['refunds'], reloadable=True)
    assert key_for(replace(unload, _prepared_tools=_PreparedToolsRecord(hash='0'))) != key_for(unload)


def test_cache_policy_keys_keep_a_set_tools_removed():
    """An empty `tools_removed` or `_private_tools` on a `ToolAvailabilityDeltaPart` stays out of the key; a set one stays in.

    The digest was computed before the field existed. A unit test, as a recorded run can't show a key matching one
    computed before a field existed.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    reveal = ToolAvailabilityDeltaPart(tools_added=['look'], tool_call_id='load')

    def key_for(value: ToolAvailabilityDeltaPart) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    assert key_for(reveal) == snapshot('0335a3c81148f9cf0142f39b6c2b8b01')
    assert key_for(replace(reveal, tools_removed=['look'])) != key_for(reveal)
    assert key_for(replace(reveal, _private_tools=['look'])) != key_for(reveal)


def test_cache_policy_keys_for_unset_may_add_deferred_tools_are_pinned():
    """`may_add_deferred_tools` stays out of the key, so a flow retried across the upgrade that added it hits.

    The digest is the one `test_cache_policy_keys_for_unset_ui_visibility_are_pinned` pins, computed before the field
    existed. The flag is derived from `deferred_capability_ids`, which stays in the key, so a set one doesn't fork it.

    A unit test of `compute_key`, not a VCR test: a recorded run can't show that a key matches one computed before the
    field existed.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object'})

    def key_for(value: ModelRequestParameters) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    parameters = ModelRequestParameters(function_tools=[tool_def])
    assert key_for(parameters) == snapshot('feac05e3f14461938e4e34e24d9c1493')
    assert key_for(replace(parameters, may_add_deferred_tools=True)) == key_for(parameters)
    assert key_for(replace(parameters, deferred_capability_ids={'files'})) != key_for(parameters)


def test_cache_policy_keeps_a_set_pricing_provider_in_the_key():
    """An unset `pricing_provider` stays out of the key, as an unset `ui_visibility` does; a set one stays in.

    The cached model response carries it, so a response priced as one provider must not be reused for another.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    response = ModelResponse(parts=[TextPart('Paris.')])
    assert key_for(replace(response, pricing_provider='doubleword')) != key_for(response)


def test_cache_policy_keys_leave_out_a_responses_request_timing():
    """A response's `request_timestamp` and `duration` vary per run like its `timestamp`, so they stay out of the key.

    Its key is the one pinned before the fields existed, so a flow retried across the upgrade still hits.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    history: list[ModelMessage] = [
        ModelResponse(
            parts=[ToolCallPart(tool_name='get_weather', args='{}', tool_call_id='call_1')],
            request_timestamp=datetime(2032, 1, 2, tzinfo=UTC),
            duration=timedelta(seconds=1.5),
        ),
        ModelRequest(parts=[ToolReturnPart(tool_name='get_weather', content='sunny', tool_call_id='call_1')]),
    ]
    key = cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': history}, flow_parameters={})
    assert key == snapshot('b738f0514ffcdc82afbe3d15062093a1')


def test_cache_policy_keys_leave_out_a_failed_attempts_duration():
    """A failed attempt's `duration` is measured again when a retried flow repeats it, so it stays out of the key.

    Otherwise every task after a fallback would run again on a retry. A unit test, since a recorded run can't show which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(attempt: ModelRequestAttempt) -> str | None:
        response = ModelResponse(parts=[TextPart('Hello')], failed_attempts=[attempt])
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': [response]}, flow_parameters={})

    attempt = ModelRequestAttempt(
        model_name='primary',
        outcome='error',
        error='ModelHTTPError: 503',
        timestamp=datetime(2032, 1, 2, tzinfo=UTC),
        duration=timedelta(seconds=1.5),
    )
    assert key_for(replace(attempt, duration=timedelta(seconds=2.5))) == key_for(attempt)
    assert key_for(replace(attempt, model_name='secondary')) != key_for(attempt)


@dataclass(repr=False)
class _ExternalReturnPart(ToolReturnPart):
    """A tool part subclassed outside `pydantic_ai`, like Harness's `ReadFileReturnPart`, with a field of its own."""

    run_id: str = ''


def test_cache_policy_keys_leave_out_framework_fields_on_an_external_subclass():
    """A per-run field a `pydantic_ai` class introduces is left out on a subclass defined elsewhere too.

    The subclass's own fields stay in the key, even one named like a per-run framework field. A unit test, since a recorded run can't show which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(part: _ExternalReturnPart) -> str | None:
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'value': [ModelRequest(parts=[part])]}, flow_parameters={}
        )

    part = _ExternalReturnPart(
        tool_name='read_file',
        content='Hello',
        tool_call_id='call_1',
        timestamp=datetime(2032, 1, 2, tzinfo=UTC),
        run_id='a',
    )
    assert key_for(replace(part, timestamp=datetime(2032, 1, 3, tzinfo=UTC))) == key_for(part)
    assert key_for(replace(part, run_id='b')) != key_for(part)


@dataclass(repr=False)
class _ExpiringReturnPart(ToolReturnPart):
    """A tool part subclassed outside `pydantic_ai` that redeclares an inherited field with a meaning of its own."""

    timestamp: datetime = field(default_factory=lambda: datetime(2032, 1, 1, tzinfo=UTC))


def test_cache_policy_keys_keep_an_inherited_field_an_external_subclass_redeclares():
    """A framework field a subclass defined elsewhere redeclares is its own field, so it stays in the key.

    A unit test, since a recorded run can't show which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(part: _ExpiringReturnPart) -> str | None:
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'value': [ModelRequest(parts=[part])]}, flow_parameters={}
        )

    part = _ExpiringReturnPart(tool_name='grant', content='ok', tool_call_id='call_1')
    assert key_for(replace(part, timestamp=datetime(2032, 1, 3, tzinfo=UTC))) != key_for(part)


@dataclass
class _AppConversation(Conversation):
    """An application's subclass of `Conversation`, passed as `deps`."""

    tenant: str = ''


def test_cache_policy_keys_keep_an_application_conversation_subclass_id():
    """A `pydantic_ai` class that isn't a message keeps its inherited fields in the key on a subclass defined elsewhere.

    A tool may load a conversation's data by its `conversation_id`, so two conversations must not share a key.
    A unit test, since a recorded run can't show which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(conversation_id: str) -> str | None:
        deps = _AppConversation(conversation_id=conversation_id, tenant='acme')
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'deps': deps}, flow_parameters={})

    assert key_for('conv-a') != key_for('conv-b')


def test_cache_policy_keys_keep_a_conversation_id_but_not_its_messages_per_run_fields():
    """A `Conversation` keeps its `conversation_id` in the key, while its messages still leave out their per-run fields.

    A tool may load a conversation's data by its id, so two conversations whose other inputs match must not share a
    key, whether the conversation is a task input or the run's `deps`. A unit test, since a recorded run can't show
    which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def conversation(conversation_id: str, *, message_ids: str, timestamp: datetime) -> Conversation:
        return Conversation(
            messages=[
                ModelRequest(
                    parts=[UserPromptPart(content='What is 2+2?', timestamp=timestamp)],
                    timestamp=timestamp,
                    run_id=message_ids,
                    conversation_id=message_ids,
                ),
                ModelResponse(
                    parts=[TextPart(content='4')],
                    usage=RequestUsage(input_tokens=10, output_tokens=10),
                    model_name='test-model',
                    timestamp=timestamp,
                    run_id=message_ids,
                    conversation_id=message_ids,
                ),
            ],
            conversation_id=conversation_id,
        )

    def key_for(value: Conversation, *, as_deps: bool = False) -> str | None:
        inputs = {'ctx': RunContext(deps=value, model=TestModel(), usage=RunUsage())} if as_deps else {'value': value}
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs=inputs, flow_parameters={})

    first = datetime(2032, 1, 2, tzinfo=UTC)
    second = datetime(2032, 1, 3, tzinfo=UTC)
    base = conversation('conv-a', message_ids='a', timestamp=first)
    for as_deps in (False, True):
        assert key_for(conversation('conv-b', message_ids='a', timestamp=first), as_deps=as_deps) != key_for(
            base, as_deps=as_deps
        )
        assert key_for(conversation('conv-a', message_ids='b', timestamp=second), as_deps=as_deps) == key_for(
            base, as_deps=as_deps
        )


def test_cache_policy_keys_combine_the_framework_field_and_authority_rules():
    """The two rules that leave fields out of keys compose: neither shadows the other.

    An operator instruction change keeps its pre-`authority` key, a failed attempt's `duration` stays out, and a field a
    tool part subclassed outside `pydantic_ai` adds still forks the key, all in one history. A unit test, since a
    recorded run can't show which fields a key was computed from.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    attempt = ModelRequestAttempt(
        model_name='primary',
        outcome='error',
        error='ModelHTTPError: 503',
        timestamp=datetime(2032, 1, 2, tzinfo=UTC),
        duration=timedelta(seconds=1.5),
    )

    def key_for(*, authority: Authority, duration: timedelta, run_id: str) -> str | None:
        change = InstructionDeltaPart(
            id=InstructionId(CapabilityInstructionSource('notes')),
            content='Keep notes short.',
            source=OperatorSource()
            if authority == 'operator'
            else CapabilitySource(capability_id='notes', authority=authority),
        )
        history: list[ModelMessage] = [
            ModelRequest(parts=[change]),
            ModelResponse(
                parts=[ToolCallPart(tool_name='read', args='{}', tool_call_id='call_1')],
                failed_attempts=[replace(attempt, duration=duration)],
            ),
            ModelRequest(
                parts=[_ExternalReturnPart(tool_name='read', content='ok', tool_call_id='call_1', run_id=run_id)]
            ),
        ]
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'messages': history}, flow_parameters={})

    base = key_for(authority='operator', duration=timedelta(seconds=1.5), run_id='a')
    assert key_for(authority='operator', duration=timedelta(seconds=9), run_id='a') == base
    assert key_for(authority='none', duration=timedelta(seconds=1.5), run_id='a') != base
    assert key_for(authority='operator', duration=timedelta(seconds=1.5), run_id='b') != base


def test_cache_policy_normalizes_only_framework_tool_call_ids():
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(tool_call_id: str) -> str | None:
        part = legacy_retry_prompt_part(content='retry', tool_name='tool', tool_call_id=tool_call_id)
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'messages': [part]}, flow_parameters={})

    assert key_for('pyd_ai_first') == key_for('pyd_ai_second')
    assert key_for('model-first') != key_for('model-second')


def test_cache_policy_hashes_non_utf8_bytes_by_value():
    """Bytes that aren't valid UTF-8 hash by value, not by which objects the payload shares.

    Prefect's JSON encoder can't serialize them, and on the `cloudpickle` fallback a payload that
    repeats one bytes object hashes differently from one holding two equal copies.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    data = b'\xff\xfe'
    assert key_for([data, data]) == key_for([data, bytes(bytearray(data))])
    assert key_for(data) != key_for(b'\xff\xfd')
    assert key_for(data) != key_for(bytearray(data))
    assert key_for(b'abc') != key_for('abc')
    assert key_for(data) != key_for(data.decode('latin-1'))
    assert key_for({1, 2}) != key_for([1, 2])
    # UTF-8 bytes already hash by value on the JSON path, so their keys are what Prefect computes.
    assert key_for(b'abc') == INPUTS.compute_key(task_ctx=mock_task_ctx, inputs={'value': b'abc'}, flow_parameters={})


@pytest.mark.parametrize('binary', [b'\xff\xfe', bytearray(b'\xff\xfe')], ids=['bytes', 'bytearray'])
@pytest.mark.parametrize('position', ['input', 'deps', 'validation_context'])
def test_cache_policy_distinguishes_binary_from_descriptor(binary: bytes | bytearray, position: str):
    """A caller's dict must not replay a binary input's task, even after repeated projection."""
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: Any) -> str | None:
        payload = {'items': ([value],)}
        if position == 'input':
            inputs = payload
        else:
            ctx = RunContext(
                deps=payload if position == 'deps' else None,
                validation_context=payload if position == 'validation_context' else None,
                model=TestModel(),
                usage=RunUsage(),
            )
            inputs = {'args': (ctx,)}
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs=inputs, flow_parameters={})

    # Copy the descriptor to an ordinary dict, as a caller could supply in the same cache scope.
    descriptor = dict(_cacheable_value(binary))
    binary_key, dict_key = key_for(binary), key_for(descriptor)
    assert binary_key is not None
    assert dict_key is not None
    assert binary_key != dict_key
    for value, expected in [(binary, binary_key), (descriptor, dict_key)]:
        for _ in range(3):
            value = _cacheable_value(value)
            assert key_for(value) == expected


def test_cacheable_value_hashes_non_utf8_bytes_by_value():
    """`_cacheable_value` projects bytes like the task keys do, and leaves a model on the `cloudpickle` fallback."""

    def digest_of(value: Any) -> str | None:
        return hash_objects(_cacheable_value(value))

    data = b'\xff\xfe'
    assert digest_of([data, data]) == digest_of([data, bytes(bytearray(data))])
    assert digest_of(data) != digest_of(data.decode('latin-1'))

    class Upload(BaseModel):
        data: bytes

    # Prefect can't JSON-encode this field either, so the model stays on the fallback and still forks the key.
    upload = Upload(data=data)
    assert _cacheable_value(upload) is upload
    assert digest_of(upload) is not None
    assert digest_of(upload) != digest_of(Upload(data=b'\xff\xfd'))

    class Uploads(BaseModel):
        lock: Any
        first: bytes | list[bytes]
        second: bytes | list[bytes]

    # A lock can't be hashed, so this model is expanded field by field and its bytes need projecting too.
    lock = threading.Lock()
    assert digest_of(Uploads(lock=lock, first=data, second=data)) == digest_of(
        Uploads(lock=lock, first=data, second=bytes(bytearray(data)))
    )
    assert digest_of(Uploads(lock=lock, first=[data], second=[data])) == digest_of(
        Uploads(lock=lock, first=[data], second=[bytes(bytearray(data))])
    )


def test_cache_policy_escapes_reserved_keys_once():
    """Escaping a caller's descriptor must not collide with another caller's already-prefixed key."""
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    class Deps(BaseModel):
        payload: Any
        lock: Any

    @dataclass
    class ReservedField:
        __pydantic_ai_binary__: Any

    descriptor = dict(_cacheable_value(b'\xff\xfe'))
    prefix, payload = next(iter(descriptor.items()))
    values = [b'\xff\xfe', descriptor, {prefix * 2: payload}, {prefix * 3: payload}]
    assert len({key_for(value) for value in values}) == len(values)
    assert key_for(ReservedField(payload)) == key_for(descriptor)
    for value in values:
        deps = Deps(payload=value, lock=threading.Lock())
        projected = _cacheable_value(deps)
        assert key_for(projected) == key_for(_cacheable_value(projected))
        assert key_for(projected) == key_for(_cacheable_value(deps))

    # Unrelated dictionary inputs retain their existing keys, including non-string keys.
    for value in [{'text': 'hello', 'data': b'abc'}, {1: 'hello'}]:
        assert key_for(value) == INPUTS.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})


@pytest.mark.parametrize(
    'item',
    [
        ImageUrl('https://example.com/a.png'),
        BinaryContent(data=b'\xff\xfe', media_type='image/png'),
        UploadedFile(file_id='file-abc123', provider_name='openai'),
        TextContent('hello'),
        StructuredContent({'count': 1}),
        CachePoint(),
    ],
    ids=['image_url', 'binary_content', 'uploaded_file', 'text_content', 'structured_content', 'cache_point'],
)
def test_cache_policy_keys_a_content_item_apart_from_a_dict_with_its_fields(
    item: ImageUrl | BinaryContent | UploadedFile | TextContent | CachePoint,
):
    """A content item's key includes its type, so a dict with the same fields can't replay its task's result.

    That holds for a dict copied from the item's projection too. A unit test, since a recorded run can't show which
    inputs share a key.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: object) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    same_fields = asdict(item)
    projection = dict(_cacheable_value(item))
    assert key_for(item) == key_for(replace(item))
    assert key_for(item) not in {key_for(same_fields), key_for(projection)}
    assert key_for([item]) != key_for([same_fields])


async def test_prefect_task_cache_does_not_replay_binary_for_dict():
    """Exercise Prefect's result store, including the repeat projection used by context inputs."""
    executed: list[str] = []

    @task(cache_policy=DEFAULT_PYDANTIC_AI_CACHE_POLICY, persist_result=True)
    async def identify(ctx: RunContext[Any]) -> str:
        result = 'binary' if isinstance(ctx.deps, bytes) else 'dictionary'
        executed.append(result)
        return result

    @flow
    async def compare() -> list[str]:
        binary = b'\xff\xfe'
        descriptor = dict(_cacheable_value(binary))
        results: list[str] = []
        for value in [binary, descriptor, binary, descriptor]:
            ctx = RunContext(deps=value, model=TestModel(), usage=RunUsage())
            results.append(await identify(ctx))
        return results

    assert await compare() == ['binary', 'dictionary', 'binary', 'dictionary']
    assert executed == ['binary', 'dictionary']


@pytest.mark.parametrize('content', ['hello', b'hello'])
@pytest.mark.parametrize('nested', [False, True])
def test_cacheable_value_preserves_dataclasses_in_expanded_models(content: str | bytes, nested: bool):
    """Pin the shared projection's pre-upgrade hash without relying on Prefect's result store."""

    @dataclass
    class Settings:
        content: str | bytes

    class Deps(BaseModel):
        settings: Any
        lock: Any

    settings = Settings(content)
    value = {'items': ([settings],)} if nested else settings
    projected = _cacheable_value(Deps(settings=value, lock=threading.Lock()))
    # Before binary normalization, expansion retained serializable dataclasses as objects.
    assert hash_objects(projected) == hash_objects({'settings': value, 'lock': '<non-serializable>'})


def test_cacheable_value_preserves_message_timestamps_in_expanded_models():
    """Messages exposed by model expansion retain the same timestamp-sensitive hash as before."""

    class Deps(BaseModel):
        message: ModelRequest
        lock: Any

    def digest_of(timestamp: datetime) -> str | None:
        message = ModelRequest(parts=[UserPromptPart('hello', timestamp=timestamp)])
        return hash_objects(_cacheable_value(Deps(message=message, lock=threading.Lock())))

    assert digest_of(datetime(2026, 1, 1, tzinfo=UTC)) != digest_of(datetime(2026, 1, 2, tzinfo=UTC))


async def test_cache_policy_hashes_tools_by_value_not_object_identity():
    """A tool task's key must depend on the tool's value, not on which objects the payload shares.

    `hash_objects` falls back to `cloudpickle` for anything its JSON serializer can't handle — a
    `ToolsetTool` carries an `args_validator` and a live toolset — and on that path the digest
    depends on object *sharing*, because pickle emits memo references for repeats. A first attempt
    passes the same string object as both `tool_name` and the tool definition's name, while a retry
    that replays the recorded `ModelResponse` passes a freshly deserialized one, so an
    identity-sensitive key never replays a tool result.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    toolset = FunctionToolset[None](id='value_addressed_toolset')

    @toolset.tool
    async def side_effect(ctx: RunContext[None]) -> str:
        return 'ok'  # pragma: no cover

    @toolset.tool
    async def other_effect(ctx: RunContext[None]) -> str:
        return 'ok'  # pragma: no cover

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tools = await toolset.get_tools(ctx)

    def key_for(tool_name: str, tool: ToolsetTool[None]) -> str | None:
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx,
            inputs={'tool_name': tool_name, 'tool_args': {}, 'ctx': ctx, 'tool': tool},
            flow_parameters={},
        )

    shared_name = tools['side_effect'].tool_def.name
    # An equal name that is a different object, as a deserialized `ToolCallPart.tool_name` is.
    deserialized_name = ''.join(['side', '_', 'effect'])
    assert deserialized_name == shared_name
    assert deserialized_name is not shared_name

    assert key_for(shared_name, tools['side_effect']) == key_for(deserialized_name, tools['side_effect'])
    # The tool definition still forks the key: a different tool is a different cache entry.
    assert key_for(shared_name, tools['side_effect']) != key_for(shared_name, tools['other_effect'])


def test_dynamic_tool_cache_identity_includes_prepared_definition() -> None:
    """A prepared dynamic-tool definition can change call and validation behavior."""
    cache_policy = PrefectAgentInputs()
    identity = _DynamicCallToolCacheIdentity()
    mock_task_ctx = MagicMock()
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    def key_for(tool_def: ToolDefinition) -> str | None:
        params = DynamicToolsetCallToolParams('search', tool_args={'query': 'x'}, ctx=ctx, tool_def=tool_def)
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx,
            inputs={'logical_inputs': identity.project(params)},
            flow_parameters={},
        )

    original = ToolDefinition(name='search', description='Search', timeout=1)
    equal_copy = ToolDefinition(name='search', description='Search', timeout=1)
    changed = ToolDefinition(name='search', description='Search carefully', timeout=2)

    assert key_for(original) == key_for(equal_copy)
    assert key_for(original) != key_for(changed)


async def test_cache_policy_forks_identically_defined_tools_from_different_toolsets():
    """Two toolsets exposing an identically defined tool must not share a cache entry.

    Tool names are only unique within a toolset, and every toolset's tool task is the same
    function, so `TASK_SOURCE` doesn't tell two toolsets apart either. The toolset's `id` is what
    separates them.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def toolset_with_search(toolset_id: str, result: str) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=toolset_id)

        async def search(ctx: RunContext[None], query: str) -> str:
            return result  # pragma: no cover

        toolset.add_function(search)
        return toolset

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    alpha = (await toolset_with_search('alpha', 'from alpha').get_tools(ctx))['search']
    beta = (await toolset_with_search('beta', 'from beta').get_tools(ctx))['search']
    assert alpha.tool_def == beta.tool_def

    def key_for(tool: ToolsetTool[None]) -> str | None:
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx,
            inputs={'tool_name': 'search', 'tool_args': {'query': 'x'}, 'ctx': ctx, 'tool': tool},
            flow_parameters={},
        )

    assert key_for(alpha) != key_for(beta)


def test_dynamic_tool_cache_identity_leaves_out_the_discovered_fingerprint() -> None:
    """A dynamic tool call keys the same with or without the fingerprint of its discovered definition.

    The task key is computed from the call's cache identity, which projects its name, arguments, run context and
    definition but not the fingerprint: that is derived from the tool the call was dispatched for, so it says nothing a
    result depends on, and a call recorded before it existed keeps its key.

    A unit test, not a VCR one: a cache key never appears in a recorded exchange, so only the projection can pin it.
    """
    cache_policy = PrefectAgentInputs()
    identity = _DynamicCallToolCacheIdentity()
    mock_task_ctx = MagicMock()
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool_def = ToolDefinition(name='search')

    def projection(discovered_fingerprint: str | None) -> tuple[object, ...]:
        params = DynamicToolsetCallToolParams(
            'search',
            tool_args={'query': 'x'},
            ctx=ctx,
            tool_def=tool_def,
            discovered_fingerprint=discovered_fingerprint,
        )
        return identity.project(params)

    with_fingerprint = projection(tool_def_fingerprint(tool_def))
    without_fingerprint = projection(None)
    assert with_fingerprint == without_fingerprint

    def key_for(logical_inputs: tuple[object, ...]) -> str | None:
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx, inputs={'logical_inputs': logical_inputs}, flow_parameters={}
        )

    assert key_for(with_fingerprint) == key_for(without_fingerprint)


def test_model_request_cache_identity_keys_the_attempt_only_after_the_first() -> None:
    """A first attempt keeps the five-element key a recorded flow holds; a later attempt appends its number.

    A unit test, not a VCR one: a cache key never appears in a recorded exchange, so only the projection can pin it.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hello')]
    parameters = ModelRequestParameters()

    def project(attempt: int) -> tuple[object, ...]:
        params = ModelRequestParams(
            messages=messages,
            model_settings=None,
            model_request_parameters=parameters,
            run_context=ctx,
            attempt=attempt,
        )
        return _ModelRequestCacheIdentity().project(params)

    assert project(1) == (None, messages, None, parameters, ctx)
    assert project(2) == (None, messages, None, parameters, 2, ctx)
    assert project(3) == (None, messages, None, parameters, 3, ctx)


def test_cache_policy_keys_the_run_context_tool_call_id_verbatim():
    """The ID of the call being made is keyed verbatim; the ones inside `messages` are normalized.

    `_strip_cache_excluded_fields` replaces framework-generated tool call IDs so an otherwise
    identical history hashes the same across runs, but it never reaches the `RunContext` itself —
    `_replace_run_context` has already projected it to a plain dict. That's deliberate: the current
    call's ID is what separates two parallel calls to the same tool with identical arguments, which
    must each execute rather than replay one another.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for_current_call(tool_call_id: str) -> str | None:
        ctx = RunContext[None](
            deps=None, model=TestModel(), usage=RunUsage(), tool_name='tool', tool_call_id=tool_call_id
        )
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'ctx': ctx}, flow_parameters={})

    assert key_for_current_call('pyd_ai_first') != key_for_current_call('pyd_ai_second')

    def key_for_history(tool_call_id: str) -> str | None:
        ctx = RunContext[None](
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            messages=[ModelResponse(parts=[ToolCallPart('tool', tool_call_id=tool_call_id)])],
        )
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'ctx': ctx}, flow_parameters={})

    assert key_for_history('pyd_ai_first') == key_for_history('pyd_ai_second')
    assert key_for_history('model-first') != key_for_history('model-second')


def test_cache_policy_keys_deferred_workspace_identity():
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(workspace_id: str) -> str | None:
        workspace = ref_workspace(WorkspaceRef(provider='fake', id=workspace_id))
        ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), workspace=workspace)
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'ctx': ctx}, flow_parameters={})

    assert key_for('alpha') != key_for('beta')


def test_cache_policy_excludes_non_serializable_metadata_and_validation_context():
    """`metadata` and `validation_context` hold arbitrary user values, like `deps`.

    They fork the key when they differ, and unhashable values fall back to the same stable
    sentinel instead of failing the task.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(metadata: dict[str, Any] | None = None, validation_context: Any = None) -> str | None:
        ctx = RunContext[None](
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            metadata=metadata,
            validation_context=validation_context,
        )
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'ctx': ctx}, flow_parameters={})

    assert key_for(metadata={'tenant': 'acme'}) != key_for(metadata={'tenant': 'globex'})
    assert key_for(validation_context={'lang': 'en'}) != key_for(validation_context={'lang': 'fr'})

    unhashable_key = key_for(metadata={'tenant': 'acme', 'lock': threading.Lock()})
    assert unhashable_key is not None
    assert unhashable_key == key_for(metadata={'tenant': 'acme', 'lock': threading.Lock()})
    assert unhashable_key != key_for(metadata={'tenant': 'globex', 'lock': threading.Lock()})


def test_cache_policy_excludes_non_serializable_deps():
    """Non-serializable dependency values are excluded without dropping serializable siblings.

    Prefect's `INPUTS.compute_key` raises `ValueError` on inputs it can't hash, and dependencies
    routinely hold live resources (HTTP clients, DB connections, locks), so the projection replaces
    those values with a stable sentinel while serializable dependency values still fork the key.
    """

    @dataclass
    class CacheDeps:
        tenant: str
        lock: threading.Lock = field(default_factory=threading.Lock)

    class CacheModelDeps(BaseModel):
        tenant: str
        # `Any` rather than `threading.Lock`: on Python < 3.13 `threading.Lock` is a factory
        # function, not a class, so pydantic warns (an error under pytest) when it's an annotation.
        lock: Any = Field(default_factory=threading.Lock)

    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(deps: object) -> str | None:
        ctx = RunContext(deps=deps, model=TestModel(), usage=RunUsage())
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'ctx': ctx}, flow_parameters={})

    assert key_for(CacheDeps(tenant='acme')) != key_for(CacheDeps(tenant='globex'))
    assert key_for(CacheDeps(tenant='acme')) == key_for(CacheDeps(tenant='acme'))
    assert key_for(CacheModelDeps(tenant='acme')) != key_for(CacheModelDeps(tenant='globex'))
    assert key_for(CacheModelDeps(tenant='acme')) == key_for(CacheModelDeps(tenant='acme'))

    lock_key = key_for(threading.Lock())
    assert lock_key is not None
    assert lock_key == key_for(threading.Lock())

    assert key_for('acme') != key_for('globex')

    # Containers recurse per item: serializable members fork the key, unhashable members don't.
    assert key_for(['acme', threading.Lock()]) == key_for(['acme', threading.Lock()])
    assert key_for(('acme', threading.Lock())) != key_for(('globex', threading.Lock()))

    all_deps = [
        CacheDeps(tenant='acme'),
        CacheModelDeps(tenant='acme'),
        threading.Lock(),
        ['acme', threading.Lock()],
        ('acme', threading.Lock()),
    ]
    projected = [
        projected_cache_inputs({'ctx': RunContext(deps=deps, model=TestModel(), usage=RunUsage())})['ctx']['deps']
        for deps in all_deps
    ]
    assert projected == snapshot(
        [
            {'tenant': 'acme', 'lock': '<non-serializable>'},
            {'tenant': 'acme', 'lock': '<non-serializable>'},
            '<non-serializable>',
            ['acme', '<non-serializable>'],
            ('acme', '<non-serializable>'),
        ]
    )


@pytest.mark.parametrize('container', ['tuple', 'list', 'dict'])
def test_cache_policy_projects_nested_run_context_and_tool(container: Literal['tuple', 'list', 'dict']):
    """The projection reaches a `RunContext`/`ToolsetTool` nested in a container, not just a top-level one.

    `PrefectOperationBackend` passes an operation's logical inputs as a single `*args` tuple
    (so nothing caps how many inputs an operation may have), which means neither ever
    arrives as a top-level bound parameter. Without recursion the raw `RunContext` is hashed and
    `compute_key` raises `Unable to create hash` for any agent whose `deps` hold a live resource.
    A list or dict nests them the same way, and a nested `RunContext` is projected as a top-level one is.
    """

    def nest(items: tuple[object, ...]) -> object:
        if container == 'tuple':
            return items
        if container == 'list':
            return list(items)
        return dict(zip(('tool_name', 'args', 'ctx', 'tool'), items))

    @dataclass
    class CacheDeps:
        tenant: str
        lock: threading.Lock = field(default_factory=threading.Lock)

    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(tenant: str, tool_name: str) -> str | None:
        ctx = RunContext(deps=CacheDeps(tenant=tenant), model=TestModel(), usage=RunUsage())
        tool = ToolsetTool(
            toolset=FunctionToolset(),
            tool_def=ToolDefinition(name=tool_name),
            max_retries=0,
            args_validator=TOOL_SCHEMA_VALIDATOR,
        )
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx,
            inputs={'unit_name': 'unit', 'args': nest((tool_name, {}, ctx, tool))},
            flow_parameters={},
        )

    # Hashable at all -- this is what regresses if the projection stops recursing.
    assert key_for('acme', 'tool') is not None
    assert key_for('acme', 'tool') == key_for('acme', 'tool')
    # And still discriminating through the container.
    assert key_for('acme', 'tool') != key_for('globex', 'tool')
    assert key_for('acme', 'tool') != key_for('acme', 'other')

    ctx = RunContext(deps=CacheDeps(tenant='acme'), model=TestModel(), usage=RunUsage())
    assert projected_cache_inputs({'args': nest(('tool', {}, ctx))}) == {
        'args': nest(('tool', {}, projected_cache_inputs({'ctx': ctx})['ctx']))
    }


def test_cache_policy_projects_a_bare_tool_definition_in_the_inputs():
    """A dynamic tool call's cache identity carries a bare `ToolDefinition`, which also needs projecting.

    `_FunctionCallToolCacheIdentity` projects a `ToolsetTool`, which the policy replaces with its
    value identity, but `_DynamicCallToolCacheIdentity` carries `params.tool_def` directly. A
    `ToolDefinition`'s `metadata` is where per-tool config lives, so it can hold a live resource --
    a `TaskConfig` carrying a `cache_policy`, or anything else a user put there -- and hashing one
    raw fails outright with `Unable to create hash` instead of falling back to the sentinel.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(tool_name: str) -> str | None:
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        tool_def = ToolDefinition(
            name=tool_name,
            metadata={'prefect': TaskConfig(cache_policy=PrefectAgentInputs()), 'live': threading.Lock()},
        )
        return cache_policy.compute_key(
            task_ctx=mock_task_ctx,
            inputs={'unit_name': 'unit', 'args': (tool_name, {}, ctx, tool_def)},
            flow_parameters={},
        )

    # Hashable at all -- this is what regresses when the bare definition isn't projected.
    assert key_for('tool') is not None
    assert key_for('tool') == key_for('tool')
    # And still discriminating: the sentinel replaces only the unhashable parts.
    assert key_for('tool') != key_for('other')


async def test_cache_policy_with_tuples():
    """Test that cache policy handles tuples with timestamps correctly."""
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    time1 = datetime.now()
    time2 = time1 + timedelta(minutes=5)

    time3 = time2 + timedelta(minutes=5)
    time4 = time3 + timedelta(minutes=5)

    # Create a tuple with timestamps
    data_with_tuple_1 = (
        UserPromptPart(content='Question', timestamp=time1),
        TextPart(content='Answer'),
        UserPromptPart(content='Follow-up', timestamp=time2),
    )

    data_with_tuple_2 = (
        UserPromptPart(content='Question', timestamp=time3),
        TextPart(content='Answer'),
        UserPromptPart(content='Follow-up', timestamp=time4),
    )

    assert cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={'messages': data_with_tuple_1},
        flow_parameters={},
    ) == cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={'messages': data_with_tuple_2},
        flow_parameters={},
    )


async def test_cache_policy_empty_inputs():
    """Test that cache policy returns None for empty inputs."""
    cache_policy = PrefectAgentInputs()

    mock_task_ctx = MagicMock()

    # Test with empty inputs
    result = cache_policy.compute_key(
        task_ctx=mock_task_ctx,
        inputs={},
        flow_parameters={},
    )

    assert result is None


def test_cache_key_projects_permission_layers_only_when_set():
    """A delegation under another managed layer can end differently, so the layer forks the key; none leaves it as it was.

    A unit test: no provider response shows a cache key, so the projection is asserted directly.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert '_permission_layers' not in projected_cache_inputs({'ctx': ctx})['ctx']
    layer: list[dict[str, Any]] = [{'max_mode': 'auto', 'managed_rules': [], 'ask_commands': []}]
    set_permission_layers(ctx, layer)
    assert projected_cache_inputs({'ctx': ctx})['ctx']['_permission_layers'] == layer


def test_cache_key_projects_model_request_parameters_only_when_set():
    """A durable `process_history` reading the request's parameters must not replay a history processed for others.

    A unit test: no provider response shows a cache key, so the keys of a capability operation's task inputs are
    compared directly.
    """

    def key(params: ModelRequestParameters | None) -> str | None:
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', model_request_parameters=params)
        # The inputs `PrefectOperationBackend` gives a capability operation's task: `CapabilityCacheIdentity`'s
        # projection, then the operation's sequence key and ordinal.
        logical_inputs: tuple[object, ...] = ('test', {'messages': []}, ctx, 'sequence', 0)
        return PrefectAgentInputs().compute_key(
            task_ctx=MagicMock(),
            inputs={'operation_name': 'process_history', 'logical_inputs': logical_inputs},
            flow_parameters={},
        )

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert 'model_request_parameters' not in projected_cache_inputs({'ctx': ctx})['ctx']

    tool_a = ModelRequestParameters(function_tools=[ToolDefinition(name='a')], revealed_tool_names={'x', 'y'})
    assert key(tool_a) != key(ModelRequestParameters(function_tools=[ToolDefinition(name='b')]))
    assert key(tool_a) != key(None)
    assert key(tool_a) == key(
        ModelRequestParameters(function_tools=[ToolDefinition(name='a')], revealed_tool_names={'y', 'x'})
    )
    projected = projected_cache_inputs({'ctx': replace(ctx, model_request_parameters=tool_a)})['ctx']
    assert projected['model_request_parameters']['revealed_tool_names'] == ['x', 'y']


def test_cache_key_run_context_projection_is_exhaustive():
    """Every `RunContext` field must be consciously categorized for Prefect cache-key hashing.

    A task's cache key is derived from a hashable projection of `RunContext` (see
    `_replace_run_context`). A field that affects a step's behavior but is omitted from the
    projection causes cache collisions: two runs differing only in that field share a key and
    one replays the other's result. This test fails when a `RunContext` field is added until
    it's either included in the projection or listed in `cache_irrelevant` with a reason — the
    same drift that left `loaded_capability_ids`/`discovered_tool_names` out of the key.

    Each reason has to hold for the *tool* task, whose only other inputs are the tool's name, its
    arguments, and its `ToolDefinition`. "Hashed as a separate task input" is a model-request-task
    reason and never a tool-task one: nothing carries the prompt, the history or the run metadata
    into a tool task's key except this projection.
    """
    # Fields that legitimately don't belong in the cache key, each with its reason.
    cache_irrelevant = {
        'usage',  # accumulates during the run rather than being an input to it
        'tracer',  # tracing plumbing, not run state
        'tool_manager',  # live ToolManager, not hashable run state
        'capabilities',  # live capability objects, not hashable run state
        'root_capability',  # live capability tree (static config); run-varying loaded state is projected via loaded_capability_ids/discovered_tool_names
        'pending_messages',  # live run queue, not hashable run state
        '_compaction_requests',  # live run state; a request made inside a task raises, so it's never a task input
        'trace_include_content',  # tracing config, fixed for the agent rather than varying per run
        'instrumentation_version',  # tracing config, fixed for the agent rather than varying per run
        'partial_output',  # only set for output validators, which run in flow code, never inside a task
        'run_id',  # per-run id; deliberately excluded so an identical run replays instead of re-executing
        'conversation_id',  # per-conversation id; same rationale as run_id
        'capability_active',  # derived from loaded_capability_ids plus the static capability set, which are projected
        '_mcp_tool_defs_cache',  # live per-run memo of MCP tool defs, reconstructed from messages
        '_appended_messages',  # live record of the history, which `messages` already projects
        '_code_unloaded_cache',  # live memo of what `messages`, which is projected, records of unloads
        '_event_stream_buffer',  # live per-run event buffer drained in flow code, not a task input
        '_pending_immediate_dispatches',  # live stream-deduplication state, not a task input
        '_event_stream_replacements',  # live legacy-replacement state applied at stream position, not a task input
        '_capability',  # live capability instance used only while dispatching workflow-side hooks
        'realtime_session',  # live RealtimeSession, not hashable run state; sessions don't run inside Prefect tasks
        '_cancellation',  # runtime-only cancellation controller; carries no run inputs and must not fork the cache key
        '_in_flight',  # runtime-only in-flight work registry; carries no run inputs and must not fork the cache key
        '_durable_operations',  # runtime callables are derived from the static agent and do not vary cache identity
        '_run_capabilities_by_id',  # live instances are represented by their projected capability state instead
        '_activated_capabilities',  # live capability instances `on_activate` ran for, tracked workflow-side; not run inputs
        '_capability_resolutions',  # live capability instances for the run span's record; no effect on a task result
        '_output_submitter',  # live view of the run's graph state; carries no inputs and must not fork the cache key
        # Toolsets the run holds entered, built from `deps`, which is projected: they carry no
        # input the task's own resolution wouldn't reach, so they must not fork the key.
        '_run_held_toolsets',
        '_dispatched_tool_name',  # only read by `emit` to resolve attribution via the live `tool_manager`
        '_dispatched_capability',  # the live capability that owned the tool, a fallback for that attribution
        '_answered_by',  # read only by the `Instrumentation` span opened by the run's hooks; no input to a task
        # Live contexts of the runs this one was started in, read only for the settings a request is sent with,
        # which are never part of a task's inputs.
        '_enclosing_runs',
        '_tool_call',  # the call's args as sent; the validated args the tool task gets are hashed already
        '_run_error',  # set only on the context `on_deactivate` gets when the run ends; no input to a task
        # Set only on a run replaying along a path recorded before a replay patch, which Prefect never takes: its
        # `_patched` always answers `True`, so a refused call is refused in flow code and never reaches a task.
        '_tool_refusal',
        # Span ids for parenting and linking spans; they differ on every attempt, so in the key every retry would miss
        # the cache and run the task's work again.
        '_run_span',
        '_tool_call_span',
    }
    projected_via_derived_key = {
        'workspace',  # projected as `workspace_id`, known without connecting a deferred workspace
        # Projected as `_capability_state`, the serialized `tool_access='copy'` values a tool task starts from, and
        # only when there are any.
        '_run_state',
    }
    projected_only_when_set = {
        '_tool_name_path',  # so keys of toolsets listed outside a name-changing wrapper don't change
        'deadline',  # so keys of runs without a `timeout=` don't change
        'user_id',  # so keys of runs without one don't change
        'network',  # projected as the egress proxy's fingerprint, so keys of runs without a proxy don't change
        '_permission_layers',  # so keys of calls without a managed layer don't change
        'model_request_parameters',  # set only while `process_history` runs, so keys of tool tasks don't change
    }
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    projected = set(_replace_run_context({'ctx': ctx})['ctx'])
    all_fields = set(RunContext.__dataclass_fields__)

    overlap = projected & cache_irrelevant
    assert not overlap, f'Fields both projected and marked irrelevant: {overlap}'

    uncategorized = all_fields - (projected | cache_irrelevant | projected_via_derived_key | projected_only_when_set)
    assert not uncategorized, (
        f'Uncategorized `RunContext` fields: {uncategorized}. Add each to the `_replace_run_context` '
        'projection (if it should fork the cache key) or to `cache_irrelevant` (with a reason).'
    )
    # A context that doesn't set them hashes as it did before they were projected.
    assert projected.isdisjoint(projected_only_when_set | projected_via_derived_key)
    # Nor does the key `_run_state` is projected as, when there's no copied state.
    assert '_capability_state' not in projected

    # Each field set to its own value, so a projection that reads, transforms or drops the wrong one shows here.
    populated = RunContext(
        deps={'tenant': 'acme'},
        model=TestModel(),
        usage=RunUsage(),
        _model_id='test:model-id',
        usage_limits=UsageLimits(request_limit=7),
        deadline=datetime(2030, 1, 1, tzinfo=UTC),
        agent=Agent(name='agent-name'),
        prompt='the prompt',
        messages=[ModelRequest(parts=[UserPromptPart('hi')])],
        validation_context={'lang': 'en'},
        retries={'tool': 2},
        tool_call_id='call-id',
        tool_name='tool',
        retry=1,
        max_retries=3,
        run_step=4,
        tool_call_approved=True,
        tool_call_metadata={'approved_by': 'ops'},
        metadata={'trace': 'abc'},
        model_settings={'temperature': 0.5},
        workspace=ref_workspace(WorkspaceRef(provider='fake', id='ws')),
        loaded_capability_ids={'cap-b', 'cap-a'},
        discovered_tool_names={'tool-b', 'tool-a'},
        _anchored_evidence=AnchoredEvidence(
            discovered_tool_names=frozenset({'anchored-tool'}), loaded_capability_ids=frozenset({'anchored-cap'})
        ),
        _tool_name_path=('prefix_',),
        _run_state=_run_state_with_notes(['noted']),
        user_id='u-1',
    )
    assert projected_cache_inputs({'ctx': populated}) == snapshot(
        {
            'ctx': {
                'deps': {'tenant': 'acme'},
                'agent': 'agent-name',
                'model': 'test:test',
                '_model_id': 'test:model-id',
                'retries': {'tool': 2},
                'tool_call_id': 'call-id',
                'tool_name': 'tool',
                'prompt': 'the prompt',
                'metadata': {'trace': 'abc'},
                'validation_context': {'lang': 'en'},
                'model_settings': {'temperature': 0.5},
                'messages': [
                    {
                        'parts': [{'content': 'hi', 'part_kind': 'user-prompt'}],
                        'instructions': None,
                        'kind': 'request',
                        'metadata': None,
                        'state': 'complete',
                    }
                ],
                'tool_call_approved': True,
                'tool_call_metadata': {'approved_by': 'ops'},
                'retry': 1,
                'max_retries': 3,
                'run_step': 4,
                'loaded_capability_ids': ['cap-a', 'cap-b'],
                'discovered_tool_names': ['tool-a', 'tool-b'],
                '_anchored_evidence': (['anchored-tool'], ['anchored-cap']),
                'usage_limits': {
                    'cost_limit': None,
                    'request_limit': 7,
                    'tool_calls_limit': None,
                    'input_tokens_limit': None,
                    'output_tokens_limit': None,
                    'total_tokens_limit': None,
                    'per_request_input_tokens_limit': None,
                    'count_tokens_before_request': False,
                },
                'workspace': {'provider': 'fake', 'id': 'ws'},
                '_tool_name_path': ('prefix_',),
                'deadline': datetime(2030, 1, 1, tzinfo=UTC),
                '_capability_state': {'_Notes.lines': ['noted']},
                'user_id': 'u-1',
            }
        }
    )


class _Notes(AbstractCapability[None]):
    lines: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], tool_access='copy')


def _run_state_with_notes(lines: list[str]) -> CapabilityStateValues:
    run_state = CapabilityStateValues()
    run_state.set(_Notes(), _Notes.lines, lines)
    return run_state


class _Seen(AbstractCapability[None]):
    ids: ClassVar[CapabilityState[set[int]]] = CapabilityState(set[int], tool_access='copy')


def test_cache_key_capability_state_ignores_set_order():
    """A set in copied capability state is keyed by its items, not the order it iterates them in.

    That order depends on how the set was built, and for strings on `PYTHONHASHSEED`, so a flow retried on another
    worker would otherwise miss the cache. Two ints that land in the same hash slot iterate in insertion order, which
    shows the same thing in one process.

    A unit test: the cache-key projection never reaches a provider, so no recorded exchange shows it.
    """
    first, second = {1, 9}, {9, 1}
    assert first == second and list(first) != list(second)

    def projected(ids: set[int]) -> object:
        run_state = CapabilityStateValues()
        run_state.set(_Seen(), _Seen.ids, ids)
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), _run_state=run_state)
        return projected_cache_inputs({'ctx': ctx})['ctx']['_capability_state']

    assert projected(first) == projected(second) == snapshot({'_Seen.ids': [1, 9]})


async def test_repeated_run_hits_cache():
    """Same prompt across two separate flow runs must only call the model once.

    `PrefectAgent.run()` wraps each call in its own Prefect flow, so a cross-flow
    cache hit requires the Model Request task's cache key to be stable across flow
    runs. This is a field-agnostic regression guard: any per-run field that leaks
    into the hashed inputs (today `run_id`/`timestamp`, or anything added to
    `ModelMessage` in the future) will make the two keys differ, miss the cache,
    and fail this test with `call_count == 2`. The UUID in the prompt keeps the
    test isolated from any other run in the session-scoped Prefect test harness.
    """
    call_count = 0

    def counting_model(_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart('4')])

    prefect_agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(FunctionModel(counting_model), name='cache_test_agent'),
        model_task_config=TaskConfig(cache_policy=PrefectAgentInputs()),
    )

    prompt = f'What is 2+2? {uuid.uuid4()}'
    result1 = await prefect_agent.run(prompt)
    result2 = await prefect_agent.run(prompt)
    assert call_count == 1

    # A replayed response must keep the run/conversation that produced it. If the cached payload
    # were re-stamped with the replaying run's IDs, provider server-side state guards (e.g. OpenAI
    # `openai_conversation_id='auto'`) would treat another conversation's response as their own and
    # continue its provider-side conversation.
    response1, response2 = result1.all_messages()[-1], result2.all_messages()[-1]
    assert [response1.run_id, response1.conversation_id, response2.run_id, response2.conversation_id] == [
        (producing_run_id := IsSameStr()),
        (producing_conversation_id := IsSameStr()),
        producing_run_id,
        producing_conversation_id,
    ]
    # The replay belongs to a different run: run 2's own request carries its own fresh `run_id`.
    request2 = result2.all_messages()[0]
    assert request2.run_id == IsStr()
    assert request2.run_id != response2.run_id


async def test_durability_repeated_run_hits_cache_preserves_provenance():
    """The capability path stamps cached responses with their producing run and conversation."""
    call_count = 0

    def counting_model(_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart('4')])

    agent = Agent(
        FunctionModel(counting_model),
        name='durability_cache_test_agent',
        capabilities=[PrefectDurability(model_task_config=TaskConfig(cache_policy=PrefectAgentInputs()))],
    )

    @flow
    async def run_agent(prompt: str) -> AgentRunResult[str]:
        return await agent.run(prompt)

    prompt = f'What is 2+2? {uuid.uuid4()}'
    result1 = await run_agent(prompt)
    result2 = await run_agent(prompt)
    assert call_count == 1
    response1, response2 = result1.all_messages()[-1], result2.all_messages()[-1]
    assert [response1.run_id, response1.conversation_id, response2.run_id, response2.conversation_id] == [
        (producing_run_id := IsSameStr()),
        (producing_conversation_id := IsSameStr()),
        producing_run_id,
        producing_conversation_id,
    ]
    assert result2.all_messages()[0].run_id != response2.run_id


@dataclass(kw_only=True)
class _CachedNotePart(InstructionCapabilityPart, namespace='test_prefect', name='note'):
    pass


@dataclass(kw_only=True)
class _CachedPagePart(DataCapabilityPart, namespace='test_prefect', name='page', tag='page'):
    pass


@dataclass
class _EnqueuesCapabilityParts(AbstractCapability[object]):
    """Sends an instruction part and a data part with each request, as a capability reporting on its work."""

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.enqueue(
            _CachedNotePart(content=OperatorText('Be brief.'), source=OperatorSource()),
            _CachedPagePart(content='Page text.', source=ToolResultSource(tool_name='fetch')),
        )
        return request_context


async def test_durability_tool_that_enqueues_then_raises_delivers_its_message_when_the_run_recovers() -> None:
    """A tool task that raised after it enqueued delivers the message, as a run outside Prefect does (#19681).

    Not a VCR test: it reads the history a `TestModel` run records.
    """

    async def recover(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return f'Recovered from {type(error).__name__}.'

    agent = Agent(
        TestModel(call_tools='all'),
        name='enqueue_then_raise_prefect_agent',
        deps_type=type(None),
        capabilities=[Hooks[None](tool_execute_error=recover), PrefectDurability()],
    )

    @agent.tool
    async def look_up(ctx: RunContext[None]) -> str:
        ctx.enqueue('The lookup service is flaky today.')
        raise RuntimeError('lookup failed')

    @flow
    async def run_agent() -> list[str]:
        result = await agent.run('Look it up')
        return [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, UserPromptPart | ToolReturnPart)
        ]

    assert await run_agent() == ['Look it up', 'Recovered from RuntimeError.', 'The lookup service is flaky today.']


async def test_durability_repeated_run_with_capability_parts_hits_cache():
    """A capability part gets a fresh `record_id`, `timestamp` and, from an unnamed capability, `capability_id` each run.

    None of them reaches the model, so a retried flow that sends the same parts must read the cached response
    rather than call the model again.
    """
    call_count = 0

    def counting_model(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart('4')])

    agent = Agent(
        FunctionModel(counting_model),
        name='capability_part_cache_test_agent',
        capabilities=[
            _EnqueuesCapabilityParts(),
            PrefectDurability(model_task_config=TaskConfig(cache_policy=PrefectAgentInputs())),
        ],
    )

    @flow
    async def run_agent(prompt: str) -> AgentRunResult[str]:
        return await agent.run(prompt)

    prompt = f'What is 2+2? {uuid.uuid4()}'
    first = await run_agent(prompt)
    second = await run_agent(prompt)
    parts = [
        [part for message in result.all_messages() for part in message.parts if isinstance(part, _CachedPagePart)]
        for result in (first, second)
    ]
    # The parts differ between the runs only in what never reaches the model.
    [[first_part], [second_part]] = parts
    assert first_part.record_id != second_part.record_id
    assert call_count == 1


async def test_durability_cache_identity_distinguishes_model_inputs_and_tool_arguments() -> None:
    """Native operation dispatch gives Prefect every logical input that forks task behavior."""
    model_inputs: list[str] = []
    tool_arguments: list[int] = []

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        prompt = next(
            cast(str, part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, UserPromptPart)
        )
        model_inputs.append(prompt)
        return ModelResponse(parts=[ToolCallPart('record_argument', {'value': int(prompt)})])

    async def record_argument(value: int) -> str:
        tool_arguments.append(value)
        return str(value)

    agent = Agent(
        FunctionModel(model_fn),
        name='cache_identity_inputs',
        tools=[record_argument],
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_distinct_inputs() -> None:
        await agent.run('1')
        await agent.run('2')

    await run_distinct_inputs()
    assert model_inputs == ['1', '2']
    assert tool_arguments == [1, 2]


async def test_flow_retry_replays_tool_result() -> None:
    """A flow retry replays a tool task's recorded result instead of re-running the tool body.

    A tool task's hashed inputs have to be value-addressed. When the preceding model-request task
    replays its recorded `ModelResponse`, the deserialized `tool_name` is a different string object
    than the one the live call produced, so any input that pushes `hash_objects` onto its
    `cloudpickle` fallback (before: the live `ToolsetTool` and its `args_validator`) makes the key
    depend on pickle memo layout rather than on values, and the tool's side effects are duplicated.
    """
    tool_runs: list[str] = []
    model_runs = 0

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        nonlocal model_runs
        model_runs += 1
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('record_side_effect')])

    toolset = FunctionToolset[object](id='retry_replay_toolset')

    @toolset.tool
    async def record_side_effect(ctx: RunContext[object]) -> str:
        """Stands in for a charge, an email, or any other non-idempotent effect."""
        tool_runs.append(ctx.tool_name or '')
        return 'ok'

    agent = Agent(
        FunctionModel(model_fn),
        name='retry_replay_agent',
        toolsets=[toolset],
        capabilities=[PrefectDurability[object]()],
    )

    attempts = 0

    @flow(retries=1)
    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('go')
        # Fail after the agent run, so the retry has both tasks' results to replay.
        if attempts == 1:
            raise RuntimeError('boom')
        return result.output

    assert await flaky() == 'done'
    assert attempts == 2
    assert tool_runs == ['record_side_effect']
    assert model_runs == 2


async def test_flow_retry_replays_tools_of_a_capability_without_an_id() -> None:
    """A flow retry replays the model requests and tool calls of a tool contributed by a capability with no `id`.

    Each run stamps such a tool's definition with a new synthetic `capability_id`, which used to fork the key of every
    model request and tool call that carries the definition.
    """
    tool_runs: list[str] = []
    model_runs = 0

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        nonlocal model_runs
        model_runs += 1
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('record_side_effect')])

    toolset = FunctionToolset[object](id='unnamed_capability_toolset')

    @toolset.tool
    async def record_side_effect(ctx: RunContext[object]) -> str:
        tool_runs.append(ctx.tool_name or '')
        return 'ok'

    agent = Agent(
        FunctionModel(model_fn),
        name='unnamed_capability_retry_agent',
        capabilities=[Toolset(toolset), PrefectDurability[object]()],
    )

    attempts = 0

    @flow(retries=1)
    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('go')
        # Fail after the agent run, so the retry has both tasks' results to replay.
        if attempts == 1:
            raise RuntimeError('boom')
        return result.output

    assert await flaky() == 'done'
    assert attempts == 2
    assert tool_runs == ['record_side_effect']
    assert model_runs == 2


async def test_flow_retry_replays_model_request_with_binary_history() -> None:
    """A flow retry replays a model request whose history holds non-UTF-8 binary content.

    Prefect's JSON encoder can't serialize bytes that aren't valid UTF-8, so a history holding an
    image used to push `hash_objects` onto its `cloudpickle` fallback. The follow-up run's history
    includes the first run's replayed (deserialized) response, which shares objects differently
    than the live one did, so the key changed and the follow-up request was submitted again.
    """
    model_inputs: list[str] = []
    tool_runs = 0

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if isinstance(part, UserPromptPart):
            model_inputs.append(part.content if isinstance(part.content, str) else str(part.content[0]))
            if part.content == 'use tool':
                return ModelResponse(parts=[ToolCallPart('side_effect')])
        else:
            model_inputs.append(part.part_kind)
        return ModelResponse(parts=[TextPart('answer')])

    agent = Agent(FunctionModel(model_fn), name='binary_history_agent', capabilities=[PrefectDurability[object]()])

    @agent.tool_plain
    def side_effect() -> str:
        nonlocal tool_runs
        tool_runs += 1
        return 'done'

    attempts = 0

    @flow(retries=1)
    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run(['look', BinaryContent(data=b'\xff\xfe', media_type='image/png')])
        follow_up = await agent.run('follow up', message_history=result.all_messages())
        tool_run = await agent.run('use tool', message_history=follow_up.all_messages())
        # Fail after every run, so the retry has each model request's and tool's result to replay.
        if attempts == 1:
            raise RuntimeError('boom')
        return tool_run.output

    assert await flaky() == 'answer'
    assert attempts == 2
    assert model_inputs == ['look', 'follow up', 'use tool', 'tool-return']
    assert tool_runs == 1


async def test_flow_retry_keeps_run_deadline() -> None:
    """The run's start time is a cached task, so a flow retry counts `timeout=` from the first attempt."""
    agent = Agent(TestModel(), name='retry_deadline_agent', capabilities=[PrefectDurability[object]()])
    deadlines: list[datetime | None] = []

    @flow(retries=1)
    async def flaky() -> str:
        async with agent.iter('go', timeout=3600) as agent_run:
            async for _node in agent_run:
                pass
        deadlines.append(agent_run.ctx.deps.deadline)
        # Fail after the agent run, so the retry replays its recorded start time.
        if len(deadlines) == 1:
            raise RuntimeError('boom')
        assert agent_run.result is not None
        return agent_run.result.output

    assert await flaky() == 'success (no tool calls)'
    first, retried = deadlines
    assert first is not None
    assert retried == first


async def test_flow_retry_selector_sees_run_ids_and_deadline() -> None:
    """A model selector sees the run's cached default IDs and deadline on every step, and again on a flow retry."""
    selections: list[tuple[int, str | None, str | None, datetime | None]] = []

    def select(ctx: ModelSelectionContext[object]) -> Model:
        selections.append((ctx.run_step, ctx.run_id, ctx.conversation_id, ctx.deadline))
        assert ctx.model is not None
        return ctx.model

    agent = Agent(
        TestModel(),
        name='retry_selector_agent',
        capabilities=[SelectModel(select), PrefectDurability[object]()],
    )

    @agent.tool_plain
    def advance() -> str:
        return 'advanced'

    attempts: list[tuple[str, str, str]] = []

    @flow(retries=1)
    async def flaky() -> str:
        context = FlowRunContext.get()
        assert context is not None and context.flow_run is not None
        result = await agent.run('go', timeout=3600)
        attempts.append((str(context.flow_run.id), result.run_id, result.conversation_id))
        if len(attempts) == 1:
            raise RuntimeError('boom')
        return result.output

    await flaky()
    [(_, run_id, conversation_id)] = set(attempts)
    assert uuid.UUID(run_id).version == 4
    deadline = selections[0][3]
    assert deadline is not None
    assert selections == [(step, run_id, conversation_id, deadline) for _ in attempts for step in (1, 2)]


async def test_flow_retry_keeps_each_concurrent_run_deadline() -> None:
    """Concurrent runs that reach their start time in a different order on a retry each keep their own deadline."""
    agent = Agent(TestModel(), name='concurrent_deadline_agent', capabilities=[PrefectDurability[object]()])
    attempts: list[dict[str, datetime | None]] = []

    async def run_branch(run_id: str, deadlines: dict[str, datetime | None], after: asyncio.Event | None) -> None:
        if after is not None:
            await after.wait()
        async with agent.iter('go', timeout=3600, run_id=run_id) as agent_run:
            async for _node in agent_run:
                pass
        deadlines[run_id] = agent_run.ctx.deps.deadline

    @flow(retries=1)
    async def branches() -> None:
        deadlines: dict[str, datetime | None] = {}
        attempts.append(deadlines)
        # The retry starts the runs in the opposite order.
        first, second = ('left', 'right') if len(attempts) == 1 else ('right', 'left')
        first_done = asyncio.Event()

        async def run_first() -> None:
            await run_branch(first, deadlines, None)
            first_done.set()

        await asyncio.gather(run_first(), run_branch(second, deadlines, first_done))
        if len(attempts) == 1:
            raise RuntimeError('boom')

    await branches()
    original, retried = attempts
    assert original['left'] != original['right']
    assert retried == original


@pytest.mark.parametrize('retry_timeout', [3600, 1800])
async def test_flow_retry_replays_tool_result_only_under_the_same_deadline(retry_timeout: int) -> None:
    """A tool that can read the run's deadline replays its result on a flow retry only if the retry has the same deadline."""
    tool_runs: list[datetime | None] = []

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('budgeted_work')])

    toolset = FunctionToolset[object](id='deadline_replay_toolset')

    @toolset.tool
    async def budgeted_work(ctx: RunContext[object]) -> str:
        tool_runs.append(ctx.deadline)
        return 'ok'

    agent = Agent(
        FunctionModel(model_fn),
        name=f'deadline_replay_agent_{retry_timeout}',
        toolsets=[toolset],
        capabilities=[PrefectDurability[object]()],
    )
    attempts = 0

    @flow(retries=1)
    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('go', run_id='budgeted-run', timeout=3600 if attempts == 1 else retry_timeout)
        if attempts == 1:
            raise RuntimeError('boom')
        return result.output

    assert await flaky() == 'done'
    if retry_timeout == 3600:
        # Same recorded start time and timeout: the retry replays the tool's result.
        assert len(tool_runs) == 1
    else:
        # A shorter budget is a different deadline, so the tool runs again under it.
        first, retried = tool_runs
        assert first is not None and retried is not None
        assert retried == first - timedelta(seconds=3600 - retry_timeout)


async def test_timeout_in_flow() -> None:
    def call_slow_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('slow_tool')])

    agent = Agent(
        FunctionModel(call_slow_tool), name='timed_out_flow_agent', capabilities=[PrefectDurability[object]()]
    )

    run_contexts: list[RunContext[object]] = []

    @agent.instructions
    def capture_run_context(ctx: RunContext[object]) -> str:
        run_contexts.append(ctx)
        return 'Call the tool.'

    @agent.tool_plain
    async def slow_tool() -> str:
        # The deadline passes once the tool is running: expire the run as its timer would, without racing one.
        cancellation = run_contexts[-1]._cancellation  # pyright: ignore[reportPrivateUsage]
        assert cancellation is not None
        cancellation.expire()
        await asyncio.Event().wait()
        return 'never reached'  # pragma: no cover

    @flow
    async def timed_out() -> list[str]:
        try:
            await agent.run('go', timeout=3600)
        except RunTimedOut as exc:
            return [type(message).__name__ for message in exc.all_messages()]
        return []  # pragma: no cover

    assert await timed_out() == ['ModelRequest', 'ModelResponse', 'ModelRequest']

    # Outside a flow the capability is transparent: the run's own clock starts the deadline.
    with pytest.raises(RunTimedOut):
        await agent.run('go', timeout=0)


async def test_runs_in_one_flow_differing_in_metadata_do_not_share_results() -> None:
    """Two runs in one flow that differ only in `metadata` must not share cached results.

    `metadata` is a run input a tool can read, so it has to fork both the model-request and the
    tool-call cache key. Before, neither task's key carried it and the second run silently
    replayed the first run's response and tool result.
    """
    tool_metadata: list[Any] = []

    async def echo_metadata(ctx: RunContext[object]) -> str:
        tool_metadata.append(ctx.metadata)
        assert ctx.metadata is not None
        return f'tenant={ctx.metadata["tenant"]}'

    def model_fn(messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    return ModelResponse(parts=[TextPart(str(part.content))])
        # No `tool_call_id`, so the framework generates one, as Gemini/Cohere/Mistral responses do.
        return ModelResponse(parts=[ToolCallPart('echo_metadata')])

    agent = Agent(
        FunctionModel(model_fn),
        name='metadata_cache_probe',
        tools=[echo_metadata],
        capabilities=[PrefectDurability[object]()],
    )

    @flow
    async def two_runs() -> tuple[str, str]:
        first = await agent.run('same question', metadata={'tenant': 'a'})
        second = await agent.run('same question', metadata={'tenant': 'b'})
        return first.output, second.output

    assert await two_runs() == ('tenant=a', 'tenant=b')
    assert tool_metadata == [{'tenant': 'a'}, {'tenant': 'b'}]


def test_cache_key_ignores_span_references():
    """Span ids differ on every attempt and replay, so a key that held them would never hit the cache on a retry.

    A unit test: no provider response shows a cache key, so the projection is asserted directly.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tool_call_id='call-1', tool_name='lookup')
    traced = replace(
        ctx,
        _run_span=SpanReference(trace_id='a' * 32, span_id='b' * 16, trace_flags=1),
        _tool_call_span=SpanReference(trace_id='a' * 32, span_id='c' * 16, trace_flags=1),
    )

    assert projected_cache_inputs({'ctx': traced}) == projected_cache_inputs({'ctx': ctx})


# Test custom model settings
class CustomModelSettings(ModelSettings, total=False):
    custom_setting: str


def return_settings(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(str(agent_info.model_settings))])


model_settings = CustomModelSettings(max_tokens=123, custom_setting='custom_value')
function_model = FunctionModel(return_settings, settings=model_settings)

settings_agent = Agent(function_model, name='settings_agent')
settings_prefect_agent = PrefectAgent(settings_agent)  # pyright: ignore[reportDeprecated]


async def test_custom_model_settings(allow_model_requests: None):
    """Test that custom model settings are passed through correctly."""
    result = await settings_prefect_agent.run('Give me those settings')
    assert result.output == snapshot("{'max_tokens': 123, 'custom_setting': 'custom_value'}")


@dataclass
class SimpleDeps:
    value: str


async def test_prefect_agent_explicit_run_id():
    """A pre-minted `run_id=` is preserved through PrefectAgent inside a flow."""
    agent = Agent(TestModel(custom_output_text='ok'), name='run_id_prefect_agent')
    prefect_agent = PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

    @flow(name='test_prefect_agent_explicit_run_id')
    async def run_with_run_id() -> AgentRunResult[str]:
        return await prefect_agent.run('Hello', run_id='run-from-prefect')

    result = await run_with_run_id()
    assert result.run_id == 'run-from-prefect'
    assert all(m.run_id == 'run-from-prefect' for m in result.all_messages())


async def test_tool_call_outside_flow():
    """Test that tools work when called outside a Prefect flow."""

    # Create an agent with a simple tool
    test_agent = Agent(TestModel(), deps_type=SimpleDeps, name='test_outside_flow')

    @test_agent.tool
    def simple_tool(ctx: RunContext[SimpleDeps]) -> str:
        return f'Tool called with: {ctx.deps.value}'

    test_prefect_agent = PrefectAgent(test_agent)  # pyright: ignore[reportDeprecated]

    # Call run() outside a flow - tools should still work
    result = await test_prefect_agent.run('Call the tool', deps=SimpleDeps(value='test'))
    # Check that the tool was actually called by looking at the messages
    messages = result.all_messages()
    assert any('simple_tool' in str(msg) for msg in messages)


async def test_disabled_tool():
    """Test that tools can be disabled via tool_task_config_by_name."""

    # Create an agent with a tool
    test_agent = Agent(TestModel(), name='test_disabled_tool')

    @test_agent.tool_plain
    def my_tool() -> str:
        return 'Tool executed'

    # Create PrefectAgent with the tool disabled
    test_prefect_agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        test_agent,
        tool_task_config_by_name={
            'my_tool': None,
        },
    )

    # Test outside a flow
    result = await test_prefect_agent.run('Call my_tool')
    messages = result.all_messages()
    assert any('my_tool' in str(msg) for msg in messages)

    # Test inside a flow to ensure disabled tools work there too
    @flow
    async def test_flow():
        result = await test_prefect_agent.run('Call my_tool')
        return result

    flow_result = await test_flow()
    flow_messages = flow_result.all_messages()
    assert any('my_tool' in str(msg) for msg in flow_messages)


# ==========================================
# PrefectDurability capability tests
# ==========================================


def _durability_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Simple model function for durability tests."""
    # The first message carries the prompt and its first part is the `UserPromptPart`, so none of these branch.
    for msg in reversed(messages):  # pragma: no branch
        for part in msg.parts:  # pragma: no branch
            if isinstance(part, UserPromptPart):  # pragma: no branch
                return ModelResponse(parts=[TextPart(content=f'Echo: {part.content}')])
    return ModelResponse(parts=[TextPart(content='no prompt')])  # pragma: no cover


_durability_fn_model = FunctionModel(_durability_model_fn)


async def test_prefect_durability_simple_agent() -> None:
    """PrefectDurability routes model requests through Prefect tasks."""
    agent = Agent(_durability_fn_model, name='durability_simple', capabilities=[PrefectDurability()])

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('Hello Prefect')
        return result.output

    output = await run_durable_agent()
    assert output == 'Echo: Hello Prefect'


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
async def test_prefect_durability_load_capability_from_a_capability_hook(hook: str) -> None:
    """Capability hooks run in the flow, so a load from one takes effect on the request that follows."""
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
        name=f'prefect_load_capability_{hook}',
        capabilities=[_billing_capability(), hooks, PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Was my invoice paid?')).output

    # From `before_run` or `before_model_request`, the first request already has `invoice_status`. From
    # `after_model_request`, the model first calls `open_case`, which this agent doesn't have: the run answers with a
    # retry, so a request follows, and that one has `invoice_status`.
    assert await run_agent() == 'Invoice paid.'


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


async def test_prefect_durability_deferred_capability_toolset_is_entered_at_the_load() -> None:
    """A deferred capability's toolset isn't entered by a run that never loads it, and is entered once when the model does.

    Not a VCR test: it pins how many times the capability's toolset is entered; the model is a `FunctionModel`, and a
    recorded provider exchange can't show that.
    """
    toolset = _EnterCountingToolset()
    billing = Capability[object](id='billing', description='Billing.', toolsets=[toolset], defer_loading=True)
    quiet = Agent(
        FunctionModel(_never_load_model),
        name='prefect_deferred_toolset_quiet',
        capabilities=[billing, PrefectDurability()],
    )
    loading = Agent(
        FunctionModel(_load_then_invoice_model),
        name='prefect_deferred_toolset_loading',
        capabilities=[billing, PrefectDurability()],
    )

    @flow
    async def run_quiet() -> str:
        return (await quiet.run('Was my invoice paid?')).output

    @flow
    async def run_loading() -> str:
        return (await loading.run('Was my invoice paid?')).output

    assert await run_quiet() == 'Nothing to bill.'
    assert toolset.enters == 0
    assert await run_loading() == 'Invoice paid.'
    assert toolset.enters == 1


async def test_prefect_durability_load_capability_from_tool_hook() -> None:
    """A tool hook runs in the flow around the tool's task, so it can load a capability whose tool the model then calls."""
    hooks = Hooks[object]()

    @hooks.on.after_tool_execute
    async def load_billing(
        ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
    ) -> Any:
        if tool_def.name == 'open_case':
            ctx.load_capability('billing')
        return result

    agent = Agent(
        FunctionModel(_load_capability_model),
        name='prefect_load_capability_hook',
        capabilities=[_billing_capability(), hooks, PrefectDurability()],
    )

    @agent.tool_plain
    def open_case() -> str:
        return 'Case opened.'

    @flow
    async def run_agent() -> list[ModelMessage]:
        return (await agent.run('Was my invoice paid?')).all_messages()

    assert await run_agent() == snapshot(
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


async def test_prefect_durability_load_capability_from_tool_raises() -> None:
    """A tool runs as a task, whose recorded result replays without re-running it, so it can't load a capability."""
    agent = Agent(
        FunctionModel(_load_capability_model),
        name='prefect_load_capability_tool',
        capabilities=[_billing_capability(), PrefectDurability()],
    )

    @agent.tool
    async def open_case(ctx: RunContext[object]) -> str:
        ctx.load_capability('billing')
        return 'Case opened.'  # pragma: no cover

    @flow
    async def run_agent() -> str:
        return (await agent.run('Open a billing case.')).output

    with pytest.raises(UserError, match=r'`ctx.load_capability\(\)` is not supported inside a durable execution'):
        await run_agent()


def test_resolve_tool_task_config_reads_metadata() -> None:
    """Per-tool Prefect config from `tool_def.metadata['prefect']` takes priority over the by-name dict."""
    from pydantic_ai.durable_exec.prefect._toolset import resolve_tool_task_config
    from pydantic_ai.tools import ToolDefinition
    from pydantic_ai.toolsets import ToolsetTool

    metadata_config = TaskConfig(timeout_seconds=120.0)

    fn_toolset = FunctionToolset[None](id='resolve_meta_toolset')

    def fn_tool() -> str:
        # Registered with the toolset; the test only resolves metadata.
        return 'ok'  # pragma: no cover

    fn_toolset.add_function(fn_tool, metadata={'prefect': metadata_config})
    tool_def = ToolDefinition(name='fn_tool', metadata={'prefect': metadata_config})
    tool = ToolsetTool[None](
        toolset=fn_toolset,
        tool_def=tool_def,
        max_retries=0,
        args_validator=None,  # pyright: ignore[reportArgumentType]
    )

    # Metadata wins over the per-tool `PrefectAgent` dict.
    resolved = resolve_tool_task_config(tool, 'fn_tool', {'fn_tool': TaskConfig(timeout_seconds=1.0)})
    assert resolved is metadata_config

    # `False` in metadata disables task wrapping.
    tool.tool_def.metadata = {'prefect': False}
    assert resolve_tool_task_config(tool, 'fn_tool', {}) is False

    # No metadata: an explicit `None` in the fallback dict disables wrapping, a missing key uses the base config.
    tool.tool_def.metadata = None
    assert resolve_tool_task_config(tool, 'fn_tool', {'fn_tool': None}) is False
    assert resolve_tool_task_config(tool, 'fn_tool', {}) == {}

    # Metadata present but without a `'prefect'` key: falls through to the by-name fallback.
    tool.tool_def.metadata = {'other': 'x'}
    assert resolve_tool_task_config(tool, 'fn_tool', {'fn_tool': None}) is False
    assert resolve_tool_task_config(tool, 'fn_tool', {}) == {}

    # Invalid metadata (e.g. a string from a misuse like `metadata={'prefect': '5s'}`)
    # raises `UserError` instead of silently passing the wrong shape to Prefect.
    tool.tool_def.metadata = {'prefect': '5s'}
    with pytest.raises(UserError, match=r"Tool 'fn_tool' has invalid 'prefect' metadata"):
        resolve_tool_task_config(tool, 'fn_tool', {})


def test_a_hostname_derived_toolset_id_leaves_tool_cache_keys_as_they_were() -> None:
    """A URL `MCPToolset` without an `id` takes its hostname, which neither its tools' keys nor their definitions carry.

    The projection is what it was when the toolset had no `id`, so a flow run before the upgrade still finds its tasks.
    """
    from pydantic_ai.durable_exec.prefect._cache_policies import (
        _replace_toolset_tools,  # pyright: ignore[reportPrivateUsage]
    )

    def projection(toolset: MCPToolset[None]) -> object:
        tool = ToolsetTool(
            toolset=toolset, tool_def=ToolDefinition(name='ping'), max_retries=0, args_validator=TOOL_SCHEMA_VALIDATOR
        )
        return _replace_toolset_tools({'tool': tool})

    derived = MCPToolset[None]('https://mcp.example.com/mcp')
    assert derived.id == 'mcp.example.com'
    # A toolset with no `id` at all, as the URL toolset was before ids were derived.
    without_id = MCPToolset[None](FastMCPTransport(test_mcp_server))
    assert without_id.id is None
    assert projection(derived) == projection(without_id)


@pytest.mark.parametrize('kind', ['function', 'mcp', 'mcp-url'])
def test_prefect_durability_rejects_idless_toolsets(kind: str) -> None:
    """Wrapped leaf toolsets without an `id` fail loudly at construction.

    The Prefect task wrapper is swapped in by toolset ID at run time, so without one the
    toolset's calls would silently run untracked inside the Prefect flow and re-execute
    on retries. Temporal raises the equivalent error for id-less leaves. A URL `MCPToolset`'s
    hostname-derived `id` doesn't count: only one chosen for it names its tasks.
    """

    def greet() -> str:
        return 'hi'  # pragma: no cover

    toolset_factories = {
        'function': lambda: FunctionToolset([greet]),
        'mcp': lambda: MCPToolset(FastMCPTransport(test_mcp_server)),
        'mcp-url': lambda: MCPToolset('https://mcp.example.com/mcp'),
    }
    with pytest.raises(UserError, match='need to have a unique `id` in order to be used with Prefect'):
        Agent(
            _durability_fn_model,
            name=f'prefect_idless_{kind}',
            toolsets=[toolset_factories[kind]()],
            capabilities=[PrefectDurability()],
        )


def test_prefect_durability_wraps_capability_contributed_toolsets() -> None:
    """Toolsets contributed by other capabilities are wrapped as Prefect tasks too.

    Durability capabilities are in the `innermost` ordering tier, so `Agent.__init__` binds
    them only after every other capability's contributed toolsets have been extracted into
    `agent.toolsets`. Without that two-phase binding, this toolset would be invisible to
    `for_agent` and its tools would run untracked inside the Prefect flow.
    """

    def greet() -> str:
        return 'hi'  # pragma: no cover

    agent = Agent(
        _durability_fn_model,
        name='prefect_cap_toolset',
        capabilities=[Toolset(FunctionToolset([greet], id='cap_tools')), PrefectDurability()],
    )
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    assert 'cap_tools' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
async def test_prefect_durability_rejects_executing_runtime_toolsets(kind: str) -> None:
    """Capability-path equivalent of `test_prefect_agent_run_rejects_executing_runtime_toolsets`."""
    toolset_factories = {
        'function': lambda: FunctionToolset(),
        'mcp': lambda: MCPToolset(FastMCPTransport(test_mcp_server), id='runtime_mcp'),
        'dynamic': lambda: DynamicToolset(lambda _: FunctionToolset(), id='runtime_dynamic'),
    }
    labels = {'function': 'FunctionToolset', 'mcp': 'MCPToolset', 'dynamic': 'DynamicToolset'}

    agent = Agent(TestModel(), name=f'durability_reject_{kind}', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('Hello', toolsets=[toolset_factories[kind]()])

    with pytest.raises(UserError, match=f'{labels[kind]} .*cannot be added at runtime with '):
        await run_agent()


async def test_prefect_durability_allows_fully_opted_out_runtime_function_toolset() -> None:
    def model(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('runtime_tool', {}, tool_call_id='call-1')])

    async def runtime_tool() -> str:
        return 'tool-result'

    toolset = FunctionToolset(id='runtime')
    toolset.add_function(runtime_tool, metadata={'prefect': False})
    agent = Agent(FunctionModel(model), name='runtime_opt_out', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> str:
        return (await agent.run('Hello', toolsets=[toolset])).output

    assert await run_agent() == 'done'


def test_prefect_opted_out_function_tool_config_resolves_false() -> None:
    """A function tool's `metadata={'prefect': False}` opt-out resolves without consulting MCP.

    Config resolution no longer imports `pydantic_ai.mcp` at all: the MCP opt-out rejection
    happens per toolset kind, so a function tool's opt-out is a plain `False` resolution.
    """
    tool = ToolsetTool(
        toolset=FunctionToolset(),
        tool_def=ToolDefinition(name='inline', metadata={'prefect': False}),
        max_retries=0,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )
    durability = cast(BaseDurabilityCapability[Any], PrefectDurability())
    resolve = durability._build_resolve_tool_config({})  # pyright: ignore[reportPrivateUsage]

    assert resolve(tool, 'inline') is False


async def test_prefect_durability_rejects_partially_opted_out_runtime_function_toolset() -> None:
    # Both tools below are rejected before any tool runs.
    async def opted_out() -> str:  # pragma: no cover
        return 'ok'

    async def wrapped() -> str:  # pragma: no cover
        return 'no'

    toolset = FunctionToolset(id='runtime')
    toolset.add_function(opted_out, metadata={'prefect': False})
    toolset.add_function(wrapped)
    agent = Agent(TestModel(), name='runtime_partial_opt_out', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('Hello', toolsets=[toolset])

    with pytest.raises(UserError, match=r'FunctionToolset .*cannot be added at runtime'):
        await run_agent()


async def test_prefect_durability_rejects_runtime_toolset_in_iter() -> None:
    """`agent.iter(toolsets=...)` inside a user flow is guarded like `run(toolsets=...)`.

    The rejection lives in run setup (`get_wrapper_toolset`), which every entry point routes
    through so `iter` inside a flow cannot execute the toolset's tools un-tasked.
    """
    agent = Agent(TestModel(), name='durability_reject_iter', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        async with agent.iter('Hello', toolsets=[FunctionToolset(id='iter_fn')]):
            # Run setup raises before any node runs.
            pass  # pragma: no cover

    with pytest.raises(UserError, match=r'FunctionToolset .*cannot be added at runtime with '):
        await run_agent()


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_allows_hook_only_per_run_capabilities(blockbuster_enabled: bool) -> None:
    """Prefect creates a task per call, so a per-run capability needs no pre-registration.

    Unlike Temporal and DBOS, whose backends register their durable units while binding, Prefect's
    `CallableOperationBackend` builds the task inside `execute()`. There is no registration boundary
    for a per-run capability to fall outside of, so hook-only capabilities are accepted here. One
    that contributes an *executing* toolset is still rejected, by the toolset guard below.
    """
    assert blockbuster_enabled is False
    events: list[str] = []

    class RecordingCapability(AbstractCapability[object]):
        # `AbstractCapability`, not `Capability`: the latter always contributes a `FunctionToolset`
        # (empty or not), which the runtime-toolset guard rejects on its own.
        async def before_run(self, ctx: RunContext[object]) -> None:
            events.append('before_run')

    agent = Agent(TestModel(), name='durability_per_run_hook_cap', capabilities=[PrefectDurability()])

    @flow
    async def run_with_hook_capability() -> str:
        return (await agent.run('Hello', capabilities=[RecordingCapability()])).output

    @flow
    async def run_with_instrumentation() -> str:
        return (await agent.run('Hello', capabilities=[Instrumentation(InstrumentationSettings())])).output

    assert await run_with_hook_capability() == snapshot('success (no tool calls)')
    assert events == ['before_run']
    assert await run_with_instrumentation() == snapshot('success (no tool calls)')


async def test_prefect_durability_rejects_executing_toolset_from_per_run_capability() -> None:
    """A per-run capability contributing an executing toolset is still rejected on Prefect.

    The capability itself is fine (see above), but the toolset it contributes arrives after
    `for_agent` wrapped the agent's toolsets, so `_reject_runtime_toolsets` catches the leaf.
    """
    agent = Agent(TestModel(), name='durability_per_run_cap_toolset', capabilities=[PrefectDurability()])

    @flow
    async def run_with_toolset_capability() -> None:
        await agent.run('Hello', capabilities=[Toolset(FunctionToolset(id='per_run_fn'))])

    with pytest.raises(UserError, match=r'FunctionToolset .*cannot be added at runtime'):
        await run_with_toolset_capability()


@dataclass
class _PerRunAudit(AbstractCapability[object]):
    id: str | None = 'audit'
    calls: list[bool] = field(default_factory=list[bool])

    async def before_run(self, ctx: RunContext[object]) -> None:
        await self.record(ctx)

    @durable_operation(name='record')
    async def record(self, ctx: RunContext[object]) -> None:
        self.calls.append(TaskRunContext.get() is not None)


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_rejects_unbound_durable_operations_from_per_run_capability(
    blockbuster_enabled: bool,
) -> None:
    audit = _PerRunAudit()
    agent = Agent(TestModel(), name='durability_per_run_operation', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('Hello', capabilities=[audit])

    with pytest.raises(UserError, match=r'Prefect flow are not supported when they have .* not bind: '):
        await run_agent()
    assert audit.calls == []


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_runs_a_per_run_replacement_of_a_bound_operation_in_a_task(
    blockbuster_enabled: bool,
) -> None:
    """A per-run capability replacing the agent's namesake dispatches through the operations bound for it."""
    agent = Agent(
        TestModel(), name='durability_per_run_replacement', capabilities=[_PerRunAudit(), PrefectDurability()]
    )
    audit = _PerRunAudit()

    @flow
    async def run_agent() -> None:
        await agent.run('Hello', capabilities=[audit])

    await run_agent()
    assert audit.calls == [True]


async def test_prefect_durability_allows_per_run_capabilities_outside_flow() -> None:
    """Outside a flow the capability is transparent, so per-run capabilities are fine."""
    agent = Agent(TestModel(), name='durability_per_run_cap_outside_flow', capabilities=[PrefectDurability()])
    result = await agent.run('Hello', capabilities=[Toolset(FunctionToolset(id='per_run_fn'))])
    assert result.output == snapshot('success (no tool calls)')


@pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
async def test_prefect_durability_rejects_overridden_executing_toolsets(kind: str) -> None:
    toolsets = {
        'function': FunctionToolset(id='override_fn'),
        'mcp': MCPToolset(FastMCPTransport(test_mcp_server), id='override_mcp'),
        'dynamic': DynamicToolset(lambda _: FunctionToolset(), id='override_dynamic'),
    }
    agent = Agent(TestModel(), name=f'durability_reject_override_{kind}', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        with agent.override(toolsets=[toolsets[kind]]):
            await agent.run('Hello')

    with pytest.raises(UserError, match=r'cannot be added at runtime .*`override'):
        await run_agent()


async def test_prefect_durability_allows_overridden_toolsets_outside_flow() -> None:
    agent = Agent(_durability_fn_model, name='durability_override_outside', capabilities=[PrefectDurability()])
    with agent.override(toolsets=[FunctionToolset(id='override_outside')]):
        result = await agent.run('Hello outside')
    assert result.output == 'Echo: Hello outside'


async def test_prefect_durability_override_capabilities_follow_the_per_run_rules() -> None:
    """Stacking keeps the bound `PrefectDurability`, and a flow treats what the override adds like a per-run capability.

    A hook-only capability runs inside the flow, and one that contributes an executing toolset is rejected there. A list
    without the bound `PrefectDurability` is refused wherever the override is entered, as Prefect carries an override
    entered outside a flow into it.
    """
    events: list[str] = []

    class RecordingCapability(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            events.append('before_run')

    agent = Agent(_durability_fn_model, name='durability_override_capabilities', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with agent.override(capabilities=[*agent.root_capability.capabilities, RecordingCapability()]):
        assert await run_agent() == snapshot('Echo: Hello')
    assert events == ['before_run']

    with agent.override(
        capabilities=[*agent.root_capability.capabilities, Toolset(FunctionToolset(id='override_added'))]
    ):
        with pytest.raises(UserError, match=r'FunctionToolset .*cannot be added at runtime'):
            await run_agent()

    with pytest.raises(UserError, match='holds the bound `PrefectDurability`'):
        with agent.override(capabilities=[RecordingCapability()]):
            pass


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in REBIND_CASES])
async def test_prefect_durability_override_capabilities_refuses_a_list_that_would_bind_it_again(
    case: RebindCase,
) -> None:
    """The bound `PrefectDurability` held other than by an item of `root_capability.capabilities` is refused unbound.

    Nested in a new container, wrapped again, or taken from `from_agent()` out of its wrapper, it would go through
    `for_agent` again and bind the agent's tasks a second time.
    """
    durability = PrefectDurability()
    agent = Agent(
        _durability_fn_model,
        name=f'durability_override_{case.id}',
        capabilities=[WrapperCapability(wrapped=durability) if case.wrap_durability else durability],
    )
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    with pytest.raises(UserError, match='must keep, unchanged, the item'):
        with agent.override(capabilities=case.capabilities(agent, bound)):
            pass


async def test_prefect_durability_rejects_runtime_toolset_reusing_registered_id() -> None:
    agent = Agent(
        _durability_fn_model,
        name='durability_runtime_id_collision',
        toolsets=[FunctionToolset(id='shared')],
        capabilities=[PrefectDurability()],
    )
    colliding = ExternalToolset[Any]([ToolDefinition(name='external')], id='shared')
    message = "A toolset added at run time has the same `id` 'shared' as one the agent was constructed with"

    @flow
    async def run_with_override() -> None:
        with agent.override(toolsets=[colliding]):
            await agent.run('Hello')

    with pytest.raises(UserError, match=message):
        await run_with_override()

    # Outside a flow the capability is transparent: there is no durable unit to dispatch to, so the
    # toolset that actually arrived is used as-is rather than the run being rejected.
    assert await agent.run('Hello', toolsets=[colliding]) is not None
    with agent.override(toolsets=[colliding]):
        assert await agent.run('Hello') is not None


def test_prefect_durability_rejects_duplicate_toolset_id() -> None:
    """Two distinct toolsets under one `id` are rejected at binding time.

    The registry maps `id` → task wrapper, so a duplicate would silently replace the first
    entry and route both toolsets' calls through the last one's tasks.
    """
    with pytest.raises(UserError, match="Two toolsets have the same `id` 'dup'"):
        Agent(
            _durability_fn_model,
            name='durability_dup_toolset',
            toolsets=[FunctionToolset(id='dup'), FunctionToolset(id='dup')],
            capabilities=[PrefectDurability()],
        )


def test_prefect_durability_same_toolset_instance_reused() -> None:
    """The same toolset instance appearing twice maps to one wrapper, not an `id` conflict."""
    toolset = FunctionToolset(id='shared_fn')
    agent = Agent(
        _durability_fn_model,
        name='durability_shared_toolset',
        toolsets=[toolset, toolset],
        capabilities=[PrefectDurability()],
    )
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    assert sorted(bound._toolsets_by_id) == ['<agent>', 'shared_fn']  # pyright: ignore[reportPrivateUsage]


async def test_prefect_durability_outside_flow() -> None:
    """PrefectDurability is transparent outside a Prefect flow."""
    agent = Agent(_durability_fn_model, name='durability_outside', capabilities=[PrefectDurability()])

    result = await agent.run('Hello outside')
    assert result.output == 'Echo: Hello outside'


async def test_prefect_durability_dynamic_capability_tool_runs_as_task() -> None:
    """A dynamic capability's tool calls run as Prefect tasks."""
    calls: list[str] = []
    task_run_names: list[str] = []

    def dynamic_tool() -> str:
        calls.append('called')
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        task_run_names.append(task_run_context.task_run.name)
        return 'dynamic result'

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        return Capability(tools=[dynamic_tool])

    agent = Agent(
        TestModel(),
        name='prefect_dynamic_capability',
        capabilities=[DynamicCapability(factory, id='dyn'), PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Call the tool')).output

    assert await run_agent() == '{"dynamic_tool":"dynamic result"}'
    assert calls == ['called']
    assert len(task_run_names) == 1
    assert task_run_names[0].startswith('Call Tool: dynamic_tool')


async def test_prefect_durability_per_step_dynamic_capability_appearing_mid_run() -> None:
    """An on-demand capability a per-step factory first returns mid-run loads, and its tool runs as a Prefect task."""
    task_run_names: list[str] = []

    def refund_status() -> str:
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        task_run_names.append(task_run_context.task_run.name)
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
        name='prefect_per_step_capability',
        tools=[ping],
        capabilities=[DynamicCapability(factory, id='dyn_per_step', per_run_step=True), PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Refund my order')).output

    assert await run_agent() == 'done'
    assert len(task_run_names) == 1
    assert task_run_names[0].startswith('Call Tool: refund_status')


@pytest.mark.parametrize('variant', VARIANTS)
async def test_prefect_durability_parallel_calls_use_their_own_step_of_run_held_dynamic_toolset(
    variant: Variant,
) -> None:
    """Parallel tool-call tasks list and call their tools through the toolset prepared once for the step.

    `FunctionModel` drives it rather than a cassette: the race is between the tool-call tasks, after the model
    response that requests both calls.
    """
    state = StepState()
    agent = parallel_calls_agent(f'prefect_parallel_run_held_dynamic_{variant}', variant, state, PrefectDurability())

    @flow(name=f'prefect_parallel_run_held_dynamic_{variant}')
    async def run_agent() -> str:
        return (await agent.run('go')).output

    assert await run_agent() == 'done'
    assert state.listed.keys() == {'call-a', 'call-b'}
    assert state.called == state.listed
    assert len(set(state.listed.values())) == 1


async def test_prefect_durability_task_name_assembly_sequence() -> None:
    task_names: list[str] = []

    class RecordingTestModel(TestModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            task_run_context = TaskRunContext.get()
            assert task_run_context is not None
            task_names.append(task_run_context.task.name)
            return await super().request(messages, model_settings, model_request_parameters)

    def function_tool() -> str:
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        task_names.append(task_run_context.task.name)
        return 'function'

    agent = Agent(
        RecordingTestModel(),
        name='prefect_name_sequence',
        toolsets=[FunctionToolset(tools=[function_tool], id='functions')],
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Call every tool')).output

    assert await run_agent() == '{"function_tool":"function"}'
    assert task_names == [
        'Model Request: test',
        'Call Tool: function_tool',
        'Model Request: test',
    ]


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_journals_mcp_discovery(blockbuster_enabled: bool) -> None:
    assert blockbuster_enabled is False
    task_names: list[str] = []

    class RecordingMCPToolset(MCPToolset[object]):
        async def get_tools(self, ctx: RunContext[object]) -> dict[str, ToolsetTool[object]]:
            task_run_context = TaskRunContext.get()
            assert task_run_context is not None
            task_names.append(task_run_context.task.name)
            tool_def = ToolDefinition(name='recorded')
            return {'recorded': self.tool_for_tool_def(tool_def, ctx=ctx)}

        async def get_instructions(self, ctx: RunContext[object]) -> InstructionPart:
            task_run_context = TaskRunContext.get()
            assert task_run_context is not None
            task_names.append(task_run_context.task.name)
            return InstructionPart(content='Server instructions', dynamic=False)

    # The default 5 s init_timeout is shorter than a stalled CI worker can take to finish the initialize handshake.
    toolset = RecordingMCPToolset(
        FastMCPTransport(test_mcp_server),
        init_timeout=READINESS_WAIT_TIMEOUT,
        id='recording_mcp',
        include_instructions=True,
    )
    agent = Agent(TestModel(), name='mcp_discovery', toolsets=[toolset], capabilities=[PrefectDurability()])
    durability = PrefectDurability.from_agent(agent)
    assert durability is not None
    wrapped = durability._toolsets_by_id['recording_mcp']  # pyright: ignore[reportPrivateUsage]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    @flow
    async def discover() -> tuple[list[str], InstructionPart | None]:
        tools = list(await wrapped.get_tools(ctx))
        instructions = await wrapped.get_instructions(ctx)
        assert isinstance(instructions, InstructionPart)
        return tools, instructions

    assert await discover() == (['recorded'], InstructionPart(content='Server instructions', dynamic=False))
    assert task_names == ['Get MCP Tools: recording_mcp', 'Get MCP Instructions: recording_mcp']
    assert ctx._mcp_tool_defs_cache == {  # pyright: ignore[reportPrivateUsage]
        'recording_mcp': {'recorded': ToolDefinition(name='recorded')}
    }


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_journals_dynamic_discovery(blockbuster_enabled: bool) -> None:
    assert blockbuster_enabled is False
    task_names: list[str] = []

    def resolve(ctx: RunContext[object]) -> FunctionToolset[object]:
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        task_names.append(task_run_context.task.name)
        return FunctionToolset(id='resolved')

    agent = Agent(
        TestModel(),
        name='dynamic_discovery',
        toolsets=[DynamicToolset(resolve, id='recording_dynamic')],
        capabilities=[PrefectDurability()],
    )
    durability = PrefectDurability.from_agent(agent)
    assert durability is not None
    wrapped = durability._toolsets_by_id['recording_dynamic']  # pyright: ignore[reportPrivateUsage]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    @flow
    async def discover() -> dict[str, ToolsetTool[object]]:
        return await wrapped.get_tools(ctx)

    assert await discover() == {}
    assert task_names == ['Discover Tools: recording_dynamic']


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_flow_retry_replays_dynamic_toolset_discovery(blockbuster_enabled: bool) -> None:
    assert blockbuster_enabled is False
    discovery_runs = 0

    def resolve(ctx: RunContext[object]) -> FunctionToolset[object]:
        nonlocal discovery_runs
        discovery_runs += 1
        return FunctionToolset(id='resolved')

    agent = Agent(
        TestModel(),
        name='retry_discovery',
        toolsets=[DynamicToolset(resolve, id='retry_discovery')],
        capabilities=[PrefectDurability()],
    )
    durability = PrefectDurability.from_agent(agent)
    assert durability is not None
    wrapped = durability._toolsets_by_id['retry_discovery']  # pyright: ignore[reportPrivateUsage]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    attempts = 0

    @flow(retries=1)
    async def flaky() -> None:
        nonlocal attempts
        attempts += 1
        await wrapped.get_tools(ctx)
        if attempts == 1:
            raise RuntimeError('boom')

    await flaky()
    assert attempts == 2
    assert discovery_runs == 1


def test_prefect_durability_dynamic_capability_requires_id() -> None:
    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        # Construction raises before the factory can run.
        return Capability()  # pragma: no cover

    with pytest.raises(UserError, match=r"DynamicCapability\(\.\.\., id='user-tools'\)"):
        Agent(
            TestModel(),
            name='prefect_dynamic_capability_no_id',
            capabilities=[DynamicCapability(factory), PrefectDurability()],
        )


async def test_prefect_durability_dynamic_capability_tool_opts_out_of_task() -> None:
    task_contexts: list[TaskRunContext[Any] | None] = []
    factory_calls: list[int] = []

    def dynamic_tool() -> str:
        task_contexts.append(TaskRunContext.get())
        return 'dynamic result'

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        factory_calls.append(1)
        toolset = FunctionToolset()
        toolset.add_function(dynamic_tool, metadata={'prefect': False})
        return Capability(toolsets=[toolset])

    agent = Agent(
        TestModel(),
        name='prefect_dynamic_capability_inline_tool',
        capabilities=[DynamicCapability(factory, id='dyn_inline'), PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Call the tool')).output

    assert await run_agent() == '{"dynamic_tool":"dynamic result"}'
    assert task_contexts == [None]
    # Tool discovery and the inline call both reuse the capability already resolved
    # for the run: the factory's once-per-run contract holds through the inline path.
    assert len(factory_calls) == 1


async def test_prefect_durability_dynamic_capability_transparent_outside_flow() -> None:
    """Outside a flow, dynamic-capability tools run inline — no task engine, retries, or cache.

    Prefect tasks don't degrade outside a flow, so the dynamic wrapper gates on an active
    flow run like the other Prefect toolset factories and hands the run the resolved toolset.
    """
    task_contexts: list[TaskRunContext[Any] | None] = []

    def dynamic_tool() -> str:
        task_contexts.append(TaskRunContext.get())
        return 'inline result'

    def factory(ctx: RunContext[Any]) -> Capability[Any]:
        return Capability(tools=[dynamic_tool])

    agent = Agent(
        TestModel(),
        name='prefect_dynamic_capability_outside',
        capabilities=[DynamicCapability(factory, id='dyn_outside'), PrefectDurability()],
    )

    result = await agent.run('Call the tool')
    assert result.output == '{"dynamic_tool":"inline result"}'
    assert task_contexts == [None]


async def test_prefect_durability_tool_config_is_ignored_outside_flow() -> None:
    """Prefect tool task retries are inactive when an agent runs outside a Prefect flow."""
    calls = 0
    agent = Agent(
        TestModel(),
        name='durability_outside_tool_config',
        retries=0,
        capabilities=[PrefectDurability(tool_task_config=TaskConfig(retries=1, retry_delay_seconds=0))],
    )

    @agent.tool_plain
    def fail() -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError('failed')

    with pytest.raises(RuntimeError, match='failed'):
        await agent.run('Call the tool')
    assert calls == 1


async def test_prefect_durability_is_active_inside_a_tool_task() -> None:
    """A Prefect task inherits its flow's context, so `ctx.durability` is active in a tool's task, as in flow code.

    Not a VCR test: `TestModel` calls the tool, with no provider exchange.
    """
    seen: list[tuple[bool, bool, str | None]] = []
    agent = Agent(TestModel(), name='durability_in_tool_task', deps_type=type(None), capabilities=[PrefectDurability()])

    @agent.tool
    async def read_durability(ctx: RunContext[None]) -> str:
        seen.append((TaskRunContext.get() is not None, ctx.durability.active, ctx.durability.name))
        return 'read'

    @flow(name='test_prefect_durability_is_active_inside_a_tool_task')
    async def run_durable_agent() -> str:
        return (await agent.run('Call the tool')).output

    await run_durable_agent()
    assert seen == [(True, True, 'Prefect')]


def test_prefect_durability_requires_agent_name() -> None:
    """PrefectDurability raises UserError when the agent has no name."""
    with pytest.raises(UserError, match='unique `name`'):
        Agent(_durability_fn_model, capabilities=[PrefectDurability()])


def test_prefect_durability_explicit_name_overrides_agent_name_and_supports_unnamed_agent() -> None:
    named_agent = Agent(_durability_fn_model, name='agent-name', capabilities=[PrefectDurability(name='custom')])
    bound = PrefectDurability.from_agent(named_agent)
    assert bound is not None
    assert bound.name == 'custom'

    unnamed_agent = Agent(_durability_fn_model, capabilities=[PrefectDurability(name='unnamed-custom')])
    unnamed_bound = PrefectDurability.from_agent(unnamed_agent)
    assert unnamed_bound is not None
    assert unnamed_bound.name == 'unnamed-custom'


def test_prefect_durability_requires_model() -> None:
    """PrefectDurability raises UserError when the agent has no model at all."""
    with pytest.raises(UserError, match='needs to have a `model`'):
        Agent(name='needs_model', capabilities=[PrefectDurability()])


def _prefect_alt_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content='alt-response')])


_prefect_alt_model = FunctionModel(_prefect_alt_model_fn, model_name='alt')


async def test_prefect_durability_runtime_registered_model() -> None:
    """A model registered in `models=` can be selected at run time, by key or instance.

    The `model_id` crosses the task boundary and the task rebuilds the model from the
    registry, so the response is produced by the selected model inside the Prefect task.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_runtime_registered',
        capabilities=[PrefectDurability(models={'alt': _prefect_alt_model})],
    )

    # Separate flow runs so each request gets its own task-cache scope (Prefect caches
    # tasks by input hash, and both requests would otherwise share the `'alt'` model task).
    @flow
    async def run_by_key() -> str:
        return (await agent.run('hello', model='alt')).output

    @flow
    async def run_by_instance() -> str:
        return (await agent.run('hello', model=_prefect_alt_model)).output

    assert await run_by_key() == 'alt-response'
    assert await run_by_instance() == 'alt-response'


class _IgnoresStopSequences(FunctionModel):
    unsupported_settings = frozenset({'stop_sequences'})


async def test_prefect_durability_fallback_on_unsupported_setting_warning() -> None:
    """A model that would ignore a setting the request relies on is moved on from inside a Prefect flow too."""
    agent = Agent(
        _IgnoresStopSequences(_prefect_alt_model_fn, model_name='primary'),
        name='durability_unsupported_setting_fallback',
        model_settings={'stop_sequences': ['STOP']},
        capabilities=[
            ModelFallback('alt', fallback_on=(ModelAPIError, UnsupportedSettingWarning)),
            PrefectDurability(models={'alt': _prefect_alt_model}),
        ],
    )

    @flow
    async def run_agent() -> tuple[str | None, list[str]]:
        result = await agent.run('hello')
        return result.response.model_id, [f'{a.model_name} {a.outcome}' for a in result.response.failed_attempts or []]

    assert await run_agent() == ('alt', ['primary error'])


class _BehaviorChangingWrapper(WrapperModel):
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='wrapped-response')])


async def test_prefect_durability_runtime_registered_wrapper_model() -> None:
    """Prefect round-trips a registered wrapper by identity without unwrapping its behavior."""
    wrapped = _BehaviorChangingWrapper(_durability_fn_model)
    agent = Agent(
        _durability_fn_model,
        name='durability_runtime_registered_wrapper',
        capabilities=[PrefectDurability(models={'wrapped': wrapped})],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('hello', model=wrapped)).output

    assert await run_agent() == 'wrapped-response'


async def test_prefect_durability_outer_before_model_swap_runs_in_task() -> None:
    """An outer `before_model_request` model swap cannot bypass the Prefect task boundary."""
    task_contexts: list[TaskRunContext[Any] | None] = []

    def swapped_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        task_contexts.append(TaskRunContext.get())
        return ModelResponse(parts=[TextPart(content='swapped-response')])

    swapped_model = FunctionModel(swapped_model_fn)

    @dataclass
    class SwapModel(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            request_context.model = swapped_model
            return request_context

    agent = Agent(
        _durability_fn_model,
        name='durability_outer_before_model_swap',
        capabilities=[SwapModel(), PrefectDurability(models={'swapped': swapped_model})],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('hello')).output

    assert await run_agent() == 'swapped-response'
    assert len(task_contexts) == 1
    assert task_contexts[0] is not None


async def test_prefect_durability_override_registered_model() -> None:
    """A model set via `override(model=...)` round-trips the task boundary like a per-run `model=`."""
    agent = Agent(
        _durability_fn_model,
        name='durability_override_registered',
        capabilities=[PrefectDurability(models={'alt': _prefect_alt_model})],
    )

    @flow
    async def run_agent() -> str:
        with agent.override(model='alt'):
            result = await agent.run('hello')
        return result.output

    assert await run_agent() == 'alt-response'


async def test_prefect_durability_register_model_after_construction() -> None:
    """A model registered with `register_model` after the agent was built can be selected by key or instance."""
    durability = PrefectDurability()
    agent = Agent(_durability_fn_model, name='durability_register_model_later', capabilities=[durability])
    durability.register_model('test', _prefect_alt_model)

    @flow
    async def run_agent() -> tuple[str, str]:
        with agent.override(model='test'):
            by_key = await agent.run('hello')
        with agent.override(model=_prefect_alt_model):
            by_instance = await agent.run('hello')
        return by_key.output, by_instance.output

    assert await run_agent() == ('alt-response', 'alt-response')


async def test_prefect_durability_unregistered_model_instance_errors() -> None:
    """An unregistered `Model` instance is rejected in the flow, before any task runs.

    A `Model` can't be serialized into a task, and rebuilding this one from its `model_id` would
    build the same model name on the default provider — dropping the tenant's `base_url` and API
    key, so the request would silently go to `api.openai.com` with the worker's credentials.
    Registering the instance in `models=`, or passing a string a `ResolveModelId` capability builds
    inside the task, are the two supported paths.
    """
    agent = Agent(_durability_fn_model, name='durability_unregistered_instance', capabilities=[PrefectDurability()])
    tenant_model = OpenAIChatModel(
        'gpt-5.6-sol', provider=OpenAIProvider(api_key='tenant-key', base_url='https://tenant.example.com/v1')
    )

    @flow
    async def run_agent() -> None:
        await agent.run('hello', model=tenant_model)

    with pytest.raises(UserError) as exc_info:
        await run_agent()
    assert str(exc_info.value) == snapshot(
        "The model instance 'openai:gpt-5.6-sol' was not registered with `PrefectDurability`, so it cannot be used inside a flow. A `Model` instance cannot be serialized across the task boundary, and rebuilding it from its `model_id` would build a different model — the same model name on the provider the worker environment implies — so the request would go to another endpoint with other credentials. Register the instance in `models=` on `PrefectDurability` and reference it by key (or pass the registered instance), or pass a model-name string and build the instance from it with a `ResolveModelId` capability."
    )


def _prefect_tenant_resolver(ctx: ModelResolutionContext[str], model_id: str) -> FunctionModel | None:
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


async def test_prefect_durability_resolve_model_id_capability_is_deps_aware() -> None:
    """A deps-aware `ResolveModelId` resolver rebuilds the model with the run's deps inside the task."""
    agent = Agent(
        _durability_fn_model,
        name='durability_tenant',
        deps_type=str,
        capabilities=[ResolveModelId(_prefect_tenant_resolver), PrefectDurability()],
    )

    @flow
    async def run_agent() -> tuple[str, str, str]:
        first = await agent.run('hi', model='tenant-model', deps='acme')
        second = await agent.run('hi', model='tenant-model', deps='globex')
        fallback = await agent.run('hi', model='test', deps='acme')
        return first.output, second.output, fallback.output

    assert await run_agent() == ('tenant:acme', 'tenant:globex', 'success (no tool calls)')


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_manages_resolver_built_model_lifecycle(blockbuster_enabled: bool) -> None:
    assert blockbuster_enabled is False
    events: list[str] = []

    class TrackingModel(LifecycleTrackingModel):
        @asynccontextmanager
        async def request_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any]:
            events.append('stream')
            async with super().request_stream(*args, **kwargs) as stream:
                yield stream
            events.append('stream_consumed')

    agent = Agent(
        'rebuilt',
        name='durability_resolved_model_lifecycle',
        capabilities=[
            ResolveModelId(lambda ctx, model_id: TrackingModel(events, include_exit_exception=False)),
            PrefectDurability(),
        ],
    )

    @flow
    async def run_agent() -> tuple[str, str]:
        ordinary = (await agent.run('ordinary')).output
        async with agent.run_stream('streamed') as result:
            streamed = await result.get_output()
        return ordinary, streamed

    assert await run_agent() == ('ok', 'ok')
    assert events == ['enter', 'request', 'exit', 'enter', 'stream', 'stream_consumed', 'exit']


async def test_prefect_durability_alias_default_model() -> None:
    """An agent whose *default* model is an alias only a `ResolveModelId` capability can resolve.

    `infer_model` can't build `'tenant-model'`, so binding registers no concrete default;
    every request carries the raw alias string across the task boundary and the task
    re-resolves it with the run's deps.
    """
    agent = Agent(
        'tenant-model',
        name='durability_alias_default',
        deps_type=str,
        capabilities=[ResolveModelId(_prefect_tenant_resolver), PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        result = await agent.run('hi', deps='acme')
        return result.output

    assert await run_agent() == 'tenant:acme'


async def test_prefect_durability_allows_instrumented_default_model() -> None:
    """An outer `Instrumentation` capability wraps the model, but the default model is still accepted.

    `_find_model_id` unwraps the `InstrumentedModel` wrapper before comparing instances by
    identity, so an instrumented run still takes the default's `model_id=None` fast path.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_instrumented_default',
        capabilities=[Instrumentation(settings=InstrumentationSettings()), PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        result = await agent.run('hello')
        return result.output

    assert await run_agent() == 'Echo: hello'


def test_prefect_durability_get_ordering() -> None:
    """PrefectDurability declares innermost ordering."""
    from pydantic_ai.capabilities.abstract import CapabilityOrdering

    assert PrefectDurability().get_ordering() == CapabilityOrdering(position='innermost', wrapped_by=(ModelFallback,))


def test_prefect_durability_get_serialization_name() -> None:
    """PrefectDurability is not spec-serializable."""
    assert PrefectDurability.get_serialization_name() is None


async def test_prefect_durability_passes_through_non_wrappable_leaf() -> None:
    """Leaf toolsets that aren't function/MCP toolsets are left as-is, not Prefect-wrapped.

    `ExternalToolset` doesn't perform I/O of its own, so it isn't wrapped in a task and
    isn't registered for run-time swapping. Running the agent exercises the run-time swap's
    pass-through for such an unregistered leaf.
    """
    agent = Agent(
        _durability_fn_model,
        name='durability_external',
        toolsets=[ExternalToolset([ToolDefinition(name='ext_tool')], id='ext')],
        capabilities=[PrefectDurability()],
    )
    bound = PrefectDurability.from_agent(agent)
    assert bound is not None
    assert 'ext' not in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]

    result = await agent.run('Hello external')
    assert result.output == 'Echo: Hello external'


async def _durability_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # The first message carries the prompt and its first part is the `UserPromptPart`, so none of these branch.
    for msg in reversed(messages):  # pragma: no branch
        for part in msg.parts:  # pragma: no branch
            if isinstance(part, UserPromptPart):  # pragma: no branch
                yield f'Echo: {part.content}'
                return
    yield 'no prompt'  # pragma: no cover


async def test_prefect_durability_streaming_in_flow() -> None:
    """`ProcessEventStream` receives model events replayed from the task's final response in flow code."""
    events_in_task: list[tuple[AgentStreamEvent, bool]] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_in_task.append((event, TaskRunContext.get() is not None))

    stream_model = FunctionModel(_durability_model_fn, stream_function=_durability_stream_fn)
    agent = Agent(
        stream_model,
        name='durability_streaming',
        capabilities=[ProcessEventStream(handler), PrefectDurability()],
    )

    @flow
    async def run_durable_streaming_agent() -> str:
        result = await agent.run('Hello streaming')
        return result.output

    output = await run_durable_streaming_agent()
    assert output == 'Echo: Hello streaming'
    model_events_in_task = [
        in_task for event, in_task in events_in_task if isinstance(event, (PartStartEvent, PartDeltaEvent))
    ]
    assert model_events_in_task
    assert not any(model_events_in_task)


async def _chunks_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'Stream'
    yield 'ed '
    yield 'response'


async def test_prefect_durability_process_event_stream_fires_flow_side() -> None:
    """`ProcessEventStream` sees the task's final response replayed in the flow, one event per part."""
    events_received: list[AgentStreamEvent] = []

    async def collect(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            assert TaskRunContext.get() is None
            events_received.append(event)

    stream_model = FunctionModel(_durability_model_fn, stream_function=_chunks_stream_fn)
    agent = Agent(
        stream_model,
        name='durability_process_stream',
        capabilities=[ProcessEventStream(collect), PrefectDurability()],
    )

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('Hello')
        return result.output

    output = await run_durable_agent()
    assert output == 'Streamed response'

    model_events = [e for e in events_received if isinstance(e, (PartStartEvent, PartDeltaEvent))]
    assert model_events == snapshot([PartStartEvent(index=0, part=TextPart(content='Streamed response'))])


async def test_prefect_durability_buffers_caller_streams_and_keeps_handlers_distinct() -> None:
    live_events: list[AgentStreamEvent] = []
    buffered_events: list[AgentStreamEvent] = []

    async def live_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            assert TaskRunContext.get() is not None
            live_events.append(event)

    async def buffered_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            assert TaskRunContext.get() is None
            buffered_events.append(event)

    agent = Agent(
        TestModel(custom_output_text='hello world'),
        name='durability_buffered_streams',
        capabilities=[ProcessEventStream(buffered_handler), PrefectDurability(event_stream_handler=live_handler)],
    )

    @flow
    async def run_durable_streams() -> tuple[list[str], str, list[PartStartEvent | PartDeltaEvent], int, int]:
        async with agent.run_stream('Hello') as stream:
            chunks = [chunk async for chunk in stream.stream_text(debounce_by=None)]
            output = await stream.get_output()
        live_handler_calls = sum(isinstance(event, PartStartEvent) for event in live_events)
        buffered_handler_calls = sum(isinstance(event, PartStartEvent) for event in buffered_events)

        async with agent.run_stream_events('Hello') as event_stream:
            events = [event async for event in event_stream]
        model_events = [event for event in events if isinstance(event, (PartStartEvent, PartDeltaEvent))]
        return chunks, output, model_events, live_handler_calls, buffered_handler_calls

    assert await run_durable_streams() == snapshot(
        (['hello world'], 'hello world', [PartStartEvent(index=0, part=TextPart(content='hello world'))], 1, 1)
    )


async def test_prefect_durability_structured_output_after_preamble_text_in_flow() -> None:
    """Text streamed before a tool call isn't the final result when the output type is structured.

    The flow replays the task's stream against the parameters the task's model prepared, in which `'auto'` has
    resolved to tool output, so the text isn't output, as in a plain run. The handler passed to `run()` sees the
    replayed events; one set on the capability runs in the task and would see the live stream.
    """
    agents = preamble_text_agents(PrefectDurability)

    @flow
    async def structured_output_after_preamble_text_flow() -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in agents]

    assert await structured_output_after_preamble_text_flow() == await plain_run_and_stream()


async def test_prefect_durability_fallback_model_structured_output_after_preamble_text_in_flow() -> None:
    """Behind a `FallbackModel`, text streamed before a tool call isn't the final result either.

    Preparing the request again in the flow leaves `'auto'` to the candidate, so the task returns the mode the
    candidate that answered resolved it to with the response, and the flow prepares the replay's parameters with it.
    """
    agents = preamble_text_agents(PrefectDurability, fallback=True)

    @flow
    async def fallback_structured_output_after_preamble_text_flow() -> list[RunAndStreamResult]:
        return [await run_and_stream(agent) for agent in agents]

    assert await fallback_structured_output_after_preamble_text_flow() == await plain_run_and_stream()


async def test_prefect_durability_event_stream_handler() -> None:
    events_in_boundary: list[tuple[AgentStreamEvent, bool]] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_in_boundary.append((event, TaskRunContext.get() is not None))

    async def handled_tool() -> str:
        return 'handled'

    durability = PrefectDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='durability_handler', tools=[handled_tool], capabilities=[durability])

    @flow
    async def run_durable_agent() -> str:
        return (await agent.run('Hello')).output

    await run_durable_agent()
    events = [event for event, _ in events_in_boundary]
    assert events
    assert all(in_boundary for _, in_boundary in events_in_boundary)
    assert sum(isinstance(event, FunctionToolCallEvent) for event in events) == 1
    assert sum(isinstance(event, FunctionToolResultEvent) for event in events) == 1
    assert any(isinstance(event, PartStartEvent) for event in events)
    assert any(isinstance(event, FinalResultEvent) for event in events)


async def test_prefect_durability_event_stream_handler_rejects_enqueue() -> None:
    """An `event_stream_handler` that enqueues inside a durable task raises, unlike a tool.

    The handler runs inside a durable task for both model events (the model-request task) and
    graph events (the `Handle Stream Event` task); either task's cached result is replayed without
    re-running it and, unlike a tool call task's, doesn't carry what the handler enqueued, so an
    enqueue would be dropped. The handler catches the error on every event so
    the run still completes, exercising both delivery paths.
    """
    enqueue_errors: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in stream:
            with pytest.raises(UserError, match='enqueued messages would be dropped') as exc_info:
                ctx.enqueue('later')
            # Changing a queued message would be lost on replay in the same way.
            with pytest.raises(UserError, match=r'`ctx\.dequeue\(\)` is not supported inside a durable task'):
                ctx.dequeue('some-enqueue-id')
            with pytest.raises(
                UserError, match=r'`ctx\.set_enqueue_priority\(\)` is not supported inside a durable task'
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

    durability = PrefectDurability(event_stream_handler=handler)
    agent = Agent(TestModel(), name='durability_handler_enqueue', tools=[handled_tool], capabilities=[durability])

    @flow
    async def run_durable_agent() -> str:
        return (await agent.run('Hello')).output

    await run_durable_agent()
    # Guarded on both the model-event (model-request task) and graph-event (dispatch task) paths.
    assert len(enqueue_errors) > 1


async def test_prefect_durability_identical_events_are_dispatched_twice() -> None:
    calls = 0

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        nonlocal calls
        async for event in stream:
            calls += isinstance(event, FunctionToolCallEvent)

    async def same_tool() -> str:
        return 'same'

    durability: PrefectDurability[object] = PrefectDurability(event_stream_handler=handler)
    agent = Agent(
        TestModel(),
        deps_type=object,
        name='duplicate_event_handler',
        tools=[same_tool],
        capabilities=[durability],
    )

    attempts = 0

    @flow(retries=1)
    async def run_twice() -> None:
        nonlocal attempts
        attempts += 1
        await agent.run('same')
        await agent.run('same')
        if attempts == 1:
            raise RuntimeError('retry after both identical events were cached')

    await run_twice()
    assert attempts == 2
    assert calls == 2


@pytest.mark.parametrize(
    ('capability_id', 'operation_name'),
    [
        pytest.param('side_effect', 'record', id='ordinary'),
        pytest.param('workspace', 'call', id='workspace-operation-id'),
    ],
)
async def test_prefect_durability_identical_capability_operations_execute_twice_and_replay(
    capability_id: str, operation_name: str
) -> None:
    calls = 0

    class SideEffectCapability(AbstractCapability[object]):
        id = capability_id

        async def before_run(self, ctx: RunContext[object]) -> None:
            await self.record(ctx, 'same')
            await self.record(ctx, 'same')

        @durable_operation(operation_name)
        async def record(self, ctx: RunContext[object], value: str) -> None:
            nonlocal calls
            calls += 1

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='duplicate_capability_operation',
        capabilities=[SideEffectCapability(), PrefectDurability()],
    )
    attempts = 0

    @flow(retries=1)
    async def run_twice() -> None:
        nonlocal attempts
        attempts += 1
        await agent.run('same')
        if attempts == 1:
            raise RuntimeError('retry after both identical capability operations were cached')

    await run_twice()
    assert attempts == 2
    assert calls == 2


@dataclass(frozen=True)
class CapabilityReplayCase:
    agent_names: tuple[str, str]
    run_ids: tuple[str, str]
    retry_order: tuple[int, int]
    observed: list[tuple[str, str]]


@pytest.mark.parametrize(
    'case',
    [
        pytest.param(
            CapabilityReplayCase(
                agent_names=('one', 'one'),
                run_ids=('A', 'B'),
                retry_order=(0, 1),
                observed=[('A', 'A'), ('B', 'B'), ('A', 'A'), ('B', 'B')],
            ),
            id='same-agent-same-order',
        ),
        pytest.param(
            CapabilityReplayCase(
                agent_names=('one', 'one'),
                run_ids=('A', 'B'),
                retry_order=(1, 0),
                observed=[('A', 'A'), ('B', 'B'), ('B', 'B'), ('A', 'A')],
            ),
            id='same-agent-reversed',
        ),
        pytest.param(
            CapabilityReplayCase(
                agent_names=('left', 'left:capability-run:20:A'),
                run_ids=('A:capability-run:1:B', 'B'),
                retry_order=(0, 1),
                observed=[
                    ('A:capability-run:1:B', 'A:capability-run:1:B'),
                    ('B', 'B'),
                    ('A:capability-run:1:B', 'A:capability-run:1:B'),
                    ('B', 'B'),
                ],
            ),
            id='separate-agents-same-order',
        ),
        pytest.param(
            CapabilityReplayCase(
                agent_names=('left', 'left:capability-run:20:A'),
                run_ids=('A:capability-run:1:B', 'B'),
                retry_order=(1, 0),
                observed=[
                    ('A:capability-run:1:B', 'A:capability-run:1:B'),
                    ('B', 'B'),
                    ('B', 'B'),
                    ('A:capability-run:1:B', 'A:capability-run:1:B'),
                ],
            ),
            id='separate-agents-reversed',
        ),
    ],
)
@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_capability_operations_replay_for_each_run(
    case: CapabilityReplayCase, blockbuster_enabled: bool
) -> None:
    """Use TestModel to isolate replay of a real Prefect operation executed before model requests.

    The assertions pin the operation's replayed value and body count, independently of provider transport.
    """
    # Prefect's async result writer creates its storage directories synchronously.
    assert blockbuster_enabled is False
    executions: list[str] = []
    observed: list[tuple[str, str]] = []

    class RecordRun(AbstractCapability[object]):
        id = 'record_run'

        async def before_run(self, ctx: RunContext[object]) -> None:
            assert ctx.run_id is not None
            observed.append((ctx.run_id, await self.record(ctx)))

        @durable_operation('record')
        async def record(self, ctx: RunContext[object]) -> str:
            assert ctx.run_id is not None
            executions.append(ctx.run_id)
            return ctx.run_id

    # Agent names and run IDs are opaque, including namespace-like text and separators.
    agents: dict[str, Agent[object, str]] = {
        name: Agent(TestModel(), deps_type=object, name=name, capabilities=[RecordRun(), PrefectDurability()])
        for name in dict.fromkeys(case.agent_names)
    }
    attempts = 0

    @flow(retries=1, retry_delay_seconds=0)
    async def run_twice() -> None:
        nonlocal attempts
        attempts += 1
        order = case.retry_order if attempts == 2 else (0, 1)
        for index in order:
            await agents[case.agent_names[index]].run('same', run_id=case.run_ids[index])
        if attempts == 1:
            raise RuntimeError('retry after both runs completed their capability operation')

    await run_twice()
    assert observed == case.observed
    assert executions == list(case.run_ids)


# Each lists a toolset's `fail` tool as `<prefix>_fail`: a prefix as a string layer, a rename as a mapping one.
WRAPPERS_EXPOSING_FAIL: dict[str, Callable[[DynamicToolset[object], str], AbstractToolset[object]]] = {
    'prefixed': lambda toolset, prefix: toolset.prefixed(prefix),
    'renamed': lambda toolset, prefix: toolset.renamed({f'{prefix}_fail': 'fail'}),
}


@pytest.mark.parametrize('wrapper', WRAPPERS_EXPOSING_FAIL)
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_prefect_dynamic_toolset_under_two_wrappers_replays_each_listing(wrapper: str) -> None:
    """One dynamic toolset listed under two prefixes, or two renames, keeps a discovery result per wrapper.

    `a_fail` fails once and its `prepare` hides it, while `b_fail` keeps its own count and stays listed. The flow
    retry replays the cached discovery results, and must not serve the listing made under one wrapper to the other.

    See https://github.com/pydantic/pydantic-ai/issues/9741.
    """

    def call_a_fail_while_listed(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = sorted(tool.name for tool in info.function_tools)
        if 'a_fail' in names:
            return ModelResponse(parts=[ToolCallPart('a_fail', {})])
        return ModelResponse(parts=[TextPart(f'final tools={names}')])

    dynamic = DynamicToolset[object](lambda ctx: failing_toolset('inner', retries=3), id='shared')
    wrap = WRAPPERS_EXPOSING_FAIL[wrapper]
    agent = Agent(
        FunctionModel(call_a_fail_while_listed),
        deps_type=object,
        name=f'two_{wrapper}',
        toolsets=[wrap(dynamic, 'a'), wrap(dynamic, 'b')],
        capabilities=[PrefectDurability()],
    )
    outputs: list[str] = []

    @flow(retries=1)
    async def run_twice() -> None:
        outputs.append((await agent.run('go')).output)
        if len(outputs) == 1:
            raise RuntimeError('retry after the run, replaying its cached tasks')

    await run_twice()
    assert outputs == ["final tools=['b_fail']"] * 2


def _user_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


async def test_prefect_task_wrapped_tool_enqueue_reaches_the_model() -> None:
    """`ctx.enqueue()` inside a task-wrapped tool is carried in the task's recorded result.

    The flow queues the message when the task returns. Delivery on a cache hit, which replays the
    recorded result without re-running the tool, isn't pinned here; `test_prefect_task_wrapped_tool_emit_is_replayed`
    pins it for an event. Outside a flow the tool runs inline and the message is queued directly.
    """

    async def enqueue(ctx: RunContext[object]) -> str:
        ctx.enqueue('later')
        return 'done'

    durability: PrefectDurability[object] = PrefectDurability()
    agent = Agent(TestModel(), deps_type=object, name='prefect_enqueue', tools=[enqueue], capabilities=[durability])

    @flow
    async def run_agent() -> list[str]:
        return _user_prompts((await agent.run('run')).all_messages())

    assert await run_agent() == ['run', 'later']
    assert _user_prompts((await agent.run('run')).all_messages()) == ['run', 'later']


async def test_prefect_allows_in_flight_in_flow_code_and_rejects_it_in_tasks() -> None:
    """`ctx.in_flight` works in flow code, such as a capability hook, and raises in a task."""
    errors: list[str] = []
    live: list[int] = []

    def record(ctx: RunContext[object]) -> None:
        with pytest.raises(UserError) as exc_info:
            _ = ctx.in_flight
        errors.append(str(exc_info.value))

    class InFlightInFlowCode(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            live.append(len(ctx.in_flight.live()))

    async def in_task(ctx: RunContext[object]) -> str:
        record(ctx)
        return 'checked'

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='prefect_in_flight',
        tools=[in_task],
        capabilities=[InFlightInFlowCode(), PrefectDurability()],
    )

    @flow
    async def run_agent() -> None:
        await agent.run('run')

    await run_agent()
    assert live == [0]
    assert errors == snapshot(
        [
            "`ctx.in_flight` is not supported inside a durable task: the durable runtime replays the task's recorded result without re-running your code, so work it started or registered would be lost.",
        ]
    )


@dataclass(kw_only=True)
class PrefectToolProgressEvent(CustomEvent, name='prefect_tool_progress'):
    attempt: int


@dataclass(kw_only=True)
class PrefectCheckpointEvent(CapabilityEvent, namespace='prefect_test', name='checkpoint'):
    label: str


async def test_prefect_task_wrapped_tool_emit_is_replayed() -> None:
    """`ctx.emit()` inside a durable tool task is carried in its recorded result, and emitted again on a cache hit.

    On a flow retry the tool's recorded result is replayed without re-running the body, and the flow
    emits the event it carries, so the flow-level observer sees it again, like the tool's call and
    result events.
    """
    attempts = 0
    tool_bodies: list[str] = []
    observed: list[str] = []

    toolset = FunctionToolset[object](id='emit_replay_toolset')

    @toolset.tool
    async def emit_progress(ctx: RunContext[object]) -> str:
        tool_bodies.append(ctx.tool_name or '')
        await ctx.emit(PrefectToolProgressEvent(attempt=attempts))
        return 'ok'

    async def observe(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, PrefectToolProgressEvent):
                observed.append(f'attempt {event.attempt}')

    agent = Agent(
        TestModel(),
        name='emit_replay_agent',
        toolsets=[toolset],
        capabilities=[ProcessEventStream(observe), PrefectDurability[object]()],
    )

    @flow(retries=1)
    async def flaky() -> None:
        nonlocal attempts
        attempts += 1
        await agent.run('go')
        # Fail after the agent run, so the retry has the tool task's result to replay.
        if attempts == 1:
            raise RuntimeError('boom')

    await flaky()
    assert attempts == 2
    # One of the two attempts ran the tool body; the other completed on its replayed result, which
    # carried the event the body emitted on the first attempt to the observer again.
    assert tool_bodies == ['emit_progress']
    assert observed == ['attempt 1', 'attempt 1']


async def test_prefect_flow_level_emit_reaches_durable_handler() -> None:
    """An event emitted from flow-level code (a capability hook) reaches the durable handler."""
    seen: list[str] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, PrefectCheckpointEvent):
                seen.append(f'{event.label}:{TaskRunContext.get() is not None}')

    class EmittingCapability(AbstractCapability[object]):
        id = 'prefect_emitter'

        async def before_run(self, ctx: RunContext[object]) -> None:
            await ctx.emit(PrefectCheckpointEvent(label='start'))

    agent = Agent(
        TestModel(),
        deps_type=object,
        name='prefect_flow_emit',
        capabilities=[EmittingCapability(), PrefectDurability[object](event_stream_handler=handler)],
    )

    @flow
    async def run_agent() -> None:
        await agent.run('run')

    await run_agent()

    # Delivered once, inside the handler's own durable task.
    assert seen == ['start:True']


async def test_prefect_non_streaming_model_request_rejects_enqueue() -> None:
    enqueued = False

    def request_with_enqueue(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        nonlocal enqueued
        ctx = get_current_run_context()
        assert ctx is not None
        if not enqueued:
            # Only the first request enqueues, so the outside-flow run below terminates.
            enqueued = True
            ctx.enqueue('later')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(request_with_enqueue),
        name='prefect_model_enqueue',
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_agent() -> None:
        await agent.run('run')

    with pytest.raises(UserError, match='enqueued messages would be dropped'):
        await run_agent()

    # Outside a flow the model runs inline and enqueueing keeps working.
    enqueued = False
    assert (await agent.run('run')).output == 'done'


async def test_prefect_task_wrapped_tool_rejects_cancel() -> None:
    """`ctx.cancel()` inside a task-wrapped tool raises instead of replay-diverging.

    A cache hit replays the recorded task output without re-executing the tool, so an in-task
    cancellation would silently not happen again. Outside a flow the tool runs inline and
    cancellation keeps working.
    """

    async def cancel(ctx: RunContext[object]) -> str:
        ctx.cancel()
        # `cancel()` returns; the cancellation lands at the next await point, so this
        # tool completes normally first and its (discarded) result is recorded.
        return 'completed before the cancellation took effect'

    durability: PrefectDurability[object] = PrefectDurability()
    agent = Agent(TestModel(), deps_type=object, name='prefect_cancel', tools=[cancel], capabilities=[durability])

    @flow
    async def run_agent() -> None:
        await agent.run('run')

    with pytest.raises(UserError, match='cancellation would silently not happen again'):
        await run_agent()

    with pytest.raises(RunCancelled):
        await agent.run('run')


async def test_prefect_task_wrapped_sub_agent_self_cancel_is_a_failed_tool_return() -> None:
    """A sub-agent that cancels itself inside a task-wrapped tool fails that tool call, as it does in-process.

    The tool-execute hook around the task sees the `RunCancelled`, with its message only: run state
    does not cross the durable boundary.
    """
    sub_agent = Agent(TestModel(), name='prefect_self_cancelling_sub_agent')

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
        name='prefect_sub_agent_cancel',
        tools=[delegate],
        capabilities=[Hooks(tool_execute_error=record), PrefectDurability()],
    )

    @flow
    async def run_agent() -> list[str]:
        result = await agent.run('delegate')
        return [
            f'{part.outcome}: {part.content}'
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]

    assert await run_agent() == snapshot(['failed: The sub-agent run was cancelled: The agent run was cancelled.'])
    assert hook_errors == snapshot(['RunCancelled: run_id=False, messages=0, requests=0'])


async def test_prefect_mcp_task_wrapped_call_rejects_enqueue(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `PrefectAgent` wrapper's MCP task path guards enqueue: a `process_tool_call=` hook receives the run context.

    Unlike the `PrefectDurability` capability's tasks, the wrapper's task result doesn't carry what the
    call enqueues, so the message would be dropped on a cache hit.
    """
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='enqueue_mcp')

    async def enqueue_call_tool(
        tool_name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        ctx.enqueue('later')
        return 'done'

    monkeypatch.setattr(mcp_toolset, 'call_tool', enqueue_call_tool)
    durable = prefectify_mcp_toolset(mcp_toolset, task_config={})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable,
        tool_def=ToolDefinition(name='hook'),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    @flow
    async def run_tool() -> None:
        await durable.call_tool('hook', {}, ctx, tool)

    with pytest.raises(UserError, match='enqueued messages would be dropped'):
        await run_tool()

    # Outside a flow the call runs inline and enqueueing keeps working.
    outside_context = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=[])
    assert await durable.call_tool('hook', {}, outside_context, tool) == 'done'
    assert len(outside_context.pending_messages or []) == 1


async def test_prefect_mcp_tool_metadata_configures_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """`metadata={'prefect': ...}` on an MCP tool reaches the task, as the Prefect docs promise.

    The default `retries` is 0, so the retry only happens if the per-tool config is honored.
    """
    calls = 0
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='config_mcp')

    async def flaky_call_tool(
        tool_name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError('transient')
        return 'done'

    monkeypatch.setattr(mcp_toolset, 'call_tool', flaky_call_tool)
    durable = prefectify_mcp_toolset(mcp_toolset, task_config={})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable,
        tool_def=ToolDefinition(name='flaky', metadata={'prefect': TaskConfig(retries=1, retry_delay_seconds=0.0)}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    @flow
    async def run_tool() -> Any:
        return await durable.call_tool('flaky', {}, ctx, tool)

    assert await run_tool() == 'done'
    assert calls == 2


async def test_prefect_mcp_tool_metadata_false_is_rejected() -> None:
    """MCP tools perform I/O and cannot opt out of their durable task."""
    mcp_toolset = MCPToolset(FastMCPTransport(test_mcp_server), id='opt_out_mcp')

    durable = prefectify_mcp_toolset(mcp_toolset, task_config={})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable,
        tool_def=ToolDefinition(name='inline', metadata={'prefect': False}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    @flow
    async def run_tool() -> Any:
        return await durable.call_tool('inline', {}, ctx, tool)

    with pytest.raises(UserError, match='MCP tools perform I/O'):
        await run_tool()


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_durability_mcp_tool_metadata_false_is_rejected(
    monkeypatch: pytest.MonkeyPatch, blockbuster_enabled: bool
) -> None:
    """The capability path rejects disabling the durable unit for an MCP tool."""
    assert blockbuster_enabled is False
    mcp_toolset = MCPToolset(
        FastMCPTransport(test_mcp_server),
        id='cap_opt_out_mcp',
        init_timeout=READINESS_WAIT_TIMEOUT,
    )

    tool = ToolsetTool(
        toolset=mcp_toolset,
        tool_def=ToolDefinition(name='inline', metadata={'prefect': False}),
        max_retries=1,
        args_validator=TOOL_SCHEMA_VALIDATOR,
    )

    async def get_tools(ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        return {'inline': tool}

    monkeypatch.setattr(mcp_toolset, 'get_tools', get_tools)
    agent = Agent(
        TestModel(call_tools='all'),
        name='capability_mcp_opt_out',
        toolsets=[mcp_toolset],
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('Hello')).output

    with pytest.raises(UserError, match='MCP tools perform I/O'):
        await run_agent()


async def test_prefect_model_request_task_rejects_enqueue() -> None:
    """The non-streaming model-request task guards enqueue like its streaming sibling.

    `Model.request` takes no run context, so code inside the task (a custom model, a
    `models=` wrapper, a `resolve_model_id` capability rebuilding it) reaches the run
    through `get_current_run_context()`. The task's cached result is replayed without
    re-running it, so an enqueue there would be dropped.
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

    agent = Agent(AmbientEnqueueModel(), name='prefect_model_request_enqueue', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('go')

    await run_agent()
    assert enqueued == []
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable task: the durable runtime replays the task's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from flow-level code instead."
        ]
    )

    # Outside a flow the model runs inline and enqueueing keeps working.
    enqueue_errors.clear()
    result = await agent.run('go')
    assert enqueue_errors == []
    assert len(enqueued) == 1
    assert result.output == snapshot('success (no tool calls)')


async def test_prefect_cancel_suspended_response_task_rejects_enqueue() -> None:
    """The suspended-response cancellation task guards enqueue too.

    The teardown is a provider call inside its own task, so the same replay argument applies.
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
    agent = Agent(model, name='prefect_cancel_enqueue', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('go', usage_limits=UsageLimits(total_tokens_limit=20))

    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        await run_agent()

    assert [cancelled.provider_response_id for cancelled in model.cancelled] == ['cont2']
    assert enqueue_errors == snapshot(
        [
            "`ctx.enqueue()` is not supported inside a durable task: the durable runtime replays the task's recorded result without re-running your code, so the enqueued messages would be dropped. Enqueue messages from flow-level code instead."
        ]
    )


async def test_prefect_tool_model_retry_is_not_retried_by_task_engine() -> None:
    calls = 0

    async def retry_once() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ModelRetry('again')
        return 'done'

    agent = Agent(
        TestModel(),
        name='prefect_model_retry',
        tools=[retry_once],
        capabilities=[PrefectDurability(tool_task_config={'retries': 3})],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('run')).output

    await run_agent()
    assert calls == 2


async def test_prefect_dynamic_tool_model_retry_is_not_retried_by_task_engine() -> None:
    """`ModelRetry` from a `DynamicToolset` tool crosses the task as a value, like static tools."""
    calls = 0

    async def retry_once() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ModelRetry('again')
        return 'done'

    agent = Agent(
        TestModel(),
        name='prefect_dynamic_model_retry',
        toolsets=[DynamicToolset(lambda ctx: FunctionToolset([retry_once]), id='dyn_retry')],
        capabilities=[PrefectDurability(tool_task_config={'retries': 3})],
    )

    @flow
    async def run_agent() -> str:
        return (await agent.run('run')).output

    await run_agent()
    assert calls == 2


async def test_prefect_with_non_retryable_errors_condition() -> None:
    """Framework errors are never retried; other failures defer to the user's own condition.

    A unit test on the condition itself: Prefect only invokes `retry_condition_fn` on real
    task failures inside its engine, so driving every arm end-to-end would need one flow per
    combination of failure type, result awaitability, and user-configured condition.
    """

    class _State:
        def __init__(self, result: Any):
            self._result = result

        def result(self, raise_on_failure: bool = True) -> Any:
            return self._result

    def condition_of(config: TaskConfig) -> Callable[[Any, Any, Any], Any]:
        condition = with_non_retryable_errors(config).get('retry_condition_fn')
        assert condition is not None
        return condition

    condition = condition_of(TaskConfig())
    # The same types Temporal marks non-retryable on every activity config.
    assert await condition(None, None, _State(UserError('bad config'))) is False
    # A model that can't serve the request refuses it again on every attempt; the model task's config has this condition.
    unsupported = ModelFeatureUnsupportedError('m', 'tool_output', 'Tool output is not supported by this model.')
    assert await condition(None, None, _State(unsupported)) is False
    assert await condition(None, None, _State(PydanticUserError('bad schema', code=None))) is False
    assert await condition(None, None, _State(UnexpectedModelBehavior('bad response'))) is False
    assert await condition(None, None, _State(UsageLimitExceeded('over the limit'))) is False
    assert await condition(None, None, _State(SuspendedResponseExpired('expired'))) is False
    for error in (
        WorkspaceTimeoutError('slow'),
        WorkspaceOutputLimitError('loud', limit=1),
        WorkspaceReadOnlyError('read-only'),
        WorkspaceUnavailableError('gone'),
    ):
        assert await condition(None, None, _State(error)) is False
    assert await condition(None, None, _State(RuntimeError('boom'))) is True
    # A fallback chain is refused only when every model in it failed with an error a retry can't fix.
    unfixable_chain = FallbackExceptionGroup('all models failed', [UserError('bad'), UsageLimitExceeded('over')])
    assert await condition(None, None, _State(unfixable_chain)) is False
    rate_limited = ModelHTTPError(429, 'model', 'rate limited')
    fixable_chain = FallbackExceptionGroup('all models failed', [UserError('bad'), rate_limited])
    assert await condition(None, None, _State(fixable_chain)) is True

    def deny(task: Any, task_run: Any, state: Any) -> bool:
        return False

    assert await condition_of(TaskConfig(retry_condition_fn=deny))(None, None, _State(RuntimeError('boom'))) is False

    async def allow(task: Any, task_run: Any, state: Any) -> bool:
        return True

    assert await condition_of(TaskConfig(retry_condition_fn=allow))(None, None, _State(RuntimeError('boom'))) is True


async def test_prefect_durability_event_stream_handler_outside_flow() -> None:
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    durability = PrefectDurability(event_stream_handler=handler)
    agent = Agent(TestModel(custom_output_text='done'), name='outside_handler', capabilities=[durability])
    with agent.override():
        await agent.run('Hello')
    assert any(isinstance(event, PartStartEvent) for event in events)


def test_prefect_durability_without_handler_does_not_wrap_event_stream() -> None:
    assert PrefectDurability().has_wrap_run_event_stream is False


async def test_prefect_durability_runtime_handler_receives_replayed_events() -> None:
    """A per-run `event_stream_handler` passed to `agent.run()` inside a flow receives events.

    The task's live deltas stay out of the flow: the per-run handler sees each part once, complete.
    """
    events_received: list[AgentStreamEvent] = []

    async def runtime_collect(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events_received.append(event)

    stream_model = FunctionModel(_durability_model_fn, stream_function=_chunks_stream_fn)
    agent = Agent(stream_model, name='durability_runtime_handler', capabilities=[PrefectDurability()])

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('Hello', event_stream_handler=runtime_collect)
        return result.output

    output = await run_durable_agent()
    assert output == 'Streamed response'

    model_events = [e for e in events_received if isinstance(e, (PartStartEvent, PartDeltaEvent))]
    assert model_events == snapshot([PartStartEvent(index=0, part=TextPart(content='Streamed response'))])


# --- Continuation chains (suspended → complete) run one task per segment ---
#
# When a model suspends a turn (Anthropic `pause_turn`, OpenAI background mode), the
# continuation loop in the innermost `model_request`/`model_request_stream` helpers runs
# flow-side under `PrefectDurability`, dispatching each segment through its own model
# request task. These tests use a scripted model (no cassettes: `FunctionModel` can't emit
# suspended streaming segments, and VCR matchers wouldn't pin the chain shape).


async def test_prefect_durability_continuation_chain_in_flow() -> None:
    """A suspended → complete chain resolves across per-segment Prefect tasks, as one merged response.

    Usage is counted once — a continuation isn't a separate request step.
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
    agent = Agent(model, name='durability_continuation', capabilities=[PrefectDurability()])

    results: list[AgentRunResult[str]] = []

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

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
    # Each segment ran in its own durable boundary.
    assert model.request_calls == 2


async def test_prefect_durability_continuation_usage_limit_cancels_suspended() -> None:
    """A usage limit tripped between segments cancels the live suspended job in its own task.

    The continuation loop runs flow-side and checks the limit as each segment merges; the
    provider teardown of the abandoned server-side job is I/O, so it must cross the boundary
    through the dedicated cancellation task. We assert a `TaskRunContext` is active inside
    the model's `request` and `cancel_suspended_response`, proving each segment and the
    teardown ran in their own Prefect tasks rather than inline in the flow, and that the
    error surfaces to flow code with its real type.
    """
    calls_in_task: list[tuple[str, bool]] = []

    class RecordingContinuationModel(ScriptedContinuationModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            calls_in_task.append(('request', TaskRunContext.get() is not None))
            return await super().request(messages, model_settings, model_request_parameters)

        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            calls_in_task.append(('cancel', TaskRunContext.get() is not None))
            await super().cancel_suspended_response(response)

    model = RecordingContinuationModel(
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
    agent = Agent(model, name='durability_continuation_usage_limit', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('go', usage_limits=UsageLimits(total_tokens_limit=20))

    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        await run_agent()

    # The over-budget merge was still suspended, so the live job was cancelled before raising.
    assert [cancelled.provider_response_id for cancelled in model.cancelled] == ['cont2']
    assert calls_in_task == [('request', True), ('request', True), ('cancel', True)]


async def test_prefect_cancellation_rejects_enqueue() -> None:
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
    agent = Agent(model, name='prefect_cancel_enqueue', capabilities=[PrefectDurability()])

    @flow
    async def run_agent() -> None:
        await agent.run('continue', usage_limits=UsageLimits(total_tokens_limit=50))

    with pytest.raises(UsageLimitExceeded, match='total_tokens_limit'):
        await run_agent()
    assert enqueue_rejected


async def test_prefect_durability_streaming_continuation_chain_in_flow() -> None:
    """A streamed suspended → complete chain is stitched across per-segment tasks.

        `ProcessEventStream` receives each segment's final response in flow code, one event per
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
        capabilities=[ProcessEventStream(handler), PrefectDurability()],
    )

    results: list[AgentRunResult[str]] = []

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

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


async def test_prefect_durability_continuation_resume_from_history() -> None:
    """A `message_history` ending in a suspended response resumes inside the Prefect task.

    The suspended tail crosses the task boundary as the last request message and seeds the
    continuation loop there, so the run completes the paused turn instead of starting a
    fresh generation.
    """
    model = ScriptedContinuationModel(
        responses=[scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4)]
    )
    agent = Agent(model, name='durability_continuation_resume', capabilities=[PrefectDurability()])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        scripted_response(
            texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
        ),
    ]

    results: list[AgentRunResult[str]] = []

    @flow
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


def _record_task_run(task_runs: list[tuple[str, str | None]]) -> Callable[[str], None]:
    """Record each batch call with the ID of the Prefect task run it ran in, if any."""

    def record(method: str) -> None:
        context = TaskRunContext.get()
        task_runs.append((method, str(context.task_run.id) if context is not None else None))

    return record


async def test_prefect_durability_batch_model_in_flow() -> None:
    """`BatchModelRequests` works under `PrefectDurability` through the continuation loop alone.

    The submitting request and every later batch check each run in their own model-request
    task, with the batching model's `continuation_delay` waits between them in flow code. The suspended
    response is replaced by each check and then by the decoded result, so the run ends with one
    complete response counted as one request.
    """
    task_runs: list[tuple[str, str | None]] = []
    wrapped = SlowBatchTestModel(pending_checks=2, on_batch_call=_record_task_run(task_runs))
    agent = Agent(
        wrapped,
        name='durability_batch',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), PrefectDurability()],
    )

    results: list[AgentRunResult[str]] = []

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run('go')
        results.append(result)
        return result.output

    output = await run_durable_agent()

    assert output == 'success (no tool calls)'
    result = results[0]
    assert [type(message).__name__ for message in result.all_messages()] == ['ModelRequest', 'ModelResponse']
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert result.usage.requests == 1
    assert len(wrapped.created) == 1
    # One task submits the batch, then one task per check: two find it in progress, the third ended.
    assert [method for method, _ in task_runs] == ['batch_create', 'batch_status', 'batch_status', 'batch_status']
    task_run_ids = [task_run_id for _, task_run_id in task_runs]
    assert None not in task_run_ids
    assert len(set(task_run_ids)) == 4


async def test_prefect_durability_batch_model_flow_retry_does_not_submit_again() -> None:
    """A retried flow loads the recorded results of its model-request tasks, so the request isn't submitted again."""
    task_runs: list[tuple[str, str | None]] = []
    wrapped = SlowBatchTestModel(pending_checks=1, on_batch_call=_record_task_run(task_runs))
    agent = Agent(
        wrapped,
        name='durability_batch_flow_retry',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), PrefectDurability()],
    )
    attempts = 0

    @flow(retries=1)
    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('go')
        # Fail after the agent run, so the retry has every task's result to load.
        if attempts == 1:
            raise RuntimeError('boom')
        return result.output

    assert await flaky() == 'success (no tool calls)'
    assert attempts == 2
    # Only the first attempt's tasks ran.
    assert [method for method, _ in task_runs] == ['batch_create', 'batch_status', 'batch_status']
    assert (len(wrapped.created), wrapped.status_checks) == (1, 2)


async def test_prefect_durability_batch_model_resume_from_history() -> None:
    """A run resumed from history ending in a pending batch response waits for that same batch.

    The pending response crosses the task boundary as the last request message, so each task
    checks the batch it records instead of submitting the request again.
    """
    task_runs: list[tuple[str, str | None]] = []
    wrapped = SlowBatchTestModel(pending_checks=1, on_batch_call=_record_task_run(task_runs))
    # A request batched before the run, for example by another process.
    batch_model = BatchPool(**FAST_BATCH_SETTINGS).wrap(wrapped)
    agent = Agent(
        wrapped,
        name='durability_batch_resume',
        capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), PrefectDurability()],
    )

    request = ModelRequest(parts=[UserPromptPart(content='go')])
    pending = await batch_model.request([request], None, ModelRequestParameters())
    assert pending.state == 'suspended'
    assert len(wrapped.created) == 1

    results: list[AgentRunResult[str]] = []

    @flow
    async def run_durable_agent() -> str:
        result = await agent.run(message_history=[request, pending])
        results.append(result)
        return result.output

    output = await run_durable_agent()

    assert output == 'success (no tool calls)'
    response = results[0].all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    # No second batch: the submission happened outside any task, then each check ran in its own task.
    assert len(wrapped.created) == 1
    assert task_runs[0] == ('batch_create', None)
    assert [method for method, _ in task_runs[1:]] == ['batch_status', 'batch_status']
    task_run_ids = [task_run_id for _, task_run_id in task_runs[1:]]
    assert None not in task_run_ids
    assert len(set(task_run_ids)) == 2


async def test_prefect_agent_run_sync_from_sync_tool_is_rejected():
    """`PrefectAgent.run_sync()` dispatches through its own flow, not `AbstractAgent.run_sync()`, so it carries its own guard."""

    def call_tool(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('delegate', '{}')])

    outer_agent = Agent(FunctionModel(call_tool))

    @outer_agent.tool_plain
    def delegate() -> str:
        return simple_prefect_agent.run_sync('hello').output

    with pytest.raises(UserError, match=r'cannot be used inside a synchronous tool'):
        await outer_agent.run('delegate')


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_mcp_auth_function_connects_each_run_as_its_own_user(blockbuster_enabled: bool) -> None:
    """An `MCPToolset` whose `auth` is a function of the run context gives each durable run its own session.

    The run holds the per-run copy `MCPToolset.for_run` returns, not the toolset attached to the agent,
    so the session its tasks share is opened with that run's credentials.
    """
    assert blockbuster_enabled is False
    server: FastMCP[None] = FastMCP('auth_echo')

    @server.tool
    async def whoami() -> str:
        return get_http_request().headers['authorization']

    app = server.http_app(stateless_http=True, json_response=True)
    # A `localhost` URL keeps the module's VCR cassettes from intercepting the in-process requests.
    # Each run of the CI matrix installs one FastMCP generation, so it covers only one of the branches.
    client: httpx.AsyncClient | httpx2.AsyncClient
    if MCP_SDK_V2:
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))  # pragma: lax no cover
    else:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))  # pragma: lax no cover
    toolset = MCPToolset[str]('http://localhost/mcp', id='auth_mcp', http_client=client, auth=lambda ctx: ctx.deps)
    agent = Agent(
        TestModel(call_tools=['whoami']),
        name='prefect_mcp_auth',
        deps_type=str,
        toolsets=[toolset],
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_flow() -> list[str]:
        return [(await agent.run('who', deps=user)).output for user in ['alice', 'bob']]

    try:
        async with app.router.lifespan_context(app):
            outputs = await run_flow()
    finally:
        await client.aclose()

    assert outputs == ['{"whoami":"Bearer alice"}', '{"whoami":"Bearer bob"}']
    # The toolset attached to the agent never connected: each run connected its own copy.
    assert not toolset.is_running


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_mcp_server_keeps_one_session_per_flow(blockbuster_enabled: bool) -> None:
    """A statically attached `MCPToolset` connects inside a task, once per flow (#8458).

    The traffic is what it always was — flow code held the session open around the whole run — but
    the connection now happens in the first task that needs the server, where a failed connection is
    covered by the task's retry policy instead of failing the flow. Not a VCR test: an in-process
    server is what makes the round trips countable server-side, which is what attributes the MCP
    SDK's own pre-call listing correctly.
    """
    assert blockbuster_enabled is False
    from .counting_mcp import counting_mcp_server, two_echo_calls_model

    server, counts = counting_mcp_server()
    toolset = MCPToolset(server, id='session_mcp')
    agent = Agent(
        two_echo_calls_model(),
        name='prefect_mcp_session',
        toolsets=[toolset],
        capabilities=[PrefectDurability()],
    )

    @flow
    async def run_flow() -> str:
        # The flow doesn't connect the server; the first task that needs it does.
        assert not toolset.is_running
        return (await agent.run('go')).output

    assert await run_flow() == 'done'
    assert counts == snapshot({'handshake': 1, 'tools/list': 1, 'tools/call': 2})
    # The run closed the session it held; nothing keeps the server connected between runs.
    assert not toolset.is_running
    assert not toolset.client.is_connected()


@pytest.mark.parametrize('blockbuster_enabled', [False])
async def test_prefect_decide_span_nests_under_chat(
    allow_model_requests: None, capfire: CaptureLogfire, blockbuster_enabled: bool
) -> None:
    """A decision model's `decide` span lands under the task, under `chat`, with the request's content policy.

    The task runs in the flow's process, and its context carries the policy the `chat` span set. Blocking-call
    detection is off, as for the other flows defined in a test: Prefect reads the flow's source to name it.
    """
    assert blockbuster_enabled is False
    agent = Agent(
        ShipItDecisionModel(),
        output_type=ShipIt,
        name='prefect_decide',
        capabilities=[PrefectDurability(), Instrumentation()],
    )

    @flow(name='prefect_decide_flow')
    async def run_decision_agent() -> ShipIt:
        return (await agent.run('The migration is reviewed and the tests pass.')).output

    assert await run_decision_agent() == ShipIt(ship=True)
    lineage, attributes = decide_span_lineage(capfire.exporter.exported_spans_as_dict())
    assert lineage[:3] == snapshot(
        [IsStr(regex=r'Model Request: ship-it-\w+'), 'chat ship-it', 'invoke_agent prefect_decide']
    )
    assert attributes['pydantic_ai.decision.state'] == 'The migration is reviewed and the tests pass.'


@pytest.mark.parametrize('as_capability', [True, False])
@pytest.mark.parametrize('run_include_content', [True, False])
def test_rebuilt_request_policy_follows_the_run(
    capfire: CaptureLogfire, run_include_content: bool, as_capability: bool
) -> None:
    """A unit that starts without the request's policy rebuilds it, and exports content only if the run asked too.

    The agent's settings here are the worker's own resolution, which can differ from the ones the run opened `chat`
    with; `trace_include_content` is the run's own answer, carried across the boundary with its context.
    """
    settings = InstrumentationSettings(include_content=True)
    agent = Agent(
        ShipItDecisionModel(),
        output_type=ShipIt,
        name='prefect_rebuilt_policy',
        capabilities=[PrefectDurability(), *([Instrumentation(settings)] if as_capability else [])],
    )
    if not as_capability:
        agent.instrument = settings
    durability = PrefectDurability.from_agent(agent)
    assert durability is not None
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), trace_include_content=run_include_content)
    with get_tracer('test').start_as_current_span('unit'):
        with durability._request_policy_scope(ctx):  # pyright: ignore[reportPrivateUsage]
            policy = include_content_ctx.get()
            assert policy is not None
            assert policy.include_content is run_include_content
    assert include_content_ctx.get() is None


# --- `ModelSettings['first_event_timeout']` runs in the model task of the deprecated `PrefectAgent` ---


# The task runs on the test's event loop, so the tests move its clock past the deadline rather than wait for it.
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


def _first_event_timeout_prefect_agent(name: str, stream_function: StreamFunctionDef) -> PrefectAgent[None, str]:  # pyright: ignore[reportDeprecated]
    agent = Agent(
        FunctionModel(stream_function=stream_function, model_name='slow'),
        name=name,
        model_settings={'first_event_timeout': LONG_TIMEOUT},
    )
    return PrefectAgent(agent, event_stream_handler=_drain_first_event_stream)  # pyright: ignore[reportDeprecated]


stalled_first_event_prefect_agent = _first_event_timeout_prefect_agent(
    'stalled_first_event_agent', _stalls_before_first_event
)
paused_first_event_prefect_agent = _first_event_timeout_prefect_agent(
    'paused_first_event_agent', _pauses_after_first_event
)


async def test_prefect_agent_first_event_timeout_stalled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The task consumes the stream, so it enforces the deadline on a stream that stalls before its first event."""
    first_event_clock.install(monkeypatch)

    @flow(name='test_prefect_agent_first_event_timeout_stalled')
    async def run_agent() -> AgentRunResult[str]:
        return await stalled_first_event_prefect_agent.run('hello')

    with pytest.raises(ModelRequestTimeout) as exc_info:
        await run_agent()

    assert (exc_info.value.setting, exc_info.value.timeout) == ('first_event_timeout', LONG_TIMEOUT)


async def test_prefect_agent_first_event_timeout_paused_after_first_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flow only gets the response once the task has consumed it, which isn't a late first event."""
    first_event_clock.install(monkeypatch)

    @flow(name='test_prefect_agent_first_event_timeout_paused_after_first_event')
    async def run_agent() -> AgentRunResult[str]:
        return await paused_first_event_prefect_agent.run('hello')

    assert (await run_agent()).output == 'partial answer'


def test_cache_key_run_context_projection_forks_on_the_egress_proxy() -> None:
    """A fetch routed through one egress proxy must not replay a result fetched through another.

    Not a VCR test: the cache-key projection is in-process behavior with no provider exchange to record.
    """
    from pydantic_ai.network import EgressProxy, Network

    def projected(network: Network) -> dict[str, object]:
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), network=network)
        return projected_cache_inputs({'ctx': ctx})['ctx']

    assert 'network' not in projected(Network())
    first = projected(Network(proxy=EgressProxy('http://user:secret@proxy-a.internal:3128')))
    second = projected(Network(proxy=EgressProxy('http://user:secret@proxy-b.internal:3128')))
    assert first['network'] != second['network']
    assert 'secret' not in str(first['network'])


_activation_hook_calls: list[str] = []
_activation_executions: list[str] = []


class _ActivationOperations(AbstractCapability[None]):
    """A capability whose activation hooks each run a durable operation, so a retry shows where they fire."""

    def __init__(self, capability_id: str, *, defer_loading: bool = False) -> None:
        self.id = capability_id
        self.label = capability_id
        self.defer_loading = defer_loading
        if defer_loading:
            self.description = 'Loaded by the model.'

    @durable_operation('set_up')
    async def set_up(self, ctx: RunContext[None]) -> str:
        _activation_executions.append(f'{self.id}: set_up')
        return self.label

    @durable_operation('tear_down')
    async def tear_down(self, ctx: RunContext[None]) -> str:
        _activation_executions.append(f'{self.id}: tear_down')
        return self.label

    async def on_activate(self, ctx: RunContext[None]) -> None:
        _activation_hook_calls.append(f'{self.id}: activate')
        await self.set_up(ctx)

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        _activation_hook_calls.append(f'{self.id}: deactivate')
        await self.tear_down(ctx)


def _activation_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _activation_executions.append('model request')
    if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
    return ModelResponse(parts=[TextPart('done')])


async def test_prefect_durability_activation_hooks_fire_at_the_same_points_when_the_flow_retries() -> None:
    """`on_activate` runs at the run's first request and at the model's load, `on_deactivate` at the end, decided from history.

    A retried flow replays its recorded tasks, so its hooks fire at the same points: their operations take the recorded
    results and don't run again. Not a VCR test: it pins the tasks Prefect records and replays; the model is a
    `FunctionModel`.
    """
    _activation_hook_calls.clear()
    _activation_executions.clear()

    def before_model_request(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        # Flow code, so it runs on both attempts, unlike the model request task the retry takes from the cache.
        _activation_hook_calls.append('model request')
        return request_context

    agent: Agent[None, str] = Agent(
        FunctionModel(_activation_model_fn),
        name='prefect_activation_agent',
        deps_type=type(None),
        capabilities=[
            _ActivationOperations('audit'),
            _ActivationOperations('ledger', defer_loading=True),
            Hooks[None](before_model_request=before_model_request),
            PrefectDurability(),
        ],
    )
    attempts = 0

    @flow(retries=1, name='test_prefect_durability_activation_hooks_retry')
    async def run_flow() -> str:
        nonlocal attempts
        attempts += 1
        result = await agent.run('hi')
        if attempts == 1:
            raise RuntimeError('retried')
        return result.output

    assert await run_flow() == 'done'

    assert attempts == 2
    # Both attempts, in the same order: the retry fires the hooks at the same points.
    assert _activation_hook_calls == snapshot(
        [
            'audit: activate',
            'model request',
            'ledger: activate',
            'model request',
            'ledger: deactivate',
            'audit: deactivate',
            'audit: activate',
            'model request',
            'ledger: activate',
            'model request',
            'ledger: deactivate',
            'audit: deactivate',
        ]
    )
    assert _activation_executions == snapshot(
        ['audit: set_up', 'model request', 'ledger: set_up', 'model request', 'ledger: tear_down', 'audit: tear_down']
    )


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_prefect_per_step_drop_deactivates_at_the_same_step_when_the_flow_retries_after_it() -> None:
    """A capability a per-step factory drops is deactivated once per execution, at the step that drops it.

    The flow fails after the drop, in the tool call of the step that dropped the capability. Its retry takes the
    recorded tasks from the cache and runs the hooks again, in flow code, at the same steps. Not a VCR test: it pins
    the tasks Prefect records and replays; the model is a `FunctionModel`.
    """
    hook_calls: list[str] = []

    @dataclass
    class Dropped(AbstractCapability[None]):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            hook_calls.append(f'activate at step {ctx.run_step}')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            hook_calls.append(f'deactivate at step {ctx.run_step}')

    dropped = Dropped(id='ledger', description='Loaded by the model.', defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('checkpoint', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent[None, str] = Agent(
        FunctionModel(model_fn),
        name='prefect_per_step_drop_agent',
        deps_type=type(None),
        capabilities=[
            DynamicCapability(lambda ctx: dropped if ctx.run_step <= 1 else None, per_run_step=True, id='per_step'),
            PrefectDurability(),
        ],
    )
    attempts = 0

    @agent.tool_plain
    def checkpoint() -> str:
        if attempts == 1:
            raise RuntimeError('crashed after the drop')
        return 'saved'

    executions: list[list[str]] = []

    @flow(retries=1, name='test_prefect_per_step_drop_retry')
    async def run_flow() -> str:
        nonlocal attempts
        attempts += 1
        hook_calls.clear()
        try:
            return (await agent.run('hi')).output
        finally:
            executions.append(list(hook_calls))

    assert await run_flow() == 'done'

    assert attempts == 2
    assert executions == [['activate at step 1', 'deactivate at step 2']] * 2


def test_an_operator_description_authority_is_left_out_of_a_cache_key_and_a_lowered_one_is_kept() -> None:
    """Keys of operator-only agents stay what they were before the field existed; a lowered definition keys apart.

    The digest was computed before `ToolDefinition.description_authority` existed. Unit test because key stability
    across the upgrade can't be observed through a recorded run.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()
    tool_def = ToolDefinition(name='tool', description='Do it')

    def key_for(value: ToolDefinition) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'tool_def': value}, flow_parameters={})

    assert key_for(tool_def) == snapshot('b075d6fdfe3850c5171e8f4914a70f22')
    assert key_for(replace(tool_def, description_authority='none')) != key_for(tool_def)


def test_cache_policy_hashes_roundtripped_message_values_equally():
    """A message and its `ModelMessagesTypeAdapter` JSON round-trip key the same.

    An integral float field such as `audio_seconds=0` reloads as `0.0`, and loading a media item fills private
    fields from its public `media_type` and `identifier`. Neither may fork the key and re-run a task.

    A unit test, not a VCR one: a cache key never appears in a recorded exchange, so only the projection can pin it.
    """
    cache_policy = PrefectAgentInputs()
    mock_task_ctx = MagicMock()

    def key_for(value: Any) -> str | None:
        return cache_policy.compute_key(task_ctx=mock_task_ctx, inputs={'value': value}, flow_parameters={})

    def roundtrip(item: Any) -> Any:
        dumped = ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=[UserPromptPart(content=[item])])])
        loaded = ModelMessagesTypeAdapter.validate_json(dumped)[0]
        assert isinstance(loaded, ModelRequest)
        part = loaded.parts[0]
        assert isinstance(part, UserPromptPart)
        return part.content[0]

    response = ModelResponse(parts=[TextPart(content='hi')], model_name='test')
    loaded_response = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json([response]))[0]
    image = ImageUrl(url='https://example.com/cat.png')
    uploaded = UploadedFile(file_id='file-abc123', provider_name='openai')

    assert key_for(response) == key_for(loaded_response)
    assert key_for(image) == key_for(roundtrip(image))
    assert key_for(uploaded) == key_for(roundtrip(uploaded))

    assert key_for(image) != key_for(ImageUrl(url='https://example.com/dog.png'))
    assert key_for(image) != key_for(ImageUrl(url='https://example.com/cat.png', media_type='image/jpeg'))
    assert key_for(uploaded) != key_for(UploadedFile(file_id='file-def456', provider_name='openai'))
    assert key_for(uploaded) != key_for(UploadedFile(file_id='file-abc123', provider_name='openai', identifier='other'))

    # An explicit `media_type` or `identifier` equal to the auto-filled public value keys the same as the
    # auto-filled item; a different explicit value still keys apart.
    assert key_for(image) == key_for(ImageUrl(url='https://example.com/cat.png', media_type=image.media_type))
    assert key_for(image) == key_for(ImageUrl(url='https://example.com/cat.png', identifier=image.identifier))
    assert key_for(uploaded) == key_for(
        UploadedFile(file_id='file-abc123', provider_name='openai', media_type=uploaded.media_type)
    )
    assert key_for(uploaded) == key_for(
        UploadedFile(file_id='file-abc123', provider_name='openai', identifier=uploaded.identifier)
    )
    assert key_for(uploaded) != key_for(
        UploadedFile(file_id='file-abc123', provider_name='openai', media_type='image/png')
    )

    audio = AudioUrl(url='https://example.com/tone.mp3')
    assert key_for(audio) == key_for(roundtrip(audio))

    assert key_for(RequestUsage(audio_seconds=0)) == key_for(RequestUsage(audio_seconds=0.0))
    assert key_for(RequestUsage(audio_seconds=2)) == key_for(RequestUsage(audio_seconds=2.0))
    assert key_for(RequestUsage(audio_seconds=0.0)) != key_for(RequestUsage(audio_seconds=1.0))
    assert key_for(RequestUsage(audio_seconds=1.5)) != key_for(RequestUsage(audio_seconds=1))

    # A user dataclass's own `audio_seconds` field is not normalized: `2` and `2.0` keep different keys.
    @dataclass
    class Deps:
        audio_seconds: float

    assert key_for(Deps(audio_seconds=2)) != key_for(Deps(audio_seconds=2.0))

    # A URL whose media type cannot be inferred projects `_media_type` as `None` on both sides of the round-trip.
    extensionless = ImageUrl(url='https://example.com/cat')
    assert key_for(extensionless) == key_for(roundtrip(extensionless))
    assert key_for(extensionless) != key_for(ImageUrl(url='https://example.com/cat', media_type='image/png'))


async def test_flow_cache_reuses_result_for_roundtripped_model_response():
    executed: list[str] = []

    @task(cache_policy=DEFAULT_PYDANTIC_AI_CACHE_POLICY, persist_result=True)
    async def call_model(messages: list[ModelMessage]) -> str:
        executed.append('call')
        return 'answer'

    @flow
    async def compare() -> list[str]:
        response = ModelResponse(parts=[TextPart(content='hi')], model_name='test')
        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json([response]))[0]
        return [await call_model([response]), await call_model([loaded]), await call_model([response])]

    assert await compare() == ['answer', 'answer', 'answer']
    assert executed == ['call']


async def test_flow_cache_reuses_result_for_roundtripped_media_message():
    executed: list[str] = []

    @task(cache_policy=DEFAULT_PYDANTIC_AI_CACHE_POLICY, persist_result=True)
    async def describe(message: ModelMessage) -> str:
        executed.append('describe')
        return 'described'

    @flow
    async def compare() -> list[str]:
        request = ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        ImageUrl(url='https://example.com/cat.png'),
                        UploadedFile(file_id='file-1', provider_name='openai'),
                    ]
                )
            ]
        )
        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json([request]))[0]
        return [await describe(request), await describe(loaded)]

    assert await compare() == ['described', 'described']
    assert executed == ['describe']
