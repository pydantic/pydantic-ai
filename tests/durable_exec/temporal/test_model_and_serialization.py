from __future__ import annotations

import asyncio
import io
import json
import re
import sys
import uuid
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, ClassVar, Literal, cast
from unittest.mock import AsyncMock, Mock, patch

import anyio
import httpx2
import pytest
from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    BinaryContent,
    BinaryImage,
    CodeExecutionTool,
    DeprecatedModelWarning,
    DocumentUrl,
    FilePart,
    FunctionToolset,
    ImageUrl,
    ModelDeprecation,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    MultiModalContent,
    NativeToolCallPart,
    NativeToolReturnPart,
    RequestUsage,
    RunContext,
    RunUsage,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
    WebSearchTool,
    WebSearchUserLocation,
)
from pydantic_ai._capability_state import CapabilityStateValues
from pydantic_ai._deferred_capabilities import context_code_unloaded_capability_ids
from pydantic_ai._enqueue import recording_unit_side_effects
from pydantic_ai._event_registry import event_registry_version
from pydantic_ai._framing import lookalike_note_announcement
from pydantic_ai._instrumentation import model_request_parameters_attributes, restore_telemetry_ids
from pydantic_ai._model_request_attempts import AttemptTiming, attempt_timing, mark_attempt_timing
from pydantic_ai._run_context import get_current_run_context, set_current_run_context, with_tool_name_layer
from pydantic_ai._unsupported_settings import raise_warnings, warn_unsupported_settings
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CapabilityState,
    DynamicCapability,
    Instrumentation,
    ModelFallback,
    NativeTool,
)
from pydantic_ai.capabilities.mcp import MCP
from pydantic_ai.direct import model_request_stream
from pydantic_ai.durable_exec import ModelCompactMessagesParams, ModelRequestParams
from pydantic_ai.durable_exec._utils import (
    mark_resolved_output_mode,
    mark_streamed_before_failing,
    resolved_output_mode,
    streamed_before_failing,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    ModelInvalidResponseError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
    RetryModelRequest,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.messages import (
    CUSTOM_EVENT_TYPES,
    AgentInstructionSource,
    CapabilityEvent,
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CompactionEndEvent,
    CompactionPart,
    CompactionRecord,
    CustomEvent,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelRequestAttempt,
    RunInstructionSource,
    ThinkingPart,
    ToolsetInstructionSource,
    UnknownCustomEvent,
    UploadedFile,
)
from pydantic_ai.models import (
    CompletedStreamedResponse,
    ModelRequestContext,
    ModelRequestParameters,
    infer_model,
    infer_model_profile,
)
from pydantic_ai.models.decision import DecisionHandOff, UnsureRoute
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import AbstractNativeTool, MCPServerTool
from pydantic_ai.output import StructuredOutputMode
from pydantic_ai.profiles import DEFAULT_PROFILE, ModelProfile, merge_profile
from pydantic_ai.tools import SpanReference, ToolDefinition

from ..._inline_snapshot import snapshot
from ...model_lifecycle_utils import LifecycleTrackingModel
from .._telemetry_params import run_params

try:
    import temporalio.api.common.v1
    from temporalio import workflow
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.client import Client, WorkflowFailureError
    from temporalio.contrib.opentelemetry import TracingInterceptor
    from temporalio.contrib.pydantic import PydanticPayloadConverter, pydantic_data_converter
    from temporalio.converter import (
        DataConverter,
        DefaultPayloadConverter,
        ExternalStorage,
        PayloadCodec,
        StorageDriver,
    )
    from temporalio.exceptions import ActivityError, ApplicationError
    from temporalio.testing import ActivityEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec._toolset import (
        CallToolResult,
        _ToolReturn,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        LogfirePlugin,
        PydanticAIPayloadConverter,
        PydanticAIPlugin,
        PydanticAIWorkflow,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
        _logfire as temporal_logfire,  # pyright: ignore[reportPrivateUsage]
        _model as temporal_model_module,
        _payload_converter as temporal_payload_converter,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._activity_execution import (
        execute_activity as execute_temporal_activity,
    )
    from pydantic_ai.durable_exec.temporal._durability import _RequestParams  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.durable_exec.temporal._model import (
        TemporalModel,
        _CancelParams as _ModelCancelParams,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._model_errors import (
        _retry_policy_type,  # pyright: ignore[reportPrivateUsage]
        model_errors_as_application_errors,
        rebuilt_model_errors,
        rebuilt_retry_requests,
        retry_requests_as_application_errors,
    )
    from pydantic_ai.durable_exec.temporal._replay_safe_tracer_provider import ReplaySafeSDKTracerProvider
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext, deserialize_run_context
    from pydantic_ai.durable_exec.temporal._toolset import (
        non_retryable_subclasses_as_application_errors,
        with_non_retryable_errors,
    )
    from pydantic_ai.durable_exec.temporal._transports import (
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
        _CompactMessagesTransport,
        _ModelRequestTransport,
    )

    from .sandbox_workflow import PydanticAIPluginSandboxWorkflow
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
    import logfire
    from logfire import Logfire
    from logfire._internal.config import LogfireConfig
    from logfire._internal.tracer import _ProxyTracer  # pyright: ignore[reportPrivateUsage]
    from logfire.testing import CaptureLogfire
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider as SDKTracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
    from opentelemetry.trace import ProxyTracer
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
    from ...append_only import drain_events

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    from ...conftest import IsDatetime, IsStr, try_import
    from ...unbuildable_event import UNBUILDABLE_EVENT_WARNING, unbuildable_event_registered
    from ..responses_websocket import responses_reply, websocket_model

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        DynamicToolsetDeps,
        _BuiltinToolModel,  # pyright: ignore[reportPrivateUsage]
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        _select_builtin_tool,  # pyright: ignore[reportPrivateUsage]
        _WebSearchOnlyModel,  # pyright: ignore[reportPrivateUsage]
        code_execution_builtin_model,
        complex_temporal_agent,
        dynamic_toolset_temporal_agent,
        model,
        payload_limit_detail,
        simple_temporal_agent,
        test_model_error_1,
        test_model_error_2,
        web_search_builtin_model,
        web_search_model,
        workflow_raises,
    )

with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    class _NoInlineSystemAnthropicProvider(AnthropicProvider):
        """A runtime provider whose profile has no inline system messages, unlike the one inferred from the model string."""

        @staticmethod
        def model_profile(model_name: str) -> ModelProfile | None:
            return merge_profile(
                AnthropicProvider.model_profile(model_name), ModelProfile(supports_inline_system_prompts=False)
            )


# `TemporalAgent` is deprecated in favor of `capabilities=[TemporalDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. module-level construction of `TemporalAgent`).
warnings.filterwarnings('ignore', message='`TemporalAgent` is deprecated', category=PydanticAIDeprecationWarning)

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.xdist_group(name='temporal-model'),
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


# Regression test for the workflow-sandbox passthrough list (`_workflow_runner` in
# `durable_exec/temporal/__init__.py`). A `gateway/` model named by string is constructed lazily via
# `infer_model` *inside* the workflow, so the provider's SDK is imported and its client built under
# the `SandboxedWorkflowRunner`. Provider SDKs touch the filesystem/env at construction time, which
# the sandbox forbids unless the SDK module is passed through. Every other test builds its model at
# module scope (outside the sandbox), so this seam was previously uncovered. Construction-only (no
# model request) keeps it deterministic.
@workflow.defn
class ConstructModelInWorkflow:
    @workflow.run
    async def run(self, model_name: str) -> str:
        # We assert only that construction succeeds — no request is made.
        return type(infer_model(model_name)).__name__


@pytest.mark.parametrize(
    ('model_name', 'expected_model_class'),
    [
        # Only `gateway/` providers exercise the sandbox: they import their SDK lazily inside
        # `gateway_provider()`, so the import and client construction run *inside* the workflow. Direct
        # providers (e.g. `anthropic:`) import their SDK at module level, which rides Temporal's
        # transitive passthrough of `pydantic_ai` and never trips — so they give no regression coverage.
        #
        # The reported regression: `gateway/anthropic:` in-workflow tripped the `anthropic` SDK's
        # `Path.home()` access.
        pytest.param('gateway/anthropic:claude-sonnet-4-6', 'AnthropicModel', id='gateway-anthropic'),
        # Canary: OpenAI needs no passthrough today; turns red here (not in a user's workflow) if a
        # future SDK release makes a restricted call (e.g. reads `~/...`) during construction.
        pytest.param('gateway/openai-chat:gpt-5', 'OpenAIChatModel', id='gateway-openai'),
        # Positive coverage of the `google.auth` (+`certifi`) passthrough: `google-genai` lazily
        # imports `google.auth` during construction, which the sandbox flags without it.
        pytest.param('gateway/google-cloud:gemini-2.5-pro', 'GoogleModel', id='gateway-google'),
        # `gateway/doubleword:` imports its own provider class lazily while inferring the model's profile.
        pytest.param('gateway/doubleword:deepseek-ai/DeepSeek-V4.1-Flash', 'OpenAIChatModel', id='gateway-doubleword'),
    ],
)
async def test_model_construction_in_workflow_passes_sandbox(
    model_name: str,
    expected_model_class: str,
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
):
    # Dummy credentials suffice since no request is made. The gateway key must encode a region
    # (`pylf_v<n>_<region>_...`) so the base URL can be inferred.
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', 'pylf_v1_us_0123456789abcdef')

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ConstructModelInWorkflow],
        # A sandbox violation surfaces as a workflow *task* failure, which Temporal retries forever
        # by default — so a regression would hang rather than fail. Promote any in-workflow exception
        # (e.g. `RestrictedWorkflowAccessError`) to a workflow failure so it surfaces immediately.
        workflow_failure_exception_types=[Exception],
    ):
        # Without the SDK passed through this fails with a `WorkflowFailureError`: under the suite's
        # warnings-as-errors, Temporal's "imported after initial workflow load" becomes a hard error;
        # in production the SDK's restricted `Path.home()`/env access raises `RestrictedWorkflowAccessError`.
        result = await client.execute_workflow(
            ConstructModelInWorkflow.run,
            args=[model_name],
            id=f'construct_model_{re.sub(r"[^a-zA-Z0-9]", "_", model_name)}',
            task_queue=TASK_QUEUE,
        )
    assert result == expected_model_class


# Regression test for the `httpx2` stack passthrough entries in `_workflow_runner`.
# `ModelResponse.cost()` lazily imports genai-prices on first call; inside a workflow that trips the
# sandbox unless those modules are passed through (see #6215).
@workflow.defn
class CalculateCostInWorkflow:
    @workflow.run
    async def run(self) -> float:
        response = ModelResponse(
            parts=[TextPart('ok')],
            usage=RequestUsage(input_tokens=100, output_tokens=10),
            model_name='claude-sonnet-4-5',
            provider_name='anthropic',
        )
        return float(response.cost().total_price)


async def test_response_cost_in_workflow_passes_sandbox(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CalculateCostInWorkflow],
        workflow_failure_exception_types=[Exception],
    ):
        result = await client.execute_workflow(
            CalculateCostInWorkflow.run,
            id='calculate_cost_in_workflow',
            task_queue=TASK_QUEUE,
        )
    assert result > 0


def test_temporal_model_request_activities_capture_deps_type():
    """Both model-request activities must capture the real `deps_type` as the `deps` argument type.

    `temporalio`'s `@activity.defn` freezes a function's type hints into `arg_types` at decoration time for
    payload conversion, so `deps`'s annotation has to be set before decorating. If it's set afterwards (as the
    non-streaming activity used to do), the patch is cosmetic and the activity deserializes `deps` as a raw
    dict instead of the declared deps type.
    """
    model = dynamic_toolset_temporal_agent.model
    assert isinstance(model, TemporalModel)

    # `arg_types[1]` is the `deps` argument's captured type, which drives Temporal's payload conversion.
    deps_type = DynamicToolsetDeps | None
    request_arg_types = ActivityDefinition.must_from_callable(model.request_activity).arg_types  # pyright: ignore[reportUnknownMemberType]
    stream_arg_types = ActivityDefinition.must_from_callable(model.request_stream_activity).arg_types  # pyright: ignore[reportUnknownMemberType]
    assert request_arg_types is not None and request_arg_types[1] == deps_type
    assert stream_arg_types is not None and stream_arg_types[1] == deps_type


@workflow.defn
class SimpleAgentWorkflowWithOverrideBuiltinTools:
    @workflow.run
    async def run(self, prompt: str) -> None:
        with simple_temporal_agent.override(native_tools=[WebSearchTool()]):
            pass


async def test_temporal_agent_override_builtin_tools_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithOverrideBuiltinTools],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Native tools cannot be contextually overridden inside a Temporal workflow, they must be set at agent creation time.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithOverrideBuiltinTools.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithOverrideBuiltinTools.__name__,
                task_queue=TASK_QUEUE,
            )


@workflow.defn
class DirectStreamWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        messages: list[ModelMessage] = [ModelRequest.user_text_prompt(prompt)]
        async with model_request_stream(complex_temporal_agent.model, messages) as stream:
            async for _ in stream:
                pass
        return 'done'  # pragma: no cover


async def test_temporal_model_stream_direct(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DirectStreamWorkflow],
        plugins=[AgentPlugin(complex_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'A Temporal model cannot be used with `pydantic_ai.direct.model_request_stream()` as it requires a `run_context`. Set an `event_stream_handler` on the agent and use `agent.run()` instead.'
            ),
        ):
            await client.execute_workflow(
                DirectStreamWorkflow.run,
                args=['What is the capital of Mexico?'],
                id=DirectStreamWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


async def test_logfire_plugin(client: Client):
    def setup_logfire(send_to_logfire: bool = True, metrics: Literal[False] | None = None) -> Logfire:
        instance = logfire.configure(local=True, metrics=metrics)
        instance.config.token = 'test'
        instance.config.send_to_logfire = send_to_logfire
        return instance

    plugin = LogfirePlugin(setup_logfire)

    config = client.config()
    config['plugins'] = [plugin]
    new_client = Client(**config)

    interceptor = new_client.config(active_config=True)['interceptors'][0]
    assert isinstance(interceptor, TracingInterceptor)
    if isinstance(interceptor.tracer, ProxyTracer):
        assert interceptor.tracer._instrumenting_module_name == 'temporalio'  # pyright: ignore[reportPrivateUsage] # pragma: lax no cover
    elif isinstance(interceptor.tracer, _ProxyTracer):  # pragma: lax no cover
        assert interceptor.tracer.instrumenting_module_name == 'temporalio'  # pragma: lax no cover
    else:
        assert False, f'Unexpected tracer type: {type(interceptor.tracer)}'  # pragma: no cover

    worker_config = plugin.configure_worker({'client': client})
    assert 'interceptors' in worker_config
    assert worker_config['interceptors'][0] is interceptor

    with patch.object(
        temporal_logfire, 'OpenTelemetryConfig', wraps=temporal_logfire.OpenTelemetryConfig
    ) as open_telemetry_config:
        new_client = await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    assert new_client.service_client.config.runtime is not None
    assert open_telemetry_config.call_args.kwargs['metric_periodicity'] == timedelta(seconds=60)

    plugin = LogfirePlugin(setup_logfire, metric_periodicity=timedelta(minutes=5))
    with patch.object(
        temporal_logfire, 'OpenTelemetryConfig', wraps=temporal_logfire.OpenTelemetryConfig
    ) as open_telemetry_config:
        await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    assert open_telemetry_config.call_args.kwargs['metric_periodicity'] == timedelta(minutes=5)

    plugin = LogfirePlugin(setup_logfire, metrics=False)
    custom_runtime = temporal_logfire.Runtime(telemetry=temporal_logfire.TelemetryConfig())
    new_client = await Client.connect(
        client.service_client.config.target_host, plugins=[plugin], runtime=custom_runtime
    )
    assert new_client.service_client.config.runtime is custom_runtime

    plugin = LogfirePlugin(lambda: setup_logfire(send_to_logfire=False))
    new_client = await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    assert new_client.service_client.config.runtime is None

    plugin = LogfirePlugin(lambda: setup_logfire(metrics=False))
    new_client = await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    assert new_client.service_client.config.runtime is None


@pytest.mark.parametrize('already_configured', [True, False])
async def test_logfire_plugin_default_setup(client: Client, monkeypatch: pytest.MonkeyPatch, already_configured: bool):
    """The default setup only calls `logfire.configure()` when Logfire isn't configured yet.

    `logfire.configure()` is a reset rather than an additive call: it re-derives every unspecified
    argument from the environment and shuts down the existing tracer provider. Calling it on every
    `Client.connect()` silently discarded a host's own scrubbing patterns, additional span processors,
    console settings, and service name. Pydantic AI is instrumented either way, through a replay-safe tracer provider that shares the
    configured Logfire provider's resource, sampler, and span processor.

    `logfire.DEFAULT_LOGFIRE_INSTANCE` is swapped for a stand-in so the assertions don't depend on
    (or disturb) whatever configuration the rest of the test session has installed globally.
    """
    instance = (
        logfire.configure(local=True, send_to_logfire=False) if already_configured else Logfire(config=LogfireConfig())
    )
    configured_instance = instance if already_configured else logfire.configure(local=True, send_to_logfire=False)
    assert instance.config._initialized is already_configured  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(logfire, 'DEFAULT_LOGFIRE_INSTANCE', instance)
    logfire_provider = configured_instance.config.get_tracer_provider().provider
    assert isinstance(logfire_provider, SDKTracerProvider)

    configure_calls: list[dict[str, Any]] = []
    instrumented: list[tuple[Logfire, dict[str, Any]]] = []

    # Like the real calls, the stand-ins leave Logfire configured and Pydantic AI instrumented, so the plugin
    # (which sets up at every client, connect and worker hook) configures and instruments only once.
    def configure(**kwargs: Any) -> Logfire:
        configure_calls.append(kwargs)
        monkeypatch.setattr(logfire, 'DEFAULT_LOGFIRE_INSTANCE', configured_instance)
        return configured_instance

    def instrument_pydantic_ai(self: Logfire, *args: Any, **kwargs: Any) -> None:
        instrumented.append((self, kwargs))
        monkeypatch.setattr(Agent, '_instrument_default', True)

    monkeypatch.setattr(logfire, 'configure', configure)
    monkeypatch.setattr(Logfire, 'instrument_pydantic_ai', instrument_pydantic_ai)
    monkeypatch.setattr(Agent, '_instrument_default', False)

    plugin = LogfirePlugin()
    await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    worker_config = plugin.configure_worker({'client': client})
    assert 'interceptors' in worker_config
    assert isinstance(worker_config['interceptors'][0], TracingInterceptor)

    assert configure_calls == ([] if already_configured else [{}])
    # Pydantic AI is instrumented through Logfire's own proxy, whose provider is now replay-safe and shares
    # the configured provider's resource, sampler and span processor.
    assert instrumented == [(configured_instance, {})]
    replay_safe_provider = configured_instance.config.get_tracer_provider().provider
    assert isinstance(replay_safe_provider, ReplaySafeSDKTracerProvider)
    assert replay_safe_provider.resource is logfire_provider.resource
    assert replay_safe_provider.sampler is logfire_provider.sampler
    assert (
        replay_safe_provider._active_span_processor  # pyright: ignore[reportPrivateUsage]
        is logfire_provider._active_span_processor  # pyright: ignore[reportPrivateUsage]
    )


@pytest.fixture
def configured_logfire(monkeypatch: pytest.MonkeyPatch) -> Logfire:
    instance = logfire.configure(local=True, send_to_logfire=False)
    monkeypatch.setattr(logfire, 'DEFAULT_LOGFIRE_INSTANCE', instance)
    return instance


def _is_replay_safe(tracer: Any) -> bool:
    """Whether a tracer handed out by Logfire's proxy currently resolves to a replay-safe tracer."""
    provider = logfire.DEFAULT_LOGFIRE_INSTANCE.config.get_tracer_provider().provider
    return isinstance(provider, ReplaySafeSDKTracerProvider) and type(tracer.tracer) is type(provider.get_tracer('x'))


def test_replay_safe_logfire_preserves_instrumentation_settings(
    monkeypatch: pytest.MonkeyPatch, configured_logfire: Logfire
):
    """A host's own Pydantic AI instrumentation settings survive and become replay-safe in place.

    `instrument_pydantic_ai()` replaces rather than merges `Agent._instrument_default`, so calling it
    unconditionally would turn a deliberate `include_content=False` back on, putting prompts,
    completions and tool call results on exported spans.
    """
    host_settings = InstrumentationSettings(
        tracer_provider=configured_logfire.config.get_tracer_provider(),
        include_content=False,
        include_binary_content=False,
    )
    monkeypatch.setattr(Agent, '_instrument_default', host_settings)
    assert not _is_replay_safe(host_settings.tracer)

    LogfirePlugin()._setup_replay_safe_instrumentation()  # pyright: ignore[reportPrivateUsage]

    assert Agent._instrument_default is host_settings  # pyright: ignore[reportPrivateUsage]
    assert host_settings.include_content is False
    assert host_settings.include_binary_content is False
    assert _is_replay_safe(host_settings.tracer)


def test_replay_safe_logfire_instruments_uninstrumented_host(
    monkeypatch: pytest.MonkeyPatch, configured_logfire: Logfire
):
    monkeypatch.setattr(Agent, '_instrument_default', False)

    LogfirePlugin()._setup_replay_safe_instrumentation()  # pyright: ignore[reportPrivateUsage]

    settings = Agent._instrument_default  # pyright: ignore[reportPrivateUsage]
    assert isinstance(settings, InstrumentationSettings)
    assert _is_replay_safe(settings.tracer)


def test_replay_safe_logfire_honors_suppressed_scopes(monkeypatch: pytest.MonkeyPatch, capfire: CaptureLogfire):
    """`logfire.suppress_scopes('pydantic-ai')` keeps prompts off exported spans under replay-safe tracing too.

    Logfire enforces suppression in its tracer proxy, so the replay-safe provider has to sit behind the proxy
    rather than hand out tracers directly.
    """
    config = logfire.DEFAULT_LOGFIRE_INSTANCE.config
    # `suppress_scopes()` is process-wide and suppresses the scope on the tracer, meter and logger providers;
    # start each from an empty set that `monkeypatch` restores afterwards, or later tests on this worker
    # record `pydantic-ai` metrics into a no-op meter.
    for provider in (config.get_tracer_provider(), config.get_meter_provider(), config.get_logger_provider()):
        monkeypatch.setattr(provider, 'suppressed_scopes', set[str]())
    monkeypatch.setattr(Agent, '_instrument_default', False)
    LogfirePlugin()._setup_replay_safe_instrumentation()  # pyright: ignore[reportPrivateUsage]
    logfire.suppress_scopes('pydantic-ai')

    Agent(TestModel()).run_sync('A prompt the host does not want exported')

    assert capfire.exporter.exported_spans_as_dict() == []


def test_replay_safe_sdk_tracer_provider_forwards_flush_to_shared_processor():
    """Logfire only forwards `force_flush()` to an SDK provider, so the replay-safe provider must be one."""
    exporter = InMemorySpanExporter()
    provider = SDKTracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=60_000))
    replay_safe_provider = ReplaySafeSDKTracerProvider(provider)
    assert isinstance(replay_safe_provider, SDKTracerProvider)

    with replay_safe_provider.get_tracer('test').start_as_current_span('batched'):
        pass
    assert exporter.get_finished_spans() == ()

    assert replay_safe_provider.force_flush()
    assert [span.name for span in exporter.get_finished_spans()] == ['batched']
    replay_safe_provider.shutdown()


def test_replay_safe_sdk_tracer_provider_keeps_host_provider_settings():
    """Outside a workflow, spans keep the host provider's ID generator and span limits."""

    class FixedIdGenerator(RandomIdGenerator):
        def generate_span_id(self) -> int:
            return 0x1234

    exporter = InMemorySpanExporter()
    provider = SDKTracerProvider(
        id_generator=FixedIdGenerator(), span_limits=SpanLimits(max_attributes=1), shutdown_on_exit=False
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with ReplaySafeSDKTracerProvider(provider).get_tracer('test').start_as_current_span('span') as span:
        span.set_attributes({'first': 1, 'second': 2})

    [exported] = exporter.get_finished_spans()
    assert exported.context is not None
    assert exported.context.span_id == 0x1234
    assert exported.attributes is not None
    assert len(exported.attributes) == 1
    provider.shutdown()


def test_logfire_plugin_restores_replay_safety_after_reconfigure(
    client: Client, monkeypatch: pytest.MonkeyPatch, capfire: CaptureLogfire
):
    """`logfire.configure()` swaps a fresh provider into Logfire's proxy; the next worker reinstalls replay-safety."""
    monkeypatch.setattr(Agent, '_instrument_default', False)
    proxy = logfire.DEFAULT_LOGFIRE_INSTANCE.config.get_tracer_provider()
    plugin = LogfirePlugin()
    worker_config = plugin.configure_worker({'client': client})
    assert 'interceptors' in worker_config
    interceptor = worker_config['interceptors'][0]
    assert isinstance(interceptor, TracingInterceptor)
    replay_safe_provider = proxy.provider
    assert isinstance(replay_safe_provider, ReplaySafeSDKTracerProvider)
    assert _is_replay_safe(interceptor.tracer)

    # Setting up again without a reconfigure keeps the installed provider rather than wrapping it twice.
    plugin.configure_worker({'client': client})
    assert proxy.provider is replay_safe_provider

    logfire.configure(send_to_logfire=False, console=False)
    assert not _is_replay_safe(interceptor.tracer)

    worker_config = plugin.configure_worker({'client': client})
    assert 'interceptors' in worker_config
    assert worker_config['interceptors'][0] is interceptor
    assert _is_replay_safe(interceptor.tracer)


def test_logfire_plugin_makes_custom_setup_replay_safe(
    client: Client, monkeypatch: pytest.MonkeyPatch, configured_logfire: Logfire
):
    """A custom `setup_logfire` callback configures Logfire; the plugin still makes its instance replay-safe.

    The callback is called once even though setup runs at every client, worker and replayer hook, since a callback
    that calls `logfire.configure()` would otherwise reset Logfire each time. It owns Pydantic AI instrumentation,
    so the plugin doesn't instrument for it.
    """
    monkeypatch.setattr(Agent, '_instrument_default', False)
    calls: list[Logfire] = []

    def setup_logfire() -> Logfire:
        calls.append(configured_logfire)
        return configured_logfire

    plugin = LogfirePlugin(setup_logfire)
    config = client.config()
    config['plugins'] = [plugin]
    Client(**config)
    worker_config = plugin.configure_worker({'client': client})
    plugin.configure_replayer({})

    assert calls == [configured_logfire]
    assert isinstance(configured_logfire.config.get_tracer_provider().provider, ReplaySafeSDKTracerProvider)
    assert 'interceptors' in worker_config
    interceptor = worker_config['interceptors'][0]
    assert isinstance(interceptor, TracingInterceptor)
    assert _is_replay_safe(interceptor.tracer)
    assert Agent._instrument_default is False  # pyright: ignore[reportPrivateUsage]


async def test_logfire_plugin_replay_safe_false(
    client: Client, monkeypatch: pytest.MonkeyPatch, configured_logfire: Logfire
):
    """`replay_safe=False` leaves Logfire's provider alone and traces Temporal through the global tracer provider.

    A custom `setup_logfire` callback then keeps its previous behavior of running on every connect.
    """
    monkeypatch.setattr(Agent, '_instrument_default', False)
    plugin = LogfirePlugin(replay_safe=False)

    worker_config = plugin.configure_worker({'client': client})
    plugin.configure_replayer({})

    assert not isinstance(configured_logfire.config.get_tracer_provider().provider, ReplaySafeSDKTracerProvider)
    assert 'interceptors' in worker_config
    interceptor = worker_config['interceptors'][0]
    assert isinstance(interceptor, TracingInterceptor)
    assert not _is_replay_safe(interceptor.tracer)

    calls: list[Logfire] = []

    def setup_logfire() -> Logfire:
        calls.append(configured_logfire)
        return configured_logfire

    plugin = LogfirePlugin(setup_logfire, replay_safe=False)
    await Client.connect(client.service_client.config.target_host, plugins=[plugin])
    await Client.connect(client.service_client.config.target_host, plugins=[plugin])

    assert calls == [configured_logfire, configured_logfire]
    assert not isinstance(configured_logfire.config.get_tracer_provider().provider, ReplaySafeSDKTracerProvider)


replay_safe_logfire_agent = Agent(
    TestModel(custom_output_text='replay-safe'),
    name='replay_safe_logfire_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class ReplaySafeLogfireWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await replay_safe_logfire_agent.run(prompt)).output


async def test_logfire_plugin_does_not_emit_spans_during_replay(
    client_with_logfire: Client, capfire: CaptureLogfire
) -> None:
    workflow_id = f'{ReplaySafeLogfireWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[ReplaySafeLogfireWorkflow],
        plugins=[AgentPlugin(replay_safe_logfire_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client_with_logfire.execute_workflow(
            ReplaySafeLogfireWorkflow.run,
            args=['hello'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client_with_logfire.get_workflow_handle(workflow_id).fetch_history()

    assert output == 'replay-safe'
    initial_spans = capfire.exporter.exported_spans_as_dict()
    span_count = len(initial_spans)
    initial_start_activity_count = sum(span['name'].startswith('StartActivity:') for span in initial_spans)
    assert span_count > 0
    assert initial_start_activity_count > 0

    await Replayer(
        workflows=[ReplaySafeLogfireWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
        plugins=[LogfirePlugin()],
    ).replay_workflow(history)

    replayed_spans = capfire.exporter.exported_spans_as_dict()
    assert len(replayed_spans) == span_count
    assert sum(span['name'].startswith('StartActivity:') for span in replayed_spans) == initial_start_activity_count

    # The replay-safe provider is installed in Logfire's process-wide proxy, so put Logfire's plain provider back
    # before each of the remaining replays: otherwise they'd inherit replay-safety from the one above.
    proxy = logfire.DEFAULT_LOGFIRE_INSTANCE.config.get_tracer_provider()
    replay_safe_provider = proxy.provider
    assert isinstance(replay_safe_provider, ReplaySafeSDKTracerProvider)

    def use_plain_provider() -> None:
        proxy.set_provider(SDKTracerProvider(active_span_processor=replay_safe_provider._active_span_processor))  # pyright: ignore[reportPrivateUsage]

    # A custom `setup_logfire` callback gets replay-safe tracing too.
    use_plain_provider()
    await Replayer(
        workflows=[ReplaySafeLogfireWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
        plugins=[LogfirePlugin(lambda: logfire.DEFAULT_LOGFIRE_INSTANCE)],
    ).replay_workflow(history)
    assert len(capfire.exporter.exported_spans_as_dict()) == span_count

    # Control: with `replay_safe=False`, the same replay does emit duplicate spans.
    use_plain_provider()

    def setup_logfire() -> Logfire:
        instance = logfire.DEFAULT_LOGFIRE_INSTANCE
        instance.instrument_pydantic_ai()
        return instance

    # `Replayer` does not connect a service client, so invoke the opt-out callback as a real client would.
    setup_logfire()
    await Replayer(
        workflows=[ReplaySafeLogfireWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
        plugins=[LogfirePlugin(setup_logfire, replay_safe=False)],
    ).replay_workflow(history)
    assert len(capfire.exporter.exported_spans_as_dict()) > span_count


def _recorded_metric_names(capfire: CaptureLogfire) -> set[str]:
    """Names of the metrics recorded since the last collection."""
    data = capfire.metrics_reader.get_metrics_data()
    if data is None:
        return set()
    return {
        metric.name
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


async def test_replay_records_no_model_request_metrics(client_with_logfire: Client, capfire: CaptureLogfire) -> None:
    """Replaying history re-runs workflow code, but the model requests it replays were metered when they ran."""
    workflow_id = f'{ReplaySafeLogfireWorkflow.__name__}-metrics-{uuid.uuid4()}'
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[ReplaySafeLogfireWorkflow],
        plugins=[AgentPlugin(replay_safe_logfire_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        await client_with_logfire.execute_workflow(
            ReplaySafeLogfireWorkflow.run, args=['hello'], id=workflow_id, task_queue=TASK_QUEUE
        )
        history = await client_with_logfire.get_workflow_handle(workflow_id).fetch_history()
    assert 'gen_ai.client.token.usage' in _recorded_metric_names(capfire)

    await Replayer(
        workflows=[ReplaySafeLogfireWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
        plugins=[LogfirePlugin()],
    ).replay_workflow(history)

    assert 'gen_ai.client.token.usage' not in _recorded_metric_names(capfire)


image_agent = Agent(model, name='image_agent', output_type=BinaryImage)


# This needs to be done before the `TemporalAgent` is bound to the workflow.
image_temporal_agent = TemporalAgent(image_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class ImageAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> BinaryImage:
        result = await image_temporal_agent.run(prompt)
        return result.output  # pragma: no cover


async def test_image_agent(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ImageAgentWorkflow],
        plugins=[AgentPlugin(image_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Image output is not supported with Temporal because the image would ride the activity payload, '
                'which is capped by the server blob-size limit (2MB by default, leaving about 1.5MB of raw image '
                'bytes once base64-encoded).'
            ),
        ):
            await client.execute_workflow(
                ImageAgentWorkflow.run,
                args=['Generate an image of an axolotl.'],
                id=ImageAgentWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


async def _respond_with_oversized_image(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A native image-generation tool puts the image on the response like this, so it rides the
    # model-request activity payload rather than a tool-call one.
    return ModelResponse(
        parts=[
            TextPart('here is your image'),
            FilePart(content=BinaryImage(data=b'\x00' * 1_600_000, media_type='image/png')),
        ]
    )


oversized_model_response_agent = Agent(
    FunctionModel(_respond_with_oversized_image, model_name='oversized-response-model'),
    name='oversized_model_response_agent',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=60)))],
)


@workflow.defn
class OversizedModelResponseWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await oversized_model_response_agent.run(prompt)
        return result.output  # pragma: no cover


async def test_oversized_model_response_payload(client: Client):
    """A model response carrying binary content over Temporal's payload limit points at the cause (#7110).

    The `allow_image_output` guard doesn't cover this: it fires on the agent's `output_type`, while a
    native image-generation tool returns the image as a `FilePart` on the model response instead.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OversizedModelResponseWorkflow],
        plugins=[AgentPlugin(oversized_model_response_agent)],
    ):
        message = f"The response from model 'function:oversized-response-model' is too large for Temporal. {payload_limit_detail(0)}. Binary content like an image is base64-encoded into the activity payload, so if that is the cause, the raw-byte budget is about three quarters of the limit — roughly 1.5MB at the 2MB default. A generated image is the usual cause, so ask the model for a smaller one through the model settings. To keep large payloads out of the workflow history without changing what your tools or models return, configure Temporal external storage (or a claim-check `payload_codec`) on your `DataConverter` — `PydanticAIPlugin` preserves it, and it covers every payload in both directions. See https://pydantic.dev/docs/ai/harness/temporal/#large-payloads"
        # The payload carries the response's measured `request_timestamp` and `duration`, whose encoded length varies
        # by a few bytes between runs, so the size an older `temporalio` reports isn't pinned.
        pattern = re.escape(message).replace(re.escape('Size: 0 bytes'), r'Size: \d+ bytes')
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                OversizedModelResponseWorkflow.run,
                args=['Draw me something.'],
                id=OversizedModelResponseWorkflow.__name__,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
        cause = exc_info.value.__cause__
        assert isinstance(cause, ApplicationError)
        assert cause.type == UserError.__name__
        assert re.fullmatch(pattern, cause.message)


async def _answer_ok(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')])


deprecated_model_agent = Agent(
    FunctionModel(
        _answer_ok,
        model_name='retiring-model',
        profile={'deprecation': ModelDeprecation(source_url='https://example.com/retiring-model')},
    ),
    name='deprecated_model_agent',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DeprecatedModelWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await deprecated_model_agent.run(prompt)
        return result.output


async def test_deprecated_model_warns_once_from_its_activity(client: Client):
    """A deprecated model warns once per request, from the activity that sends it.

    The workflow prepares the request too, to resolve the output mode and describe it on the span, and a warning
    there would repeat on every replay.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DeprecatedModelWorkflow],
        plugins=[AgentPlugin(deprecated_model_agent)],
    ):
        with pytest.warns(DeprecatedModelWarning) as record:
            output = await client.execute_workflow(
                DeprecatedModelWorkflow.run,
                args=['hello'],
                id=DeprecatedModelWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    assert output == 'ok'
    assert [str(w.message) for w in record if w.category is DeprecatedModelWarning] == snapshot(
        ["Model 'function:retiring-model' is deprecated by its provider. See https://example.com/retiring-model"]
    )


# ============================================================================
# DocumentUrl Serialization Test - Verifies that DocumentUrl with custom
# media_type is properly serialized through Temporal activities
# ============================================================================

document_url_agent = Agent(
    TestModel(custom_output_args={'url': 'https://example.com/doc/12345', 'media_type': 'application/pdf'}),
    name='document_url_agent',
    output_type=DocumentUrl,
)


document_url_temporal_agent = TemporalAgent(document_url_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class DocumentUrlAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> DocumentUrl:
        result = await document_url_temporal_agent.run(prompt)
        return result.output


async def test_document_url_serialization_preserves_media_type(allow_model_requests: None, client: Client):
    """Test that `DocumentUrl` with custom `media_type` is preserved through Temporal serialization.

    This is a regression test for https://github.com/pydantic/pydantic-ai/issues/3949
    where `DocumentUrl.media_type` (a computed field) was lost during Temporal activity
    serialization because the backing field `_media_type` was excluded from serialization.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DocumentUrlAgentWorkflow],
        plugins=[AgentPlugin(document_url_temporal_agent)],
    ):
        output = await client.execute_workflow(
            DocumentUrlAgentWorkflow.run,
            args=['Return a document'],
            id=DocumentUrlAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            DocumentUrl(url='https://example.com/doc/12345', _media_type='application/pdf', _identifier='eb8998')
        )


# ============================================================================
# UploadedFile Serialization Test - Verifies that UploadedFile with custom
# media_type is properly serialized through Temporal activities
# ============================================================================

uploaded_file_agent = Agent(
    TestModel(
        custom_output_args={
            'file_id': 'file-abc123',
            'provider_name': 'openai',
            'media_type': 'image/png',
            'identifier': 'file-1',
        }
    ),
    name='uploaded_file_agent',
    output_type=UploadedFile,
)


uploaded_file_temporal_agent = TemporalAgent(uploaded_file_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class UploadedFileAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> UploadedFile:
        result = await uploaded_file_temporal_agent.run(prompt)
        return result.output


async def test_uploaded_file_serialization_preserves_media_type(allow_model_requests: None, client: Client):
    """Test that `UploadedFile` with custom `media_type` is preserved through Temporal serialization."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UploadedFileAgentWorkflow],
        plugins=[AgentPlugin(uploaded_file_temporal_agent)],
    ):
        output = await client.execute_workflow(
            UploadedFileAgentWorkflow.run,
            args=['Return a file reference'],
            id=UploadedFileAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            UploadedFile(file_id='file-abc123', provider_name='openai', _media_type='image/png', _identifier='file-1')
        )


web_search_agent = Agent(
    web_search_model,
    name='web_search_agent',
    capabilities=[NativeTool(WebSearchTool(user_location=WebSearchUserLocation(city='Mexico City', country='MX')))],
)


# This needs to be done before the `TemporalAgent` is bound to the workflow.
web_search_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    web_search_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
    model_activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=300)),
)


@workflow.defn
class WebSearchAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await web_search_temporal_agent.run(prompt)
        return result.output


async def test_web_search_agent_run_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WebSearchAgentWorkflow],
        plugins=[AgentPlugin(web_search_temporal_agent)],
    ):
        output = await client.execute_workflow(
            WebSearchAgentWorkflow.run,
            args=['In one sentence, what is the top news story in my country today?'],
            id=WebSearchAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            'Severe floods and landslides across Veracruz, Hidalgo, and Puebla have cut off hundreds of communities and left dozens dead and many missing, prompting a major federal emergency response. ([apnews.com](https://apnews.com/article/5d036e18057361281e984b44402d3b1b?utm_source=openai))'
        )


async def test_tool_refusal_cannot_be_lost_before_temporal_dispatch():
    """A custom `run_context_type` that drops `_tool_refusal` is rejected at dispatch.

    A unit test, not a recorded one: it pins the dispatch-time serialization guard, which no provider exchange sees.
    """
    from pydantic_ai.durable_exec._operation import ToolsetCallToolParams
    from pydantic_ai.durable_exec.temporal._transports import TemporalParameterTransports

    class DroppingContext(TemporalRunContext[None]):
        @classmethod
        def serialize_run_context(cls, ctx: RunContext[Any]) -> dict[str, Any]:
            data = super().serialize_run_context(ctx)
            data.pop('_tool_refusal', None)
            return data

    toolset = FunctionToolset[None]()

    @toolset.tool_plain
    def delegate() -> str:
        raise AssertionError('must not dispatch')  # pragma: no cover

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['delegate']
    params = ToolsetCallToolParams('delegate', tool_args={}, ctx=ctx, tool=tool)
    durability = TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG, run_context_type=DroppingContext)
    transport = TemporalParameterTransports(durability).function_call(toolset)
    payload, _ = transport.dump(params)
    assert '_tool_refusal' not in payload.serialized_run_context
    refused = replace(params, ctx=replace(ctx, _tool_refusal='budget exhausted'))
    with pytest.raises(UserError, match='must preserve `_tool_refusal`'):
        transport.dump(refused)


def test_temporal_run_context_serialization_is_exhaustive():
    """Every `RunContext` field must be consciously categorized for Temporal serialization.

    Guards against silent drift: when a `RunContext` field is added, this test fails until
    the author either includes it in `TemporalRunContext.serialize_run_context` or lists it
    in `intentionally_unserialized` below with a reason. Without that decision a new field
    silently becomes unavailable inside a Temporal activity (the `__getattribute__` guard
    raises `UserError` on access), which is how the deferred-capability fields were missed.
    """
    # Fields deliberately NOT carried across the activity boundary, each with its reason.
    intentionally_unserialized = {
        'deps',  # passed separately to deserialize_run_context
        'agent',  # reattached after deserialize by deserialize_run_context
        'model',  # live Model instance, not serializable
        '_model_id',  # carried separately by operations that rebuild ctx.model worker-side
        'tracer',  # live tracer, not serializable
        'tool_manager',  # live ToolManager, not serializable (documented on the field)
        'capabilities',  # live capability objects (toolsets/hooks/callables), not serializable
        'root_capability',  # live capability chain, not serializable; reattached from the bound agent by deserialize_run_context
        'pending_messages',  # live run queue, meaningless outside the running agent; replaced by an EnqueueGuard
        '_compaction_requests',  # live run state; `request_compaction` raises inside an activity
        # Run-local cache of history-derived state; a durable unit's context starts its own, seeded with the
        # `_code_unloaded_capability_ids` snapshot when there is one
        '_code_unloaded_cache',
        'messages',  # full history would be duplicated into every activity payload, against Temporal's 2MB limit
        'prompt',  # multi-modal BinaryContent would ride in every payload, against Temporal's 2MB limit; text-only subclasses can opt in
        'validation_context',  # arbitrary user object with no serialization contract
        'model_settings',  # only set for model requests, which receive it as their own typed activity param
        'model_request_parameters',  # only set while `process_history` runs; documented to raise in a durable one
        '_mcp_tool_defs_cache',  # run-local cache read/written in workflow code; never needed inside an activity
        '_appended_messages',  # run-local record of the history appended to in workflow code; never needed inside an activity
        '_event_stream_buffer',  # live run event buffer, unreachable from an activity (`emit` raises there)
        '_pending_immediate_dispatches',  # live workflow-side event deduplication state
        '_event_stream_replacements',  # live workflow-side legacy-replacement state applied at stream position
        '_capability',  # live capability instance used only while dispatching workflow-side hooks
        'realtime_session',  # live RealtimeSession, not serializable; realtime sessions don't run inside Temporal activities
        '_cancellation',  # runtime-only controller holding a live asyncio task reference; cannot cross the activity boundary
        '_in_flight',  # runtime-only registry holding live tasks; `ctx.in_flight` raises inside an activity
        '_durable_operations',  # workflow-side callables cannot cross the activity boundary; worker dispatch is pre-registered
        '_run_capabilities_by_id',  # live per-run capability instances are recovered from the worker agent instead
        '_activated_capabilities',  # live capability instances `on_activate` ran for, tracked workflow-side only
        '_capability_resolutions',  # what binding and `for_run` replaced, read only by the workflow-side run span
        '_output_submitter',  # live view of the workflow's graph state; output can only be submitted from workflow code
        'workspace',  # live facade cannot cross the activity boundary; only a concrete ref is optionally carried
        'network',  # the egress proxy carries credentials, so only its fingerprint crosses; the worker rebuilds it from the agent's capabilities
        # Live toolsets the run holds entered; an activity may run in another process, so it enters its own
        '_run_held_toolsets',
        '_dispatched_tool_name',  # names a tool in the workflow-side `tool_manager`, which an activity doesn't have
        '_dispatched_capability',  # the workflow-side capability that owned that tool
        '_answered_by',  # read only by the workflow-side `Instrumentation` span, never inside an activity
        '_enclosing_runs',  # live contexts of the runs this one was started in; a run in an activity starts afresh
        '_tool_call',  # read only where the workflow dispatches the call, as `args_as_sent`
        '_run_error',  # set only on the workflow-side context `on_deactivate` gets when the run ends
    }
    carried_only_when_set = {
        '_tool_name_path',  # set while a name-changing wrapper lists a toolset; defaults to `()` otherwise
        'user_id',  # serialized only when the run has one; defaults to `None` otherwise
        '_run_span',  # set in a traced run, so span creation can parent to the run span; defaults to `None`
        '_tool_call_span',  # set during a traced tool call, so span creation can link to it; defaults to `None`
        '_tool_refusal',  # only a new dispatch on a legacy run carries the workflow's refusal
        '_permission_layers',  # set only when a tool call carries a managed permission layer; defaults to empty
    }
    carried_via_derived_key = {
        # Serialized as `_capability_state`, the `tool_access='copy'` values an activity starts from, and only when
        # there are any; other state stays workflow-side and is refused inside an activity.
        '_run_state',
    }
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    serialized = set(TemporalRunContext.serialize_run_context(ctx))
    all_fields = set(RunContext.__dataclass_fields__)

    overlap = serialized & intentionally_unserialized
    assert not overlap, f'Fields both serialized and excluded: {overlap}'

    uncategorized = all_fields - (
        serialized | intentionally_unserialized | carried_only_when_set | carried_via_derived_key
    )
    assert not uncategorized, (
        f'Uncategorized `RunContext` fields: {uncategorized}. Add each to '
        '`TemporalRunContext.serialize_run_context` or to `intentionally_unserialized` (with a reason).'
    )

    run_state = CapabilityStateValues()
    run_state.set(_Notes(), _Notes.lines, ['noted'])
    with_state = TemporalRunContext.serialize_run_context(replace(ctx, _run_state=run_state))
    assert with_state['_capability_state'] == {'_Notes.lines': ['noted']}


class _Notes(AbstractCapability[None]):
    lines: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], tool_access='copy')


async def test_temporal_run_context_carries_tool_name_path():
    """A toolset listed in an activity under a wrapper reads its tool's count by the wrapper's names.

    The path crosses as JSON and comes back in the shape the toolsets read. A payload without it, from a worker that
    predates it or a custom `serialize_run_context` that omits it, still loads and lists the tool by the name its
    toolset holds it under, as before the path existed.

    A unit test, not a workflow or recorded test: a workflow run shows only the count the toolset reads, not the
    payload that crossed the activity boundary or whether an older payload still loads.

    See https://github.com/pydantic/pydantic-ai/issues/9741.
    """
    seen: list[int] = []
    toolset = FunctionToolset[None]()

    async def record(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition:
        seen.append(ctx.retry)
        return tool_def

    @toolset.tool(prepare=record)
    async def fail(ctx: RunContext[None]) -> str:
        return 'ok'  # pragma: no cover

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), retries={'outer_x': 1})
    wire = to_jsonable_python(
        TemporalRunContext.serialize_run_context(
            with_tool_name_layer(with_tool_name_layer(ctx, 'outer'), {'fail': 'x'})
        )
    )
    assert wire['_tool_name_path'] == ['outer', {'fail': 'x'}]
    older_wire: dict[str, object] = {key: value for key, value in wire.items() if key != '_tool_name_path'}

    for payload in (wire, older_wire):
        await toolset.get_tools(TemporalRunContext.deserialize_run_context(payload, deps=None))

    assert seen == [1, 0]
    assert '_tool_name_path' not in TemporalRunContext.serialize_run_context(ctx)


def test_temporal_run_context_carries_code_unloads():
    """A unit reads the capabilities unloaded from code without the history they're recorded in.

    A deferred capability's toolset listed in an activity asks which capabilities were unloaded from code, to offer
    their tools as the model was last given them. The answer crosses as a snapshot, only when there is one, so a
    payload without it, from a run without an unload or a custom `serialize_run_context` that omits it, reads none,
    unless it carries `messages` to read them from.

    A unit test, not a workflow test: a workflow run shows the tools offered, not the payload that crossed the
    activity boundary or how a payload without the snapshot loads.
    """
    messages: list[ModelMessage] = [
        ModelRequest(parts=[CapabilityLoadDeltaPart(unloaded=['refunds'], reloadable=False)])
    ]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), messages=messages)

    wire = to_jsonable_python(TemporalRunContext.serialize_run_context(ctx))
    assert wire['_code_unloaded_capability_ids'] == {'refunds': False}
    older_wire: dict[str, object] = {
        key: value for key, value in wire.items() if key != '_code_unloaded_capability_ids'
    }

    assert [
        context_code_unloaded_capability_ids(TemporalRunContext.deserialize_run_context(payload, deps=None))
        for payload in (wire, older_wire, {**older_wire, 'messages': messages})
    ] == [{'refunds': False}, {}, {'refunds': False}]
    empty = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert '_code_unloaded_capability_ids' not in TemporalRunContext.serialize_run_context(empty)


def test_temporal_run_context_carries_span_references():
    """A unit parents and links its spans to the run's and the tool call's, which ran in another process.

    The references cross as JSON and come back as `SpanReference`s. An untraced run's payload doesn't grow, and a
    payload without them, from a worker that predates them, loads with none.

    A unit test, not a workflow test: a workflow run shows the spans, not the payload that crossed the boundary or
    whether an older payload still loads.
    """
    run_span = SpanReference(trace_id='a' * 32, span_id='b' * 16, trace_flags=1, trace_state='vendor=state')
    tool_call_span = SpanReference(trace_id='a' * 32, span_id='c' * 16, trace_flags=1)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tool_call_id='call-1', tool_name='lookup')
    traced = replace(ctx, _run_span=run_span, _tool_call_span=tool_call_span)

    wire = to_jsonable_python(TemporalRunContext.serialize_run_context(traced))
    assert (wire['_run_span'], wire['_tool_call_span']) == (
        {'trace_id': 'a' * 32, 'span_id': 'b' * 16, 'trace_flags': 1, 'trace_state': 'vendor=state'},
        {'trace_id': 'a' * 32, 'span_id': 'c' * 16, 'trace_flags': 1, 'trace_state': ''},
    )
    restored = TemporalRunContext.deserialize_run_context(wire, deps=None)
    assert (restored.instrumentation.run_span, restored.instrumentation.tool_call_span) == (run_span, tool_call_span)

    older_wire = {key: value for key, value in wire.items() if key not in ('_run_span', '_tool_call_span')}
    older = TemporalRunContext.deserialize_run_context(older_wire, deps=None)
    assert (older.instrumentation.run_span, older.instrumentation.tool_call_span) == (None, None)
    assert TemporalRunContext.serialize_run_context(ctx).keys() == older_wire.keys()


@dataclass
class TemporalProgressEvent(CustomEvent, name='temporal_progress'):
    pass


@dataclass(kw_only=True)
class TemporalCapabilityProgressEvent(CapabilityEvent, namespace='temporal_test', name='progress'):
    pass


async def test_temporal_run_context_rejects_emit_event():
    """Emitting a custom event inside an activity whose result doesn't carry it raises a clear error.

    Activities rebuild the run context without the run's event stream. A tool call's activity records the
    event in its result for the workflow to emit; any other activity, such as an event stream handler's,
    must fail loudly rather than silently drop the event.
    """
    ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123', tool_call_id='call-1', tool_name='sync'
    )
    serialized = TemporalRunContext.serialize_run_context(ctx)
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=None)

    with pytest.raises(
        UserError, match='Emitting events inside a Temporal activity is only supported from a tool call or a capability'
    ):
        await reconstructed.emit(TemporalProgressEvent())

    with recording_unit_side_effects() as effects:
        event = await reconstructed.emit(TemporalProgressEvent())
    assert effects.emitted == [event]
    assert (event.tool_call_id, event.tool_name) == ('call-1', 'sync')


async def test_temporal_run_context_rejects_emit_capability_event():
    """A capability's own tool runs in an activity too, so its `CapabilityEvent` is only carried by a recording result."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123')
    serialized = TemporalRunContext.serialize_run_context(ctx)
    reconstructed = deserialize_run_context(TemporalRunContext, serialized, deps=None, agent=None)

    with pytest.raises(UserError, match='Emitting events inside a Temporal activity is only supported'):
        await reconstructed.emit(TemporalCapabilityProgressEvent())

    with recording_unit_side_effects() as effects:
        event = await reconstructed.emit(TemporalCapabilityProgressEvent())
    assert effects.emitted == [event]


async def test_payload_converter_rebuilds_adapter_when_an_event_class_registers_late() -> None:
    """An adapter built before an event class was imported doesn't outlive its registration.

    `event_family_schema` snapshots the registry, so a memoized adapter over a hint containing
    `AgentStreamEvent` would keep decoding a later-registered class's events as `UnknownCustomEvent`
    for the life of the worker, making decoding depend on import order.
    """
    temporal_payload_converter._type_adapters.clear()  # pyright: ignore[reportPrivateUsage]
    temporal_payload_converter.type_adapter(AgentStreamEvent)  # primed before the class below exists

    @dataclass(kw_only=True)
    class LateEvent(CustomEvent, name='temporal_late_registration'):
        done: int

    try:
        payload = TypeAdapter[AgentStreamEvent](AgentStreamEvent).dump_python(LateEvent(done=1), mode='json')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            decoded = temporal_payload_converter.type_adapter(AgentStreamEvent).validate_python(payload)
        assert isinstance(decoded, LateEvent)
        assert decoded.done == 1
        # The rebuilt adapter replaces the stale one rather than living alongside it.
        cached = temporal_payload_converter._type_adapters  # pyright: ignore[reportPrivateUsage]
        assert list(cached) == [AgentStreamEvent]
    finally:
        CUSTOM_EVENT_TYPES.pop('temporal_late_registration', None)


_INSTRUCTION_IDS = [
    InstructionId(AgentInstructionSource()),
    InstructionId(AgentInstructionSource(), name='persona'),
    InstructionId(RunInstructionSource(), name='task'),
    InstructionId(ToolsetInstructionSource('memory')),
    InstructionId(ToolsetInstructionSource('memory'), name='usage'),
    InstructionId(CapabilityInstructionSource('memory')),
    InstructionId(CapabilityInstructionSource('memory'), name='usage'),
]


def test_payload_converter_round_trips_instruction_ids() -> None:
    """Every instruction source keeps its type through the payload converter (#14492).

    The converter writes an id as an object rather than its string, so the source's `kind` is what tells a
    capability from a toolset with the same `id`, and a run from the agent.
    """
    converter = PydanticAIPayloadConverter()
    request = ModelRequest(parts=[InstructionDeltaPart(id=id, content='x') for id in _INSTRUCTION_IDS])

    [decoded] = converter.from_payloads(converter.to_payloads([request]), [ModelRequest])

    assert [part.id for part in decoded.parts] == _INSTRUCTION_IDS
    assert [str(part.id) for part in decoded.parts] == snapshot(
        [
            'agent',
            'agent:persona',
            'run:task',
            'toolset:memory',
            'toolset:memory:usage',
            'capability:memory',
            'capability:memory:usage',
        ]
    )


def test_payload_converter_decodes_instruction_ids_without_kind() -> None:
    """A payload written before instruction sources carried a `kind` decodes as it always has.

    Those payloads can be in recorded workflow histories, and replay has to rebuild the values the workflow
    first ran with. The source's fields alone can't tell a capability from a toolset or a run from the agent,
    so an id-bearing source reads as a toolset and an empty one as the agent.
    """
    payload = temporalio.api.common.v1.Payload(
        metadata={'encoding': b'json/plain'},
        data=(
            b'{"parts":['
            b'{"id":{"source":{},"name":null},"content":"x","part_kind":"instruction-delta"},'
            b'{"id":{"source":{},"name":"task"},"content":"x","part_kind":"instruction-delta"},'
            b'{"id":{"source":{"id":"memory"},"name":null},"content":"x","part_kind":"instruction-delta"},'
            b'{"id":{"source":{"id":"memory"},"name":"usage"},"content":"x","part_kind":"instruction-delta"},'
            b'{"id":"capability:memory","content":"x","part_kind":"instruction-delta"}'
            b'],"kind":"request"}'
        ),
    )

    [decoded] = PydanticAIPayloadConverter().from_payloads([payload], [ModelRequest])

    assert [part.id for part in decoded.parts] == [
        InstructionId(AgentInstructionSource()),
        InstructionId(AgentInstructionSource(), name='task'),
        InstructionId(ToolsetInstructionSource('memory')),
        InstructionId(ToolsetInstructionSource('memory'), name='usage'),
        InstructionId(CapabilityInstructionSource('memory')),
    ]


def test_payload_converter_reads_an_unknown_instruction_source_kind_as_unaddressable() -> None:
    """A source `kind` from a newer version leaves the id unaddressable, as an unknown string namespace does."""
    payload = temporalio.api.common.v1.Payload(
        metadata={'encoding': b'json/plain'},
        data=(
            b'{"parts":['
            b'{"id":{"source":{"id":"x","kind":"workspace"},"name":null},"content":"x","part_kind":"instruction-delta"},'
            b'{"id":{"source":{"id":"memory","kind":"capability"},"name":null},"content":"x","part_kind":"instruction-delta"}'
            b'],"kind":"request"}'
        ),
    )

    [decoded] = PydanticAIPayloadConverter().from_payloads([payload], [ModelRequest])

    assert [part.id for part in decoded.parts] == [None, InstructionId(CapabilityInstructionSource('memory'))]


async def test_unknown_custom_event_recovers_across_workers() -> None:
    """A worker without the defining module keeps the payload intact for one that has it.

    This is the documented cross-worker contract: an event that reaches a worker before (or without)
    its module being imported degrades to `UnknownCustomEvent` rather than failing, and re-serializes
    to the same wire bytes so the next hop recovers the typed event.
    """

    @dataclass(kw_only=True)
    class CrossWorkerEvent(CustomEvent, name='temporal_cross_worker'):
        step: str

    emitting_worker = TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = emitting_worker.dump_json(CrossWorkerEvent(step='one'))

    CUSTOM_EVENT_TYPES.pop('temporal_cross_worker')
    unaware_worker = TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    with pytest.warns(UserWarning, match="Unknown event name 'temporal_cross_worker'"):
        degraded = unaware_worker.validate_json(wire)
    assert isinstance(degraded, UnknownCustomEvent)
    assert degraded.data == {'step': 'one'}
    forwarded = unaware_worker.dump_json(degraded)

    CUSTOM_EVENT_TYPES['temporal_cross_worker'] = CrossWorkerEvent
    try:
        recovered = TypeAdapter[AgentStreamEvent](AgentStreamEvent).validate_json(forwarded)
        assert isinstance(recovered, CrossWorkerEvent)
        assert recovered.step == 'one'
    finally:
        CUSTOM_EVENT_TYPES.pop('temporal_cross_worker', None)


unbuildable_event_agent = Agent(
    TestModel(),
    name='unbuildable_event_agent',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@unbuildable_event_agent.tool_plain
def charge() -> str:
    return 'charged'


@workflow.defn
class UnbuildableEventWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await unbuildable_event_agent.run(prompt)
        return result.output


# The workflow builds its adapters in the worker, outside the test's `pytest.warns`.
@pytest.mark.filterwarnings(f'ignore:{UNBUILDABLE_EVENT_WARNING}:UserWarning')
async def test_unbuildable_event_class_does_not_fail_the_workflow(client: Client) -> None:
    """A registered event class whose schema can't be built doesn't fail decoding activity results (#16264).

    Every tool activity's result carries the event family union, and the workflow decodes it in the sandbox. Before
    the class was left out of that union, the decode failed the workflow task, which Temporal retries until the
    `execution_timeout` fails the test.
    """
    with unbuildable_event_registered():
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[UnbuildableEventWorkflow],
            plugins=[AgentPlugin(unbuildable_event_agent)],
        ):
            output = await client.execute_workflow(
                UnbuildableEventWorkflow.run,
                args=['Charge it'],
                id=UnbuildableEventWorkflow.__name__,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    assert output == snapshot('{"charge":"charged"}')


# Multi-Model Support Tests

# Module-level test models for multi-model selection test
test_model_selection_1 = TestModel(custom_output_text='Response from model 1')

test_model_selection_2 = TestModel(custom_output_text='Response from model 2')

test_model_selection_3 = TestModel(custom_output_text='Response from model 3')

test_model_error_unregistered = TestModel()


# Module-level temporal agents
agent_selection = Agent(test_model_selection_1, name='multi_model_workflow_test')

multi_model_selection_test_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    agent_selection,
    name='multi_model_workflow_test',
    models={
        'model_2': test_model_selection_2,
        'model_3': test_model_selection_3,
    },
    activity_config=BASE_ACTIVITY_CONFIG,
)


agent_error = Agent(test_model_error_1, name='error_test')

multi_model_error_test_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    agent_error,
    name='error_test',
    models={'other': test_model_error_2},
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class MultiModelWorkflow:
    @workflow.run
    async def run(self, prompt: str, model_id: str | None = None) -> str:
        result = await multi_model_selection_test_agent.run(prompt, model=model_id)
        return result.output


builtin_tool_agent = Agent(
    web_search_builtin_model,
    name='builtin_tool_dynamic_agent',
    capabilities=[NativeTool(_select_builtin_tool)],
)


builtin_tool_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    builtin_tool_agent,
    name='builtin_tool_dynamic_agent',
    models={'code': code_execution_builtin_model},
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class BuiltinToolWorkflow:
    @workflow.run
    async def run(self, prompt: str, model_id: str | None = None) -> str:
        result = await builtin_tool_temporal_agent.run(prompt, model=model_id)
        return result.output


# Model that does NOT support any builtin tools (used as default)
no_builtin_support_model = _BuiltinToolModel(custom_output_text='no builtin support', model_name='no-builtin-test')


# Model that DOES support WebSearchTool (registered as alternate model)
web_search_builtin_override_model = _WebSearchOnlyModel(
    custom_output_text='web search response',
    model_name='web-search-override',
)


# Agent initialized with model that doesn't support builtins, but has builtin tools configured
builtins_in_workflow_agent = Agent(
    no_builtin_support_model,
    capabilities=[NativeTool(WebSearchTool()), Instrumentation(settings=InstrumentationSettings())],
    name='builtins_in_workflow',
)


# TemporalAgent registers an alternate model that DOES support builtins
builtins_in_workflow_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    builtins_in_workflow_agent,
    name='builtins_in_workflow',
    models={'web_search': web_search_builtin_override_model},
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class BuiltinsInWorkflow(PydanticAIWorkflow):
    @workflow.run
    async def run(self, prompt: str, model_id: str | None = None) -> str:
        result = await builtins_in_workflow_temporal_agent.run(prompt, model=model_id)
        return result.output


@workflow.defn
class MultiModelWorkflowUnregistered:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # Try to use an unregistered model
        result = await multi_model_error_test_agent.run(prompt, model=test_model_error_unregistered)
        return result.output  # pragma: no cover


async def test_temporal_agent_multi_model_reserved_id():
    """Test that reserved model IDs raise helpful errors."""
    test_model1 = TestModel()
    test_model2 = TestModel()

    agent = Agent(test_model1, name='reserved_id_test')
    with pytest.raises(UserError, match="Model ID 'default' is reserved"):
        TemporalAgent(  # pyright: ignore[reportDeprecated]
            agent,
            name='reserved_id_test',
            models={'default': test_model2},
        )


async def test_temporal_agent_multi_model_selection_in_workflow(allow_model_requests: None, client: Client):
    """Test selecting different models in a workflow using the model parameter."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModelWorkflow],
        plugins=[AgentPlugin(multi_model_selection_test_agent)],
    ):
        # Test using default model (model_id=None)
        output = await client.execute_workflow(
            MultiModelWorkflow.run,
            args=['Hello', None],
            id='MultiModelWorkflow_default',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 1'

        # Test selecting second model by ID
        output = await client.execute_workflow(
            MultiModelWorkflow.run,
            args=['Hello', 'model_2'],
            id='MultiModelWorkflow_model2',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 2'

        # Test selecting third model by ID
        output = await client.execute_workflow(
            MultiModelWorkflow.run,
            args=['Hello', 'model_3'],
            id='MultiModelWorkflow_model3',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 3'


async def test_temporal_dynamic_builtin_tools_select_by_model(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BuiltinToolWorkflow],
        plugins=[AgentPlugin(builtin_tool_temporal_agent)],
    ):
        output = await client.execute_workflow(
            BuiltinToolWorkflow.run,
            args=['Hello', None],
            id='BuiltinToolWorkflow_default',
            task_queue=TASK_QUEUE,
        )
        assert output == 'search model'
        assert isinstance(web_search_builtin_model.last_model_request_parameters, ModelRequestParameters)
        assert web_search_builtin_model.last_model_request_parameters.native_tools
        assert isinstance(web_search_builtin_model.last_model_request_parameters.native_tools[0], WebSearchTool)

        output = await client.execute_workflow(
            BuiltinToolWorkflow.run,
            args=['Hello', 'code'],
            id='BuiltinToolWorkflow_code',
            task_queue=TASK_QUEUE,
        )
        assert output == 'code model'
        assert isinstance(code_execution_builtin_model.last_model_request_parameters, ModelRequestParameters)
        assert code_execution_builtin_model.last_model_request_parameters.native_tools
        assert isinstance(
            code_execution_builtin_model.last_model_request_parameters.native_tools[0],
            CodeExecutionTool,
        )


async def test_builtins_in_workflow_with_runtime_model_override(allow_model_requests: None, client: Client):
    """Test that builtin tools work when agent is initialized with a non-supporting model
    but run with a model that does support builtins."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BuiltinsInWorkflow],
        plugins=[AgentPlugin(builtins_in_workflow_temporal_agent)],
    ):
        # Run with the model that supports WebSearchTool
        result = await client.execute_workflow(
            BuiltinsInWorkflow.run,
            args=['search for something', 'web_search'],
            id='BuiltinsInWorkflow',
            task_queue=TASK_QUEUE,
        )
        assert result == 'web search response'

    # Verify the web search model received the WebSearchTool in its request parameters
    assert isinstance(web_search_builtin_override_model.last_model_request_parameters, ModelRequestParameters)
    assert web_search_builtin_override_model.last_model_request_parameters.native_tools
    assert isinstance(
        web_search_builtin_override_model.last_model_request_parameters.native_tools[0],
        WebSearchTool,
    )


async def test_temporal_agent_multi_model_unregistered_error(allow_model_requests: None, client: Client):
    """Test that using an unregistered model raises a helpful error."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModelWorkflowUnregistered],
        plugins=[AgentPlugin(multi_model_error_test_agent)],
    ):
        with workflow_raises(
            UserError,
            'Arbitrary model instances cannot be used at runtime inside a Temporal workflow. Register the model via `models` or reference a registered model by id.',
        ):
            await client.execute_workflow(
                MultiModelWorkflowUnregistered.run,
                args=['Hello'],
                id='MultiModelWorkflowUnregistered',
                task_queue=TASK_QUEUE,
            )


async def test_temporal_agent_multi_model_outside_workflow():
    """Test that multi-model agents work outside workflows (using wrapped agent behavior).

    Outside a workflow, a TemporalAgent should behave like a regular Agent.
    This includes supporting model selection by registered ID or instance.
    """
    test_model1 = TestModel(custom_output_text='Model 1 response')
    test_model2 = TestModel(custom_output_text='Model 2 response')
    test_model_unregistered = TestModel(custom_output_text='Unregistered model response')

    agent = Agent(test_model1, name='outside_workflow_test')
    temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        agent,
        name='outside_workflow_test',
        models={'secondary': test_model2},
    )

    # Outside workflow, should use default model
    result = await temporal_agent.run('Hello')
    assert result.output == 'Model 1 response'

    # Outside workflow, passing a registered model ID should also work
    result = await temporal_agent.run('Hello', model='secondary')
    assert result.output == 'Model 2 response'

    # Passing a registered model instance should also work
    result = await temporal_agent.run('Hello', model=test_model2)
    assert result.output == 'Model 2 response'

    # Passing an unregistered model instance should also work outside workflow
    result = await temporal_agent.run('Hello', model=test_model_unregistered)
    assert result.output == 'Unregistered model response'


async def test_temporal_agent_without_default_model():
    """Test that a TemporalAgent can be created without a default model if models is provided.

    When no model is provided to run(), the first registered model should be used.
    """
    test_model1 = TestModel(custom_output_text='Model 1 response')
    test_model2 = TestModel(custom_output_text='Model 2 response')

    # Agent without a model
    agent = Agent(name='no_default_model_test')
    temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        agent,
        name='no_default_model_test',
        models={
            'primary': test_model1,
            'secondary': test_model2,
        },
    )

    # Without a model, should use the first registered model
    result = await temporal_agent.run('Hello')
    assert result.output == 'Model 1 response'

    # Outside workflow, can use registered models by id
    result = await temporal_agent.run('Hello', model='primary')
    assert result.output == 'Model 1 response'

    result = await temporal_agent.run('Hello', model='secondary')
    assert result.output == 'Model 2 response'


# Workflow for testing passing model instances (can't be workflow args, so map by key)
_model_instance_map = {
    'default_instance': test_model_selection_1,
    'model_2_instance': test_model_selection_2,
}


@workflow.defn
class MultiModelWorkflowInstance:
    @workflow.run
    async def run(self, prompt: str, instance_key: str) -> str:
        model_instance = _model_instance_map[instance_key]
        result = await multi_model_selection_test_agent.run(prompt, model=model_instance)
        return result.output


@pytest.mark.parametrize(
    ('model_id', 'expected_output'),
    [
        pytest.param('default', 'Response from model 1', id='default_explicit'),
    ],
)
async def test_temporal_agent_model_selection_by_id(
    allow_model_requests: None, client: Client, model_id: str, expected_output: str
):
    """Test model selection by passing model ID strings."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModelWorkflow],
        plugins=[AgentPlugin(multi_model_selection_test_agent)],
    ):
        output = await client.execute_workflow(
            MultiModelWorkflow.run,
            args=['Hello', model_id],
            id=f'MultiModelWorkflow_{model_id}',
            task_queue=TASK_QUEUE,
        )
        assert output == expected_output


@pytest.mark.parametrize(
    ('instance_key', 'expected_output'),
    [
        pytest.param('default_instance', 'Response from model 1', id='default_instance'),
        pytest.param('model_2_instance', 'Response from model 2', id='registered_instance'),
    ],
)
async def test_temporal_agent_model_selection_by_instance(
    allow_model_requests: None, client: Client, instance_key: str, expected_output: str
):
    """Test model selection by passing model instances."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModelWorkflowInstance],
        plugins=[AgentPlugin(multi_model_selection_test_agent)],
    ):
        output = await client.execute_workflow(
            MultiModelWorkflowInstance.run,
            args=['Hello', instance_key],
            id=f'MultiModelWorkflowInstance_{instance_key}',
            task_queue=TASK_QUEUE,
        )
        assert output == expected_output


def test_temporal_model_profile_for_raw_strings():
    """Test TemporalModel infers model_name, system, and profile from raw strings without constructing providers."""

    default_model = TestModel(custom_output_text='default')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__profile_inference',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # Without using_model, properties come from default
    assert temporal_model.profile == default_model.profile
    assert temporal_model.model_name == default_model.model_name
    assert temporal_model.system == default_model.system

    # With raw string, all properties are inferred correctly
    with temporal_model.using_model('openai:gpt-5'):
        assert temporal_model.model_name == 'gpt-5'
        assert temporal_model.system == 'openai'
        assert temporal_model.profile == infer_model_profile('openai:gpt-5')

    # Anthropic profile inference includes WebSearchTool support
    with temporal_model.using_model('anthropic:claude-sonnet-4-5'):
        assert temporal_model.model_name == 'claude-sonnet-4-5'
        assert temporal_model.system == 'anthropic'
        assert temporal_model.profile == infer_model_profile('anthropic:claude-sonnet-4-5')

    # Registered models work correctly for all properties
    alt_model = TestModel(custom_output_text='alt', model_name='alt-model')
    temporal_model_with_registry = TemporalModel(
        default_model,
        activity_name_prefix='test__profile_registry',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': alt_model},
    )
    with temporal_model_with_registry.using_model('alt'):
        assert temporal_model_with_registry.model_name == 'alt-model'
        assert temporal_model_with_registry.system == alt_model.system
        assert temporal_model_with_registry.profile == alt_model.profile


class _CanonicalSystemTestModel(TestModel):
    @property
    def canonical_system(self) -> str:
        return 'anthropic'

    @property
    def compatible_systems(self) -> frozenset[str]:
        return frozenset({'bedrock'})


def test_temporal_model_canonical_system_follows_active_model():
    """Which history data a model sends back is decided by the active model, like its identity.

    A raw model string has no model to ask, so its provider name stands in, as it does for `system`.
    """
    default_model = TestModel(model_name='default-model')
    alt_model = _CanonicalSystemTestModel(model_name='alt-model')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__canonical_system',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': alt_model},
    )
    anthropic_response = ModelResponse(
        parts=[ThinkingPart(content='thought', signature='sig', provider_name='anthropic')], provider_name='anthropic'
    )

    assert (temporal_model.canonical_system, temporal_model.compatible_systems) == ('test', frozenset())
    assert not temporal_model.accepts_stateless_artifacts(anthropic_response, anthropic_response.parts[0])
    assert not temporal_model.accepts_server_state(anthropic_response)
    assert temporal_model._model_for_response(anthropic_response) is default_model  # pyright: ignore[reportPrivateUsage]

    with temporal_model.using_model('alt'):
        assert (temporal_model.canonical_system, temporal_model.compatible_systems) == (
            'anthropic',
            frozenset({'bedrock'}),
        )
        assert temporal_model.accepts_stateless_artifacts(anthropic_response, anthropic_response.parts[0])
        assert temporal_model._model_for_response(anthropic_response) is alt_model  # pyright: ignore[reportPrivateUsage]

    with temporal_model.using_model('anthropic:claude-sonnet-4-5'):
        assert (temporal_model.canonical_system, temporal_model.compatible_systems) == ('anthropic', frozenset())
        assert temporal_model.accepts_stateless_artifacts(anthropic_response, anthropic_response.parts[0])
        assert temporal_model.accepts_server_state(anthropic_response)
        assert temporal_model._model_for_response(anthropic_response) is temporal_model  # pyright: ignore[reportPrivateUsage]


class _NoRestrictionsTestModel(TestModel):
    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        return native_tool.restricting_settings


def test_temporal_model_unsupported_native_tool_settings_follow_active_model():
    """The native tool settings check asks the active model, so a swapped-in model's limits are the ones applied.

    A raw model string has no model class to ask, so it reports none; the activity's concrete model decides.
    """
    temporal_model = TemporalModel(
        TestModel(model_name='default-model'),
        activity_name_prefix='test__unsupported_native_tool_settings',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': _NoRestrictionsTestModel(model_name='alt-model')},
    )
    web_search = WebSearchTool(allowed_domains=['pydantic.dev'])

    assert temporal_model.unsupported_native_tool_settings(web_search) == frozenset()

    with temporal_model.using_model('alt'):
        assert temporal_model.unsupported_native_tool_settings(web_search) == frozenset({'allowed_domains'})

    with temporal_model.using_model('google-gla:gemini-2.5-flash'):
        assert temporal_model.unsupported_native_tool_settings(web_search) == frozenset()


class DefaultHostModel(TestModel):
    @property
    def base_url(self) -> str:
        return 'https://default.example.com:1111/v1'


class AltHostModel(TestModel):
    @property
    def base_url(self) -> str:
        return 'https://alt.example.com:2222/v1'


def test_temporal_model_base_url_follows_active_model():
    """`base_url` resolves through `using_model()` like the other identity properties.

    Without this it would report the wrapped default's URL, so a request span would name the active
    model in `gen_ai.request.model` while pointing `server.address` at a different model's host.
    """
    temporal_model = TemporalModel(
        DefaultHostModel(model_name='default-model'),
        activity_name_prefix='test__base_url',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': AltHostModel(model_name='alt-model')},
    )

    assert temporal_model.base_url == snapshot('https://default.example.com:1111/v1')

    with temporal_model.using_model('alt'):
        assert temporal_model.base_url == snapshot('https://alt.example.com:2222/v1')

    with temporal_model.using_model('openai:gpt-5'):
        assert temporal_model.base_url is None


def test_temporal_model_context_window_follows_active_model():
    """`context_window` resolves through `using_model()` like `profile` does.

    Forwarding the wrapped default's would have `RunContext.context_window_used` measure a run on
    the active model against the default model's window.
    """
    temporal_model = TemporalModel(
        TestModel(model_name='default-model', profile={'context_window': 100}),
        activity_name_prefix='test__context_window',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': TestModel(model_name='alt-model', profile={'context_window': 1000})},
    )

    assert temporal_model.context_window == 100

    with temporal_model.using_model('alt'):
        assert temporal_model.context_window == 1000

    with temporal_model.using_model('openai:gpt-5'):
        # An unregistered model ID resolves through profile inference, not the wrapped default's window.
        assert temporal_model.context_window == infer_model_profile('openai:gpt-5').get('context_window')
        assert temporal_model.context_window not in (None, 100)


class _OutsidePrefixTestModel(TestModel):
    @property
    def _rewrite_instructions_outside_prefix(self) -> bool:
        return True


def test_temporal_model_rewrite_instructions_outside_prefix_follows_active_model():
    """The instruction window rule comes from the active model, so a run moved off a default that reads dynamic
    instructions outside the cached prefix keeps the shared rule.

    A raw model string has no model to ask, so it keeps the shared rule, as `Model` does.
    """
    temporal_model = TemporalModel(
        _OutsidePrefixTestModel(model_name='default-model'),
        activity_name_prefix='test__rewrite_instructions_outside_prefix',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': TestModel(model_name='alt-model')},
    )

    assert temporal_model._rewrite_instructions_outside_prefix  # pyright: ignore[reportPrivateUsage]

    with temporal_model.using_model('alt'):
        assert not temporal_model._rewrite_instructions_outside_prefix  # pyright: ignore[reportPrivateUsage]

    with temporal_model.using_model('openai-responses:gpt-6.2-sol'):
        assert not temporal_model._rewrite_instructions_outside_prefix  # pyright: ignore[reportPrivateUsage]


def test_temporal_model_model_id_follows_active_model():
    """`model_id` resolves through `using_model()` rather than reporting the wrapped default's.

    `WrapperModel` forwards `model_id` so a wrapped `FallbackModel` keeps its own composed ID, which
    would otherwise pin this to the default model. The ID names the activity a request runs under, so
    a swapped-in model has to be the one it reports.
    """
    temporal_model = TemporalModel(
        TestModel(model_name='default-model'),
        activity_name_prefix='test__model_id',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alt': FallbackModel(TestModel(model_name='alt-model'), TestModel(model_name='spare-model'))},
    )

    assert temporal_model.model_id == snapshot('test:default-model')

    with temporal_model.using_model('alt'):
        assert temporal_model.model_id == snapshot('fallback:test:alt-model,test:spare-model')

    with temporal_model.using_model('openai:gpt-5'):
        assert temporal_model.model_id == snapshot('openai:gpt-5')

    with temporal_model.using_model('gpt-5'):
        assert temporal_model.model_id == snapshot('test:gpt-5')


async def test_temporal_model_request_outside_workflow():
    """Test that TemporalModel.request() falls back to wrapped model outside a workflow.

    When TemporalModel.request() is called directly (not through TemporalAgent.run())
    and not inside a Temporal workflow, it should delegate to the wrapped model's request method.
    """
    test_model = TestModel(custom_output_text='Direct model response')

    temporal_model = TemporalModel(
        test_model,
        activity_name_prefix='test__direct_request',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # Call request() directly - outside a workflow, this should fall back to super().request()
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('Hello')]
    response = await temporal_model.request(
        messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            native_tools=[],
            output_mode='text',
            allow_text_output=True,
            output_tools=[],
            output_object=None,
        ),
    )

    # Verify response comes from the wrapped TestModel
    assert any(isinstance(part, TextPart) and part.content == 'Direct model response' for part in response.parts)


async def test_temporal_activities_manage_inferred_model_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class TrackingModel(LifecycleTrackingModel):
        def request_stream(self, *args: Any, **kwargs: Any) -> Any:
            events.append('stream')
            return super().request_stream(*args, **kwargs)

        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            events.append('cancel')

    async def handle_stream(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.append('handler')

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__inferred_lifecycle',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        event_stream_handler=handle_stream,
    )

    def infer_tracking_model(model_id: str, ctx: RunContext[object] | None) -> TrackingModel:
        return TrackingModel(events, include_exit_exception=False)

    monkeypatch.setattr(temporal_model, '_infer_model', infer_tracking_model)
    deps = object()
    ctx = RunContext[object](deps=deps, model=TestModel(), usage=RunUsage(), run_id='inferred-lifecycle')
    params = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        model_id='rebuilt',
    )

    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)
    await ActivityEnvironment().run(
        temporal_model.request_stream_activity,
        params,
        deps,  # pyright: ignore[reportArgumentType]
    )
    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity,
        _ModelCancelParams(
            response=ModelResponse(parts=[TextPart('paused')], state='suspended'),
            model_id='rebuilt',
            serialized_run_context=params.serialized_run_context,
            deps=deps,
        ),
    )

    assert events == [
        'enter',
        'request',
        'exit',
        'enter',
        'stream',
        'handler',
        'exit',
        'enter',
        'cancel',
        'exit',
    ]


async def test_temporal_model_activities_use_http_for_responses_websocket(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An activity without an external model owner uses HTTP instead of opening a socket for one request."""
    pytest.importorskip('websockets')
    connect = AsyncMock()
    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', connect)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(responses_reply)) as client:
        responses_model = websocket_model(client)
        temporal_model = TemporalModel(
            responses_model,
            activity_name_prefix='test__responses_websocket',
            activity_config={'start_to_close_timeout': timedelta(seconds=60)},
            deps_type=type(None),
            event_stream_handler=drain_events,
        )
        ctx = RunContext[None](deps=None, model=responses_model, usage=RunUsage(), run_id='responses-websocket')
        params = _RequestParams(
            messages=[ModelRequest.user_text_prompt('hello')],
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
            serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
            model_id=None,
        )
        response = await ActivityEnvironment().run(temporal_model.request_activity, params, None)
        stream_response = await ActivityEnvironment().run(
            temporal_model.request_stream_activity,
            params,
            None,  # pyright: ignore[reportArgumentType]
        )
    assert response.text == stream_response.text == 'from HTTP'
    connect.assert_not_called()


@pytest.mark.parametrize('legacy_payload', [True, False])
@pytest.mark.parametrize('streaming', [True, False])
async def test_temporal_activity_restores_request_telemetry_ids(legacy_payload: bool, streaming: bool) -> None:
    identity = 'mcp.example.test'
    capability = MCP('https://mcp.example.test/private/SENTINEL-path-token', native=True, local=False)
    assert capability.id == identity
    observed_ids: list[set[str]] = []

    def check_parameters(info: AgentInfo) -> None:
        parameters = info.model_request_parameters
        assert parameters._telemetry_mcp_url_ids is not None  # pyright: ignore[reportPrivateUsage]
        observed_ids.append(parameters._telemetry_mcp_url_ids)  # pyright: ignore[reportPrivateUsage]
        assert 'SENTINEL-skill' not in str(model_request_parameters_attributes(parameters, include_content=False))
        attributes = model_request_parameters_attributes(parameters)
        serialized = attributes['model_request_parameters']
        assert isinstance(serialized, str)
        assert json.loads(serialized)['function_tools'][0]['capability_id'] == '[REDACTED]'

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        check_parameters(info)
        return ModelResponse(parts=[TextPart('ok')])

    async def respond_stream(_messages: list[ModelMessage], info: AgentInfo) -> AsyncGenerator[str, None]:
        check_parameters(info)
        yield 'ok'

    async def handle_stream(_ctx: RunContext[object], _stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    model = FunctionModel(respond, stream_function=respond_stream)
    agent = Agent(model, capabilities=[capability])
    temporal_model = TemporalModel(
        model,
        activity_name_prefix='test__request_telemetry_ids',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        event_stream_handler=handle_stream,
        agent=agent,
    )
    deps = object()
    ctx = RunContext[object](deps=deps, model=model, usage=RunUsage())
    params = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name='ping',
                    toolset_id=identity,
                    capability_id=identity,
                    unless_native=f'mcp_server:{identity}',
                )
            ],
            instruction_parts=[
                InstructionPart(
                    'server guidance', id=InstructionId(ToolsetInstructionSource(identity), name='instructions')
                )
            ],
            deferred_capability_ids={identity, 'SENTINEL-skill'},
            _telemetry_mcp_url_ids={identity},
        ),
        telemetry_mcp_url_ids={identity},
        telemetry_content_capability_ids={'SENTINEL-skill'},
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(params, mode='json')
    if legacy_payload:
        wire.pop('telemetry_mcp_url_ids')
    decoded = TypeAdapter(_RequestParams).validate_python(wire)
    if streaming:
        await ActivityEnvironment().run(
            temporal_model.request_stream_activity,
            decoded,
            deps,  # pyright: ignore[reportArgumentType]  # Temporal's activity wrapper erases the deps generic.
        )
    else:
        await ActivityEnvironment().run(temporal_model.request_activity, decoded, deps)

    assert observed_ids == [{identity}]


@pytest.mark.parametrize('streaming', [False, True])
async def test_temporal_model_sends_content_capability_ids_to_the_activity(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    """Not a VCR test: telemetry read inside the activity is what shows whether the ids crossed."""
    observed_ids: list[object] = []

    def check_parameters(info: AgentInfo) -> None:
        attributes = model_request_parameters_attributes(info.model_request_parameters, include_content=False)
        serialized = attributes['model_request_parameters']
        assert isinstance(serialized, str)
        observed_ids.append(json.loads(serialized)['deferred_capability_ids'])

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        check_parameters(info)
        return ModelResponse(parts=[TextPart('ok')])

    async def respond_stream(_messages: list[ModelMessage], info: AgentInfo) -> AsyncGenerator[str, None]:
        check_parameters(info)
        yield 'ok'

    async def handle_stream(_ctx: RunContext[object], _stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    async def execute_activity(*, activity: Callable[..., Any], args: list[Any], **_config: Any) -> Any:
        params, deps = args
        wire = TypeAdapter(_RequestParams).dump_python(params, mode='json')
        return await ActivityEnvironment().run(activity, TypeAdapter(_RequestParams).validate_python(wire), deps)

    model = FunctionModel(respond, stream_function=respond_stream)
    temporal_model = TemporalModel(
        model,
        activity_name_prefix='test__content_capability_ids',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        event_stream_handler=handle_stream,
    )
    monkeypatch.setattr(workflow, 'in_workflow', lambda: True)
    monkeypatch.setattr(temporal_model_module, 'execute_activity', execute_activity)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    parameters = ModelRequestParameters(
        deferred_capability_ids={'SENTINEL-skill'}, _telemetry_content_capability_ids={'SENTINEL-skill'}
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hello')]

    with set_current_run_context(ctx):
        if streaming:
            async with temporal_model.request_stream(messages, None, parameters, ctx):
                pass
        else:
            await temporal_model.request(messages, None, parameters)

    assert observed_ids == [['[REDACTED]']]


async def test_temporal_direct_activity_recovers_url_derived_native_mcp_id() -> None:
    capability = MCP('https://mcp.example.test/private/SENTINEL-path', native=True, local=False)
    assert capability.id is not None
    tool = next(iter(capability.get_native_tools()))
    assert isinstance(tool, MCPServerTool)

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        serialized = model_request_parameters_attributes(info.model_request_parameters)['model_request_parameters']
        assert isinstance(serialized, str)
        assert json.loads(serialized)['native_tools'][0]['id'] == '[REDACTED]'
        return ModelResponse(parts=[TextPart('ok')])

    model = FunctionModel(respond)
    temporal_model = TemporalModel(
        model,
        activity_name_prefix='test__direct_request_telemetry_ids',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
    )
    deps = object()
    ctx = RunContext[object](deps=deps, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(native_tools=[tool]),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
    await ActivityEnvironment().run(
        temporal_model.request_activity, TypeAdapter(_RequestParams).validate_python(wire), deps
    )


@pytest.mark.parametrize('unforced', [False, True])
async def test_temporal_request_activity_keeps_an_unforced_output_tool_choice(
    allow_model_requests: None, unforced: bool
) -> None:
    """A run that found the model rejects a forced `tool_choice` sends the activity's request with `'auto'`.

    The flag crosses the activity boundary only when set, so an unforced run's payload is as it was. A mock transport
    stands in for a cassette, as no provider rejects forcing on demand.
    """
    sent: list[object] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content).get('tool_choice'))
        message = {'role': 'assistant', 'content': 'ok'}
        choice = {'index': 0, 'message': message, 'finish_reason': 'stop'}
        return httpx2.Response(
            200, json={'id': 'c', 'object': 'chat.completion', 'created': 0, 'model': 'm', 'choices': [choice]}
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        model = OpenAIChatModel(
            'llama-4', provider=OpenAIProvider(base_url='http://localhost/v1', api_key='test', http_client=client)
        )
        temporal_model = TemporalModel(
            model,
            activity_name_prefix=f'test__unforced_tool_choice_{unforced}',
            activity_config={'start_to_close_timeout': timedelta(seconds=60)},
            deps_type=object,
        )
        deps = object()
        ctx = RunContext[object](deps=deps, model=model, usage=RunUsage())
        payload = _RequestParams(
            messages=[ModelRequest.user_text_prompt('Fruit?')],
            model_settings=None,
            model_request_parameters=ModelRequestParameters(
                output_mode='tool',
                output_tools=[ToolDefinition(name='final_result', kind='output')],
                allow_text_output=False,
                _unforced_tool_choice=unforced,
            ),
            serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        )
        wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
        assert ('_unforced_tool_choice' in wire['model_request_parameters']) == unforced
        await ActivityEnvironment().run(
            temporal_model.request_activity, TypeAdapter(_RequestParams).validate_python(wire), deps
        )

    assert sent == ['auto' if unforced else 'required']


async def test_temporal_request_activity_declares_stubs_for_another_providers_native_tool_calls(
    allow_model_requests: None,
) -> None:
    """Another provider's native tool calls, prepared in the workflow, still get their stubs in the activity's request.

    The workflow sends them to Nova as function tool calls, which the activity payload carries as plain `ToolCallPart`s,
    and Converse rejects a `toolUse` block on a request without a `toolConfig`. The response is injected at
    `before-send`, as the claim is about the request the activity builds.
    """
    pytest.importorskip('botocore')
    from botocore.awsrequest import AWSPreparedRequest, AWSResponse, HTTPHeaders
    from urllib3 import HTTPResponse

    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    sent: list[dict[str, Any]] = []

    def respond(request: AWSPreparedRequest, **_: object) -> AWSResponse:
        sent.append(json.loads(cast(bytes, request.body)))
        body = {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
            'metrics': {'latencyMs': 1},
        }
        raw = HTTPResponse(body=io.BytesIO(json.dumps(body).encode()), preload_content=False)
        return AWSResponse(request.url, 200, HTTPHeaders(), raw)

    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Search.'),
        ModelResponse(
            parts=[
                NativeToolCallPart('web_search', {'query': 'q'}, tool_call_id='ws_1', provider_name='openai'),
                NativeToolReturnPart('web_search', {'sources': []}, tool_call_id='ws_1', provider_name='openai'),
                TextPart('Found it.'),
            ],
            provider_name='openai',
        ),
        ModelRequest.user_text_prompt('And?'),
    ]
    model = BedrockConverseModel(
        'us.amazon.nova-pro-v1:0',
        provider=BedrockProvider(
            region_name='us-east-1',
            aws_access_key_id='AKIA6666666666666666',
            aws_secret_access_key='6666666666666666666666666666666666666666',
        ),
    )
    # botocore sends the response a `before-send` handler returns instead of the request.
    model.client.meta.events.register_last('before-send.bedrock-runtime', respond)  # pyright: ignore[reportArgumentType]
    temporal_model = TemporalModel(
        model,
        activity_name_prefix='test__history_tool_stubs',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
    )
    deps = object()
    ctx = RunContext[object](deps=deps, model=model, usage=RunUsage())
    params = ModelRequestParameters()
    payload = _RequestParams(
        messages=model.prepare_messages(history, params),
        model_settings=None,
        model_request_parameters=params,
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
    received = TypeAdapter(_RequestParams).validate_python(wire)
    calls = [part for message in received.messages for part in message.parts if isinstance(part, ToolCallPart)]
    assert [type(part) for part in calls] == [ToolCallPart]
    await ActivityEnvironment().run(temporal_model.request_activity, received, deps)

    [body] = sent
    assert body['toolConfig'] == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'web_search',
                        'inputSchema': {'json': {'type': 'object', 'properties': {}}},
                        'description': "Not available in this request. Earlier turns used it; don't call it.",
                    }
                }
            ]
        }
    )


@pytest.mark.parametrize('legacy_payload', [True, False])
@pytest.mark.parametrize('compact', [True, False])
def test_temporal_transport_restores_request_telemetry_ids(compact: bool, legacy_payload: bool) -> None:
    identity = 'mcp.example.test'
    capability = MCP('https://mcp.example.test/private/SENTINEL-path-token', native=True, local=False)
    assert capability.id == identity
    model = TestModel()
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    parameters = ModelRequestParameters(
        function_tools=[ToolDefinition(name='ping', capability_id=identity)],
        deferred_capability_ids={'SENTINEL-skill'},
        _telemetry_mcp_url_ids={identity},
    )
    common: dict[str, Any] = {
        'messages': [ModelRequest.user_text_prompt('hello')],
        'model_settings': None,
        'model_request_parameters': parameters,
        'serialized_run_context': TemporalRunContext.serialize_run_context(ctx),
    }
    agent = Agent(model, name='telemetry_recovery', capabilities=[capability])
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    assert bound_durability.agent is agent
    if compact:
        payload = _CompactMessagesParams(
            **common,
            telemetry_mcp_url_ids={identity},
            telemetry_mcp_url_toolset_ids={identity},
            telemetry_mcp_url_tool_names={'ping'},
            telemetry_content_capability_ids={'SENTINEL-skill'},
            streaming=False,
            instructions=None,
        )
        wire = TypeAdapter(_CompactMessagesParams).dump_python(payload, mode='json')
        if legacy_payload:
            wire.pop('telemetry_mcp_url_ids')
            wire.pop('telemetry_mcp_url_toolset_ids')
            wire.pop('telemetry_mcp_url_tool_names')
            wire.pop('telemetry_content_capability_ids')
        decoded = TypeAdapter(_CompactMessagesParams).validate_python(wire)
        loaded = _CompactMessagesTransport(bound_durability).load((decoded, None), runtime=object())
        restored = loaded.request_context.model_request_parameters
    else:
        payload = _RequestParams(
            **common,
            telemetry_mcp_url_ids={identity},
            telemetry_mcp_url_toolset_ids={identity},
            telemetry_mcp_url_tool_names={'ping'},
            telemetry_content_capability_ids={'SENTINEL-skill'},
        )
        wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
        if legacy_payload:
            wire.pop('telemetry_mcp_url_ids')
            wire.pop('telemetry_mcp_url_toolset_ids')
            wire.pop('telemetry_mcp_url_tool_names')
            wire.pop('telemetry_content_capability_ids')
        decoded = TypeAdapter(_RequestParams).validate_python(wire)
        loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load(
            (decoded, None), runtime=object()
        )
        restored = loaded.model_request_parameters

    assert restored._telemetry_mcp_url_ids == {identity}  # pyright: ignore[reportPrivateUsage]
    assert restored._telemetry_mcp_url_toolset_ids == (set() if legacy_payload else {identity})  # pyright: ignore[reportPrivateUsage]
    assert restored._telemetry_mcp_url_tool_names == (None if legacy_payload else {'ping'})  # pyright: ignore[reportPrivateUsage]
    assert restored._telemetry_content_capability_ids == (set() if legacy_payload else {'SENTINEL-skill'})  # pyright: ignore[reportPrivateUsage]
    assert identity not in str(model_request_parameters_attributes(restored))
    attributes = str(model_request_parameters_attributes(restored, include_content=False))
    assert identity not in attributes
    # A payload from before the field says nothing about which ids come from content.
    assert ('SENTINEL-skill' in attributes) == legacy_payload


@pytest.mark.parametrize('derived_id', [True, False])
def test_temporal_legacy_payload_recovers_dynamic_native_mcp_id(derived_id: bool) -> None:
    url = 'https://mcp.example.test/private/SENTINEL-path-token'
    identity = 'mcp.example.test' if derived_id else 'chosen-id'
    model = TestModel()
    agent = Agent(
        model,
        name='telemetry_recovery',
        capabilities=[DynamicCapability(lambda _ctx: MCP(url, native=True, local=False), id='dynamic-mcp')],
    )
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(native_tools=[MCPServerTool(id=identity, url=url)]),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    decoded = TypeAdapter(_RequestParams).validate_python(TypeAdapter(_RequestParams).dump_python(payload, mode='json'))
    loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load((decoded, None), runtime=object())
    parameters = loaded.model_request_parameters

    assert parameters._telemetry_mcp_url_ids == ({identity} if derived_id else set())  # pyright: ignore[reportPrivateUsage]
    serialized = model_request_parameters_attributes(parameters)['model_request_parameters']
    assert isinstance(serialized, str)
    assert 'SENTINEL-path-token' not in serialized
    assert json.loads(serialized)['native_tools'][0]['id'] == ('[REDACTED]' if derived_id else identity)


@pytest.mark.parametrize('derived_id', [True, False])
def test_temporal_legacy_payload_recovers_dynamic_local_mcp_capability_id(derived_id: bool) -> None:
    url = 'https://mcp.example.test/private/SENTINEL-path-token'
    capability = MCP(url, native=False, local=True, id=None if derived_id else 'chosen-id')
    assert capability.id is not None
    model = TestModel()
    agent = Agent(
        model,
        name='telemetry_recovery',
        capabilities=[DynamicCapability(lambda _ctx: capability, id='dynamic-mcp')],
    )
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name='ping',
                    toolset_id=capability.id,
                    capability_id=capability.id,
                    metadata={'meta': None, 'annotations': None, 'task': False},
                )
            ]
        ),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
    decoded = TypeAdapter(_RequestParams).validate_python(wire)
    loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load((decoded, None), runtime=object())
    serialized = model_request_parameters_attributes(loaded.model_request_parameters)['model_request_parameters']

    assert isinstance(serialized, str)
    assert 'SENTINEL-path-token' not in serialized
    assert json.loads(serialized)['function_tools'][0]['capability_id'] == '[REDACTED]'
    assert json.loads(serialized)['function_tools'][0]['toolset_id'] == '[REDACTED]'


def test_temporal_legacy_payload_preserves_non_mcp_dynamic_id() -> None:
    model = TestModel()
    agent = Agent(
        model,
        name='telemetry_recovery',
        capabilities=[DynamicCapability(lambda _ctx: Capability(id='chosen-id'), id='dynamic-capability')],
    )
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[ToolDefinition(name='ping', toolset_id='chosen-id', capability_id='chosen-id')]
        ),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
    decoded = TypeAdapter(_RequestParams).validate_python(wire)
    loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load((decoded, None), runtime=object())
    serialized = model_request_parameters_attributes(loaded.model_request_parameters)['model_request_parameters']

    assert isinstance(serialized, str)
    assert json.loads(serialized)['function_tools'][0]['capability_id'] == 'chosen-id'
    assert json.loads(serialized)['function_tools'][0]['toolset_id'] == 'chosen-id'


@pytest.mark.parametrize('strategy', ['generated_native', 'provided_native', 'factory_native', 'local_only'])
def test_temporal_legacy_payload_classifies_static_explicit_mcp_id_matching_url(strategy: str) -> None:
    url = 'https://mcp.example.test/private/SENTINEL-path-token'
    identity = 'mcp.example.test'
    model = TestModel()
    if strategy == 'provided_native':
        capability = MCP(native=MCPServerTool(id=identity, url=url), local=False)
    elif strategy == 'generated_native':
        capability = MCP(url, native=True, local=False, id=identity)
    elif strategy == 'factory_native':
        capability = MCP(url, native=lambda _ctx: MCPServerTool(id=identity, url=url), local=False, id=identity)
    else:
        capability = MCP(url, native=False, local=True, id=identity)
    agent = Agent(model, name='telemetry_recovery', capabilities=[capability])
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(native_tools=[MCPServerTool(id=identity, url=url)]),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    decoded = TypeAdapter(_RequestParams).validate_python(TypeAdapter(_RequestParams).dump_python(payload, mode='json'))
    loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load((decoded, None), runtime=object())
    parameters = loaded.model_request_parameters

    assert parameters._telemetry_mcp_url_ids == ({identity} if strategy == 'local_only' else set())  # pyright: ignore[reportPrivateUsage]
    serialized = model_request_parameters_attributes(parameters)['model_request_parameters']
    assert isinstance(serialized, str)
    assert 'SENTINEL-path-token' not in json.loads(serialized)['native_tools'][0]['url']
    assert json.loads(serialized)['native_tools'][0]['id'] == ('[REDACTED]' if strategy == 'local_only' else identity)


def test_temporal_legacy_payload_recovers_run_override_native_mcp_id() -> None:
    url = 'https://mcp.example.test/private/SENTINEL-path-token'
    capability = MCP(url, native=True, local=False)
    assert capability.id is not None
    tool = next(iter(capability.get_native_tools()))
    assert isinstance(tool, MCPServerTool)
    model = TestModel()
    agent = Agent(model, name='telemetry_recovery')
    bound_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(agent)
    assert isinstance(bound_durability, TemporalDurability)
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    payload = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(native_tools=[tool]),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )
    wire = TypeAdapter(_RequestParams).dump_python(payload, mode='json')
    assert '_telemetry_url_derived_id' not in str(wire)
    decoded = TypeAdapter(_RequestParams).validate_python(wire)
    loaded = _ModelRequestTransport(bound_durability, result_type=ModelResponse).load((decoded, None), runtime=object())
    parameters = loaded.model_request_parameters

    assert parameters._telemetry_mcp_url_ids == {capability.id}  # pyright: ignore[reportPrivateUsage]
    serialized = model_request_parameters_attributes(parameters)['model_request_parameters']
    assert isinstance(serialized, str)
    assert json.loads(serialized)['native_tools'][0]['id'] == '[REDACTED]'


async def test_temporal_activity_does_not_manage_registered_models() -> None:
    class TrackingModel(LifecycleTrackingModel):
        def request_stream(self, *args: Any, **kwargs: Any) -> Any:
            self.events.append('stream')
            return super().request_stream(*args, **kwargs)

        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            self.events.append('cancel')

    async def handle_stream(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        pass

    events: list[str] = []
    default = TrackingModel(events, include_exit_exception=False, custom_output_text='default')
    registered = TrackingModel(events, include_exit_exception=False, custom_output_text='registered')
    temporal_model = TemporalModel(
        default,
        activity_name_prefix='test__registered_lifecycle',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        models={'registered': registered},
        event_stream_handler=handle_stream,
    )
    deps = object()
    ctx = RunContext[object](deps=deps, model=default, usage=RunUsage(), run_id='registered-lifecycle')
    params = _RequestParams(
        messages=[ModelRequest.user_text_prompt('hello')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
    )

    # A `model_id` of `None` resolves to the agent default, which is registered too, so it must not
    # be entered either.
    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)
    assert events == ['request']

    events = []
    default.events = events
    registered.events = events
    params.model_id = 'registered'
    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)
    assert events == ['request']

    events = []
    registered.events = events
    await ActivityEnvironment().run(
        temporal_model.request_stream_activity,
        params,
        deps,  # pyright: ignore[reportArgumentType]
    )
    assert events == ['stream']

    events = []
    registered.events = events
    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity,
        _ModelCancelParams(
            response=ModelResponse(parts=[TextPart('paused')], state='suspended'),
            model_id='registered',
            serialized_run_context=params.serialized_run_context,
            deps=deps,
        ),
    )
    assert events == ['cancel']


async def test_temporal_model_cancel_suspended_response_outside_workflow():
    """`TemporalModel.cancel_suspended_response()` falls back to the wrapped model outside a workflow.

    Inside a workflow it runs the provider teardown in the `model_cancel_suspended_response` activity
    (registered in `temporal_activities`) so the raw HTTP call never runs in the workflow sandbox;
    outside a workflow it delegates straight to the wrapped model.
    """
    cancelled: list[ModelResponse] = []

    class RecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            cancelled.append(response)

    temporal_model = TemporalModel(
        RecordingModel(),
        activity_name_prefix='test__direct_cancel',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # The cancel activity is registered alongside the request activities.
    assert [
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in temporal_model.temporal_activities
    ] == snapshot(
        [
            'test__direct_cancel__model_request',
            'test__direct_cancel__model_request_stream',
            'test__direct_cancel__model_cancel_suspended_response',
        ]
    )

    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    await temporal_model.cancel_suspended_response(response)
    assert cancelled == [response]


async def test_temporal_cancel_activity_cancels_as_the_runs_user():
    """The cancel activity binds the serialized run's `user_id`, as the request activities do, so a cancel sent
    through the Gateway carries the end user; a payload without a run context has no user."""
    seen: list[str | None] = []
    recorder: Agent[object, str] = Agent(TestModel(), name='recorder')

    @recorder.instructions
    def record(ctx: RunContext[object]) -> str:
        seen.append(ctx.user_id)
        return ''

    class RecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            # A run started while cancelling inherits the user the activity bound.
            await recorder.run('while cancelling')

    temporal_model = TemporalModel(
        RecordingModel(),
        activity_name_prefix='test__cancel_user_id',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='cancel-user', user_id='u-1')
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')

    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity,
        _ModelCancelParams(response=response, serialized_run_context=TemporalRunContext.serialize_run_context(ctx)),
    )
    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity, _ModelCancelParams(response=response)
    )

    assert seen == ['u-1', None]


@dataclass
class CancelTenantDeps:
    tenant_id: str


factory_cancel_calls: list[tuple[CancelTenantDeps, str]] = []

factory_cancelled_responses: list[ModelResponse] = []


def cancel_provider_factory(ctx: RunContext[object], provider_name: str) -> Any:
    assert isinstance(ctx.deps, CancelTenantDeps)
    factory_cancel_calls.append((ctx.deps, provider_name))
    return object()


class FactoryCancelRecordingModel(TestModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        factory_cancelled_responses.append(response)


factory_cancel_temporal_model = TemporalModel(
    TestModel(),
    activity_name_prefix='test__factory_cancel',
    activity_config=BASE_ACTIVITY_CONFIG,
    deps_type=CancelTenantDeps,
    provider_factory=cancel_provider_factory,
)


@workflow.defn
class FactoryCancelWorkflow:
    @workflow.run
    async def run(self, response: ModelResponse) -> None:
        deps = CancelTenantDeps(tenant_id='tenant-a')
        ctx = RunContext[CancelTenantDeps](deps=deps, model=TestModel(), usage=RunUsage(), run_id='factory-cancel')
        await execute_temporal_activity(
            activity=factory_cancel_temporal_model.cancel_suspended_response_activity,
            args=[
                _ModelCancelParams(
                    response=response,
                    model_id='runtime-provider:model',
                    serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
                    deps=deps,
                )
            ],
            **BASE_ACTIVITY_CONFIG,
        )


async def test_temporal_model_cancel_suspended_response_uses_provider_factory(client: Client) -> None:
    """A real worker preserves structured deps used to select the cancellation client."""
    factory_cancel_calls.clear()
    factory_cancelled_responses.clear()
    factory_model = FactoryCancelRecordingModel()

    def infer_runtime_model(model_id: str, provider_factory: Callable[[str], object] | None = None):
        assert provider_factory is not None
        provider_factory('runtime-provider')
        return factory_model

    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    with patch('pydantic_ai.durable_exec.temporal._model.models.infer_model', side_effect=infer_runtime_model):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[FactoryCancelWorkflow],
            activities=factory_cancel_temporal_model.temporal_activities,
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            await client.execute_workflow(
                FactoryCancelWorkflow.run,
                args=[response],
                id=f'{FactoryCancelWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )

    assert factory_cancel_calls == [(CancelTenantDeps(tenant_id='tenant-a'), 'runtime-provider')]
    assert factory_cancelled_responses == [response]


async def test_temporal_model_cancel_suspended_response_accepts_legacy_payload() -> None:
    """An old cancel payload keeps the environment-inference behavior."""
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    params = TypeAdapter(_ModelCancelParams).validate_python(
        {'response': response, 'model_id': 'runtime-provider:model'}
    )
    assert params.serialized_run_context is None
    assert params.deps is None

    cancelled: list[ModelResponse] = []

    class RecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            cancelled.append(response)

    environment_model = RecordingModel()

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__legacy_cancel',
        activity_config=BASE_ACTIVITY_CONFIG,
        deps_type=str,
        provider_factory=Mock(),
    )
    with patch('pydantic_ai.durable_exec.temporal._model.models.infer_model', return_value=environment_model) as infer:
        await ActivityEnvironment().run(temporal_model.cancel_suspended_response_activity, params)

    infer.assert_called_once_with('runtime-provider:model')
    assert cancelled == [response]


async def test_temporal_model_cancel_suspended_response_installs_the_current_run_context() -> None:
    """The `TemporalAgent` cancel activity makes the rebuilt run context current, and none for a payload without one."""
    seen: list[str | None] = []

    class ContextRecordingModel(TestModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            ctx = get_current_run_context()
            seen.append(None if ctx is None else ctx.run_id)

    temporal_model = TemporalModel(
        ContextRecordingModel(),
        activity_name_prefix='test__cancel_run_context',
        activity_config=BASE_ACTIVITY_CONFIG,
        deps_type=type(None),
    )
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='the-run')

    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity,
        _ModelCancelParams(response=response, serialized_run_context=TemporalRunContext.serialize_run_context(ctx)),
    )
    await ActivityEnvironment().run(
        temporal_model.cancel_suspended_response_activity, _ModelCancelParams(response=response)
    )

    assert seen == ['the-run', None]
    assert get_current_run_context() is None


# Module-level so the `@workflow.defn` below can bind to it (mirrors `simple_temporal_agent`). The
# activity records into this list; since activities always run outside the workflow sandbox in the
# worker process, the workflow can dispatch the teardown while the assertion still observes it here.
model_cancel_calls: list[ModelResponse] = []


class CancelRecordingModel(TestModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        model_cancel_calls.append(response)


cancel_temporal_model = TemporalModel(
    CancelRecordingModel(),
    activity_name_prefix='cancel_suspended',
    activity_config=BASE_ACTIVITY_CONFIG,
    deps_type=type(None),
)


@workflow.defn
class CancelSuspendedResponseWorkflow:
    @workflow.run
    async def run(self, response: ModelResponse) -> None:
        # In-workflow, `cancel_suspended_response` must dispatch the provider teardown to the
        # `model_cancel_suspended_response` activity rather than make the raw HTTP call in the sandbox.
        await cancel_temporal_model.cancel_suspended_response(response)


replay_legacy_cancel_payload = True


@workflow.defn
class CancelSuspendedResponseReplayWorkflow:
    @workflow.run
    async def run(self, response: ModelResponse) -> None:
        params = _ModelCancelParams(response=response)
        if not replay_legacy_cancel_payload:
            ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='cancel-replay')
            params.serialized_run_context = TemporalRunContext.serialize_run_context(ctx)
            params.deps = ctx.deps
        await execute_temporal_activity(
            activity=cancel_temporal_model.cancel_suspended_response_activity,
            args=[params],
            **BASE_ACTIVITY_CONFIG,
        )


async def test_temporal_model_cancel_suspended_response_in_workflow(client: Client):
    """Inside a workflow, `cancel_suspended_response` tears the server-side job down via an activity.

    Counterpart to `test_temporal_model_cancel_suspended_response_outside_workflow`: it drives the
    in-workflow override -> `workflow.execute_activity` -> activity-body path end to end, proving the
    wrapped model's cancel actually runs and that the `ModelResponse` argument survives serialization
    across both the workflow and activity boundaries.
    """
    model_cancel_calls.clear()
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CancelSuspendedResponseWorkflow],
        activities=cancel_temporal_model.temporal_activities,
    ):
        await client.execute_workflow(
            CancelSuspendedResponseWorkflow.run,
            args=[response],
            id=CancelSuspendedResponseWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    # The teardown ran in the activity worker against the wrapped model, with the response faithfully
    # round-tripped through both serialization boundaries.
    assert model_cancel_calls == [response]


async def test_temporal_model_cancel_suspended_response_replays_legacy_history(client: Client) -> None:
    """A history recorded with the old cancel payload replays with the one-argument command intact."""
    global replay_legacy_cancel_payload

    replay_legacy_cancel_payload = True
    response = ModelResponse(parts=[TextPart('paused')], state='suspended')
    workflow_id = f'{CancelSuspendedResponseReplayWorkflow.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CancelSuspendedResponseReplayWorkflow],
        activities=cancel_temporal_model.temporal_activities,
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        await client.execute_workflow(
            CancelSuspendedResponseReplayWorkflow.run,
            args=[response],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    replay_legacy_cancel_payload = False
    try:
        await Replayer(
            workflows=[CancelSuspendedResponseReplayWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=pydantic_data_converter,
        ).replay_workflow(history)
    finally:
        replay_legacy_cancel_payload = True


async def test_temporal_model_request_stream_outside_workflow():
    """Test that TemporalModel.request_stream() falls back to wrapped model outside a workflow.

    When TemporalModel.request_stream() is called directly (not through TemporalAgent.run())
    and not inside a Temporal workflow, it should delegate to the wrapped model's request_stream method.
    """
    test_model = TestModel(custom_output_text='Direct stream response')

    temporal_model = TemporalModel(
        test_model,
        activity_name_prefix='test__direct_stream',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # Call request_stream() directly - outside a workflow, this should fall back to super().request_stream()
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('Hello')]
    async with temporal_model.request_stream(
        messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            native_tools=[],
            output_mode='text',
            allow_text_output=True,
            output_tools=[],
            output_object=None,
        ),
    ) as stream:
        # Consume the stream
        async for _ in stream:
            pass

        # Get the final response
        response = stream.get()

    # Verify response comes from the wrapped TestModel
    assert any(isinstance(part, TextPart) and part.content == 'Direct stream response' for part in response.parts)


class CustomPydanticPayloadConverter(PydanticPayloadConverter):
    """A custom payload converter that inherits from PydanticPayloadConverter."""

    pass


class CustomPayloadConverter(DefaultPayloadConverter):
    """A custom payload converter that does not inherit from PydanticPayloadConverter."""

    pass


class MockPayloadCodec(PayloadCodec):
    """A mock payload codec for testing (simulates encryption codec)."""

    async def encode(
        self, payloads: Sequence[temporalio.api.common.v1.Payload]
    ) -> list[temporalio.api.common.v1.Payload]:  # pragma: no cover
        return list(payloads)

    async def decode(
        self, payloads: Sequence[temporalio.api.common.v1.Payload]
    ) -> list[temporalio.api.common.v1.Payload]:  # pragma: no cover
        return list(payloads)


async def test_pydantic_ai_payload_converter_builds_type_adapter_once() -> None:
    """Repeated decoding reuses one adapter instead of rebuilding it for every payload."""
    temporal_payload_converter._type_adapters.clear()  # pyright: ignore[reportPrivateUsage]
    converter = DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    payloads = await converter.encode(['result'])

    with patch.object(
        temporal_payload_converter, 'TypeAdapter', wraps=temporal_payload_converter.TypeAdapter
    ) as type_adapter:
        for _ in range(5):
            assert await converter.decode(payloads, [str]) == ['result']

    assert type_adapter.call_count == 1


async def test_pydantic_ai_payload_converter_reuses_adapters_for_many_hints() -> None:
    """Cyclic access over 129 distinct hints does not rebuild adapters after warmup."""
    temporal_payload_converter._type_adapters.clear()  # pyright: ignore[reportPrivateUsage]
    hints = [type(f'Result{i}', (BaseModel,), {'__annotations__': {'v': int}}) for i in range(129)]

    for hint in hints:
        temporal_payload_converter.type_adapter(hint)

    with patch.object(
        temporal_payload_converter, 'TypeAdapter', wraps=temporal_payload_converter.TypeAdapter
    ) as type_adapter:
        for _ in range(3):
            for hint in hints:
                temporal_payload_converter.type_adapter(hint)

    assert type_adapter.call_count == 0


async def test_pydantic_ai_payload_converter_keeps_only_the_newest_registry_version() -> None:
    """A registration replaces a hint's adapter instead of adding one, so memory doesn't grow with registrations.

    Not a VCR test: it inspects the in-memory adapter cache, with no provider request.
    """
    temporal_payload_converter._type_adapters.clear()  # pyright: ignore[reportPrivateUsage]
    tags = [f'temporal_registration_{i}' for i in range(3)]
    try:
        for tag in tags:
            temporal_payload_converter.type_adapter(AgentStreamEvent)

            @dataclass
            class RegisteredEvent(CustomEvent, name=tag):
                pass

            assert CUSTOM_EVENT_TYPES[tag] is RegisteredEvent

        adapter = temporal_payload_converter.type_adapter(AgentStreamEvent)
        assert temporal_payload_converter._type_adapters == {  # pyright: ignore[reportPrivateUsage]
            AgentStreamEvent: (event_registry_version(), adapter)
        }
    finally:
        for tag in tags:
            CUSTOM_EVENT_TYPES.pop(tag, None)


async def test_pydantic_ai_payload_converter_separates_type_hints() -> None:
    """Different hints use distinct adapters and preserve their respective output types."""
    temporal_payload_converter._type_adapters.clear()  # pyright: ignore[reportPrivateUsage]
    converter = DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    str_payloads = await converter.encode(['1'])
    int_payloads = await converter.encode([1])

    with patch.object(
        temporal_payload_converter, 'TypeAdapter', wraps=temporal_payload_converter.TypeAdapter
    ) as type_adapter:
        assert await converter.decode(str_payloads, [str]) == ['1']
        assert await converter.decode(int_payloads, [int]) == [1]

    assert type_adapter.call_count == 2


async def test_pydantic_ai_payload_converter_accepts_unhashable_type_hint() -> None:
    """Unhashable Pydantic-compatible hints are built uncached rather than rejected."""
    converter = DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    payloads = await converter.encode([1])
    unhashable_hint = Annotated[int, []]

    with patch.object(
        temporal_payload_converter, 'TypeAdapter', wraps=temporal_payload_converter.TypeAdapter
    ) as type_adapter:
        assert await converter.decode(payloads, [unhashable_hint]) == [1]  # pyright: ignore[reportArgumentType]
        assert await converter.decode(payloads, [unhashable_hint]) == [1]  # pyright: ignore[reportArgumentType]

    assert type_adapter.call_count == 2


@pytest.mark.parametrize(
    'value',
    [
        {'metadata': {'reason': 'review'}, 'kind': 'approval_required'},
        {'metadata': {'reason': 'later'}, 'kind': 'call_deferred'},
        {'message': 'retry this', 'kind': 'model_retry'},
        {'result': 'result', 'kind': 'tool_return'},
        {'result': {'kind': 'tool-return', 'value': 1}, 'kind': 'tool_content_result'},
        {'message': 'failed', 'kind': 'tool_failed'},
    ],
)
async def test_pydantic_ai_payload_converter_matches_stock_for_call_tool_result(value: dict[str, Any]) -> None:
    """Every `CallToolResult` variant round-trips identically through stock and memoized converters."""
    stock_payloads = await pydantic_data_converter.encode([value])
    stock_result = await pydantic_data_converter.decode(stock_payloads, [CallToolResult])  # pyright: ignore[reportArgumentType]

    converter = DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    memoized_payloads = await converter.encode([value])
    memoized_result = await converter.decode(memoized_payloads, [CallToolResult])  # pyright: ignore[reportArgumentType]

    assert memoized_payloads == stock_payloads
    assert memoized_result == stock_result


def test_pydantic_ai_plugin_no_converter_uses_memoizing_converter() -> None:
    """When no converter is provided, `PydanticAIPlugin` uses its memoizing converter."""
    plugin = PydanticAIPlugin()
    # Create a minimal config without data_converter
    config: dict[str, Any] = {}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter


def test_pydantic_ai_plugin_passes_pydantic_monty_through_sandbox() -> None:
    runner = SandboxedWorkflowRunner()
    config: dict[str, Any] = {'workflow_runner': runner}

    result = PydanticAIPlugin().configure_worker(config)  # type: ignore[arg-type]

    assert 'workflow_runner' in result
    configured_runner = result['workflow_runner']
    assert isinstance(configured_runner, SandboxedWorkflowRunner)
    assert 'pydantic_monty' in configured_runner.restrictions.passthrough_modules


async def test_pydantic_ai_plugin_runs_workflow_in_sandbox(temporal_target: str) -> None:
    client = await Client.connect(temporal_target)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PydanticAIPluginSandboxWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(),
    ):
        result = await client.execute_workflow(
            PydanticAIPluginSandboxWorkflow.run,
            id=f'{PydanticAIPluginSandboxWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert result == 'sandboxed'


def test_pydantic_ai_plugin_with_stock_pydantic_payload_converter_upgraded() -> None:
    """The exact stock `PydanticPayloadConverter` is upgraded to the memoizing converter."""
    plugin = PydanticAIPlugin()
    codec = MockPayloadCodec()
    converter = DataConverter(payload_converter_class=PydanticPayloadConverter, payload_codec=codec)
    config: dict[str, Any] = {'data_converter': converter}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'] is not converter
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter
    assert result['data_converter'].payload_codec is codec
    assert result['data_converter'].failure_converter_class is converter.failure_converter_class


def test_pydantic_ai_plugin_with_custom_pydantic_subclass_unchanged() -> None:
    """When converter uses a subclass of PydanticPayloadConverter, return it unchanged (no warning)."""
    plugin = PydanticAIPlugin()
    converter = DataConverter(payload_converter_class=CustomPydanticPayloadConverter)
    config: dict[str, Any] = {'data_converter': converter}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'] is converter
    assert result['data_converter'].payload_converter_class is CustomPydanticPayloadConverter


def test_pydantic_ai_plugin_with_default_payload_converter_replaced() -> None:
    """When converter uses DefaultPayloadConverter, replace payload_converter_class without warning."""
    plugin = PydanticAIPlugin()
    converter = DataConverter(payload_converter_class=DefaultPayloadConverter)
    config: dict[str, Any] = {'data_converter': converter}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'] is not converter
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter


def test_pydantic_ai_plugin_preserves_custom_payload_codec() -> None:
    """When converter has a custom payload_codec, preserve it while replacing payload_converter_class."""
    plugin = PydanticAIPlugin()
    codec = MockPayloadCodec()
    converter = DataConverter(
        payload_converter_class=DefaultPayloadConverter,
        payload_codec=codec,
    )
    config: dict[str, Any] = {'data_converter': converter}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'] is not converter
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter
    assert result['data_converter'].payload_codec is codec
    assert result['data_converter'].failure_converter_class is converter.failure_converter_class


def test_pydantic_ai_plugin_preserves_external_storage() -> None:
    """A user's Temporal external storage config survives the payload converter swap.

    The Temporal docs point large-payload users at `external_storage`, so this has to keep working.
    """

    class MockStorageDriver(StorageDriver):
        def name(self) -> str:
            return 'mock'

        async def store(self, context: Any, payloads: Any) -> Any:
            raise NotImplementedError

        async def retrieve(self, context: Any, claims: Any) -> Any:
            raise NotImplementedError

    external_storage = ExternalStorage(drivers=[MockStorageDriver()])
    plugin = PydanticAIPlugin()
    converter = DataConverter(
        payload_converter_class=DefaultPayloadConverter,
        external_storage=external_storage,
    )
    config: dict[str, Any] = {'data_converter': converter}
    result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter
    assert result['data_converter'].external_storage is external_storage


def test_pydantic_ai_plugin_with_non_pydantic_converter_warns() -> None:
    """When converter uses a non-Pydantic payload converter, warn and replace."""
    plugin = PydanticAIPlugin()
    converter = DataConverter(payload_converter_class=CustomPayloadConverter)
    config: dict[str, Any] = {'data_converter': converter}
    with pytest.warns(
        UserWarning,
        match='A non-Pydantic Temporal payload converter was used which has been replaced with '
        '`PydanticAIPayloadConverter`',
    ):
        result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter


def test_pydantic_ai_plugin_with_non_pydantic_converter_preserves_codec() -> None:
    """When converter uses a non-Pydantic payload converter with custom codec, warn but preserve codec."""
    plugin = PydanticAIPlugin()
    codec = MockPayloadCodec()
    converter = DataConverter(
        payload_converter_class=CustomPayloadConverter,
        payload_codec=codec,
    )
    config: dict[str, Any] = {'data_converter': converter}
    with pytest.warns(UserWarning):
        result = plugin.configure_client(config)  # type: ignore[arg-type]
    assert result['data_converter'].payload_converter_class is PydanticAIPayloadConverter
    assert result['data_converter'].payload_codec is codec


def test_temporal_model_profile_with_no_provider_prefix() -> None:
    """Test TemporalModel uses DEFAULT_PROFILE when model string has no inferable provider."""

    default_model = TestModel(custom_output_text='default')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__no_provider_prefix',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # A model string without a provider prefix that can't be inferred returns DEFAULT_PROFILE
    with temporal_model.using_model('some-random-model'):
        assert temporal_model.profile is DEFAULT_PROFILE


def test_temporal_model_profile_with_unknown_provider() -> None:
    """Test TemporalModel uses DEFAULT_PROFILE when provider is unknown."""

    default_model = TestModel(custom_output_text='default')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__unknown_provider',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    # An unknown provider should return DEFAULT_PROFILE
    with temporal_model.using_model('unknown-provider:some-model'):
        assert temporal_model.profile is DEFAULT_PROFILE


@pytest.mark.parametrize(
    'model_id',
    [
        'openai:gpt-5',
        'gateway/openai:gpt-5',
    ],
)
def test_temporal_model_prepare_request_with_unregistered_model_string(model_id: str) -> None:
    """Test prepare_request uses inferred profile for unregistered model strings.

    Verifies that the OpenAI json_schema_transformer is applied to function tool
    schemas (adding additionalProperties: false) when using an OpenAI model string,
    both directly and via gateway/.
    """
    default_model = TestModel(custom_output_text='default')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__prepare_request_unregistered',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    tool_def = ToolDefinition(
        name='my_tool',
        description='A test tool',
        parameters_json_schema={
            'type': 'object',
            'properties': {'x': {'type': 'integer'}},
            'required': ['x'],
        },
    )

    model_request_params = ModelRequestParameters(
        function_tools=[tool_def],
        native_tools=[],
        output_mode='text',
        allow_text_output=True,
        output_tools=[],
        output_object=None,
    )

    # With an unregistered model string, prepare_request should use the inferred
    # profile's json_schema_transformer (OpenAI adds additionalProperties: false)
    with temporal_model.using_model(model_id):
        _, params = temporal_model.prepare_request(None, model_request_params)
        assert params.output_mode == 'text'
        assert len(params.function_tools) == 1
        assert params.function_tools[0].parameters_json_schema['additionalProperties'] is False


def test_temporal_model_prepare_messages_with_unregistered_model_string() -> None:
    """`prepare_messages` defers preparation for unregistered model strings.

    The temporal wrapper has no concrete `Model` instance to delegate to in the workflow,
    so the activity performs the single authoritative pass after resolving it.
    """
    default_model = TestModel(custom_output_text='default')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__prepare_messages_unregistered',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
    )

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='hi')])]
    with temporal_model.using_model('openai:gpt-5'):
        prepared = temporal_model.prepare_messages(messages)
    assert prepared == messages


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_temporal_model_runtime_provider_prepares_messages_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered model string is prepared only after its concrete profile is known."""

    def provider_factory(_ctx: RunContext[object], _provider_name: str) -> AnthropicProvider:
        return AnthropicProvider(api_key='test-api-key')

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__runtime_provider_prepare_messages_once',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        provider_factory=provider_factory,
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('leading'), UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('answer')]),
        ModelRequest(parts=[SystemPromptPart('mid'), UserPromptPart('second')]),
    ]

    def infer_unsupported_profile(_model_id: str) -> ModelProfile:
        return DEFAULT_PROFILE

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._model.infer_model_profile', infer_unsupported_profile)
    with temporal_model.using_model('anthropic:claude-opus-5'):
        prepared_messages = temporal_model.prepare_messages(messages)

    received_messages: list[list[ModelMessage]] = []

    async def request(
        _model: AnthropicModel,
        activity_messages: list[ModelMessage],
        _model_settings: ModelSettings | None,
        _model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        received_messages.append(activity_messages)
        return ModelResponse(parts=[TextPart('done')])

    monkeypatch.setattr(AnthropicModel, 'request', request)
    deps = object()
    ctx = RunContext[object](deps=deps, model=TestModel(), usage=RunUsage(), run_id='runtime-provider')
    params = _RequestParams(
        messages=prepared_messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        model_id='anthropic:claude-opus-5',
    )
    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)

    assert received_messages == [messages]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_temporal_model_runtime_provider_reprepares_messages(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """The activity applies the concrete provider's profile before sending serialized history."""

    def provider_factory(_ctx: RunContext[object], _provider_name: str) -> AnthropicProvider:
        return _NoInlineSystemAnthropicProvider(api_key='test-api-key')

    async def event_stream_handler(
        _ctx: RunContext[object], _streamed_response: AsyncIterable[AgentStreamEvent]
    ) -> None:
        pass

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix=f'test__runtime_provider_reprepare_{stream}',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        provider_factory=provider_factory,
        event_stream_handler=event_stream_handler,
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('leading'), UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('answer')]),
        ModelRequest(parts=[SystemPromptPart('mid'), UserPromptPart('second')]),
    ]
    with temporal_model.using_model('anthropic:claude-opus-5'):
        prepared_messages = temporal_model.prepare_messages(messages)
    assert prepared_messages == messages

    rendered_requests: list[dict[str, Any]] = []

    async def render(
        model: AnthropicModel,
        activity_messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        assert model_settings is None
        anthropic_settings: AnthropicModelSettings = {}
        system_prompt, anthropic_messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
            activity_messages,
            model_request_parameters,
            anthropic_settings,
        )
        rendered_requests.append({'system': system_prompt, 'messages': anthropic_messages})
        return ModelResponse(parts=[TextPart('done')])

    if stream:

        @asynccontextmanager
        async def request_stream(
            model: AnthropicModel,
            activity_messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[object] | None = None,
        ) -> AsyncGenerator[CompletedStreamedResponse]:
            del run_context
            response = await render(model, activity_messages, model_settings, model_request_parameters)
            yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters)

        monkeypatch.setattr(AnthropicModel, 'request_stream', request_stream)
    else:
        monkeypatch.setattr(AnthropicModel, 'request', render)

    deps = object()
    ctx = RunContext[object](deps=deps, model=TestModel(), usage=RunUsage(), run_id='runtime-provider')
    params = _RequestParams(
        messages=prepared_messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        model_id='anthropic:claude-opus-5',
    )
    if stream:
        await ActivityEnvironment().run(
            temporal_model.request_stream_activity,
            params,
            deps,  # pyright: ignore[reportArgumentType]
        )
    else:
        await ActivityEnvironment().run(temporal_model.request_activity, params, deps)

    # The provider's profile has no mid-conversation system messages, so the system prompt also says what `<system>`
    # means.
    assert rendered_requests == snapshot(
        [
            {
                'system': f'{lookalike_note_announcement(system_role=False)}\n\nleading',
                'messages': [
                    {'role': 'user', 'content': [{'text': 'first', 'type': 'text'}]},
                    {'role': 'assistant', 'content': [{'text': 'answer', 'type': 'text'}]},
                    {
                        'role': 'user',
                        'content': [
                            {'text': '<system>mid</system>', 'type': 'text'},
                            {'text': 'second', 'type': 'text'},
                        ],
                    },
                ],
            }
        ]
    )


@pytest.mark.parametrize(
    'setting, standing_prompt',
    [
        # Both put the announcement ahead of the standing prompt: `'when_needed'` here because of the mid-conversation
        # prompt, `'always'` because there is a standing prompt.
        pytest.param(None, ['<announcement>', 'leading'], id='default'),
        pytest.param('always', ['<announcement>', 'leading'], id='always'),
        pytest.param('never', ['leading'], id='never'),
    ],
)
def test_temporal_model_reprepare_applies_the_framing_announcement_setting(
    setting: str | None, standing_prompt: list[str]
) -> None:
    """The activity's re-prepare restores `framing_announcement` from the request's settings.

    The private parameter field that carries it to `prepare_messages` isn't serialized, so without that the activity
    would prepare with the profile's default, `'when_needed'`, whatever the run asked for.
    """

    class AnnouncingFunctionModel(FunctionModel):
        _announces_lookalike_notes = True

    concrete = AnnouncingFunctionModel(
        lambda _messages, _info: ModelResponse(parts=[TextPart('ok')]),
        profile=ModelProfile(supports_inline_system_prompts=False),
    )
    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__reprepare_framing_announcement',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
    )
    params = _RequestParams(
        messages=[
            ModelRequest(parts=[SystemPromptPart('leading'), UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('mid'), UserPromptPart('second')]),
        ],
        model_settings={'framing_announcement': setting} if setting else None,
        # As the activity receives them: the private field doesn't survive serialization.
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=None,
        model_id='anthropic:claude-opus-5',
    )

    prepared = temporal_model._reprepare_messages(params, concrete)  # pyright: ignore[reportPrivateUsage]

    first = prepared[0]
    assert isinstance(first, ModelRequest)
    announcement = lookalike_note_announcement(system_role=False)
    assert [
        '<announcement>' if part.content == announcement else part.content
        for part in first.parts
        if isinstance(part, SystemPromptPart)
    ] == standing_prompt


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_temporal_model_runtime_provider_reprepares_with_the_run_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The activity's re-preparation applies the run's `framing_announcement`, which isn't serialized with the parameters."""

    def provider_factory(_ctx: RunContext[object], _provider_name: str) -> AnthropicProvider:
        return _NoInlineSystemAnthropicProvider(api_key='test-api-key')

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__runtime_provider_reprepare_setting',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        provider_factory=provider_factory,
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('leading'), UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('answer')]),
        ModelRequest(parts=[SystemPromptPart('mid'), UserPromptPart('second')]),
    ]
    received_messages: list[list[ModelMessage]] = []

    async def request(
        _model: AnthropicModel,
        activity_messages: list[ModelMessage],
        _model_settings: ModelSettings | None,
        _model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        received_messages.append(activity_messages)
        return ModelResponse(parts=[TextPart('done')])

    monkeypatch.setattr(AnthropicModel, 'request', request)
    deps = object()
    ctx = RunContext[object](deps=deps, model=TestModel(), usage=RunUsage(), run_id='runtime-provider')
    params = _RequestParams(
        messages=messages,
        model_settings={'framing_announcement': 'never'},
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        model_id='anthropic:claude-opus-5',
    )
    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)

    [[first_request, *_]] = received_messages
    assert isinstance(first_request, ModelRequest)
    assert [part.content for part in first_request.parts if isinstance(part, SystemPromptPart)] == ['leading']


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_temporal_model_runtime_provider_preserves_unmodified_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The activity forwards history unchanged when the concrete model has nothing to rewrite."""

    def provider_factory(_ctx: RunContext[object], _provider_name: str) -> AnthropicProvider:
        return AnthropicProvider(api_key='test-api-key')

    temporal_model = TemporalModel(
        TestModel(),
        activity_name_prefix='test__runtime_provider_preserve_messages',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=object,
        provider_factory=provider_factory,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    received_messages: list[list[ModelMessage]] = []

    async def request(
        _model: AnthropicModel,
        activity_messages: list[ModelMessage],
        _model_settings: ModelSettings | None,
        _model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        received_messages.append(activity_messages)
        return ModelResponse(parts=[TextPart('done')])

    monkeypatch.setattr(AnthropicModel, 'request', request)

    deps = object()
    ctx = RunContext[object](deps=deps, model=TestModel(), usage=RunUsage(), run_id='runtime-provider')
    params = _RequestParams(
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
        model_id='anthropic:claude-opus-5',
    )
    await ActivityEnvironment().run(temporal_model.request_activity, params, deps)
    assert received_messages
    assert received_messages[0] is messages


def test_temporal_model_customize_request_parameters_with_registered_model() -> None:
    """Test customize_request_parameters delegates to the currently active registered model."""

    class _CustomizingTestModel(TestModel):
        def customize_request_parameters(
            self, model_request_parameters: ModelRequestParameters
        ) -> ModelRequestParameters:
            return ModelRequestParameters(output_mode='tool', allow_text_output=False)

    default_model = TestModel(custom_output_text='default')
    alternate_model = _CustomizingTestModel(custom_output_text='alternate')
    temporal_model = TemporalModel(
        default_model,
        activity_name_prefix='test__customize_registered',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'alternate': alternate_model},
    )

    with temporal_model.using_model('alternate'):
        customized = temporal_model.customize_request_parameters(ModelRequestParameters())

    assert customized.output_mode == 'tool'
    assert customized.allow_text_output is False


# Tests for BinaryContent and DocumentUrl serialization in Temporal
# This is a regression test for #3702 (BinaryContent) and verifies that FileUrl
# instances (like DocumentUrl) with explicit media_type are properly preserved.


multimodal_content_agent = Agent(TestModel(), name='multimodal_content_agent')


@multimodal_content_agent.tool
def get_multimodal_content(ctx: RunContext) -> list[str | MultiModalContent]:
    """Return a list with text, BinaryContent, and DocumentUrl."""
    return [
        'test',
        BinaryImage(data=b'\x89PNG', media_type='image/png'),
        # URL doesn't hint at media type, so media_type must be specified explicitly
        DocumentUrl(url='https://example.com/doc/12345', media_type='application/pdf'),
    ]


multimodal_content_temporal_agent = TemporalAgent(multimodal_content_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class MultiModalContentWorkflow:
    @workflow.run
    async def run(self, prompt: list[UserContent]) -> list[ModelMessage]:
        result = await multimodal_content_temporal_agent.run(prompt)
        return result.all_messages()


async def test_multimodal_content_serialization_in_workflow(client: Client):
    """Test that BinaryContent and DocumentUrl survive Temporal serialization.

    This tests both:
    1. Passing BinaryContent and DocumentUrl as input to agent.run (workflow→activity)
    2. Returning BinaryContent and DocumentUrl from a tool (activity→workflow)

    BinaryContent is serialized with base64 encoding. DocumentUrl requires explicit
    media_type since it cannot be inferred from the URL.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModalContentWorkflow],
        plugins=[AgentPlugin(multimodal_content_temporal_agent)],
    ):
        # Pass both BinaryContent and DocumentUrl as input
        prompt: list[str | MultiModalContent] = [
            'Process these files and call the tool',
            BinaryImage(data=b'\x89PNG', media_type='image/png'),
            DocumentUrl(url='https://example.com/doc/12345', media_type='application/pdf'),
        ]
        messages = await client.execute_workflow(
            MultiModalContentWorkflow.run,
            args=[prompt],
            id='test_multimodal_content_serialization',
            task_queue=TASK_QUEUE,
        )
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content=[
                                'Process these files and call the tool',
                                BinaryImage(data=b'\x89PNG', media_type='image/png', identifier='4effda'),
                                DocumentUrl(
                                    url='https://example.com/doc/12345',
                                    _media_type='application/pdf',
                                    _identifier='eb8998',
                                ),
                            ],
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
                            tool_name='get_multimodal_content',
                            args={},
                            tool_call_id='pyd_ai_tool_call_id__get_multimodal_content',
                        )
                    ],
                    usage=RequestUsage(input_tokens=61, output_tokens=2),
                    model_name='test',
                    model_id='test:test',
                    timestamp=IsDatetime(),
                    provider_name='test',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='get_multimodal_content',
                            content=[
                                'test',
                                BinaryImage(data=b'\x89PNG', media_type='image/png', identifier='4effda'),
                                DocumentUrl(
                                    url='https://example.com/doc/12345',
                                    _media_type='application/pdf',
                                    _identifier='eb8998',
                                ),
                            ],
                            tool_call_id='pyd_ai_tool_call_id__get_multimodal_content',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        TextPart(
                            content='{"get_multimodal_content":["test",{"data":"iVBORw==","media_type":"image/png","vendor_metadata":null,"kind":"binary","identifier":"4effda"},{"url":"https://example.com/doc/12345","force_download":false,"vendor_metadata":null,"kind":"document-url","media_type":"application/pdf","identifier":"eb8998"}]}'
                        )
                    ],
                    usage=RequestUsage(input_tokens=62, output_tokens=34),
                    model_name='test',
                    model_id='test:test',
                    timestamp=IsDatetime(),
                    provider_name='test',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

        # Explicitly verify that media_type is preserved through serialization for both
        # BinaryContent and DocumentUrl. This is important because _media_type has compare=False
        # on DocumentUrl, so the snapshot comparison doesn't actually verify it. The media_type
        # cannot be inferred from the URL, so if serialization loses it, accessing media_type
        # would raise an error.
        media_types: list[tuple[str, str]] = []
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart):
                    for content in part.content:
                        if isinstance(content, (BinaryContent, DocumentUrl)):
                            media_types.append((type(content).__name__, content.media_type))
                elif isinstance(part, ToolReturnPart):
                    for content in part.content_items():
                        if isinstance(content, (BinaryContent, DocumentUrl)):
                            media_types.append((type(content).__name__, content.media_type))
        # Should have 4 items: 2 from user input, 2 from tool return.
        # The image `BinaryContent` round-trips as `BinaryImage`: narrowing is applied during
        # `MultiModalContent` validation, so it now survives the Temporal serialization boundary too.
        assert media_types == [
            ('BinaryImage', 'image/png'),
            ('DocumentUrl', 'application/pdf'),
            ('BinaryImage', 'image/png'),
            ('DocumentUrl', 'application/pdf'),
        ]


async def test_text_content_serialization_in_workflow(client: Client):
    """Test that TextContent is properly serialized in Temporal."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiModalContentWorkflow],
        plugins=[AgentPlugin(multimodal_content_temporal_agent)],
    ):
        prompt = [
            'This is a text content test',
            TextContent(content='This should be preserved as TextContent', metadata={'preserved': True}),
        ]
        messages = await client.execute_workflow(
            MultiModalContentWorkflow.run,
            args=[prompt],
            id='test_text_content_serialization',
            task_queue=TASK_QUEUE,
        )
        assert messages[0] == snapshot(
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content=[
                            'This is a text content test',
                            TextContent(
                                content='This should be preserved as TextContent', metadata={'preserved': True}
                            ),
                        ],
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        )


_pydantic_ai_agents_durable = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)

_pydantic_ai_agents_agent = Agent(
    _durability_fn_model,
    name='pydantic_ai_agents_attr_test',
    capabilities=[_pydantic_ai_agents_durable],
)


@workflow.defn
class _BareAgentWorkflowViaAttribute:
    __pydantic_ai_agents__ = [_pydantic_ai_agents_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _pydantic_ai_agents_agent.run(prompt)
        return result.output


async def test_pydantic_ai_plugin_discovers_bare_agent_with_durability(client: Client):
    """`PydanticAIPlugin` registers activities from a bare `AbstractAgent` listed in `__pydantic_ai_agents__`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[_BareAgentWorkflowViaAttribute],
    ):
        output = await client.execute_workflow(
            _BareAgentWorkflowViaAttribute.run,
            args=['Discovered'],
            id=_BareAgentWorkflowViaAttribute.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'Echo: Discovered'


_missing_cap_agent = Agent(_durability_fn_model, name='no_cap_in_attr')


@workflow.defn
class _MissingCapWorkflow:
    __pydantic_ai_agents__ = [_missing_cap_agent]

    # `configure_worker` rejects before this can execute.
    @workflow.run
    async def run(self, prompt: str) -> str:  # pragma: no cover
        result = await _missing_cap_agent.run(prompt)
        return result.output


async def test_pydantic_ai_plugin_rejects_bare_agent_without_durability(client: Client):
    """`PydanticAIPlugin` raises a clear error when an agent in `__pydantic_ai_agents__` lacks `TemporalDurability`."""
    with pytest.raises(UserError, match='no `TemporalDurability` capability'):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[_MissingCapWorkflow],
        ):
            # The error is raised before reaching here.
            pass  # pragma: no cover


# --- Model errors crossing the activity boundary ---


def _activity_error(cause: BaseException) -> ActivityError:
    """An `ActivityError` caused by `cause`, as workflow code receives it."""
    error = ActivityError(
        'Activity task failed',
        scheduled_event_id=1,
        started_event_id=2,
        identity='worker',
        activity_type='model_request',
        activity_id='1',
        retry_state=None,
    )
    error.__cause__ = cause
    return error


def _crossed(error: ModelAPIError) -> BaseException:
    """The error workflow code sees after a model activity raised `error`."""
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    with pytest.raises(BaseException) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(raised.value)
    return rebuilt.value


def test_an_unsupported_setting_warning_raised_for_fallback_crosses_as_itself_unretried():
    """The warning a model raises for a `fallback_on` that names it reaches the workflow as itself, never retried.

    A unit test, as the `non_retryable` flag and the rebuilt error class aren't visible in a provider recording; the
    end-to-end fallback is covered in `test_durability.py`.
    """
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors(), raise_warnings():
            warn_unsupported_settings('m', {'stop_sequences': ['x']}, {'stop_sequences'}, has_function_tools=False)
    assert raised.value.non_retryable
    with pytest.raises(UnsupportedSettingWarning, match="The `stop_sequences` setting is not supported by model 'm'"):
        with rebuilt_model_errors():
            raise _activity_error(raised.value)


def test_an_unsupported_setting_warning_a_filter_raised_fails_the_activity_as_before():
    """A warning a warnings filter turned into an error isn't translated: the activity fails, and retries, as before.

    A unit test, as whether the activity translates an error isn't visible in a provider recording.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error', UnsupportedSettingWarning)
        with pytest.raises(UnsupportedSettingWarning):
            with model_errors_as_application_errors():
                warn_unsupported_settings('m', {'stop_sequences': ['x']}, {'stop_sequences'}, has_function_tools=False)


def _through_json(error: ApplicationError) -> ApplicationError:
    """`error` as the workflow gets it back from the activity's failure, whose details are stored as JSON."""
    return ApplicationError(
        error.message,
        *json.loads(json.dumps(list(error.details))),
        type=error.type,
        non_retryable=error.non_retryable,
    )


def test_what_a_stream_produced_before_failing_crosses_with_its_error():
    """The partial response of a stream that failed after producing output reaches the workflow unchanged.

    Through JSON, as the details of the activity's failure are stored, so the run commits it with its usage.
    """
    partial = ModelResponse(
        parts=[
            ThinkingPart(content='thinking', id='rs_1', signature='sig', provider_name='openai'),
            TextPart('partial answer'),
            ToolCallPart('lookup', {'q': 'x'}, tool_call_id='call_1'),
        ],
        usage=RequestUsage(input_tokens=10, output_tokens=3),
        model_name='primary',
        provider_name='openai',
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        state='interrupted',
        failed_attempts=[
            ModelRequestAttempt(
                model_name='earlier',
                provider_name='anthropic',
                outcome='error',
                error='ModelAPIError: boom',
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                duration=timedelta(seconds=1),
            )
        ],
    )
    error = ModelAPIError('primary', 'stream broke')
    mark_streamed_before_failing(error, partial)
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    wire = _through_json(raised.value)
    with pytest.raises(ModelAPIError) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(wire)
    assert streamed_before_failing(rebuilt.value) == partial


@pytest.mark.parametrize(
    'output_mode',
    [pytest.param(None, id='without-output-mode'), pytest.param('tool', id='with-output-mode')],
)
def test_the_output_mode_of_a_failed_stream_crosses_with_its_error(output_mode: StructuredOutputMode | None):
    """The output mode a failed `FallbackModel` stream's answering model resolved `'auto'` to reaches the workflow.

    Through JSON, as the details of the activity's failure are stored, so the run replays the partial response
    against that mode. An error without one, like one recorded before the mode was carried, still loads without it.
    """
    partial = ModelResponse(parts=[TextPart('partial')], model_name='backup')
    error = ModelAPIError('backup', 'stream broke')
    mark_streamed_before_failing(error, partial)
    if output_mode is not None:
        mark_resolved_output_mode(error, output_mode)
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    wire = _through_json(raised.value)
    with pytest.raises(ModelAPIError) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(wire)
    assert streamed_before_failing(rebuilt.value) == partial
    assert resolved_output_mode(rebuilt.value) == output_mode


def test_the_timing_of_a_failed_model_request_crosses_with_its_error():
    """When the activity's model request started and how long it ran reach the workflow with the error it raised.

    Through JSON, as the details of the activity's failure are stored, so a replay records the attempt as it ran.
    """
    timing = AttemptTiming(datetime(2026, 1, 1, 12, 30, tzinfo=UTC), timedelta(milliseconds=74, microseconds=700))
    error = ModelHTTPError(503, 'primary', 'boom')
    mark_attempt_timing(error, timing)
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    with pytest.raises(ModelHTTPError) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(_through_json(raised.value))
    assert attempt_timing(rebuilt.value) == timing


def test_the_timing_of_an_unsupported_setting_warning_crosses_with_it():
    """The warning a model raises for a `fallback_on` that names it carries its attempt's timing too."""
    timing = AttemptTiming(datetime(2026, 1, 1, 12, 30, tzinfo=UTC), timedelta(microseconds=300))
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors(), raise_warnings():
            try:
                warn_unsupported_settings('m', {'stop_sequences': ['x']}, {'stop_sequences'}, has_function_tools=False)
            except UnsupportedSettingWarning as warning:
                mark_attempt_timing(warning, timing)
                raise
    with pytest.raises(UnsupportedSettingWarning) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(_through_json(raised.value))
    assert attempt_timing(rebuilt.value) == timing


def test_an_error_without_timing_crosses_without_it():
    """An error the activity didn't time, like one raised outside a model request unit, is rebuilt without timing."""
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise ModelHTTPError(503, 'primary', 'boom')
    assert 'pydantic_ai_attempt_timing' not in raised.value.details[0]
    with pytest.raises(ModelHTTPError) as rebuilt:
        with rebuilt_model_errors():
            raise _activity_error(_through_json(raised.value))
    assert attempt_timing(rebuilt.value) is None


@pytest.mark.parametrize('model', ['backup', None])
def test_retry_model_request_crosses_a_capability_activity(model: str | None):
    """A `RetryModelRequest` a durable capability hook raises reaches the workflow as itself, with its model's name."""
    with pytest.raises(ApplicationError) as raised:
        with retry_requests_as_application_errors():
            raise RetryModelRequest(model)
    assert raised.value.non_retryable
    with pytest.raises(RetryModelRequest) as rebuilt:
        with rebuilt_retry_requests():
            raise _activity_error(raised.value)
    assert rebuilt.value.model == model


def test_retry_model_request_for_a_model_instance_cant_cross_a_capability_activity():
    with pytest.raises(UserError, match='can only name the model to attempt by its name'):
        with retry_requests_as_application_errors():
            raise RetryModelRequest(TestModel())


def test_other_capability_activity_failures_are_raised_as_they_were():
    failure = _activity_error(ApplicationError('boom', type='ValueError'))
    with pytest.raises(ActivityError) as raised:
        with rebuilt_retry_requests():
            raise failure
    assert raised.value is failure


def test_model_http_error_crosses_with_its_fields():
    error = ModelHTTPError(
        503,
        'gpt-test',
        body={'error': 'overloaded'},
        headers={'Retry-After': '7'},
        suggested_model_id='gpt-better',
    )
    rebuilt = _crossed(error)
    assert isinstance(rebuilt, ModelHTTPError)
    assert (rebuilt.status_code, rebuilt.model_name, rebuilt.body, rebuilt.headers, rebuilt.suggested_model_id) == (
        503,
        'gpt-test',
        {'error': 'overloaded'},
        {'retry-after': '7'},
        'gpt-better',
    )
    assert rebuilt.retry_after == 7.0
    assert str(rebuilt) == str(error)
    assert isinstance(rebuilt.__cause__, ActivityError)


def test_model_api_error_crosses_with_its_type():
    rebuilt = _crossed(ModelAPIError('gpt-test', 'connection reset'))
    assert type(rebuilt) is ModelAPIError
    assert (rebuilt.model_name, rebuilt.message) == ('gpt-test', 'connection reset')


def test_a_body_that_is_not_json_crosses_as_a_string():
    class Opaque:
        def __str__(self) -> str:
            return 'opaque body'

    rebuilt = _crossed(ModelHTTPError(500, 'gpt-test', body=Opaque()))
    assert isinstance(rebuilt, ModelHTTPError)
    assert rebuilt.body == 'opaque body'


def test_decision_hand_offs_cross_with_their_fields():
    rebuilt = _crossed(DecisionHandOff('decider', 'search', 0.4, 'handed off'))
    assert isinstance(rebuilt, DecisionHandOff)
    assert (rebuilt.model_name, rebuilt.route, rebuilt.probability, rebuilt.message) == (
        'decider',
        'search',
        0.4,
        'handed off',
    )

    unsure = _crossed(UnsureRoute('decider', 'search', {'search': 0.4, 'reply': 0.6}, 0.5))
    assert isinstance(unsure, UnsureRoute)
    assert (unsure.probabilities, unsure.threshold) == ({'search': 0.4, 'reply': 0.6}, 0.5)


def test_a_subclass_with_plain_reduce_state_crosses_with_it():
    """State without a custom `__setstate__` is restored by `BaseException.__setstate__`, as pickle restores it."""

    class StatefulModelError(ModelAPIError):
        extra: int | None = None

        def __reduce__(self) -> tuple[type, tuple[Any, ...], dict[str, Any]]:
            return self.__class__, (self.model_name, self.message), {'extra': self.extra}

    # Only Pydantic AI's own classes cross, so present this one as one of them.
    StatefulModelError.__module__ = 'pydantic_ai.exceptions'
    error = StatefulModelError('gpt-test', 'boom')
    error.extra = 5
    rebuilt = _crossed(error)
    assert isinstance(rebuilt, StatefulModelError)
    assert rebuilt.extra == 5


def test_a_body_that_cannot_be_encoded_is_raised_unchanged():
    recursive: list[object] = []
    recursive.append(recursive)
    with pytest.raises(ModelHTTPError):
        with model_errors_as_application_errors():
            raise ModelHTTPError(500, 'gpt-test', body=recursive)


def test_the_application_error_keeps_the_type_temporal_retries_on():
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise ModelHTTPError(503, 'gpt-test')
    assert raised.value.type == 'ModelHTTPError'
    assert not raised.value.non_retryable


@pytest.mark.parametrize(
    ('error', 'type_name'),
    [
        pytest.param(
            ModelHTTPError.for_category(ModelServerError, status_code=500, model_name='gpt-test'),
            'ModelHTTPError',
            id='http-category',
        ),
        pytest.param(
            ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='gpt-test', in_stream=True),
            'ModelHTTPError',
            id='in-stream-http-category',
        ),
        pytest.param(
            ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='gpt-test'),
            'ModelHTTPError',
            id='http-authentication',
        ),
        pytest.param(
            ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='gpt-test'),
            'ModelHTTPError',
            id='http-request-rejected',
        ),
        pytest.param(
            ModelHTTPError.for_category(ModelTimeoutError, status_code=408, model_name='gpt-test'),
            'ModelHTTPError',
            id='http-timeout',
        ),
        pytest.param(
            ModelNotFoundError('gpt-test', 'The model does not exist.', in_stream=True),
            'ModelAPIError',
            id='not-found',
        ),
        pytest.param(
            ModelContextWindowExceededError('gpt-test', 'context_length_exceeded: too long'),
            'ModelAPIError',
            id='context-window',
        ),
        pytest.param(ModelTimeoutError('gpt-test', 'timed out', phase='read'), 'ModelAPIError', id='timeout'),
        pytest.param(
            ModelConnectionError('gpt-test', 'Failed to retrieve AWS credentials (`CredentialRetrievalError`)'),
            'ModelAPIError',
            id='aws-credentials',
        ),
        pytest.param(
            ModelServerError('gpt-test', 'server_error: failed', in_stream=True), 'ModelAPIError', id='server'
        ),
        pytest.param(ModelAPIError('gpt-test', 'boom'), 'ModelAPIError', id='base'),
        pytest.param(
            ModelEmptyResponseError('gpt-test', 'Streamed response ended without content or tool calls'),
            'UnexpectedModelBehavior',
            id='empty-response',
        ),
        pytest.param(
            ModelInvalidResponseError('gpt-test', 'Invalid response', body='<html>Bad gateway</html>'),
            'UnexpectedModelBehavior',
            id='invalid-response',
        ),
        pytest.param(DecisionHandOff('decider', 'search', 0.4, 'handed off'), 'DecisionHandOff', id='other-subclass'),
    ],
)
def test_a_categorized_error_keeps_the_type_temporal_retries_on(error: ModelAPIError, type_name: str):
    """A retry policy sees an error with a category as the class it was before categories existed, so
    `non_retryable_error_types` matches what it did; the workflow still rebuilds it as its own class."""
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    assert raised.value.type == type_name
    rebuilt = _crossed(error)
    assert type(rebuilt) is type(error)
    assert str(rebuilt) == str(error)


def test_a_categorized_http_error_is_rebuilt_as_itself_not_its_category():
    """An HTTP error with a category has the category's name, so it crosses marked as the HTTP variant."""
    error = ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='gpt-test', headers={'retry-after': '3'}
    )
    rebuilt = _crossed(error)
    assert type(rebuilt) is type(error)
    assert isinstance(rebuilt, ModelHTTPError) and isinstance(rebuilt, ModelRateLimitError)
    assert (rebuilt.status_code, rebuilt.retry_after) == (429, 3.0)

    assert type(_crossed(ModelRateLimitError('gpt-test', 'slow down'))) is ModelRateLimitError


@pytest.mark.parametrize('non_retryable', [(), (ModelRequestRejectedError,)], ids=['none_listed', 'default'])
def test_a_model_feature_unsupported_error_crosses_as_itself_and_is_never_retried(
    non_retryable: tuple[type[ModelAPIError], ...],
):
    """The error crosses with its feature, and reports `UserError` to the retry policy, as it did as a plain `UserError`.

    Every retry policy lists `UserError` as non-retryable, so an activity raising it isn't retried even when
    `non_retryable_model_errors` lists none. The workflow-level fallback past such a model is tested in
    `test_durability_models.py`; this pins the failure the activity raises.
    """
    error = ModelFeatureUnsupportedError('gpt-test', 'native_output', 'Native structured output is not supported.')
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors(non_retryable):
            raise error
    assert raised.value.type == 'UserError'
    assert raised.value.non_retryable == bool(non_retryable)
    assert 'UserError' in (with_non_retryable_errors(None).non_retryable_error_types or [])

    rebuilt = _crossed(error)
    assert type(rebuilt) is ModelFeatureUnsupportedError
    assert (rebuilt.model_name, rebuilt.feature, rebuilt.message) == (
        'gpt-test',
        'native_output',
        'Native structured output is not supported.',
    )


def test_a_category_subclass_defined_elsewhere_keeps_its_own_type():
    """Only the categories in `pydantic_ai.exceptions` report their legacy class: a subclass defined elsewhere,
    like an adapter-specific error, reports its own name, as it did before categories existed."""

    class AdapterTimeoutError(ModelTimeoutError):
        pass

    assert _retry_policy_type(AdapterTimeoutError('gpt-test', 'timed out', phase='read')) == 'AdapterTimeoutError'


def test_model_errors_that_cannot_be_rebuilt_are_raised_unchanged(monkeypatch: pytest.MonkeyPatch):
    """An error the workflow can't rebuild, without a `retry_after` or a listing as non-retryable, fails the activity
    as it always did."""

    class ApplicationModelError(ModelAPIError):
        """Defined outside Pydantic AI, so the workflow couldn't import it by name."""

    error = ApplicationModelError('gpt-test', 'boom')
    with pytest.raises(ApplicationModelError):
        with model_errors_as_application_errors():
            raise error

    def reduce_to_a_name(self: ModelAPIError) -> str:
        return 'not a reduce tuple'

    monkeypatch.setattr(ModelAPIError, '__reduce__', reduce_to_a_name)
    with pytest.raises(ModelAPIError):
        with model_errors_as_application_errors():
            raise ModelAPIError('gpt-test', 'boom')


def test_a_non_retryable_model_error_that_cannot_be_rebuilt_is_still_marked_non_retryable():
    """An error the workflow can't rebuild, like one defined outside Pydantic AI, still fails the activity without a
    retry when it's listed, under its own class name as Temporal would have reported it."""

    class ApplicationModelError(ModelAPIError):
        """Defined outside Pydantic AI, so the workflow couldn't import it by name."""

    error = ApplicationModelError('gpt-test', 'boom')
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors((ApplicationModelError,)):
            raise error
    assert (raised.value.type, raised.value.non_retryable, raised.value.details) == (
        'ApplicationModelError',
        True,
        (),
    )
    assert raised.value.__cause__ is error
    with pytest.raises(ActivityError):
        with rebuilt_model_errors():
            raise _activity_error(raised.value)


@pytest.mark.parametrize(
    ('retry_after', 'next_retry_delay'),
    [
        pytest.param(7.0, timedelta(seconds=7), id='retry-after'),
        # Outside an activity, the default retry policy's `maximum_interval` of 100 seconds caps the delay.
        pytest.param(3600.0, timedelta(seconds=100), id='capped'),
    ],
)
def test_a_model_error_that_cannot_be_rebuilt_still_carries_its_retry_delay(
    retry_after: float, next_retry_delay: timedelta
):
    """An error the workflow can't rebuild, like one defined outside Pydantic AI, is raised as an `ApplicationError`
    when it has a `retry_after`, so Temporal still waits that long, under its own class name as Temporal would have
    reported it."""

    class ApplicationModelError(ModelAPIError):
        """Defined outside Pydantic AI, so the workflow couldn't import it by name."""

    error = ApplicationModelError('gpt-test', 'boom', retry_after=retry_after)
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors():
            raise error
    assert (raised.value.type, raised.value.non_retryable, raised.value.details, raised.value.next_retry_delay) == (
        'ApplicationModelError',
        False,
        (),
        next_retry_delay,
    )
    assert raised.value.__cause__ is error
    with pytest.raises(ActivityError):
        with rebuilt_model_errors():
            raise _activity_error(raised.value)


def _rate_limited(retry_after: float | None) -> ModelHTTPError:
    return ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='m', retry_after=retry_after)


@pytest.mark.parametrize(
    ('retry_afters', 'next_retry_delay'),
    [
        pytest.param((7.0, 3.0), timedelta(seconds=3), id='shortest'),
        # Outside an activity, the default retry policy's `maximum_interval` of 100 seconds caps the delay.
        pytest.param((3600.0, 7200.0), timedelta(seconds=100), id='capped'),
    ],
)
def test_a_fallback_group_waits_the_shortest_retry_after_of_its_retryable_errors(
    retry_afters: tuple[float, float], next_retry_delay: timedelta
):
    """A chain whose retryable models all asked for a wait is retried once the soonest of them accepts a request.

    The authentication error, which the model activity's `non_retryable_model_errors` lists, doesn't count, as no
    retry is waiting on it.
    """
    first, second = retry_afters
    group = FallbackExceptionGroup(
        'All models from FallbackModel failed',
        [
            _rate_limited(first),
            # Shorter than either retryable wait, so counting it would shorten the delay.
            ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='m', retry_after=1.0),
            _rate_limited(second),
        ],
    )
    with pytest.raises(ApplicationError) as raised:
        with non_retryable_subclasses_as_application_errors((ModelAuthenticationError,)):
            raise group
    assert (raised.value.type, raised.value.non_retryable, raised.value.next_retry_delay) == (
        'FallbackExceptionGroup',
        False,
        next_retry_delay,
    )
    assert raised.value.__cause__ is group


@pytest.mark.parametrize(
    'other',
    [
        pytest.param(_rate_limited(None), id='model-error-without-retry-after'),
        pytest.param(ValueError('boom'), id='not-a-model-error'),
    ],
)
def test_a_fallback_group_with_a_retryable_error_without_retry_after_retries_on_the_policy_backoff(other: Exception):
    """A retryable error that asked for no wait may not recur sooner, so the group is retried on the policy's backoff."""
    group = FallbackExceptionGroup('All models from FallbackModel failed', [_rate_limited(7.0), other])
    with pytest.raises(FallbackExceptionGroup) as raised:
        with non_retryable_subclasses_as_application_errors():
            raise group
    assert raised.value is group


def test_a_non_retryable_model_error_gets_no_retry_delay():
    """A model error listed as non-retryable isn't attempted again, so its `retry_after` sets no `next_retry_delay`."""
    error = ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='gpt-test', retry_after=7.0)
    with pytest.raises(ApplicationError) as raised:
        with model_errors_as_application_errors((ModelRateLimitError,)):
            raise error
    assert (raised.value.non_retryable, raised.value.next_retry_delay) == (True, None)


def test_a_subclass_whose_constructor_does_not_match_its_reduce_is_raised_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    def reduce_to_wrong_args(self: ModelHTTPError) -> tuple[type[ModelHTTPError], tuple[str, ...]]:
        return ModelHTTPError, ('too', 'many', 'args', 'here')

    monkeypatch.setattr(ModelHTTPError, '__reduce__', reduce_to_wrong_args)
    with pytest.raises(ModelHTTPError):
        with model_errors_as_application_errors():
            raise ModelHTTPError(503, 'gpt-test')


@pytest.mark.parametrize(
    'details',
    [
        pytest.param((), id='no-details'),
        pytest.param(('text',), id='not-a-dict'),
        pytest.param(({'other': 1},), id='no-model-error'),
        pytest.param(({'pydantic_ai_model_error': {'module': 'os', 'qualname': 'error'}},), id='outside-pydantic-ai'),
        pytest.param(({'pydantic_ai_model_error': {'module': 3, 'qualname': 'error'}},), id='malformed'),
        pytest.param(
            ({'pydantic_ai_model_error': {'module': 'pydantic_ai.exceptions', 'qualname': 'Missing'}},),
            id='missing-class',
        ),
        pytest.param(
            ({'pydantic_ai_model_error': {'module': 'pydantic_ai.exceptions', 'qualname': 'UserError'}},),
            id='not-a-model-error',
        ),
    ],
)
def test_other_activity_failures_are_raised_unchanged(details: tuple[object, ...]):
    activity_error = _activity_error(ApplicationError('failed', *details, type='Whatever'))
    with pytest.raises(ActivityError) as raised:
        with rebuilt_model_errors():
            raise activity_error
    assert raised.value is activity_error


def test_an_activity_failure_without_an_application_error_is_raised_unchanged():
    activity_error = _activity_error(TimeoutError('timed out'))
    with pytest.raises(ActivityError) as raised:
        with rebuilt_model_errors():
            raise activity_error
    assert raised.value is activity_error


def test_payload_converter_decodes_journal_entries_written_before_records():
    """A tool-call result an earlier worker journaled has no file record, and decodes like other such history.

    Only an HTTP(S) URL is rebuilt as a file, with `force_download` reset. A provider file URL or an
    uploaded file comes back as the mapping it was journaled as.
    """
    files: list[DocumentUrl | ImageUrl | UploadedFile] = [
        UploadedFile('file-1', 'openai'),
        DocumentUrl('s3://bucket/report.pdf'),
        ImageUrl('https://example.com/chart.png', force_download=True),
    ]
    journaled = TypeAdapter[Any](CallToolResult).dump_python(_ToolReturn(result=files), mode='json')
    del journaled['content_file_digests']
    payload = temporalio.api.common.v1.Payload(
        metadata={'encoding': b'json/plain'}, data=json.dumps(journaled).encode()
    )

    converter = temporal_payload_converter.PydanticAIJSONPlainPayloadConverter()
    loaded = converter.from_payload(payload, cast(type, CallToolResult)).result
    assert loaded == [
        journaled['result'][0],
        journaled['result'][1],
        ImageUrl('https://example.com/chart.png', identifier=files[2].identifier),
    ]
    assert loaded[2].force_download is False


def test_payload_converter_leaves_out_what_a_compaction_replaced():
    """A `CompactionRecord`'s `replaced` history isn't written to an activity payload, alone or in its end event.

    The converter serializes a value by inference, which would otherwise ignore the field's exclusion.
    """
    record = CompactionRecord(
        part=CompactionPart(content='summary'),
        handler='summarize',
        reason='manual',
        model_name='m',
        provider_name='p',
        messages_before=1,
        messages_after=1,
        kept_from=1,
        part_message_index=0,
        part_index=0,
        replaced=[ModelRequest(parts=[UserPromptPart('the replaced history')])],
    )
    converter = temporal_payload_converter.PydanticAIJSONPlainPayloadConverter()

    record_payload = converter.to_payload(record)
    event_payload = converter.to_payload(CompactionEndEvent(record=record))
    for payload in (record_payload, event_payload):
        assert payload is not None
        assert b'the replaced history' not in payload.data
        assert b'"replaced"' not in payload.data
    assert record_payload is not None and event_payload is not None

    loaded_record = converter.from_payload(record_payload, CompactionRecord)
    loaded_event = converter.from_payload(event_payload, CompactionEndEvent)
    for loaded in (loaded_record, loaded_event.record):
        assert loaded == record
        assert loaded.replaced is None


_failed_attempt_timings: list[list[tuple[datetime, timedelta]]] = []
"""The timing of each run's failed attempts, appended in workflow code, so each replay appends what it rebuilt."""


async def _fail_slowly(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # real-wait: the activity must take measurable time, which a replay that re-measured it wouldn't reproduce
    await asyncio.sleep(0.05)
    raise ModelHTTPError(503, 'primary', 'unavailable')


async def _fail_stream_slowly(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # real-wait: the activity must take measurable time, which a replay that re-measured it wouldn't reproduce
    await asyncio.sleep(0.05)
    raise ModelHTTPError(503, 'primary', 'unavailable')
    yield  # pragma: no cover


async def _drain_failing_fallback_events(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


def _backup_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from backup')])


async def _stream_backup_response(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'from backup'


_failing_fallback_agent = Agent(
    FunctionModel(_fail_slowly, model_name='primary'),
    name='failing_fallback',
    capabilities=[
        ModelFallback('backup'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'backup': FunctionModel(_backup_response, model_name='backup')},
        ),
    ],
)
_failing_fallback_streaming_agent = Agent(
    FunctionModel(stream_function=_fail_stream_slowly, model_name='primary'),
    name='failing_fallback_streaming',
    capabilities=[
        ModelFallback('backup'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            event_stream_handler=_drain_failing_fallback_events,
            models={'backup': FunctionModel(stream_function=_stream_backup_response, model_name='backup')},
        ),
    ],
)


@workflow.defn
class FailingFallbackWorkflow:
    @workflow.run
    async def run(self, stream: bool) -> str:
        result = await (_failing_fallback_streaming_agent if stream else _failing_fallback_agent).run('hi')
        _failed_attempt_timings.append(
            [(attempt.timestamp, attempt.duration) for attempt in result.response.failed_attempts or []]
        )
        return result.output


@pytest.mark.parametrize('stream', [False, True])
async def test_failed_attempt_timing_is_measured_in_the_activity_and_replayed(client: Client, stream: bool):
    """An attempt that failed with an error is timed where the request ran, so a replay, which runs no activity,
    records the timing it had when it ran."""
    _failed_attempt_timings.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FailingFallbackWorkflow],
        plugins=[AgentPlugin(_failing_fallback_agent), AgentPlugin(_failing_fallback_streaming_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FailingFallbackWorkflow.run,
            args=[stream],
            id=f'{FailingFallbackWorkflow.__name__}-{stream}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'from backup'

    replay = await Replayer(
        workflows=[FailingFallbackWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(await handle.fetch_history())
    assert replay.replay_failure is None

    recorded, replayed = _failed_attempt_timings
    assert len(recorded) == 1
    assert recorded[0][1] >= timedelta(seconds=0.05)
    assert replayed == recorded


_response_timings: list[tuple[datetime | None, timedelta | None]] = []
"""The request timestamp and duration of each run's response, appended in workflow code, so a replay appends what it
rebuilt."""


async def _respond_slowly(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # real-wait: the activity must take measurable time, which a replay that re-measured it wouldn't reproduce
    await anyio.sleep(0.05)
    return ModelResponse(parts=[TextPart('slow')])


async def _stream_slowly(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    # real-wait: the activity must take measurable time, which a replay that re-measured it wouldn't reproduce
    await anyio.sleep(0.05)
    yield 'slow'


async def _drain_events(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


_slow_agent = Agent(
    FunctionModel(_respond_slowly),
    name='slow_model',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_slow_streaming_agent = Agent(
    FunctionModel(stream_function=_stream_slowly),
    name='slow_streaming_model',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_drain_events)],
)


@workflow.defn
class SlowModelWorkflow:
    @workflow.run
    async def run(self, stream: bool) -> str:
        result = await (_slow_streaming_agent if stream else _slow_agent).run('hi')
        _response_timings.append((result.response.request_timestamp, result.response.duration))
        return result.output


@pytest.mark.parametrize('stream', [False, True])
async def test_response_duration_is_measured_in_the_activity_and_replayed(client: Client, stream: bool):
    """When the model was asked and how long it took are measured where the request runs, so a replay, which runs no
    activity, keeps them."""
    _response_timings.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SlowModelWorkflow],
        plugins=[AgentPlugin(_slow_agent), AgentPlugin(_slow_streaming_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            SlowModelWorkflow.run,
            args=[stream],
            id=f'{SlowModelWorkflow.__name__}-{stream}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'slow'

    replay = await Replayer(
        workflows=[SlowModelWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(await handle.fetch_history())
    assert replay.replay_failure is None

    (recorded_sent, recorded_duration), replayed = _response_timings
    assert recorded_sent is not None
    assert recorded_duration is not None and recorded_duration >= timedelta(seconds=0.05)
    assert replayed == (recorded_sent, recorded_duration)


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('rebuilt', [False, True])
@pytest.mark.parametrize('content_ids', [False, True])
def test_temporal_model_request_payload_as_the_payload_converter_sends_it(
    content_ids: bool, rebuilt: bool, compact: bool
):
    """Temporal's converter dumps the wire by its runtime type, which ignores `exclude` and `exclude_if`.

    So the trace-only fields are sent even when empty, and what a rebuilding hook restores is recorded in history.
    Not a VCR test: it pins the activity input, which no run shows.
    """
    model = TestModel()
    ctx = RunContext[object](deps=None, model=model, usage=RunUsage())
    durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG).for_agent(Agent(model, name='wire'))
    assert isinstance(durability, TemporalDurability)
    parameters = run_params(content_ids, rebuilt=False)
    if rebuilt:
        built = replace(parameters, _telemetry_mcp_url_ids={'mcp.example.test'})
        parameters = restore_telemetry_ids(ModelRequestParameters(), built)
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hello')]
    if compact:
        request = ModelRequestContext(
            model=model, messages=messages, model_settings=None, model_request_parameters=parameters
        )
        compact_params, _ = _CompactMessagesTransport(durability).dump(
            ModelCompactMessagesParams(request_context=request, instructions=None, run_context=ctx)
        )
        wire = json.loads(PydanticAIPayloadConverter().to_payloads([compact_params])[0].data)
    else:
        request_params, _ = _ModelRequestTransport(durability, result_type=ModelResponse).dump(
            ModelRequestParams(
                messages=messages, model_settings=None, model_request_parameters=parameters, run_context=ctx
            )
        )
        wire = json.loads(PydanticAIPayloadConverter().to_payloads([request_params])[0].data)

    keys = (
        {
            'instructions',
            'messages',
            'model_id',
            'model_request_parameters',
            'model_settings',
            'serialized_run_context',
            'streaming',
            'telemetry_content_capability_ids',
            'telemetry_mcp_url_ids',
            'telemetry_mcp_url_tool_names',
            'telemetry_mcp_url_toolset_ids',
        }
        if compact
        else {
            'attempt',
            'messages',
            'model_id',
            'model_request_parameters',
            'model_settings',
            'serialized_run_context',
            'telemetry_content_capability_ids',
            'telemetry_mcp_url_ids',
            'telemetry_mcp_url_tool_names',
            'telemetry_mcp_url_toolset_ids',
        }
    )
    telemetry: dict[str, object] = {
        'telemetry_content_capability_ids': ['docs'] if content_ids else [],
        'telemetry_mcp_url_ids': [],
        'telemetry_mcp_url_toolset_ids': [],
        'telemetry_mcp_url_tool_names': None if rebuilt else [],
    }
    assert set(wire) == keys
    assert {key: value for key, value in wire.items() if key.startswith('telemetry_')} == telemetry
    sent_parameters = wire['model_request_parameters']
    assert {key: sent_parameters[key] for key in sent_parameters if key.startswith('_telemetry_')} == {
        '_telemetry_mcp_url_ids': None if rebuilt else [],
        '_telemetry_mcp_url_toolset_ids': [],
        '_telemetry_mcp_url_tool_names': None if rebuilt else [],
        '_telemetry_content_capability_ids': ['docs'] if content_ids else [],
        '_telemetry_hook_restored_ids': [['mcp.example.test'], [], []] if rebuilt else None,
    }
