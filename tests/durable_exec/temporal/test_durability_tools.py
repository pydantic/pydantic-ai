from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
import uuid
import warnings
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import timedelta
from types import NoneType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import anyio
import httpx2
import pytest
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CodeExecutionTool,
    ExternalToolset,
    FunctionToolset,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    PendingModelResponse,
    PromptedOutput,
    RequestUsage,
    RetryFeedbackPart,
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
    WebSearchTool,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    BatchModelRequests,
    Capability,
    Hooks,
    Instrumentation,
    ModelFallback,
    NativeTool,
    PrepareTools,
    ResolveModelId,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    CapabilityOrdering,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelSchemaTooComplexError,
    SkipModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    ModelResolutionContext,
    infer_model,
)
from pydantic_ai.models._batch_model import BatchPool
from pydantic_ai.models.batch import Batch, EncodedBatchRequest
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.usage import UsageLimits
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

from ...batch_utils import FAST_BATCH_SETTINGS, FailingBatchTestModel, SlowBatchTestModel
from ...schema_too_complex_utils import CompilingModel

try:
    from fastmcp import Client as MCPClient, Context as MCPContext, FastMCP
    from mcp.types import SamplingMessage, TextContent
    from temporalio import activity, workflow
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.api.enums.v1 import EventType
    from temporalio.client import Client, WorkflowFailureError, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.exceptions import ActivityError, ApplicationError, RetryState
    from temporalio.worker import (
        Interceptor,
        Replayer,
        StartActivityInput,
        UnsandboxedWorkflowRunner,
        Worker,
        WorkflowInboundInterceptor,
        WorkflowInterceptorClassInput,
        WorkflowOutboundInterceptor,
    )
    from temporalio.workflow import (
        ActivityConfig,
        ActivityHandle,
        NondeterminismError,
    )

    from pydantic_ai import _mcp_compat
    from pydantic_ai.durable_exec._toolset import unwrap_tool_call_result
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._function_toolset import temporalize_function_toolset
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext
    from pydantic_ai.durable_exec.temporal._toolset import CallToolParams
    from pydantic_ai.mcp import CallToolFunc, MCPToolset, ToolResult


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
    from pydantic_ai.models.openai import OpenAIResponsesModel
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
    from ...conftest import IsDatetime, IsInt, IsStr
    from ..queued_output import output_outcomes, queued_output_agent
    from ..withdrawn_tool import spent_returns, withdrawn_tool_agent

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        Answer,
        Deps,
        DynamicToolsetDeps,
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        _scheduled_activity_count,  # pyright: ignore[reportPrivateUsage]
        _select_builtin_tool,  # pyright: ignore[reportPrivateUsage]
        _workflow_failure_cause,  # pyright: ignore[reportPrivateUsage]
        code_execution_builtin_model,
        get_country,
        scheduled_activity_types,
        web_search_builtin_model,
        workflow_raises,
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


_bounded_tool_active = 0


_bounded_tool_peak = 0


_bounded_tool_active_by_workflow: dict[str, int] = {}


_bounded_tool_peak_by_workflow: dict[str, int] = {}


_BOUNDED_TOOL_WORKFLOWS = 4


_BOUNDED_TOOL_CONCURRENCY = 2


_bounded_tool_all_running = anyio.Event()


def _bounded_tool_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('bounded_work', {'value': value}) for value in range(6)])
    return ModelResponse(parts=[TextPart('done')])


async def bounded_work(value: int) -> int:
    global _bounded_tool_active, _bounded_tool_peak
    workflow_id = activity.info().workflow_id
    assert workflow_id is not None
    _bounded_tool_active += 1
    _bounded_tool_peak = max(_bounded_tool_peak, _bounded_tool_active)
    active = _bounded_tool_active_by_workflow.get(workflow_id, 0) + 1
    _bounded_tool_active_by_workflow[workflow_id] = active
    _bounded_tool_peak_by_workflow[workflow_id] = max(_bounded_tool_peak_by_workflow.get(workflow_id, 0), active)
    if _bounded_tool_active == _BOUNDED_TOOL_WORKFLOWS * _BOUNDED_TOOL_CONCURRENCY:
        _bounded_tool_all_running.set()
    # Hold every activity of the first wave until each workflow has filled its bound, so the overlap the test
    # asserts never depends on how quickly the worker starts the activities.
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await _bounded_tool_all_running.wait()
    _bounded_tool_active -= 1
    _bounded_tool_active_by_workflow[workflow_id] -= 1
    return value


bounded_tool_agent = Agent(
    FunctionModel(_bounded_tool_model),
    name='bounded_tool_agent',
    tools=[bounded_work],
    max_tool_concurrency=_BOUNDED_TOOL_CONCURRENCY,
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class BoundedToolDurableAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await bounded_tool_agent.run('run bounded tools')).output


async def test_max_tool_concurrency_temporal_replay(client: Client) -> None:
    """Each workflow gets an independent agent-level bound and replays deterministically."""
    global _bounded_tool_active, _bounded_tool_peak, _bounded_tool_all_running
    _bounded_tool_all_running = anyio.Event()
    _bounded_tool_active = 0
    _bounded_tool_peak = 0
    _bounded_tool_active_by_workflow.clear()
    _bounded_tool_peak_by_workflow.clear()
    workflow_ids = [
        f'{BoundedToolDurableAgentWorkflow.__name__}-{uuid.uuid4()}' for _ in range(_BOUNDED_TOOL_WORKFLOWS)
    ]

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BoundedToolDurableAgentWorkflow],
        plugins=[AgentPlugin(bounded_tool_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        outputs = await asyncio.gather(
            *[
                client.execute_workflow(
                    BoundedToolDurableAgentWorkflow.run,
                    id=workflow_id,
                    task_queue=TASK_QUEUE,
                )
                for workflow_id in workflow_ids
            ]
        )
        histories = await asyncio.gather(
            *[client.get_workflow_handle(workflow_id).fetch_history() for workflow_id in workflow_ids]
        )

    assert outputs == ['done'] * _BOUNDED_TOOL_WORKFLOWS
    assert _bounded_tool_peak_by_workflow == {workflow_id: _BOUNDED_TOOL_CONCURRENCY for workflow_id in workflow_ids}
    assert _bounded_tool_peak > 2
    replayer = Replayer(
        workflows=[BoundedToolDurableAgentWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    )
    for history in histories:
        await replayer.replay_workflow(history)


async def _submit_output_tool(ctx: RunContext[None]) -> str:
    await ctx.submit_output('final_result', {'response': 'submitted'})
    return 'done'


def _call_submit_output_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('_submit_output_tool', {})])


def _submit_output_agent(name: str, metadata: dict[str, Any] | None) -> Agent[None, str]:
    toolset = FunctionToolset[None](id=f'{name}_tools')
    toolset.add_function(_submit_output_tool, metadata=metadata)
    return Agent(
        FunctionModel(_call_submit_output_tool),
        name=name,
        deps_type=NoneType,
        toolsets=[toolset],
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )


submit_output_in_activity_agent = _submit_output_agent('durability_submit_output_in_activity', None)


submit_output_in_workflow_agent = _submit_output_agent('durability_submit_output_in_workflow', {'temporal': False})


@workflow.defn
class SubmitOutputInActivityWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await submit_output_in_activity_agent.run(prompt)).output


@workflow.defn
class SubmitOutputInWorkflowWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await submit_output_in_workflow_agent.run(prompt)).output


async def test_durability_submit_output_needs_the_tool_in_the_workflow(client: Client):
    """`submit_output()` can't reach the run from a tool's activity, but works from a tool opted out of one."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SubmitOutputInActivityWorkflow, SubmitOutputInWorkflowWorkflow],
        plugins=[AgentPlugin(submit_output_in_activity_agent), AgentPlugin(submit_output_in_workflow_agent)],
    ):
        output = await client.execute_workflow(
            SubmitOutputInWorkflowWorkflow.run,
            args=['Finish'],
            id=SubmitOutputInWorkflowWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'submitted'

        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                SubmitOutputInActivityWorkflow.run,
                args=['Finish'],
                id=SubmitOutputInActivityWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    activity_error = exc_info.value.cause
    assert isinstance(activity_error, ActivityError)
    assert isinstance(activity_error.cause, ApplicationError)
    assert activity_error.cause.type == 'UserError'
    assert 'in the same process as the run itself' in activity_error.cause.message


class _Borrowed(Capability[None]):
    pass


def _borrow(ctx: RunContext[None]) -> str:
    try:
        ctx.attributed_to(_Borrowed(id='borrowed'))
    except UserError as exc:
        return str(exc)
    return 'attributed'


def _attributing_agent(name: str, *, capability_tool: bool) -> Agent[None, str]:
    owner = Capability[None](id='owner')
    if capability_tool:
        owner.tool(_borrow)
    return Agent(
        TestModel(call_tools=['_borrow']),
        name=name,
        deps_type=type(None),
        toolsets=[] if capability_tool else [FunctionToolset([_borrow], id='application')],
        capabilities=[owner, TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )


capability_tool_attributing_agent = _attributing_agent('durability_capability_tool_attributing', capability_tool=True)


application_tool_attributing_agent = _attributing_agent(
    'durability_application_tool_attributing', capability_tool=False
)


@workflow.defn
class CapabilityToolAttributingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await capability_tool_attributing_agent.run(prompt)).output


@workflow.defn
class ApplicationToolAttributingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await application_tool_attributing_agent.run(prompt)).output


async def test_durability_attributed_to_in_a_tool_activity(client: Client):
    """A tool's activity answers `attributed_to` as the run would: refused for a capability's tool, allowed otherwise.

    The tool manager doesn't cross into the activity, so the tool's capability crosses with its run context.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CapabilityToolAttributingWorkflow, ApplicationToolAttributingWorkflow],
        plugins=[AgentPlugin(capability_tool_attributing_agent), AgentPlugin(application_tool_attributing_agent)],
    ):
        refused = await client.execute_workflow(
            CapabilityToolAttributingWorkflow.run,
            args=['Borrow'],
            id=CapabilityToolAttributingWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        allowed = await client.execute_workflow(
            ApplicationToolAttributingWorkflow.run,
            args=['Borrow'],
            id=ApplicationToolAttributingWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    in_process = await capability_tool_attributing_agent.run('Borrow')
    assert 'This context already belongs to capability' in refused
    assert refused == in_process.output
    assert allowed == snapshot('{"_borrow":"attributed"}')


async def _user_id_tool(ctx: RunContext[object]) -> str:
    return f'user: {ctx.user_id}'


def _call_user_id_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
        [tool_return] = [part for part in last.parts if isinstance(part, ToolReturnPart)]
        return ModelResponse(parts=[TextPart(str(tool_return.content))])
    return ModelResponse(parts=[ToolCallPart('_user_id_tool', {})])


user_id_toolset = FunctionToolset[object](id='user_id_tools')


user_id_toolset.add_function(_user_id_tool)


user_id_durable_agent = Agent(
    FunctionModel(_call_user_id_tool),
    name='durability_user_id',
    toolsets=[user_id_toolset],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UserIdWorkflow:
    @workflow.run
    async def run(self, user_id: str | None) -> str:
        return (await user_id_durable_agent.run('Who am I?', user_id=user_id)).output


async def test_durability_carries_user_id_into_activities(client: Client):
    """`ctx.user_id` reaches a tool running in an activity, which has none of the workflow's run state."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UserIdWorkflow],
        plugins=[AgentPlugin(user_id_durable_agent)],
    ):
        for user_id, expected in [('u-42', 'user: u-42'), (None, 'user: None')]:
            output = await client.execute_workflow(
                UserIdWorkflow.run,
                args=[user_id],
                id=f'{UserIdWorkflow.__name__}-{user_id}',
                task_queue=TASK_QUEUE,
            )
            assert output == expected


user_id_inner_agent = Agent(
    FunctionModel(_call_user_id_tool), name='durability_user_id_inner', toolsets=[user_id_toolset]
)


async def _delegate_tool(ctx: RunContext[object]) -> str:
    return (await user_id_inner_agent.run('Who am I?')).output


def _call_delegate_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
        [tool_return] = [part for part in last.parts if isinstance(part, ToolReturnPart)]
        return ModelResponse(parts=[TextPart(str(tool_return.content))])
    return ModelResponse(parts=[ToolCallPart('_delegate_tool', {})])


delegate_toolset = FunctionToolset[object](id='user_id_delegate_tools')


delegate_toolset.add_function(_delegate_tool)


user_id_delegating_agent = Agent(
    FunctionModel(_call_delegate_tool),
    name='durability_user_id_delegating',
    toolsets=[delegate_toolset],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UserIdDelegatingWorkflow:
    @workflow.run
    async def run(self, user_id: str) -> str:
        return (await user_id_delegating_agent.run('Delegate', user_id=user_id)).output


async def test_durability_activity_tool_runs_inherit_user_id(client: Client):
    """An agent a tool runs inside an activity inherits the run's `user_id` from the serialized context."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UserIdDelegatingWorkflow],
        plugins=[AgentPlugin(user_id_delegating_agent)],
    ):
        output = await client.execute_workflow(
            UserIdDelegatingWorkflow.run,
            args=['u-42'],
            id=UserIdDelegatingWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'user: u-42'


# --- Durability when the provider can't compile an inferred Native Output schema ---


_schema_too_complex_modes: list[str] = []


def _schema_too_complex_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    mode = info.model_request_parameters.output_mode
    _schema_too_complex_modes.append(mode)
    if mode == 'native':
        raise ModelHTTPError.for_category(ModelSchemaTooComplexError, status_code=400, model_name='compiler')
    return ModelResponse(parts=[ToolCallPart('final_result', {'label': 'survey', 'answer': 'answered'})])


schema_too_complex_durable_agent = Agent(
    CompilingModel(
        _schema_too_complex_fn,
        model_name='compiler',
        profile=ModelProfile(supports_json_schema_output=True, default_structured_output_mode='native'),
    ),
    name='durability_schema_too_complex_agent',
    output_type=Answer,
    capabilities=[
        TemporalDurability(
            # The rejection isn't retried in its activity, by default, even when the retry policy would.
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        ),
    ],
)


@workflow.defn
class SchemaTooComplexDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await schema_too_complex_durable_agent.run(prompt)).output.answer


@pytest.mark.moves_cache_prefix(
    reason="the Tool Output attempt sends the output tool, which the rejected Native Output attempt, that nothing cached, didn't"
)
async def test_durability_too_complex_inferred_native_output_is_attempted_in_tool_output(client: Client):
    """The rejected Native Output attempt fails its activity once, and workflow code attempts the request in Tool
    Output in another activity."""
    _schema_too_complex_modes.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SchemaTooComplexDurableAgentWorkflow],
        plugins=[AgentPlugin(schema_too_complex_durable_agent)],
    ):
        wf = await client.start_workflow(
            SchemaTooComplexDurableAgentWorkflow.run,
            args=['hello'],
            id=SchemaTooComplexDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == 'answered'
    assert _schema_too_complex_modes == ['native', 'tool']
    assert _scheduled_activity_count(history) == 2


# --- Resuming a suspended response the provider no longer has isn't retried ---


_expired_response_requests: list[str] = []


_expired_response_model = OpenAIResponsesModel(
    'gpt-5.6-sol',
    provider=OpenAIProvider(
        api_key='mock-api-key',
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda request: (
                    _expired_response_requests.append(f'{request.method} {request.url.path}')
                    or httpx2.Response(
                        404, json={'error': {'message': 'No response found.', 'type': 'invalid_request_error'}}
                    )
                )
            )
        ),
    ),
)


_expired_response_history: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content='go')]),
    ModelResponse(
        parts=[TextPart('The answer ')],
        model_name='gpt-5.6-sol',
        provider_name='openai',
        provider_response_id='resp_expired',
        state='suspended',
    ),
]


expired_response_agent = Agent(
    _expired_response_model,
    name='durability_expired_suspended_response',
    capabilities=[
        TemporalDurability(
            model_activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        )
    ],
)


@workflow.defn
class ExpiredSuspendedResponseWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> str:
        return (await expired_response_agent.run(message_history=messages)).output


async def test_durability_expired_suspended_response_is_not_retried(allow_model_requests: None, client: Client):
    """Resuming a suspended OpenAI background response after the provider deleted it fails the model activity on its
    first attempt: every retry would retrieve the same deleted response.

    The 404 comes from a `MockTransport` rather than a recording, since recording one needs a background response
    that has outlived the provider's retention window; what's under test is the activity's retry policy.
    """
    _expired_response_requests.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ExpiredSuspendedResponseWorkflow],
        plugins=[AgentPlugin(expired_response_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                ExpiredSuspendedResponseWorkflow.run,
                args=[_expired_response_history],
                id=ExpiredSuspendedResponseWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    activity_error = exc_info.value.cause
    assert isinstance(activity_error, ActivityError)
    assert activity_error.retry_state == RetryState.NON_RETRYABLE_FAILURE
    application_error = activity_error.cause
    assert isinstance(application_error, ApplicationError)
    assert (application_error.type, application_error.message) == snapshot(
        (
            'SuspendedResponseExpired',
            "The suspended response 'resp_expired' could not be resumed because its server-side job is no longer "
            'available (it may have expired).',
        )
    )
    assert _expired_response_requests == ['GET /v1/responses/resp_expired']


_expired_response_delegate = Agent(_expired_response_model, name='durability_expired_suspended_response_delegate')


async def check_background_job() -> str:
    return (await _expired_response_delegate.run(message_history=_expired_response_history)).output


expired_response_tool_agent = Agent(
    FunctionModel(lambda messages, info: ModelResponse(parts=[ToolCallPart('check_background_job', {})])),
    name='durability_expired_suspended_response_tool',
    toolsets=[FunctionToolset(tools=[check_background_job], id='background_job_toolset')],
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        )
    ],
)


@workflow.defn
class ExpiredSuspendedResponseToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await expired_response_tool_agent.run('check')).output


async def test_durability_tool_resuming_expired_suspended_response_is_not_retried(
    allow_model_requests: None, client: Client
):
    """A tool that resumes a sub-agent on history whose suspended response the provider deleted fails its activity on
    the first attempt, as the model activity does.
    """
    _expired_response_requests.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ExpiredSuspendedResponseToolWorkflow],
        plugins=[AgentPlugin(expired_response_tool_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                ExpiredSuspendedResponseToolWorkflow.run,
                id=ExpiredSuspendedResponseToolWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    activity_error = exc_info.value.cause
    assert isinstance(activity_error, ActivityError)
    assert activity_error.retry_state == RetryState.NON_RETRYABLE_FAILURE
    application_error = activity_error.cause
    assert isinstance(application_error, ApplicationError)
    assert application_error.type == 'SuspendedResponseExpired'
    assert _expired_response_requests == ['GET /v1/responses/resp_expired']


# --- Durability with tools ---


def _tool_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Model function that calls `get_country` tool then returns the result."""
    # Check if we already have a tool result
    for msg in reversed(messages):
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(content=f'The country is: {part.content}')])

    # First call: invoke the tool
    if info.function_tools:
        return ModelResponse(parts=[ToolCallPart(tool_name='get_country', args='{}')])

    return ModelResponse(parts=[TextPart(content='no tools')])  # pragma: no cover


durability_country_toolset = FunctionToolset[Deps](tools=[get_country], id='durability_country')


_tool_fn_model = FunctionModel(_tool_model_fn)


complex_durability = TemporalDurability[Deps](deps_type=Deps, activity_config=BASE_ACTIVITY_CONFIG)


complex_durable_agent = Agent(
    _tool_fn_model,
    deps_type=Deps,
    toolsets=[durability_country_toolset],
    capabilities=[complex_durability],
    name='durability_complex_agent',
)


@workflow.defn
class ComplexDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, deps: Deps) -> str:
        result = await complex_durable_agent.run(prompt, deps=deps)
        return result.output


async def test_durability_agent_with_tools_in_workflow(client: Client):
    """TemporalDurability wraps toolsets and routes tool calls through activities."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ComplexDurableAgentWorkflow],
        plugins=[AgentPlugin(complex_durable_agent)],
    ):
        output = await client.execute_workflow(
            ComplexDurableAgentWorkflow.run,
            args=['What country?', Deps(country='France')],
            id=ComplexDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'The country is: France'


# --- A capability operation called from the capability's own tool ---


def _operation_from_tool_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(content=str(part.content))])
    return ModelResponse(parts=[ToolCallPart(tool_name='lookup', args='{}')])


class _OperationFromTool(AbstractCapability[Any]):
    id = 'operation_from_tool'

    @durable_operation('fetch')
    async def fetch(self, ctx: RunContext[Any]) -> str:
        return activity.info().activity_type

    def get_toolset(self) -> FunctionToolset[Any]:
        toolset = FunctionToolset[Any](id=self.id)

        @toolset.tool
        async def lookup(ctx: RunContext[Any]) -> str:
            return await self.fetch(ctx)

        return toolset


_operation_from_tool_agent = Agent(
    FunctionModel(_operation_from_tool_model_fn),
    name='operation_from_tool',
    capabilities=[_OperationFromTool(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class OperationFromToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _operation_from_tool_agent.run(prompt)
        return result.output


async def test_durability_operation_called_from_a_tool_runs_in_the_tool_activity(client: Client):
    """The tool's activity records the operation's result, so it doesn't start an activity of its own."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OperationFromToolWorkflow],
        plugins=[AgentPlugin(_operation_from_tool_agent)],
    ):
        output = await client.execute_workflow(
            OperationFromToolWorkflow.run,
            args=['Hello'],
            id=OperationFromToolWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'agent__operation_from_tool__toolset__operation_from_tool__call_tool'


# --- The usage of capability operations that are in flight together with other work ---


def _operation_usage_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    parts = [part for message in messages for part in message.parts]
    prompt = next(part.content for part in parts if isinstance(part, UserPromptPart))
    if any(isinstance(part, ToolReturnPart) for part in parts):
        response = [TextPart('done')]
    elif prompt == 'two operations':
        response = [ToolCallPart('spend'), ToolCallPart('spend')]
    else:
        response = [ToolCallPart('spend'), ToolCallPart('quick', {'retry': prompt == 'tool retries'})]
    return ModelResponse(parts=response, usage=RequestUsage(input_tokens=1, output_tokens=1))


class _OperationUsage(AbstractCapability[None]):
    id = 'operation_usage'

    @durable_operation('spend')
    async def spend_operation(self, ctx: RunContext[None]) -> str:
        ctx.usage.incr(RunUsage(requests=1, input_tokens=100))
        return 'spent'

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=self.id)

        # Both tools run in workflow code, so `quick` always finishes while the operation's activity is in flight.
        @toolset.tool(metadata={'temporal': False})
        async def spend(ctx: RunContext[None]) -> str:
            return await self.spend_operation(ctx)

        @toolset.tool(metadata={'temporal': False})
        async def quick(ctx: RunContext[None], retry: bool) -> str:
            if retry:
                raise ModelRetry('try again')
            return 'ok'

        return toolset


_operation_usage_agent = Agent(
    FunctionModel(_operation_usage_model_fn),
    name='operation_usage',
    deps_type=type(None),
    capabilities=[_OperationUsage(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)

_operation_usage_seen: list[str] = []
"""The totals each execution of `OperationUsageWorkflow` ended with, replays included."""


@workflow.defn
class OperationUsageWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        usage = (await _operation_usage_agent.run(prompt)).usage
        totals = f'{usage.requests=} {usage.input_tokens=} {usage.tool_calls=}'
        _operation_usage_seen.append(totals)
        return totals


async def _run_operation_usage(client: Client, prompt: str) -> tuple[str, WorkflowHistory]:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OperationUsageWorkflow],
        plugins=[AgentPlugin(_operation_usage_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            OperationUsageWorkflow.run,
            args=[prompt],
            id=f'{OperationUsageWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        return await handle.result(), await handle.fetch_history()


async def _replay_operation_usage(history: WorkflowHistory) -> str:
    _operation_usage_seen.clear()
    await Replayer(
        workflows=[OperationUsageWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    [totals] = _operation_usage_seen
    return totals


def _patch_markers(history: WorkflowHistory) -> list[dict[str, object]]:
    return [
        json.loads(payload.data)
        for event in history.events
        if event.HasField('marker_recorded_event_attributes')
        for payloads in event.marker_recorded_event_attributes.details.values()
        for payload in payloads.payloads
    ]


def _never_counts(durability: TemporalDurability[None]) -> bool:
    return False


@pytest.mark.parametrize(
    ('prompt', 'expected', 'expected_without_patch'),
    [
        (
            'two operations',
            'usage.requests=4 usage.input_tokens=202 usage.tool_calls=2',
            'usage.requests=3 usage.input_tokens=102 usage.tool_calls=2',
        ),
        (
            'tool succeeds',
            'usage.requests=3 usage.input_tokens=102 usage.tool_calls=2',
            'usage.requests=2 usage.input_tokens=2 usage.tool_calls=2',
        ),
        (
            'tool retries',
            'usage.requests=3 usage.input_tokens=102 usage.tool_calls=1',
            'usage.requests=3 usage.input_tokens=102 usage.tool_calls=1',
        ),
    ],
)
async def test_durability_counts_the_usage_of_an_operation_in_flight_with_other_work(
    client: Client, monkeypatch: pytest.MonkeyPatch, prompt: str, expected: str, expected_without_patch: str
) -> None:
    """Also replayed by a worker without the patch, which drops the usage it can't tell apart but doesn't fail.

    Not a VCR test: a FunctionModel isolates Temporal markers and activities.
    """
    result, history = await _run_operation_usage(client, prompt)

    assert result == expected
    assert {'id': 'pydantic_ai:unit_usage', 'deprecated': True} in _patch_markers(history)
    assert await _replay_operation_usage(history) == expected

    # A release without the patch never asks about it.
    monkeypatch.setattr(TemporalDurability, '_counts_unit_usage', _never_counts)
    assert await _replay_operation_usage(history) == expected_without_patch


@pytest.mark.parametrize(
    ('prompt', 'expected'),
    [
        ('two operations', 'usage.requests=3 usage.input_tokens=102 usage.tool_calls=2'),
        ('tool succeeds', 'usage.requests=2 usage.input_tokens=2 usage.tool_calls=2'),
        ('tool retries', 'usage.requests=3 usage.input_tokens=102 usage.tool_calls=1'),
    ],
)
@pytest.mark.parametrize(
    ('hook', 'earlier'),
    [
        pytest.param('_records_unit_usage', False, id='recorded by an earlier release'),
        pytest.param('_counts_unit_usage', _never_counts, id='got past the result without the marker'),
    ],
)
async def test_durability_operation_usage_history_recorded_before_the_patch_replays_with_its_totals(
    client: Client, monkeypatch: pytest.MonkeyPatch, prompt: str, expected: str, hook: str, earlier: object
) -> None:
    """A history without the marker replays adding what it added when recorded.

    Earlier releases recorded no `usage_is_own`. A history can also hold it and no marker: a worker on this release ran
    the activity, and the workflow got past its result on an earlier one.

    Not a VCR test: a FunctionModel isolates Temporal markers and activities.
    """
    with monkeypatch.context() as before:
        before.setattr(TemporalDurability, hook, earlier)
        result, history = await _run_operation_usage(client, prompt)

    assert result == expected
    assert 'pydantic_ai:unit_usage' not in [marker['id'] for marker in _patch_markers(history)]
    assert await _replay_operation_usage(history) == expected


_patch_answers: list[tuple[bool, bool]] = []


@workflow.defn
class DeprecatedPatchWorkflow:
    @workflow.run
    async def run(self, asks: bool) -> None:
        if asks:
            answers: list[bool] = []
            for _ in range(2):
                workflow.deprecate_patch('example')
                answers.append(workflow.patched('example'))
            _patch_answers.append((answers[0], answers[1]))


@workflow.defn(name='DeprecatedPatchWorkflow')
class AsksForADeprecatedPatch:
    @workflow.run
    async def run(self, asks: bool) -> None:
        await DeprecatedPatchWorkflow().run(True)


@pytest.mark.parametrize(('recorded_asking', 'answer'), [(True, True), (False, False)])
async def test_temporal_patched_after_deprecate_patch_gives_the_answer_it_settled(
    client: Client, recorded_asking: bool, answer: bool
) -> None:
    """Pins the SDK behavior the unit usage marker rests on.

    A fresh execution gets `True` and records one deprecated marker. A history that got past this point on code that
    didn't ask gets `False`, and records nothing.

    Not a VCR test: no model is involved, only the Temporal SDK's patching.
    """
    _patch_answers.clear()
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[DeprecatedPatchWorkflow], workflow_runner=UnsandboxedWorkflowRunner()
    ):
        handle = await client.start_workflow(
            DeprecatedPatchWorkflow.run,
            args=[recorded_asking],
            id=f'{DeprecatedPatchWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await handle.result()
        history = await handle.fetch_history()

    assert _patch_markers(history) == ([{'id': 'example', 'deprecated': True}] if recorded_asking else [])
    _patch_answers.clear()
    await Replayer(workflows=[AsksForADeprecatedPatch], workflow_runner=UnsandboxedWorkflowRunner()).replay_workflow(
        history
    )
    assert _patch_answers == [(answer, answer)]


def test_durability_image_output_rejected():
    """TemporalDurability rejects image output rather than letting it fail on payload size."""
    agent = Agent(_durability_fn_model, name='test', capabilities=[TemporalDurability()])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    with pytest.raises(UserError) as exc_info:
        bound._validate_model_request_parameters(  # pyright: ignore[reportPrivateUsage]
            ModelRequestParameters(allow_image_output=True),
        )
    assert str(exc_info.value) == snapshot(
        'Image output is not supported with Temporal because the image would ride the activity payload, '
        'which is capped by the server blob-size limit (2MB by default, leaving about 1.5MB of raw image '
        'bytes once base64-encoded).'
    )


def test_durability_temporal_activities_with_toolsets():
    """temporal_activities includes toolset activities for agent's toolsets."""
    agent = Agent(
        _durability_fn_model,
        name='test',
        toolsets=[FunctionToolset(id='test_toolset')],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    # 5 base activities + call/validation activities for both function toolsets + the external-event `ask`
    assert len(bound.temporal_activities) == 10


def test_durability_duplicate_toolset_id_rejected():
    """Two distinct toolsets under one `id` are rejected at binding time.

    The registry maps `id` → activity wrapper, so a duplicate would silently replace the
    first entry and route both toolsets' calls through the last one's activities.
    """
    with pytest.raises(UserError, match="Two toolsets have the same `id` 'dup'"):
        Agent(
            _durability_fn_model,
            name='durability_dup_toolset',
            toolsets=[FunctionToolset(id='dup'), FunctionToolset(id='dup')],
            capabilities=[TemporalDurability()],
        )


def test_durability_same_toolset_instance_reused():
    """The same toolset instance appearing twice maps to one wrapper, not an `id` conflict.

    Its activities must register with the worker exactly once — Temporal rejects duplicate
    activity names at worker start.
    """
    ts = FunctionToolset[Any](id='shared_fn')
    agent = Agent(
        _durability_fn_model,
        name='durability_shared_toolset',
        toolsets=[ts, ts],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    # 5 base activities + call/validation activities for <agent> and the shared toolset (once) + the external-event `ask`
    assert len(bound.temporal_activities) == 10


@dataclass
class _SkipRequestAfterDurability(AbstractCapability[None]):
    """Skip the model request after `TemporalDurability.before_model_request` runs."""

    def get_ordering(self) -> CapabilityOrdering | None:
        return CapabilityOrdering(position='innermost', wrapped_by=[TemporalDurability])

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        raise SkipModelRequest(ModelResponse(parts=[TextPart(content='skipped')]))


async def test_durability_continue_as_new_none_is_passthrough():
    agent = Agent(
        TestModel(),
        name='can_none_passthrough',
        deps_type=NoneType,
        capabilities=[TemporalDurability(), _SkipRequestAfterDurability()],
    )

    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.info',
            return_value=SimpleNamespace(is_continue_as_new_suggested=lambda: True),
        ),
    ):
        result = await agent.run('hello')

    assert result.output == 'skipped'


async def test_durability_continue_as_new_deferred_by_user_callable():
    """Returning without calling `workflow.continue_as_new()` lets the model request proceed."""
    received_run_steps: list[int] = []

    def continue_as_new(ctx: RunContext[None]) -> None:
        received_run_steps.append(ctx.run_step)

    agent = Agent(
        TestModel(),
        name='can_deferred',
        deps_type=NoneType,
        capabilities=[
            TemporalDurability(continue_as_new=continue_as_new),
            _SkipRequestAfterDurability(),
        ],
    )

    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.info',
            return_value=SimpleNamespace(is_continue_as_new_suggested=lambda: True),
        ),
    ):
        result = await agent.run('hello')

    assert result.output == 'skipped'
    assert received_run_steps == [1]


async def test_durability_continue_as_new_outside_workflow_is_passthrough():
    received_contexts: list[RunContext[None]] = []

    def continue_as_new(ctx: RunContext[None]) -> None:  # pragma: no cover
        received_contexts.append(ctx)

    agent = Agent(
        TestModel(),
        name='can_outside_workflow',
        deps_type=NoneType,
        capabilities=[
            TemporalDurability(continue_as_new=continue_as_new),
            _SkipRequestAfterDurability(),
        ],
    )

    result = await agent.run('hello')

    assert result.output == 'skipped'
    assert received_contexts == []


async def test_durability_continue_as_new_not_suggested_is_passthrough():
    received_contexts: list[RunContext[None]] = []

    def continue_as_new(ctx: RunContext[None]) -> None:  # pragma: no cover
        received_contexts.append(ctx)

    agent = Agent(
        TestModel(),
        name='can_not_suggested',
        deps_type=NoneType,
        capabilities=[
            TemporalDurability(continue_as_new=continue_as_new),
            _SkipRequestAfterDurability(),
        ],
    )

    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.info',
            return_value=SimpleNamespace(is_continue_as_new_suggested=lambda: False),
        ),
    ):
        result = await agent.run('hello')

    assert result.output == 'skipped'
    assert received_contexts == []


# --- temporalize returning non-TemporalWrapperToolset (passthrough / unwrapped leaf) ---


def test_durability_non_temporal_wrapper_toolset_not_in_registry():
    """When temporalize returns a non-TemporalWrapperToolset, it's not added to the registry."""
    agent = Agent(
        _durability_fn_model,
        name='external_ts_test',
        toolsets=[ExternalToolset(tool_defs=[ToolDefinition(name='ext_tool')], id='ext')],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    # ExternalToolset is not wrapped into a TemporalWrapperToolset by the default
    # temporalize_toolset, so 'ext' should not appear in _toolsets_by_id.
    assert 'ext' not in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]
    # The agent's built-in <agent> FunctionToolset IS wrapped.
    assert '<agent>' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]


# --- get_wrapper_toolset returns None when no temporal toolsets ---


def test_durability_get_wrapper_toolset_returns_none():
    """get_wrapper_toolset returns None when `_toolsets_by_id` is empty."""
    # An unbound capability has an empty registry — `for_agent` is what populates it.
    durability = TemporalDurability()
    assert len(durability._toolsets_by_id) == 0  # pyright: ignore[reportPrivateUsage]

    dummy_toolset = FunctionToolset[object](id='dummy')
    assert durability.get_wrapper_toolset(dummy_toolset) is None


# --- get_wrapper_toolset swap returns unchanged toolset ---


def test_durability_get_wrapper_toolset_swap_unchanged():
    """get_wrapper_toolset's swap returns a toolset unchanged if its ID is not in the registry."""
    agent = Agent(_durability_fn_model, name='swap_test', capabilities=[TemporalDurability()])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    # Create a new toolset not registered with this durability
    unregistered_toolset = FunctionToolset(id='unregistered')
    result = bound.get_wrapper_toolset(unregistered_toolset)
    # The toolset should be returned as-is since its ID is not in the registry
    assert result is unregistered_toolset


_withdrawn_tool_agent = withdrawn_tool_agent(
    'durability_withdrawn_tool_agent', TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)
)


@workflow.defn
class WithdrawnToolWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await spent_returns(_withdrawn_tool_agent)


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_durability_refuses_a_call_to_a_withdrawn_still_defined_tool_behind_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker refuses a call to a tool a `before_model_request` hook left out.

    A history recorded before ran that call in a tool call activity, so replaying it under this code must run it
    too, not go on to the next model request. Faking `workflow.patched` off for this patch stands in for the code
    before the upgrade, which never called it; without the gate, replaying that history fails. Unsandboxed, so the
    fake reaches workflow code.
    """
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:refuse_calls_to_withdrawn_tools' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WithdrawnToolWorkflow],
        plugins=[AgentPlugin(_withdrawn_tool_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            WithdrawnToolWorkflow.run,
            id=f'{WithdrawnToolWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == (
            ['used up', "Tool 'spent' is no longer available, so it wasn't run."] if patched else ['used up', 'used up']
        )
    monkeypatch.undo()

    history = await handle.fetch_history()
    model_request = 'agent__durability_withdrawn_tool_agent__model_request'
    tool_call = 'agent__durability_withdrawn_tool_agent__toolset__<agent>__call_tool'
    assert scheduled_activity_types(history) == (
        [model_request, tool_call, model_request, model_request]
        if patched
        else [model_request, tool_call, model_request, tool_call, model_request]
    )

    def replayer() -> Replayer:
        return Replayer(
            workflows=[WithdrawnToolWorkflow],
            plugins=[PydanticAIPlugin()],
            workflow_runner=UnsandboxedWorkflowRunner(),
        )

    replay = await replayer().replay_workflow(history)
    assert replay.replay_failure is None

    if not patched:

        async def ungated(self: TemporalDurability[None], ctx: RunContext[None]) -> bool:
            return True

        monkeypatch.setattr(TemporalDurability, '_refuses_calls_to_withdrawn_tools', ungated)
        replay = await replayer().replay_workflow(history, raise_on_replay_failure=False)
        assert isinstance(replay.replay_failure, NondeterminismError)


_queued_output_agent = queued_output_agent(
    'durability_queued_output_agent', TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)
)


@workflow.defn
class QueuedOutputWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await output_outcomes(_queued_output_agent)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_durability_refuses_an_output_with_queued_content_behind_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a history with the patch marker refuses an output tool call made while content is queued.

    A history recorded before accepted that output, and the end-of-run drain sent the content in another model
    request. That's the same activities with a different request, which Temporal doesn't check, so the gate is what
    keeps such a history replaying as it ran. Faking `workflow.patched` off for this patch stands in for the code
    before the upgrade, which never called it. Unsandboxed, so the fake reaches workflow code.
    """
    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:refuse_output_while_pending' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[QueuedOutputWorkflow],
        plugins=[AgentPlugin(_queued_output_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            QueuedOutputWorkflow.run,
            id=f'{QueuedOutputWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == (['retried', 'success'] if patched else ['success', 'success'])
    monkeypatch.undo()

    history = await handle.fetch_history()
    model_request = 'agent__durability_queued_output_agent__model_request'
    tool_call = 'agent__durability_queued_output_agent__toolset__<agent>__call_tool'
    assert scheduled_activity_types(history) == [model_request, tool_call, model_request]

    replay = await Replayer(
        workflows=[QueuedOutputWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None


async def test_durability_refuses_an_output_with_queued_content_outside_a_workflow() -> None:
    """Outside a workflow nothing was recorded, so the output is refused without asking `workflow.patched`."""
    assert await output_outcomes(_queued_output_agent) == ['retried', 'success']


def test_durability_tool_metadata_disables_activity():
    """Tool metadata={'temporal': False} disables activity wrapping for that tool."""

    async def slow_tool() -> str:
        # Registered with the toolset; the test only verifies wrapping.
        return 'slow'  # pragma: no cover

    toolset = FunctionToolset[object](id='meta_toolset')
    toolset.add_function(slow_tool, metadata={'temporal': False})

    agent = Agent(
        _durability_fn_model,
        name='meta_disable_test',
        toolsets=[toolset],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    # Should have wrapped the toolset (capability discovered it at for_agent time);
    # the per-tool skip is applied at call time via resolve_tool_activity_config.
    assert 'meta_toolset' in bound._toolsets_by_id  # pyright: ignore[reportPrivateUsage]


# --- Tool results completed in one workflow task replay in recorded order ---
#
# Both tool tasks come back from one `asyncio.wait` call, whose `done` set iterates in an order that
# follows task identity, so a worker replaying the history can iterate it differently than the
# worker that recorded it. Each `FunctionToolResultEvent` is one event-handler activity, and Temporal
# matches activities on replay by type and sequence, not by input: a replay that reorders the result
# events hands each handler activity the other tool's result without a nondeterminism error.
# https://github.com/pydantic/pydantic-ai/issues/11182

_COMPLETION_ORDER_TOOLS = ('completion_order_tool_a', 'completion_order_tool_b')


@dataclass
class _CompletionOrderGate:
    """Holds both tool activities until the test releases them, so they complete together."""

    arrived: set[str] = field(default_factory=set[str])
    both_arrived: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


_completion_order_gate = _CompletionOrderGate()


async def _completion_order_gated(name: str) -> str:
    _completion_order_gate.arrived.add(name)
    if _completion_order_gate.arrived == set(_COMPLETION_ORDER_TOOLS):
        _completion_order_gate.both_arrived.set()
    await _completion_order_gate.release.wait()
    return f'{name} done'


async def completion_order_tool_a() -> str:
    return await _completion_order_gated('completion_order_tool_a')


async def completion_order_tool_b() -> str:
    return await _completion_order_gated('completion_order_tool_b')


async def _completion_order_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    if len(messages) == 1:
        yield {
            0: DeltaToolCall(name='completion_order_tool_a', json_args='{}', tool_call_id='call_a'),
            1: DeltaToolCall(name='completion_order_tool_b', json_args='{}', tool_call_id='call_b'),
        }
    else:
        yield 'done'


async def _completion_order_event_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


_completion_order_agent = Agent(
    FunctionModel(stream_function=_completion_order_model),
    name='durability_completion_order',
    tools=[completion_order_tool_a, completion_order_tool_b],
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_completion_order_event_handler)
    ],
)


@workflow.defn
class CompletionOrderWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _completion_order_agent.run(prompt)).output


class _CompletionOrderPart(TypedDict):
    tool_call_id: str


class _CompletionOrderEvent(TypedDict):
    event_kind: str
    part: _CompletionOrderPart


class _CompletionOrderActivityInput(TypedDict):
    event: _CompletionOrderEvent | list[_CompletionOrderEvent]


_completion_order_activity_input_ta = TypeAdapter(_CompletionOrderActivityInput)


def _completion_order_event_key(data: bytes) -> tuple[tuple[str, str], ...]:
    """The events one event-handler activity carries: a single event, or a burst of them under batched dispatch."""
    payload = _completion_order_activity_input_ta.validate_json(data)['event']
    events = payload if isinstance(payload, list) else [payload]
    return tuple((event['event_kind'], event['part']['tool_call_id']) for event in events)


_completion_order_replayed_inputs: list[tuple[tuple[str, str], ...]] = []


class _CompletionOrderInterceptor(Interceptor):
    """Records the input of each event-handler activity the replayed workflow schedules."""

    def workflow_interceptor_class(self, input: WorkflowInterceptorClassInput) -> type[WorkflowInboundInterceptor]:
        return _CompletionOrderInboundInterceptor


class _CompletionOrderInboundInterceptor(WorkflowInboundInterceptor):
    def init(self, outbound: WorkflowOutboundInterceptor) -> None:
        super().init(_CompletionOrderOutboundInterceptor(outbound))


class _CompletionOrderOutboundInterceptor(WorkflowOutboundInterceptor):
    def start_activity(self, input: StartActivityInput) -> ActivityHandle[object]:
        if input.activity.endswith('__event_stream_handler'):
            payload = workflow.payload_converter().to_payloads([input.args[0]])[0]
            _completion_order_replayed_inputs.append(_completion_order_event_key(payload.data))
        return super().start_activity(input)


def _completion_order_workflow_worker(client: Client, task_queue: str, *, max_cached_workflows: int) -> Worker:
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[CompletionOrderWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        max_cached_workflows=max_cached_workflows,
    )


@dataclass
class _CompletionOrderWait:
    """How an `asyncio.wait` that returns both tool tasks iterates its `done` set: by task name, either way round."""

    reverse: bool = False
    tools_done_together: bool = False


def _completion_order_task_name(future: asyncio.Future[object]) -> str:
    # Temporal's workflow loop appends ` (workflow: ..., id: ..., run: ...)` to every task name.
    return future.get_name().partition(' (')[0] if isinstance(future, asyncio.Task) else ''


class _CompletionOrderDoneSet(set[asyncio.Future[object]]):
    """A `done` set that iterates by task name, one of the orders a plain set can produce."""

    def __init__(self, done: Iterable[asyncio.Future[object]], *, reverse: bool):
        super().__init__(done)
        self.reverse = reverse

    def __iter__(self) -> Iterator[asyncio.Future[object]]:
        return iter(sorted(super().__iter__(), key=_completion_order_task_name, reverse=self.reverse))


@pytest.fixture
def completion_order_wait(monkeypatch: pytest.MonkeyPatch) -> _CompletionOrderWait:
    order = _CompletionOrderWait()
    real_wait = asyncio.wait

    async def wait(
        fs: Iterable[asyncio.Future[object]], *, timeout: float | None = None, return_when: str = asyncio.ALL_COMPLETED
    ) -> tuple[set[asyncio.Future[object]], set[asyncio.Future[object]]]:
        done, pending = await real_wait(fs, timeout=timeout, return_when=return_when)
        if not set(_COMPLETION_ORDER_TOOLS) <= {_completion_order_task_name(future) for future in done}:
            return done, pending
        order.tools_done_together = True
        return _CompletionOrderDoneSet(done, reverse=order.reverse), pending

    monkeypatch.setattr(asyncio, 'wait', wait)
    return order


async def test_tool_results_completed_together_replay_in_recorded_order(
    client: Client, completion_order_wait: _CompletionOrderWait
):
    """A replay that iterates the `done` set the other way round schedules the event-handler inputs it recorded.

    Both tool completions land in one workflow task by construction: the workflow worker stops while the tools are
    held, the tools are released, and a fresh workflow worker starts once history holds both completions. The
    recording iterates `done` in call order and the replay in reverse; the replay must still send each handler
    activity the result the history holds for it. The workers and the replayer run unsandboxed so the patched
    `asyncio.wait` and the gate are the module state the workflow and the tools see.
    """
    global _completion_order_gate
    _completion_order_gate = _CompletionOrderGate()
    task_queue = f'completion-order-{uuid.uuid4()}'
    with anyio.fail_after(30):
        # Activities only: this worker has no workflows, so it never polls workflow tasks.
        async with Worker(client, task_queue=task_queue, plugins=[AgentPlugin(_completion_order_agent)]):
            # No cache, so no sticky queue holds the next workflow task for the stopped worker.
            async with _completion_order_workflow_worker(client, task_queue, max_cached_workflows=0):
                handle = await client.start_workflow(
                    CompletionOrderWorkflow.run, args=['go'], id=task_queue, task_queue=task_queue
                )
                await _completion_order_gate.both_arrived.wait()
            _completion_order_gate.release.set()
            # The next workflow task only starts once history holds both tool completions.
            events = handle.fetch_history_events(wait_new_event=True)
            tool_activities: set[int] = set()
            completed = 0
            while completed < len(_COMPLETION_ORDER_TOOLS):
                event = await anext(events)
                if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED:
                    if event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__call_tool'):
                        tool_activities.add(event.event_id)
                elif event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_COMPLETED:
                    completed += event.activity_task_completed_event_attributes.scheduled_event_id in tool_activities
            async with _completion_order_workflow_worker(client, task_queue, max_cached_workflows=100):
                assert await handle.result() == 'done'
        history = await handle.fetch_history()

    recorded = [
        _completion_order_event_key(event.activity_task_scheduled_event_attributes.input.payloads[0].data)
        for event in history.events
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__event_stream_handler')
    ]
    assert [event for burst in recorded for event in burst] == [
        ('function_tool_call', 'call_a'),
        ('function_tool_call', 'call_b'),
        ('function_tool_result', 'call_a'),
        ('function_tool_result', 'call_b'),
    ]
    # Only call events share an activity; each result keeps one of its own. How the calls group depends on when the
    # dispatcher wakes, so only their being calls is pinned.
    assert recorded[-2:] == [(('function_tool_result', 'call_a'),), (('function_tool_result', 'call_b'),)]
    assert all(kind == 'function_tool_call' for burst in recorded[:-2] for kind, _ in burst)

    completion_order_wait.reverse = True
    completion_order_wait.tools_done_together = False
    _completion_order_replayed_inputs.clear()
    await Replayer(
        workflows=[CompletionOrderWorkflow],
        plugins=[AgentPlugin(_completion_order_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=client.data_converter,
        interceptors=[_CompletionOrderInterceptor()],
    ).replay_workflow(history)
    assert completion_order_wait.tools_done_together
    assert _completion_order_replayed_inputs == recorded


# --- Dynamic builtin tools select-by-model ---

_durability_builtin_tool_agent = Agent(
    web_search_builtin_model,
    name='durability_builtin_tool_dynamic_agent',
    capabilities=[
        NativeTool(_select_builtin_tool),
        TemporalDurability(
            models={'code': code_execution_builtin_model},
            activity_config=BASE_ACTIVITY_CONFIG,
        ),
    ],
)


@workflow.defn
class DurabilityBuiltinToolWorkflow:
    @workflow.run
    async def run(self, prompt: str, model_id: str | None = None) -> str:
        result = await _durability_builtin_tool_agent.run(prompt, model=model_id)
        return result.output


async def test_durability_dynamic_builtin_tools_select_by_model(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_temporal_dynamic_builtin_tools_select_by_model`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityBuiltinToolWorkflow],
        plugins=[AgentPlugin(_durability_builtin_tool_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityBuiltinToolWorkflow.run,
            args=['Hello', None],
            id='DurabilityBuiltinToolWorkflow_default',
            task_queue=TASK_QUEUE,
        )
        assert output == 'search model'
        assert isinstance(web_search_builtin_model.last_model_request_parameters, ModelRequestParameters)
        assert web_search_builtin_model.last_model_request_parameters.native_tools
        assert isinstance(web_search_builtin_model.last_model_request_parameters.native_tools[0], WebSearchTool)

        output = await client.execute_workflow(
            DurabilityBuiltinToolWorkflow.run,
            args=['Hello', 'code'],
            id='DurabilityBuiltinToolWorkflow_code',
            task_queue=TASK_QUEUE,
        )
        assert output == 'code model'
        assert isinstance(code_execution_builtin_model.last_model_request_parameters, ModelRequestParameters)
        assert code_execution_builtin_model.last_model_request_parameters.native_tools
        assert isinstance(
            code_execution_builtin_model.last_model_request_parameters.native_tools[0],
            CodeExecutionTool,
        )


# --- @agent.toolset returning a FunctionToolset ---


def _durability_my_dynamic_toolset(ctx: RunContext[DynamicToolsetDeps]) -> FunctionToolset[DynamicToolsetDeps]:
    toolset = FunctionToolset[DynamicToolsetDeps](id='durability_dynamic_weather')

    @toolset.tool_plain
    def get_dynamic_weather(location: str) -> str:
        """Get the weather for a location."""
        user = ctx.deps.user_name
        return f'Weather in {location} for {user}: sunny.'

    return toolset


_durability_dynamic_toolset_agent = Agent(
    TestModel(),
    name='durability_dynamic_toolset_agent',
    deps_type=DynamicToolsetDeps,
    toolsets=[DynamicToolset(_durability_my_dynamic_toolset, id='durability_my_dynamic_tools')],
    capabilities=[
        TemporalDurability[DynamicToolsetDeps](deps_type=DynamicToolsetDeps, activity_config=BASE_ACTIVITY_CONFIG)
    ],
)


@workflow.defn
class DurabilityDynamicToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, deps: DynamicToolsetDeps) -> str:
        result = await _durability_dynamic_toolset_agent.run(prompt, deps=deps)
        return result.output


async def test_durability_dynamic_toolset_in_workflow(client: Client):
    """Capability-path equivalent of `test_dynamic_toolset_in_workflow`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityDynamicToolsetAgentWorkflow],
        plugins=[AgentPlugin(_durability_dynamic_toolset_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityDynamicToolsetAgentWorkflow.run,
            args=['Get the weather for London', DynamicToolsetDeps(user_name='Alice')],
            id='test_durability_dynamic_toolset_workflow',
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('{"get_dynamic_weather":"Weather in a for Alice: sunny."}')


# --- ToolReturn metadata round-trip ---


def _durability_tool_return_metadata_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('durability_analyze_data', {})])
    else:
        return ModelResponse(parts=[TextPart('done')])


_durability_tool_return_metadata_agent = Agent(
    FunctionModel(_durability_tool_return_metadata_model),
    name='durability_tool_return_metadata_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_durability_tool_return_metadata_agent.tool_plain
def durability_analyze_data() -> ToolReturn:
    return ToolReturn(
        return_value='analysis result',
        content='extra content for model',
        metadata={'key': 'value', 'count': 42},
    )


@workflow.defn
class DurabilityToolReturnMetadataWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        result = await _durability_tool_return_metadata_agent.run(prompt)
        return result.all_messages()


async def test_durability_tool_return_metadata_survives(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_tool_return_metadata_survives_temporal`.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/4676 — `ToolReturn`
    `metadata` and `content` survive Temporal serialization on the capability path too.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityToolReturnMetadataWorkflow],
        plugins=[AgentPlugin(_durability_tool_return_metadata_agent)],
    ):
        messages = await client.execute_workflow(
            DurabilityToolReturnMetadataWorkflow.run,
            args=['analyze'],
            id=DurabilityToolReturnMetadataWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='analyze', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='durability_analyze_data', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=IsInt(), output_tokens=IsInt()),
                model_name='function:_durability_tool_return_metadata_model:',
                model_id='function:function:_durability_tool_return_metadata_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='durability_analyze_data',
                        content='analysis result',
                        tool_call_id=IsStr(),
                        metadata={'key': 'value', 'count': 42},
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(content='extra content for model', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=IsInt(), output_tokens=IsInt()),
                model_name='function:_durability_tool_return_metadata_model:',
                model_id='function:function:_durability_tool_return_metadata_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


# --- Deferred tool reveal round-trip ---


def _durability_reveal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    tool_names = {tool.name for tool in info.function_tools}
    responses = sum(isinstance(message, ModelResponse) for message in messages)
    if responses == 0:
        assert 'durability_refund' not in tool_names
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'}, tool_call_id='load')])
    if responses == 1:
        assert 'durability_refund' in tool_names
        return ModelResponse(parts=[ToolCallPart('durability_refund', {}, tool_call_id='refund')])
    if responses == 2:
        assert 'durability_hidden' not in tool_names
        return ModelResponse(parts=[ToolCallPart('durability_opener', {}, tool_call_id='open')])
    if responses == 3:
        assert 'durability_hidden' in tool_names
        return ModelResponse(parts=[ToolCallPart('durability_hidden', {}, tool_call_id='hidden')])
    return ModelResponse(parts=[TextPart('done')])


_durability_billing = Capability[None](id='billing', defer_loading=True)


@_durability_billing.tool
def durability_refund(ctx: RunContext[None]) -> str:
    # The always-visible check exercises the availability snapshot carried across the activity
    # boundary: `durability_opener` is never revealed, so the `discovered_tool_names` fallback
    # alone would answer False for it inside the activity.
    return (
        f'refund available: {ctx.is_tool_available("durability_refund")}, '
        f'opener available: {ctx.is_tool_available("durability_opener")}'
    )


_durability_reveal_agent = Agent(
    FunctionModel(_durability_reveal_model),
    name='durability_reveal_agent',
    deps_type=type(None),
    capabilities=[_durability_billing, TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_durability_reveal_agent.tool
def durability_opener(ctx: RunContext[None]) -> ToolReturn[str]:
    return ToolReturn(
        return_value='opened',
        tools=['durability_hidden'],
    )


@_durability_reveal_agent.tool_plain(defer_loading=True)
def durability_hidden() -> str:
    return 'secret'


@workflow.defn
class DurabilityRevealWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        result = await _durability_reveal_agent.run(prompt)
        return result.all_messages()


async def test_durability_tool_reveals_survive_workflow_and_activity(allow_model_requests: None, client: Client):
    """Capability and activity-authored reveals both become durable history facts."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityRevealWorkflow],
        plugins=[AgentPlugin(_durability_reveal_agent)],
    ):
        messages = await client.execute_workflow(
            DurabilityRevealWorkflow.run,
            args=['refund and open'],
            id=DurabilityRevealWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    deltas = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]
    assert [(part.tools_added, part.tool_call_id) for part in deltas] == [
        (['durability_refund'], 'load'),
        (['durability_hidden'], 'open'),
    ]
    returns = {
        part.tool_name: part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert returns['durability_refund'] == 'refund available: True, opener available: True'
    assert returns['durability_opener'] == 'opened'


# A fallback model cannot exercise Temporal's re-preparation seam: `FallbackModel.request()`
# prepares the history separately for every inner model, so the required mutation would still pass.
# Use raw model IDs across workflow executions instead, so only the worker-side concrete model can
# project the serialized reveal history.
def _cross_model_reveal_secondary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    parts = [part for message in messages for part in message.parts]
    assert not any(isinstance(part, ToolAvailabilityDeltaPart) for part in parts)
    assert any(
        isinstance(part, UserPromptPart)
        and part.content == '<system>The following tool(s) are now available: `cross_model_refund`</system>'
        for part in parts
    )
    assert 'cross_model_refund' in {tool.name for tool in info.function_tools}
    if not any(isinstance(part, ToolReturnPart) and part.tool_name == 'cross_model_refund' for part in parts):
        return ModelResponse(parts=[ToolCallPart('cross_model_refund', {}, tool_call_id='refund')])
    return ModelResponse(parts=[TextPart('refund complete')])


def _cross_model_reveal_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    deltas = [part for message in messages for part in message.parts if isinstance(part, ToolAvailabilityDeltaPart)]
    if not deltas:
        return ModelResponse(
            parts=[ToolCallPart('load_capability', {'id': 'cross-model-billing'}, tool_call_id='load')]
        )
    assert [(part.tools_added, part.tool_call_id) for part in deltas] == [(['cross_model_refund'], 'load')]
    return ModelResponse(parts=[TextPart('capability loaded')], usage=RequestUsage(input_tokens=1, output_tokens=1))


def _infer_cross_model(model_id: Any, **kwargs: Any) -> Model:
    if model := _cross_model_reveal_models.get(str(model_id)):
        return model
    return infer_model(model_id, **kwargs)


_cross_model_reveal_models = {
    'openai:cross-model-secondary': FunctionModel(
        _cross_model_reveal_secondary,
        model_name='cross-model-secondary',
        profile=ModelProfile(),
    ),
    'anthropic:cross-model-primary': FunctionModel(
        _cross_model_reveal_primary,
        model_name='cross-model-primary',
        profile=ModelProfile(tool_addition_mode='by_reference', tool_deferral_mode='standalone'),
    ),
}


_cross_model_billing = Capability[None](id='cross-model-billing', defer_loading=True)


@_cross_model_billing.tool
def cross_model_refund(ctx: RunContext[None]) -> str:
    return f'refund available in activity: {ctx.is_tool_available("cross_model_refund")}'


_cross_model_reveal_base_agent = Agent(
    _cross_model_reveal_models['openai:cross-model-secondary'],
    name='cross_model_reveal_agent',
    deps_type=type(None),
    capabilities=[
        _cross_model_billing,
    ],
)


_cross_model_reveal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    _cross_model_reveal_base_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@dataclass
class CrossModelRevealResult:
    output: str
    messages: list[ModelMessage]


@workflow.defn
class CrossModelRevealWorkflow:
    @workflow.run
    async def run(
        self, prompt: str, model_id: str, message_history: list[ModelMessage] | None
    ) -> CrossModelRevealResult:
        result = await _cross_model_reveal_agent.run(prompt, model=model_id, message_history=message_history)
        return CrossModelRevealResult(output=result.output, messages=result.all_messages())


async def test_durability_reprepares_reveal_history_for_different_model(client: Client):
    """A serialized reveal is projected onto a different model's channel in a later workflow.

    Raw model IDs keep message preparation out of the workflow. The channel-bearing primary
    authors the reveal; the channel-less secondary receives an announcement, then calls the
    newly available tool inside an activity.
    """
    with patch(
        'pydantic_ai.durable_exec.temporal._model.models.infer_model',
        side_effect=_infer_cross_model,
    ):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[CrossModelRevealWorkflow],
            plugins=[AgentPlugin(_cross_model_reveal_agent)],
        ):
            first = await client.execute_workflow(
                CrossModelRevealWorkflow.run,
                args=['load refund capability', 'anthropic:cross-model-primary', None],
                id=f'{CrossModelRevealWorkflow.__name__}-primary',
                task_queue=TASK_QUEUE,
            )
            second = await client.execute_workflow(
                CrossModelRevealWorkflow.run,
                args=['issue refund', 'openai:cross-model-secondary', first.messages],
                id=f'{CrossModelRevealWorkflow.__name__}-secondary',
                task_queue=TASK_QUEUE,
            )

    assert first.output == 'capability loaded'
    assert second.output == 'refund complete'
    tool_return = next(
        part.content
        for message in second.messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'cross_model_refund'
    )
    assert tool_return == 'refund available in activity: True'


# --- Toolsets at runtime ---


def _runtime_tool_model(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('runtime_tool', {}, tool_call_id='call-1')])


_runtime_tool_agent = Agent(
    FunctionModel(_runtime_tool_model),
    name='runtime_tool_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


async def _opted_out_runtime_tool() -> str:
    return 'tool-result'


# Rejected before any tool runs.
async def _not_opted_out_runtime_tool() -> str:  # pragma: no cover
    return 'other-result'


@workflow.defn
class DurabilityOptedOutRuntimeFunctionToolsetWorkflow:
    @workflow.run
    async def run(self, partially_opted_out: bool) -> str:
        toolset = FunctionToolset(id='runtime')
        toolset.add_function(_opted_out_runtime_tool, name='runtime_tool', metadata={'temporal': False})
        if partially_opted_out:
            toolset.add_function(_not_opted_out_runtime_tool)
        return (await _runtime_tool_agent.run('use the tool', toolsets=[toolset])).output


async def test_durability_runtime_function_toolset_opt_out(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityOptedOutRuntimeFunctionToolsetWorkflow],
        plugins=[AgentPlugin(_runtime_tool_agent)],
    ):
        assert (
            await client.execute_workflow(
                DurabilityOptedOutRuntimeFunctionToolsetWorkflow.run,
                args=[False],
                id=f'{DurabilityOptedOutRuntimeFunctionToolsetWorkflow.__name__}-full',
                task_queue=TASK_QUEUE,
            )
            == 'done'
        )
        with workflow_raises(
            UserError,
            snapshot(
                "FunctionToolset 'runtime' cannot be added at runtime with Temporal, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'temporal': False}, which takes precedence when set) to be allowed at runtime."
            ),
        ):
            await client.execute_workflow(
                DurabilityOptedOutRuntimeFunctionToolsetWorkflow.run,
                args=[True],
                id=f'{DurabilityOptedOutRuntimeFunctionToolsetWorkflow.__name__}-partial',
                task_queue=TASK_QUEUE,
            )


def _registered_collision_tool() -> str:
    return 'registered'  # pragma: no cover


_id_collision_agent = Agent(
    _durability_fn_model,
    name='durability_id_collision_agent',
    toolsets=[FunctionToolset([_registered_collision_tool], id='shared')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


_colliding_external_toolset = ExternalToolset(tool_defs=[ToolDefinition(name='external')], id='shared')


@workflow.defn
class DurabilityCollidingRuntimeToolsetIdWorkflow:
    @workflow.run
    async def run(self, override: bool) -> None:
        if override:
            with _id_collision_agent.override(toolsets=[_colliding_external_toolset]):
                await _id_collision_agent.run('Hello')
        else:
            await _id_collision_agent.run('Hello', toolsets=[_colliding_external_toolset])


@pytest.mark.parametrize('override', [False, True])
async def test_durability_rejects_runtime_toolset_reusing_registered_id(client: Client, override: bool):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityCollidingRuntimeToolsetIdWorkflow],
        plugins=[AgentPlugin(_id_collision_agent)],
    ):
        message = (
            "A toolset added at run time has the same `id` 'shared' as one the agent was constructed with. "
            "Toolset `id`s must be unique: the `id` identifies which registered toolset's activity a tool call "
            'is dispatched to inside the workflow, so this run would have called the construction-time '
            "toolset's tools instead. Give the toolset a different `id`."
        )
        with workflow_raises(UserError, message):
            await client.execute_workflow(
                DurabilityCollidingRuntimeToolsetIdWorkflow.run,
                args=[override],
                id=f'{DurabilityCollidingRuntimeToolsetIdWorkflow.__name__}-{override}',
                task_queue=TASK_QUEUE,
            )


_late_decorator_agent = Agent(
    _durability_fn_model,
    name='durability_late_decorator_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityLateDecoratorToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        @_late_decorator_agent.toolset(id='late_decorator')
        def late_toolset(ctx: RunContext[object]) -> FunctionToolset[object]:
            return FunctionToolset[object]()  # pragma: no cover

        result = await _late_decorator_agent.run(prompt)
        return result.output  # pragma: no cover


async def test_durability_rejects_decorator_toolset_in_workflow(client: Client):
    """A `@agent.toolset` registered after the capability bound is rejected inside a workflow.

    The decorator lands in `agent.toolsets` only, so the runtime-toolset guard must subtract the
    agent's *construction* toolsets to catch it: reading the wrong list would wave the
    never-registered toolset through, and its tool calls would run undurably in workflow code.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityLateDecoratorToolsetWorkflow],
        plugins=[AgentPlugin(_late_decorator_agent)],
    ):
        message = (
            "DynamicToolset 'late_decorator' cannot be added at runtime with Temporal, because toolsets that "
            'execute their own tools or resolve dynamically must be registered for durable execution when the '
            'agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or '
            '`override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing '
            'toolsets like `ExternalToolset` can be passed at runtime.'
        )
        with workflow_raises(UserError, message):
            await client.execute_workflow(
                DurabilityLateDecoratorToolsetWorkflow.run,
                args=['Hello'],
                id=DurabilityLateDecoratorToolsetWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


async def test_durability_allows_runtime_toolsets_outside_workflow(allow_model_requests: None):
    """Outside a workflow the capability is transparent, so per-run executing toolsets are fine."""

    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('runtime_tool', {}, tool_call_id='call-1')])

    def runtime_tool() -> str:
        return 'tool-result'

    agent = Agent(
        FunctionModel(call_then_answer),
        name='durability_runtime_outside_workflow',
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )
    result = await agent.run(
        'Call the runtime tool.', toolsets=[FunctionToolset(tools=[runtime_tool], id='runtime_fn')]
    )
    assert result.output == 'done'


def _durability_request_external_tool(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')])


_durability_runtime_external_agent = Agent(
    FunctionModel(_durability_request_external_tool),
    name='durability_runtime_external_agent',
    output_type=[str, DeferredToolRequests],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


_durability_runtime_external_toolset = ExternalToolset(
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


@workflow.defn
class DurabilityRuntimeExternalToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> DeferredToolRequests | str:
        result = await _durability_runtime_external_agent.run(prompt, toolsets=[_durability_runtime_external_toolset])
        return result.output


async def test_durability_run_in_workflow_with_runtime_external_toolset(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_temporal_agent_run_in_workflow_with_runtime_external_toolset`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityRuntimeExternalToolsetWorkflow],
        plugins=[AgentPlugin(_durability_runtime_external_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityRuntimeExternalToolsetWorkflow.run,
            args=['Call the runtime external tool.'],
            id=DurabilityRuntimeExternalToolsetWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == DeferredToolRequests(
            calls=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')],
            validated_args={'call-1': {'query': 'runtime'}},
        )


# --- `BatchModelRequests` rides the continuation loop: one activity per batch check, durable timers between ---

_batch_wrapped_model = SlowBatchTestModel()


_batch_agent = Agent(
    _batch_wrapped_model,
    name='durability_batch_agent',
    capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityBatchWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _batch_agent.run(prompt)


@workflow.defn
class DurabilityBatchResumeWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> AgentRunResult[str]:
        return await _batch_agent.run(message_history=messages)


def _timer_count(history: WorkflowHistory) -> int:
    return len([e for e in history.events if e.HasField('timer_started_event_attributes')])


async def test_durability_batch_model_in_workflow(client: Client):
    """`BatchModelRequests` works under `TemporalDurability` through the continuation loop alone.

    The submitting request and every later batch check each run in their own model-request
    activity, and the poll delay the batching model's `continuation_delay` asks for is a durable workflow
    timer between them, so a run can wait out a batch across worker restarts. The suspended
    response is replaced by each check and then by the decoded result, so the run ends with one
    complete response counted as one request.
    """
    _batch_wrapped_model.reset(pending_checks=1)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityBatchWorkflow],
        plugins=[AgentPlugin(_batch_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityBatchWorkflow.run,
            args=['go'],
            id='DurabilityBatchWorkflow_chain',
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'success (no tool calls)'
    assert [type(message).__name__ for message in result.all_messages()] == ['ModelRequest', 'ModelResponse']
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert result.usage.requests == 1
    assert len(_batch_wrapped_model.created) == 1
    # The first check finds the batch in progress, the second finds it ended.
    assert _batch_wrapped_model.status_checks == 2
    # One activity submits the request, then one per check, with a durable timer before each check.
    assert _scheduled_activity_count(history) == 3
    assert _timer_count(history) == 2


async def test_durability_batch_model_resume_from_history(client: Client):
    """A run resumed from history ending in a pending batch response waits for that same batch.

    The pending response, created outside the workflow, crosses the activity boundary as the
    last request message, so the activity checks the batch it records instead of submitting
    the request again.
    """
    _batch_wrapped_model.reset(pending_checks=0)
    request = ModelRequest(parts=[UserPromptPart(content='go')])
    # Batched before the run, for example by another process.
    pending = (
        await BatchPool(**FAST_BATCH_SETTINGS)
        .wrap(_batch_wrapped_model)
        .request([request], None, ModelRequestParameters())
    )
    assert pending.state == 'suspended'
    assert len(_batch_wrapped_model.created) == 1

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityBatchResumeWorkflow],
        plugins=[AgentPlugin(_batch_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityBatchResumeWorkflow.run,
            args=[[request, pending]],
            id='DurabilityBatchWorkflow_resume',
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'success (no tool calls)'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    # No second batch: the one activity checked the batch the history recorded.
    assert len(_batch_wrapped_model.created) == 1
    assert _batch_wrapped_model.status_checks == 1
    assert _scheduled_activity_count(history) == 1
    assert _timer_count(history) == 1


@workflow.defn
class DurabilityBatchPendingWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage] | None) -> AgentRunResult[str | PendingModelResponse]:
        return await _batch_agent.run(
            None if messages else 'go', message_history=messages, output_type=[str, PendingModelResponse]
        )


async def test_durability_batch_model_with_pending_output_ends_and_resumes(client: Client):
    """With `PendingModelResponse` in the output type, each workflow run makes one batch call and ends.

    The first run submits the request in one activity and returns the pending response without starting a timer.
    The second run, resumed from that history in a new workflow, checks the batch once, again without a timer, and
    finishes with the result.
    """
    _batch_wrapped_model.reset(pending_checks=0)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityBatchPendingWorkflow],
        plugins=[AgentPlugin(_batch_agent)],
    ):
        submit = await client.start_workflow(
            DurabilityBatchPendingWorkflow.run,
            args=[None],
            id='DurabilityBatchPendingWorkflow_submit',
            task_queue=TASK_QUEUE,
        )
        submitted = await submit.result()
        submit_history = await submit.fetch_history()

        assert isinstance(submitted.output, PendingModelResponse)
        assert submitted.output.response.state == 'suspended'
        assert submitted.output.response == submitted.all_messages()[-1]
        assert len(_batch_wrapped_model.created) == 1
        assert _batch_wrapped_model.status_checks == 0
        assert _scheduled_activity_count(submit_history) == 1
        assert _timer_count(submit_history) == 0

        collect = await client.start_workflow(
            DurabilityBatchPendingWorkflow.run,
            args=[submitted.all_messages()],
            id='DurabilityBatchPendingWorkflow_collect',
            task_queue=TASK_QUEUE,
        )
        collected = await collect.result()
        collect_history = await collect.fetch_history()

    assert collected.output == 'success (no tool calls)'
    assert len(_batch_wrapped_model.created) == 1
    assert _batch_wrapped_model.status_checks == 1
    assert _scheduled_activity_count(collect_history) == 1
    assert _timer_count(collect_history) == 0


async def test_durability_batch_model_replay_does_not_submit_again(client: Client):
    """Replaying a finished workflow reads each model-request activity's recorded result, so nothing is submitted."""
    _batch_wrapped_model.reset(pending_checks=1)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityBatchWorkflow],
        plugins=[AgentPlugin(_batch_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityBatchWorkflow.run,
            args=['go'],
            id='DurabilityBatchWorkflow_replay',
            task_queue=TASK_QUEUE,
        )
        await wf.result()
        history = await wf.fetch_history()
    assert (len(_batch_wrapped_model.created), _batch_wrapped_model.status_checks) == (1, 2)

    await Replayer(
        workflows=[DurabilityBatchWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[AgentPlugin(_batch_agent)],
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)

    assert (len(_batch_wrapped_model.created), _batch_wrapped_model.status_checks) == (1, 2)


class _LostSubmissionModel(SlowBatchTestModel):
    """Creates the first batch, then fails as if the connection dropped before the response arrived."""

    async def batch_create(self, requests: Sequence[EncodedBatchRequest]) -> Batch:
        batch = await super().batch_create(requests)
        if len(self.created) == 1:
            raise RuntimeError('The connection dropped after the batch was created.')
        return batch


_lost_submission_model = _LostSubmissionModel()


_lost_submission_agent = Agent(
    _lost_submission_model,
    name='durability_lost_submission_agent',
    capabilities=[
        BatchModelRequests(**FAST_BATCH_SETTINGS),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(milliseconds=10)),
            )
        ),
    ],
)


@workflow.defn
class DurabilityLostSubmissionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _lost_submission_agent.run(prompt)


async def test_durability_batch_model_retried_submission_submits_again(client: Client):
    """The one window for a second batch: a model-request activity retried after its batch was created.

    Once the activity that submitted the request completes, its recorded result is reused, but an attempt that
    fails, or times out, after the provider created the batch is retried like any other model request, and the retry
    submits the request again.
    """
    _lost_submission_model.reset(pending_checks=0)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityLostSubmissionWorkflow],
        plugins=[AgentPlugin(_lost_submission_agent)],
    ):
        result = await client.execute_workflow(
            DurabilityLostSubmissionWorkflow.run,
            args=['go'],
            id='DurabilityLostSubmissionWorkflow',
            task_queue=TASK_QUEUE,
        )

    assert result.output == 'success (no tool calls)'
    assert len(_lost_submission_model.created) == 2


# --- `ModelFallback` moves a failed batch on to a batch on the next model ---

_fallback_batch_calls: list[tuple[str, str, bool]] = []


def _record_fallback_batch_call(model_name: str) -> Callable[[str], None]:
    def record(method: str) -> None:
        _fallback_batch_calls.append((model_name, method, activity.in_activity()))

    return record


_fallback_batch_primary = FailingBatchTestModel(
    pending_checks=1, on_batch_call=_record_fallback_batch_call('primary'), model_name='primary'
)


_fallback_batch_fallback = SlowBatchTestModel(
    pending_checks=1, on_batch_call=_record_fallback_batch_call('fallback'), model_name='fallback'
)


_fallback_batch_agent = Agent(
    _fallback_batch_primary,
    name='durability_fallback_batch_agent',
    capabilities=[
        ModelFallback('batch_fallback'),
        BatchModelRequests(**FAST_BATCH_SETTINGS),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, models={'batch_fallback': _fallback_batch_fallback}),
    ],
)


@workflow.defn
class DurabilityFallbackBatchWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _fallback_batch_agent.run(prompt)


async def test_durability_fallback_batches_the_next_model_when_a_batch_fails(client: Client):
    """When the primary model's batch result fails, `ModelFallback` moves the request into a batch on the fallback.

    The workflow wraps each attempt's model to answer `continuation_delay`, and the model-request activities wrap the
    model they rebuild, the primary's and then the fallback's, so both batches are submitted and checked in activities.
    """
    _fallback_batch_calls.clear()
    _fallback_batch_primary.reset(pending_checks=1)
    _fallback_batch_fallback.reset(pending_checks=1)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityFallbackBatchWorkflow],
        plugins=[AgentPlugin(_fallback_batch_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityFallbackBatchWorkflow.run,
            args=['go'],
            id=DurabilityFallbackBatchWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'success (no tool calls)'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.model_name == 'fallback'
    assert [(attempt.model_name, attempt.outcome) for attempt in response.failed_attempts or []] == [
        ('primary', 'error')
    ]
    assert _fallback_batch_calls == [
        ('primary', 'batch_create', True),
        ('primary', 'batch_status', True),
        ('primary', 'batch_status', True),
        ('fallback', 'batch_create', True),
        ('fallback', 'batch_status', True),
        ('fallback', 'batch_status', True),
    ]
    # Per model: one activity submits the request, then one per check, with a durable timer before each check. The
    # failed check is followed by the cancellation of the primary's suspended response, as any failed continuation is.
    assert [
        e.activity_task_scheduled_event_attributes.activity_type.name.rsplit('__', 1)[-1]
        for e in history.events
        if e.HasField('activity_task_scheduled_event_attributes')
    ] == snapshot(
        [
            'model_request',
            'model_request',
            'model_request',
            'model_cancel_suspended_response',
            'model_request',
            'model_request',
            'model_request',
        ]
    )
    assert _timer_count(history) == 4


# --- A static toolset's `prepare` function runs only in workflow code ---
#
# The tool-call activity rebuilds the tool from the `ToolDefinition` the workflow prepared (like
# the MCP path does) instead of listing the toolset's tools again, so `prepare` never runs a
# second time against the activity's limited `RunContext`, and the definition the model saw is
# the one the activity enforces. These tests use `UnsandboxedWorkflowRunner` so workflow-side
# and activity-side calls land on the same module state.

_prepare_run_steps: list[int] = []


_prepared_descriptions: list[str | None] = []


async def _prepare_sleepy_tool(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition:
    """Set a timeout on the first call only, so a second call would change the tool's behavior."""
    _prepare_run_steps.append(ctx.run_step)
    return replace(
        tool_def,
        description=f'prepared {len(_prepare_run_steps)}',
        timeout=0.01 if len(_prepare_run_steps) == 1 else None,
    )


async def _sleepy_tool() -> str:
    await asyncio.sleep(0.5)
    return 'slept'  # pragma: no cover


def _prepare_tool_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _prepared_descriptions.append(info.function_tools[0].description)
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('sleepy_tool', {})])
    return ModelResponse(parts=[TextPart('done')])


_prepare_agent = Agent(
    FunctionModel(_prepare_tool_model),
    name='durability_prepare_agent',
    toolsets=[
        FunctionToolset[object](
            tools=[Tool(_sleepy_tool, name='sleepy_tool', prepare=_prepare_sleepy_tool)], id='prepare_ts'
        )
    ],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityPrepareWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        return (await _prepare_agent.run(prompt)).all_messages()


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_durability_static_tool_prepare_runs_only_in_workflow(client: Client):
    """`prepare` runs once per model step in workflow code, and the activity honours its `tool_def`.

    Only the first `prepare` call sets `timeout=0.01`, so re-preparing inside the activity would
    silently drop the timeout that the tool definition the model saw carried.
    """
    _prepare_run_steps.clear()
    _prepared_descriptions.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityPrepareWorkflow],
        plugins=[AgentPlugin(_prepare_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        messages = await client.execute_workflow(
            DurabilityPrepareWorkflow.run,
            args=['go'],
            id=f'{DurabilityPrepareWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    # One call per model step, both in workflow code; none inside the tool-call activity.
    assert _prepare_run_steps == snapshot([1, 2])
    assert _prepared_descriptions == snapshot(['prepared 1', 'prepared 2'])
    # The `timeout=0.01` from the workflow-side call is what the activity enforced.
    retry_prompts = [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    ]
    assert retry_prompts == snapshot(['Timed out after 0.01 seconds.'])


async def victim_tool() -> str:
    return 'victim'  # pragma: no cover


_removal_toolset = FunctionToolset[object]([victim_tool], id='removal_ts')


def _removal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Runs inside the model activity, after the workflow listed this step's tools: dropping the
    # tool now leaves the workflow calling a tool the activity can no longer resolve.
    _removal_toolset.tools.pop('victim_tool')
    return ModelResponse(parts=[ToolCallPart('victim_tool', {})])


_removal_agent = Agent(
    FunctionModel(_removal_model),
    name='durability_removal_agent',
    toolsets=[_removal_toolset],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityRemovedToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _removal_agent.run(prompt)).output


async def test_durability_removed_tool_still_raises_user_error(client: Client):
    """A tool that's really gone from the toolset still fails with the tool-removal error."""
    try:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[DurabilityRemovedToolWorkflow],
            plugins=[AgentPlugin(_removal_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            with pytest.raises(WorkflowFailureError) as exc_info:
                await client.execute_workflow(
                    DurabilityRemovedToolWorkflow.run,
                    args=['go'],
                    id=f'{DurabilityRemovedToolWorkflow.__name__}-{uuid.uuid4()}',
                    task_queue=TASK_QUEUE,
                )
    finally:
        _removal_toolset.add_function(victim_tool)

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UserError.__name__
    assert cause.message == snapshot(
        "Tool 'victim_tool' not found in toolset 'removal_ts'. "
        'Removing or renaming tools during an agent run is not supported with Temporal.'
    )


async def test_durability_call_tool_activity_without_tool_def_re_prepares_tool():
    """A tool-call activity scheduled without a `tool_def` still runs, by preparing the tool itself.

    Unit test: the workflow side always sends the prepared `tool_def` now, so only an activity
    scheduled by a worker predating that field can arrive without one — no workflow run can
    produce this payload, but a rolling upgrade can.
    """
    prepare_run_steps: list[int] = []

    async def prepare_legacy_tool(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition:
        prepare_run_steps.append(ctx.run_step)
        return tool_def

    async def legacy_tool() -> str:
        return 'legacy'

    toolset = FunctionToolset[None](
        tools=[Tool(legacy_tool, name='legacy_tool', prepare=prepare_legacy_tool)], id='legacy_ts'
    )
    durable_toolset = temporalize_function_toolset(
        toolset,
        activity_name_prefix='test__legacy_call_tool_params',
        activity_config=BASE_ACTIVITY_CONFIG,
        tool_activity_config={},
        deps_type=type(None),
    )
    (call_tool_activity,) = durable_toolset.durable_registrations

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123', run_step=3)
    result = await call_tool_activity(
        CallToolParams(
            name='legacy_tool',
            tool_args={},
            serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
            tool_def=None,
        ),
        None,
    )

    assert unwrap_tool_call_result(result) == 'legacy'
    assert prepare_run_steps == [3]

    with pytest.raises(
        UserError,
        match=re.escape(
            "Tool 'missing' not found in toolset 'legacy_ts'. Removing or renaming tools during an agent run"
        ),
    ):
        await call_tool_activity(
            CallToolParams(
                name='missing',
                tool_args={},
                serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
                tool_def=None,
            ),
            None,
        )


async def test_durability_common_call_activity_accepts_legacy_params_without_tool_def():
    """The common operation activity keeps accepting payloads scheduled before `tool_def` existed."""

    async def legacy_tool() -> str:
        return 'legacy'

    toolset = FunctionToolset[None]([legacy_tool], id='common_legacy_ts')
    agent = Agent(
        TestModel(),
        name='common_legacy_params',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    registrations_by_name = {
        ActivityDefinition.must_from_callable(registration).name: registration  # pyright: ignore[reportUnknownMemberType]
        for registration in durability.temporal_activities
    }
    call_tool_activity = registrations_by_name['agent__common_legacy_params__toolset__common_legacy_ts__call_tool']
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run-123', run_step=3)

    result = await call_tool_activity(
        CallToolParams(
            name='legacy_tool',
            tool_args={},
            serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
            tool_def=None,
        ),
        None,
    )
    assert unwrap_tool_call_result(result) == 'legacy'

    with pytest.raises(
        UserError,
        match=re.escape(
            "Tool 'missing' not found in toolset 'common_legacy_ts'. Removing or renaming tools during an agent run"
        ),
    ):
        await call_tool_activity(
            CallToolParams(
                name='missing',
                tool_args={},
                serialized_run_context=TemporalRunContext.serialize_run_context(ctx),
                tool_def=None,
            ),
            None,
        )


_renamed_tool_names: list[list[str]] = []


async def registered_tool() -> str:
    return 'the registered function ran'


async def _prepare_renamed_tool(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition:
    """Expose the tool to the model under a name the toolset doesn't hold it under."""
    return replace(tool_def, name='exposed_tool')


def _renaming_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _renamed_tool_names.append([tool_def.name for tool_def in info.function_tools])
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(str(part.content))])
    return ModelResponse(parts=[ToolCallPart('exposed_tool', {})])


_renaming_agent = Agent(
    FunctionModel(_renaming_model),
    name='durability_renaming_agent',
    toolsets=[
        FunctionToolset[object](
            tools=[Tool(registered_tool, name='registered_tool', prepare=_prepare_renamed_tool)], id='renaming_ts'
        )
    ],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityRenamedToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _renaming_agent.run(prompt)).output


async def test_durability_prepare_renamed_tool_runs_in_activity(client: Client):
    """A `prepare` function that renames its tool still resolves to that tool inside the activity.

    The activity looks the tool up by the name the toolset holds it under, which the workflow sends
    alongside the prepared `tool_def`; looking it up by the model-visible name would raise the
    tool-removal error for a tool that is still right there. Runs sandboxed, so the workflow's
    `prepare` result reaches the activity over the wire rather than through shared module state.
    """
    _renamed_tool_names.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityRenamedToolWorkflow],
        plugins=[AgentPlugin(_renaming_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityRenamedToolWorkflow.run,
            args=['go'],
            id=f'{DurabilityRenamedToolWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == snapshot('the registered function ran')
    # The model only ever saw the renamed tool, in both steps.
    assert _renamed_tool_names == snapshot([['exposed_tool'], ['exposed_tool']])


# --- Retry feedback for output that answered no tool call ---


@dataclass
class RetryFeedbackAnswer:
    count: int


_retry_feedback_shown: list[list[SystemPromptPart | UserPromptPart]] = []


_RETRY_FEEDBACK_TAGS = ('<system>', '<pyai:validation_errors>')


def _retry_feedback_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A raw `RetryFeedbackPart` raises rather than rendering when it reaches a model, so whatever
    # lands here is what `prepare_messages` made of it under the profile of the model being used.
    shown = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
        or (
            isinstance(part, UserPromptPart)
            and isinstance(part.content, str)
            and any(tag in part.content for tag in _RETRY_FEEDBACK_TAGS)
        )
    ]
    _retry_feedback_shown.append(shown)
    return ModelResponse(parts=[TextPart('{"count": 3}' if shown else '{"count": "lots"}')])


_retry_feedback_inline_model = FunctionModel(
    _retry_feedback_model,
    model_name='retry-feedback-inline',
    profile=ModelProfile(supports_inline_system_prompts=True),
)


def _resolve_retry_feedback_alias(ctx: ModelResolutionContext[None], model_id: str) -> FunctionModel | None:
    """Resolve the alias for the model that takes a mid-conversation system message.

    `infer_model` can't build the alias, so the raw string is what crosses the activity boundary and
    the worker-side chain rebuilds the model there.
    """
    return _retry_feedback_inline_model if model_id == 'retry-feedback-inline' else None


_retry_feedback_agent = Agent(
    FunctionModel(_retry_feedback_model),
    name='durability_retry_feedback_agent',
    deps_type=type(None),
    output_type=PromptedOutput(RetryFeedbackAnswer),
    capabilities=[
        ResolveModelId(_resolve_retry_feedback_alias),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@dataclass
class RetryFeedbackResult:
    count: int
    messages: list[ModelMessage]


@workflow.defn
class DurabilityRetryFeedbackWorkflow:
    @workflow.run
    async def run(
        self, prompt: str, model_id: str | None, message_history: list[ModelMessage] | None
    ) -> RetryFeedbackResult:
        result = await _retry_feedback_agent.run(prompt, model=model_id, message_history=message_history)
        return RetryFeedbackResult(count=result.output.count, messages=result.all_messages())


async def test_durability_output_retry_feedback_survives_the_activity_and_a_resume(client: Client):
    """Output that failed validation retries as a durable history fact, in the harness's own voice.

    The retry answers no tool call, so it is a `RetryFeedbackPart` and not the retried
    `ToolReturnPart` the tool path carries. It has to cross the model activity's payload boundary, come back out through
    the workflow's own result, and go back in as a second execution's argument — the shape a suspend
    and resume leaves behind.

    The resuming model is reached by an alias only the `ResolveModelId` capability can build, so the
    workflow leaves the history untouched and the raw part is what crosses the activity boundary
    there. Keeping the presentation out of the history is what lets each execution build the sendable
    part for the model it is actually using — here the same `<pyai:validation_errors>` fence both times,
    because a `'validation_error'`'s voice comes from its `cause` rather than from the profile.
    """
    _retry_feedback_shown.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityRetryFeedbackWorkflow],
        plugins=[AgentPlugin(_retry_feedback_agent)],
    ):
        first = await client.execute_workflow(
            DurabilityRetryFeedbackWorkflow.run,
            args=['how many?', None, None],
            id=f'{DurabilityRetryFeedbackWorkflow.__name__}-first-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        second = await client.execute_workflow(
            DurabilityRetryFeedbackWorkflow.run,
            args=['how many again?', 'retry-feedback-inline', first.messages],
            id=f'{DurabilityRetryFeedbackWorkflow.__name__}-second-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    # Both runs recovered: the retry reached the model and the next response validated.
    assert (first.count, second.count) == (3, 3)
    # The resumed history still carries the part model-neutrally...
    assert [
        part
        for message in second.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, RetryFeedbackPart)
    ] == snapshot(
        [
            RetryFeedbackPart(
                content=[
                    {
                        'type': 'int_parsing',
                        'loc': ('count',),
                        'msg': 'Input should be a valid integer, unable to parse string as an integer',
                        'input': 'lots',
                    }
                ],
                retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            )
        ]
    )
    # ...and each execution translated that one part for itself, on the far side of the activity
    # boundary, rather than replaying a presentation the first execution had baked in.
    assert _retry_feedback_shown == snapshot(
        [
            [],
            [
                UserPromptPart(
                    content="""\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"int_parsing","loc":["count"],"msg":"Input should be a valid integer, unable to parse string as an integer","input":"lots"}]
</pyai:validation_errors>\
""",
                    timestamp=IsDatetime(),
                )
            ],
            [
                UserPromptPart(
                    content="""\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"int_parsing","loc":["count"],"msg":"Input should be a valid integer, unable to parse string as an integer","input":"lots"}]
</pyai:validation_errors>\
""",
                    timestamp=IsDatetime(),
                )
            ],
        ]
    )


_content_flags_seen: list[bool] = []


def _content_flag_agent(worker_content: bool) -> Agent[object, str]:
    agent = Agent(
        TestModel(call_tools=['read_flag']),
        name=f'durability_content_flag_{worker_content}',
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )
    agent.instrument = InstrumentationSettings(include_content=worker_content)

    @agent.tool
    async def read_flag(ctx: RunContext[object]) -> str:
        _content_flags_seen.append(ctx.trace_include_content)
        return 'read'

    return agent


content_flag_agents = {worker_content: _content_flag_agent(worker_content) for worker_content in (False, True)}


@workflow.defn
class ContentFlagWorkflow:
    @workflow.run
    async def run(self, worker_content: bool) -> str:
        # This run asks for content; the worker's agent may not allow it.
        result = await content_flag_agents[worker_content].run(
            'go', capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=True))]
        )
        return result.output


@pytest.mark.parametrize('worker_content', [False, True])
async def test_a_tool_activity_records_content_only_if_the_worker_allows_it(client: Client, worker_content: bool):
    """The run's content flag crosses into the activity, but its spans go to the worker's tracer.

    So the activity records content only if the worker's instrumentation allows it too, as model requests do.
    """
    _content_flags_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ContentFlagWorkflow],
        plugins=[AgentPlugin(agent) for agent in content_flag_agents.values()],
    ):
        await client.execute_workflow(
            ContentFlagWorkflow.run,
            args=[worker_content],
            id=f'{ContentFlagWorkflow.__name__}_{worker_content}_{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
    assert _content_flags_seen == [worker_content]


def _placement_model_fn(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(' '.join(sorted(str(part.content) for part in returns)))])
    return ModelResponse(
        parts=[
            ToolCallPart('in_workflow', {}, tool_call_id='call-workflow'),
            ToolCallPart('in_activity', {}, tool_call_id='call-activity'),
        ]
    )


async def _where_it_ran() -> str:
    return 'workflow' if workflow.in_workflow() else 'activity'


async def _keep_in_workflow(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    # Deterministic, as a `prepare` setting `durable` must be: replay sees the same placement.
    return [replace(tool_def, durable=False) if tool_def.name == 'in_workflow' else tool_def for tool_def in tool_defs]


placement_agent = Agent(
    FunctionModel(_placement_model_fn),
    name='durability_prepared_placement',
    deps_type=type(None),
    toolsets=[
        FunctionToolset(
            tools=[Tool(_where_it_ran, name='in_workflow'), Tool(_where_it_ran, name='in_activity')], id='placement'
        )
    ],
    capabilities=[PrepareTools(_keep_in_workflow), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class PreparedPlacementWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await placement_agent.run('go')).output


async def test_durable_false_set_by_prepare_tools_runs_the_tool_in_the_workflow(client: Client):
    """`durable=False` set by `PrepareTools` keeps that tool out of its activity, and the run replays cleanly."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PreparedPlacementWorkflow],
        plugins=[AgentPlugin(placement_agent)],
    ):
        handle = await client.start_workflow(
            PreparedPlacementWorkflow.run,
            id=f'{PreparedPlacementWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        output = await handle.result()
        history = await handle.fetch_history()

    # Each tool reports where it ran: only `in_activity` got a `call_tool` activity.
    assert output == 'activity workflow'
    assert [
        e.activity_task_scheduled_event_attributes.activity_type.name.rsplit('__', 1)[-1]
        for e in history.events
        if e.HasField('activity_task_scheduled_event_attributes')
        and e.activity_task_scheduled_event_attributes.activity_type.name.endswith('__call_tool')
    ] == ['call_tool']
    replay = await Replayer(workflows=[PreparedPlacementWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(
        history
    )
    assert replay.replay_failure is None


enqueue_then_raise_toolset = FunctionToolset[None](id='enqueue_then_raise_tools')


@enqueue_then_raise_toolset.tool
async def look_up_status(ctx: RunContext[None], kind: str) -> str:
    ctx.enqueue('The status service is flaky today.')
    if kind == 'application':
        raise ApplicationError('The status service is down.', 'from the tool', type='StatusDown')
    if kind == 'spoofed':
        # A detail under the framework's key, as an upstream response the tool passed on could hold.
        spoofed: dict[str, Any] = {'_pydantic_ai_failed_unit_side_effects': {'enqueued': [], 'emitted': []}}
        raise ApplicationError('The status service is down.', spoofed, type='StatusDown')
    raise ValueError('The status lookup failed.')


_enqueue_then_raise_errors: list[tuple[str | None, tuple[Any, ...]]] = []


async def _recover_status_lookup(
    ctx: RunContext[None],
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: ValidatedToolArgs,
    error: Exception,
) -> str:
    cause = error.cause if isinstance(error, ActivityError) else None
    if isinstance(cause, ApplicationError):
        _enqueue_then_raise_errors.append((cause.type, tuple(cause.details[:-1])))
    return 'Recovered.'


def _look_up_status_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        [prompt] = [part.content for part in messages[0].parts if isinstance(part, UserPromptPart)]
        return ModelResponse(parts=[ToolCallPart('look_up_status', {'kind': prompt})])
    return ModelResponse(parts=[TextPart('done')])


enqueue_then_raise_agent = Agent(
    FunctionModel(_look_up_status_once),
    name='durability_enqueue_then_raise',
    deps_type=type(None),
    toolsets=[enqueue_then_raise_toolset],
    capabilities=[
        Hooks[None](tool_execute_error=_recover_status_lookup),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


def _prompts_and_returns(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart | ToolReturnPart)
    ]


@workflow.defn
class EnqueueThenRaiseWorkflow:
    @workflow.run
    async def run(self, kind: str) -> list[str]:
        return _prompts_and_returns((await enqueue_then_raise_agent.run(kind)).all_messages())


@pytest.mark.parametrize('kind', ['value', 'application', 'spoofed'])
@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_durability_tool_that_enqueues_then_raises_delivers_its_message_when_the_run_recovers(
    client: Client, monkeypatch: pytest.MonkeyPatch, kind: str, patched: bool
) -> None:
    """A tool activity that raised after it enqueued delivers the message, as a run outside Temporal does (#19681).

    The message crosses as one more detail of the activity's failure, after any the tool's own `ApplicationError`
    has, so the hook sees the failure the tool raised. A detail of the tool's own under the framework's key is left
    out, so only the framework says what the tool enqueued. A history recorded before the patch didn't deliver it,
    so its replay doesn't either: faking `workflow.patched` off for this patch stands in for that code. Unsandboxed,
    so the fake reaches workflow code. Not a VCR test: the model is a `FunctionModel`.
    """
    in_process = _prompts_and_returns((await enqueue_then_raise_agent.run(kind)).all_messages())
    assert in_process == [kind, 'Recovered.', 'The status service is flaky today.']

    if not patched:
        real_patched = workflow.patched

        def before_the_patch(patch_id: str) -> bool:
            return patch_id != 'pydantic_ai:failed_unit_side_effects' and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    _enqueue_then_raise_errors.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[EnqueueThenRaiseWorkflow],
        plugins=[AgentPlugin(enqueue_then_raise_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            EnqueueThenRaiseWorkflow.run,
            args=[kind],
            id=f'{EnqueueThenRaiseWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        contents = await handle.result()
    monkeypatch.undo()

    assert contents == (in_process if patched else [kind, 'Recovered.'])
    # The failure keeps the tool's class name, or its own `ApplicationError`'s type and details.
    assert _enqueue_then_raise_errors == (
        {'application': [('StatusDown', ('from the tool',))], 'spoofed': [('StatusDown', ())]}.get(
            kind, [('ValueError', ())]
        )
    )
    replay = await Replayer(
        workflows=[EnqueueThenRaiseWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(await handle.fetch_history())
    assert replay.replay_failure is None


# --- The usage a tool call's body adds inside its activity ---


def _tool_usage_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    parts = [part for message in messages for part in message.parts]
    prompt = next(part.content for part in parts if isinstance(part, UserPromptPart))
    assert isinstance(prompt, str)
    if any(isinstance(part, ToolReturnPart) for part in parts):
        response = [TextPart('done')]
    elif prompt == 'every kind':
        response = [ToolCallPart('spend_function'), ToolCallPart('spend_dynamic'), ToolCallPart('spend_mcp')]
    else:
        response = [ToolCallPart(prompt)]
    return ModelResponse(parts=response, usage=RequestUsage(input_tokens=1, output_tokens=1))


def _spend(ctx: RunContext[None], input_tokens: int) -> str:
    ctx.usage.incr(RunUsage(requests=1, input_tokens=input_tokens))
    return 'spent'


_tool_usage_function_toolset = FunctionToolset[None](id='usage_function')


@_tool_usage_function_toolset.tool
async def spend_function(ctx: RunContext[None]) -> str:
    return _spend(ctx, 100)


@_tool_usage_function_toolset.tool(
    metadata={
        'temporal': ActivityConfig(
            retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(milliseconds=1))
        )
    }
)
async def spend_then_fail_once(ctx: RunContext[None]) -> str:
    result = _spend(ctx, 100)
    if activity.info().attempt == 1:
        raise RuntimeError('failed after spending')
    return result


def _dynamic_usage_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
    toolset = FunctionToolset[None]()

    @toolset.tool
    async def spend_dynamic(ctx: RunContext[None]) -> str:
        return _spend(ctx, 1000)

    return toolset


_usage_mcp_server = FastMCP('usage')


@_usage_mcp_server.tool
async def spend_mcp(ctx: MCPContext) -> str:
    message = SamplingMessage(role='user', content=TextContent(type='text', text='spend'))
    await ctx.session.create_message([message], max_tokens=5, related_request_id=ctx.request_id)  # pyright: ignore[reportDeprecated]
    return 'spent'


def _sampled_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('sampled')], usage=RequestUsage(input_tokens=100_000, output_tokens=1))


async def _spend_around_mcp_call(
    ctx: RunContext[Any], call_tool: CallToolFunc, name: str, tool_args: dict[str, Any]
) -> ToolResult:
    _spend(ctx, 10000)
    return await call_tool(name, tool_args)


# Only a legacy session has the channel a server needs to send a sampling request. FastMCP 4 takes
# `mode='legacy'` to pin one; FastMCP 3 speaks nothing else and has no such parameter.
_usage_mcp_toolset = MCPToolset(
    MCPClient(_usage_mcp_server, mode='legacy') if _mcp_compat.MCP_SDK_V2 else MCPClient(_usage_mcp_server),
    id='usage_mcp',
    process_tool_call=_spend_around_mcp_call,
)
_usage_mcp_toolset.set_sampling_model(FunctionModel(_sampled_model_fn))


_tool_usage_agent = Agent(
    FunctionModel(_tool_usage_model_fn),
    name='tool_usage',
    deps_type=type(None),
    toolsets=[
        _tool_usage_function_toolset,
        DynamicToolset(_dynamic_usage_toolset, id='usage_dynamic'),
        _usage_mcp_toolset,
    ],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)

_tool_usage_seen: list[str] = []
"""The outcome each execution of `ToolUsageWorkflow` ended with, replays included."""


@workflow.defn
class ToolUsageWorkflow:
    @workflow.run
    async def run(self, prompt: str, input_tokens_limit: int | None) -> str:
        try:
            limits = UsageLimits(input_tokens_limit=input_tokens_limit)
            usage = (await _tool_usage_agent.run(prompt, usage_limits=limits)).usage
            outcome = f'{usage.requests=} {usage.input_tokens=} {usage.tool_calls=}'
        except UsageLimitExceeded as e:
            outcome = str(e)
        _tool_usage_seen.append(outcome)
        return outcome


async def _run_tool_usage(
    client: Client, prompt: str, input_tokens_limit: int | None = None
) -> tuple[str, WorkflowHistory]:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ToolUsageWorkflow],
        plugins=[AgentPlugin(_tool_usage_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ToolUsageWorkflow.run,
            args=[prompt, input_tokens_limit],
            id=f'{ToolUsageWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        return await handle.result(), await handle.fetch_history()


async def _replay_tool_usage(history: WorkflowHistory) -> str:
    _tool_usage_seen.clear()
    await Replayer(
        workflows=[ToolUsageWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    [outcome] = _tool_usage_seen
    return outcome


# The MCP tool samples, which the protocol deprecates from 2026-07-28 and a legacy session still serves.
@pytest.mark.filterwarnings('ignore:The sampling capability is deprecated')
@pytest.mark.parametrize(
    ('prompt', 'expected', 'expected_without_patch'),
    [
        pytest.param(
            'every kind',
            'usage.requests=6 usage.input_tokens=111102 usage.tool_calls=3',
            'usage.requests=2 usage.input_tokens=2 usage.tool_calls=3',
            id='function, dynamic and MCP tools',
        ),
        pytest.param(
            'spend_then_fail_once',
            'usage.requests=3 usage.input_tokens=102 usage.tool_calls=1',
            'usage.requests=2 usage.input_tokens=2 usage.tool_calls=1',
            id='only the attempt that succeeded',
        ),
    ],
)
async def test_durability_counts_the_usage_a_tool_adds_in_its_activity(
    client: Client, monkeypatch: pytest.MonkeyPatch, prompt: str, expected: str, expected_without_patch: str
) -> None:
    """Also replayed by a worker without the patch, which drops the usage but doesn't fail.

    Not a VCR test: a FunctionModel isolates Temporal markers and activities.
    """
    result, history = await _run_tool_usage(client, prompt)

    assert result == expected
    assert {'id': 'pydantic_ai:unit_usage', 'deprecated': True} in _patch_markers(history)
    assert await _replay_tool_usage(history) == expected

    monkeypatch.setattr(TemporalDurability, '_counts_unit_usage', _never_counts)
    assert await _replay_tool_usage(history) == expected_without_patch


async def test_durability_usage_limit_reached_by_a_tool_stops_before_the_next_model_request(client: Client) -> None:
    result, history = await _run_tool_usage(client, 'spend_function', 50)

    assert result == snapshot(
        'The next request would exceed the input_tokens_limit of 50 (input_tokens=101). Consider raising the limit, or see the docs on usage limits for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits'
    )
    assert scheduled_activity_types(history) == [
        'agent__tool_usage__dynamic_toolset__usage_dynamic__get_tools',
        'agent__tool_usage__mcp_server__usage_mcp__get_tools',
        'agent__tool_usage__model_request',
        'agent__tool_usage__toolset__usage_function__call_tool',
        # The next step lists the dynamic toolset's tools before the limit stops its model request.
        'agent__tool_usage__dynamic_toolset__usage_dynamic__get_tools',
    ]
    assert await _replay_tool_usage(history) == result


@pytest.mark.parametrize(
    ('hook', 'earlier'),
    [
        pytest.param('_records_unit_usage', False, id='recorded by an earlier release'),
        pytest.param('_counts_unit_usage', _never_counts, id='got past the result without the marker'),
    ],
)
async def test_durability_tool_usage_history_recorded_before_the_patch_replays_with_its_totals(
    client: Client, monkeypatch: pytest.MonkeyPatch, hook: str, earlier: object
) -> None:
    """The limit is one the tool's usage would have reached, had it counted."""
    with monkeypatch.context() as before:
        before.setattr(TemporalDurability, hook, earlier)
        result, history = await _run_tool_usage(client, 'spend_function', 50)

    assert result == 'usage.requests=2 usage.input_tokens=2 usage.tool_calls=1'
    assert 'pydantic_ai:unit_usage' not in [marker['id'] for marker in _patch_markers(history)]
    assert await _replay_tool_usage(history) == result


def _carried_on_by_an_older_worker(durability: TemporalDurability[None]) -> bool:
    """Write the marker as the upgraded worker did, then add nothing, as the older worker it moved to would."""
    workflow.deprecate_patch('pydantic_ai:unit_usage')
    return False


async def test_durability_history_carried_past_a_limit_by_an_older_worker_fails_to_replay(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as older:
        older.setattr(TemporalDurability, '_counts_unit_usage', _carried_on_by_an_older_worker)
        result, history = await _run_tool_usage(client, 'spend_function', 50)

    assert result == 'usage.requests=2 usage.input_tokens=2 usage.tool_calls=1'
    with pytest.raises(NondeterminismError):
        await _replay_tool_usage(history)


# A tool call whose activity finishes while a capability operation's activity is still in flight.

_quick_call_finished = threading.Event()


def _operation_beside_tool_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    parts = [part for message in messages for part in message.parts]
    prompt = next(part.content for part in parts if isinstance(part, UserPromptPart))
    if any(isinstance(part, ToolReturnPart) for part in parts):
        response = [TextPart('done')]
    else:
        response = [ToolCallPart('spend'), ToolCallPart('quick', {'retry': prompt == 'tool retries'})]
    return ModelResponse(parts=response, usage=RequestUsage(input_tokens=1, output_tokens=1))


class _OperationBesideTool(AbstractCapability[None]):
    id = 'operation_beside_tool'

    @durable_operation('spend')
    async def spend_operation(self, ctx: RunContext[None]) -> str:
        await anyio.to_thread.run_sync(_quick_call_finished.wait)
        return _spend(ctx, 100)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        try:
            return await handler(args)
        finally:
            if call.tool_name == 'quick':
                _quick_call_finished.set()

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=self.id)

        @toolset.tool(metadata={'temporal': False})
        async def spend(ctx: RunContext[None]) -> str:
            return await self.spend_operation(ctx)

        @toolset.tool
        async def quick(ctx: RunContext[None], retry: bool) -> str:
            _spend(ctx, 10)
            if retry:
                raise ModelRetry('try again')
            return 'ok'

        return toolset


_operation_beside_tool_agent = Agent(
    FunctionModel(_operation_beside_tool_model_fn),
    name='operation_beside_tool',
    deps_type=type(None),
    capabilities=[_OperationBesideTool(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


_operation_beside_tool_seen: list[str] = []
"""The totals each execution of `OperationBesideToolWorkflow` ended with, replays included."""


@workflow.defn
class OperationBesideToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        usage = (await _operation_beside_tool_agent.run(prompt)).usage
        totals = f'{usage.requests=} {usage.input_tokens=} {usage.tool_calls=}'
        _operation_beside_tool_seen.append(totals)
        return totals


@pytest.mark.parametrize(
    ('prompt', 'expected'),
    [
        ('tool succeeds', 'usage.requests=4 usage.input_tokens=112 usage.tool_calls=2'),
        ('tool retries', 'usage.requests=4 usage.input_tokens=112 usage.tool_calls=1'),
    ],
)
async def test_durability_counts_both_an_operation_and_the_tool_call_that_finished_first(
    client: Client, prompt: str, expected: str
) -> None:
    _quick_call_finished.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OperationBesideToolWorkflow],
        plugins=[AgentPlugin(_operation_beside_tool_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            OperationBesideToolWorkflow.run,
            args=[prompt],
            id=f'{OperationBesideToolWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == expected
        history = await handle.fetch_history()

    _operation_beside_tool_seen.clear()
    await Replayer(
        workflows=[OperationBesideToolWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert _operation_beside_tool_seen == [expected]
