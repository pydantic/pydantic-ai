from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Annotated, Any, cast
from unittest.mock import patch

import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    SecretStr,
    TypeAdapter,
    ValidationError,
    computed_field,
)
from pydantic_core import PydanticSerializationError

from pydantic_ai import (
    AbstractToolset,
    Agent,
    AgentStreamEvent,
    BinaryContent,
    BinaryImage,
    CombinedToolset,
    DocumentUrl,
    ExternalToolset,
    FunctionToolset,
    ImageUrl,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    MultiModalContent,
    PartStartEvent,
    RequestUsage,
    RunContext,
    RunUsage,
    TextPart,
    Tool,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    ToolsetTool,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    MCP,
    AbstractCapability,
    Capability,
    PrefixTools,
    Toolset,
    ValidatedToolArgs,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    UserError,
)
from pydantic_ai.models import (
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN, TOOLS_CHANGE_MID_RUN

from ..._inline_snapshot import snapshot
from ...wrapped_retry_toolsets import call_probe_once, call_while_listed, failing_toolset, snapshot_probe_toolset
from ..revalidation_errors import assert_holds_no_input, upper_once

try:
    from temporalio import activity, workflow
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.client import Client, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.testing import ActivityEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityCancellationType, ActivityConfig, NondeterminismError

    from pydantic_ai.durable_exec._toolset import (
        CallToolResult,
        unwrap_tool_call_result,
        wrap_tool_call_result,
    )
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._durability import (
        _CancelParams,  # pyright: ignore[reportPrivateUsage]
        _EventStreamHandlerParams,  # pyright: ignore[reportPrivateUsage]
        _RequestParams,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.durable_exec.temporal._dynamic_toolset import temporalize_dynamic_toolset
    from pydantic_ai.durable_exec.temporal._function_toolset import TemporalFunctionToolset
    from pydantic_ai.durable_exec.temporal._mcp_toolset import TemporalMCPToolset
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext
    from pydantic_ai.durable_exec.temporal._toolset import (
        CallToolParams,
        DynamicCallToolParams,
        GetToolsParams,
        TemporalWrapperToolset,
        call_tool_in_activity,
        heartbeating,
        resolve_tool_activity_config,
        toolset_temporal_activities,
    )
    from pydantic_ai.durable_exec.temporal._transports import (
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
    )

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
    import logfire  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)

try:
    from fastmcp import FastMCP
    from fastmcp.client.transports import StdioTransport

    from pydantic_ai._mcp_compat import MCP_SDK_V2
    from pydantic_ai.mcp import MCPToolset
    from tests.durable_exec.mcp_app_scenario import mcp_app_model, mcp_app_toolset
    from tests.mcp_task_server import TASK_SERVER_UNAVAILABLE
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

try:
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: F401  # pyright: ignore[reportUnusedImport]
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
    from mcp.client.session import ClientSession
    from mcp.types import ClientRequest

    from ..._inline_snapshot import snapshot

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    from ...conftest import IsDatetime, IsStr, message

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        ComplexAgentWorkflow,
        Deps,
        DynamicToolsetDeps,
        complex_agent,
        complex_temporal_agent,
        dynamic_toolset_temporal_agent,
        model,
        payload_limit_detail,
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
    pytest.mark.xdist_group(name='temporal-toolsets'),
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_mcp_tools_cached_across_activities(allow_model_requests: None, client: Client, complex_agent_mcp: None):
    """Verify that MCP tool caching reduces server round-trips across activities.

    The complex agent makes 3 model requests, each preceded by a get_tools activity.
    With the run-scoped tool-defs cache, only the first get_tools activity actually runs
    (opening an MCP connection and calling `tools/list`). Subsequent get_tools calls return
    the run-cached tool definitions without scheduling an activity at all.
    """

    original_send_request = ClientSession.send_request
    methods_called: list[str] = []

    async def tracking_send_request(self_: ClientSession, request: ClientRequest, *args: Any, **kwargs: Any) -> Any:
        # SDK v1 wraps requests in a `RootModel`; SDK v2 passes the request itself.
        methods_called.append(getattr(request, 'root', request).method)
        return await original_send_request(self_, request, *args, **kwargs)

    with patch.object(ClientSession, 'send_request', tracking_send_request):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[ComplexAgentWorkflow],
            plugins=[AgentPlugin(complex_temporal_agent)],
        ):
            coro = client.execute_workflow(
                ComplexAgentWorkflow.run,
                args=[
                    'Tell me: the capital of the country; the weather there; the product name',
                    Deps(country='Mexico'),
                ],
                id=f'{ComplexAgentWorkflow.__name__}_cache_test',
                task_queue=TASK_QUEUE,
            )
            output = await coro
        assert output is not None

    # 3 get_tools calls are made, but only 1 results in an actual tools/list MCP request
    assert methods_called.count('tools/list') == 1
    # call_tool should still make a request each time (not cached)
    assert methods_called.count('tools/call') == 1


def _call_mcp_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Two model steps: call an MCP tool on the first request, return text on the second.

    Two model requests means `get_tools` is invoked twice on the MCP toolset within one run,
    so the run-scoped cache (and the activity it does or doesn't schedule each step) is exercised.
    """
    tool_returned = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if tool_returned:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('get_weather_forecast', {'location': 'Mexico City'})])


# A holder lets the replay step swap in a freshly-constructed (cold-process) instance,
# reproducing the worker-restart scenario from #5875.
mcp_replay_holder: dict[str, TemporalAgent[None, str]] = {}  # pyright: ignore[reportDeprecated]


def _make_mcp_replay_agent(cache_tools: bool = True) -> TemporalAgent[None, str]:  # pyright: ignore[reportDeprecated]
    agent = Agent(
        FunctionModel(_call_mcp_then_finish),
        name='mcp_replay_agent',
        toolsets=[
            MCPToolset(
                StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
                id='mcp',
                init_timeout=20,
                cache_tools=cache_tools,
            )
        ],
    )
    return TemporalAgent(agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


mcp_replay_holder['agent'] = _make_mcp_replay_agent()


@workflow.defn
class MCPReplayWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await mcp_replay_holder['agent'].run(prompt)
        return result.output


def _scheduled_get_tools_count(history: WorkflowHistory) -> int:
    return sum(
        1
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__get_tools')
    )


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_temporal_mcp_get_tools_replay_deterministic(allow_model_requests: None, client: Client):
    """#5875 regression: `get_tools` activity scheduling must be replay-deterministic.

    The tool-defs cache must not let shared-process cache warmth decide whether a workflow
    emits a `get_tools` activity command — otherwise a history recorded on a warm worker fails
    replay on a cold one (and vice versa) with `TMPRL1100`. Each run must independently record
    exactly one `get_tools` activity: the #4331 within-run win (N calls collapse to one activity)
    without leaking cache state across the replay boundary.
    """
    warm = _make_mcp_replay_agent()
    mcp_replay_holder['agent'] = warm

    histories: list[WorkflowHistory] = []
    # Unsandboxed so the module-level instance (and its cache) is shared across both runs,
    # exactly as a long-running worker process shares it in production — the condition under
    # which #5875 records a warm run with no `get_tools` event.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPReplayWorkflow],
        activities=warm.temporal_activities,
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        for i in range(2):
            wf_id = f'{MCPReplayWorkflow.__name__}_{i}'
            await client.execute_workflow(MCPReplayWorkflow.run, args=['hello'], id=wf_id, task_queue=TASK_QUEUE)
            histories.append(await client.get_workflow_handle(wf_id).fetch_history())
    h1, h2 = histories

    # Within a run, the run-scoped cache collapses the per-step `get_tools` calls to one activity...
    assert _scheduled_get_tools_count(h1) == 1
    # ...and each run records it independently — run 2 does not inherit run 1's warm process cache.
    assert _scheduled_get_tools_count(h2) == 1

    def replayer() -> Replayer:
        return Replayer(
            workflows=[MCPReplayWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=pydantic_data_converter,
        )

    try:
        # Direction 1: cold-recorded history (run 1) replayed after the process cache warmed
        # (the same-process sticky-cache-eviction trigger). Holder still points at the warm instance.
        await replayer().replay_workflow(h1)

        # Direction 2: warm-recorded history (run 2) replayed on a freshly-constructed cold instance
        # (the worker-restart trigger).
        mcp_replay_holder['agent'] = _make_mcp_replay_agent()
        await replayer().replay_workflow(h2)
    finally:
        mcp_replay_holder['agent'] = warm


class _AddUnits(AbstractCapability[Any]):
    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return {**args, 'units': 'metric'}


mcp_app_agent = Agent(
    mcp_app_model(),
    name='mcp_app',
    toolsets=[mcp_app_toolset()],
    capabilities=[_AddUnits(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class McpAppWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await mcp_app_agent.run(prompt)).output


async def test_mcp_app_tool_input_crosses_into_its_activity(client: Client):
    """`tool_input` holds the model's arguments, not those a capability or `process_tool_call` added."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[McpAppWorkflow],
        plugins=[AgentPlugin(mcp_app_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            McpAppWorkflow.run,
            args=['Weather?'],
            id=f'{McpAppWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
    assert output == "{'city': 'a'}"


gated_mcp_server = FastMCP('gated')


@gated_mcp_server.tool
def add(a: int, b: int) -> int:
    return a + b


def _call_gate_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the server's `add` through the gate tool of the `MCP` capability `docs`, then answer with its result."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(f'sum: {returns[-1].content}')])
    return ModelResponse(
        parts=[ToolCallPart('call_mcp_46b42b42_tool', {'tool_name': 'add', 'args_json': '{"a": 1, "b": 2}'})]
    )


mcp_gate_agent = Agent(
    FunctionModel(_call_gate_then_finish),
    name='mcp_gate',
    capabilities=[
        MCP(local=gated_mcp_server, id='docs').with_authority('none'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class McpGateWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await mcp_gate_agent.run(prompt)).output


async def test_mcp_gate_call_runs_the_server_tool_in_its_activity_and_replays(client: Client):
    """A gate call of an `MCP` capability lowered to `'none'` runs the server's tool in the server's activity.

    The gate itself runs in the workflow: it parses the model's arguments and calls the server's tool through a nested
    tool manager over the durable toolset, as a native call would, so the activities are those of a native call, with
    none for the gate tool, and the history replays.
    Not a VCR test: the model is a `FunctionModel` and the server is in-process, so the activities are what's pinned.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[McpGateWorkflow],
        plugins=[AgentPlugin(mcp_gate_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        wf = await client.start_workflow(
            McpGateWorkflow.run,
            args=['Add 1 and 2.'],
            id=f'{McpGateWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await wf.result() == 'sum: 3'
        history = await wf.fetch_history()

    assert scheduled_activity_types(history) == snapshot(
        [
            'agent__mcp_gate__mcp_server__docs__get_tools',
            'agent__mcp_gate__mcp_server__docs__get_instructions',
            'agent__mcp_gate__model_request',
            'agent__mcp_gate__mcp_server__docs__call_tool',
            'agent__mcp_gate__mcp_server__docs__get_instructions',
            'agent__mcp_gate__model_request',
        ]
    )

    replay = await Replayer(
        workflows=[McpGateWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_temporal_mcp_get_tools_not_cached_when_disabled(allow_model_requests: None, client: Client):
    """With `cache_tools=False`, `get_tools` is scheduled for every model request (no run cache).

    The complementary case to the run-scoped cache: each of the two model requests records its own
    `get_tools` activity, so disabling the cache stays replay-deterministic by always scheduling.
    """
    agent = _make_mcp_replay_agent(cache_tools=False)
    mcp_replay_holder['agent'] = agent
    try:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[MCPReplayWorkflow],
            activities=agent.temporal_activities,
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            wf_id = f'{MCPReplayWorkflow.__name__}_no_cache'
            await client.execute_workflow(MCPReplayWorkflow.run, args=['hello'], id=wf_id, task_queue=TASK_QUEUE)
            history = await client.get_workflow_handle(wf_id).fetch_history()
        assert _scheduled_get_tools_count(history) == 2
    finally:
        mcp_replay_holder['agent'] = _make_mcp_replay_agent()


async def test_old_temporalize_toolset_func_compat():
    """Old 6-arg temporalize_toolset_func implementations still work."""
    from pydantic_ai.durable_exec.temporal._toolset import temporalize_toolset

    def old_style_func(
        toolset: Any, prefix: Any, config: Any, tool_config: Any, deps_type: Any, run_context_type: Any
    ) -> Any:
        return temporalize_toolset(toolset, prefix, config, tool_config, deps_type, run_context_type)

    TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(model=model, name='old_compat_agent'),
        activity_config=BASE_ACTIVITY_CONFIG,
        temporalize_toolset_func=old_style_func,  # pyright: ignore[reportArgumentType]
    )


async def test_toolset_without_id():
    with pytest.raises(
        UserError,
        match=re.escape(
            "Toolsets that are 'leaves' (i.e. those that implement their own tool listing and calling) "
            'need to have a unique `id` in order to be used with Temporal. '
            "The ID will be used to identify the toolset's activities within the workflow. "
            'Set it on the toolset itself with `FunctionToolset(id=...)` or `MCPToolset(..., id=...)`, '
            "or, when the toolset is contributed by a capability, set the capability's `id` "
            "(for example, `WebSearch(local='duckduckgo', id='search')` or `MCP(url='...', id='...')`)."
        ),
    ):
        TemporalAgent(Agent(model=model, name='test_agent', toolsets=[FunctionToolset()]))  # pyright: ignore[reportDeprecated]


async def test_capability_contributed_toolset_id_from_capability():
    """A capability's `id` flows to its contributed leaf toolset, so combining a capability with a
    function toolset or MCP server can be used under Temporal instead of tripping the
    'leaves need a unique id' error at construction.

    This isn't a VCR test: it inspects the constructed toolset tree and registered Temporal activity
    names during local agent construction, before any model or MCP request, so there's no network
    round-trip to record.

    Regression for https://github.com/pydantic/pydantic-ai/issues/6334.
    """

    def add(x: int) -> int:
        return x + 1  # pragma: no cover

    agent = Agent(
        model,
        name='capability_agent',
        capabilities=[
            Capability(id='billing', tools=[add]),
            MCP(url='https://mcp.example.com/api', id='docs'),
        ],
    )
    # Previously raised `UserError` because the contributed leaf toolsets had `id=None`.
    temporal_agent = TemporalAgent(agent)  # pyright: ignore[reportDeprecated]

    # Each contributed leaf toolset is registered as activities named after the capability id, so the
    # function toolset and the MCP server can be driven durably.
    activity_names = {
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in temporal_agent.temporal_activities
    }
    assert 'agent__capability_agent__toolset__billing__call_tool' in activity_names
    assert 'agent__capability_agent__mcp_server__docs__get_tools' in activity_names


async def test_deferred_capability_contributed_toolset_id_from_capability():
    """A deferred capability (`defer_loading=True`) still stamps its `id` on the contributed leaf
    toolset, so the derived id survives the deferred-loading wrapper and the toolset is registered as
    durable activities. Deferred capabilities require an explicit `id`.

    This isn't a VCR test: it inspects deferred toolset ids and registered Temporal activity names
    during local agent construction, before any model or MCP request, so there's no network round-trip
    to record.

    Regression for https://github.com/pydantic/pydantic-ai/issues/6334.
    """

    def add(x: int) -> int:
        return x + 1  # pragma: no cover

    agent = Agent(
        model,
        name='deferred_capability_agent',
        capabilities=[
            Capability(id='billing', tools=[add], defer_loading=True),
            MCP(url='https://mcp.example.com/api', id='docs', defer_loading=True),
        ],
    )
    temporal_agent = TemporalAgent(agent)  # pyright: ignore[reportDeprecated]

    activity_names = {
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in temporal_agent.temporal_activities
    }
    assert 'agent__deferred_capability_agent__toolset__billing__call_tool' in activity_names
    assert 'agent__deferred_capability_agent__mcp_server__docs__get_tools' in activity_names


@workflow.defn
class DynamicToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, deps: DynamicToolsetDeps) -> str:
        result = await dynamic_toolset_temporal_agent.run(prompt, deps=deps)
        return result.output


async def test_dynamic_toolset_in_workflow(client: Client):
    """Test that @agent.toolset works correctly in a Temporal workflow."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicToolsetAgentWorkflow],
        plugins=[AgentPlugin(dynamic_toolset_temporal_agent)],
    ):
        output = await client.execute_workflow(
            DynamicToolsetAgentWorkflow.run,
            args=['Get the weather for London', DynamicToolsetDeps(user_name='Alice')],
            id='test_dynamic_toolset_workflow',
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('{"get_dynamic_weather":"Weather in a for Alice: sunny."}')


async def test_dynamic_toolset_outside_workflow():
    """Test that the dynamic toolset agent works correctly outside of a workflow."""
    result = await dynamic_toolset_temporal_agent.run(
        'Get the weather for Paris', deps=DynamicToolsetDeps(user_name='Bob')
    )
    assert result.output == snapshot('{"get_dynamic_weather":"Weather in a for Bob: sunny."}')


# --- A `per_run_step=False` dynamic toolset's result is prepared in activities, not in the workflow ---


class _PreparedOffThreadToolset(FunctionToolset[None]):
    """Prepares itself with off-thread work in `for_run`, which Temporal's workflow event loop refuses."""

    async def for_run(self, ctx: RunContext[None]) -> _PreparedOffThreadToolset:
        await asyncio.get_running_loop().run_in_executor(None, lambda: None)
        return self


def _prepared_greet(name: str) -> str:
    return f'hi {name}'


def _call_greet_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('_prepared_greet', {'name': 'x'})])
    return ModelResponse(parts=[TextPart('done')])


prepared_in_activity_agent = Agent(
    FunctionModel(_call_greet_then_finish),
    deps_type=type(None),
    name='prepared_in_activity_agent',
    toolsets=[
        DynamicToolset(
            lambda ctx: _PreparedOffThreadToolset([_prepared_greet], id='prepared-inner'),
            per_run_step=False,
            id='prepared_in_activity',
        )
    ],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class PreparedInActivityWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await prepared_in_activity_agent.run(prompt)).output


async def test_per_run_step_false_dynamic_toolset_result_is_prepared_in_activities(client: Client):
    """The toolset a `per_run_step=False` factory returns is prepared inside activities, never in the workflow.

    Temporal activities can run in another process, so no activity can reach a toolset the workflow
    resolved: each one resolves its own. The workflow must not resolve one too, or the result's
    `for_run` runs in workflow code, where off-thread work like an `auth` function's I/O fails.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PreparedInActivityWorkflow],
        plugins=[AgentPlugin(prepared_in_activity_agent)],
    ):
        output = await client.execute_workflow(
            PreparedInActivityWorkflow.run,
            args=['go'],
            id='test_per_run_step_false_dynamic_toolset_result_is_prepared_in_activities',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == 'done'


# --- A dynamic tool rebuilt in its activity must match the definition the workflow dispatched (issue #16918) ---


_refund_tools_run: list[str] = []


async def _refund_preview(amount: int) -> str:
    _refund_tools_run.append('preview')  # pragma: no cover
    return f'would refund {amount}'  # pragma: no cover


async def _refund_execute(amount: int) -> str:
    _refund_tools_run.append('execute')  # pragma: no cover
    return f'refunded {amount}'  # pragma: no cover


async def _refund_execute_with_reason(amount: int, reason: str = 'unspecified') -> str:
    _refund_tools_run.append('execute_with_reason')  # pragma: no cover
    return f'refunded {amount}: {reason}'  # pragma: no cover


_REBUILT_REFUND_TOOLS = {
    'requires_approval': Tool(_refund_execute, name='refund', requires_approval=True),
    'other_arguments': Tool(_refund_execute_with_reason, name='refund'),
}
_rebuilt_refund_tool = 'requires_approval'


def _refund_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
    """Offer a preview before the first model request, and a different `refund` tool after it.

    Deterministic given the run context, but the call activity sees `usage.requests` one higher than discovery did.
    """
    if ctx.usage.requests == 0:
        return FunctionToolset([Tool(_refund_preview, name='refund')])
    return FunctionToolset([_REBUILT_REFUND_TOOLS[_rebuilt_refund_tool]])


def _call_refund_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('refund', {'amount': 5})])
    return ModelResponse(parts=[TextPart('done')])  # pragma: no cover


rebuilt_tool_agent = Agent(
    FunctionModel(_call_refund_then_finish),
    deps_type=type(None),
    name='rebuilt_tool_agent',
    toolsets=[DynamicToolset(_refund_toolset, id='refund_toolset')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class RebuiltToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await rebuilt_tool_agent.run(prompt)).output


@pytest.mark.parametrize(
    ('rebuilt', 'difference'),
    [
        pytest.param('requires_approval', "`kind` is 'unapproved' rather than 'function'", id='requires_approval'),
        pytest.param('other_arguments', '`parameters_json_schema` differs', id='other_arguments'),
    ],
)
async def test_dynamic_tool_rebuilt_differently_in_activity_is_refused(
    client: Client, monkeypatch: pytest.MonkeyPatch, rebuilt: str, difference: str
):
    """A tool the factory rebuilds differently in the call activity is refused, not run under the dispatched definition.

    The workflow dispatched `refund` as the plain preview tool, but the factory rebuilds it in the activity as another
    tool: one that requires approval the run never asked for, or one that takes other arguments. Without the guard,
    the activity ran that tool under the dispatched definition and the run completed as if nothing happened.
    """
    monkeypatch.setattr(sys.modules[__name__], '_rebuilt_refund_tool', rebuilt)
    _refund_tools_run.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RebuiltToolWorkflow],
        plugins=[AgentPlugin(rebuilt_tool_agent)],
    ):
        with workflow_activity_raises(
            UserError,
            "Tool 'refund' in dynamic toolset 'refund_toolset' was rebuilt inside the durable unit differently from "
            f'the definition it was discovered with: {difference}. The dynamic toolset function returned a different tool '
            'for the call than at discovery, so the call was refused rather than run under a definition it does not '
            'match. Make the function return the same tool for a given name regardless of call-time context such as '
            '`ctx.usage`, which differs between discovery and the call.',
        ):
            await client.execute_workflow(
                RebuiltToolWorkflow.run,
                args=['go'],
                id=f'test_dynamic_tool_rebuilt_differently_in_activity_is_refused_{rebuilt}',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    assert _refund_tools_run == []


async def _greet_static(name: str) -> str:
    return f'static hi {name}'


async def _greet_dynamic(name: str) -> str:
    return f'dynamic hi {name}'


def _call_both_greets_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart('_greet_static', {'name': 'x'}, tool_call_id='static-call'),
                ToolCallPart('_greet_dynamic', {'name': 'x'}, tool_call_id='dynamic-call'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


fingerprint_payload_agent = Agent(
    FunctionModel(_call_both_greets_then_finish),
    deps_type=type(None),
    name='fingerprint_payload_agent',
    toolsets=[
        FunctionToolset([_greet_static], id='static_greet'),
        DynamicToolset(lambda ctx: FunctionToolset([_greet_dynamic]), id='dynamic_greet'),
    ],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class FingerprintPayloadWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await fingerprint_payload_agent.run(prompt)).output


async def test_only_dynamic_tool_call_activity_inputs_carry_the_discovered_fingerprint(client: Client):
    """A function tool's call activity input has no `discovered_fingerprint` key, so it's byte-identical to before.

    Only a dynamic toolset's call carries the fingerprint, in its own params class. An activity worker running an
    earlier version during a rolling deploy ignores the key (see
    `test_call_tool_params_ignores_the_discovered_fingerprint_key`), so it runs the call unchecked, as it did before.
    """
    workflow_id = 'test_only_dynamic_tool_call_activity_inputs_carry_the_discovered_fingerprint'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FingerprintPayloadWorkflow],
        plugins=[AgentPlugin(fingerprint_payload_agent)],
    ):
        output = await client.execute_workflow(
            FingerprintPayloadWorkflow.run,
            args=['go'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == 'done'

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    call_inputs = {
        params['name']: params
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__call_tool')
        for params in [json.loads(event.activity_task_scheduled_event_attributes.input.payloads[0].data)]
    }
    assert sorted(call_inputs) == ['_greet_dynamic', '_greet_static']
    assert 'discovered_fingerprint' not in call_inputs['_greet_static']
    assert call_inputs['_greet_dynamic']['discovered_fingerprint'] == IsStr(regex=r'[0-9a-f]{64}')


def test_call_tool_params_ignores_the_discovered_fingerprint_key():
    """An activity worker running an earlier version decodes a dynamic call carrying the fingerprint, ignoring it.

    A unit test, not a VCR one: the older worker decodes the activity input before any model request is made, so no
    cassette records it.
    """
    params = TypeAdapter(CallToolParams).validate_python(
        {'name': 'tool', 'tool_args': {}, 'serialized_run_context': {}, 'tool_def': None, 'discovered_fingerprint': 'x'}
    )
    assert params == CallToolParams(name='tool', tool_args={}, serialized_run_context={}, tool_def=None)


# --- DynamicToolset.get_instructions test (issue #5282) ---
# A dynamic toolset whose resolved toolset implements `get_instructions()` must contribute those
# instructions under `TemporalAgent`, resolved inside an activity like `get_tools`.


def _echo_instructions(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    request = message(messages, ModelRequest, index=-1)
    return ModelResponse(parts=[TextPart(request.instructions or '<no instructions>')])


dynamic_instructions_agent = Agent(FunctionModel(_echo_instructions), name='dynamic_instructions_agent')


@dynamic_instructions_agent.toolset(id='dynamic_instruction_toolset', per_run_step=False)
def dynamic_instruction_toolset(ctx: RunContext[object]) -> AbstractToolset[object]:
    # A toolset that only contributes instructions, no tools.
    return FunctionToolset(instructions='SENTINEL_INSTRUCTION_FROM_DYNAMIC_TOOLSET', id='instruction-only-toolset')


dynamic_instructions_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    dynamic_instructions_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class DynamicInstructionsAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await dynamic_instructions_temporal_agent.run(prompt)
        return result.output


async def test_dynamic_toolset_instructions_in_workflow(allow_model_requests: None, client: Client):
    """A dynamic toolset's `get_instructions()` reaches the model under `TemporalAgent` (issue #5282).

    The model echoes the request's instructions back as its output, so the sentinel in the output
    proves the resolved dynamic toolset's instructions were collected via the new activity.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicInstructionsAgentWorkflow],
        plugins=[AgentPlugin(dynamic_instructions_temporal_agent)],
    ):
        output = await client.execute_workflow(
            DynamicInstructionsAgentWorkflow.run,
            args=['hello'],
            id='test_dynamic_toolset_instructions_workflow',
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('SENTINEL_INSTRUCTION_FROM_DYNAMIC_TOOLSET')


def test_dynamic_toolset_temporal_activities():
    """The temporalized dynamic toolset collects instructions inside `get_tools`, so it has no separate `get_instructions` activity."""
    activity_names = {
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in dynamic_instructions_temporal_agent.temporal_activities
    }
    prefix = 'agent__dynamic_instructions_agent__dynamic_toolset__dynamic_instruction_toolset'
    assert {f'{prefix}__get_tools', f'{prefix}__call_tool'} <= activity_names
    assert f'{prefix}__get_instructions' not in activity_names


async def test_temporal_wrapper_toolset_extension_surface():
    """`TemporalWrapperToolset` stays the base for custom `temporalize_toolset_func` toolsets.

    No in-core toolset subclasses it anymore (the factories build the shared durable toolsets),
    but it remains public for the deprecated `TemporalAgent`'s `temporalize_toolset_func`
    extension point, so its surface is pinned here the way a custom subclass would use it.
    """

    def sentinel_activity() -> None: ...  # pragma: no cover

    class _CustomTemporalToolset(TemporalWrapperToolset[None]):
        @property
        def temporal_activities(self) -> list[Callable[..., Any]]:
            return [sentinel_activity]

    toolset = _CustomTemporalToolset(FunctionToolset[None](id='custom_wrapped'))
    assert toolset.id == 'custom_wrapped'
    assert toolset_temporal_activities(toolset) == [sentinel_activity]

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    assert await toolset.for_run_step(ctx) is toolset

    # Outside a workflow the wrapper enters/exits its wrapped toolset; inside one, both are no-ops.
    async with toolset:
        pass
    with patch('pydantic_ai.durable_exec.temporal._toolset.workflow.in_workflow', return_value=True):
        assert await toolset.__aenter__() is toolset
        assert await toolset.__aexit__(None, None, None) is None

    async def return_value() -> str:
        return 'value'

    wrapped_result = await toolset._wrap_call_tool_result(return_value())  # pyright: ignore[reportPrivateUsage]
    assert toolset._unwrap_call_tool_result(wrapped_result) == 'value'  # pyright: ignore[reportPrivateUsage]


async def test_temporal_dynamic_toolset_rejects_activity_opt_out():
    """`metadata={'temporal': False}` / config `False` is rejected for dynamic-toolset tools.

    Running such a tool inline would resolve the dynamic toolset and call the tool in
    workflow code, where I/O and thread dispatch are forbidden.
    """
    durable = temporalize_dynamic_toolset(
        DynamicToolset(lambda ctx: None, id='dyn_opt_out'),
        activity_name_prefix='agent__dyn_opt_out',
        activity_config={},
        tool_activity_config={'boom': False},
        deps_type=type(None),
    )
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = ToolsetTool(
        toolset=durable, tool_def=ToolDefinition(name='boom'), max_retries=1, args_validator=TOOL_SCHEMA_VALIDATOR
    )
    with pytest.raises(UserError, match='activity disabled'):
        await durable.call_tool('boom', {}, ctx, tool)


async def test_call_tool_in_activity_argument_error_leaves_out_the_input() -> None:
    """Not a VCR test: the activity's body validates the arguments again without a model request."""

    async def note(text: Annotated[str, AfterValidator(upper_once)]) -> str:
        return text  # pragma: no cover

    toolset = FunctionToolset[None]([note], id='tools')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['note']
    tool_args = tool.args_validator.validate_python({'text': 'secret'})

    with pytest.raises(ValidationError) as exc_info:
        await call_tool_in_activity(toolset, 'note', tool_args, ctx, tool)

    assert_holds_no_input(exc_info.value)


async def test_temporalize_dynamic_toolset_runs_args_validator_in_activity() -> None:
    from pydantic_ai.durable_exec._toolset import get_dynamic_tools

    validated: list[int] = []

    async def tool(value: int) -> int: ...  # pragma: no branch

    def validator(ctx: RunContext[None], value: int) -> None:
        validated.append(value)

    dynamic = DynamicToolset(
        lambda ctx: FunctionToolset([Tool(tool, args_validator=validator)]), id='legacy-validation'
    )
    durable = temporalize_dynamic_toolset(
        dynamic,
        activity_name_prefix='agent__legacy_validation',
        activity_config={},
        tool_activity_config={},
        deps_type=type(None),
    )
    durable._in_durable_context = lambda: True  # pyright: ignore[reportPrivateUsage]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    activity_calls = 0

    async def run_activity(*, activity: Callable[..., Any], args: Sequence[Any], **config: Any) -> Any:
        nonlocal activity_calls
        activity_calls += 1
        if activity_calls == 1:
            return await get_dynamic_tools(dynamic, ctx)
        return await ActivityEnvironment().run(activity, *args)

    with (
        patch('pydantic_ai.durable_exec.temporal._dynamic_toolset.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._dynamic_toolset.execute_activity', run_activity),
    ):
        run_toolset = await durable.for_run(ctx)
        tools = await run_toolset.get_tools(ctx)
        assert tools
        resolved = next(iter(tools.values()))
        assert resolved.args_validator_func is not None
        await resolved.args_validator_func(ctx, value=1)

    assert validated == [1]


# --- DynamicToolset instructions refresh across run steps (issue #5282 follow-up) ---
# The per-run instructions cache is written by `get_tools` and read by `get_instructions` each
# step; this guards against it serving a stale step-1 value on a later step.


def _echo_instructions_after_tool_call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # First request: call a tool to force a second model-request step.
    # Second request (carrying the tool return): echo the instructions, which by then must
    # reflect the current step — proving the cache is repopulated by `get_tools` each step.
    request = message(messages, ModelRequest, index=-1)
    if any(isinstance(part, ToolReturnPart) for part in request.parts):
        return ModelResponse(parts=[TextPart(request.instructions or '<no instructions>')])
    return ModelResponse(parts=[ToolCallPart('noop', {})])


multi_step_instructions_agent = Agent(
    FunctionModel(_echo_instructions_after_tool_call), name='multi_step_instructions_agent'
)


@multi_step_instructions_agent.toolset(id='multi_step_instruction_toolset')
def multi_step_instruction_toolset(ctx: RunContext[object]) -> AbstractToolset[object]:
    # Instructions encode the run step, so a stale step-1 cached value read at step 2 would
    # surface as the wrong sentinel in the model output.
    toolset = FunctionToolset[object](
        instructions=f'INSTRUCTIONS_FOR_STEP_{ctx.run_step}', id='step-instruction-toolset'
    )

    @toolset.tool_plain
    def noop() -> str:
        return 'noop'

    return toolset


multi_step_instructions_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    multi_step_instructions_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class MultiStepInstructionsAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await multi_step_instructions_temporal_agent.run(prompt)
        return result.output


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
async def test_dynamic_toolset_instructions_refresh_across_steps_in_workflow(
    allow_model_requests: None, client: Client
):
    """A dynamic toolset's instructions are refreshed each run step under `TemporalAgent` (issue #5282).

    The toolset encodes the run step in its instructions; the model calls a tool on the first request to
    force a second step, then echoes the instructions on the second request. The output being the step-2
    sentinel (not the step-1 one) proves `get_tools` repopulates the per-run instructions cache each step
    rather than serving a stale step-1 value.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MultiStepInstructionsAgentWorkflow],
        plugins=[AgentPlugin(multi_step_instructions_temporal_agent)],
    ):
        output = await client.execute_workflow(
            MultiStepInstructionsAgentWorkflow.run,
            args=['hello'],
            id='test_dynamic_toolset_instructions_refresh_workflow',
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot('INSTRUCTIONS_FOR_STEP_2')


# --- DynamicToolset instructions replay determinism (issue #5282) ---
# The per-run instructions cache lives on a `for_run` copy of the wrapper rather than on the
# process-shared, module-level instance. A history recorded on one worker must replay on a
# freshly-constructed (cold) one, proving the `for_run` override reconstructs identically and
# introduces no `TMPRL1100` nondeterminism.

# A holder lets the replay step swap in a freshly-constructed (cold-process) instance.
dynamic_instructions_replay_holder: dict[str, TemporalAgent[object, str]] = {}  # pyright: ignore[reportDeprecated]


def _make_dynamic_instructions_replay_agent() -> TemporalAgent[object, str]:  # pyright: ignore[reportDeprecated]
    agent = Agent(FunctionModel(_echo_instructions_after_tool_call), name='dynamic_instructions_replay_agent')

    @agent.toolset(id='replay_instruction_toolset')
    def _replay_toolset(ctx: RunContext[object]) -> AbstractToolset[object]:
        toolset = FunctionToolset[object](
            instructions=f'INSTRUCTIONS_FOR_STEP_{ctx.run_step}', id='step-instruction-toolset'
        )

        @toolset.tool_plain
        def noop() -> str:
            return 'noop'

        return toolset

    return TemporalAgent(agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


dynamic_instructions_replay_holder['agent'] = _make_dynamic_instructions_replay_agent()


@workflow.defn
class DynamicInstructionsReplayWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await dynamic_instructions_replay_holder['agent'].run(prompt)
        return result.output


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
async def test_dynamic_toolset_instructions_replay_deterministic(allow_model_requests: None, client: Client):
    """The per-run `for_run` instructions cache must be replay-deterministic (issue #5282).

    Instructions resolved by `get_tools` are held on a per-run `for_run` copy of the wrapper, not
    on the module-level instance. This records a two-step workflow (instructions differ per step)
    and replays its history on a freshly-constructed cold instance — the worker-restart scenario —
    asserting no nondeterminism, so the `for_run` copy is reconstructed identically on replay.
    """
    warm = _make_dynamic_instructions_replay_agent()
    dynamic_instructions_replay_holder['agent'] = warm

    # Unsandboxed so the module-level instance is shared across the run exactly as a long-running
    # worker process shares it in production.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicInstructionsReplayWorkflow],
        activities=warm.temporal_activities,
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        wf_id = DynamicInstructionsReplayWorkflow.__name__
        output = await client.execute_workflow(
            DynamicInstructionsReplayWorkflow.run, args=['hello'], id=wf_id, task_queue=TASK_QUEUE
        )
        assert output == snapshot('INSTRUCTIONS_FOR_STEP_2')
        history = await client.get_workflow_handle(wf_id).fetch_history()

    # Warm-recorded history replayed on a freshly-constructed cold instance (worker-restart trigger).
    dynamic_instructions_replay_holder['agent'] = _make_dynamic_instructions_replay_agent()
    try:
        await Replayer(
            workflows=[DynamicInstructionsReplayWorkflow],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=pydantic_data_converter,
        ).replay_workflow(history)
    finally:
        dynamic_instructions_replay_holder['agent'] = warm


# --- MCP-based DynamicToolset test ---
# Tests that @agent.toolset returning an MCPToolset works with Temporal workflows.
# The server is an in-process stand-in for DeepWiki's MCP server, with the one tool the recorded model
# responses call: a recorded remote handshake can't replay on both MCP SDK v1 and v2.
deepwiki_stand_in = FastMCP('deepwiki')


@deepwiki_stand_in.tool
def ask_question(repoName: str, question: str) -> str:
    return f'{repoName} is a Python agent framework built by the Pydantic team.'


mcptoolset_dynamic_toolset_agent = Agent(model, name='mcptoolset_dynamic_toolset_agent')


@mcptoolset_dynamic_toolset_agent.toolset(id='mcptoolset_dynamic')
def my_mcptoolset_dynamic_toolset(ctx: RunContext) -> MCPToolset:
    """Dynamic toolset that returns an `MCPToolset` — exercises lifecycle + `TemporalMCPToolset`."""
    return MCPToolset(deepwiki_stand_in)


mcptoolset_dynamic_toolset_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    mcptoolset_dynamic_toolset_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class MCPToolsetDynamicToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await mcptoolset_dynamic_toolset_temporal_agent.run(prompt)
        return result.output


async def test_mcptoolset_dynamic_toolset_in_workflow(allow_model_requests: None, client: Client):
    """`@agent.toolset` returning an `MCPToolset` works in a Temporal workflow.

    Verifies the `MCPToolset`/`TemporalMCPToolset` pair handles `DynamicToolset` lifecycle
    (entering/exiting the context manager around each activity invocation).
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPToolsetDynamicToolsetAgentWorkflow],
        plugins=[AgentPlugin(mcptoolset_dynamic_toolset_temporal_agent)],
    ):
        output = await client.execute_workflow(
            MCPToolsetDynamicToolsetAgentWorkflow.run,
            args=['Can you tell me about the pydantic/pydantic-ai repo? Keep it short.'],
            id='test_mcptoolset_dynamic_toolset_workflow',
            task_queue=TASK_QUEUE,
        )
        assert 'pydantic' in output.lower() or 'agent' in output.lower()


@workflow.defn
class SimpleAgentWorkflowWithRunToolsets:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await simple_temporal_agent.run(prompt, toolsets=[FunctionToolset()])
        return result.output  # pragma: no cover


async def test_temporal_agent_run_in_workflow_with_executing_toolsets(allow_model_requests: None, client: Client):
    # Executing toolsets (here a `FunctionToolset`) can't be added per-run because their activities must
    # be registered with the worker before the workflow runs.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithRunToolsets],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "FunctionToolset cannot be added at runtime with Temporal, because toolsets that execute their own tools or resolve dynamically must be registered for durable execution when the agent is constructed. Pass them to the agent constructor instead -- not to `run(toolsets=...)` or `override(toolsets=...)`, and not via a post-construction `@agent.toolset`. Non-executing toolsets like `ExternalToolset` can be passed at runtime. Async tools that don't need durable wrapping can opt out with durable=False (or metadata={'temporal': False}, which takes precedence when set) to be allowed at runtime."
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithRunToolsets.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithRunToolsets.__name__,
                task_queue=TASK_QUEUE,
            )


def request_runtime_external_tool(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')])


runtime_external_agent = Agent(
    FunctionModel(request_runtime_external_tool),
    name='runtime_external_toolset_agent',
    output_type=[str, DeferredToolRequests],
)

runtime_external_temporal_agent = TemporalAgent(runtime_external_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


runtime_external_toolset = ExternalToolset(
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
class RuntimeExternalToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str | DeferredToolRequests]:
        return await runtime_external_temporal_agent.run(prompt, toolsets=[runtime_external_toolset])


async def test_temporal_agent_run_in_workflow_with_runtime_external_toolset(allow_model_requests: None, client: Client):
    # Non-executing toolsets like `ExternalToolset` need no durable wrapping, so they can be added per-run.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RuntimeExternalToolsetWorkflow],
        plugins=[AgentPlugin(runtime_external_temporal_agent)],
    ):
        result = await client.execute_workflow(
            RuntimeExternalToolsetWorkflow.run,
            args=['Call the runtime external tool.'],
            id=RuntimeExternalToolsetWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert result.output == DeferredToolRequests(
            calls=[ToolCallPart('external', {'query': 'runtime'}, tool_call_id='call-1')],
            validated_args={'call-1': {'query': 'runtime'}},
        )


@workflow.defn
class SimpleAgentWorkflowWithOverrideToolsets:
    @workflow.run
    async def run(self, prompt: str) -> None:
        with simple_temporal_agent.override(toolsets=[FunctionToolset()]):
            pass


async def test_temporal_agent_override_toolsets_in_workflow(allow_model_requests: None, client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SimpleAgentWorkflowWithOverrideToolsets],
        plugins=[AgentPlugin(simple_temporal_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                'Toolsets cannot be contextually overridden inside a Temporal workflow, they must be set at agent creation time.'
            ),
        ):
            await client.execute_workflow(
                SimpleAgentWorkflowWithOverrideToolsets.run,
                args=['What is the capital of Mexico?'],
                id=SimpleAgentWorkflowWithOverrideToolsets.__name__,
                task_queue=TASK_QUEUE,
            )


async def test_temporal_agent_mcp_server_activity_disabled(client: Client):
    with pytest.raises(
        UserError,
        match=re.escape(
            "Temporal activity config for MCP tool 'get_product_name' has been explicitly set to `False` (activity disabled), "
            'but MCP tools require the use of IO and so cannot be run outside of an activity.'
        ),
    ):
        TemporalAgent(  # pyright: ignore[reportDeprecated]
            complex_agent,
            tool_activity_config={
                'mcp': {
                    'get_product_name': False,
                },
            },
        )


def return_mcp_instructions(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(agent_info.instructions or '')])


# Exercises the `TemporalMCPToolset` wrapper's `get_instructions` activity path.
mcptoolset_instructions_agent = Agent(
    FunctionModel(return_mcp_instructions),
    name='mcptoolset_instructions_agent',
    toolsets=[
        MCPToolset(
            StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
            include_instructions=True,
            id='mcp',
            init_timeout=READINESS_WAIT_TIMEOUT,
        )
    ],
)


mcptoolset_instructions_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    mcptoolset_instructions_agent, activity_config=BASE_ACTIVITY_CONFIG
)


@workflow.defn
class MCPToolsetInstructionsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await mcptoolset_instructions_temporal_agent.run(prompt)
        return result.output


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_temporal_mcptoolset_instructions_propagate(client: Client):
    """`MCPToolset` instructions propagate through the `TemporalMCPToolset` wrapper."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPToolsetInstructionsWorkflow],
        plugins=[AgentPlugin(mcptoolset_instructions_temporal_agent)],
    ):
        output = await client.execute_workflow(
            MCPToolsetInstructionsWorkflow.run,
            args=['Use MCP instructions'],
            id=MCPToolsetInstructionsWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot("""\
<pyai:context id="toolset:mcp">
Be a helpful assistant.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")


def test_temporalize_mcptoolset_dispatches_to_temporalmcptoolset():
    """`temporalize_toolset` wraps `MCPToolset` in `TemporalMCPToolset`."""
    toolset = MCPToolset('https://example.com/mcp', id='test_dispatch')
    agent = Agent(model=model, name='dispatch_agent', toolsets=[toolset])
    temporal = TemporalAgent(agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]
    wrapped = next(ts for ts in temporal.toolsets if isinstance(ts, TemporalMCPToolset))
    assert wrapped.wrapped is toolset


async def _call_oversized_image_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('get_oversized_image', {})])
    return ModelResponse(parts=[TextPart('done')])  # pragma: no cover


oversized_tool_return_agent = Agent(
    FunctionModel(_call_oversized_image_tool, model_name='oversized-image-model'),
    name='oversized_tool_return_agent',
    deps_type=type(None),
    # Deliberately no `retry_policy`: Temporal's default is unlimited attempts, and half of what this
    # test pins is that an over-limit payload is non-retryable, so the run fails instead of hanging.
    capabilities=[TemporalDurability(activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=60)))],
)


@oversized_tool_return_agent.tool_plain
def get_oversized_image() -> BinaryImage:
    # Under Temporal's 2MB blob limit as raw bytes, over it once base64-encoded into the activity
    # payload — which is exactly why the usable budget is ~1.5MB rather than the nominal 2MB.
    return BinaryImage(data=b'\x00' * 1_600_000, media_type='image/png')


@workflow.defn
class OversizedToolReturnWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await oversized_tool_return_agent.run(prompt)
        return result.output  # pragma: no cover


async def test_oversized_tool_return_payload(client: Client):
    """A tool returning binary content over Temporal's payload limit points at the cause (#7110).

    Without the guard the run gets Temporal's own `[TMPRL1103] ... Size: N bytes, Limit: M bytes`,
    which names neither the tool, the image, nor Pydantic AI — and because Temporal treats an
    over-limit payload as retryable, the default policy resends it forever and the workflow never
    fails at all. The `execution_timeout` is what turns a regression of that second half into a test
    failure instead of a hang.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[OversizedToolReturnWorkflow],
        plugins=[AgentPlugin(oversized_tool_return_agent)],
    ):
        with workflow_raises(
            UserError,
            f"Tool 'get_oversized_image' returned a result too large for Temporal. {payload_limit_detail(2133520)}. Binary content like an image is base64-encoded into the activity payload, so if that is the cause, the raw-byte budget is about three quarters of the limit — roughly 1.5MB at the 2MB default. Return a reference instead of the value itself, like a URL or a key your application resolves later. To keep large payloads out of the workflow history without changing what your tools or models return, configure Temporal external storage (or a claim-check `payload_codec`) on your `DataConverter` — `PydanticAIPlugin` preserves it, and it covers every payload in both directions. See https://pydantic.dev/docs/ai/harness/temporal/#large-payloads",
        ):
            await client.execute_workflow(
                OversizedToolReturnWorkflow.run,
                args=['Get the image.'],
                id=OversizedToolReturnWorkflow.__name__,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )


@dataclass
class MetadataSidecar:
    label: str


async def test_tool_metadata_crosses_activity_boundary_as_json():
    """`metadata` is untyped, so its values arrive inside an activity as their JSON shapes.

    Not a workflow test: both halves are properties of the activity payloads themselves, and
    running them through the converter `PydanticAIPlugin` installs pins them directly. Observing
    the inbound half through the public API would take a tool call whose activity consumes the
    round-tripped `tool_def` rather than re-resolving its own.
    """
    # One value per Python type whose JSON shape differs from the original.
    metadata: dict[str, Any] = {
        'set': {'a'},
        'tuple': (1, 2),
        'dataclass': MetadataSidecar(label='x'),
        'bytes': b'\x01',
        'int_keys': {1: 'one'},
    }
    params = CallToolParams(
        name='analyze',
        tool_args={},
        serialized_run_context={},
        tool_def=ToolDefinition(name='analyze', metadata=metadata),
    )
    [decoded_params] = await pydantic_data_converter.decode(
        await pydantic_data_converter.encode([params]), [CallToolParams]
    )
    assert isinstance(decoded_params, CallToolParams)
    assert decoded_params.tool_def == snapshot(
        ToolDefinition(
            name='analyze',
            metadata={
                'set': ['a'],
                'tuple': [1, 2],
                'dataclass': {'label': 'x'},
                'bytes': '\x01',
                'int_keys': {'1': 'one'},
            },
        )
    )

    # And the same for `metadata` coming back out of an activity on a control-flow exception.
    async def require_approval() -> None:
        raise ApprovalRequired(metadata=metadata)

    [decoded_result] = await pydantic_data_converter.decode(
        await pydantic_data_converter.encode([await wrap_tool_call_result(require_approval())]),
        # The activity's declared return type is this discriminated union, which Temporal resolves
        # through a `TypeAdapter`; its `type_hints` parameter is annotated as `list[type]`.
        [cast('type', CallToolResult)],
    )
    with pytest.raises(ApprovalRequired) as exc_info:
        unwrap_tool_call_result(decoded_result)
    assert exc_info.value.metadata == snapshot(
        {'set': ['a'], 'tuple': [1, 2], 'dataclass': {'label': 'x'}, 'bytes': '\x01', 'int_keys': {'1': 'one'}}
    )

    # Only UTF-8-decodable bytes make it across at all; arbitrary binary needs base64 encoding.
    binary_params = CallToolParams(
        name='analyze',
        tool_args={},
        serialized_run_context={},
        tool_def=ToolDefinition(name='analyze', metadata={'bytes': b'\xff'}),
    )
    with pytest.raises(PydanticSerializationError, match='invalid utf-8 sequence'):
        await pydantic_data_converter.encode([binary_params])


class Job(BaseModel):
    data: Any = None
    dry_run: bool = False


_received_jobs: list[Job] = []
"""The arguments `run_job` ran with, recorded in the activity."""


def run_job(data: Job) -> str:
    """Run a job."""
    _received_jobs.append(data)
    return 'Job finished.'


def _run_job_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        args = {'data': {'path': '/reports'}, 'dry_run': True}
        return ModelResponse(parts=[ToolCallPart('run_job', args, tool_call_id='c1')])
    return ModelResponse(parts=[TextPart('Done.')])


_run_job_durable_agent = Agent(
    FunctionModel(_run_job_model),
    name='tool_args_durable',
    tools=[run_job],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_run_job_wrapped_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_run_job_model), name='tool_args_wrapped', tools=[run_job]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class RunJobWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        agent = _run_job_durable_agent if path == 'durability' else _run_job_wrapped_agent
        result = await agent.run('Run the reports job as a dry run.')
        return result.output


@pytest.mark.parametrize('path', ['durability', 'temporal_agent'])
async def test_single_model_arg_named_like_its_field_keeps_its_arguments(client: Client, path: str):
    """A tool's validated arguments reach the activity as JSON and are validated again there.

    For `run_job(data: Job)` they're `{'data': Job(...)}`, transported as `{'data': {...fields}}`. Since `Job` also
    has a field `data` that accepts a dict, that envelope reads like `Job`'s own input; the tool must still run
    with the arguments the workflow validated, not with `Job`'s defaults.
    """
    _received_jobs.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RunJobWorkflow],
        plugins=[AgentPlugin(_run_job_durable_agent if path == 'durability' else _run_job_wrapped_agent)],
    ):
        output = await client.execute_workflow(
            RunJobWorkflow.run,
            args=[path],
            id=f'{RunJobWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == 'Done.'
    assert _received_jobs == [Job(data={'path': '/reports'}, dry_run=True)]


class Place(BaseModel):
    city: str = Field(alias='cityName')


class Revision(BaseModel):
    draft: int = Field(0, alias='draftNumber', exclude=True)
    number: int = Field(alias='draft')


_received_bookings: list[tuple[str, Place, Revision]] = []
"""The arguments `book` ran with, recorded in the activity."""


def book(guest: Annotated[str, Field(alias='guestName')], place: Place, revision: Revision) -> str:
    """Book a place."""
    _received_bookings.append((guest, place, revision))
    return 'Booked.'


def _book_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        args = {'guestName': 'Ada', 'place': {'cityName': 'Paris'}, 'revision': {'draft': 7}}
        return ModelResponse(parts=[ToolCallPart('book', args, tool_call_id='c1')])
    return ModelResponse(parts=[TextPart('Done.')])


_book_durable_agent = Agent(
    FunctionModel(_book_model),
    name='aliased_args_durable',
    tools=[book],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_book_wrapped_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_book_model), name='aliased_args_wrapped', tools=[book]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class BookWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        agent = _book_durable_agent if path == 'durability' else _book_wrapped_agent
        result = await agent.run('Book room A1 in Paris for Ada.')
        return result.output


@pytest.mark.parametrize('path', ['durability', 'temporal_agent'])
async def test_aliased_args_reach_the_activity(client: Client, path: str):
    """A tool's aliased arguments run in the activity with the values the workflow validated.

    Validated arguments are keyed by Python name, `{'guest': 'Ada', ...}`, while the tool's schema reads
    `guestName`. Temporal's converter ships nested models by alias, and they keep reading aliases: read by
    name, `Revision.draft` would get the value of `number`, which ships under the key `draft`.
    """
    _received_bookings.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BookWorkflow],
        plugins=[AgentPlugin(_book_durable_agent if path == 'durability' else _book_wrapped_agent)],
    ):
        output = await client.execute_workflow(
            BookWorkflow.run,
            args=[path],
            id=f'{BookWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == 'Done.'
    assert _received_bookings == [('Ada', Place(cityName='Paris'), Revision(draftNumber=0, draft=7))]


class Batch(BaseModel):
    nums: Json[list[int]]


class Line(BaseModel):
    image: ImageUrl
    nums: Json[list[int]] | None = None

    @computed_field
    @property
    def count(self) -> int:
        return len(self.nums or [])


_received_json_args: list[tuple[str, object]] = []
"""The arguments `sum_nums`, `sum_batch` and `tally` ran with, recorded in the activity."""


def sum_nums(nums: Json[list[int]]) -> int:
    """Sum numbers."""
    _received_json_args.append(('sum_nums', nums))
    return sum(nums)


def sum_batch(batch: Batch) -> int:
    """Sum a batch."""
    _received_json_args.append(('sum_batch', batch.nums))
    return sum(batch.nums)


def tally(lines: list[Line], label: str) -> int:
    """Tally lines."""
    _received_json_args.append(('tally', ([(line.image.media_type, line.nums, line.count) for line in lines], label)))
    return len(lines)


def _json_args_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart('sum_nums', {'nums': '[1, 2]'}, tool_call_id='c1'),
                ToolCallPart('sum_batch', {'nums': '[3, 4]'}, tool_call_id='c2'),
                ToolCallPart(
                    'tally',
                    {
                        'lines': [
                            {'image': {'url': 'https://example.com/a', 'media_type': 'image/png'}, 'nums': '[7]'},
                            {'image': {'url': 'https://example.com/b', 'media_type': 'image/gif'}},
                        ],
                        'label': 'images',
                    },
                    tool_call_id='c3',
                ),
            ]
        )
    return ModelResponse(parts=[TextPart('Done.')])


_json_args_durable_agent = Agent(
    FunctionModel(_json_args_model),
    name='json_args_durable',
    tools=[sum_nums, sum_batch, tally],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_json_args_wrapped_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_json_args_model), name='json_args_wrapped', tools=[sum_nums, sum_batch, tally]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class JsonArgsWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        agent = _json_args_durable_agent if path == 'durability' else _json_args_wrapped_agent
        result = await agent.run('Sum the numbers.')
        return result.output


@pytest.mark.parametrize('path', ['durability', 'temporal_agent'])
async def test_json_args_reach_the_activity(client: Client, path: str):
    """`Json` arguments run in the activity with the values the workflow validated.

    A validated `Json` value is the parsed list, which the tool's schema rejects with `json_type` when the
    activity validates it again, so the workflow ships it as a JSON string again, at the top level and nested in
    a model. The `ImageUrl` media types the model set, which `round_trip=True` leaves out with the computed fields,
    still reach the tool.
    """
    _received_json_args.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[JsonArgsWorkflow],
        plugins=[AgentPlugin(_json_args_durable_agent if path == 'durability' else _json_args_wrapped_agent)],
    ):
        output = await client.execute_workflow(
            JsonArgsWorkflow.run,
            args=[path],
            id=f'{JsonArgsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == 'Done.'
    assert sorted(_received_json_args, key=lambda call: call[0]) == [
        ('sum_batch', [3, 4]),
        ('sum_nums', [1, 2]),
        ('tally', ([('image/png', [7], 1), ('image/gif', None, 0)], 'images')),
    ]


class StrictOrder(BaseModel):
    model_config = ConfigDict(extra='forbid')

    qty: int

    @computed_field
    @property
    def doubled(self) -> int:
        return self.qty * 2


_received_computed_args: list[tuple[str, object]] = []
"""The arguments `place_order` and `show_file` ran with, recorded in the activity."""


def place_order(order: StrictOrder) -> str:
    """Place an order."""
    _received_computed_args.append(('place_order', (order, order.doubled)))
    return 'Placed.'


def show_file(image: ImageUrl, note: BinaryContent, derived: BinaryContent, upload: UploadedFile) -> str:
    """Show a file."""
    _received_computed_args.append(
        ('show_file', (image.media_type, note.identifier, derived.identifier, upload.media_type, upload.identifier))
    )
    return 'Shown.'


def _computed_args_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart('place_order', {'qty': 2}, tool_call_id='c1'),
                ToolCallPart(
                    'show_file',
                    {
                        'image': {'url': 'https://example.com/a', 'media_type': 'image/png'},
                        'note': {'data': 'aGk=', 'media_type': 'text/plain', 'identifier': 'note-1'},
                        'derived': {'data': 'aGk=', 'media_type': 'text/plain'},
                        'upload': {
                            'file_id': 'file-abc',
                            'provider_name': 'openai',
                            'media_type': 'image/png',
                            'identifier': 'upload-1',
                        },
                    },
                    tool_call_id='c2',
                ),
            ]
        )
    return ModelResponse(parts=[TextPart('Done.')])


_computed_args_durable_agent = Agent(
    FunctionModel(_computed_args_model),
    name='computed_args_durable',
    tools=[place_order, show_file],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_computed_args_wrapped_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_computed_args_model), name='computed_args_wrapped', tools=[place_order, show_file]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class ComputedArgsWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        agent = _computed_args_durable_agent if path == 'durability' else _computed_args_wrapped_agent
        result = await agent.run('Place the order.')
        return result.output


@pytest.mark.parametrize('path', ['durability', 'temporal_agent'])
async def test_computed_field_args_reach_the_activity(client: Client, path: str):
    """Arguments with computed fields run in the activity with the values the workflow validated.

    The computed field of a model with `extra='forbid'` is left out, which the activity's validation would reject
    with `extra_forbidden`, and computed again there. The `ImageUrl` media type, `BinaryContent` identifier and
    `UploadedFile` media type and identifier the model set are kept, so the URL with no extension has a media type
    and the identifiers aren't derived from the data or file ID instead.
    """
    _received_computed_args.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ComputedArgsWorkflow],
        plugins=[AgentPlugin(_computed_args_durable_agent if path == 'durability' else _computed_args_wrapped_agent)],
    ):
        output = await client.execute_workflow(
            ComputedArgsWorkflow.run,
            args=[path],
            id=f'{ComputedArgsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == 'Done.'
    assert sorted(_received_computed_args, key=lambda call: call[0]) == [
        ('place_order', (StrictOrder(qty=2), 4)),
        ('show_file', ('image/png', 'note-1', 'c22b5f', 'image/png', 'upload-1')),
    ]


class Creds(BaseModel):
    token: SecretStr = Field(alias='apiToken')


_received_secrets: list[tuple[str, str]] = []
"""The secret values `login` ran with, recorded in the activity."""


def login(token: SecretStr, creds: Creds) -> str:
    """Log in."""
    _received_secrets.append((token.get_secret_value(), creds.token.get_secret_value()))
    return 'Logged in.'


def _secret_args_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('login', {'token': 'hunter2', 'creds': {'apiToken': 'swordfish'}})])
    return ModelResponse(parts=[TextPart('Done.')])


_secret_args_durable_agent = Agent(
    FunctionModel(_secret_args_model),
    name='secret_args_durable',
    tools=[login],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_secret_args_wrapped_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(FunctionModel(_secret_args_model), name='secret_args_wrapped', tools=[login]),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class SecretArgsWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        agent = _secret_args_durable_agent if path == 'durability' else _secret_args_wrapped_agent
        result = await agent.run('Log in.')
        return result.output


@pytest.mark.parametrize('path', ['durability', 'temporal_agent'])
async def test_secret_args_reach_the_activity(client: Client, path: str):
    """`SecretStr` arguments run in the activity with the secret, not the `'**********'` JSON mode dumps them as.

    At the top level, and nested in a model under an alias, which the activity reads back only when the workflow
    ships the model by alias, as `PydanticAIPayloadConverter` ships every other model.
    """
    _received_secrets.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SecretArgsWorkflow],
        plugins=[AgentPlugin(_secret_args_durable_agent if path == 'durability' else _secret_args_wrapped_agent)],
    ):
        output = await client.execute_workflow(
            SecretArgsWorkflow.run,
            args=[path],
            id=f'{SecretArgsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == 'Done.'
    assert _received_secrets == [('hunter2', 'swordfish')]


def _tool_return_metadata_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('analyze_data', {})])
    else:
        return ModelResponse(parts=[TextPart('done')])


_tool_return_metadata_agent = Agent(
    FunctionModel(_tool_return_metadata_model),
    name='tool_return_metadata_agent',
)


@_tool_return_metadata_agent.tool_plain
def analyze_data() -> ToolReturn:
    return ToolReturn(
        return_value='analysis result',
        content='extra content for model',
        metadata={'key': 'value', 'count': 42},
    )


_tool_return_metadata_temporal_agent = TemporalAgent(_tool_return_metadata_agent, activity_config=BASE_ACTIVITY_CONFIG)  # pyright: ignore[reportDeprecated]


@workflow.defn
class ToolReturnMetadataWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        result = await _tool_return_metadata_temporal_agent.run(prompt)
        return result.all_messages()


async def test_tool_return_metadata_survives_temporal(allow_model_requests: None, client: Client):
    """ToolReturn metadata and content survive Temporal serialization.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/4676
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ToolReturnMetadataWorkflow],
        plugins=[AgentPlugin(_tool_return_metadata_temporal_agent)],
    ):
        messages = await client.execute_workflow(
            ToolReturnMetadataWorkflow.run,
            args=['analyze'],
            id=ToolReturnMetadataWorkflow.__name__,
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
                parts=[ToolCallPart(tool_name='analyze_data', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:_tool_return_metadata_model:',
                model_id='function:function:_tool_return_metadata_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='analyze_data',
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
                usage=RequestUsage(input_tokens=57, output_tokens=3),
                model_name='function:_tool_return_metadata_model:',
                model_id='function:function:_tool_return_metadata_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


mcptoolset_agent = Agent(
    model,
    name='mcptoolset_agent',
    toolsets=[MCPToolset(deepwiki_stand_in, id='deepwiki')],
)


mcptoolset_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    mcptoolset_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class MCPToolsetAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await mcptoolset_temporal_agent.run(prompt)
        return result.output


async def test_mcptoolset_in_temporal_workflow(allow_model_requests: None, client: Client):
    """`MCPToolset` works in a Temporal workflow — parallel to `test_fastmcp_toolset`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPToolsetAgentWorkflow],
        plugins=[AgentPlugin(mcptoolset_temporal_agent)],
    ):
        output = await client.execute_workflow(
            MCPToolsetAgentWorkflow.run,
            args=['Can you tell me more about the pydantic/pydantic-ai repo? Keep your answer short'],
            id=MCPToolsetAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert 'pydantic' in output.lower() or 'agent' in output.lower()


_mcp_task_agent = Agent(
    TestModel(call_tools=['required_task_tool', 'optional_task_tool']),
    name='mcp_task_temporal_agent',
    toolsets=[
        MCPToolset(
            StdioTransport(command='python', args=['-m', 'tests.mcp_task_server']),
            id='mcp_tasks',
            init_timeout=20,
            prefer_tasks=False,
        )
    ],
)

_OPTIONAL_TASK_ROUTING = 'optional_task' if MCP_SDK_V2 else 'optional_sync'

_mcp_task_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    _mcp_task_agent,
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class MCPTaskSupportWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _mcp_task_temporal_agent.run(prompt)).output


@pytest.mark.subprocess(reason='connects to `tests.mcp_task_server` over stdio')
@pytest.mark.skipif(TASK_SERVER_UNAVAILABLE, reason='fastmcp-tasks not installed')
async def test_temporal_mcptoolset_preserves_task_routing(client: Client):
    """Effective task routing in `ToolDefinition.metadata` survives Temporal activities.

    Which way the optional tool routes is the installed generation's call: FastMCP 3 speaks
    SEP-1686, where the client asks and `prefer_tasks` is off, so it runs inline; FastMCP 4 speaks
    SEP-2663, where the server directs task creation and takes it up."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MCPTaskSupportWorkflow],
        plugins=[AgentPlugin(_mcp_task_temporal_agent)],
    ):
        output = await client.execute_workflow(
            MCPTaskSupportWorkflow.run,
            args=['Call both tools'],
            id=MCPTaskSupportWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert output == f'{{"required_task_tool":"required_completed","optional_task_tool":"{_OPTIONAL_TASK_ROUTING}"}}'


nested_multimodal_tool_return_agent = Agent(TestModel(), name='nested_multimodal_tool_return_agent')


@nested_multimodal_tool_return_agent.tool
def get_nested_multimodal_content(ctx: RunContext) -> dict[str, str | MultiModalContent]:
    """Return multimodal content nested inside a mapping."""
    return {
        'caption': 'see attached',
        'attachment': BinaryImage(data=b'\x89PNG', media_type='image/png'),
        'source': DocumentUrl(url='https://example.com/doc/12345', media_type='application/pdf'),
    }


nested_multimodal_tool_return_temporal_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    nested_multimodal_tool_return_agent, activity_config=BASE_ACTIVITY_CONFIG
)


@workflow.defn
class NestedMultiModalToolReturnWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[ModelMessage]:
        result = await nested_multimodal_tool_return_temporal_agent.run(prompt)
        return result.all_messages()


async def test_nested_multimodal_tool_return_survives_temporal(client: Client):
    """Nested multimodal values in tool returns survive the Temporal activity boundary."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NestedMultiModalToolReturnWorkflow],
        plugins=[AgentPlugin(nested_multimodal_tool_return_temporal_agent)],
    ):
        messages = await client.execute_workflow(
            NestedMultiModalToolReturnWorkflow.run,
            args=['inspect attachment'],
            id='test_nested_multimodal_tool_return',
            task_queue=TASK_QUEUE,
        )

    tool_return = next(
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'get_nested_multimodal_content'
    )
    tool_return_content_obj = tool_return.content
    assert isinstance(tool_return_content_obj, dict)
    tool_return_content = cast(dict[str, object], tool_return_content_obj)
    assert tool_return_content['caption'] == 'see attached'

    attachment = tool_return_content['attachment']
    assert isinstance(attachment, BinaryImage)
    assert attachment.media_type == 'image/png'
    assert attachment.data == b'\x89PNG'

    source = tool_return_content['source']
    assert isinstance(source, DocumentUrl)
    assert source.media_type == 'application/pdf'
    assert source.url == 'https://example.com/doc/12345'


def test_resolve_tool_activity_config_reads_metadata():
    """Tool metadata takes priority while defaults and caller-owned retry policies stay intact."""
    configured_retry_policy = RetryPolicy(maximum_attempts=3, non_retryable_error_types=['CustomError'])
    metadata_config = ActivityConfig(
        start_to_close_timeout=timedelta(seconds=120), retry_policy=configured_retry_policy
    )

    fn_toolset = FunctionToolset[None](id='resolve_meta_toolset')

    async def fn_tool() -> str:
        # Registered with the toolset; the test only resolves metadata.
        return 'ok'  # pragma: no cover

    fn_toolset.add_function(fn_tool, metadata={'temporal': metadata_config})
    tool_def = ToolDefinition(name='fn_tool', metadata={'temporal': metadata_config})
    tool = ToolsetTool[None](
        toolset=fn_toolset,
        tool_def=tool_def,
        max_retries=0,
        args_validator=None,  # pyright: ignore[reportArgumentType]
    )

    # Metadata wins over the per-tool dict.
    resolved = resolve_tool_activity_config(tool, 'fn_tool', {'fn_tool': ActivityConfig(summary='from_dict')})
    assert resolved is not metadata_config
    assert resolved is not False
    assert metadata_config.get('retry_policy') is configured_retry_policy
    assert configured_retry_policy.non_retryable_error_types == ['CustomError']
    retry_policy = resolved.get('retry_policy')
    assert retry_policy is not None
    assert retry_policy.non_retryable_error_types == [
        'CustomError',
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

    inherited_retry_policy = RetryPolicy(maximum_attempts=7)
    resolved_without_override = resolve_tool_activity_config(None, 'fn_tool', {})
    assert resolved_without_override is not False
    assert resolved_without_override == {}
    assert ActivityConfig(retry_policy=inherited_retry_policy) | resolved_without_override == {
        'retry_policy': inherited_retry_policy
    }

    # `False` in metadata also wins.
    tool.tool_def.metadata = {'temporal': False}
    assert resolve_tool_activity_config(tool, 'fn_tool', {}) is False

    # The tool's `durable=False` applies when the `'temporal'` key isn't set, which wins when it is.
    tool.tool_def.metadata = None
    tool.tool_def.durable = False
    assert resolve_tool_activity_config(tool, 'fn_tool', {'fn_tool': ActivityConfig(summary='from_dict')}) is False
    tool.tool_def.metadata = {'temporal': ActivityConfig(summary='from_metadata')}
    assert resolve_tool_activity_config(tool, 'fn_tool', {}) == {'summary': 'from_metadata'}
    tool.tool_def.metadata = None
    tool.tool_def.durable = True
    assert resolve_tool_activity_config(tool, 'fn_tool', {}) == {}
    tool.tool_def.durable = None

    # Invalid metadata (e.g. a string from a misuse like `metadata={'temporal': '5s'}`)
    # raises `UserError` instead of silently passing the wrong shape to Temporal.
    tool.tool_def.metadata = {'temporal': '5s'}
    with pytest.raises(UserError, match=r"Tool 'fn_tool' has invalid 'temporal' metadata"):
        resolve_tool_activity_config(tool, 'fn_tool', {})


def test_resolve_tool_activity_config_restores_round_tripped_types():
    """A config that came back from an activity as JSON is validated into Temporal's own types.

    A `DynamicToolset`'s tools are discovered inside the get-tools activity, so their
    `ToolDefinition.metadata` returns to the workflow as JSON: `timedelta(minutes=5)` as `'PT5M'`,
    a `RetryPolicy` as a dict, an `ActivityCancellationType` as an int. `workflow.execute_activity`
    rejects those, failing the workflow *task*, which Temporal retries forever.
    """
    fn_toolset = FunctionToolset[None](id='round_trip_toolset')
    tool = ToolsetTool[None](
        toolset=fn_toolset,
        tool_def=ToolDefinition(
            name='slow',
            metadata={
                'temporal': {
                    'start_to_close_timeout': 'PT5M',
                    'heartbeat_timeout': 'PT30S',
                    'cancellation_type': 0,
                    'retry_policy': {'initial_interval': 'PT1S', 'maximum_attempts': 2},
                }
            },
        ),
        max_retries=0,
        args_validator=None,  # pyright: ignore[reportArgumentType]
    )

    resolved = resolve_tool_activity_config(tool, 'slow', {})
    assert resolved is not False
    assert resolved.get('start_to_close_timeout') == timedelta(minutes=5)
    assert resolved.get('heartbeat_timeout') == timedelta(seconds=30)
    assert resolved.get('cancellation_type') == ActivityCancellationType.TRY_CANCEL
    retry_policy = resolved.get('retry_policy')
    assert retry_policy is not None
    assert retry_policy.initial_interval == timedelta(seconds=1)
    assert retry_policy.maximum_attempts == 2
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


def test_resolve_tool_activity_config_rejects_unusable_config():
    """What validation can't restore fails the workflow with a `UserError` instead of livelocking it.

    `UserError` is in `workflow_failure_exception_types`, so it terminates the workflow; anything
    else `workflow.execute_activity` chokes on is a workflow-task failure Temporal retries forever.
    """
    fn_toolset = FunctionToolset[None](id='unusable_config_toolset')
    tool = ToolsetTool[None](
        toolset=fn_toolset,
        tool_def=ToolDefinition(name='slow', metadata={'temporal': {'start_to_close_timeout': 'five minutes'}}),
        max_retries=0,
        args_validator=None,  # pyright: ignore[reportArgumentType]
    )
    with pytest.raises(UserError, match=r"Tool 'slow' has an invalid Temporal `ActivityConfig`"):
        resolve_tool_activity_config(tool, 'slow', {})

    # A misspelled key is reported rather than dropped: `execute_activity` would reject it too,
    # but as a workflow-task failure.
    tool.tool_def.metadata = {'temporal': {'start_to_close_timout': timedelta(minutes=5)}}
    with pytest.raises(UserError, match=r'Extra inputs are not permitted'):
        resolve_tool_activity_config(tool, 'slow', {})


@pytest.mark.parametrize(
    'content',
    [
        {'kind': 'tool-return', 'value': 1},
        {'kind': 'tool-return', 'return_value': 'user-data'},
    ],
)
async def test_tool_return_content_with_framework_kind_round_trips(content: dict[str, Any]) -> None:
    """User mappings with framework-like `kind` keys round-trip as ordinary tool content."""

    async def return_content() -> dict[str, Any]:
        return content

    wrapped = await wrap_tool_call_result(return_content())
    assert wrapped.kind == 'tool_content_result'
    payloads = await pydantic_data_converter.encode([wrapped])
    decoded = await pydantic_data_converter.decode(payloads, [CallToolResult])  # pyright: ignore[reportArgumentType]
    assert unwrap_tool_call_result(decoded[0]) == content


async def test_structured_tool_return_round_trips() -> None:
    """Temporal serialization preserves every field of an explicit structured `ToolReturn`."""

    async def return_structured() -> ToolReturn:
        return ToolReturn('result', content='extra', metadata={'source': 'test'})

    wrapped = await wrap_tool_call_result(return_structured())
    assert wrapped.kind == 'tool_return'
    payloads = await pydantic_data_converter.encode([wrapped])
    decoded = await pydantic_data_converter.decode(payloads, [CallToolResult])  # pyright: ignore[reportArgumentType]
    assert unwrap_tool_call_result(decoded[0]) == ToolReturn('result', content='extra', metadata={'source': 'test'})


async def test_ordinary_tool_return_keeps_legacy_wire_shape() -> None:
    """Ordinary return values retain the legacy `tool_return` wire discriminator."""

    async def return_content() -> str:
        return 'result'

    wrapped = await wrap_tool_call_result(return_content())

    assert wrapped.kind == 'tool_return'


async def test_legacy_structured_tool_return_payload_decodes() -> None:
    """Temporal still decodes structured tool returns recorded with the legacy payload shape."""
    payloads = await pydantic_data_converter.encode(
        [{'result': {'return_value': 'legacy', 'kind': 'tool-return'}, 'kind': 'tool_return'}]
    )
    decoded = await pydantic_data_converter.decode(payloads, [CallToolResult])  # pyright: ignore[reportArgumentType]
    assert unwrap_tool_call_result(decoded[0]) == ToolReturn('legacy')


async def _non_user_content_tool() -> ToolReturn:
    return ToolReturn('ok', content=[cast(Any, {'kind': 'image-url', 'url': 'https://example.com/a.png'})])


class _RepairToolReturnContent(AbstractCapability[Any]):
    async def after_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any, result: Any
    ) -> Any:
        assert isinstance(result, ToolReturn)
        tool_return = cast(ToolReturn[Any], result)
        content = cast(list[ImageUrl | dict[str, str]], tool_return.content)
        return replace(
            tool_return, content=[ImageUrl(item['url']) if isinstance(item, dict) else item for item in content]
        )


_non_user_content_agent = Agent(
    TestModel(), name='non_user_content_agent', tools=[_non_user_content_tool], capabilities=[TemporalDurability()]
)
_repaired_content_agent = Agent(
    TestModel(),
    name='repaired_content_agent',
    tools=[_non_user_content_tool],
    capabilities=[_RepairToolReturnContent(), TemporalDurability()],
)


@workflow.defn
class ToolReturnContentWorkflow:
    @workflow.run
    async def run(self, repaired: bool) -> str:
        agent = _repaired_content_agent if repaired else _non_user_content_agent
        try:
            return (await agent.run('go')).output
        except ValueError as error:
            return f'{type(error).__name__}: {error}'


async def test_tool_return_content_in_workflow_matches_plain_run(client: Client) -> None:
    """A workflow sees a tool's `ToolReturn.content` as the tool returned it, as a run outside one does.

    So `content` that isn't `UserContent` is rejected in workflow code after the tool-execution hooks, which
    can still repair it, and the tool's activity completes on its first attempt.
    """
    with pytest.raises(ValueError) as plain:
        await _non_user_content_agent.run('go')
    plain_repaired = (await _repaired_content_agent.run('go')).output

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ToolReturnContentWorkflow],
        plugins=[AgentPlugin(_non_user_content_agent), AgentPlugin(_repaired_content_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        rejected_handle = client.get_workflow_handle(f'tool_return_content_{uuid.uuid4()}')
        rejected = await client.execute_workflow(
            ToolReturnContentWorkflow.run, args=[False], id=rejected_handle.id, task_queue=TASK_QUEUE
        )
        rejected_history = await rejected_handle.fetch_history()
        repaired_handle = client.get_workflow_handle(f'tool_return_content_repaired_{uuid.uuid4()}')
        repaired = await client.execute_workflow(
            ToolReturnContentWorkflow.run, args=[True], id=repaired_handle.id, task_queue=TASK_QUEUE
        )
        repaired_history = await repaired_handle.fetch_history()

    assert rejected == f'ValueError: {plain.value}'
    assert str(plain.value).startswith('`UserPromptPart.content[0]` must be a `UserContent` item, got `dict`.')
    assert repaired == plain_repaired
    for name, history in (('non_user_content_agent', rejected_history), ('repaired_content_agent', repaired_history)):
        scheduled = [
            event.activity_task_scheduled_event_attributes.activity_type.name
            for event in history.events
            if event.HasField('activity_task_scheduled_event_attributes')
        ]
        assert scheduled.count(f'agent__{name}__toolset__<agent>__call_tool') == 1
        assert not [event for event in history.events if event.HasField('activity_task_failed_event_attributes')]


async def _falsy_content_tool() -> ToolReturn:
    return ToolReturn('ok', content=cast(Any, 0))


_falsy_content_agent = Agent(
    TestModel(), name='falsy_content_agent', tools=[_falsy_content_tool], capabilities=[TemporalDurability()]
)


@workflow.defn
class FalsyToolReturnContentWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _falsy_content_agent.run('go')).output


async def test_falsy_tool_return_content_in_workflow_matches_plain_run(client: Client) -> None:
    """Falsy `ToolReturn.content` (`0`) that a plain run drops is also dropped in a workflow, which completes.

    The legacy journal shape never decoded `0`, so before the raw whole-content shape the workflow task failed
    decoding the recorded result and looped instead of finishing.
    """
    plain_output = (await _falsy_content_agent.run('go')).output

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FalsyToolReturnContentWorkflow],
        plugins=[AgentPlugin(_falsy_content_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = client.get_workflow_handle(f'tool_return_falsy_content_{uuid.uuid4()}')
        output = await client.execute_workflow(FalsyToolReturnContentWorkflow.run, id=handle.id, task_queue=TASK_QUEUE)
        history = await handle.fetch_history()

    assert output == plain_output
    scheduled = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert scheduled.count('agent__falsy_content_agent__toolset__<agent>__call_tool') == 1
    assert not [event for event in history.events if event.HasField('activity_task_failed_event_attributes')]


# --- Heartbeat supervision ---
# Unit tests on the internal `heartbeating` helper: a `beat()` crash requires simulating an
# SDK failure that no workflow-level test can trigger, and the exception-precedence contract
# (request error wins; beat crash surfaces after a successful request) is exactly the kind of
# internal invariant a VCR/workflow test would silently miss.


async def test_heartbeating_beats_and_stops(monkeypatch: pytest.MonkeyPatch):
    """Heartbeats fire on the derived cadence while the body runs and stop cleanly after."""
    beats: list[None] = []
    monkeypatch.setattr('temporalio.activity.info', lambda: SimpleNamespace(heartbeat_timeout=timedelta(seconds=0.02)))
    monkeypatch.setattr('temporalio.activity.heartbeat', lambda: beats.append(None))

    async with heartbeating():
        await asyncio.sleep(0.05)

    assert beats  # at least the immediate first beat, then every ~10ms
    count_after_exit = len(beats)
    await asyncio.sleep(0.05)
    assert len(beats) == count_after_exit  # the beater was cancelled on exit


async def test_heartbeating_beat_crash_surfaces_after_body(monkeypatch: pytest.MonkeyPatch):
    """A `beat()` crash fails the activity loudly instead of silently running unheartbeated."""

    def broken_heartbeat() -> None:
        raise RuntimeError('heartbeat exploded')

    monkeypatch.setattr('temporalio.activity.info', lambda: SimpleNamespace(heartbeat_timeout=None))
    monkeypatch.setattr('temporalio.activity.heartbeat', broken_heartbeat)

    with pytest.raises(RuntimeError, match='heartbeat exploded'):
        async with heartbeating():
            await asyncio.sleep(0.01)


async def test_heartbeating_body_error_wins_over_beat_crash(monkeypatch: pytest.MonkeyPatch):
    """An exception from the wrapped request is never replaced by a heartbeat failure."""

    def broken_heartbeat() -> None:
        raise RuntimeError('heartbeat exploded')

    monkeypatch.setattr('temporalio.activity.info', lambda: SimpleNamespace(heartbeat_timeout=None))
    monkeypatch.setattr('temporalio.activity.heartbeat', broken_heartbeat)

    with pytest.raises(ValueError, match='request failed'):
        async with heartbeating():
            await asyncio.sleep(0.01)
            raise ValueError('request failed')


# --- Every registered activity heartbeats ---


async def heartbeat_probe_tool() -> str:
    """A tool that yields to the event loop, giving the heartbeat task a chance to run."""
    await asyncio.sleep(0.01)
    return 'probe tool ran'


async def heartbeat_probe_agent_tool() -> str:
    """The same, for the agent's own implicit toolset, which registers its own activity."""
    await asyncio.sleep(0.01)
    return 'probe agent tool ran'


async def _heartbeat_probe_args_validator(ctx: RunContext[None]) -> None:
    await asyncio.sleep(0.01)


_heartbeat_function_toolset = FunctionToolset[None](
    tools=[Tool(heartbeat_probe_tool, args_validator=_heartbeat_probe_args_validator)], id='hb_tools'
)

_heartbeat_mcp_toolset = MCPToolset(
    StdioTransport(command='python', args=['-m', 'tests.mcp_server']),
    id='hb_mcp',
    init_timeout=20,
    # Without this, the test's own `get_tools()` warms the cache and the `get_tools` activity
    # returns without ever awaiting the server, leaving no window for a heartbeat to be observed.
    cache_tools=False,
)


async def _heartbeat_dynamic_toolset(ctx: RunContext[None]) -> AbstractToolset[None]:
    await asyncio.sleep(0.01)
    return FunctionToolset[None](
        tools=[Tool(heartbeat_probe_tool, args_validator=_heartbeat_probe_args_validator)], id='hb_dynamic_inner'
    )


async def _heartbeat_event_stream_handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        await asyncio.sleep(0.01)


async def _heartbeat_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    await asyncio.sleep(0.01)
    return ModelResponse(parts=[TextPart('probe model response')])


async def _heartbeat_stream_model_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    await asyncio.sleep(0.01)
    yield 'probe model response'


class _HeartbeatProbeModel(FunctionModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        await asyncio.sleep(0.01)

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        await asyncio.sleep(0.01)
        return ModelResponse(parts=[TextPart('compacted')])

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        await asyncio.sleep(0.01)
        return RequestUsage(input_tokens=1)


_heartbeat_agent = Agent(
    _HeartbeatProbeModel(_heartbeat_model_fn, stream_function=_heartbeat_stream_model_fn),
    name='heartbeat_probe_agent',
    deps_type=type(None),
    tools=[Tool(heartbeat_probe_agent_tool, args_validator=_heartbeat_probe_args_validator)],
    toolsets=[
        _heartbeat_function_toolset,
        _heartbeat_mcp_toolset,
        DynamicToolset(_heartbeat_dynamic_toolset, id='hb_dynamic'),
    ],
    capabilities=[TemporalDurability(event_stream_handler=_heartbeat_event_stream_handler)],
)


async def _heartbeats_during_activity(activity_fn: Callable[..., Any], args: Sequence[Any]) -> list[tuple[Any, ...]]:
    """Run an activity body inside an activity context, recording the heartbeats it emits."""
    beats: list[tuple[Any, ...]] = []
    env = ActivityEnvironment()
    env.info = replace(env.info, heartbeat_timeout=timedelta(seconds=0.02))
    env.on_heartbeat = lambda *details: beats.append(details)
    await env.run(activity_fn, *args)
    return beats


@pytest.mark.subprocess(reason='connects to `tests.mcp_server` over stdio')
async def test_every_registered_activity_heartbeats(allow_model_requests: None):
    """Every activity Pydantic AI registers beats while it runs, not just the model ones (#6914).

    Heartbeats have no observable effect unless a `heartbeat_timeout` is configured and the
    activity outlives it, so a workflow-level test can only cover one activity kind at a time,
    and only slowly (see the test below for the user-visible consequence). Running each
    registered body in an `ActivityEnvironment` pins the property for all of them at once, and
    the exhaustiveness assertion means a newly registered activity has to be listed here — and
    so wrapped in `heartbeating()` — deliberately.
    """
    durability = TemporalDurability.from_agent(_heartbeat_agent)
    assert durability is not None

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_id='hb-run')
    serialized_run_context = TemporalRunContext.serialize_run_context(ctx)
    request_params = _RequestParams(
        messages=[ModelRequest(parts=[UserPromptPart('hello')])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        serialized_run_context=serialized_run_context,
    )
    get_tools_params = GetToolsParams(serialized_run_context=serialized_run_context)

    async with _heartbeat_mcp_toolset:
        agent_toolset = durability._toolsets_by_id['<agent>']  # pyright: ignore[reportPrivateUsage]
        agent_tool_def = (await agent_toolset.get_tools(ctx))['heartbeat_probe_agent_tool'].tool_def
        function_tool_def = (await _heartbeat_function_toolset.get_tools(ctx))['heartbeat_probe_tool'].tool_def
        mcp_tool_def = (await _heartbeat_mcp_toolset.get_tools(ctx))['get_none'].tool_def

        prefix = 'agent__heartbeat_probe_agent'
        args_by_activity_name: dict[str, list[Any]] = {
            f'{prefix}__toolset__<agent>__call_tool': [
                CallToolParams(
                    name='heartbeat_probe_agent_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=agent_tool_def,
                ),
                None,
            ],
            f'{prefix}__toolset__<agent>__validate_args': [
                CallToolParams(
                    name='heartbeat_probe_agent_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=agent_tool_def,
                ),
                None,
            ],
            f'{prefix}__model_request': [request_params, None],
            f'{prefix}__model_request_stream': [request_params, None],
            f'{prefix}__model_compact_messages': [
                _CompactMessagesParams(
                    messages=request_params.messages,
                    model_settings=None,
                    model_request_parameters=request_params.model_request_parameters,
                    streaming=False,
                    instructions='Keep decisions',
                    serialized_run_context=serialized_run_context,
                ),
                None,
            ],
            f'{prefix}__model_count_tokens': [request_params, None],
            f'{prefix}__model_cancel_suspended_response': [
                _CancelParams(
                    response=ModelResponse(parts=[TextPart('suspended')]),
                    serialized_run_context=serialized_run_context,
                ),
                None,
            ],
            f'{prefix}__event_stream_handler': [
                _EventStreamHandlerParams(
                    event=PartStartEvent(index=0, part=TextPart('probe')),
                    serialized_run_context=serialized_run_context,
                ),
                None,
            ],
            f'{prefix}__toolset__hb_tools__call_tool': [
                CallToolParams(
                    name='heartbeat_probe_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=function_tool_def,
                ),
                None,
            ],
            f'{prefix}__toolset__hb_tools__validate_args': [
                CallToolParams(
                    name='heartbeat_probe_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=function_tool_def,
                ),
                None,
            ],
            f'{prefix}__mcp_server__hb_mcp__get_tools': [get_tools_params, None],
            f'{prefix}__mcp_server__hb_mcp__get_instructions': [get_tools_params, None],
            f'{prefix}__mcp_server__hb_mcp__call_tool': [
                CallToolParams(
                    name='get_none',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=mcp_tool_def,
                ),
                None,
            ],
            f'{prefix}__dynamic_toolset__hb_dynamic__get_tools': [get_tools_params, None],
            f'{prefix}__dynamic_toolset__hb_dynamic__call_tool': [
                DynamicCallToolParams(
                    name='heartbeat_probe_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=function_tool_def,
                ),
                None,
            ],
            f'{prefix}__dynamic_toolset__hb_dynamic__validate_args': [
                DynamicCallToolParams(
                    name='heartbeat_probe_tool',
                    tool_args={},
                    serialized_run_context=serialized_run_context,
                    tool_def=function_tool_def,
                ),
                None,
            ],
        }

        activities_by_name: dict[str, Callable[..., Any]] = {}
        for activity_fn in durability.temporal_activities:
            activity_name = ActivityDefinition.must_from_callable(activity_fn).name  # pyright: ignore[reportUnknownMemberType]
            assert activity_name is not None
            activities_by_name[activity_name] = activity_fn
        # Temporal runs it as a local activity, which doesn't heartbeat.
        del activities_by_name[f'{prefix}__external_event_ask']
        assert activities_by_name.keys() == args_by_activity_name.keys()

        for name, activity_fn in activities_by_name.items():
            beats = await _heartbeats_during_activity(activity_fn, args_by_activity_name[name])
            assert beats, f'activity {name!r} ran without heartbeating'


def test_tool_activities_get_no_default_heartbeat_timeout():
    """Only model activities get a default `heartbeat_timeout`; tool activities deliberately don't.

    A `heartbeat_timeout` fails the attempt as soon as the beats stop, and a CPU-bound tool can
    occupy the event loop and starve the heartbeat task — so defaulting one would kill tools that
    run indefinitely today. Users who want one set it themselves.
    """
    agent = Agent(
        TestModel(),
        name='heartbeat_default_agent',
        deps_type=type(None),
        toolsets=[FunctionToolset[None](tools=[heartbeat_probe_tool], id='hb_default_tools')],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    assert bound._model_activity_config.get('heartbeat_timeout') == timedelta(seconds=30)  # pyright: ignore[reportPrivateUsage]
    assert 'heartbeat_timeout' not in bound.activity_config

    toolset_wrapper = bound._toolsets_by_id['hb_default_tools']  # pyright: ignore[reportPrivateUsage]
    assert isinstance(toolset_wrapper, TemporalFunctionToolset)
    assert toolset_wrapper.durable_config is not None
    assert 'heartbeat_timeout' not in toolset_wrapper.durable_config


async def slow_heartbeat_tool() -> str:
    """Outlive the `heartbeat_timeout` the agent below configures for all of its activities."""
    await asyncio.sleep(2)
    return 'slow tool finished'


def _slow_tool_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(str(part.content))])
    return ModelResponse(parts=[ToolCallPart('slow_heartbeat_tool', {})])


_slow_tool_agent = Agent(
    FunctionModel(_slow_tool_model_fn),
    name='slow_tool_agent',
    deps_type=type(None),
    toolsets=[FunctionToolset[None](tools=[slow_heartbeat_tool], id='slow_tools')],
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30),
                heartbeat_timeout=timedelta(seconds=1),
                retry_policy=RetryPolicy(maximum_attempts=1),
            )
        )
    ],
)


@workflow.defn
class SlowToolHeartbeatWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _slow_tool_agent.run('call the slow tool')).output


async def test_tool_outliving_configured_heartbeat_timeout_survives(client: Client):
    """A tool that runs longer than the `heartbeat_timeout` its user set completes (#6914).

    Setting a `heartbeat_timeout` — on the base config here, but `toolset_activity_config` and
    per-tool metadata reach the same activity — used to arm a kill switch: the tool activity
    never beat, so the server failed the attempt the moment the timeout elapsed.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SlowToolHeartbeatWorkflow],
        plugins=[AgentPlugin(_slow_tool_agent)],
    ):
        output = await client.execute_workflow(
            SlowToolHeartbeatWorkflow.run,
            id=f'{SlowToolHeartbeatWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert output == snapshot('slow tool finished')


# --- Retry counts under name-changing wrappers, see https://github.com/pydantic/pydantic-ai/issues/9741 ---
# `ctx.retries` is keyed by the name the model calls a tool by. A static toolset's `prepare` runs in
# the workflow, a dynamic toolset's in its discovery, validation and call activities: all of them
# have to read the count of the name the wrappers give the tool.


_wrapped_retries_agents: dict[str, Agent[None, str]] = {
    name: Agent(
        FunctionModel(call_while_listed),
        name=name,
        deps_type=type(None),
        toolsets=toolsets,
        capabilities=[*capabilities, TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )
    for name, toolsets, capabilities in [
        ('prefixed_retries', [failing_toolset('prefixed').prefixed('demo')], []),
        ('nested_prefixes_retries', [failing_toolset('nested').prefixed('a').prefixed('b')], []),
        ('renamed_retries', [failing_toolset('renamed').renamed({'x': 'fail'})], []),
        ('prefix_tools_retries', [], [PrefixTools(wrapped=Toolset(failing_toolset('capability')), prefix='cap')]),
        (
            'dynamic_renamed_retries',
            [DynamicToolset[None](lambda ctx: failing_toolset('inner'), id='dynamic_renamed').renamed({'x': 'fail'})],
            [],
        ),
        (
            'factory_gate_retries',
            # Gates on the name the model calls the tool by, which is what the factory always saw.
            [
                DynamicToolset[None](
                    lambda ctx: None if ctx.retries.get('demo_fail') else failing_toolset('gated_inner'), id='gated'
                ).prefixed('demo')
            ],
            [],
        ),
    ]
}


@workflow.defn
class WrappedToolRetriesWorkflow:
    @workflow.run
    async def run(self, names: list[str]) -> list[str]:
        return [(await _wrapped_retries_agents[name].run('Try the tool.')).output for name in names]


@pytest.mark.parametrize(
    'names',
    [
        pytest.param(
            ['prefixed_retries', 'nested_prefixes_retries', 'renamed_retries', 'prefix_tools_retries'], id='static'
        ),
        pytest.param(['dynamic_renamed_retries', 'factory_gate_retries'], id='dynamic'),
    ],
)
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_prepare_sees_retry_under_wrapper_in_workflow(client: Client, names: list[str]):
    """A `prepare` that hides its tool after a failure sees the failure under each wrapper, as outside a workflow.

    The factory gate reads `ctx.retries` by the name the model calls the tool by instead, which has
    to keep working in its discovery and call activities alike.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WrappedToolRetriesWorkflow],
        plugins=[AgentPlugin(_wrapped_retries_agents[name]) for name in names],
    ):
        outputs = await client.execute_workflow(
            WrappedToolRetriesWorkflow.run,
            args=[names],
            id=f'{WrappedToolRetriesWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert outputs == ['No tools left.'] * len(names)


_dynamic_unit_retries: list[tuple[str, int]] = []


def _traced_failing_toolset(ctx: RunContext[None]) -> FunctionToolset[None]:
    toolset = FunctionToolset[None](id='traced_inner')

    @toolset.instructions
    def failures(ctx: RunContext[None]) -> str:
        return f'demo_fail failed {ctx.retries.get("demo_fail", 0)} times'

    async def hide_after_two_failures(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition | None:
        _dynamic_unit_retries.append((activity.info().activity_type.rsplit('__', 1)[-1], ctx.retry))
        return None if ctx.retry >= 2 else tool_def

    def accept(ctx: RunContext[None]) -> None:
        pass

    @toolset.tool(prepare=hide_after_two_failures, args_validator=accept, retries=3)
    async def fail(ctx: RunContext[None]) -> str:
        raise ModelRetry('Choose another approach.')

    return toolset


def _report_instructions_once_unlisted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if info.function_tools:
        return ModelResponse(parts=[ToolCallPart(info.function_tools[0].name, {})])
    requests = [message for message in messages if isinstance(message, ModelRequest)]
    return ModelResponse(parts=[TextPart(' | '.join(str(request.instructions) for request in requests))])


_traced_dynamic_retries_agent = Agent(
    FunctionModel(_report_instructions_once_unlisted),
    name='traced_dynamic_retries',
    deps_type=type(None),
    toolsets=[DynamicToolset[None](_traced_failing_toolset, id='traced').prefixed('demo')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class TracedDynamicRetriesWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _traced_dynamic_retries_agent.run('Try the tool.')).output


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_wrapped_dynamic_toolset_activities_agree_on_retry(client: Client):
    """Discovery, argument validation and the call each list the toolset again, and all read the same count.

    The toolset's instructions read `ctx.retries` by the name the model calls the tool by, and keep
    reporting each failure.
    """
    _dynamic_unit_retries.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TracedDynamicRetriesWorkflow],
        plugins=[AgentPlugin(_traced_dynamic_retries_agent)],
    ):
        output = await client.execute_workflow(
            TracedDynamicRetriesWorkflow.run,
            id=f'{TracedDynamicRetriesWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert (output, _dynamic_unit_retries) == snapshot(
        (
            'demo_fail failed 0 times | demo_fail failed 1 times | demo_fail failed 2 times',
            [
                ('get_tools', 0),
                ('validate_args', 0),
                ('call_tool', 0),
                ('get_tools', 1),
                ('validate_args', 1),
                ('call_tool', 1),
                ('get_tools', 2),
            ],
        )
    )


_snapshot_reads: list[tuple[str, str, list[str], int]] = []


def _record_snapshot_read(site: str, ctx: RunContext[None]) -> None:
    _snapshot_reads.append(
        (
            activity.info().activity_type.rsplit('__', 1)[-1],
            site,
            sorted(ctx.available_tool_names),
            len(ctx.active_capability_ids),
        )
    )


_snapshot_reading_agent = Agent(
    FunctionModel(call_probe_once),
    name='prefixed_dynamic_snapshots',
    deps_type=type(None),
    toolsets=[DynamicToolset[None](snapshot_probe_toolset(_record_snapshot_read), id='snapshots').prefixed('demo')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class PrefixedDynamicSnapshotsWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _snapshot_reading_agent.run('Probe.')).output


async def test_prefixed_dynamic_toolset_activities_keep_context_snapshots(client: Client):
    """Under `.prefixed()`, a dynamic toolset's activities still answer from the snapshots serialized at dispatch.

    `available_tool_names` and `active_capability_ids` are not `RunContext` fields, so every context copy made
    inside an activity has to keep them: the ones that carry or strip the tool name path, the one a tool's
    `prepare` gets, and the ones the inner prefix and rename make before the tool runs.
    """
    _snapshot_reads.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PrefixedDynamicSnapshotsWorkflow],
        plugins=[AgentPlugin(_snapshot_reading_agent)],
    ):
        output = await client.execute_workflow(
            PrefixedDynamicSnapshotsWorkflow.run,
            id=f'{PrefixedDynamicSnapshotsWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert (output, _snapshot_reads) == snapshot(
        (
            'Done.',
            [
                ('get_tools', 'factory', [], 3),
                ('get_tools', 'prepare', [], 3),
                ('get_tools', 'instructions', [], 3),
                ('validate_args', 'factory', ['demo_probe'], 3),
                ('validate_args', 'prepare', ['demo_probe'], 3),
                ('validate_args', 'validator', ['demo_probe'], 3),
                ('call_tool', 'factory', ['demo_probe'], 3),
                ('call_tool', 'prepare', ['demo_probe'], 3),
                ('call_tool', 'body', ['demo_probe'], 3),
                ('get_tools', 'factory', ['demo_probe'], 3),
                ('get_tools', 'prepare', ['demo_probe'], 3),
                ('get_tools', 'instructions', ['demo_probe'], 3),
            ],
        )
    )


# --- `FunctionToolset` defaults on `Tool` instances, across the upgrade that applied them ---


def _call_both_tools_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('first', {}, tool_call_id='1'), ToolCallPart('second', {}, tool_call_id='2')]
    )


def first() -> str:
    return 'first'


def second() -> str:
    return 'second'


def _tool_instances_agent(name: str, toolset: FunctionToolset[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(_call_both_tools_once),
        name=name,
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    )


async def _force_sequential(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition:
    return replace(tool_def, sequential=True)


_shared_first = Tool(first)
# Turns on `sequential` for `_shared_first`, which the `shared_sequential` agent holds through a toolset without it.
_sequential_toolset = FunctionToolset([_shared_first], sequential=True)

_tool_instances_agents = {
    'sequential': _tool_instances_agent(
        'sequential_tool_instances', FunctionToolset([Tool(first), Tool(second)], id='tools', sequential=True)
    ),
    'defer_loading': _tool_instances_agent(
        'deferred_tool_instances', FunctionToolset([Tool(first), Tool(second)], id='tools', defer_loading=True)
    ),
    'shared_sequential': _tool_instances_agent(
        'shared_sequential_tool_instance', FunctionToolset([_shared_first, Tool(second)], id='tools')
    ),
    'prepare_sequential': _tool_instances_agent(
        'prepare_sequential_tool_instances',
        FunctionToolset(
            [Tool(first, prepare=_force_sequential), Tool(second, prepare=_force_sequential)],
            id='tools',
            sequential=True,
        ),
    ),
}


@workflow.defn
class ToolInstancesWorkflow:
    @workflow.run
    async def run(self, flag: str) -> str:
        return (await _tool_instances_agents[flag].run('Call both tools.')).output


def _tool_activity_events(history: WorkflowHistory) -> list[str]:
    """When each `call_tool` activity was scheduled and completed, in history order."""
    scheduled: set[int] = set()
    events: list[str] = []
    for event in history.events:
        if event.HasField('activity_task_scheduled_event_attributes'):
            if event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__call_tool'):
                scheduled.add(event.event_id)
                events.append('scheduled')
        elif event.HasField('activity_task_completed_event_attributes'):
            if event.activity_task_completed_event_attributes.scheduled_event_id in scheduled:
                events.append('completed')
    return events


_at_once = ['scheduled', 'scheduled', 'completed', 'completed']
_one_at_a_time = ['scheduled', 'completed', 'scheduled', 'completed']


@pytest.mark.parametrize(
    ('flag', 'unpatched_events', 'patched_events'),
    [
        ('sequential', _at_once, _one_at_a_time),
        ('defer_loading', _at_once, []),
        ('shared_sequential', _at_once, _one_at_a_time),
        ('prepare_sequential', _one_at_a_time, _one_at_a_time),
    ],
)
async def test_function_toolset_defaults_on_tool_instances_replay(
    client: Client, monkeypatch: pytest.MonkeyPatch, flag: str, unpatched_events: list[str], patched_events: list[str]
):
    """A history recorded before `FunctionToolset` applied `sequential` or `defer_loading` to `Tool` instances replays.

    Without the patch marker, the workflow lists the tools the way it did before: both calls are dispatched at once
    and neither tool is deferred, including a `Tool` that another toolset made sequential, while a tool whose own
    `prepare` makes it sequential stays sequential. A new run gets the toolset's value. Unsandboxed, so
    `workflow.patched` can be faked for the original run.
    """
    agent = _tool_instances_agents[flag]

    async def run_workflow() -> WorkflowHistory:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[ToolInstancesWorkflow],
            plugins=[AgentPlugin(agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                ToolInstancesWorkflow.run,
                args=[flag],
                id=f'tool-instances-{flag}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )
            await handle.result()
        return await handle.fetch_history()

    def unpatched(patch_id: str) -> bool:
        return False

    monkeypatch.setattr(workflow, 'patched', unpatched)
    unpatched_history = await run_workflow()
    monkeypatch.undo()
    patched_history = await run_workflow()

    assert _tool_activity_events(unpatched_history) == unpatched_events
    assert _tool_activity_events(patched_history) == patched_events

    replayer = Replayer(
        workflows=[ToolInstancesWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    )
    for history in (unpatched_history, patched_history):
        assert (await replayer.replay_workflow(history)).replay_failure is None


# The run IDs each activity site saw as the current run context, by site.
ambient_sites: dict[str, list[str]] = {}


def _record_ambient(site: str) -> None:
    ctx = get_current_run_context()
    ambient_sites.setdefault(site, []).append(
        ctx.run_id if ctx is not None and ctx.run_id is not None else '<no current run context>'
    )


def _ambient_context_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _record_ambient('model request')
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[
            ToolCallPart('ambient_run_id', {}, tool_call_id='ambient-1'),
            ToolCallPart('ambient_run_id_dynamic', {}, tool_call_id='ambient-2'),
        ]
    )


async def ambient_run_id() -> str:
    """Read the run context the way code without a `RunContext` argument (a workspace backend) does."""
    ctx = get_current_run_context()
    return ctx.run_id if ctx is not None and ctx.run_id is not None else '<no current run context>'


def _record_ambient_validation(ctx: RunContext[None]) -> None:
    _record_ambient('dynamic tool validation')


def ambient_dynamic_toolset(ctx: RunContext[None]) -> AbstractToolset[None]:
    _record_ambient('dynamic toolset')
    toolset = FunctionToolset[None](id='ambient_dynamic_tools')
    toolset.tool_plain(name='ambient_run_id_dynamic', args_validator=_record_ambient_validation)(ambient_run_id)
    return toolset


ambient_context_agent = Agent(
    FunctionModel(_ambient_context_model),
    deps_type=type(None),
    name='ambient_run_context',
    # A dynamic toolset has to be registered at construction to run under Temporal.
    toolsets=[DynamicToolset(ambient_dynamic_toolset, id='ambient_dynamic')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
ambient_context_agent.tool_plain(ambient_run_id)


@workflow.defn
class AmbientRunContextWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        result = await ambient_context_agent.run(prompt)
        return [str(result.run_id)] + [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]


async def test_a_tool_running_in_an_activity_sees_the_current_run_context(client: Client):
    """Model and tool activities, a dynamic toolset's included, install the rebuilt run context as the ambient one.

    So code without a `RunContext` argument finds the run it belongs to, not just some run.
    """
    ambient_sites.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AmbientRunContextWorkflow],
        plugins=[AgentPlugin(ambient_context_agent)],
    ):
        returned = await client.execute_workflow(
            AmbientRunContextWorkflow.run,
            args=['hi'],
            id=f'ambient-run-context-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    run_id, *tool_returns = returned
    assert tool_returns == [run_id, run_id]
    assert set(ambient_sites['model request']) == {run_id}
    assert set(ambient_sites['dynamic toolset']) == {run_id}
    assert set(ambient_sites['dynamic tool validation']) == {run_id}


ambient_mcp_server = FastMCP('ambient', instructions='Ambient instructions.')


@ambient_mcp_server.tool
def ambient_mcp_tool() -> str:
    return 'mcp'


class AmbientRecordingMCPToolset(MCPToolset[None]):
    """Records the current run context in each method a `TemporalMCPToolset` activity calls."""

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        _record_ambient('mcp get_tools')
        return await super().get_tools(ctx)

    async def get_instructions(self, ctx: RunContext[None]) -> InstructionPart | None:
        _record_ambient('mcp get_instructions')
        return await super().get_instructions(ctx)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        _record_ambient('mcp call_tool')
        return await super().call_tool(name, tool_args, ctx, tool)


class AmbientRecordingTestModel(TestModel):
    """Records the current run context in the model activity that sends its request, streamed or not."""

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        _record_ambient('model request (legacy)')
        return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        _record_ambient('model request_stream')
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
            yield stream


async def _ambient_event_stream_handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    _record_ambient('event_stream_handler')
    async for _ in stream:
        pass


ambient_legacy_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        AmbientRecordingTestModel(call_tools=['ambient_run_id', 'ambient_run_id_dynamic', 'ambient_mcp_tool']),
        deps_type=type(None),
        name='ambient_run_context_legacy',
        tools=[ambient_run_id],
        toolsets=[
            AmbientRecordingMCPToolset(ambient_mcp_server, id='ambient_mcp', include_instructions=True),
            # A dynamic toolset has to be registered at construction to run under Temporal.
            DynamicToolset(ambient_dynamic_toolset, id='ambient_dynamic_legacy'),
        ],
    ),
    activity_config=BASE_ACTIVITY_CONFIG,
    event_stream_handler=_ambient_event_stream_handler,
)


@workflow.defn
class AmbientRunContextLegacyWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        result = await ambient_legacy_agent.run(prompt)
        return [str(result.run_id)] + [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name in ('ambient_run_id', 'ambient_run_id_dynamic')
        ]


async def test_every_activity_of_a_temporal_agent_sees_the_current_run_context(client: Client):
    """The deprecated `TemporalAgent`'s tool, dynamic toolset, MCP and event stream handler activities install the run
    context too."""
    ambient_sites.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AmbientRunContextLegacyWorkflow],
        plugins=[AgentPlugin(ambient_legacy_agent)],
    ):
        run_id, *tool_returns = await client.execute_workflow(
            AmbientRunContextLegacyWorkflow.run,
            args=['hi'],
            id=f'ambient-run-context-legacy-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert tool_returns == [run_id, run_id]
    assert {site: set(run_ids) for site, run_ids in ambient_sites.items()} == {
        'dynamic toolset': {run_id},
        'dynamic tool validation': {run_id},
        'mcp get_tools': {run_id},
        'mcp get_instructions': {run_id},
        'mcp call_tool': {run_id},
        'event_stream_handler': {run_id},
        'model request_stream': {run_id},
    }


# Without an event stream handler, the deprecated `TemporalAgent` sends its requests through the non-streaming activity.
ambient_legacy_unstreamed_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(AmbientRecordingTestModel(), deps_type=type(None), name='ambient_run_context_legacy_unstreamed'),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class AmbientRunContextLegacyUnstreamedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return str((await ambient_legacy_unstreamed_agent.run(prompt)).run_id)


async def test_a_temporal_agents_model_request_activity_sees_the_current_run_context(client: Client):
    ambient_sites.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AmbientRunContextLegacyUnstreamedWorkflow],
        plugins=[AgentPlugin(ambient_legacy_unstreamed_agent)],
    ):
        run_id = await client.execute_workflow(
            AmbientRunContextLegacyUnstreamedWorkflow.run,
            args=['hi'],
            id=f'ambient-run-context-legacy-unstreamed-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )

    assert set(ambient_sites['model request (legacy)']) == {run_id}


# --- Leaf toolsets a capability's `get_wrapper_toolset` adds run in activities (#14508) ---


def _where_wrapper_tool_ran() -> str:
    return 'activity' if activity.in_activity() else 'workflow'


def _call_wrapper_and_agent_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(' '.join(f'{part.tool_name}={part.content}' for part in returns))])
    return ModelResponse(
        parts=[
            ToolCallPart('wrapper_tool', {}, tool_call_id='call-wrapper'),
            ToolCallPart('agent_tool', {}, tool_call_id='call-agent'),
        ]
    )


class _AddsWrapperTool(AbstractCapability[None]):
    """Adds a tool next to the agent's in `get_wrapper_toolset`, in a toolset it builds anew each call."""

    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None]:
        added = FunctionToolset([Tool(_where_wrapper_tool_ran, name='wrapper_tool')], id='wrapper-tool')
        return CombinedToolset([toolset, added])


wrapper_tool_agent = Agent(
    FunctionModel(_call_wrapper_and_agent_tools),
    name='wrapper_tool_agent',
    deps_type=type(None),
    toolsets=[FunctionToolset([Tool(_where_wrapper_tool_ran, name='agent_tool')], id='agent-tools')],
    capabilities=[_AddsWrapperTool(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class WrapperToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await wrapper_tool_agent.run('go')).output


def _scheduled_tool_activities(history: WorkflowHistory) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and 'call_tool' in event.activity_task_scheduled_event_attributes.activity_type.name
    ]


async def test_wrapper_toolset_leaf_runs_in_an_activity(client: Client, monkeypatch: pytest.MonkeyPatch):
    """A tool a capability's wrapper adds runs in an activity of its own, behind a patch marker.

    A history recorded before, with the tool run in the workflow, replays with it run there again: replaying it with the
    activity scheduled instead fails, so the patch marker is what keeps in-flight workflows replaying.
    """

    async def run_workflow() -> tuple[str, WorkflowHistory]:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[WrapperToolWorkflow],
            plugins=[AgentPlugin(wrapper_tool_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                WrapperToolWorkflow.run, id=f'wrapper-tool-{uuid.uuid4()}', task_queue=TASK_QUEUE
            )
            output = await handle.result()
        return output, await handle.fetch_history()

    output, history = await run_workflow()
    assert output == snapshot('wrapper_tool=activity agent_tool=activity')
    assert _scheduled_tool_activities(history) == snapshot(
        [
            'agent__wrapper_tool_agent__toolset__wrapper-tool__call_tool',
            'agent__wrapper_tool_agent__toolset__agent-tools__call_tool',
        ]
    )

    def unpatched(patch_id: str) -> bool:
        return False

    with monkeypatch.context() as earlier:
        earlier.setattr(workflow, 'patched', unpatched)
        earlier_output, earlier_history = await run_workflow()
    assert earlier_output == snapshot('wrapper_tool=workflow agent_tool=activity')
    assert _scheduled_tool_activities(earlier_history) == snapshot(
        ['agent__wrapper_tool_agent__toolset__agent-tools__call_tool']
    )

    replayer = Replayer(
        workflows=[WrapperToolWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    )
    for recorded in (history, earlier_history):
        assert (await replayer.replay_workflow(recorded)).replay_failure is None

    def always_records(self: TemporalDurability[None]) -> bool:
        return True

    monkeypatch.setattr(TemporalDurability, '_record_wrapper_toolset_leaves_in_run', always_records)
    replay = await replayer.replay_workflow(earlier_history, raise_on_replay_failure=False)
    assert isinstance(replay.replay_failure, NondeterminismError)


class _AddsPerRunClosureTool(AbstractCapability[None]):
    """Adds a tool built as a new closure each call, like one bound to the run's tenant."""

    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None]:
        def wrapper_tool() -> str:
            return 'closure'  # pragma: no cover

        return CombinedToolset([toolset, FunctionToolset([wrapper_tool], id='wrapper-tool')])


rebuilt_wrapper_tool_agent = Agent(
    FunctionModel(_call_wrapper_and_agent_tools),
    name='rebuilt_wrapper_tool_agent',
    deps_type=type(None),
    toolsets=[FunctionToolset([Tool(_where_wrapper_tool_ran, name='agent_tool')], id='agent-tools')],
    capabilities=[_AddsPerRunClosureTool(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class RebuiltWrapperToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await rebuilt_wrapper_tool_agent.run('go')).output


async def test_wrapper_toolset_leaf_rebuilt_per_run_fails_the_workflow(client: Client):
    """A leaf rebuilt per run isn't swapped for the registered one, whose tools the activity would run instead."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RebuiltWrapperToolWorkflow],
        plugins=[AgentPlugin(rebuilt_wrapper_tool_agent)],
    ):
        with workflow_raises(
            UserError,
            "A toolset a capability's `get_wrapper_toolset` added under the `id` 'wrapper-tool' isn't the one it "
            "added when the agent was constructed. The `id` identifies which registered toolset's activity a tool "
            'call is dispatched to inside the workflow, so this run would have called the construction-time '
            "toolset's tools instead. Under durable execution, a toolset a wrapper adds under an `id` must not change "
            'per run: rebuild a `FunctionToolset` with the same functions (or methods of the same object) and the '
            'same settings each time, or return a toolset the capability holds. Or give it no `id`.',
        ):
            await client.execute_workflow(
                RebuiltWrapperToolWorkflow.run,
                id=f'rebuilt-wrapper-tool-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )
