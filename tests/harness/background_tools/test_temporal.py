"""Temporal integration tests for `BackgroundTools`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import anyio
import anyio.lowlevel
import pytest

try:
    from temporalio import activity, workflow
    from temporalio.client import Client, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.exceptions import ApplicationError
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent, DeferredToolRequests, RunContext, Tool, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import DynamicToolset
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._temporal import ignore_source_reads_left_open
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-background-tools'),
    ignore_source_reads_left_open,
]

TEMPORAL_PORT = 7253
TASK_QUEUE = 'pydantic-ai-harness-background-tools'
_tool_calls = 0


def _result_seen(
    messages: list[ModelRequest | ModelResponse], tool_name: str = 'research', tool_call_id: str = 'research-call'
) -> bool:
    # The model sees the result framed in its `<pyai:data kind="background_tools.tool_result">` tag naming the call.
    return any(
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and any(
            isinstance(item, TextContent)
            and item.content
            == f'<pyai:data kind="background_tools.tool_result" tool_name="{tool_name}" tool_call_id="{tool_call_id}">'
            for item in part.content
        )
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def _model(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
    if _result_seen(messages):
        return ModelResponse(parts=[TextPart(content='done')])

    if any(
        isinstance(part, ToolReturnPart) and 'running in background' in str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    ):
        return ModelResponse(parts=[TextPart(content='waiting')])
    return ModelResponse(parts=[ToolCallPart(tool_name='research', args={}, tool_call_id='research-call')])


async def research() -> str:
    global _tool_calls
    _tool_calls += 1
    await asyncio.sleep(0.05)
    return 'durable result'


_agent = Agent(
    FunctionModel(_model),
    name='background_tools_temporal_agent',
    toolsets=[FunctionToolset(tools=[research], id='background-tools', metadata={'background': True})],
    capabilities=[
        BackgroundTools(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


def _pausing_model(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart(tool_name='research', args={}, tool_call_id='research-call'),
            ToolCallPart(tool_name='gated', args={}, tool_call_id='gated-call'),
        ]
    )


def gated() -> str:
    # Never approved in this test.
    return 'approved'  # pragma: no cover


_pausing_agent = Agent(
    FunctionModel(_pausing_model),
    name='background_tools_temporal_pausing_agent',
    output_type=[str, DeferredToolRequests],
    toolsets=[
        FunctionToolset(tools=[research], id='background-tools', metadata={'background': True}),
        FunctionToolset(tools=[Tool(gated, requires_approval=True)], id='gated-tools'),
    ],
    capabilities=[
        BackgroundTools(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class BackgroundToolsPauseWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        result = await _pausing_agent.run(prompt)
        assert isinstance(result.output, DeferredToolRequests)
        recorded = result.all_messages()[-1]
        assert isinstance(recorded, ModelRequest)
        return [str(part.content) for part in recorded.parts if isinstance(part, BackgroundToolResultPart)]


@workflow.defn
class BackgroundToolsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _agent.run(prompt)
        return str(result.output)


def _sibling_model(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
    if _result_seen(messages):
        return ModelResponse(parts=[TextPart(content='done')])
    return ModelResponse(
        parts=[
            ToolCallPart(tool_name='research', args={}, tool_call_id='research-call'),
            ToolCallPart(tool_name='lookup', args={}, tool_call_id='lookup-call'),
        ]
    )


async def lookup() -> str:
    # Returns only once the workflow's history records `research` as completed, after the first model request: the
    # workflow then sees the background result arrive while this foreground sibling is still running.
    workflow_id = activity.info().workflow_id
    assert workflow_id is not None  # Set for an activity a workflow scheduled.
    events = activity.client().get_workflow_handle(workflow_id).fetch_history_events(wait_new_event=True)
    completed = 0
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        while completed < 2:
            completed += (await anext(events)).HasField('activity_task_completed_event_attributes')
    return 'looked up'


_sibling_agent = Agent(
    FunctionModel(_sibling_model),
    name='background_tools_temporal_sibling_agent',
    toolsets=[
        FunctionToolset(tools=[research], id='background-tools', metadata={'background': True}),
        FunctionToolset(tools=[lookup], id='foreground-tools'),
    ],
    capabilities=[
        BackgroundTools(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class BackgroundToolsSiblingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[list[str]]:
        result = await _sibling_agent.run(prompt)
        return [[type(part).__name__ for part in message.parts] for message in result.all_messages()]


async def gather() -> str:
    return 'gathered'


async def check() -> str:
    return 'checked'


@dataclass
class _YieldBeforeCheck(AbstractCapability[object]):
    """Yields to the event loop once before `check` runs, which moves when its activity is scheduled."""

    async def before_tool_execute(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        if call.tool_name == 'check':
            await anyio.lowlevel.checkpoint()
        return args


def _shared_toolset_model(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
    if _result_seen(messages, 'gather', 'gather-call'):
        return ModelResponse(parts=[TextPart(content='done')])
    if any(isinstance(message, ModelResponse) for message in messages):
        # Only when the background result arrives after the foreground call, which Temporal doesn't order.
        return ModelResponse(parts=[TextPart(content='waiting')])  # pragma: lax no cover
    return ModelResponse(
        parts=[
            ToolCallPart(tool_name='gather', args={}, tool_call_id='gather-call'),
            ToolCallPart(tool_name='check', args={}, tool_call_id='check-call'),
        ]
    )


_shared_toolset_agent = Agent(
    FunctionModel(_shared_toolset_model),
    name='background_tools_temporal_shared_toolset_agent',
    # One toolset, so both calls' activities have the same type: Temporal tells them apart only by the order they're
    # scheduled in.
    toolsets=[FunctionToolset(tools=[gather, check], id='shared-tools')],
    capabilities=[
        BackgroundTools(tools=['gather']),
        _YieldBeforeCheck(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class BackgroundToolsSharedToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> dict[str, str]:
        result = await _shared_toolset_agent.run(prompt)
        received = {
            part.tool_call_id: str(part.content)
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, BackgroundToolResultPart)
            or (isinstance(part, ToolReturnPart) and part.tool_name == 'check')
        }
        # A replay that schedules the two activities in the other order gives each call the other's recorded result.
        if received != {'gather-call': 'gathered', 'check-call': 'checked'}:
            # Only a replay that swaps the results gets here.
            raise ApplicationError(  # pragma: no cover
                f'The calls received the wrong results: {received}', non_retryable=True
            )
        return received


def _workflow_runner() -> SandboxedWorkflowRunner:
    return SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(
            'annotated_types', 'coverage', 'pydantic_graph'
        )
    )


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        port=TEMPORAL_PORT,
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ) as env:
        yield env


@pytest.fixture
async def client(temporal_env: WorkflowEnvironment) -> Client:
    return await Client.connect(f'localhost:{TEMPORAL_PORT}', plugins=[PydanticAIPlugin()])


async def test_background_result_survives_temporal_history_replay(client: Client) -> None:
    global _tool_calls
    _tool_calls = 0
    workflow_id = 'test_background_tools_temporal_replay'
    # `debug_mode=True` disables Temporal's 2-second workflow-task deadlock detector. Since
    # `temporalio` 1.29 it also runs each activation inline on the test's event loop instead of in
    # an executor thread, and lifts the sandbox's `breakpoint()` restriction on the runner passed
    # here. Under `coverage`'s `sys.monitoring` core on Python 3.14, the first activation pays for
    # lazily parsing every traced source file, which can exceed 2 seconds on a busy CI runner and
    # fail the run with a spurious `_DeadlockError` (TMPRL1101). The test asserts replay
    # determinism, not timing.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BackgroundToolsWorkflow],
        plugins=[AgentPlugin(_agent)],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            BackgroundToolsWorkflow.run,
            args=['go'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )

    assert output == 'done'
    assert _tool_calls == 1

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[BackgroundToolsWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ).replay_workflow(history)

    assert replay.replay_failure is None
    assert _tool_calls == 1


async def test_deferred_pause_waits_for_a_background_result_under_temporal(client: Client) -> None:
    """A durable run pausing for approval records a live background task's result, and replays it (#7537)."""
    global _tool_calls
    _tool_calls = 0
    workflow_id = 'test_background_tools_temporal_pause'
    # `debug_mode=True` for the reason given in `test_background_result_survives_temporal_history_replay`.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BackgroundToolsPauseWorkflow],
        plugins=[AgentPlugin(_pausing_agent)],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ):
        recorded = await client.execute_workflow(
            BackgroundToolsPauseWorkflow.run,
            args=['go'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )

    # The result is recorded after the paused history instead of being dropped with the task.
    assert any('durable result' in text for text in recorded)
    assert _tool_calls == 1

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[BackgroundToolsPauseWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ).replay_workflow(history)

    assert replay.replay_failure is None
    assert _tool_calls == 1


async def test_result_arriving_during_a_foreground_sibling_gets_its_own_request_under_temporal(client: Client) -> None:
    """A background result that arrives while a foreground call of the same step still runs gets a request of its own.

    The run makes two model requests, and the result follows the tool returns as a separate request. That is the
    shape histories recorded before `BackgroundTools` moved onto `ctx.in_flight` have, so they replay the same model
    activities.
    """
    global _tool_calls
    _tool_calls = 0
    workflow_id = 'test_background_tools_temporal_sibling'
    # `debug_mode=True` for the reason given in `test_background_result_survives_temporal_history_replay`.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BackgroundToolsSiblingWorkflow],
        plugins=[AgentPlugin(_sibling_agent)],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ):
        shape = await client.execute_workflow(
            BackgroundToolsSiblingWorkflow.run,
            args=['go'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )

    assert shape == [
        ['UserPromptPart'],
        ['ToolCallPart', 'ToolCallPart'],
        ['ToolReturnPart', 'ToolReturnPart'],
        ['BackgroundToolResultPart'],
        ['TextPart'],
    ]
    assert _tool_calls == 1

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[BackgroundToolsSiblingWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ).replay_workflow(history)

    assert replay.replay_failure is None
    assert _tool_calls == 1


async def test_calls_in_one_toolset_get_their_own_results_under_temporal(client: Client) -> None:
    """A background call and a foreground one from the same toolset each get their own result, live and on replay.

    Their activities share a type, so Temporal matches each recorded result to a call by the order the activities
    were scheduled in. The foreground call yields once before it runs, as a hook may.
    """
    workflow_id = 'test_background_tools_temporal_shared_toolset'
    # `debug_mode=True` for the reason given in `test_background_result_survives_temporal_history_replay`.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BackgroundToolsSharedToolsetWorkflow],
        plugins=[AgentPlugin(_shared_toolset_agent)],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            BackgroundToolsSharedToolsetWorkflow.run, args=['go'], id=workflow_id, task_queue=TASK_QUEUE
        )

    assert output == {'gather-call': 'gathered', 'check-call': 'checked'}

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[BackgroundToolsSharedToolsetWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ).replay_workflow(history)

    assert replay.replay_failure is None


HISTORIES = Path(__file__).parent / 'histories'


# `WorkflowHistory.from_json` parses the payloads' standard Base64 with `protobuf`'s URL-safe decoder, which Python 3.15
# warns about; it decodes them the same.
@pytest.mark.filterwarnings('ignore:invalid character .* in URL-safe Base64 data:FutureWarning')
@pytest.mark.parametrize(
    ('workflow_id', 'workflow_cls'),
    [
        ('main_background_only', BackgroundToolsWorkflow),
        ('main_background_with_foreground_sibling', BackgroundToolsSiblingWorkflow),
        ('main_background_and_foreground_in_one_toolset', BackgroundToolsSharedToolsetWorkflow),
    ],
)
async def test_histories_recorded_before_the_in_flight_registry_replay(
    workflow_id: str,
    workflow_cls: type[BackgroundToolsWorkflow | BackgroundToolsSiblingWorkflow | BackgroundToolsSharedToolsetWorkflow],
) -> None:
    """Workflows that started before `BackgroundTools` moved onto `ctx.in_flight` replay on the current code.

    Each history was recorded with the previous `BackgroundTools`, running these workflows and agents: one with only
    a background call, one whose background result arrives while a foreground call of the same step still runs, and
    one whose background and foreground calls come from the same toolset. A workflow in flight across the upgrade
    replays its history on the new code, so the new code must make the same model requests and tool calls, in the
    same order. The calls from one toolset have activities of the same type, which Temporal tells apart only by
    order, so that workflow also checks that each call gets its own recorded result.
    """
    history = WorkflowHistory.from_json(workflow_id, (HISTORIES / f'{workflow_id}.json').read_text())
    # `debug_mode=True` for the reason given in `test_background_result_survives_temporal_history_replay`.
    replay = await Replayer(
        workflows=[workflow_cls],
        plugins=[PydanticAIPlugin()],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ).replay_workflow(history)

    assert replay.replay_failure is None


async def lookup_dynamic(topic: str) -> str:
    return f'looked up {topic}'


_offered_lookup_schemas: list[list[str]] = []


def _dynamic_lookup_model(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        _offered_lookup_schemas.extend(
            sorted(tool.parameters_json_schema['properties']) for tool in info.function_tools
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='lookup_dynamic', args={'topic': 'x'}, tool_call_id='lookup-call')]
        )
    return ModelResponse(parts=[TextPart(content='done')])


_dynamic_lookup_agent = Agent(
    FunctionModel(_dynamic_lookup_model),
    name='background_tools_temporal_dynamic_lookup_agent',
    toolsets=[
        DynamicToolset(
            lambda ctx: FunctionToolset([Tool(lookup_dynamic, metadata={'background': 'optional'})]),
            id='dynamic-lookup-tools',
        )
    ],
    capabilities=[
        BackgroundTools(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class BackgroundToolsDynamicLookupWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return str((await _dynamic_lookup_agent.run(prompt)).output)


async def test_optional_background_dynamic_tool_runs_in_its_activity(client: Client) -> None:
    """A dynamic tool `BackgroundTools` offers a `run_in_background` argument for still runs in its call activity.

    `BackgroundTools` adds the argument to the definition outside the dynamic toolset, so the tool the activity
    rebuilds doesn't have it. The activity compares the rebuilt tool with the one the dynamic toolset returned at
    discovery, so the call isn't refused.
    """
    _offered_lookup_schemas.clear()
    # `debug_mode=True` for the reason given in `test_background_result_survives_temporal_history_replay`.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BackgroundToolsDynamicLookupWorkflow],
        plugins=[AgentPlugin(_dynamic_lookup_agent)],
        workflow_runner=_workflow_runner(),
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            BackgroundToolsDynamicLookupWorkflow.run,
            args=['go'],
            id='test_background_tools_temporal_dynamic_lookup',
            task_queue=TASK_QUEUE,
        )

    assert output == 'done'
    # The model was offered the argument the activity's rebuilt tool doesn't have.
    assert _offered_lookup_schemas == [['run_in_background', 'topic']]
