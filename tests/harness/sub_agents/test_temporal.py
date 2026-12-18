"""`SubAgents` under `TemporalDurability`: delegation to named agents, to `self` with a model menu, and from folders.

These tests start a local Temporal dev server via `WorkflowEnvironment.start_local()`.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
from logfire.testing import CaptureLogfire
from opentelemetry.sdk.trace import ReadableSpan

try:
    from temporalio import workflow
    from temporalio.client import Client, WorkflowFailureError, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.exceptions import ActivityError, ChildWorkflowError
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig, NondeterminismError

    from pydantic_ai.durable_exec.temporal import AgentPlugin, LogfirePlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import DynamicCapability, SetToolMetadata
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets import DynamicToolset, FunctionToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.permissions import PermissionRule, Permissions
from pydantic_ai_harness.sub_agents import DynamicAgents, SubAgent, SubAgents, TaskControl
from tests.harness.sub_agents._background import (
    WORKER_CALLS,
    EventKinds,
    background_parent,
    background_worker,
    reset_worker,
)
from tests.harness.sub_agents._delegation import PARENT_LIMITS, budgeted_children, delegate_each, delegate_in_parallel
from tests.harness.sub_agents._dynamic import POET_CALLS, POET_RESULT, creator
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal')]

TEMPORAL_PORT = 7273  # avoid conflict with the other Temporal suites
TASK_QUEUE = 'pydantic-ai-harness-subagents-queue'
ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=1),
)
# See tests/spend/test_temporal.py for why these modules pass through.
_RESTRICTIONS = SandboxRestrictions.default.with_passthrough_modules('coverage', 'annotated_types')


def _delegator(args: dict[str, object]) -> FunctionModel:
    """A parent model that delegates with `args` once, then answers with the delegate's result."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart(returns[-1].model_response_str())])
        first = messages[0].parts[-1]
        if isinstance(first, UserPromptPart) and first.content == 'Delegate it':
            return ModelResponse(parts=[ToolCallPart('delegate_task', args)])
        return ModelResponse(parts=[TextPart('from the delegate')])

    return FunctionModel(respond)


def _worker(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from the worker')])


worker = Agent(FunctionModel(_worker), name='worker')

named_agent = Agent(
    _delegator({'agent_name': 'worker', 'task': 'Work on it'}),
    name='named_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(worker)]),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class NamedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await named_agent.run(prompt)).output


async def test_delegation_to_a_named_agent_with_its_own_model(client: Client) -> None:
    """The delegate runs in an activity, where the parent's `ctx.model` is unavailable and not needed."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NamedWorkflow],
        plugins=[AgentPlugin(named_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            NamedWorkflow.run,
            'Delegate it',
            id='test_subagents_temporal_named',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == 'from the worker'


traced_named_agent = Agent(
    _delegator({'agent_name': 'worker', 'task': 'Work on it'}),
    name='traced_named_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(worker)]),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TracedNamedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await traced_named_agent.run(prompt)).output


@pytest.fixture
async def client_with_logfire(client: Client, capfire: CaptureLogfire) -> AsyncIterator[Client]:
    """A client whose workers trace to `capfire`, which `LogfirePlugin` reads when it connects."""
    try:
        yield await Client.connect(f'localhost:{TEMPORAL_PORT}', plugins=[PydanticAIPlugin(), LogfirePlugin()])
    finally:
        # `LogfirePlugin` instruments every agent; later tests here expect them uninstrumented.
        Agent.instrument_all(False)


def _finished_spans(capfire: CaptureLogfire) -> list[ReadableSpan]:
    """The spans recorded, without the `pending_span` placeholder Logfire also exports for each span while it's open."""
    return [
        span
        for span in capfire.exporter.exported_spans
        if (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]


def _describe(spans: list[ReadableSpan]) -> str:
    """Every span with its parent and attributes, for a failure message that shows the trace's shape."""
    return '\n'.join(
        f'{span.name} id={span.context.span_id if span.context else None} '
        f'parent={span.parent.span_id if span.parent else None} attributes={dict(span.attributes or {})}'
        for span in spans
    )


def _sub_agents_attributes(span: ReadableSpan) -> dict[str, object]:
    return {key: value for key, value in (span.attributes or {}).items() if key.startswith('pydantic_ai.sub_agents.')}


async def test_a_delegation_in_a_tool_activity_records_how_it_ended(
    client_with_logfire: Client, capfire: CaptureLogfire
) -> None:
    """The delegation runs in the tool call's activity, where the call's `execute_tool` span is out of reach.

    So its outcome goes on a `sub_agents delegation ended` span under that call's span, with the model that answered.
    """
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[TracedNamedWorkflow],
        plugins=[AgentPlugin(traced_named_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client_with_logfire.execute_workflow(
            TracedNamedWorkflow.run,
            'Delegate it',
            id='test_subagents_temporal_traced_named',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == 'from the worker'

    spans = _finished_spans(capfire)
    calls = {span.context.span_id for span in spans if span.name == 'execute_tool delegate_task' and span.context}
    ended_spans = [span for span in spans if span.name == 'sub_agents delegation ended']
    seen = _describe(spans)
    assert len(calls) == 1, seen
    assert len(ended_spans) == 1, seen
    [ended] = ended_spans
    # Under the call's `execute_tool` span.
    assert ended.parent is not None and ended.parent.span_id in calls, seen
    assert _sub_agents_attributes(ended) == {
        'pydantic_ai.sub_agents.agent_name': 'worker',
        'pydantic_ai.sub_agents.outcome': 'ok',
        'pydantic_ai.sub_agents.model': 'function:function:_worker:',
    }


traced_unit_agent = Agent(
    _delegator({'agent_name': 'worker', 'task': 'Work on it'}),
    name='traced_unit_delegating_agent',
    deps_type=type(None),
    capabilities=[
        # Creating agents makes the toolset run in the workflow, with each delegation in an activity of its own.
        SubAgents[None](agents=[SubAgent(worker)], dynamic_agents=DynamicAgents()),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TracedUnitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await traced_unit_agent.run(prompt)).output


async def test_a_delegation_in_its_own_activity_records_how_it_ended_once(
    client_with_logfire: Client, capfire: CaptureLogfire
) -> None:
    """The workflow puts the outcome on the call's span; the delegation's activity, which can't reach it, adds nothing."""
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[TracedUnitWorkflow],
        plugins=[AgentPlugin(traced_unit_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client_with_logfire.execute_workflow(
            TracedUnitWorkflow.run,
            'Delegate it',
            id='test_subagents_temporal_traced_unit',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == 'from the worker'

    spans = _finished_spans(capfire)
    seen = _describe(spans)
    calls = [span for span in spans if span.name == 'execute_tool delegate_task']
    assert len(calls) == 1, seen
    assert [span for span in spans if span.name == 'sub_agents delegation ended'] == [], seen
    # The activity doesn't return the model that answered.
    assert _sub_agents_attributes(calls[0]) == {
        'pydantic_ai.sub_agents.agent_name': 'worker',
        'pydantic_ai.sub_agents.outcome': 'ok',
    }, seen


fast = FunctionModel(_worker)
menu_agent = Agent(
    _delegator({'agent_name': 'self', 'task': 'Work on it'}),
    name='menu_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](include_self=True, models={'fast': fast}),
        # The menu's model instance is registered so the delegate can run on it in the workflow.
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG, models={'fast': fast}),
    ],
)
menu_agent_picking = Agent(
    _delegator({'agent_name': 'self', 'task': 'Work on it', 'model': 'fast'}),
    name='menu_picking_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](include_self=True, models={'fast': fast}),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG, models={'fast': fast}),
    ],
)


@workflow.defn
class MenuWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await menu_agent.run(prompt)).output


@workflow.defn
class MenuPickingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await menu_agent_picking.run(prompt)).output


@pytest.mark.parametrize(
    ('workflow_type', 'agent', 'expected'),
    [
        pytest.param(MenuWorkflow, menu_agent, 'from the delegate', id='own-model'),
        pytest.param(MenuPickingWorkflow, menu_agent_picking, 'from the worker', id='menu-model'),
    ],
)
async def test_delegation_to_self_with_a_model_menu_runs_in_the_workflow(
    client: Client, workflow_type: type[MenuWorkflow | MenuPickingWorkflow], agent: Agent[None, str], expected: str
) -> None:
    """With or without a menu key, the delegate to `self` runs in the workflow, where the parent's model is known."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[workflow_type],
        plugins=[AgentPlugin(agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            workflow_type.run,
            'Delegate it',
            id=f'test_subagents_temporal_{agent.name}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == expected


MIXED_CALLS: list[str] = []


def _mixed_worker(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    MIXED_CALLS.append('worker')
    return ModelResponse(parts=[TextPart('from the worker')])


mixed_worker = Agent(FunctionModel(_mixed_worker), name='worker')
mixed_agent = Agent(
    delegate_each(('worker', 'self'), MIXED_CALLS),
    name='mixed_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(mixed_worker)], include_self=True),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class MixedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await mixed_agent.run(prompt)).output


async def test_delegation_to_self_alongside_other_agents_survives_replay(client: Client) -> None:
    """With `include_self=True` next to other delegates, `worker` runs in the `delegate` activity and `self` in the workflow."""
    MIXED_CALLS.clear()
    workflow_id = 'test_subagents_temporal_mixed'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MixedWorkflow],
        plugins=[AgentPlugin(mixed_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        max_cached_workflows=0,
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            MixedWorkflow.run,
            'go',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == 'lead got: from the worker, from the child'
    assert MIXED_CALLS == ['lead', 'worker', 'lead', 'child', 'lead']

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    assert _activities(history) == [
        'agent__mixed_delegating_agent__model_request',
        'agent__mixed_delegating_agent__capability__sub_agents__delegate',
        'agent__mixed_delegating_agent__model_request',
        'agent__mixed_delegating_agent__model_request',
        'agent__mixed_delegating_agent__model_request',
    ]
    replay = await Replayer(
        workflows=[MixedWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        debug_mode=True,
    ).replay_workflow(history)
    assert replay.replay_failure is None


BUDGETED_WORKS: list[str] = []
budgeted_children_agent = Agent(
    delegate_in_parallel('worker', 2),
    name='budgeted_children_agent',
    deps_type=type(None),
    capabilities=[budgeted_children(BUDGETED_WORKS), TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class BudgetedChildrenWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, int]:
        result = await budgeted_children_agent.run(prompt, usage_limits=PARENT_LIMITS)
        return result.output, result.usage.tool_calls


async def test_parallel_children_stay_within_their_tool_call_budgets(client: Client) -> None:
    """Parallel managed children each make their call within their budget, report their usage, and replay.

    A Temporal delegation reads none of the parent's reservations at launch, so this doesn't pin the starting point.
    """
    BUDGETED_WORKS.clear()
    workflow_id = 'test_subagents_temporal_budgeted_children'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BudgetedChildrenWorkflow],
        plugins=[AgentPlugin(budgeted_children_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output, parent_tool_calls = await client.execute_workflow(
            BudgetedChildrenWorkflow.run,
            'go',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output.count('worked') == 2
    assert BUDGETED_WORKS == ['work', 'work']
    assert parent_tool_calls == 4

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[BudgetedChildrenWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert BUDGETED_WORKS == ['work', 'work']


UNBOUNDED_WORKS: list[str] = []


def _unbounded_worker() -> Agent[None, str]:
    """A child agent that calls `work` until a limit stops it, appending `'work'` per call."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls = sum(isinstance(part, ToolCallPart) for message in messages for part in message.parts)
        return ModelResponse(parts=[ToolCallPart('work', tool_call_id=f'work_{calls}')])

    child = Agent(FunctionModel(respond), name='worker')

    @child.tool_plain
    def work() -> str:
        UNBOUNDED_WORKS.append('work')
        return 'done'

    return child


def _unbounded_children(*, forward_usage: bool = True) -> SubAgents[None]:
    """Managed `SubAgents` whose `worker` calls `work` until a limit stops it, appending `'work'` per call."""
    return SubAgents[None](
        agents=[SubAgent(_unbounded_worker())],
        task_control=TaskControl(),
        forward_usage=forward_usage,
        agent_folders=None,
    )


unbounded_children_agent = Agent(
    delegate_in_parallel('worker', 2),
    name='unbounded_children_agent',
    deps_type=type(None),
    capabilities=[_unbounded_children(), TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class UnboundedChildrenWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[int, int]:
        usage = RunUsage()
        await unbounded_children_agent.run(prompt, usage=usage, usage_limits=UsageLimits(tool_calls_limit=4))
        return usage.tool_calls, usage.requests


async def test_parallel_children_each_spend_the_shared_limit_from_their_own_start(client: Client) -> None:
    """Today's bound on Temporal, documented in the sub-agents docs and tracked in #18168.

    Each managed child runs in its own durable unit on a copy of the parent's usage, so it sees none of the parent's
    reservations and checks the shared `tool_calls_limit` from its own start: two children under a limit of 4 run 4
    calls each, and both report their usage back to the parent even after stopping on the limit.
    """
    UNBOUNDED_WORKS.clear()
    workflow_id = 'test_subagents_temporal_unbounded_children'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnboundedChildrenWorkflow],
        plugins=[AgentPlugin(unbounded_children_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        parent_tool_calls, parent_requests = await client.execute_workflow(
            UnboundedChildrenWorkflow.run,
            'go',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert UNBOUNDED_WORKS == ['work'] * 8
    assert parent_tool_calls == 10
    assert parent_requests == 12

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[UnboundedChildrenWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert UNBOUNDED_WORKS == ['work'] * 8


AFTER_CHILD_CALLS: list[str] = []


def _delegate_then_call_after(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[ToolCallPart('after_child', {}, tool_call_id='after_0')])
    return ModelResponse(
        parts=[ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 'Work on it'}, tool_call_id='delegate_0')]
    )


def _after_child() -> str:  # pragma: no cover
    AFTER_CHILD_CALLS.append('after')
    return 'after'


enforced_after_failed_child_agent = Agent(
    FunctionModel(_delegate_then_call_after),
    name='enforced_after_failed_child_agent',
    deps_type=type(None),
    tools=[Tool(_after_child, name='after_child')],
    capabilities=[_unbounded_children(), TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class FailedChildEnforcesParentLimitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, int, int]:
        usage = RunUsage()
        try:
            await enforced_after_failed_child_agent.run(
                prompt, usage=usage, usage_limits=UsageLimits(tool_calls_limit=4)
            )
        except UsageLimitExceeded as exc:
            return str(exc), usage.tool_calls, usage.requests
        raise AssertionError(
            'Expected parent tool_calls_limit to fail after the child hit the limit'
        )  # pragma: no cover


async def test_failed_child_usage_enforces_parent_next_check(client: Client) -> None:
    """A failed child's forwarded usage lets the parent's next limit check stop before running another tool."""
    UNBOUNDED_WORKS.clear()
    AFTER_CHILD_CALLS.clear()
    workflow_id = 'test_subagents_temporal_failed_child_enforces_parent'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FailedChildEnforcesParentLimitWorkflow],
        plugins=[AgentPlugin(enforced_after_failed_child_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        error, parent_tool_calls, parent_requests = await client.execute_workflow(
            FailedChildEnforcesParentLimitWorkflow.run,
            'go',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'tool_calls_limit of 4' in error
    assert UNBOUNDED_WORKS == ['work'] * 4
    assert AFTER_CHILD_CALLS == []
    assert parent_tool_calls == 5
    assert parent_requests == 7

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[FailedChildEnforcesParentLimitWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None


no_forward_usage_agent = Agent(
    delegate_in_parallel('worker', 1),
    name='no_forward_usage_agent',
    deps_type=type(None),
    capabilities=[_unbounded_children(forward_usage=False), TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class FailedChildNoForwardUsageWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, int, int]:
        usage = RunUsage()
        result = await no_forward_usage_agent.run(prompt, usage=usage, usage_limits=UsageLimits(tool_calls_limit=4))
        return result.output, usage.tool_calls, usage.requests


async def test_failed_child_respects_forward_usage_false(client: Client) -> None:
    """With `forward_usage=False`, a child stopped by a limit does not add its calls to the parent's usage."""
    UNBOUNDED_WORKS.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FailedChildNoForwardUsageWorkflow],
        plugins=[AgentPlugin(no_forward_usage_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output, parent_tool_calls, parent_requests = await client.execute_workflow(
            FailedChildNoForwardUsageWorkflow.run,
            'go',
            id='test_subagents_temporal_no_forward_usage',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'UsageLimitExceeded' in output
    assert UNBOUNDED_WORKS == ['work'] * 4
    assert parent_tool_calls == 1
    assert parent_requests == 2


unmanaged_limit_agent = Agent(
    delegate_in_parallel('worker', 1),
    name='unmanaged_limit_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(_unbounded_worker())], dynamic_agents=DynamicAgents(), agent_folders=None),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class UnmanagedDurableLimitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, int, int]:
        usage = RunUsage()
        try:
            await unmanaged_limit_agent.run(prompt, usage=usage, usage_limits=UsageLimits(tool_calls_limit=4))
        except UsageLimitExceeded as exc:
            return str(exc), usage.tool_calls, usage.requests
        raise AssertionError('Expected shared UsageLimitExceeded to propagate to the parent')  # pragma: no cover


async def test_unmanaged_durable_child_forwards_usage_on_limit_exceeded(client: Client) -> None:
    """An unmanaged durable delegation propagates `UsageLimitExceeded` and still forwards the child's usage."""
    UNBOUNDED_WORKS.clear()
    workflow_id = 'test_subagents_temporal_unmanaged_limit'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnmanagedDurableLimitWorkflow],
        plugins=[AgentPlugin(unmanaged_limit_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        error, parent_tool_calls, parent_requests = await client.execute_workflow(
            UnmanagedDurableLimitWorkflow.run,
            'go',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'tool_calls_limit of 4' in error
    assert UNBOUNDED_WORKS == ['work'] * 4
    assert parent_tool_calls == 4
    assert parent_requests == 6

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[UnmanagedDurableLimitWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None


dynamic_agent = Agent(
    FunctionModel(creator),
    name='dynamic_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](dynamic_agents=DynamicAgents()),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DynamicWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await dynamic_agent.run(prompt)).output


async def test_created_agent_survives_replay(client: Client) -> None:
    """Every workflow task replays from history, so the roster is rebuilt and the delegation's result reused."""
    POET_CALLS.clear()
    workflow_id = 'test_subagents_temporal_dynamic'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicWorkflow],
        plugins=[AgentPlugin(dynamic_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        max_cached_workflows=0,
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            DynamicWorkflow.run,
            'Write a poem',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == POET_RESULT
    assert len(POET_CALLS) == 1

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    assert 'agent__dynamic_delegating_agent__capability__sub_agents__delegate' in _activities(history)
    replay = await Replayer(
        workflows=[DynamicWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        debug_mode=True,
    ).replay_workflow(history)
    assert replay.replay_failure is None


durable_worker = Agent(
    FunctionModel(_worker),
    name='durable_worker',
    capabilities=[TemporalDurability(activity_config=ACTIVITY_CONFIG)],
)
child_workflow_agent = Agent(
    _delegator({'agent_name': 'durable_worker', 'task': 'Work on it'}),
    name='child_workflow_delegating_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(durable_worker)]),
        SetToolMetadata(tools=['delegate_task'], temporal={'child_workflow': {}}),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class ChildWorkflowWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await child_workflow_agent.run(prompt)).output


def _activities(history: WorkflowHistory) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]


async def test_durable_delegate_runs_as_a_child_workflow(client: Client) -> None:
    """With `child_workflow` metadata on the delegate tool, a durable delegate's activities land in the child's history."""
    workflow_id = 'test_subagents_temporal_child_workflow'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ChildWorkflowWorkflow],
        plugins=[AgentPlugin(child_workflow_agent), AgentPlugin(durable_worker)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            ChildWorkflowWorkflow.run,
            'Delegate it',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert output == 'from the worker'

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    [child_id] = [
        event.start_child_workflow_execution_initiated_event_attributes.workflow_id
        for event in history.events
        if event.HasField('start_child_workflow_execution_initiated_event_attributes')
    ]
    assert not any('sub_agents' in name for name in _activities(history))
    child_history = await client.get_workflow_handle(child_id).fetch_history()
    assert 'agent__durable_worker__model_request' in _activities(child_history)
    replay = await Replayer(
        workflows=[ChildWorkflowWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None


def _remove_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[0].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])


def run_command(command: str) -> str:
    raise AssertionError('the denied command must not run')  # pragma: no cover


managed_worker = Agent(
    FunctionModel(_remove_once),
    name='managed_worker',
    tools=[Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})],
    capabilities=[TemporalDurability(activity_config=ACTIVITY_CONFIG)],
)
managed_agent = Agent(
    _delegator({'agent_name': 'managed_worker', 'task': 'Clean up'}),
    name='managed_child_workflow_agent',
    deps_type=type(None),
    capabilities=[
        Permissions[None](managed_rules=[PermissionRule('deny', command='rm')]),
        SubAgents[None](agents=[SubAgent(managed_worker)]),
        SetToolMetadata(tools=['delegate_task'], temporal={'child_workflow': {}}),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class ManagedChildWorkflowWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await managed_agent.run(prompt)).output


async def test_the_managed_layer_reaches_a_child_workflow_delegate(client: Client) -> None:
    """The delegate tool's arguments carry the layer into the child workflow, which holds the delegate to it."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ManagedChildWorkflowWorkflow],
        plugins=[AgentPlugin(managed_agent), AgentPlugin(managed_worker)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            ManagedChildWorkflowWorkflow.run,
            'Delegate it',
            id='test_subagents_temporal_managed_child_workflow',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'A managed permission rule denied this command' in output


dynamic_managed_agent = Agent(
    _delegator({'agent_name': 'managed_worker', 'task': 'Clean up'}),
    name='dynamic_managed_agent',
    deps_type=type(None),
    capabilities=[
        DynamicCapability[None](lambda ctx: SubAgents[None](agents=[SubAgent(managed_worker)]), id='team'),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DynamicManagedWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        managed = Permissions[None](managed_rules=[PermissionRule('deny', command='rm')])
        return (await dynamic_managed_agent.run(prompt, capabilities=[managed])).output


async def test_the_managed_layer_reaches_a_delegate_a_dynamic_capability_builds(client: Client) -> None:
    """The delegate tool comes from a factory resolved only inside the activity, so it can't be recognized at dispatch:
    the layer, added per run so the activity can't read it from the agent, is carried anyway."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicManagedWorkflow],
        plugins=[AgentPlugin(dynamic_managed_agent), AgentPlugin(managed_worker)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            DynamicManagedWorkflow.run,
            'Delegate it',
            id='test_subagents_temporal_dynamic_managed',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'A managed permission rule denied this command' in output


def _shell_tools(ctx: RunContext[None], tool_def: ToolDefinition) -> bool:
    return tool_def.name == 'run_command'


def _check_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[0].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('check', {})])


def check() -> str:
    return 'checked'


predicate_rule_agent = Agent(
    FunctionModel(_check_once),
    name='predicate_rule_agent',
    deps_type=type(None),
    toolsets=[DynamicToolset[None](lambda ctx: FunctionToolset[None]([check]), id='checks')],
    capabilities=[TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)
predicate_delegating_agent = Agent(
    _delegator({'agent_name': 'managed_worker', 'task': 'Clean up'}),
    name='predicate_delegating_agent',
    deps_type=type(None),
    capabilities=[
        DynamicCapability[None](lambda ctx: SubAgents[None](agents=[SubAgent(managed_worker)]), id='team'),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class PredicateRuleWorkflow:
    @workflow.run
    async def run(self, delegating: bool) -> str:
        managed = Permissions[None](managed_rules=[PermissionRule('deny', tools=_shell_tools)])
        agent = predicate_delegating_agent if delegating else predicate_rule_agent
        return (await agent.run('Delegate it' if delegating else 'go', capabilities=[managed])).output


@pytest.mark.parametrize('delegating', [False, True], ids=['plain_tool', 'delegation'])
async def test_a_predicate_managed_rule_refuses_only_a_dynamic_tool_that_delegates(
    client: Client, delegating: bool
) -> None:
    """A rule picking tools by predicate can't be carried into a unit, so only a delegation built there refuses."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PredicateRuleWorkflow],
        plugins=[
            AgentPlugin(predicate_rule_agent),
            AgentPlugin(predicate_delegating_agent),
            AgentPlugin(managed_worker),
        ],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        run = client.execute_workflow(
            PredicateRuleWorkflow.run,
            delegating,
            id=f'test_subagents_temporal_predicate_rule_{delegating}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
        if delegating:
            with pytest.raises(WorkflowFailureError) as failure:
                await run
            activity = failure.value.cause
            assert isinstance(activity, ActivityError)
            assert 'whose `tools` is a predicate' in str(activity.cause)
        else:
            assert await run == 'checked'


budgeted_agent = Agent(
    _delegator({'agent_name': 'durable_worker', 'task': 'Work on it'}),
    name='budgeted_child_workflow_agent',
    deps_type=type(None),
    capabilities=[
        SubAgents[None](agents=[SubAgent(durable_worker, max_calls=1)]),
        SetToolMetadata(tools=['delegate_task'], temporal={'child_workflow': {}}),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class BudgetedChildWorkflowWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await budgeted_agent.run(prompt)).output


async def test_child_workflow_rejects_options_that_need_the_parent_run(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[BudgetedChildWorkflowWorkflow],
        plugins=[AgentPlugin(budgeted_agent), AgentPlugin(durable_worker)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                BudgetedChildWorkflowWorkflow.run,
                'Delegate it',
                id='test_subagents_temporal_budgeted_child_workflow',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    child_error = exc_info.value.cause
    assert isinstance(child_error, ChildWorkflowError)
    assert 'does not support' in str(child_error.cause)


def _delegate_twice(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Make a delegation the tool refuses, then delegate to `worker` twice in one response, and answer with all three
    results in call order."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if not returns:
        refused = {'agent_name': 'worker', 'task': 'Work elsewhere', 'working_directory': 'elsewhere'}
        return ModelResponse(parts=[ToolCallPart('delegate_task', refused, tool_call_id='refused')])
    if len(returns) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'delegate_task', {'agent_name': 'worker', 'task': f'Work on part {i}'}, tool_call_id=f'part-{i}'
                )
                for i in (1, 2)
            ]
        )
    return ModelResponse(parts=[TextPart(' | '.join(part.model_response_str() for part in returns))])


# The sandbox imports this module again for workflow code, so this instance is the one the worker's activities use.
budgeted_sub_agents = SubAgents[None](agents=[SubAgent(worker, max_calls=1)])
max_calls_agent = Agent(
    FunctionModel(_delegate_twice),
    name='max_calls_delegating_agent',
    deps_type=type(None),
    capabilities=[budgeted_sub_agents, TemporalDurability[None](activity_config=ACTIVITY_CONFIG)],
)


@workflow.defn
class MaxCallsWorkflow:
    @workflow.run
    async def run(self, run_id: str) -> str:
        """The run's output, and how many tool calls its usage counts."""
        result = await max_calls_agent.run('Delegate it', run_id=run_id)
        return f'{result.output} ({result.usage.tool_calls} tool calls)'


async def test_max_calls_counts_each_run_in_workflow_code(client: Client) -> None:
    """`max_calls` is charged in workflow code, on the run's own copy of the capability.

    The tool refuses the first delegation in its activity, before it starts, and the result it records gives the slot
    back, on the original run and on every replay alike. The two delegations after it run in separate activities, and
    only one is allowed. Three runs with the same `run_id`,
    as a business key gives them, each get a fresh budget, so none is left over for the next. Each workflow task
    replays the run from history, which rebuilds the count.
    """
    exhausted = (
        "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence and "
        "choose the next action; do not delegate to 'worker' again."
    )
    outputs: list[str] = []
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MaxCallsWorkflow],
        plugins=[AgentPlugin(max_calls_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        max_cached_workflows=0,
    ):
        for attempt in (1, 2, 3):
            outputs.append(
                await client.execute_workflow(
                    MaxCallsWorkflow.run,
                    'ticket-42',
                    id=f'test_subagents_temporal_max_calls_{attempt}',
                    task_queue=TASK_QUEUE,
                    execution_timeout=timedelta(seconds=60),
                )
            )
    refused = '{"error":"`working_directory` requires `SubAgents(workspace_resolver=...)`."}'
    # The usage counts the call refused over budget, as when the tool refused it in its activity, but not the one the
    # tool refused with a retry, as for any tool that raises `ModelRetry`.
    assert outputs == [f'{refused} | from the worker | {exhausted} (2 tool calls)'] * 3

    history = await client.get_workflow_handle('test_subagents_temporal_max_calls_2').fetch_history()
    markers = [
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.HasField('marker_recorded_event_attributes')
        and event.marker_recorded_event_attributes.marker_name == 'core_patch'
    ]
    assert markers.count(_REFUSAL_PATCH) == 1
    replay = await Replayer(
        workflows=[MaxCallsWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ).replay_workflow(history)
    assert replay.replay_failure is None


_REFUSAL_PATCH = 'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'
"""The run-level patch that moves over-budget refusal into workflow code.

Histories store it, so it can't change without breaking their replay.
"""


def _answer_refusal_patch(monkeypatch: pytest.MonkeyPatch, answer: bool) -> None:
    """Answer `workflow.patched()` for the over-budget refusal's patch without recording it; others go through."""
    patched = workflow.patched

    def fake(patch_id: str) -> bool:
        return answer if patch_id == _REFUSAL_PATCH else patched(patch_id)

    monkeypatch.setattr(workflow, 'patched', fake)


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_max_calls_refuses_in_workflow_code_behind_a_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
) -> None:
    """Only a marked run skips the delegate activity for an over-budget call.

    A history recorded before ran that activity, whose tool refused the call, so replaying it under this code must
    schedule it too. Answering the patch off stands in for the code before the upgrade, which never recorded it; the
    activity must return the refusal even on a fresh worker. Without the gate, replaying that history fails.
    Unsandboxed, so the fake reaches workflow code.
    """
    if not patched:
        _answer_refusal_patch(monkeypatch, False)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MaxCallsWorkflow],
        plugins=[AgentPlugin(max_calls_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            MaxCallsWorkflow.run,
            'ticket-42',
            id=f'test_subagents_temporal_max_calls_patch_{patched}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
        output = await handle.result()
    monkeypatch.undo()

    exhausted = (
        "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence and "
        "choose the next action; do not delegate to 'worker' again."
    )
    refused = '{"error":"`working_directory` requires `SubAgents(workspace_resolver=...)`."}'
    assert output == f'{refused} | from the worker | {exhausted} (2 tool calls)'

    history = await handle.fetch_history()
    delegations = [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('__call_tool')
    ]
    # The refused call and the one within budget, plus the one over budget only on the old path.
    assert len(delegations) == (2 if patched else 3)

    def replayer() -> Replayer:
        return Replayer(
            workflows=[MaxCallsWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
        )

    replay = await replayer().replay_workflow(history)
    assert replay.replay_failure is None

    if not patched:
        # Answering the patch on without recording it stands in for refusing in workflow code with no gate.
        _answer_refusal_patch(monkeypatch, True)
        replay = await replayer().replay_workflow(history, raise_on_replay_failure=False)
        assert isinstance(replay.replay_failure, NondeterminismError)


background_events = EventKinds()


def _background_agent(name: str, control: TaskControl, *, background: bool) -> Agent[None, str]:
    worker = Agent(FunctionModel(background_worker), name='worker')
    return Agent(
        background_parent(background=background),
        name=name,
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker)], task_control=control),
            background_events,
            TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        ],
    )


background_agent = _background_agent('background_delegating_agent', TaskControl(), background=True)
# The timer is a workflow timer, so replay moves the task to the background at the same point.
auto_background_agent = _background_agent(
    'auto_background_delegating_agent', TaskControl(auto_background_after=0.01), background=False
)


@workflow.defn
class BackgroundWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        background_events.kinds.clear()
        result = await background_agent.run(prompt)
        return [result.output, *background_events.kinds]


@workflow.defn
class AutoBackgroundWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        background_events.kinds.clear()
        result = await auto_background_agent.run(prompt)
        return [result.output, *background_events.kinds]


@pytest.mark.parametrize(
    ('workflow_type', 'agent'),
    [
        pytest.param(BackgroundWorkflow, background_agent, id='requested'),
        pytest.param(AutoBackgroundWorkflow, auto_background_agent, id='auto'),
    ],
)
async def test_background_task_survives_replay(
    client: Client, workflow_type: type[BackgroundWorkflow | AutoBackgroundWorkflow], agent: Agent[None, str]
) -> None:
    """Every workflow task replays from history, so the task and its events replay in order and its result is reused."""
    reset_worker()
    workflow_id = f'test_subagents_temporal_{agent.name}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[workflow_type],
        plugins=[AgentPlugin(agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        max_cached_workflows=0,
        debug_mode=True,
    ):
        output, *kinds = await client.execute_workflow(
            workflow_type.run,
            'Delegate it',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
    assert 'from the worker' in output
    assert kinds == [
        'sub_agents.task_assigned',
        'sub_agents.task_started',
        'sub_agents.task_backgrounded',
        'sub_agents.task_completed',
    ]
    assert WORKER_CALLS == ['worker']

    history = await client.get_workflow_handle(workflow_id).fetch_history()
    replay = await Replayer(
        workflows=[workflow_type],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
        debug_mode=True,
    ).replay_workflow(history)
    assert replay.replay_failure is None


@pytest.fixture(scope='module')
def anyio_backend() -> str:
    """Temporal's Python SDK runs on asyncio."""
    return 'asyncio'


@pytest.fixture(scope='module')
async def client() -> AsyncIterator[Client]:
    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        port=TEMPORAL_PORT,
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ):
        yield await Client.connect(f'localhost:{TEMPORAL_PORT}', plugins=[PydanticAIPlugin()])
