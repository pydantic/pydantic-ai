"""Public-path integration tests for Render Workflows durability."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import anyio
import pytest
from inline_snapshot import snapshot
from pydantic import TypeAdapter
from render.workflows import TaskContext, TaskDefinition, TaskRunMetadata, Workflows

from pydantic_ai import Agent, FunctionToolset, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    FinalResultEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import DynamicToolset
from pydantic_ai_harness import RenderWorkflows, ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.wrapped_retry_toolsets import call_probe_once, call_while_listed, failing_toolset, snapshot_probe_toolset

from .conftest import (
    RecordingTaskContext,
    RecordingWorkflows,
    ToolTaskConcurrency,
    mcp_dependency_installed,
    mcp_toolset,
    run_agent_in_task,
)

P = ParamSpec('P')
R = TypeVar('R')

_TOOL_METADATA = TypeAdapter(dict[str, object])


class UnidentifiedAudit(AbstractCapability[None]):
    """A capability that contributes a durable operation and carries no `id`."""

    @durable_operation(name='record')
    async def record(self, ctx: RunContext[None], message: str) -> str:
        del ctx
        return f'recorded:{message}'


class IdentifiedAudit(UnidentifiedAudit):
    """The same capability with the explicit `id` a durable engine requires."""

    id = 'audit'


class FanOutRecordingTaskContext(RecordingTaskContext):
    """Record the maximum number of overlapping tool operation tasks."""

    def __init__(self) -> None:
        super().__init__()
        self.concurrency = ToolTaskConcurrency()

    async def run(self, task: TaskDefinition[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        with self.concurrency.track(task.name):
            return await super().run(task, *args, **kwargs)


class SuspendedModel(Model):
    """A local model that exposes public continuation cancellation behavior."""

    def __init__(self, suspended: anyio.Event) -> None:
        super().__init__()
        self.suspended = suspended
        self.cancelled: list[ModelResponse] = []

    @property
    def model_name(self) -> str:
        return 'suspended-model'

    @property
    def system(self) -> str:
        return 'test'

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        del messages, model_settings, model_request_parameters
        return ModelResponse(
            parts=[TextPart('still working')],
            model_name=self.model_name,
            provider_response_id='job-123',
            state='suspended',
        )

    def continuation_delay(self, response: ModelResponse) -> float:
        assert response.provider_response_id == 'job-123'
        self.suspended.set()
        return 60

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        self.cancelled.append(response)


def build_agent() -> tuple[Agent[None, str], RenderWorkflows[None], list[str]]:
    calls: list[str] = []

    async def lookup(query: str) -> str:
        calls.append(query)
        return f'result for {query}'

    workflows = Workflows()
    render_workflows = RenderWorkflows(workflows)
    agent = Agent(
        TestModel(call_tools=['lookup']),
        name='support',
        tools=[lookup],
        capabilities=[render_workflows],
    )
    return agent, render_workflows, calls


async def test_agent_runs_inline_outside_render_task() -> None:
    agent, render_workflows, calls = build_agent()

    result = await agent.run('find it')

    assert isinstance(result.output, str)
    assert calls == ['a']
    assert render_workflows.in_durable_context is False


class RetriedTaskContext(RecordingTaskContext):
    """An attempt of one task run: Render gives each retry a new context with the same task run ID.

    Each chained task runs under a context of its own, whose task run ID names the task.
    """

    def __init__(self, task_run_id: str = 'trn-entry') -> None:
        super().__init__()
        self.task_run_id = task_run_id

    @property
    def metadata(self) -> TaskRunMetadata:
        return TaskRunMetadata(task_run_id=self.task_run_id, root_task_run_id='trn-entry')

    async def run(self, task: TaskDefinition[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        self.task_names.append(task.name)
        return await RecordingTaskContext.run(RetriedTaskContext(f'trn-{task.name}'), task, *args, **kwargs)


async def test_run_identity_is_stable_across_entry_task_retries() -> None:
    seen: list[tuple[str | None, str | None]] = []
    crash = [True]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(parts=[ToolCallPart('probe')])
        if crash:
            crash.pop()
            raise RuntimeError('crash')
        return ModelResponse(parts=[TextPart('done')])

    async def probe(ctx: RunContext[None]) -> str:
        seen.append((ctx.run_id, ctx.conversation_id))
        return 'probed'

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(model_fn), name='support', deps_type=type(None), tools=[probe], capabilities=[runtime]
    )

    async def attempt() -> list[tuple[str, str]]:
        with runtime.activate(RetriedTaskContext()):
            results = [await agent.run('go'), await agent.run('go')]
        return [(result.run_id, result.conversation_id) for result in results]

    with pytest.raises(RuntimeError, match='crash'):
        await attempt()
    run, other = await attempt()

    # The retry restarts the run, so the tool runs again, under the same identity.
    assert seen == [run, run, other]
    assert run != other


async def test_sub_agent_in_a_tool_task_takes_its_run_id_from_that_task_run() -> None:
    app = Workflows()
    sub_agent = Agent[None, str](
        TestModel(), name='sub', deps_type=type(None), capabilities=[RenderWorkflows[None](app, deps_type=type(None))]
    )
    sub_run_ids: list[str] = []

    async def delegate() -> str:
        result = await sub_agent.run('hi')
        sub_run_ids.append(result.run_id)
        return result.output

    runtime = RenderWorkflows[None](app, deps_type=type(None))
    agent = Agent[None, str](
        TestModel(call_tools=['delegate']),
        name='support',
        deps_type=type(None),
        tools=[delegate],
        capabilities=[runtime],
    )

    for _ in range(2):
        with runtime.activate(RetriedTaskContext()):
            await agent.run('go')

    # The sub-agent takes its default from the tool task's own task run ID, which a retry of that task run keeps.
    assert sub_run_ids == snapshot(
        [
            'trn-support__function_toolset__<agent>.call_tool:sub:0',
            'trn-support__function_toolset__<agent>.call_tool:sub:0',
        ]
    )


async def test_independent_tool_calls_fan_out_as_render_child_tasks() -> None:
    both_started = anyio.Event()
    started = 0

    async def wait_for_peer() -> str:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await both_started.wait()
        return 'done'

    async def first() -> str:
        return await wait_for_peer()

    async def second() -> str:
        return await wait_for_peer()

    workflows = Workflows()
    render_workflows = RenderWorkflows(workflows)
    agent = Agent(
        TestModel(call_tools=['first', 'second']),
        name='parallel-support',
        tools=[first, second],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = FanOutRecordingTaskContext()
    with anyio.fail_after(5):
        pending_result = run_agent.func(context, 'run both')
        assert inspect.isawaitable(pending_result)
        await pending_result

    assert context.concurrency.maximum == 2
    assert context.concurrency.active == 0


async def test_dynamic_tool_discovery_and_call_run_as_render_child_tasks() -> None:
    calls: list[str] = []
    tools = FunctionToolset[None]()

    @tools.tool_plain
    async def dynamic_lookup(query: str) -> str:
        calls.append(query)
        return f'found {query}'

    def resolve_tools(ctx: RunContext[None]) -> FunctionToolset[None]:
        del ctx
        return tools

    workflows = Workflows()
    render_workflows = RenderWorkflows[None](workflows, deps_type=type(None))
    agent = Agent[None, str](
        TestModel(call_tools=['dynamic_lookup']),
        name='dynamic-support',
        deps_type=type(None),
        toolsets=[DynamicToolset(resolve_tools, id='dynamic-tools')],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    result = run_agent.func(context, 'find it')
    assert inspect.isawaitable(result)
    assert isinstance(await result, str)

    assert calls == ['a']
    assert 'dynamic-support__dynamic_toolset__dynamic-tools.get_tools' in context.task_names
    assert 'dynamic-support__dynamic_toolset__dynamic-tools.call_tool' in context.task_names


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_prefixed_dynamic_tool_child_tasks_see_its_retry_count() -> None:
    """A dynamic toolset's child tasks list it under the prefix the run listed it under.

    `ctx.retries` is keyed by the name the model calls the tool by, so a `prepare` that runs in a child task only
    sees `demo_fail`'s failure if the prefix crossed the task boundary with it.

    See https://github.com/pydantic/pydantic-ai/issues/9741.
    """
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(call_while_listed),
        name='prefixed-dynamic-retries',
        deps_type=type(None),
        toolsets=[DynamicToolset[None](lambda ctx: failing_toolset('inner'), id='dynamic').prefixed('demo')],
        capabilities=[runtime],
    )

    assert await run_agent_in_task(agent, runtime, RecordingTaskContext()) == 'No tools left.'


async def test_prefixed_dynamic_tool_child_tasks_keep_context_snapshots() -> None:
    """Under `.prefixed()`, a dynamic toolset's child tasks still answer from the snapshots serialized at dispatch.

    `available_tool_names` and `active_capability_ids` are not `RunContext` fields, so every context copy made inside
    a child task has to keep them: the ones that carry or strip the tool name path, the enqueue guard, the one a tool's
    `prepare` gets, and the ones the inner prefix and rename make before the tool runs.
    """
    reads: list[tuple[str, list[str], int]] = []

    def record(site: str, ctx: RunContext[None]) -> None:
        reads.append((site, sorted(ctx.available_tool_names), len(ctx.active_capability_ids)))

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(call_probe_once),
        name='prefixed-dynamic-snapshots',
        deps_type=type(None),
        toolsets=[DynamicToolset(snapshot_probe_toolset(record), id='dynamic').prefixed('demo')],
        capabilities=[runtime],
    )

    assert (await run_agent_in_task(agent, runtime, RecordingTaskContext()), reads) == snapshot(
        (
            'Done.',
            [
                ('factory', [], 3),
                ('prepare', [], 3),
                ('instructions', [], 3),
                ('factory', ['demo_probe'], 3),
                ('prepare', ['demo_probe'], 3),
                ('validator', ['demo_probe'], 3),
                ('factory', ['demo_probe'], 3),
                ('prepare', ['demo_probe'], 3),
                ('body', ['demo_probe'], 3),
                ('factory', ['demo_probe'], 3),
                ('prepare', ['demo_probe'], 3),
                ('instructions', ['demo_probe'], 3),
            ],
        )
    )


@pytest.mark.parametrize(
    ('rebuilt', 'difference'),
    [
        pytest.param('requires_approval', "`kind` is 'unapproved' rather than 'function'", id='requires_approval'),
        pytest.param('other_arguments', '`parameters_json_schema` differs', id='other_arguments'),
    ],
)
async def test_refuses_dynamic_tool_rebuilt_differently_in_child_task(rebuilt: str, difference: str) -> None:
    """A tool the factory rebuilds differently in the call's child task is refused, not run under the dispatched one.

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

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(model),
        name=f'rebuilt-dynamic-tool-{rebuilt}',
        deps_type=type(None),
        toolsets=[DynamicToolset(refund_toolset, id='refund_toolset')],
        capabilities=[runtime],
    )

    with pytest.raises(UserError) as exc_info:
        await run_agent_in_task(agent, runtime, RecordingTaskContext())
    assert str(exc_info.value) == (
        "Tool 'refund' in dynamic toolset 'refund_toolset' was rebuilt inside the durable unit differently from "
        f'the definition it was discovered with: {difference}. The dynamic toolset function returned a different tool '
        'for the call than at discovery, so the call was refused rather than run under a definition it does not '
        'match. Make the function return the same tool for a given name regardless of call-time context such as '
        '`ctx.usage`, which differs between discovery and the call.'
    )
    assert ran == []


@pytest.mark.parametrize('metadata', [False, True])
async def test_dynamic_tool_cannot_opt_out_of_render_child_task(metadata: bool) -> None:
    tools = FunctionToolset[None]()

    @tools.tool_plain(metadata={'render_workflows': False} if metadata else None)
    async def dynamic_lookup(query: str) -> str:
        return f'found {query}'  # pragma: no cover - rejected before the tool can run

    def resolve_tools(ctx: RunContext[None]) -> FunctionToolset[None]:
        del ctx
        return tools

    workflows = Workflows()
    render_workflows = RenderWorkflows[None](
        workflows,
        deps_type=type(None),
        resolve_tool_options=None if metadata else lambda _operation_id, _tool, _tool_name: False,
    )
    agent = Agent[None, str](
        TestModel(call_tools=['dynamic_lookup']),
        name='dynamic-support',
        deps_type=type(None),
        toolsets=[DynamicToolset(resolve_tools, id='dynamic-tools')],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    pending_result = run_agent.func(RecordingTaskContext(), 'find it')
    assert inspect.isawaitable(pending_result)
    source = "`metadata={'render_workflows': False}`" if metadata else '`resolve_tool_options`'
    with pytest.raises(UserError, match=f'^{re.escape(source)} can be `False` only for function tools'):
        await pending_result


def build_delegating_agent() -> tuple[Agent[None, str], RenderWorkflows[None], Workflows]:
    """A parent that delegates once to a sub-agent carrying its own model.

    The delegate tool lives in a toolset the test names, which is what a durable engine
    needs to register it: task names are persisted workflow identity.
    """
    worker = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('worker result')])),
        name='worker',
        description='Does the work',
    )

    async def delegate_task(ctx: RunContext[None], task: str) -> str:
        # Delegation reads the parent model from the projected run context, so a projection
        # that cannot answer for the model fails the delegation outright.
        assert ctx.model is not None
        return (await worker.run(task)).output

    steps = {'n': 0}

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        steps['n'] += 1
        if steps['n'] == 1:
            args: dict[str, Any] = {'task': 'do it'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('all done')])

    workflows = Workflows()
    render_workflows = RenderWorkflows[None](workflows, deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(parent_model),
        name='support',
        deps_type=type(None),
        toolsets=[FunctionToolset[None]([delegate_task], id='delegates')],
        capabilities=[render_workflows],
    )
    return agent, render_workflows, workflows


async def test_a_named_toolset_registers_its_render_tasks_under_its_id() -> None:
    agent, render_workflows, _ = build_delegating_agent()

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    pending_result = run_agent.func(context, 'go')
    assert inspect.isawaitable(pending_result)
    await pending_result

    # Task names are persisted journal data, so they are pinned here: a rename strands
    # in-flight workflows recorded against the old name. `TaskDefinition.name` is the
    # public observation: Workflows does not expose its registry, and this run dispatches
    # the call as a child task.
    assert 'support__function_toolset__delegates.call_tool' in context.task_names


def test_a_capability_contributing_operations_without_an_id_is_rejected_before_registration() -> None:
    """Core rejects an invalid capability before any queued definitions reach Render."""
    app = RecordingWorkflows()

    with pytest.raises(UserError) as rejection:
        Agent[None, str](
            TestModel(),
            name='support',
            deps_type=type(None),
            capabilities=[RenderWorkflows[None](app, deps_type=type(None)), UnidentifiedAudit()],
        )

    assert str(rejection.value) == (
        "Capability 'UnidentifiedAudit' contributes durable operations and needs an explicit "
        '`id` because persisted operation identity and worker-side recovery must remain stable. '
        "Construct it as `UnidentifiedAudit(id='...')`."
    )
    assert app.registered_task_names == []


async def test_the_same_capability_with_an_id_registers_and_runs_its_operation_task() -> None:
    """The control for the rejection above: the spy does see registration when one happens.

    The `id` is the only difference from the rejected capability, so the operation is also run
    once, through an entry point registered with the app's own decorator rather than the
    capability's, to show the recorded task is the one that carries it.
    """
    app = RecordingWorkflows()
    render_workflows = RenderWorkflows[None](app, deps_type=type(None))
    audit = IdentifiedAudit()
    agent = Agent[None, str](
        TestModel(),
        name='support',
        deps_type=type(None),
        capabilities=[render_workflows, audit],
    )

    @agent.instructions
    async def audited_instructions(ctx: RunContext[None]) -> str:
        return await audit.record(ctx, 'hello')

    @app.task
    async def entry_point(ctx: TaskContext) -> str:
        with render_workflows.activate(ctx):
            return (await agent.run('go')).output

    assert 'support__capability__audit.record' in app.registered_task_names
    assert 'support__model.request' in app.registered_task_names
    assert 'entry_point' in app.registered_task_names

    context = RecordingTaskContext()
    with anyio.fail_after(5):
        pending = entry_point.func(context)
        assert inspect.isawaitable(pending)
        assert isinstance(await pending, str)

    assert 'support__capability__audit.record' in context.task_names


def test_two_render_workflows_capabilities_sharing_one_app_are_rejected() -> None:
    workflows = RecordingWorkflows()

    with pytest.raises(UserError, match='only one durable execution engine'):
        Agent(
            TestModel(),
            name='support',
            capabilities=[RenderWorkflows(workflows), RenderWorkflows(workflows)],
        )

    assert workflows.registered_task_names == []


def test_two_render_workflows_capabilities_for_different_apps_are_rejected() -> None:
    apps = [RecordingWorkflows(), RecordingWorkflows()]
    with pytest.raises(UserError, match='only one durable execution engine'):
        Agent(
            TestModel(),
            name='support',
            capabilities=[RenderWorkflows(app) for app in apps],
        )
    assert all(app.registered_task_names == [] for app in apps)


async def test_delegation_to_a_sub_agent_with_its_own_model_runs_in_a_render_task() -> None:
    agent, render_workflows, _ = build_delegating_agent()

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    pending_result = run_agent.func(context, 'go')
    assert inspect.isawaitable(pending_result)
    result = await pending_result

    # The delegate tool runs inside a child task, against a projection of the parent's run
    # context. Delegation reads the parent model from it, so a projection that cannot answer
    # for the model fails the delegation outright.
    assert result == 'all done'
    assert context.task_names.count('support__function_toolset__delegates.call_tool') == 1


async def test_a_tool_in_a_child_task_reads_the_run_model_from_its_own_process() -> None:
    model = TestModel(call_tools=['inspect_model'])
    seen: list[object] = []

    async def inspect_model(ctx: RunContext[None]) -> str:
        seen.append(ctx.model)
        return 'noted'

    workflows = Workflows()
    render_workflows = RenderWorkflows[None](workflows, deps_type=type(None))
    agent = Agent[None, str](
        model,
        name='support',
        deps_type=type(None),
        tools=[inspect_model],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    pending_result = run_agent.func(RecordingTaskContext(), 'look')
    assert inspect.isawaitable(pending_result)
    await pending_result

    # The model instance itself never crossed the boundary: the child task resolved the run's
    # model id against the registry the agent module built in this process. It is the plain
    # model, not the durable wrapper the workflow side holds, so the tool's own model calls
    # stay inside the task it is already running in.
    assert seen == [model]


async def test_mcp_tool_cannot_opt_out_of_render_child_task() -> None:
    toolset, _calls = mcp_toolset()
    workflows = Workflows()
    render_workflows = RenderWorkflows[None](
        workflows,
        deps_type=type(None),
        resolve_tool_options=lambda _operation_id, _tool, _tool_name: False,
    )
    agent = Agent[None, str](
        TestModel(call_tools=['remote_lookup']),
        name='mcp-support',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    pending_result = run_agent.func(RecordingTaskContext(), 'find it')
    assert inspect.isawaitable(pending_result)
    with pytest.raises(UserError, match='only for function tools'):
        await pending_result


async def test_mcp_tool_discovery_and_call_run_as_render_child_tasks() -> None:
    toolset, calls = mcp_toolset()
    workflows = Workflows()
    render_workflows = RenderWorkflows[None](workflows, deps_type=type(None))
    agent = Agent[None, str](
        TestModel(call_tools=['remote_lookup']),
        name='mcp-support',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    pending = run_agent.func(context, 'find it')
    assert inspect.isawaitable(pending)
    assert isinstance(await pending, str)

    assert calls == [('remote_lookup', {'query': 'a'})]
    assert 'mcp-support__mcp_server__remote-tools.get_tools' in context.task_names
    assert 'mcp-support__mcp_server__remote-tools.call_tool' in context.task_names


async def test_mcp_app_tool_input_crosses_into_its_render_child_task() -> None:
    if not mcp_dependency_installed():
        pytest.skip('mcp not installed')  # pragma: no cover - optional local dependency guard
    from tests.durable_exec.mcp_app_scenario import mcp_app_model, mcp_app_toolset

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        mcp_app_model(), name='mcp_app', deps_type=type(None), toolsets=[mcp_app_toolset()], capabilities=[runtime]
    )
    context = RecordingTaskContext()

    assert await run_agent_in_task(agent, runtime, context) == "{'city': 'a'}"
    assert 'mcp_app__mcp_server__app.call_tool' in context.task_names


async def test_event_stream_handler_and_buffered_stream_run_as_render_child_tasks() -> None:
    seen: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        del ctx
        async for event in stream:
            seen.append(event)

    workflows = Workflows()
    render_workflows = RenderWorkflows[None](
        workflows,
        deps_type=type(None),
        event_stream_handler=handler,
    )
    agent = Agent[None, str](
        TestModel(call_tools=['streamed_lookup']),
        name='streaming-support',
        deps_type=type(None),
        capabilities=[render_workflows],
    )

    @agent.tool_plain
    async def streamed_lookup() -> str:
        return 'streamed result'

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    pending = run_agent.func(context, 'stream it')
    assert inspect.isawaitable(pending)
    assert isinstance(await pending, str)

    assert any(isinstance(event, FunctionToolResultEvent) for event in seen)
    assert any(isinstance(event, FinalResultEvent) for event in seen)
    assert 'streaming-support__model.request_stream' in context.task_names
    assert 'streaming-support__event_stream_handler' in context.task_names


async def test_cancelling_a_suspended_response_runs_cleanup_as_a_render_child_task() -> None:
    suspended = anyio.Event()
    model = SuspendedModel(suspended)
    workflows = Workflows()
    render_workflows = RenderWorkflows[None](workflows, deps_type=type(None))
    agent = Agent[None, str](
        model,
        name='cancellable-support',
        deps_type=type(None),
        capabilities=[render_workflows],
    )

    @render_workflows.task
    async def run_agent(ctx: TaskContext, prompt: str) -> str:
        del ctx
        return (await agent.run(prompt)).output

    context = RecordingTaskContext()
    pending = run_agent.func(context, 'start it')
    assert inspect.isawaitable(pending)
    # Both waits are open-ended: a regression that never suspends, or one whose cancellation
    # never settles, would otherwise hang the suite instead of failing this test.
    with anyio.fail_after(5):
        run_task = asyncio.ensure_future(pending)
        await suspended.wait()
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    assert [response.provider_response_id for response in model.cancelled] == ['job-123']
    assert 'cancellable-support__model.cancel_suspended_response' in context.task_names


async def test_explicit_overflow_reader_opt_out_reads_the_parent_tasks_spill(tmp_path: Path) -> None:
    """The remote tool's oversized output is stored and read back inside the parent."""
    payload = 'header\n' + 'large document contents ' * 30 + '\nlast line'

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not parts:
            return ModelResponse(parts=[ToolCallPart('large_document', {}, tool_call_id='document')])
        last = parts[-1]
        if last.tool_name == 'large_document':
            handle = _TOOL_METADATA.validate_python(last.metadata)['overflow_handle']
            assert isinstance(handle, str)
            return ModelResponse(parts=[ToolCallPart('read_tool_result', {'handle': handle}, tool_call_id='read')])
        assert last.tool_name == 'read_tool_result'
        assert isinstance(last.content, str)
        assert payload in last.content
        return ModelResponse(parts=[TextPart('read the full document')])

    app = RecordingWorkflows()
    runtime = RenderWorkflows[None](
        app,
        resolve_tool_options=lambda _operation, _tool, name: False if name == 'read_tool_result' else None,
    )
    agent = Agent[None, str](
        FunctionModel(model),
        name='overflow-reader',
        deps_type=type(None),
        capabilities=[
            ToolOutputLimits(
                bands=[Band(over=20, action=Spill(preview_chars=10))], store=LocalFileOverflowStore(tmp_path)
            ),
            runtime,
        ],
    )

    @agent.tool_plain
    def large_document() -> str:
        return payload

    context = RecordingTaskContext()
    assert await run_agent_in_task(agent, runtime, context) == 'read the full document'
    assert 'overflow-reader__function_toolset__<agent>.call_tool' in context.task_names
    assert not [name for name in context.task_names if '__function_toolset__tool_output_limits' in name]


async def test_synchronous_entry_task_activates_and_resets_context() -> None:
    runtime = RenderWorkflows[None](Workflows())
    context = RecordingTaskContext()

    @runtime.task
    def entry(ctx: TaskContext, value: int) -> int:
        assert runtime.current_task_context is ctx
        assert ctx.metadata == TaskRunMetadata()
        return value + 1

    assert await context.run(entry, 4) == 5
    assert runtime.current_task_context is None


async def test_realtime_session_is_rejected_inside_a_workflow() -> None:
    # Refused before the realtime model is resolved, so the provider is never contacted.
    agent, render_workflows, _ = build_agent()
    with render_workflows.activate(RecordingTaskContext()):
        with pytest.raises(UserError, match='Realtime sessions cannot run in Render Workflows workflow code'):
            async with agent.realtime('openai:gpt-realtime').session():
                pass  # pragma: no cover


def test_binding_an_agent_inside_a_workflow_is_rejected() -> None:
    runtime = RenderWorkflows[None](Workflows())
    with runtime.activate(RecordingTaskContext()), pytest.raises(UserError, match='constructed outside'):
        Agent(TestModel(), deps_type=type(None), capabilities=[runtime])


def test_engine_spec_declares_how_workflow_code_runs() -> None:
    """Workflow code doesn't replay and runs on an ordinary loop.

    Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
    """
    spec = RenderWorkflows.engine_spec
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (False, True)


def test_unbound_backend_has_an_actionable_error() -> None:
    with pytest.raises(UserError, match='must be bound'):
        RenderWorkflows[None](Workflows()).get_durable_operation_backend()


async def test_run_side_is_refused_in_a_tool_task_before_any_request() -> None:
    """Not a VCR test: local models and task context, to count the sends the refused side run makes."""
    sends: list[str] = []

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sends.append('child')
        return ModelResponse(parts=[TextPart('ok')])

    child = Agent(FunctionModel(child_model))

    async def ask(ctx: RunContext[None]) -> str:
        return (await child.run_side(ctx, 'question')).output

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](TestModel(), name='run_side', deps_type=type(None), tools=[ask], capabilities=[runtime])

    with runtime.activate(RecordingTaskContext()):
        with pytest.raises(UserError, match="`run_side` can't be used inside a durable unit"):
            await agent.run('go')
    assert sends == []
