"""`SubAgents` under `PrefectDurability`: where a delegation's model requests run."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents
from tests.conftest import try_import

from ._delegation import budgeted_children, delegate_in_parallel, delegating_each, meeting_children

with try_import() as imports_successful:
    from prefect import flow
    from prefect.context import TaskRunContext

    from pydantic_ai.durable_exec.prefect import PrefectDurability, TaskConfig

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


def nesting(agent_names: str | Sequence[str], calls: list[str], nested: list[bool]) -> FunctionModel:
    """`delegate_each(agent_names, calls)`, appending whether each request runs in a task nested in another to `nested`."""
    names = (agent_names,) if isinstance(agent_names, str) else agent_names
    respond = delegating_each(names, calls)

    def recording(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        context = TaskRunContext.get()
        assert context is not None, 'a model request runs in a task'
        nested.append('__parents__' in context.task_run.task_inputs)
        return respond(messages, info)

    return FunctionModel(recording)


async def test_delegation_runs_in_a_task(prefect_test_server: None) -> None:
    """`delegate_task` runs in a task of its own, so a plain delegate's request is made inside it."""
    calls: list[str] = []
    nested: list[bool] = []
    worker_tasks: list[str | None] = []

    def work(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        context = TaskRunContext.get()
        worker_tasks.append(context.task.name if context is not None else None)
        return ModelResponse(parts=[TextPart('from the worker')])

    worker = Agent(FunctionModel(work), name='worker')
    agent = Agent(
        nesting('worker', calls, nested),
        name='subagents_prefect_plain',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(worker)], agent_folders=None), PrefectDurability[None]()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('go')).output

    assert await run() == 'lead got: from the worker'
    assert calls == ['lead', 'lead']
    assert nested == [False, False]
    assert worker_tasks == ['Call Tool: delegate_task']


async def test_delegation_to_self_runs_the_child_requests_in_the_flow(prefect_test_server: None) -> None:
    """The delegate tool runs in the flow, so the child's requests are tasks of the flow, not nested in a task."""
    calls: list[str] = []
    nested: list[bool] = []
    agent = Agent(
        nesting('self', calls, nested),
        name='subagents_prefect_self',
        deps_type=type(None),
        capabilities=[SubAgents[None](include_self=True, agent_folders=None), PrefectDurability[None]()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('go')).output

    assert await run() == 'lead got: from the child'
    assert calls == ['lead', 'child', 'lead']
    assert nested == [False, False, False]


async def test_delegation_to_self_alongside_other_agents(prefect_test_server: None) -> None:
    """With `include_self=True` next to other delegates, `worker` runs in the `delegate` task and `self` in the flow."""
    calls: list[str] = []
    nested: list[bool] = []
    worker_tasks: list[str | None] = []

    def work(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        context = TaskRunContext.get()
        worker_tasks.append(context.task.name if context is not None else None)
        return ModelResponse(parts=[TextPart('from the worker')])

    worker = Agent(FunctionModel(work), name='worker')
    agent = Agent(
        nesting(('worker', 'self'), calls, nested),
        name='subagents_prefect_mixed',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker)], include_self=True, agent_folders=None),
            PrefectDurability[None](),
        ],
    )

    @flow
    async def run() -> str:
        return (await agent.run('go')).output

    assert await run() == 'lead got: from the worker, from the child'
    assert calls == ['lead', 'lead', 'child', 'lead']
    assert nested == [False, False, False, False]
    assert worker_tasks == ['Capability: sub_agents.delegate']


async def test_a_flow_retry_refunds_max_calls_as_the_original_run_did(prefect_test_server: None) -> None:
    """A delegation the tool refused gives its `max_calls` slot back on a flow retry too.

    The retry returns the delegate task's cached result without running the tool again, and the refund is decided
    from that result, so the next delegation runs on both attempts rather than hitting the budget on the retry.
    """
    worker_calls: list[None] = []

    def work(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        worker_calls.append(None)
        return ModelResponse(parts=[TextPart('from the worker')])

    def lead(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            refused = {'agent_name': 'worker', 'task': 'Work elsewhere', 'working_directory': 'elsewhere'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', refused, tool_call_id='refused')])
        if len(returns) < 3:
            task = {'agent_name': 'worker', 'task': f'Work on part {len(returns)}'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', task, tool_call_id=f'part-{len(returns)}')])
        return ModelResponse(parts=[TextPart(' | '.join(part.model_response_str() for part in returns))])

    agent = Agent(
        FunctionModel(lead),
        name='subagents_prefect_max_calls_retry',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(Agent(FunctionModel(work), name='worker'), max_calls=1)]),
            PrefectDurability[None](),
        ],
    )
    outputs: list[str] = []

    @flow(retries=1)
    async def run() -> None:
        outputs.append((await agent.run('go')).output)
        if len(outputs) == 1:
            raise RuntimeError('retry after the run')

    await run()
    refused = '{"error":"`working_directory` requires `SubAgents(workspace_resolver=...)`."}'
    exhausted = (
        "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence and "
        "choose the next action; do not delegate to 'worker' again."
    )
    assert outputs == [f'{refused} | from the worker | {exhausted}'] * 2
    # The retry reused the delegation's cached result.
    assert len(worker_calls) == 1


async def test_parallel_unmanaged_children_stay_within_their_tool_call_budgets(
    prefect_test_server: None,
) -> None:
    """Parallel unmanaged children each run their one call within their own `tool_calls_limit`.

    Unmanaged: Prefect refuses `task_control`, as it doesn't run tools in workflow code.
    """
    works: list[str] = []
    agent = Agent(
        delegate_in_parallel('worker', 2),
        name='subagents_prefect_budgeted_children',
        deps_type=type(None),
        capabilities=[budgeted_children(works, managed=False), PrefectDurability[None]()],
    )

    @flow
    async def run() -> str:
        return (await agent.run('go')).output

    output = await run()
    assert output.count('worked') == 2
    assert works == ['work', 'work']


async def test_separate_budget_siblings_in_their_own_tasks_share_the_parent_limit(prefect_test_server: None) -> None:
    """Delegations that run in separate tasks still count each other's usage against the parent's limits."""
    child_requests: list[None] = []
    unpersisted = TaskConfig(persist_result=False)
    agent = Agent(
        delegate_in_parallel('worker', 2),
        name='subagents_prefect_sibling_limit',
        deps_type=type(None),
        capabilities=[
            meeting_children(child_requests),
            # Nothing here reads a stored result. The run cancels a sibling still in flight, and cancelling a task while
            # `anyio.open_file` opens Prefect's result file leaves the file open.
            PrefectDurability[None](model_task_config=unpersisted, tool_task_config=unpersisted),
        ],
    )

    @flow(name='subagents_prefect_sibling_limit')
    async def delegating() -> str:
        return (await agent.run('go', usage_limits=UsageLimits(request_limit=3))).output

    with pytest.raises(UsageLimitExceeded, match='request_limit of 3'):
        await delegating()
    # The parent made one request, so the limit has room for one each; the second of either would pass it.
    assert len(child_requests) == 2
