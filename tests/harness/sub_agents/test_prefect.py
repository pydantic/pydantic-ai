"""`SubAgents` under `PrefectDurability`: where a delegation's model requests run."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents
from tests.conftest import try_import

from ._delegation import delegating

with try_import() as imports_successful:
    from prefect import flow
    from prefect.context import TaskRunContext

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


def nesting(agent_name: str, calls: list[str], nested: list[bool]) -> FunctionModel:
    """`delegate_once(agent_name, calls)`, appending whether each request runs in a task nested in another to `nested`."""
    respond = delegating(agent_name, calls)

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
