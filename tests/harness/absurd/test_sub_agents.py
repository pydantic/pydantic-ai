"""`SubAgents` under `AbsurdDurability`: a delegation is checkpointed, and a retry reuses it."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from ...conftest import try_import
from ..sub_agents._delegation import delegate_each, delegate_once, worker

with try_import() as imports_successful:
    from absurd_sdk import AsyncAbsurd

    from pydantic_ai_harness.absurd import AbsurdDurability

    from ._task import checkpoints, reenter_running_task, running_task_context

pytestmark = pytest.mark.skipif(not imports_successful(), reason='absurd-sdk not installed')


async def test_delegation_runs_in_a_step(absurd: AsyncAbsurd) -> None:
    calls: list[str] = []
    agent = Agent(
        delegate_once('worker', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None), AbsurdDurability[None]()],
    )

    async with running_task_context(absurd) as ctx:
        assert (await agent.run('go')).output == 'lead got: from the worker'
    assert list(await checkpoints(absurd, ctx.task_id)) == [
        'lead__model.request',
        'lead__function_toolset__sub_agents.call_tool:delegate_task',
        'lead__model.request#2',
    ]

    calls.clear()
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'lead got: from the worker'
    assert calls == []


async def test_delegation_to_self_replays_the_child_requests(absurd: AsyncAbsurd) -> None:
    """The child's requests are steps of the task, not nested in the delegation's, so a retry replays them in order."""
    calls: list[str] = []
    agent = Agent(
        delegate_once('self', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](include_self=True, agent_folders=None), AbsurdDurability[None]()],
    )

    async with running_task_context(absurd) as ctx:
        assert (await agent.run('go')).output == 'lead got: from the child'
    assert list(await checkpoints(absurd, ctx.task_id)) == [
        'lead__model.request',
        'lead__model.request#2',
        'lead__model.request#3',
    ]

    calls.clear()
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'lead got: from the child'
    assert calls == []


async def test_delegation_to_self_alongside_other_agents(absurd: AsyncAbsurd) -> None:
    """With `include_self=True` next to other delegates, `worker` checkpoints in `delegate` and `self` runs in the task."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'self'), calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], include_self=True, agent_folders=None),
            AbsurdDurability[None](),
        ],
    )

    async with running_task_context(absurd) as ctx:
        assert (await agent.run('go')).output == 'lead got: from the worker, from the child'
    assert list(await checkpoints(absurd, ctx.task_id)) == [
        'lead__model.request',
        'lead__capability__sub_agents.delegate',
        'lead__model.request#2',
        'lead__model.request#3',
        'lead__model.request#4',
    ]
    assert calls == ['lead', 'worker', 'lead', 'child', 'lead']

    calls.clear()
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'lead got: from the worker, from the child'
    assert calls == []
