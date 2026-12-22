"""`SubAgents` under `PGTaskDurability`: a delegation is checkpointed, and a retry reuses it."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from ...conftest import try_import
from ..sub_agents._delegation import delegate_each, delegate_once, worker

with try_import() as imports_successful:
    from pydantic_ai_harness.pgtask import PGTaskDurability

    from ._task import PGTaskDatabase, checkpoints, run_in_task

pytestmark = pytest.mark.skipif(not imports_successful(), reason='pgtask not installed')


async def test_delegation_runs_in_a_step(pgtask_db: PGTaskDatabase) -> None:
    calls: list[str] = []
    agent = Agent(
        delegate_once('worker', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None), PGTaskDurability[None]()],
    )
    attempts: list[tuple[str, list[str]]] = []

    async def body(attempt: int) -> None:
        calls.clear()
        attempts.append(((await agent.run('go')).output, list(calls)))

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert attempts == [('lead got: from the worker', ['lead', 'worker', 'lead']), ('lead got: from the worker', [])]
    assert list(await checkpoints(pgtask_db, task_id)) == [
        ('pydantic_ai:patch:pydantic_ai:unit_usage', 0),
        ('lead__model.request', 0),
        ('lead__function_toolset__sub_agents.call_tool:delegate_task', 0),
        ('lead__model.request', 1),
    ]


async def test_delegation_to_self_replays_the_child_requests(pgtask_db: PGTaskDatabase) -> None:
    """The child's requests are steps of the task, not nested in the delegation's, so a retry replays them in order."""
    calls: list[str] = []
    agent = Agent(
        delegate_once('self', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](include_self=True, agent_folders=None), PGTaskDurability[None]()],
    )
    attempts: list[tuple[str, list[str]]] = []

    async def body(attempt: int) -> None:
        calls.clear()
        attempts.append(((await agent.run('go')).output, list(calls)))

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert attempts == [('lead got: from the child', ['lead', 'child', 'lead']), ('lead got: from the child', [])]
    assert list(await checkpoints(pgtask_db, task_id)) == [
        ('pydantic_ai:patch:pydantic_ai:unit_usage', 0),
        ('lead__model.request', 0),
        ('lead__model.request', 1),
        ('lead__model.request', 2),
    ]


async def test_delegation_to_self_alongside_other_agents(pgtask_db: PGTaskDatabase) -> None:
    """With `include_self=True` next to other delegates, `worker` checkpoints in `delegate` and `self` runs in the task."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'self'), calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], include_self=True, agent_folders=None),
            PGTaskDurability[None](),
        ],
    )
    attempts: list[tuple[str, list[str]]] = []

    async def body(attempt: int) -> None:
        calls.clear()
        attempts.append(((await agent.run('go')).output, list(calls)))

    task_id = await run_in_task(pgtask_db, body, attempts=2)

    assert attempts == [
        ('lead got: from the worker, from the child', ['lead', 'worker', 'lead', 'child', 'lead']),
        ('lead got: from the worker, from the child', []),
    ]
    assert list(await checkpoints(pgtask_db, task_id)) == [
        ('pydantic_ai:patch:pydantic_ai:unit_usage', 0),
        ('lead__model.request', 0),
        ('lead__capability__sub_agents.delegate', 0),
        ('lead__model.request', 1),
        ('lead__model.request', 2),
        ('lead__model.request', 3),
    ]
