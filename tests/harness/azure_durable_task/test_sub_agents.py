"""`SubAgents` under `AzureDurableTaskDurability`: a delegation runs as activities the orchestration replays."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from ...conftest import try_import
from ..sub_agents._delegation import delegate_each, delegate_once, worker

with try_import() as imports_successful:
    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

    from .worker import InMemoryWorker, registered_agent, run_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


def test_delegation_runs_in_an_activity(durable_worker: InMemoryWorker) -> None:
    calls: list[str] = []
    agent = Agent(
        delegate_once('worker', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None),
            AzureDurableTaskDurability[None](),
        ],
    )

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'go', deps=None).output == 'lead got: from the worker'
    assert durable_worker.activity_calls == [
        'lead__model.request',
        'lead__function_toolset__sub_agents.call_tool',
        'lead__model.request',
    ]
    # The orchestration replays after each activity without making a request again.
    assert calls == ['lead', 'worker', 'lead']


def test_delegation_to_self_runs_the_child_requests_as_activities(durable_worker: InMemoryWorker) -> None:
    """The delegate tool runs in the orchestration, so the child's requests are activities, with no `ctx.model` needed."""
    calls: list[str] = []
    agent = Agent(
        delegate_once('self', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](include_self=True, agent_folders=None), AzureDurableTaskDurability[None]()],
    )

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'go', deps=None).output == 'lead got: from the child'
    assert durable_worker.activity_calls == ['lead__model.request'] * 3
    assert calls == ['lead', 'child', 'lead']


def test_delegation_to_self_alongside_other_agents(durable_worker: InMemoryWorker) -> None:
    """With `include_self=True` next to other delegates, `worker` runs in the `delegate` activity and `self` in the orchestration."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'self'), calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], include_self=True, agent_folders=None),
            AzureDurableTaskDurability[None](),
        ],
    )

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'go', deps=None).output == 'lead got: from the worker, from the child'
    assert durable_worker.activity_calls == [
        'lead__model.request',
        'lead__capability__sub_agents.delegate',
        'lead__model.request',
        'lead__model.request',
        'lead__model.request',
    ]
    assert calls == ['lead', 'worker', 'lead', 'child', 'lead']
