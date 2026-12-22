"""`SubAgents` under `AWSLambdaDurability`: a delegation is checkpointed, and a resumed execution reuses it."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from ..sub_agents._delegation import delegate_each, delegate_once, worker
from .conftest import FakeDurableContext


def test_delegation_runs_in_a_step() -> None:
    calls: list[str] = []
    agent = Agent(
        delegate_once('worker', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None),
            AWSLambdaDurability[None](),
        ],
    )
    first = FakeDurableContext()

    assert run_durable(lambda: agent.run('go'), context=first).output == 'lead got: from the worker'
    assert first.step_names == [
        'pydantic_ai:patch:pydantic_ai:unit_usage',
        'lead__model.request',
        'lead__function_toolset__sub_agents.call_tool:delegate_task',
        'lead__model.request',
    ]

    calls.clear()
    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'lead got: from the worker'
    assert resumed.invoked == []
    assert calls == []


def test_delegation_to_self_checkpoints_the_child_requests() -> None:
    """The delegate tool runs in the handler, so the child's requests are steps of their own, not nested in one."""
    calls: list[str] = []
    agent = Agent(
        delegate_once('self', calls),
        name='lead',
        deps_type=type(None),
        capabilities=[SubAgents[None](include_self=True, agent_folders=None), AWSLambdaDurability[None]()],
    )
    first = FakeDurableContext()

    assert run_durable(lambda: agent.run('go'), context=first).output == 'lead got: from the child'
    assert first.step_names == ['pydantic_ai:patch:pydantic_ai:unit_usage'] + ['lead__model.request'] * 3
    assert calls == ['lead', 'child', 'lead']

    calls.clear()
    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'lead got: from the child'
    assert resumed.invoked == []
    assert calls == []


def test_delegation_to_self_alongside_other_agents() -> None:
    """With `include_self=True` next to other delegates, `worker` runs in the `delegate` step and `self` in the handler."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'self'), calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], include_self=True, agent_folders=None),
            AWSLambdaDurability[None](),
        ],
    )
    first = FakeDurableContext()

    assert run_durable(lambda: agent.run('go'), context=first).output == 'lead got: from the worker, from the child'
    assert first.step_names == [
        'pydantic_ai:patch:pydantic_ai:unit_usage',
        'lead__model.request',
        'lead__capability__sub_agents.delegate',
        'lead__model.request',
        'lead__model.request',
        'lead__model.request',
    ]
    assert calls == ['lead', 'worker', 'lead', 'child', 'lead']

    calls.clear()
    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'lead got: from the worker, from the child'
    assert resumed.invoked == []
    assert calls == []
