"""`SubAgents` under `AbsurdDurability`: a delegation is checkpointed, and a retry reuses it."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from ...conftest import try_import
from ..sub_agents._delegation import delegate_each, delegate_once, delegating_each, worker

with try_import() as imports_successful:
    from absurd_sdk import AsyncAbsurd

    from pydantic_ai_harness.absurd import AbsurdDurability

    from ._task import checkpoints, reenter_running_task, running_task_context, tool_result

pytestmark = pytest.mark.skipif(not imports_successful(), reason='absurd-sdk not installed')

_REFUSAL_PATCH = 'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'
"""The run-level patch that moves over-budget refusal into the run's own code."""


def _before_the_refusal_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the over-budget refusal's patch `False` without recording it, as the code before the patch did.

    Answered where the engine answers, so the run's early ask and `SubAgents`' own read agree. Other patches go through.
    """
    patched = AbsurdDurability._patched  # pyright: ignore[reportPrivateUsage]

    async def before(self: AbsurdDurability[object], patch_id: str) -> bool:
        return False if patch_id == _REFUSAL_PATCH else await patched(self, patch_id)

    monkeypatch.setattr(AbsurdDurability, '_patched', before)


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
        'pydantic_ai:patch:pydantic_ai:unit_usage',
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
        'pydantic_ai:patch:pydantic_ai:unit_usage',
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
        'pydantic_ai:patch:pydantic_ai:unit_usage',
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


async def test_over_budget_refusal_replays_on_the_path_the_task_was_recorded_on(
    absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task recorded before the refusal patch keeps refusing inside the delegate's unit; a new one refuses in the run.

    Before the patch nothing asked the replay patch, so no marker was recorded and the over-budget call ran a unit that
    returned the refusal. Answering `False` without recording a marker records the same task. Replaying it under the
    patch finds its checkpoints ahead, so it records `False` and keeps that path.
    """
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'worker'), calls),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls), max_calls=1)], agent_folders=None),
            AbsurdDurability[None](),
        ],
    )
    unit = 'lead__function_toolset__sub_agents.call_tool:delegate_task'
    old_path = [
        'pydantic_ai:patch:pydantic_ai:unit_usage',
        'lead__model.request',
        unit,
        'lead__model.request#2',
        f'{unit}#2',
        'lead__model.request#3',
    ]
    marker = f'pydantic_ai:patch:{_REFUSAL_PATCH}'
    unit_marker = 'pydantic_ai:patch:pydantic_ai:unit_usage'

    with monkeypatch.context() as before:
        _before_the_refusal_patch(before)
        async with running_task_context(absurd, 'old', max_attempts=3) as old:
            output = (await agent.run('go')).output
    assert 'exhausted for this run' in output
    assert list(await checkpoints(absurd, old.task_id)) == old_path
    assert calls == ['lead', 'worker', 'lead', 'lead']

    calls.clear()
    async with reenter_running_task(absurd, old.task_id):
        assert (await agent.run('go')).output == output
    assert calls == []
    replayed = await checkpoints(absurd, old.task_id)
    assert replayed[marker] is False
    assert [name for name in replayed if name not in (marker, unit_marker)] == old_path[1:]

    async with running_task_context(absurd, 'new') as new:
        assert (await agent.run('go')).output == output
    stored = await checkpoints(absurd, new.task_id)
    assert stored[marker] is True
    assert [name for name in stored if name not in (marker, unit_marker)] == [
        'lead__model.request',
        unit,
        'lead__model.request#2',
        'lead__model.request#3',
    ]


async def test_over_budget_call_after_the_upgrade_refuses_in_its_own_unit_on_the_old_path(
    absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task recorded before the patch up to its first delegation, resumed after, refuses the next one in a unit.

    The resumed attempt finds the task's checkpoints ahead, so the run answers `False` for its whole life, and the live
    over-budget call is refused inside the delegate's unit rather than in the run's own code, which would record
    nothing and change the steps its next retry replays.
    """
    calls: list[str] = []
    respond = delegating_each(('worker', 'worker'), calls)
    crash = True

    def interrupted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if crash and any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            raise RuntimeError('worker lost')
        return respond(messages, info)

    agent = Agent(
        FunctionModel(interrupted),
        name='lead',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls), max_calls=1)], agent_folders=None),
            AbsurdDurability[None](),
        ],
    )
    unit = 'lead__function_toolset__sub_agents.call_tool:delegate_task'
    marker = f'pydantic_ai:patch:{_REFUSAL_PATCH}'
    unit_marker = 'pydantic_ai:patch:pydantic_ai:unit_usage'

    with monkeypatch.context() as before:
        _before_the_refusal_patch(before)
        async with running_task_context(absurd, 'old', max_attempts=3) as old:
            with pytest.raises(RuntimeError, match='worker lost'):
                await agent.run('go')
    assert list(await checkpoints(absurd, old.task_id)) == [
        'pydantic_ai:patch:pydantic_ai:unit_usage',
        'lead__model.request',
        unit,
    ]
    assert calls == ['lead', 'worker']

    calls.clear()
    crash = False
    async with reenter_running_task(absurd, old.task_id):
        output = (await agent.run('go')).output
    assert 'exhausted for this run' in output
    assert calls == ['lead', 'lead']
    stored = await checkpoints(absurd, old.task_id)
    assert stored[marker] is False
    assert [name for name in stored if name not in (marker, unit_marker)] == [
        'lead__model.request',
        unit,
        'lead__model.request#2',
        f'{unit}#2',
        'lead__model.request#3',
    ]
    assert 'exhausted for this run' in str(tool_result(stored[f'{unit}#2']))
