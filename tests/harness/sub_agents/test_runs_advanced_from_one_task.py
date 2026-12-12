"""`SubAgents` with task control, for two runs opened with `agent.iter()` in one task and advanced in turn.

Each step of each run applies the values its own `wrap_run` set, so a task a run delegates belongs to that run: its
events reach that run's listeners, its report reaches that run's model, and that run waits for it before it ends.
"""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents, TaskControl
from tests.harness.sub_agents._lockstep import TaskEvents, delegating_parent, run_in_lockstep


class TestSubAgents:
    async def test_each_run_gets_its_own_tasks_when_two_runs_are_advanced_from_one_task(self):
        child = Agent(TestModel(call_tools=[], custom_output_text='findings for a'), name='researcher', description='R')
        events = TaskEvents()
        parent = Agent(
            delegating_parent(background=True),
            deps_type=str,
            capabilities=[SubAgents(agents=[SubAgent(child, name='researcher')], task_control=TaskControl()), events],
        )

        result_a, result_b = await run_in_lockstep(parent)

        # Run `prompt-a` waited for its background task and got its report; `prompt-b` got nothing of it.
        assert (result_a.output, result_b.output) == ('reported=True', 'reported=False')
        assert {deps for deps, _ in events.seen} == {'A'}
        assert {'sub_agents.task_backgrounded', 'sub_agents.task_completed'} <= {kind for _, kind in events.seen}
