"""Temporal histories of runs whose model left out `*args`, recorded with an earlier release's code.

`test_var_args_patch.py` replays them with the current code. Regenerate them only from a checkout of the code they
should stand for, with `python -m tests.durable_exec.temporal.main_recorded_var_args` and that checkout's
`pydantic_ai_slim` and `pydantic_graph` on `PYTHONPATH`, and say in the commit which commit they were recorded at.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

import pydantic_ai
from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability

from ..var_args_scenarios import SCENARIOS, Outcome, outcome, scenario_agent

HISTORIES = Path(__file__).parent / 'histories'
IDENTITY = 'var-args-recorder'

agents = {
    scenario: scenario_agent(
        scenario,
        f'temporal_var_args_{scenario}',
        TemporalDurability[None](
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    )
    for scenario in SCENARIOS
}
outcomes: list[Outcome] = []
"""What each workflow run ended with, which a replay doesn't otherwise report. Needs an unsandboxed runner."""


@workflow.defn
class VarArgsWorkflow:
    @workflow.run
    async def run(self, scenario: str) -> str:
        ended = outcome(await agents[scenario].run('go'))
        outcomes.append(ended)
        return ended.output


def history_path(scenario: str) -> Path:
    return HISTORIES / f'main_recorded_var_args_{scenario}.json'


def workflow_id(scenario: str) -> str:
    return f'main-recorded-var-args-{scenario}'


async def _record() -> None:  # pragma: no cover
    """Run each workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from tests.temporal_utils import temporal_dev_server_cache_dir

    print(pydantic_ai.__file__)
    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir(), identity=IDENTITY
    ) as env:
        async with Worker(
            env.client,
            task_queue='var-args',
            identity=IDENTITY,
            workflows=[VarArgsWorkflow],
            plugins=[AgentPlugin(agent) for agent in agents.values()],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            for scenario in SCENARIOS:
                handle = await env.client.start_workflow(
                    VarArgsWorkflow.run, scenario, id=workflow_id(scenario), task_queue='var-args'
                )
                await handle.result()
                print(scenario, outcomes[-1])
                history_path(scenario).write_text((await handle.fetch_history()).to_json())


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
