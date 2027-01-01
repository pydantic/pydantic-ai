"""Temporal histories of runs whose model left out `*args`, recorded with an earlier release's code.

`test_var_args_patch.py` replays them with the current code. Regenerate them only from a checkout of the code they
should stand for, with `python -m tests.durable_exec.temporal.main_recorded_var_args` and that checkout's
`pydantic_ai_slim` and `pydantic_graph` on `PYTHONPATH`, and say in the commit which commit they were recorded at.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

import pydantic_ai
from pydantic_ai import Agent
from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
from pydantic_ai.exceptions import IncompleteToolCall
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..var_args_scenarios import SCENARIOS, Outcome, outcome, record, scenario_agent

HISTORIES = Path(__file__).parent / 'histories'
IDENTITY = 'var-args-recorder'


def _durability() -> TemporalDurability[None]:
    return TemporalDurability[None](
        activity_config=ActivityConfig(
            start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
        )
    )


agents = {scenario: scenario_agent(scenario, f'temporal_var_args_{scenario}', _durability()) for scenario in SCENARIOS}
outcomes: list[Outcome] = []
"""What each workflow run ended with, which a replay doesn't otherwise report. Needs an unsandboxed runner."""


# The model and the tool of the cut-off run only run while recording.
def _cut_off_beside_output(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    return ModelResponse(
        parts=[
            ToolCallPart('lookup', {}, tool_call_id='call-1'),
            ToolCallPart(info.output_tools[0].name, {'label': 'a'}, tool_call_id='call-2'),
            ToolCallPart('lookup', '{"a":', tool_call_id='call-3'),
        ],
        finish_reason='length',
    )


cut_off = Agent(
    FunctionModel(_cut_off_beside_output),
    name='temporal_var_args_cut_off',
    deps_type=type(None),
    output_type=record,
    end_strategy='exhaustive',
    capabilities=[_durability()],
)


@cut_off.tool_plain
def lookup() -> str:  # pragma: no cover
    return 'found'


@workflow.defn
class VarArgsWorkflow:
    @workflow.run
    async def run(self, scenario: str) -> str:
        ended = outcome(await agents[scenario].run('go'))
        outcomes.append(ended)
        return ended.output


@activity.defn
async def recover_from_cut_off() -> str:  # pragma: no cover
    return 'recovered'


@workflow.defn
class CutOffWorkflow:
    """Schedules an activity of its own when the run raises, so what the run dispatched before raising shows."""

    @workflow.run
    async def run(self) -> str:
        try:
            await cut_off.run('go')
        except IncompleteToolCall:
            return await workflow.execute_activity(recover_from_cut_off, start_to_close_timeout=timedelta(seconds=60))
        return 'completed'  # pragma: no cover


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
            workflows=[VarArgsWorkflow, CutOffWorkflow],
            activities=[recover_from_cut_off],
            plugins=[AgentPlugin(agent) for agent in [*agents.values(), cut_off]],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            # A recorded history stays as it is: delete it to record it again.
            for scenario in SCENARIOS:
                if history_path(scenario).exists():
                    continue
                handle = await env.client.start_workflow(
                    VarArgsWorkflow.run, scenario, id=workflow_id(scenario), task_queue='var-args'
                )
                await handle.result()
                print(scenario, outcomes[-1])
                history_path(scenario).write_text((await handle.fetch_history()).to_json() + '\n')
            if not history_path('cut_off').exists():
                handle = await env.client.start_workflow(
                    CutOffWorkflow.run, id=workflow_id('cut_off'), task_queue='var-args'
                )
                print('cut_off', await handle.result())
                history_path('cut_off').write_text((await handle.fetch_history()).to_json() + '\n')


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
