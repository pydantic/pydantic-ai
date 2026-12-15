"""A `Planning` run that calls a plan tool beside another tool, whose Temporal history was recorded on `main`.

While plan tools on the run's own plan weren't `sequential`, the plan tool and the other tool ran at the same time, in
activities scheduled together. `test_history_recorded_before_sequential_plan_tools_replays_on_concurrent_calls` in
`test_temporal.py` replays `MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY` with the current code, so a workflow recorded then
still replays. Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.harness.planning.main_recorded_temporal_parallel_plan_call`, and say in the commit which commit it was
recorded at. This one was recorded on `main` at f7fc2f790f2c.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness.planning import Planning

MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_parallel_plan_call.json'
MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID = 'main-recorded-parallel-plan-call'


# The model and the tools run in activities, which a replay takes from the history, so they only run while recording.
def _plan_and_note(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(
            parts=[
                ToolCallPart('add_task', {'content': 'step one'}, tool_call_id='add'),
                ToolCallPart('note', {'text': 'started'}, tool_call_id='note'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


def note(text: str) -> str:  # pragma: no cover
    """Note something down."""
    return f'noted: {text}'


main_recorded_parallel_plan_call_agent = Agent(
    FunctionModel(_plan_and_note),
    name='planning_temporal_main_recorded_parallel_agent',
    toolsets=[FunctionToolset(tools=[note], id='notes')],
    capabilities=[
        Planning(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class MainRecordedParallelPlanCallWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await main_recorded_parallel_plan_call_agent.run(prompt)).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a local dev server and write its history."""
    from temporalio.client import Client
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests._timeouts import READINESS_WAIT_TIMEOUT
    from tests.temporal_utils import temporal_dev_server_cache_dir

    # `tests.harness.record_durable_histories.IDENTITY`, in place of the default `<pid>@<host>`; not imported, as that
    # module builds every capability case.
    identity = 'record-durable-histories'
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(
            env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()], identity=identity
        )
        async with Worker(
            client,
            task_queue=MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID,
            workflows=[MainRecordedParallelPlanCallWorkflow],
            plugins=[AgentPlugin(main_recorded_parallel_plan_call_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=identity,
        ):
            print(
                await client.execute_workflow(
                    MainRecordedParallelPlanCallWorkflow.run,
                    'Plan and note',
                    id=MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID,
                    task_queue=MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID,
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
            )
            history = await client.get_workflow_handle(MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID).fetch_history()
    MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY.write_text(history.to_json() + '\n')


def main() -> None:  # pragma: no cover
    asyncio.run(_record())


if __name__ == '__main__':  # pragma: no cover
    main()
