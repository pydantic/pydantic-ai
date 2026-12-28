"""A run compacted while a request enqueued for its first step trails the opening prompt, recorded on `main`.

`main` summarized the opening prompt there, in an activity, before the model had read it.
`test_active_turn_temporal.py` replays `MAIN_RECORDED_ACTIVE_TURN_HISTORY` with the current code, so a workflow recorded
then still replays. Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.harness.compaction.main_recorded_temporal_active_turn`, and say in the commit which commit it was
recorded at. This one was recorded on `main` at acfda1caa3.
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
from pydantic_ai.models.function import FunctionModel
from tests.harness.compaction._active_turn import answer, capabilities

MAIN_RECORDED_ACTIVE_TURN_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_active_turn.json'
MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID = 'main-recorded-active-turn'


main_recorded_active_turn_agent = Agent(
    FunctionModel(answer),
    name='compaction_temporal_main_recorded_active_turn_agent',
    deps_type=type(None),
    capabilities=[
        *capabilities(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class MainRecordedActiveTurnWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await main_recorded_active_turn_agent.run('OPENING')).output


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
            task_queue=MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID,
            workflows=[MainRecordedActiveTurnWorkflow],
            plugins=[AgentPlugin(main_recorded_active_turn_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=identity,
        ):
            print(
                await client.execute_workflow(
                    MainRecordedActiveTurnWorkflow.run,
                    id=MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID,
                    task_queue=MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID,
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
            )
            history = await client.get_workflow_handle(MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID).fetch_history()
    MAIN_RECORDED_ACTIVE_TURN_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_ACTIVE_TURN_HISTORY.write_text(history.to_json() + '\n')


def main() -> None:  # pragma: no cover
    asyncio.run(_record())


if __name__ == '__main__':  # pragma: no cover
    main()
