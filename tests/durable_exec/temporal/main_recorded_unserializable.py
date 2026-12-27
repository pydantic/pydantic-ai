"""A tool result that can't be serialized, then one that can, in a history recorded with an earlier release's code.

`test_a_history_with_a_retried_unserializable_result_replays` replays `MAIN_RECORDED_UNSERIALIZABLE_HISTORY` with the
current code, under which the first result fails the activity for good. A replay takes the activity's recorded result
from the history, so a workflow that already got past the retry carries on. Regenerate the history only from a checkout
of the code it should stand for, with `python -m tests.durable_exec.temporal.main_recorded_unserializable`, and say in
the commit which commit it was recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.models.test import TestModel

MAIN_RECORDED_UNSERIALIZABLE_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_unserializable.json'
MAIN_RECORDED_UNSERIALIZABLE_WORKFLOW_ID = 'main-recorded-unserializable'

main_recorded_unserializable_agent = Agent(
    TestModel(),
    name='temporal_main_recorded_unserializable',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(initial_interval=timedelta(milliseconds=1), maximum_attempts=2),
            )
        )
    ],
)


# The tool runs in an activity, which a replay takes from the history, so it only runs while recording.
@main_recorded_unserializable_agent.tool_plain
async def _lookup() -> Any:  # pragma: no cover
    return object() if activity.info().attempt == 1 else 'found'


@workflow.defn
class MainRecordedUnserializableWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await main_recorded_unserializable_agent.run('look it up')).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.temporal_utils import temporal_dev_server_cache_dir

    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir(), identity='pydantic-ai'
    ) as env:
        task_queue = f'main-recorded-unserializable-{uuid.uuid4()}'
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[MainRecordedUnserializableWorkflow],
            plugins=[AgentPlugin(main_recorded_unserializable_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity='pydantic-ai',
        ):
            handle = await env.client.start_workflow(
                MainRecordedUnserializableWorkflow.run,
                id=MAIN_RECORDED_UNSERIALIZABLE_WORKFLOW_ID,
                task_queue=task_queue,
            )
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_UNSERIALIZABLE_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_UNSERIALIZABLE_HISTORY.write_text(history.to_json())


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
