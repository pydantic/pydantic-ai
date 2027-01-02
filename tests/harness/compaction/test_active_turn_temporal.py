"""Keeping the active turn (#20268) under Temporal: a run recorded before replays, and a new run keeps the turn."""

from __future__ import annotations

from uuid import uuid4

import pytest

pytest.importorskip('temporalio')

from temporalio.client import Client, WorkflowHistory
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
from tests.harness._temporal import skip_temporal_sandbox_on_314
from tests.harness.compaction.main_recorded_temporal_active_turn import (
    MAIN_RECORDED_ACTIVE_TURN_HISTORY,
    MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID,
    MainRecordedActiveTurnWorkflow,
    main_recorded_active_turn_agent,
)
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-compaction'),
    skip_temporal_sandbox_on_314,
    pytest.mark.moves_cache_prefix(reason='compaction rewrites the history'),
]


def _activities(history: WorkflowHistory) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name.rsplit('__', 1)[-1]
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]


async def test_history_recorded_before_keeping_the_active_turn_replays() -> None:
    """`main` summarized the unread opening prompt, so the history holds a summarize activity a new run skips."""
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID, MAIN_RECORDED_ACTIVE_TURN_HISTORY.read_text()
    )
    assert _activities(history) == ['summarize', 'model_request']

    replay = await Replayer(
        workflows=[MainRecordedActiveTurnWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)

    assert replay.replay_failure is None


async def test_a_new_run_keeps_the_active_turn() -> None:
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='compaction-active-turn',
            workflows=[MainRecordedActiveTurnWorkflow],
            plugins=[AgentPlugin(main_recorded_active_turn_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                MainRecordedActiveTurnWorkflow.run, id=uuid4().hex, task_queue='compaction-active-turn'
            )
            assert await handle.result() == 'done'
            history = await handle.fetch_history()

    assert _activities(history) == ['model_request']
