"""`Planning`'s default plan under Temporal: kept by the workflow, not by the activity that ran a plan tool.

Each plan tool call runs in its own activity, which may run in another process. A plan one call wrote must reach
the next call, and replaying the workflow from its history must reach the same plan without running the activities
again.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowHistory
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.planning import Planning
from tests.harness._temporal import skip_temporal_sandbox_on_314
from tests.harness.planning.main_recorded_temporal_parallel_plan_call import (
    MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY,
    MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID,
    MainRecordedParallelPlanCallWorkflow,
    main_recorded_parallel_plan_call_agent,
)
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal'), skip_temporal_sandbox_on_314]


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    """One local dev server for the module: starting it is the expensive part, and every test uses its own ids and queues."""
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        yield env


@pytest.fixture
async def client(temporal_env: WorkflowEnvironment) -> Client:
    return await Client.connect(temporal_env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Adds two steps at once, marks the first in progress, reads the plan, then answers with what `read_plan` returned."""
    returns = _tool_returns(messages)
    if not returns:
        return ModelResponse(
            parts=[
                ToolCallPart('add_task', {'content': 'step one'}, tool_call_id='add-1'),
                ToolCallPart('add_task', {'content': 'step two'}, tool_call_id='add-2'),
            ]
        )
    if len(returns) == 2:
        match = re.search(r'with id: (\w+)', str(returns[0].content))
        assert match is not None
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'update_task_status', {'task_id': match[1], 'status': 'in_progress'}, tool_call_id='update'
                )
            ]
        )
    if len(returns) == 3:
        return ModelResponse(parts=[ToolCallPart('read_plan', {}, tool_call_id='read')])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


agent = Agent(
    FunctionModel(_model),
    name='planning_temporal',
    capabilities=[Planning(), TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=30)})],
)


@workflow.defn
class PlanningWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await agent.run(prompt)).output


async def test_plan_written_in_one_activity_is_read_in_the_next_and_on_replay(client: Client) -> None:
    workflow_id = uuid4().hex
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types')
    )
    async with Worker(client, task_queue='planning-temporal', workflows=[PlanningWorkflow], workflow_runner=runner):
        output = await client.execute_workflow(
            PlanningWorkflow.run,
            'plan it',
            id=workflow_id,
            task_queue='planning-temporal',
            execution_timeout=timedelta(seconds=120),
        )
    history = await client.get_workflow_handle(workflow_id).fetch_history()

    # Both steps added at once made it into the plan, and the next call changed the plan the first two left.
    assert re.fullmatch(
        r'Current plan:\n1\. \[~\] \[\w+\] step one\n2\. \[ \] \[\w+\] step two\n\n'
        r'Summary: 0 completed, 1 in progress, 1 pending',
        output,
    ), output

    # Replaying the history runs no activity, so the plan only comes back if the recorded results carry it.
    await Replayer(workflows=[PlanningWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner).replay_workflow(
        history
    )


@dataclass
class _Guard(WrapperCapability[None]):
    """A user's wrapper around their durability capability, as for instrumentation or a guard."""


wrapped_agent = Agent(
    FunctionModel(_model),
    name='planning_temporal_wrapped',
    deps_type=type(None),
    capabilities=[
        Planning(),
        _Guard(TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=30)})),
    ],
)


@workflow.defn
class WrappedPlanningWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [wrapped_agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await wrapped_agent.run(prompt)).output


async def test_plan_survives_activities_when_the_durability_capability_is_wrapped(client: Client) -> None:
    """Core finds a durability capability inside a `WrapperCapability`, so the plan must be kept for it too.

    Each plan tool call runs in its own activity, so a plan the run does not keep is lost between calls.
    """
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types')
    )
    async with Worker(
        client, task_queue='planning-temporal-wrapped', workflows=[WrappedPlanningWorkflow], workflow_runner=runner
    ):
        output = await client.execute_workflow(
            WrappedPlanningWorkflow.run,
            'plan it',
            id=uuid4().hex,
            task_queue='planning-temporal-wrapped',
            execution_timeout=timedelta(seconds=120),
        )
    assert re.fullmatch(
        r'Current plan:\n1\. \[~\] \[\w+\] step one\n2\. \[ \] \[\w+\] step two\n\n'
        r'Summary: 0 completed, 1 in progress, 1 pending',
        output,
    ), output


# The id `workflow.patched` records for the change, which a recorded history holds and so must never change.
SEQUENTIAL_PLAN_TOOLS_PATCH = 'pydantic_ai_harness:planning_sequential_plan_tools'


def _scheduled_together(history: WorkflowHistory) -> list[list[str]]:
    """The activities each workflow task scheduled, by the last part of their names, leaving out tasks that scheduled none."""
    batches: list[list[str]] = []
    batch: list[str] = []
    for event in history.events:
        if event.HasField('workflow_task_completed_event_attributes'):
            if batch:
                batches.append(batch)
            batch = []
        elif event.HasField('activity_task_scheduled_event_attributes'):
            batch.append(event.activity_task_scheduled_event_attributes.activity_type.name.split('__', 2)[-1])
    if batch:
        batches.append(batch)  # pragma: no cover
    return batches


def _patch_ids(history: WorkflowHistory) -> list[str]:
    return [
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.HasField('marker_recorded_event_attributes')
    ]


@pytest.mark.parametrize('patched', [True, False], ids=['new-run', 'recorded-before-the-patch'])
async def test_plan_tools_run_alone_unless_the_run_was_recorded_before_they_did(
    patched: bool, monkeypatch: pytest.MonkeyPatch, client: Client
) -> None:
    """A new run calls a plan tool on its own, apart from the tool the model called beside it; an older run calls both at once.

    A run recorded before plan tools on the run's plan were `sequential` has no marker for the change, which
    `workflow.patched` answers with `False` for: it keeps scheduling the calls together, as it recorded them.
    """
    if not patched:
        real_patched = workflow.patched

        def unpatched(patch_id: str) -> bool:
            return patch_id != SEQUENTIAL_PLAN_TOOLS_PATCH and real_patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', unpatched)
    workflow_id = uuid4().hex
    async with Worker(
        client,
        task_queue='planning-temporal-patch',
        workflows=[MainRecordedParallelPlanCallWorkflow],
        plugins=[AgentPlugin(main_recorded_parallel_plan_call_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            MainRecordedParallelPlanCallWorkflow.run,
            'Plan and note',
            id=workflow_id,
            task_queue='planning-temporal-patch',
            execution_timeout=timedelta(seconds=120),
        )
    history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert output == 'done'
    calls = [batch for batch in _scheduled_together(history) if any(name.endswith('call_tool') for name in batch)]
    if patched:
        assert calls == [['toolset__planning__call_tool'], ['toolset__notes__call_tool']]
        assert SEQUENTIAL_PLAN_TOOLS_PATCH in _patch_ids(history)
    else:
        assert calls == [['toolset__planning__call_tool', 'toolset__notes__call_tool']]
        assert SEQUENTIAL_PLAN_TOOLS_PATCH not in _patch_ids(history)


async def test_history_recorded_before_sequential_plan_tools_replays_on_concurrent_calls() -> None:
    """A workflow recorded when plan tools on the run's plan ran beside other tools replays with them still beside them.

    The history was recorded on `main` at f7fc2f790f2c with `main_recorded_temporal_parallel_plan_call.py`: the plan
    tool and the other tool are scheduled in one workflow task, and `main` records no marker for the change. The gate
    keeps that path on replay. Without it the plan tool waits for the other one, so the replay finds no command for the
    second activity the history scheduled.
    """
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_PARALLEL_PLAN_CALL_WORKFLOW_ID, MAIN_RECORDED_PARALLEL_PLAN_CALL_HISTORY.read_text()
    )
    # The recorded facts the docstring states: a file regenerated from current code would schedule them apart and
    # record the marker, and this replay would no longer exercise the gate.
    assert [batch for batch in _scheduled_together(history) if any(name.endswith('call_tool') for name in batch)] == [
        ['toolset__planning__call_tool', 'toolset__notes__call_tool']
    ]
    assert SEQUENTIAL_PLAN_TOOLS_PATCH not in _patch_ids(history)
    replay = await Replayer(
        workflows=[MainRecordedParallelPlanCallWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


def _two_adds_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Adds two steps at once, reads the plan, then answers with what `read_plan` returned."""
    returns = _tool_returns(messages)
    if not returns:
        return ModelResponse(
            parts=[
                ToolCallPart('add_task', {'content': 'step one'}, tool_call_id='add-1'),
                ToolCallPart('add_task', {'content': 'step two'}, tool_call_id='add-2'),
            ]
        )
    if len(returns) == 2:
        return ModelResponse(parts=[ToolCallPart('read_plan', {}, tool_call_id='read')])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


two_adds_agent = Agent(
    FunctionModel(_two_adds_model),
    name='planning_temporal_two_adds',
    capabilities=[Planning(), TemporalDurability(activity_config={'start_to_close_timeout': timedelta(seconds=30)})],
)


@workflow.defn
class TwoAddsWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [two_adds_agent]

    @workflow.run
    async def run(self, mode: str) -> str:
        if mode == 'sequential':
            with two_adds_agent.parallel_tool_call_execution_mode('sequential'):
                return (await two_adds_agent.run('plan it')).output
        return (await two_adds_agent.run('plan it')).output


async def _run_two_adds(client: Client, mode: str) -> tuple[str, WorkflowHistory]:
    workflow_id = uuid4().hex
    async with Worker(
        client,
        task_queue='planning-temporal-two-adds',
        workflows=[TwoAddsWorkflow],
        plugins=[AgentPlugin(two_adds_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            TwoAddsWorkflow.run,
            mode,
            id=workflow_id,
            task_queue='planning-temporal-two-adds',
            execution_timeout=timedelta(seconds=120),
        )
    return output, await client.get_workflow_handle(workflow_id).fetch_history()


async def test_overlapping_plan_calls_of_a_run_recorded_before_the_patch_keep_the_last_write(
    monkeypatch: pytest.MonkeyPatch, client: Client
) -> None:
    """Two plan calls scheduled together by an older run complete, and the one that finished last replaces the plan.

    The run keeps the old scheduling, so both calls start from the empty plan. Before the plan was the run's
    capability state the second write replaced the first, rather than raising `UserError`, and the run still does.
    Not a VCR test: it pins what the durable engine records and replays; the model is a `FunctionModel`.
    """
    real_patched = workflow.patched

    def patched(patch_id: str) -> bool:
        return patch_id != SEQUENTIAL_PLAN_TOOLS_PATCH and real_patched(patch_id)

    monkeypatch.setattr(workflow, 'patched', patched)
    output, history = await _run_two_adds(client, 'parallel')

    assert [batch for batch in _scheduled_together(history) if len(batch) > 1] == [
        ['toolset__planning__call_tool', 'toolset__planning__call_tool']
    ]
    assert re.fullmatch(
        r'Current plan:\n1\. \[ \] \[\w+\] step (one|two)\n\nSummary: 0 completed, 0 in progress, 1 pending', output
    ), output


async def test_the_patch_is_not_asked_when_the_run_executes_tool_calls_one_at_a_time(client: Client) -> None:
    """A run in `'sequential'` mode already runs plan tools alone, so no patch marker is recorded for it.

    Not a VCR test: it pins what the durable engine records; the model is a `FunctionModel`.
    """
    output, history = await _run_two_adds(client, 'sequential')

    assert SEQUENTIAL_PLAN_TOOLS_PATCH not in _patch_ids(history)
    assert re.fullmatch(
        r'Current plan:\n1\. \[ \] \[\w+\] step one\n2\. \[ \] \[\w+\] step two\n\nSummary: 0 completed, 0 in progress, 2 pending',
        output,
    ), output
