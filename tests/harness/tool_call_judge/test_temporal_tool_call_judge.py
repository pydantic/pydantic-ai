"""`ToolCallJudge` under Temporal: a passed `timeout` is the judge activity's recorded result, and a replay doesn't warn again."""

from __future__ import annotations

import uuid
import warnings
from datetime import timedelta

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.tool_call_judge import ToolCallJudge, ToolCallVerdict
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.temporal_utils import temporal_dev_server_cache_dir

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowHistory
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
from tests.harness._temporal_cases import RUNNER, temporal_durability

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal')]

_verdicts: list[ToolCallVerdict] = []
_refunds: list[int] = []


async def _hung_judge_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    """Never answers. A `timeout=0` deadline ends the judgement before the model runs, so it is never reached."""
    await anyio.sleep_forever()
    raise AssertionError('unreachable')


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = any(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    if returned:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('issue_refund', {'amount': 10}, tool_call_id='call-1')])


_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='temporal_hung_judge',
    deps_type=type(None),
    capabilities=[
        ToolCallJudge(
            FunctionModel(_hung_judge_respond),
            id='refund-judge',
            tools=['issue_refund'],
            question='Would this refund more than the original charge?',
            timeout=0,
            on_verdict=_verdicts.append,
        ),
        temporal_durability(),
    ],
)


@_agent.tool_plain
def issue_refund(amount: int) -> str:  # pragma: no cover
    _refunds.append(amount)
    return f'refunded {amount}'


@workflow.defn(name='RunHungJudgeAgent', failure_exception_types=[Exception])
class RunHungJudgeAgent:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _agent.run(prompt)).output


@workflow.defn(name='RunHungJudgeAgent')
class ReplayedHungJudgeAgent:
    """`RunHungJudgeAgent` for a `Replayer`, without its `failure_exception_types`, as the engine suite's is."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _agent.run(prompt)).output


_misnamed_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='temporal_misnamed_judge',
    deps_type=type(None),
    capabilities=[
        ToolCallJudge(TestModel(), id='misnamed-judge', tools=['refund'], question='Is it safe?'),
        temporal_durability(),
    ],
)


@_misnamed_agent.tool_plain(name='issue_refund')
def _refund(amount: int) -> str:
    return f'refunded {amount}'


@workflow.defn(name='RunMisnamedJudgeAgent')
class RunMisnamedJudgeAgent:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _misnamed_agent.run(prompt)).output


def _activities(history: WorkflowHistory) -> tuple[list[str], list[str]]:
    """The scheduled names of the activities the history recorded as completed, and as failed."""
    scheduled = {
        event.event_id: event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    }
    completed = [
        scheduled[event.activity_task_completed_event_attributes.scheduled_event_id]
        for event in history.events
        if event.HasField('activity_task_completed_event_attributes')
    ]
    failed = [
        scheduled[event.activity_task_failed_event_attributes.scheduled_event_id]
        for event in history.events
        if event.HasField('activity_task_failed_event_attributes')
    ]
    return completed, failed


async def test_a_timed_out_judgement_is_recorded_as_a_completed_activity_and_replays() -> None:
    """The judge activity returns the timeout, so Temporal records it once; a raised `TimeoutError` would be retried.

    The agent's activities run a single attempt, so a raised timeout would show as a failed judge activity in the
    history. The run itself would still block the call through `on_uncertain`, so only the history tells them apart.
    """
    _verdicts.clear()
    _refunds.clear()
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = f'temporal-hung-judge-{uuid.uuid4()}'
        task_queue = f'hung-judge-{workflow_id}'
        async with Worker(
            client,
            task_queue=task_queue,
            workflows=[RunHungJudgeAgent],
            plugins=[AgentPlugin(_agent)],
            workflow_runner=RUNNER,
        ):
            output = await client.execute_workflow(
                RunHungJudgeAgent.run,
                'refund the customer',
                id=workflow_id,
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    assert output == 'done'
    assert _refunds == [], 'the timed-out judgement blocked the call'
    completed, failed = _activities(history)
    assert failed == []
    assert completed == [
        'agent__temporal_hung_judge__model_request',
        'agent__temporal_hung_judge__capability__refund-judge__judge',
        'agent__temporal_hung_judge__model_request',
    ]

    replay = await Replayer(
        workflows=[ReplayedHungJudgeAgent],
        plugins=[PydanticAIPlugin(), AgentPlugin(_agent)],
        workflow_runner=RUNNER,
    ).replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    assert [v.verdict for v in _verdicts] == ['block', 'block'], '`on_verdict` fires again on the replay'


async def test_the_coverage_warning_is_not_repeated_on_replay() -> None:
    """A misnamed `tools` warning raised as an error doesn't fail the workflow task, and replaying doesn't warn again."""
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        workflow_id = f'temporal-misnamed-judge-{uuid.uuid4()}'
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            async with Worker(
                client,
                task_queue=workflow_id,
                workflows=[RunMisnamedJudgeAgent],
                plugins=[AgentPlugin(_misnamed_agent)],
                workflow_runner=RUNNER,
            ):
                output = await client.execute_workflow(
                    RunMisnamedJudgeAgent.run,
                    'refund the customer',
                    id=workflow_id,
                    task_queue=workflow_id,
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
        history = await client.get_workflow_handle(workflow_id).fetch_history()
    assert output == 'done'

    with warnings.catch_warnings(record=True) as replayed:
        warnings.simplefilter('always')
        replay = await Replayer(
            workflows=[RunMisnamedJudgeAgent],
            plugins=[PydanticAIPlugin(), AgentPlugin(_misnamed_agent)],
            workflow_runner=RUNNER,
        ).replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    assert [str(w.message) for w in replayed if "names 'refund'" in str(w.message)] == []
