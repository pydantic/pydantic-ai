"""`DurableEngineSuite` under Temporal, `TestTemporal`: every capability case's calls and every scenario, in a workflow.

Temporal runs a function tool in an activity named after its toolset's `id`, so the tool's I/O is recorded by
construction, and what can go wrong is around it: workflow code (hooks, instructions, workflow-side tools) that
doesn't replay the way it ran. Every case's toolsets carry an `id`; Temporal refuses an id-less toolset when the agent
is built, which the suite records as the case's outcome. `TemporalEngine` runs each agent in a
workflow, and recovers it by replaying the recorded history with a `Replayer`, which must succeed without a request.
Temporal can't resume a workflow from part of its history, so it recovers only from the whole record.
`pydantic_ai.durable_exec.temporal._conformance` declares the cells that aren't `supported`.
`tests/harness/test_durable_tool_io.py` runs the same suite under DBOS.

One dev server serves the class, and each run starts a worker for its agent. The workflow runs unsandboxed: the
cases' stand-ins (in-process MCP servers, counting clients, temporary directories) live in this process, and
replaying is what checks determinism.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import timedelta

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.durable_exec.conformance import EngineRun
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.temporal_utils import temporal_dev_server_cache_dir

from ..capability_cases import DURABLE_TEMPORAL, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowFailureError, WorkflowHistory
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability

from ._temporal_cases import RUNNER, temporal_durability

# No 3.14 skip, unlike the sandboxed Temporal suites: the sandbox is what fails there, and this module runs unsandboxed.
pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal-durable-temporal-replay')]

_AGENTS: dict[str, Agent[None, str]] = {}
"""The agents `TemporalEngine` runs, by name, which its workflow looks up."""


@workflow.defn(failure_exception_types=[Exception])
class RunAgentWorkflow:
    """Runs the agent it's named; failing on any exception, so a refused or broken run fails fast."""

    @workflow.run
    async def run(self, agent_name: str, prompt: str) -> str:
        return (await _AGENTS[agent_name].run(prompt)).output


def _failure(error: WorkflowFailureError) -> BaseException:
    """The `UserError` the workflow's failure wraps, if any; otherwise an error naming its cause chain.

    The workflow's failure wraps the activity's, which wraps the error, as `ApplicationError`s that keep its type name.
    """
    messages: list[str] = []
    cause: BaseException | None = error.cause
    while cause is not None:
        if isinstance(cause, ApplicationError) and cause.type == UserError.__name__:
            return UserError(cause.message)
        messages.append(f'{type(cause).__name__}: {cause}')
        cause = cause.__cause__ or getattr(cause, 'cause', None)
    chain = ' <- '.join(messages)
    return RuntimeError(f'the workflow fails: {chain}')


def _units(history: WorkflowHistory, prefix: str) -> tuple[list[str], list[str]]:
    """The activities whose result the history recorded, and the ones it recorded as failed, by scheduled name."""
    scheduled: dict[int, str] = {}
    completed: list[str] = []
    failed: list[str] = []
    for event in history.events:
        if event.HasField('activity_task_scheduled_event_attributes'):
            name = event.activity_task_scheduled_event_attributes.activity_type.name
            scheduled[event.event_id] = name.removeprefix(prefix)
        elif event.HasField('activity_task_completed_event_attributes'):
            completed.append(scheduled[event.activity_task_completed_event_attributes.scheduled_event_id])
        elif event.HasField('activity_task_failed_event_attributes'):
            failed.append(scheduled[event.activity_task_failed_event_attributes.scheduled_event_id])
    return completed, failed


@workflow.defn(name='RunAgentWorkflow')
class ReplayedRunAgentWorkflow:
    """`RunAgentWorkflow` for a `Replayer`, without its `failure_exception_types`, as `ReplayedCaseWorkflow` is.

    A `Replayer` (temporalio 1.31) hangs on a workflow that lists `Exception` as a failure type when the code raises
    where the replayed history goes on, and reports the nondeterminism error on one that doesn't. A failed run's
    history still replays on `RunAgentWorkflow`, whose failure types fail it the way it was recorded.
    """

    @workflow.run
    async def run(self, agent_name: str, prompt: str) -> str:
        return (await _AGENTS[agent_name].run(prompt)).output


@dataclass
class _Record:
    agent: Agent[None, str]
    history: WorkflowHistory


@dataclass
class TemporalEngine:
    """A Temporal dev server: a run is a workflow on a worker of its own, and recovery replays its history."""

    client: Client
    name: str = 'temporal'
    records: dict[str, _Record] = field(default_factory=dict[str, _Record])
    """The agent and history of each run, by workflow id."""

    def durability(self) -> TemporalDurability[None]:
        return temporal_durability()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        assert agent.name is not None
        _AGENTS[agent.name] = agent
        workflow_id = f'{agent.name}-{uuid.uuid4()}'
        task_queue = f'durable-engine-suite-{workflow_id}'
        async with Worker(
            self.client,
            task_queue=task_queue,
            workflows=[RunAgentWorkflow],
            plugins=[AgentPlugin(agent)],
            workflow_runner=RUNNER,
        ):
            try:
                output: str | BaseException = await self.client.execute_workflow(
                    RunAgentWorkflow.run,
                    args=[agent.name, prompt],
                    id=workflow_id,
                    task_queue=task_queue,
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
            except WorkflowFailureError as error:
                output = _failure(error)
        history = await self.client.get_workflow_handle(workflow_id).fetch_history()
        self.records[workflow_id] = _Record(agent, history)
        units, failed = _units(history, f'agent__{agent.name}__')
        return EngineRun(workflow_id, output, units, failed=failed)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        assert after is None, 'Temporal replays the whole history'
        record = self.records[run.id]
        raised = isinstance(run.output, BaseException)
        replayer = Replayer(
            workflows=[RunAgentWorkflow if raised else ReplayedRunAgentWorkflow],
            plugins=[PydanticAIPlugin(), AgentPlugin(record.agent)],
            workflow_runner=RUNNER,
        )
        replay = await replayer.replay_workflow(record.history, raise_on_replay_failure=False)
        # Only a broken cell fails so.
        if (failure := replay.replay_failure) is not None:  # pragma: lax no cover
            error = RuntimeError(f'the recorded history does not replay: {failure!r}')
            return EngineRun(run.id, error, run.units, failed=run.failed)
        return EngineRun(run.id, run.output, run.units, failed=run.failed)


class TestTemporal(BuiltInEngineSuite):
    support = engine_table('temporal').support
    recovery = engine_table('temporal').recovery
    cases = suite_cases(DURABLE_TEMPORAL, 'temporal')
    durable_steps = 'temporal'
    model_request_units = ('model_request', 'model_request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    async def engine(cls) -> AsyncIterator[TemporalEngine]:
        async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
            client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
            yield TemporalEngine(client)
        _AGENTS.clear()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return False  # Temporal replays a workflow's whole history; it can't resume one from part of it.

    async def test_recover_replays_a_raised_run_on_its_failing_workflow(self, engine: TemporalEngine):
        """A run whose workflow code raised after a unit replays on `RunAgentWorkflow`, and recovers to its error.

        The error isn't one of `PydanticAIPlugin`'s failure types, so only `RunAgentWorkflow`'s make it fail the
        workflow; replaying the history on `ReplayedRunAgentWorkflow`, which has none, reports a replay failure.
        """

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(answer),
            name='raises_in_workflow_agent',
            deps_type=type(None),
            capabilities=[engine.durability()],
        )

        @agent.output_validator
        def refuse(output: str) -> str:
            raise ValueError('the output is refused')

        run = await engine.run(agent, 'Hello')
        assert isinstance(run.output, RuntimeError)
        assert 'ValueError: the output is refused' in str(run.output)
        assert run.units == ['model_request']

        recovered = await engine.recover(run)
        assert recovered.output is run.output
        assert recovered.units == run.units

    async def test_a_refusal_in_an_activity_fails_that_activity_and_the_run(self, engine: TemporalEngine):
        """A tool that raises `UserError` in its activity fails that activity, and the run with that `UserError`.

        No case refuses inside an activity today, so the suite alone wouldn't reach how the engine reports one.
        """

        def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('refuse', {})])

        agent = Agent(
            FunctionModel(call_tool),
            name='refuses_in_activity_agent',
            deps_type=type(None),
            capabilities=[engine.durability()],
        )

        @agent.tool_plain
        def refuse() -> str:
            raise UserError('the tool is refused')

        run = await engine.run(agent, 'Hello')
        assert isinstance(run.output, UserError)
        assert str(run.output) == 'the tool is refused'
        assert run.units == ['model_request']
        assert len(run.failed) == 1
