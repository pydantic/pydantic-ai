"""`DurableEngineSuite` under Azure Durable Task, `TestAzureDurableTask`: every case's calls and every scenario, in an
orchestration.

Durable Task records each activity's result in the orchestration's history, and replays the orchestrator from that
history after a crash, serving each recorded activity from it instead of running it again. `AzureDurableTaskEngine` runs
each agent in an orchestration on the in-memory worker `tests/harness/azure_durable_task/worker.py` provides, which
replays real SDK histories in process. Recovering the run replays the orchestrator from the recorded history, all of it
or only up to the first few completed activities, so the activities after the cut run live.
`pydantic_ai_harness.azure_durable_task._conformance` declares the cells that aren't `supported`.
`tests/harness/_durable_cases.py` lists the same suite under the other engines.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun
from pydantic_ai.exceptions import UserError
from pydantic_ai.run import AgentRunResult

from ..capability_cases import DURABLE_AZURE_DURABLE_TASK, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('durabletask')

import anyio.to_thread
from durabletask import client

from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

from .azure_durable_task.sdk import pb
from .azure_durable_task.worker import InMemoryWorker, agent_orchestrator, registered_agent


@dataclass
class _Run:
    """An orchestration the suite started: the worker it runs on, and what it recorded."""

    worker: InMemoryWorker
    instance_id: str
    agent: Agent[None, str]
    results: list[AgentRunResult[str]]
    """What the agent returned in each run of the orchestrator that finished it, the first one's and each replay's."""
    history: list[pb.HistoryEvent] = field(default_factory=list[pb.HistoryEvent])
    """The history the first run recorded, which a recovery replays from."""


def _output(run: _Run) -> str | BaseException:
    """What the agent returned, or the error that failed the orchestration."""
    state = run.worker.state(run.instance_id)
    if state.runtime_status == client.OrchestrationStatus.COMPLETED:
        return run.results[-1].output
    instance_id = run.instance_id
    details = state.failure_details
    assert details is not None, f'Orchestration {instance_id!r} neither completed nor failed: {state.runtime_status}'
    # Every cell that fails the orchestration fails it with a `UserError`, such as a refusal.
    assert details.is_caused_by(UserError), (
        f'Orchestration {instance_id!r} failed: {details.error_type}: {details.message}'
    )
    return UserError(details.message)


def _activities(history: list[pb.HistoryEvent]) -> tuple[list[str], list[str]]:
    """The activities `history` records as completed, and those it records as failed, in the order they ended."""
    scheduled = {event.eventId: event.taskScheduled.name for event in history if event.HasField('taskScheduled')}
    completed = [scheduled[event.taskCompleted.taskScheduledId] for event in history if event.HasField('taskCompleted')]
    failed = [scheduled[event.taskFailed.taskScheduledId] for event in history if event.HasField('taskFailed')]
    return completed, failed


def _cut(history: list[pb.HistoryEvent], after: int) -> list[pb.HistoryEvent]:
    """`history` as a crash after its first `after` completed activities leaves it.

    The in-memory worker runs activities one at a time, in the order they were scheduled, so every activity scheduled
    later than the last one kept is dropped with its result: the replay schedules it again and it runs live.
    """
    # The suite only cuts before the run's last completed activity, so the history holds more than `after` of them.
    # Only completed activities count, as only they are the run's units; a failed one before the cut is kept.
    completions = [index for index, event in enumerate(history) if event.HasField('taskCompleted')]
    kept = history[: completions[after]]
    done = {e.taskCompleted.taskScheduledId for e in kept if e.HasField('taskCompleted')} | {
        e.taskFailed.taskScheduledId for e in kept if e.HasField('taskFailed')
    }
    return [event for event in kept if not event.HasField('taskScheduled') or event.eventId in done]


@dataclass
class AzureDurableTaskEngine:
    """Azure Durable Task on the in-memory worker: a run is an orchestration, and recovery replays its history."""

    name: str = 'azure_durable_task'
    latest: _Run | None = None
    """The latest run, the only one the suite recovers: a new run closes the registration the previous one used."""
    registrations: ExitStack = field(default_factory=ExitStack)
    """The latest run's agent registration, which its recovery replays with."""

    def durability(self) -> AzureDurableTaskDurability[None]:
        return AzureDurableTaskDurability[None]()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        # Registering starts, and closing stops, the thread the activities' event loop runs on, which blocks.
        await anyio.to_thread.run_sync(self.registrations.close)
        worker = InMemoryWorker()
        await anyio.to_thread.run_sync(self.registrations.enter_context, registered_agent(worker, agent))
        results: list[AgentRunResult[str]] = []
        orchestrator = agent_orchestrator(agent, prompt, deps=None, results=results)
        worker.add_orchestrator(orchestrator)
        instance_id = worker.schedule(orchestrator, instance_id=uuid4().hex)
        run = self.latest = _Run(worker, instance_id, agent, results)
        # The orchestrator drives the agent on a loop of its own, so the worker runs on a thread of its own.
        await anyio.to_thread.run_sync(worker.run_until_idle)
        run.history = list(worker.instances[instance_id].history)
        return self._engine_run(run)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Replay the orchestration from its recorded history, as the worker does after a crash.

        With `after=k`, the history keeps only the first `k` completed activities, as if the worker had crashed there,
        so the later activities run live.
        """
        started = self.latest
        assert started is not None and started.instance_id == run.id, 'Only the latest run can be recovered.'
        history = list(started.history) if after is None else _cut(started.history, after)
        worker = started.worker
        record = worker.instances[started.instance_id]
        record.history = list(history)
        record.new_events.clear()
        record.status = client.OrchestrationStatus.RUNNING
        record.output = None
        record.failure = None

        def replay() -> None:
            worker.orchestration_turn(started.instance_id)
            worker.run_until_idle()

        await anyio.to_thread.run_sync(replay)
        return self._engine_run(started)

    def _engine_run(self, run: _Run) -> EngineRun:
        """The activities the orchestration's history records, and the ones that failed, after its latest run.

        A replay serves each activity its history records and never runs it again, so a recovery that repeats one
        records it as an activity of its own, an extra unit, rather than as the recorded one running again.
        """
        prefix = f'{run.agent.name}__'
        record = run.worker.instances[run.instance_id]
        completed, failed = _activities(record.history)
        units = [name.removeprefix(prefix) for name in completed]
        return EngineRun(
            run.instance_id,
            _output(run),
            units,
            failed=[name.removeprefix(prefix) for name in failed],
        )


class TestAzureDurableTask(BuiltInEngineSuite):
    support = engine_table('azure_durable_task').support
    recovery = engine_table('azure_durable_task').recovery
    cases = suite_cases(DURABLE_AZURE_DURABLE_TASK, 'azure_durable_task')
    durable_steps = 'azure_durable_task'
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls) -> Iterator[AzureDurableTaskEngine]:
        engine = AzureDurableTaskEngine()
        with engine.registrations:
            yield engine

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True
