"""`DurableEngineSuite` under Hatchet, `TestHatchet`: every case's calls and every scenario, in a durable task.

Hatchet runs an agent's model requests, MCP communication and tool calls as child tasks whose results the durable
task's event log records, and recovers a durable task by running it again, serving each recorded child task from the
log instead of running it again. `HatchetEngine` runs each agent in a durable task on an embedded Hatchet engine
(`tests/durable_exec/hatchet_worker.py` starts the engine the Hatchet integration tests use), and recovers a run by
resetting its durable task to a branch after the first few recorded child tasks, so the later ones run live.
`pydantic_ai.durable_exec.hatchet._conformance` declares the cells that aren't `supported`.
`tests/harness/_durable_cases.py` lists the same suite under the other engines.

Unlike the in-process engines (AWS Lambda's `FakeDurableContext`, Azure Durable Task's `InMemoryWorker`), Hatchet
has no in-memory worker, so this suite drives a real embedded engine: it registers each case's agent on a worker of
its own (Hatchet registers a worker's tasks before it starts, so a per-case agent needs a per-case worker) and waits
for the engine to serve the run. That bends the suite's "start the engine once per class, no real waits" guidance
(`durable_exec/AGENTS.md`), which an in-memory Hatchet worker (#16507) would restore.

The ordered unit names come from the workflow run's task tree (`aio_get_details(...).tasks`), whose child
`V1TaskSummary.display_name` is each child task's operation name; the durable event log only numbers the entries by
`node_id`, which is what recovery cuts on.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import anyio.to_thread
import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun
from pydantic_ai.exceptions import UserError

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..capability_cases import DURABLE_HATCHET, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('hatchet_sdk')

from hatchet_sdk import Hatchet, Worker
from hatchet_sdk.runnables.context import DurableContext

from pydantic_ai.durable_exec.hatchet import HatchetDurability

from ..durable_exec.hatchet_worker import Prompt, durable_event_log, finished_in_olap, start


@dataclass
class _Run:
    """A durable task the suite started: its run id, the agent, and what each execution returned."""

    workflow_run_id: str
    task_external_id: str
    agent: Agent[None, str]
    result: _Result | BaseException


def _agent_durability(agent: Agent[None, str]) -> HatchetDurability[None]:
    """The `HatchetDurability` the suite put on `agent`, whose `workflows` the worker must register."""
    for capability in agent._capabilities:  # pyright: ignore[reportPrivateUsage]
        if isinstance(capability, HatchetDurability):
            return capability
    raise AssertionError('the agent has no HatchetDurability')  # pragma: no cover


@dataclass
class HatchetEngine:
    """Hatchet on an embedded engine: a run is a durable task, and recovery resets it to a branch and replays it."""

    hatchet: Hatchet
    name: str = 'hatchet'
    latest: _Run | None = None
    """The latest run, the only one the suite recovers: its worker stays up until the next run starts."""
    _worker: Worker | None = None
    _thread: threading.Thread | None = None
    _durability: HatchetDurability[None] | None = None

    def durability(self) -> HatchetDurability[None]:
        durability = self._durability = HatchetDurability[None](self.hatchet)
        return durability

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        await self._stop_worker()
        durability = _agent_durability(agent)

        name = f'suite_{uuid.uuid4().hex}'

        @self.hatchet.durable_task(name=name, input_validator=Prompt)
        async def run_agent(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
            result = await agent.run(input.prompt)
            return {'output': result.output}

        await self._start_worker(name, [run_agent, *durability.workflows])
        ref = await start(run_agent, prompt)
        await finished_in_olap(self.hatchet, ref.workflow_run_id)
        task_external_id = await self._task_external_id(ref.workflow_run_id)
        result: AgentRunResult[str] | _Result | BaseException
        try:
            # A refusal (`IPythonCodeMode`, `Timers`) surfaces as the durable task's failure, which the suite reads
            # as the run's output and matches against the cell's `Support`, so it's returned, not raised.
            result = _Result((await ref.aio_result())['output'])
        except Exception as error:
            result = _unwrap(error)
        run = self.latest = _Run(ref.workflow_run_id, task_external_id, agent, result)
        return await self._engine_run(run)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Reset the durable task to a branch and replay it, as Hatchet does after a crash.

        With `after=k`, the branch starts after the first `k` recorded child tasks (`RUN` entries), so the later ones
        run live; `after=None` branches after the whole log, so every child task is served from the record.
        """
        started = self.latest
        assert started is not None and started.workflow_run_id == run.id, 'Only the latest run can be recovered.'
        log = sorted(await durable_event_log(self.hatchet, started.task_external_id), key=lambda e: e.node_id)
        runs = [entry.node_id for entry in log if entry.kind.value == 'RUN']
        node_id = (log[-1].node_id + 1) if after is None else (runs[after - 1] + 1 if after else runs[0])
        await self.hatchet.runs.aio_reset_durable_task(started.task_external_id, node_id=node_id, branch_id=1)
        outputs = await self.hatchet.runs.get_run_ref(started.workflow_run_id).aio_result()
        key = next(iter(outputs))
        started.result = _Result(outputs[key]['output'])  # type: ignore[assignment]
        return await self._engine_run(started)

    async def _engine_run(self, run: _Run) -> EngineRun:
        units, failed = await self._units(run.workflow_run_id)
        output = run.result.output if isinstance(run.result, _Result) else run.result
        return EngineRun(run.workflow_run_id, output, units, failed=failed)

    async def _units(self, workflow_run_id: str) -> tuple[list[str], list[str]]:
        """The child tasks the run recorded, by `display_name`, in start order, with the agent prefix stripped.

        The run's own durable task is left out; its child tasks are the units. A child whose latest run failed goes
        in `failed`. The suite filters the model-request units by name.
        """
        details = await self.hatchet.runs.aio_get_details(workflow_run_id)
        children = [task for task in details.tasks if task.parent_task_external_id is not None]
        children.sort(key=lambda task: task.started_at or task.created_at)
        prefix = f'{self.latest.agent.name}__' if self.latest and self.latest.agent.name else ''
        units = [t.display_name.removeprefix(prefix) for t in children if t.status.value == 'COMPLETED']
        failed = [t.display_name.removeprefix(prefix) for t in children if t.status.value == 'FAILED']
        return units, failed

    async def _task_external_id(self, workflow_run_id: str) -> str:
        details = await self.hatchet.runs.aio_get_details(workflow_run_id)
        (task_run,) = details.task_runs.values()
        return task_run.external_id

    async def _start_worker(self, name: str, workflows: list[Any]) -> None:
        worker = self._worker = self.hatchet.worker(f'suite-{name}', workflows=workflows)
        started = threading.Event()
        start_listener = worker._start_action_listener  # pyright: ignore[reportPrivateUsage]

        def start_action_listener() -> Any:
            process = start_listener()
            started.set()
            return process

        worker._start_action_listener = start_action_listener  # pyright: ignore[reportPrivateUsage]
        thread = self._thread = threading.Thread(target=worker.start, daemon=True)
        thread.start()
        await anyio.to_thread.run_sync(started.wait)

    async def _stop_worker(self) -> None:
        worker, thread = self._worker, self._thread
        self._worker = self._thread = None
        if worker is None or thread is None:
            return

        def stop() -> None:
            loop = worker._loop  # pyright: ignore[reportPrivateUsage]
            if loop is not None and loop.is_running():  # pragma: no branch
                loop.call_soon_threadsafe(loop.stop)
            # real-wait: how long the previous run's worker thread gets to stop before the next run starts
            thread.join(timeout=READINESS_WAIT_TIMEOUT)

        await anyio.to_thread.run_sync(stop)


@dataclass
class _Result:
    """Stands in for an `AgentRunResult` so `_engine_run` can read `.output` the same way for a run and a recovery."""

    output: str


def _unwrap(error: BaseException) -> BaseException:
    """Unwrap a refusal Hatchet wrapped back into `UserError`, as the suite expects the engine to raise it plainly."""
    message = str(error)
    if 'UserError' in type(error).__name__ or 'does not support durable execution' in message:
        return UserError(message)
    return error


class TestHatchet(BuiltInEngineSuite):
    support = engine_table('hatchet').support
    recovery = engine_table('hatchet').recovery
    cases = suite_cases(DURABLE_HATCHET, 'hatchet')
    durable_steps = 'hatchet'
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls, tmp_path_factory: pytest.TempPathFactory) -> Iterator[HatchetEngine]:
        from hatchet_sdk import ClientConfig, embedded
        from hatchet_sdk.config import EmbeddedHatchetConfig

        from ..hatchet_utils import EMBEDDED_ENGINE_CHECKSUMS, EMBEDDED_ENGINE_VERSION

        data_dir = tmp_path_factory.mktemp('hatchet') / 'postgres'
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv('SERVER_DEFAULT_TENANT_ENTITLEMENT_DURABLE_STREAMS', 'true')
            config = EmbeddedHatchetConfig(
                version=EMBEDDED_ENGINE_VERSION,
                checksum=EMBEDDED_ENGINE_CHECKSUMS[embedded._sidecar_asset_name()],  # pyright: ignore[reportPrivateUsage]
                postgres_data_dir=str(data_dir),
            )
            hatchet = Hatchet.from_embedded(ClientConfig(embedded=config))
        engine = HatchetEngine(hatchet)
        try:
            yield engine
        finally:
            engine._worker = engine._thread = None  # pyright: ignore[reportPrivateUsage]
            hatchet.stop_embedded()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True
