"""`DurableEngineSuite` under Hatchet, `TestHatchet`: every case's calls and every scenario, in a durable task.

Hatchet runs an agent's model requests, MCP communication and tool calls as child tasks whose results the durable
task's event log records, and recovers a durable task by running it again, serving each recorded child task from the
log instead of running it again. `HatchetEngine` runs each agent in a durable task on an embedded Hatchet engine
(`tests/durable_exec/hatchet_worker.py` starts the engine the Hatchet integration tests use), and recovers a run by
resetting its durable task to a branch after the first few recorded child tasks, so the later ones run live.
`pydantic_ai.durable_exec.hatchet._conformance` declares the cells that aren't `supported`.
`tests/harness/_durable_cases.py` lists the same suite under the other engines.

Unlike the in-process engines (AWS Lambda's `FakeDurableContext`, Azure Durable Task's `InMemoryWorker`), Hatchet
has no in-memory worker, so this suite drives a real embedded engine. A Hatchet worker registers its tasks with the
engine when it starts and runs them in a child process it spawns, and it can't register more afterwards, so the
suite starts a worker of its own for each case, with that case's agent's tasks (hence the `subprocess` mark). The
worker is created and started off the event loop, as creating one touches `multiprocessing`, which blocks. The
agent's name identifies the case, so its durable task and child tasks get names of their own.

Hatchet exposes no per-child-task names through its run APIs (the task tree and task runs hold only the durable
task; the event log numbers entries by `node_id` under the durable task's display name), so the unit sequence is
recorded in process by wrapping `HatchetBoundOperation.__call__`; `node_id` is what recovery cuts on.

WORK IN PROGRESS — this suite does not pass in full yet; it drives a real embedded engine and was verified a case at
a time (one worker per process), as the per-case worker can't be torn down and restarted within one process (the
previous worker lingers and the next case stalls), and a full in-process run would take ~30-40s per cell (~40 min
for the suite), over any CI budget. Of a representative 18 cells run one at a time, 11 pass (`Advisor`,
`StepPersistence` (15 units), `Skills`, `Shell`, `ConversationSearch`, `HandleDeferredToolCalls`, `IPythonCodeMode`
refused, all three `SCENARIO_RUNS`, and `test_concurrent_units_keep_their_results`), and 7 fail with three distinct,
engine-level causes, none a `durable_steps.hatchet` pin error (the passes confirm the pins and the escaping):

- Partial recovery (`recover(after=k)`) records no units for `SummarizingCompaction`, `AskUser` and `Planning`:
  Hatchet serves the reset branch from its event log without re-invoking the durable task's code, so the in-process
  recorder sees nothing, and the engine exposes no unit names to read instead. Measuring recovery units needs the
  engine to name the child tasks in its record, or an in-memory worker (#16507).
- `Memory`, `ComputerUse` and `SpendLimits` trip the prompt-cache-prefix guard, which the in-process engines don't:
  routing the message history through a child task's codec moves the Anthropic cache prefix.
- `ModelFallback` raises `NonDeterminismError` at replay (`node 5:1`): the fallback model's request diverges the
  replayed event log from the recorded one.

See the PR notes for the candidate issues. `TestHatchet` stays listed so the work isn't lost; it is not green.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import anyio.to_thread
import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun
from pydantic_ai.exceptions import UserError

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..capability_cases import DURABLE_HATCHET, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('hatchet_sdk')

from hatchet_sdk import ClientConfig, DurableContext, Hatchet, Worker, embedded
from hatchet_sdk.config import EmbeddedHatchetConfig

from pydantic_ai.durable_exec.hatchet import HatchetDurability

from ..durable_exec.hatchet_worker import Prompt, durable_event_log, finished_in_olap, start

@dataclass
class _Result:
    """Stands in for an `AgentRunResult` so `_engine_run` reads `.output` the same way for a run and a recovery."""

    output: str


@dataclass
class _Run:
    """A durable task the suite started: its run id, the agent, and what each execution returned."""

    workflow_run_id: str
    task_external_id: str
    agent: Agent[None, str]
    result: _Result | BaseException


@dataclass
class _WorkerHandle:
    """A running Hatchet worker and the thread its event loop runs on."""

    worker: Worker
    thread: threading.Thread


def _agent_durability(agent: Agent[None, str]) -> HatchetDurability[None]:
    """The `HatchetDurability` the suite put on `agent`, whose `workflows` the worker must register."""
    durability = HatchetDurability[None].from_agent(agent)
    assert durability is not None, 'the agent has no HatchetDurability'
    return durability


@dataclass
class HatchetEngine:
    """Hatchet on an embedded engine: a run is a durable task, and recovery resets it to a branch and replays it."""

    hatchet: Hatchet
    name: str = 'hatchet'
    latest: _Run | None = None
    """The latest run, the only one the suite recovers; its worker stays up until the next run starts."""
    _handle: _WorkerHandle | None = field(default=None)

    def durability(self) -> HatchetDurability[None]:
        return HatchetDurability[None](self.hatchet)

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        assert agent.name is not None
        durability = _agent_durability(agent)
        name = agent.name

        @self.hatchet.durable_task(name=name, input_validator=Prompt)
        async def run_agent(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
            result = await agent.run(input.prompt)
            return {'output': result.output}

        workflows = [run_agent, *durability.workflows]
        # Creating and starting a worker touches `multiprocessing` and installs signal handlers, which block, so the
        # previous worker is stopped and the new one started off the event loop.
        await anyio.to_thread.run_sync(self._restart_worker, workflows)

        _DISPATCHED.clear()
        ref = await start(run_agent, prompt)
        await finished_in_olap(self.hatchet, ref.workflow_run_id)
        task_external_id = await self._task_external_id(ref.workflow_run_id)
        result: _Result | BaseException
        try:
            # A refusal (`IPythonCodeMode`, `Timers`) surfaces as the durable task's failure, which the suite reads
            # as the run's output and matches against the cell's `Support`, so it's returned, not raised.
            result = _Result((await ref.aio_result())['output'])
        except Exception as error:
            result = _unwrap(error)
        dispatched = list(_DISPATCHED)
        run = self.latest = _Run(ref.workflow_run_id, task_external_id, agent, result)
        return self._engine_run(run, dispatched)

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
        _DISPATCHED.clear()
        await self.hatchet.runs.aio_reset_durable_task(started.task_external_id, node_id=node_id, branch_id=1)
        outputs = await self.hatchet.runs.get_run_ref(started.workflow_run_id).aio_result()
        # The workflow run's result maps each task to its output; the durable task is the only top-level one.
        (durable_output,) = [value for value in outputs.values() if isinstance(value, dict) and 'output' in value]
        started.result = _Result(durable_output['output'])
        return self._engine_run(started, list(_DISPATCHED))

    def _engine_run(self, run: _Run, dispatched: list[tuple[str, bool]]) -> EngineRun:
        """An `EngineRun` from what the durable task dispatched: each operation call is one recorded child task.

        Hatchet exposes no per-child-task names through its run APIs (the task tree and task runs hold only the
        durable task, and the event log numbers entries by `node_id` under the durable task's display name), so the
        units are recorded in process as each operation is dispatched — see `_install_dispatch_recorder`. A replay re-runs the
        durable task's code, dispatching each operation again (served from the log), so recovery records the same.
        """
        prefix = f'{run.agent.name}__'
        units = [name.removeprefix(prefix) for name, failed in dispatched if not failed]
        failed = [name.removeprefix(prefix) for name, failed in dispatched if failed]
        output = run.result.output if isinstance(run.result, _Result) else run.result
        return EngineRun(run.workflow_run_id, output, units, failed=failed)

    async def _task_external_id(self, workflow_run_id: str) -> str:
        details = await self.hatchet.runs.aio_get_details(workflow_run_id)
        (task_run,) = details.task_runs.values()
        return task_run.external_id

    def _restart_worker(self, workflows: list[Any]) -> None:
        """Stop the previous worker and start one serving `workflows`. Runs off the event loop.

        The worker is created here, off the loop, because constructing one touches `multiprocessing`, which blocks;
        its signal setup is neutered in the fixture so it doesn't need the main thread.
        """
        self.stop_worker()
        # A fresh worker name each time, so the engine never routes a case's tasks to the drained previous worker.
        worker: Worker = self.hatchet.worker(f'pai-suite-{uuid4().hex[:12]}', workflows=workflows)
        started = threading.Event()
        start_listener = worker._start_action_listener  # pyright: ignore[reportPrivateUsage]

        def start_action_listener() -> Any:
            process = start_listener()
            started.set()
            return process

        worker._start_action_listener = start_action_listener  # pyright: ignore[reportPrivateUsage]
        thread = threading.Thread(target=worker.start, daemon=True)
        thread.start()
        # real-wait: waits for the worker thread to start its action listener before the case's run is triggered
        assert started.wait(READINESS_WAIT_TIMEOUT), f'Hatchet worker did not start: {worker.status}'
        self._handle = _WorkerHandle(worker, thread)

    def stop_worker(self) -> None:
        """Stop the current worker, terminating its processes if a graceful exit doesn't finish. Runs off the loop."""
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        loop = handle.worker._loop  # pyright: ignore[reportPrivateUsage]
        if loop is not None and loop.is_running():
            exiting = asyncio.run_coroutine_threadsafe(
                handle.worker._exit_gracefully(),  # pyright: ignore[reportPrivateUsage]
                loop,
            )
            try:
                exiting.result(timeout=10)  # real-wait: a graceful exit's budget before the worker is forced down
            except TimeoutError:  # pragma: no cover
                handle.worker._terminate_processes()  # pyright: ignore[reportPrivateUsage]
                loop.call_soon_threadsafe(loop.stop)
        handle.thread.join(timeout=READINESS_WAIT_TIMEOUT)


_DISPATCHED: list[tuple[str, bool]] = []
"""Each durable operation the current run or recovery dispatched, by task name, and whether it raised.

Hatchet runs the durable task's code in the worker thread of this process, so wrapping the operation call records
the units in order; see `HatchetEngine._engine_run`. One list is enough because the suite runs one cell at a time.
"""


def _install_dispatch_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record each durable operation the durable task dispatches, so the suite can read the units it recorded."""
    from pydantic_ai.durable_exec.hatchet._operation_backend import (  # pyright: ignore[reportPrivateUsage]
        HatchetBoundOperation,
    )

    original = HatchetBoundOperation.__call__

    async def recording_call(self: Any, params: Any, *, config: Any = None) -> Any:
        try:
            result = await original(self, params, config=config)
        except BaseException:
            _DISPATCHED.append((self._name, True))  # pyright: ignore[reportPrivateUsage]
            raise
        _DISPATCHED.append((self._name, False))  # pyright: ignore[reportPrivateUsage]
        return result

    monkeypatch.setattr(HatchetBoundOperation, '__call__', recording_call, raising=True)


def _unwrap(error: BaseException) -> BaseException:
    """Unwrap a refusal Hatchet wrapped back into `UserError`, as the suite expects the engine to raise it plainly."""
    message = str(error)
    if 'UserError' in type(error).__name__ or 'does not support durable execution' in message:
        return UserError(message)
    return error


class TestHatchet(BuiltInEngineSuite):
    # Each case starts a Hatchet worker, which spawns a child process; the cost guard needs every test to say so.
    pytestmark = [pytest.mark.anyio, pytest.mark.subprocess(reason='Hatchet starts a worker subprocess per case')]

    support = engine_table('hatchet').support
    recovery = engine_table('hatchet').recovery
    cases = suite_cases(DURABLE_HATCHET, 'hatchet')
    durable_steps = 'hatchet'
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls, tmp_path_factory: pytest.TempPathFactory) -> Iterator[HatchetEngine]:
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
        # Each case's worker is created off the event loop (creating one blocks), so its signal setup, which only
        # works on the main thread and only matters for a standalone worker process's graceful shutdown, is neutered.
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(Worker, '_setup_signal_handlers', lambda self: None, raising=True)
        _install_dispatch_recorder(monkeypatch)
        engine = HatchetEngine(hatchet)
        try:
            yield engine
        finally:
            monkeypatch.undo()
            engine.stop_worker()
            sidecars = list(embedded._active_sidecars)  # pyright: ignore[reportPrivateUsage]
            hatchet.stop_embedded()
            # TODO: `EmbeddedSidecar.stop()` leaves the sidecar's stdin pipe open; drop this once a release closes it.
            for sidecar in sidecars:
                if sidecar.process.stdin is not None:  # pragma: no branch
                    sidecar.process.stdin.close()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True
