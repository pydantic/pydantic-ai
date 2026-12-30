"""`DurableEngineSuite` under pgtask, `TestPGTask`: every capability case's calls and every scenario, in a pgtask task.

pgtask stores each step's result as a checkpoint in PostgreSQL, and runs a task that failed again from the beginning,
serving each step whose checkpoint it stored from the checkpoint instead of running its body. `PGTaskEngine` runs each
agent in a task on a real pgtask schema (`PGTASK_TEST_DATABASE_URL`, as in `tests/harness/pgtask/conftest.py`): the task
fails once the agent has finished, so pgtask retries it, the way it retries a task whose worker crashed. Recovering the
run lets that retry run, from all of the stored checkpoints or only the first few of them, so the steps after the cut
run live. `pydantic_ai_harness.pgtask._conformance` declares the cells that aren't `supported`.
`tests/harness/_durable_cases.py` lists the same suite under the other engines.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import count
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..capability_cases import DURABLE_PGTASK, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('pgtask')
pytest.importorskip('psycopg')

import anyio
from pgtask import Client, JSONValue, Task, TaskDefinition, TaskRegistry, Worker
from psycopg import AsyncConnection
from psycopg.rows import TupleRow

from pydantic_ai_harness.pgtask import PGTaskDurability

from .pgtask._task import StepKey
from .pgtask.conftest import pgtask_dsn  # noqa: F401  # pyright: ignore[reportUnusedImport]

if TYPE_CHECKING:
    AsyncConn = AsyncConnection[TupleRow]

# A sequential engine runs `BackgroundTools`' calls in the foreground, which it warns about; its cell says so.
pytestmark = pytest.mark.filterwarnings('ignore:`BackgroundTools` runs .* in the foreground:UserWarning')

_TASK = 'suite'
_RAN_AGAIN = ' (ran again)'
"""What a recovered run's unit is suffixed with when its step's body ran instead of returning its checkpoint."""

_UNIT_SCOPE = re.compile(r'\.unit-[0-9a-f]{16}$')
"""The scope of a step in a concurrent unit, a digest of the unit's key, which names the run and so differs each time."""

_FAILED: dict[str, list[str]] = {}
"""The steps whose body raised in a task's latest attempt, by task id. pgtask stores no checkpoint for a step that
raised, so the only record of one is the error that propagated out of its body."""

_RAN: dict[str, list[StepKey]] = {}
"""The steps whose body ran in a task's latest attempt, by task id: a step pgtask served from its checkpoint isn't
one."""


_STARTED: dict[str, dict[StepKey, int]] = {}
"""The order a task's steps started in, by task id. A tool's step runs beside the agent's own, so they store their
checkpoints in whichever order they finish, and a checkpoint's `created_at` can tie: the pins follow the order the steps
started in."""

_ORDER = count()


@pytest.fixture(scope='module', autouse=True)
def _record_steps() -> Iterator[None]:
    step = Task.step

    async def recording(
        self: Task, name: str, operation: Callable[[], Awaitable[object]], occurrence: int = 0
    ) -> object:
        async def body() -> object:
            _RAN.setdefault(self.id, []).append((name, occurrence))
            try:
                return await operation()
            except Exception:
                _FAILED.setdefault(self.id, []).append(name)
                raise

        _STARTED.setdefault(self.id, {}).setdefault((name, occurrence), next(_ORDER))
        return await step(self, name, body, occurrence)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(Task, 'step', recording)
        yield
    _FAILED.clear()
    _RAN.clear()
    _STARTED.clear()


class _Recover(Exception):
    """Fails each attempt of a task once the agent has finished, so pgtask retries it, as it retries a crashed
    worker."""


@dataclass
class _Run:
    """A task the suite started: what its handler runs, and what each attempt returned."""

    task_id: str
    agent: Agent[None, str]
    prompt: str
    outputs: list[str | BaseException] = field(default_factory=list[str | BaseException])
    """What the agent returned or raised in each attempt of the task."""
    record: list[StepKey] = field(default_factory=list[StepKey])
    """The checkpoints the first attempt stored, in the order it stored them."""


@dataclass
class PGTaskEngine:
    """pgtask on a real schema: a run is a task, and recovery is pgtask's retry of it from its stored checkpoints.

    One worker works every task the suite starts, on a queue of the engine's own. A pgtask `Task` holds its worker's
    connection pool, and an attempt's `Task` outlives it wherever the attempt left a reference to it (a background
    task an MCP client started copies the context that holds it, for one). A worker per attempt would leave those pools
    open, one per such attempt, until the server runs out of connections.
    """

    dsn: str = field(repr=False)
    """Kept out of the repr, so a password in it never reaches a failing test's traceback."""
    conn: AsyncConn = field(repr=False)
    """One persistent autocommit connection shared across the suite's runs."""
    client: Client = field(repr=False)
    """Kept out of the repr too, as it holds the same DSN."""
    registry: TaskRegistry
    name: str = 'pgtask'
    runs: dict[str, _Run] = field(default_factory=dict[str, _Run])
    """The tasks the suite started, by task id."""
    definition: TaskDefinition[JSONValue, JSONValue] = field(init=False)

    def __post_init__(self) -> None:
        # The retry is due an hour after each failure, so the worker never claims it before `recover` makes it due.
        self.definition = self.registry.task(_TASK, retry_delay=3600)(self._handle)

    def durability(self) -> PGTaskDurability[None]:
        return PGTaskDurability[None]()

    async def _handle(self, task: Task, payload: JSONValue) -> JSONValue:
        """The task's handler, which every attempt runs: the agent, then a failure that makes pgtask retry the task."""
        del payload
        run = self.runs[task.id]
        _FAILED[task.id] = []
        _RAN[task.id] = []
        try:
            output: str | BaseException = (await run.agent.run(run.prompt)).output
        # No case raises mid-run under this engine since `PydanticAIDocs` is supported (#15623).
        except Exception as error:  # pragma: lax no cover
            output = error
        run.outputs.append(output)
        raise _Recover

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        # Enough attempts for the suite to recover the run more than once. The task is due only once its run is
        # registered, so the worker never claims it before the handler can find it.
        later = datetime.now(UTC) + timedelta(hours=1)
        handle = await self.client.enqueue(self.definition.request(None, max_attempts=10, run_at=later))
        run = self.runs[handle.id] = _Run(handle.id, agent, prompt)
        await self._attempt(run)
        run.record = await self._checkpoints(run)
        # No step had a checkpoint when the first attempt began, so none of its steps ran again.
        return await self._engine_run(run, retained=set())

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Let pgtask retry the task, which runs the handler again from the checkpoints stored in PostgreSQL.

        With `after=k`, only the first `k` checkpoints the first attempt stored are kept, as if the worker had crashed
        there, so the later steps run live.
        """
        started = self.runs[run.id]
        if after is not None:
            for name, occurrence in started.record[after:]:
                await self.conn.execute(
                    'DELETE FROM pgtask.checkpoints WHERE task_id = %s AND step_name = %s AND occurrence = %s',
                    (started.task_id, name, occurrence),
                )
                # The retry runs it again, after the steps kept.
                _STARTED[started.task_id].pop((name, occurrence))
        retained = set(await self._checkpoints(started))
        await self._attempt(started)
        return await self._engine_run(started, retained=retained)

    async def _make_due(self, run: _Run) -> None:
        """Make the task's pending attempt due now, so the worker claims it."""
        await self.conn.execute(
            "UPDATE pgtask.tasks SET run_at = statement_timestamp() WHERE id = %s AND state = 'pending'",
            (run.task_id,),
        )

    async def _attempt(self, run: _Run) -> None:
        """Make the task's pending attempt due, and wait for the worker to claim it and for that attempt to fail.

        The attempts are counted before the task is due, so an attempt that ends before the wait starts still counts.
        """
        attempts = len(run.outputs)
        await self._make_due(run)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # real-wait: the worker is a native thread pool, so the task's state in Postgres is all there is to await
            while not await self._failed_attempt(run, attempts + 1):  # real-wait: see above
                await anyio.sleep(0.01)  # real-wait: see above
        assert len(run.outputs) == attempts + 1, 'pgtask did not claim an attempt of the task'

    async def _failed_attempt(self, run: _Run, attempt: int) -> bool:
        """Whether the task's attempt `attempt` has ended in a failure that pgtask will retry."""
        cursor = await self.conn.execute('SELECT attempt, state FROM pgtask.tasks WHERE id = %s', (run.task_id,))
        row = await cursor.fetchone()
        assert row is not None
        return row == (attempt, 'pending')

    async def _checkpoints(self, run: _Run) -> list[StepKey]:
        """The task's stored checkpoints, in the order their steps started."""
        cursor = await self.conn.execute(
            'SELECT step_name, occurrence FROM pgtask.checkpoints WHERE task_id = %s', (run.task_id,)
        )
        stored = [(name, occurrence) for name, occurrence in await cursor.fetchall()]
        return sorted(stored, key=_STARTED.get(run.task_id, {}).__getitem__)

    async def _engine_run(self, run: _Run, *, retained: set[StepKey]) -> EngineRun:
        """The steps whose result pgtask checkpointed, and the ones that raised, after the task's latest attempt.

        A step that had a checkpoint when the attempt began, and whose body ran in it anyway, ran again: it is suffixed
        `(ran again)`. A step after the cut runs live because it has no checkpoint, which isn't a repeat.
        """
        prefix = f'{run.agent.name}__'
        ran = set(_RAN[run.task_id])

        def unit(name: str) -> str:
            return _UNIT_SCOPE.sub('.unit', name.removeprefix(prefix))

        units = [
            unit(name) + (_RAN_AGAIN if (name, occurrence) in retained and (name, occurrence) in ran else '')
            for name, occurrence in await self._checkpoints(run)
        ]
        return EngineRun(
            run.task_id, run.outputs[-1], units, failed=[unit(name) for name in _FAILED.get(run.task_id, [])]
        )


@pytest.mark.xdist_group(name='harness-pgtask-suite')
class TestPGTask(BuiltInEngineSuite):
    support = engine_table('pgtask').support
    recovery = engine_table('pgtask').recovery
    cases = suite_cases(DURABLE_PGTASK)
    durable_steps = 'pgtask'
    background_in_foreground = True
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    async def engine(cls, pgtask_dsn: str) -> AsyncIterator[PGTaskEngine]:  # noqa: F811
        # pgtask's `Client` cannot be closed, so the class holds one for all of its runs.
        client = await Client.connect(pgtask_dsn, max_query_connections=1)
        async with await AsyncConnection.connect(pgtask_dsn, autocommit=True) as conn:
            engine = PGTaskEngine(pgtask_dsn, conn, client, TaskRegistry(queue_name=f'suite_{uuid4().hex[:12]}'))
            worker = Worker(pgtask_dsn, engine.registry, concurrency=1, poll_interval=0.01, max_query_connections=4)
            async with anyio.create_task_group() as tg:
                tg.start_soon(worker.run)
                try:
                    yield engine
                finally:
                    worker.shutdown()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True
