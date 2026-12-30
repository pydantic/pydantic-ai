"""`DurableEngineSuite` under Absurd, `TestAbsurd`: every capability case's calls and every scenario, in an Absurd task.

Absurd stores each step's result as a checkpoint in PostgreSQL, and runs a task that failed again from the beginning,
serving each step whose checkpoint it stored from the checkpoint instead of running its body. `AbsurdEngine` runs each
agent in a task on a real Absurd schema (`ABSURD_TEST_DATABASE_URL`, as in `tests/harness/absurd/conftest.py`): the task
fails once the agent has finished, so Absurd retries it, the way it retries a task whose worker crashed. Recovering the
run lets that retry run, from all of the stored checkpoints or only the first few of them, so the steps after the cut run
live. `pydantic_ai_harness.absurd._conformance` declares the cells that aren't `supported`.
`tests/harness/_durable_cases.py` lists the same suite under the other engines.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from pydantic_ai import Agent
from pydantic_ai.durable_exec.conformance import EngineRun

from ..capability_cases import DURABLE_ABSURD, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('absurd_sdk')
pytest.importorskip('psycopg')

from absurd_sdk import AsyncAbsurd, AsyncTaskContext, JsonValue, StepHandle
from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow

from pydantic_ai_harness.absurd import AbsurdDurability

from .absurd.conftest import db_dsn  # noqa: F401  # pyright: ignore[reportUnusedImport]

if TYPE_CHECKING:
    AsyncConn = AsyncConnection[TupleRow]

_TASK = 'suite'
_RAN_AGAIN = ' (ran again)'
"""What a recovered run's unit is suffixed with when its step's body ran instead of returning its checkpoint."""

_FAILED: dict[str, list[str]] = {}
"""The steps whose body raised in a task's latest attempt, by task id. Absurd stores no checkpoint for a step that
raised, so the only record of one is that it began and never completed."""

_BEGUN: dict[str, dict[str, str]] = {}
"""The steps a task has begun and not yet completed in its latest attempt, by task id and checkpoint name, with the step's
name."""

# A sequential engine runs `BackgroundTools`' calls in the foreground, which it warns about; its cell says so.
pytestmark = pytest.mark.filterwarnings('ignore:`BackgroundTools` runs .* in the foreground:UserWarning')

_REPEAT = re.compile(r'#\d+$')
"""What Absurd appends to the name of a step that has run before in the task, to tell its repeats apart."""

_UNIT_SCOPE = re.compile(r'\.unit-[0-9a-f]{16}$')
"""The scope of a step in a concurrent unit, a digest of the unit's key, which names the run and so differs each time."""


@pytest.fixture(scope='module', autouse=True)
def _record_failed_steps() -> Iterator[None]:
    """Record the steps that began and never completed, through the SDK's public `begin_step` and `complete_step`."""
    begin_step = AsyncTaskContext.begin_step
    complete_step = AsyncTaskContext.complete_step

    async def begin(self: AsyncTaskContext, name: str) -> StepHandle:
        handle = await begin_step(self, name)
        if not handle.done:
            _BEGUN.setdefault(self.task_id, {})[handle.checkpoint_name] = name
        return handle

    async def complete(self: AsyncTaskContext, handle: StepHandle, value: object) -> object:
        result = await complete_step(self, handle, value)
        _BEGUN.get(self.task_id, {}).pop(handle.checkpoint_name, None)
        return result

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(AsyncTaskContext, 'begin_step', begin)
        monkeypatch.setattr(AsyncTaskContext, 'complete_step', complete)
        yield
    _FAILED.clear()
    _BEGUN.clear()


class _Recover(Exception):
    """Fails each attempt of a task once the agent has finished, so Absurd retries it, as it retries a crashed worker."""


@dataclass
class _Run:
    """A task the suite started: what its handler runs, and what each attempt returned."""

    queue: str
    task_id: str
    agent: Agent[None, str]
    prompt: str
    outputs: list[str | BaseException] = field(default_factory=list[str | BaseException])
    """What the agent returned or raised in each attempt of the task."""
    record: list[str] = field(default_factory=list[str])
    """The names of the checkpoints the first attempt stored, in the order it stored them."""


@dataclass
class AbsurdEngine:
    """Absurd on a real schema: a run is a task, and recovery is Absurd's retry of it from its stored checkpoints."""

    dsn: str = field(repr=False)
    """Kept out of the repr, so a password in it never reaches a failing test's traceback."""
    conn: AsyncConn = field(repr=False)
    """One persistent autocommit connection shared across the suite's runs."""
    queue: str
    """One shared queue per suite run; each case's task has its own `task_id`."""
    name: str = 'absurd'
    runs: dict[str, _Run] = field(default_factory=dict[str, _Run])
    """The tasks the suite started, by task id."""
    _client_instance: AsyncAbsurd = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client_instance = AsyncAbsurd(self.conn, queue_name=self.queue)
        self._client_instance.register_task(name=_TASK)(self._handle)

    def durability(self) -> AbsurdDurability[None]:
        return AbsurdDurability[None]()

    async def _handle(self, params: JsonValue, ctx: AsyncTaskContext) -> JsonValue:
        """The task's handler, which every attempt runs: the agent, then a failure that makes Absurd retry the task."""
        run = self.runs[ctx.task_id]
        _BEGUN[ctx.task_id] = {}
        try:
            output: str | BaseException = (await run.agent.run(run.prompt)).output
        # No case raises mid-run under this engine since `PydanticAIDocs` is supported (#15623).
        except Exception as error:  # pragma: lax no cover
            output = error
        _FAILED[ctx.task_id] = list(_BEGUN.pop(ctx.task_id).values())
        run.outputs.append(output)
        raise _Recover

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        # No delay between attempts, and enough of them for the suite to recover the run more than once.
        spawned = await self._client_instance.spawn(
            _TASK, None, max_attempts=10, retry_strategy={'kind': 'fixed', 'base_seconds': 0}
        )
        run = self.runs[spawned['task_id']] = _Run(self.queue, spawned['task_id'], agent, prompt)
        await self._attempt(self._client_instance, run)
        engine_run = await self._engine_run(self.conn, run, ran_again=False)
        run.record = [name for name, _ in await self._checkpoints(self.conn, run)]
        return engine_run

    async def cancel_all_runs(self) -> None:
        """Cancel all active retryable tasks in the shared queue during per-test teardown."""
        for task_id in list(self.runs):
            await self._client_instance.cancel_task(task_id)
            self.runs.pop(task_id, None)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Let Absurd retry the task, which runs the handler again from the checkpoints stored in PostgreSQL.

        With `after=k`, only the first `k` checkpoints the first attempt stored are kept, as if the worker had crashed
        there, so the later steps run live.
        """
        started = self.runs[run.id]
        if after is not None:
            await self.conn.execute(
                sql.SQL('DELETE FROM absurd.{} WHERE task_id = %s AND NOT checkpoint_name = ANY(%s)').format(
                    sql.Identifier(f'c_{started.queue}')
                ),
                (started.task_id, started.record[:after]),
            )
        await self._attempt(self._client_instance, started)
        return await self._engine_run(self.conn, started, ran_again=after is None)

    async def close(self) -> None:
        """Drop the suite's shared queue and clear its state."""
        await self._client_instance.drop_queue()
        self.runs.clear()

    async def _attempt(self, client: AsyncAbsurd, run: _Run) -> None:
        """Claim the task's next attempt, as a worker does, and run its handler."""
        attempts = len(run.outputs)
        await client.work_batch(batch_size=1)
        assert len(run.outputs) == attempts + 1, 'Absurd did not claim an attempt of the task'

    async def _checkpoints(self, conn: AsyncConn, run: _Run) -> list[tuple[str, str]]:
        """The task's stored checkpoints in the order they were stored, with the id of the run that stored each."""
        cursor = await conn.execute(
            sql.SQL(
                'SELECT checkpoint_name, owner_run_id FROM absurd.{} '
                "WHERE task_id = %s AND status = 'committed' ORDER BY updated_at"
            ).format(sql.Identifier(f'c_{run.queue}')),
            (run.task_id,),
        )
        return [(name, str(owner)) for name, owner in await cursor.fetchall()]

    async def _engine_run(self, conn: AsyncConn, run: _Run, *, ran_again: bool) -> EngineRun:
        """The steps whose result Absurd checkpointed, and the ones that raised, after the task's latest attempt.

        In a recovery from the whole record, a step the latest attempt checkpointed itself, rather than finding its
        checkpoint stored by an earlier attempt, ran again: it is suffixed `(ran again)`.
        """
        cursor = await conn.execute(
            sql.SQL(
                "SELECT run_id FROM absurd.{} WHERE task_id = %s AND state = 'failed' ORDER BY attempt DESC LIMIT 1"
            ).format(sql.Identifier(f'r_{run.queue}')),
            (run.task_id,),
        )
        row = await cursor.fetchone()
        assert row is not None
        latest = str(row[0])
        prefix = f'{run.agent.name}__'

        def unit(name: str) -> str:
            return _UNIT_SCOPE.sub('.unit', _REPEAT.sub('', name.removeprefix(prefix)))

        units = [
            unit(name) + (_RAN_AGAIN if ran_again and owner == latest else '')
            for name, owner in await self._checkpoints(conn, run)
        ]
        return EngineRun(
            run.task_id, run.outputs[-1], units, failed=[unit(name) for name in _FAILED.get(run.task_id, [])]
        )


@pytest.mark.xdist_group(name='harness-absurd-suite')
class TestAbsurd(BuiltInEngineSuite):
    support = engine_table('absurd').support
    recovery = engine_table('absurd').recovery
    cases = suite_cases(DURABLE_ABSURD)
    durable_steps = 'absurd'
    background_in_foreground = True
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    async def engine(cls, db_dsn: str) -> AsyncIterator[AbsurdEngine]:  # noqa: F811
        queue = f'suite_{uuid.uuid4().hex[:12]}'
        async with await AsyncConnection.connect(db_dsn, autocommit=True) as conn:
            engine = AbsurdEngine(db_dsn, conn, queue)
            await engine._client_instance.create_queue()  # pyright: ignore[reportPrivateUsage]
            try:
                yield engine
            finally:
                await engine.close()

    @pytest.fixture(autouse=True)
    async def _cleanup_tasks(self, engine: AbsurdEngine) -> AsyncIterator[None]:
        yield
        await engine.cancel_all_runs()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return True
