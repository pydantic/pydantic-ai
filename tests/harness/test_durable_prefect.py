"""`DurableEngineSuite` under Prefect, `TestPrefect`: every capability case's calls and every scenario, in a flow.

Prefect runs each function tool, model request and durable operation in a task, and recovers a flow run by retrying
it: a task whose cache key the earlier attempt recorded returns its recorded result instead of running again.
`PrefectEngine` runs each agent in a flow that waits after its first attempt; recovering the run lets it fail, so
Prefect retries it, the way it retries a flow run that crashed. `pydantic_ai.durable_exec.prefect._conformance`
declares the cells that aren't `supported`. `tests/harness/test_durable_tool_io.py` runs the same suite under DBOS,
and `tests/harness/test_durable_temporal_replay.py` under Temporal.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

import pytest

from pydantic_ai import Agent
from pydantic_ai._utils import now_utc, override_now_utc
from pydantic_ai.durable_exec.conformance import EngineRun

from ..capability_cases import DURABLE_PREFECT, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

pytest.importorskip('prefect')

from prefect import flow
from prefect.client.schemas.objects import State
from prefect.context import FlowRunContext
from prefect.task_engine import AsyncTaskRunEngine, BaseTaskRunEngine

from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [pytest.mark.xdist_group(name='prefect'), pytest.mark.usefixtures('prefect_test_server')]

_FINAL_STATES: dict[UUID, list[tuple[int, str, State]]] = {}
"""The final state of each task run, by flow run id, in the order they ended, with the order its task was called in:
Prefect records them on its server through the task-run recorder, which the session's test server turns off."""

_CALLED: dict[int, int] = {}
"""The order each live task-run engine was created in, by its `id`: the order its task was called in, which, unlike
the order the runs end in, a background task finishing before or after a concurrent model request doesn't change."""

_RAN_AGAIN = ' (ran again)'
"""What a recovered run's unit is suffixed with when its task ran instead of returning its recorded result."""

_RUN_BOOKKEEPING = ('__default_run_id', '__run_start_time')
"""The tasks every run records for itself, named after its agent: they hold the run's id and start time, so a retry
continues the same run. Like the run's model requests, they're left out of what a case's calls record."""


@pytest.fixture(scope='module', autouse=True)
def _record_final_states() -> Iterator[None]:
    # `__post_init__` is defined on the generic base, so it's read from its namespace, typed for the engine it runs on.
    post_init: Callable[[AsyncTaskRunEngine[..., object]], None] = vars(BaseTaskRunEngine)['__post_init__']
    set_state = AsyncTaskRunEngine[..., object].set_state
    called = itertools.count()

    def numbering(self: AsyncTaskRunEngine[..., object]) -> None:
        post_init(self)
        _CALLED[id(self)] = next(called)

    async def recording(self: AsyncTaskRunEngine[..., object], state: State, force: bool = False) -> State:
        new = await set_state(self, state, force)
        if new.is_final() and self.task_run is not None and self.task_run.flow_run_id is not None:
            _FINAL_STATES.setdefault(self.task_run.flow_run_id, []).append((_CALLED[id(self)], self.task.name, new))
        return new

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(AsyncTaskRunEngine, '__post_init__', numbering)
        monkeypatch.setattr(AsyncTaskRunEngine, 'set_state', recording)
        yield
    _FINAL_STATES.clear()
    _CALLED.clear()


class _Recover(Exception):
    """Fails a flow's first attempt once the suite recovers its run, so Prefect retries it."""


@dataclass
class _Flow:
    """A flow run the suite started: its first attempt's run, and what lets its retry go."""

    task: asyncio.Task[None]
    agent_name: str
    """The run's agent's name, which prefixes the tasks a capability names after it, such as a workspace's token."""
    recover: asyncio.Event = field(default_factory=asyncio.Event)
    recovered: asyncio.Future[str | BaseException] = field(default_factory=asyncio.Future[str | BaseException])
    seen: int = 0
    """How many task runs the attempts so far ended, so a retry's own are told apart."""


@dataclass
class PrefectEngine:
    """Prefect, on the session's test server: a run is a flow run, and recovery is its retry."""

    name: str = 'prefect'
    flows: dict[str, _Flow] = field(default_factory=dict[str, _Flow])
    """The flows waiting to be recovered, by flow run id."""

    def durability(self) -> PrefectDurability[None]:
        return PrefectDurability[None]()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        first: asyncio.Future[tuple[UUID, str | BaseException]] = asyncio.Future()
        attempts = 0
        started: _Flow | None = None
        # The clock this run stamps with, fixed on the first attempt: a retry in a later hour would otherwise
        # stamp `LogfireMCP`'s current-hour instruction differently, miss the model-request cache key, and
        # re-run every unit from the first model request on (#18364). The product fix is tracked separately.
        pinned_now: datetime | None = None

        # The flow returns nothing to persist: its output, which may be an error, goes to the suite directly.
        @flow(name=f'{agent.name}_suite', retries=1, retry_delay_seconds=0)
        async def run_agent() -> None:
            nonlocal attempts, pinned_now
            attempts += 1
            if pinned_now is None:
                pinned_now = now_utc()
            fixed_now = pinned_now
            try:
                with override_now_utc(lambda: fixed_now):
                    output: str | BaseException = (await agent.run(prompt)).output
            # No case raises mid-run under this engine since `PydanticAIDocs` is supported (#15623).
            except Exception as error:  # pragma: lax no cover
                output = error
            if attempts == 1:
                context = FlowRunContext.get()
                assert context is not None and context.flow_run is not None
                first.set_result((context.flow_run.id, output))
                assert started is not None
                await started.recover.wait()
                raise _Recover
            assert started is not None
            started.recovered.set_result(output)

        assert agent.name is not None
        started = _Flow(asyncio.create_task(run_agent()), agent.name)
        # The flow can end before its first attempt hands the run over, if it raises outside the agent run.
        await asyncio.wait({first, started.task}, return_when=asyncio.FIRST_COMPLETED)
        # Only a flow that fails outside the agent run gets here.
        if not first.done():  # pragma: no cover
            started.task.result()
            raise AssertionError('the flow ended before its first attempt finished the agent run')
        flow_run_id, output = first.result()
        self.flows[str(flow_run_id)] = started
        units, failed = await self._units(flow_run_id, started)
        return EngineRun(str(flow_run_id), output, units, failed=failed)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        assert after is None, 'Prefect retries a whole flow run'
        started = self.flows.pop(run.id)
        output = await self._retry(started)
        units, failed = await self._units(UUID(run.id), started)
        return EngineRun(run.id, output, units, failed=failed)

    async def close(self) -> None:
        """Let every flow the suite didn't recover end, so none outlives the server."""
        # Every flow the suite starts is recovered, so this only catches one a failing case left behind.
        for started in self.flows.values():  # pragma: lax no cover
            await self._retry(started)
        self.flows.clear()

    @staticmethod
    async def _retry(started: _Flow) -> str | BaseException:
        """Let a flow's first attempt fail, and return what its retry's agent run returned or raised."""
        started.recover.set()
        # As in `run`, the flow can end without its retry handing the output over, so wait on either.
        await asyncio.wait({started.recovered, started.task}, return_when=asyncio.FIRST_COMPLETED)
        # Only a flow whose retry never reaches the agent run's end gets here.
        if not started.recovered.done():  # pragma: no cover
            started.task.result()
            raise AssertionError('the flow ended before its retry finished the agent run')
        await started.task
        return started.recovered.result()

    async def _units(self, flow_run_id: UUID, started: _Flow) -> tuple[list[str], list[str]]:
        """The tasks the latest attempt recorded a result for, and the ones that failed, in the order they were called.

        In a retry, a task that ran again instead of returning its recorded result is suffixed `(ran again)`.
        """
        ended = _FINAL_STATES.get(flow_run_id, [])
        new, started.seen = sorted(ended[started.seen :], key=lambda ended: ended[0]), len(ended)
        retry = started.seen > len(new)
        prefix = f'{started.agent_name}__'
        units = [
            name.removeprefix(prefix) + (_RAN_AGAIN if retry and state.name != 'Cached' else '')
            for _, name, state in new
            if state.is_completed() and not name.endswith(_RUN_BOOKKEEPING)
        ]
        failed = [name.removeprefix(prefix) for _, name, state in new if state.is_failed()]
        return units, failed


class TestPrefect(BuiltInEngineSuite):
    support = engine_table('prefect').support
    recovery = engine_table('prefect').recovery
    cases = suite_cases(DURABLE_PREFECT, 'prefect')
    durable_steps = 'prefect'
    model_request_units = (
        'Model Request: function:respond:stream_response',
        'Model Request (Streaming): function:respond:stream_response',
    )

    @pytest.fixture(scope='class')
    @classmethod
    async def engine(cls) -> AsyncIterator[PrefectEngine]:
        engine = PrefectEngine()
        yield engine
        await engine.close()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return False  # Prefect retries a whole flow run; it can't resume one from part of it.

    @pytest.fixture
    def blockbuster_enabled(self) -> bool:
        return False  # `@flow` reads the decorated function's source file, as the other Prefect flow tests note.
