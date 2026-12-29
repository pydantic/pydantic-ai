"""`DurableEngineSuite` under DBOS, `TestDBOS`: every capability case's calls and every scenario, in a DBOS workflow.

DBOS runs function tools in workflow code, so a capability's tool I/O is only recorded when the
capability routes it through a `durable_operation` or a workspace call. `DBOSEngine` runs each agent in
a workflow, and recovers it by forking the workflow from a step, the way recovering a committed run
re-executes it from after its last recorded step. `pydantic_ai.durable_exec.dbos._conformance` declares
the cells that aren't `supported`. `tests/harness/test_durable_temporal_replay.py` runs the same suite
under Temporal, and `tests/harness/test_durable_prefect.py` under Prefect.

Planning's tools also run with an event stream handler, whose steps for the events a tool emits must
replay in their recorded order. Shell's `shell` tool names its job in workflow code, so a recovered
workflow must report the job it started.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Generator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, AgentStreamEvent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, ValidatedToolArgs, durable_operation
from pydantic_ai.durable_exec.conformance import EngineRun, Recovery, Support
from pydantic_ai.messages import CapabilityEvent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conformance import CALLS as HARNESS_CALLS, HarnessDurableEngineSuite
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanCompletedEvent,
    PlanItem,
    Planning,
    PlanStatusChangedEvent,
)
from pydantic_ai_harness.pydantic_ai_docs import PydanticAIDocs
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.shell import Shell
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import Instrumented
from tests.harness._recording_durability import RecordingDurability

from ..capability_cases import DURABLE_DBOS, engine_table
from ._durable_cases import BuiltInEngineSuite, suite_cases

# Module scope registers the DBOS workflows, which DBOS requires before launch.
try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)


def _launch(directory: Path, name: str) -> DBOS:
    config: DBOSConfig = {'name': name, 'system_database_url': f'sqlite:///{directory / "dbos.sqlite"}'}
    return launch_dbos(config)


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    instance = _launch(tmp_path, 'durable_tool_io')
    try:
        yield instance
    finally:
        DBOS.destroy()


_ENGINE_AGENTS: dict[str, Agent[None, str]] = {}
"""The agents `DBOSEngine` runs, by name, which its one workflow looks up."""


@DBOS.workflow(name='durable_engine_suite_run')
async def _run_agent(agent_name: str, prompt: str) -> str:
    return (await _ENGINE_AGENTS[agent_name].run(prompt)).output


@dataclass
class DBOSEngine:
    """DBOS, launched on SQLite: a run is a workflow, and recovery forks it from a step."""

    name: str = 'dbos'
    agent_names: dict[str, str] = field(default_factory=dict[str, str])
    """The name of the agent each workflow runs, by workflow id."""

    def durability(self) -> DBOSDurability[None]:
        return DBOSDurability[None]()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        assert agent.name is not None
        _ENGINE_AGENTS[agent.name] = agent
        workflow_id = str(uuid.uuid4())
        self.agent_names[workflow_id] = agent.name
        try:
            with SetWorkflowID(workflow_id):
                output: str | BaseException = await _run_agent(agent.name, prompt)
        # No case or scenario fails a DBOS run now, but the suite judges a failing one by what it raised.
        except Exception as error:  # pragma: lax no cover
            output = error
        units, failed = await self._units(workflow_id)
        return EngineRun(workflow_id, output, units, failed=failed)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        steps = await _recorded_steps(run.id)
        if after is not None and after < len(steps):
            start = steps[after]['function_id']
        else:
            start = max((step['function_id'] for step in steps), default=0) + 1
        handle = await DBOS.fork_workflow_async(run.id, start)
        self.agent_names[handle.workflow_id] = self.agent_names[run.id]
        try:
            # The default 1s result poll would add up to a second on top of the internal queue's own poll.
            output: str | BaseException = await handle.get_result(polling_interval_sec=0.01)
        # As in `run`: no recovery fails under DBOS now.
        except Exception as error:  # pragma: lax no cover
            output = error
        units, failed = await self._units(handle.workflow_id)
        return EngineRun(handle.workflow_id, output, units, failed=failed)

    async def _units(self, workflow_id: str) -> tuple[list[str], list[str]]:
        """The steps whose result DBOS recorded, and the ones it recorded an error for."""
        prefix = f'{self.agent_names[workflow_id]}__'
        steps = await _recorded_steps(workflow_id)
        units = [step['function_name'].removeprefix(prefix) for step in steps if step['error'] is None]
        failed = [step['function_name'].removeprefix(prefix) for step in steps if step['error'] is not None]
        return units, failed


async def _recorded_steps(workflow_id: str) -> list[StepInfo]:
    """The workflow's steps, without the concurrent-units probe every workspace run records, so cases don't pin it."""
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    return [step for step in steps if step['function_name'] != 'DBOS.patch-pydantic_ai:concurrent_units']


@pytest.mark.xdist_group(name='harness-dbos-tool-io')
class TestDBOS(BuiltInEngineSuite):
    support = engine_table('dbos').support
    recovery = engine_table('dbos').recovery
    cases = suite_cases(DURABLE_DBOS)
    durable_steps = 'dbos'
    background_in_foreground = True
    model_request_units = ('model.request', 'model.request_stream')

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls, tmp_path_factory: pytest.TempPathFactory) -> Generator[DBOSEngine, None, None]:
        _launch(tmp_path_factory.mktemp('dbos'), 'durable_engine_suite')
        try:
            yield DBOSEngine()
        finally:
            DBOS.destroy()
            _ENGINE_AGENTS.clear()


@dataclass
class _RestartingDBOSEngine(DBOSEngine):
    """DBOS, with a recovery that runs the workflow again from its start, repeating every completed step."""

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        return await super().recover(run, after=0)


class TestTheSuiteCountsTheHarnessStores(HarnessDurableEngineSuite):
    """A recovery that repeats a public case's store writes fails its cell, with no `count_requests` of the engine's.

    So the check a third-party engine relies on, that a recovery repeats no request, isn't vacuous for the Harness
    cases whose tools write to a store.
    """

    cases = {name: HARNESS_CALLS[name] for name in ('Memory', 'Planning')}
    support = dict.fromkeys(
        cases,
        Support('broken', 'its recovery runs the case again', match='recovery made a request again', issue=14514),
    )
    test_scenario = None  # pyright: ignore[reportAssignmentType]

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls, tmp_path_factory: pytest.TempPathFactory) -> Generator[DBOSEngine, None, None]:
        _launch(tmp_path_factory.mktemp('dbos'), 'durable_engine_suite_counts')
        try:
            yield _RestartingDBOSEngine()
        finally:
            DBOS.destroy()
            _ENGINE_AGENTS.clear()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return False


class TestARestartReadsTheWorkLogOnceMore(HarnessDurableEngineSuite):
    """A restarting engine passes the `WorkLog` case: its restart reads the log once more, as the first run did.

    The case reads two ranges of the log, which the Harness suite counts by range, so the restart's reads count under
    the same keys as the first run's, and a correct restart isn't taken for a repeat.
    """

    cases = {'WorkLog': HARNESS_CALLS['WorkLog']}
    support = {}
    recovery = Recovery('restart', 'its recovery runs the case again', issue=14514)
    test_scenario = None  # pyright: ignore[reportAssignmentType]

    @pytest.fixture(scope='class')
    @classmethod
    def engine(cls, tmp_path_factory: pytest.TempPathFactory) -> Generator[DBOSEngine, None, None]:
        _launch(tmp_path_factory.mktemp('dbos'), 'durable_engine_suite_restarts')
        try:
            yield _RestartingDBOSEngine()
        finally:
            DBOS.destroy()
            _ENGINE_AGENTS.clear()

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        return False


def _call_tools(*calls: tuple[str, dict[str, Any]]) -> FunctionModel:
    """A model that calls every tool in `calls` in one response, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        if len([message for message in messages if isinstance(message, ModelRequest)]) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=name) for name, args in calls])

    return FunctionModel(respond)


def _workflow(agent: Agent[None, str]) -> Callable[[], Awaitable[str]]:
    @DBOS.workflow(name=f'{agent.name}_workflow')
    async def run() -> str:
        return (await agent.run('go')).output

    return run


_SHELL_DIRECTORY = Path(tempfile.mkdtemp(prefix='harness_durable_tool_io_shell_'))
_SHELL_AGENT = Agent(
    _call_tools(('shell', {'command': 'echo one >> side-effects.txt', 'mode': 'background'})),
    name='shell_agent',
    deps_type=type(None),
    capabilities=[LocalWorkspace[None](str(_SHELL_DIRECTORY)), Shell[None](tools=['shell']), DBOSDurability[None]()],
)
_shell_returns: list[str] = []


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


@DBOS.workflow(name='shell_agent_workflow')
async def _shell_workflow() -> str:
    result = await _SHELL_AGENT.run('go')
    _shell_returns.extend(
        str(part.content)
        for message in result.new_messages()
        for part in message.parts
        if part.part_kind == 'tool-return'
    )
    if len(_shell_returns) == 1:
        raise _ProcessCrash
    return result.output


async def test_dbos_recovery_reports_the_same_shell_job(dbos: DBOS) -> None:
    """The `shell` tool runs in workflow code, so a recovered workflow must name the job its replayed launch started."""
    _shell_returns.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _shell_workflow()

    # Resuming the pending workflow re-executes it under the same ID, the way recovery does.
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'
    first, recovered = _shell_returns
    assert recovered == first
    status = next(line for line in first.splitlines() if line.startswith('Status: '))
    status_path = Path(status.removeprefix('Status: '))
    assert status_path.exists()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: detached shell job writes side-effects.txt asynchronously
        while json.loads(status_path.read_text(encoding='utf-8')).get('exit_code') is None:
            await anyio.sleep(0.01)  # pragma: lax no cover
    assert (_SHELL_DIRECTORY / 'side-effects.txt').read_text().splitlines() == ['one']


@pytest.fixture
def docs_agent(tmp_path: Path) -> Agent[None, str]:
    """Reads one page from a local docs directory. Not async, since it writes the page."""
    (tmp_path / 'hooks.md').write_text('# Hooks', encoding='utf-8')
    return Agent(
        _call_tools(('read_pyai_docs', {'topic': 'hooks'})),
        name='docs_agent',
        deps_type=type(None),
        capabilities=[
            LocalWorkspace[None](tmp_path),
            PydanticAIDocs[None](local_docs_path=tmp_path),
            DBOSDurability[None](),
        ],
    )


async def test_dbos_recovers_a_docs_read_recorded_before_it_was_confined(
    dbos: DBOS, docs_agent: Agent[None, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before `PydanticAIDocs` looked up real paths recovers without the steps it never recorded.

    Answering `False` for the patch stands in for the code before the upgrade, which never asked it.
    """
    engine = DBOSEngine()
    marker = 'pydantic_ai_harness.pydantic_ai_docs.confined_reads'
    patch = DBOS.patch_async

    async def before_the_patch(patch_name: str) -> bool:
        return patch_name != marker and await patch(patch_name)

    with monkeypatch.context() as before_upgrade:
        before_upgrade.setattr(DBOS, 'patch_async', before_the_patch)
        recorded = await engine.run(docs_agent, 'go')
    assert recorded.output == 'done'
    # One workspace call for the page, and none for real paths.
    assert recorded.units == [
        'capability__workspace.call',
        'model.request',
        'capability__workspace.call',
        'model.request',
    ]

    # After every step, before the last model request, and before the page read.
    for after in (None, 3, 2):
        recovered = await engine.recover(recorded, after=after)
        assert (recovered.output, recovered.units) == ('done', recorded.units)


@pytest.mark.parametrize(
    ('mode', 'command', 'old_calls', 'calls'),
    [
        pytest.param('foreground', 'echo one', 19, 9, id='foreground'),
        # Silent, as an empty log isn't read and the call doesn't wait for the command to write one.
        pytest.param('background', 'true', 13, 9, id='background'),
    ],
)
async def test_dbos_recovers_a_shell_call_recorded_before_it_read_its_log_once(
    dbos: DBOS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, command: str, old_calls: int, calls: int
) -> None:
    """A workflow recorded before `shell` read its log once recovers with the workspace calls it recorded.

    Answering `False` for the patch stands in for the code before the upgrade, which never asked it. Not a VCR test:
    it pins the steps DBOS records for a tool call, not a model's behavior.
    """
    engine = DBOSEngine()
    marker = 'pydantic_ai_harness:shell_single_log_read'
    patch = DBOS.patch_async
    agent = Agent(
        _call_tools(('shell', {'command': command, 'mode': mode})),
        name=f'shell_{mode}_agent',
        deps_type=type(None),
        capabilities=[
            LocalWorkspace[None](tmp_path),
            Shell[None](tools=['shell'], max_log_bytes=1_000_000),
            DBOSDurability[None](),
        ],
    )

    async def before_the_patch(patch_name: str) -> bool:
        return patch_name != marker and await patch(patch_name)

    with monkeypatch.context() as before_upgrade:
        before_upgrade.setattr(DBOS, 'patch_async', before_the_patch)
        recorded = await engine.run(agent, 'go')
    assert recorded.output == 'done'
    assert recorded.units.count('capability__workspace.call') == old_calls

    # After every step, before the last model request, and before the last read of the log.
    last = len(recorded.units)
    for after in (None, last - 1, last - 2):
        recovered = await engine.recover(recorded, after=after)
        assert (recovered.output, recovered.units) == ('done', recorded.units)

    upgraded = await engine.run(agent, 'go')
    assert upgraded.output == 'done'
    assert upgraded.units.count('capability__workspace.call') == calls


class _SlowReadPlanStore(InMemoryPlanStore):
    """A plan store whose `get_item` waits, once a plan tool has emitted `last_event`, until it's handled.

    It stands in for a read slow enough that the event stream handler's steps for the tool's events
    all start while it is in flight. A replay returns the recorded read without calling the store.
    The status tools read before emitting, so only a regression makes the wait.
    """

    def __init__(self, last_event: tuple[type[PlanStatusChangedEvent | PlanCompletedEvent], str]) -> None:
        super().__init__()
        self.last_event = last_event
        self.released = asyncio.Event()
        """Cleared when the tool emits `last_event` and set again once the handler has handled it."""
        self.released.set()

    def is_last_event(self, event: object) -> bool:
        event_type, task_id = self.last_event
        return isinstance(event, event_type) and event.item.id == task_id

    async def get_item(self, item_id: str) -> PlanItem | None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self.released.wait()
        return await super().get_item(item_id)


class _AuditToolCalls(AbstractCapability[None]):
    """Makes one durable call after each tool call, as an auditing capability would."""

    id = 'audit'

    @durable_operation('record')
    async def record(self, tool_name: str) -> None:
        pass

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        await self.record(call.tool_name)
        return result


def _plan_event_agent(
    name: str,
    update: tuple[str, dict[str, Any]],
    last_event: tuple[type[PlanStatusChangedEvent | PlanCompletedEvent], str],
    *extra: AbstractCapability[None],
) -> tuple[Agent[None, str], _SlowReadPlanStore]:
    """An agent that writes a two-step plan, makes the `update` plan tool call, then answers."""
    calls = [('write_plan', {'items': [{'id': 'a', 'content': 'Survey'}, {'id': 'b', 'content': 'Draft'}]}), update]

    # An `event_stream_handler` makes the run stream its model responses.
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        turn = len([message for message in messages if isinstance(message, ModelRequest)]) - 1
        if turn < len(calls):
            tool_name, args = calls[turn]
            yield {0: DeltaToolCall(name=tool_name, json_args=json.dumps(args), tool_call_id=tool_name)}
        else:
            yield 'done'

    store = _SlowReadPlanStore(last_event)

    async def handle(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if store.is_last_event(event):
                store.released.set()

    agent = Agent(
        FunctionModel(stream_function=stream),
        name=name,
        deps_type=type(None),
        capabilities=[Planning[None](store=store), *extra, DBOSDurability[None](event_stream_handler=handle)],
    )
    return agent, store


_PLAN_EVENT_AGENTS: dict[str, tuple[Agent[None, str], _SlowReadPlanStore]] = {
    'update_task_statuses': _plan_event_agent(
        'plan_statuses_agent',
        (
            'update_task_statuses',
            {'updates': [{'task_id': 'a', 'status': 'completed'}, {'task_id': 'b', 'status': 'in_progress'}]},
        ),
        (PlanStatusChangedEvent, 'b'),
    ),
    # A single update reads one step back, so another capability's hook supplies the second durable
    # call that could follow the tool's events.
    'update_task_status': _plan_event_agent(
        'plan_status_agent',
        ('update_task_status', {'task_id': 'a', 'status': 'completed'}),
        (PlanCompletedEvent, 'a'),
        _AuditToolCalls(),
    ),
}
_PLAN_EVENT_WORKFLOWS = {key: _workflow(agent) for key, (agent, _) in _PLAN_EVENT_AGENTS.items()}


@pytest.mark.parametrize('scenario', sorted(_PLAN_EVENT_AGENTS))
async def test_dbos_recovery_replays_plan_tool_events_in_recorded_order(
    scenario: str, dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan tool emits its events after its last store call, so their handler steps keep their order.

    DBOS runs a function tool in workflow code and starts a handler step for each event the tool
    emits while the tool is still running. Both draw step numbers from one counter. The first
    durable call the tool call makes after emitting is numbered before any handler step, but a
    second one is numbered after however many handler steps fit into the first one's I/O: a store
    round trip live, a journal lookup on replay.
    """
    _, store = _PLAN_EVENT_AGENTS[scenario]
    # A replay re-emits `last_event` without rerunning the handler, so a previous run can leave it closed.
    store.released.set()
    emit = RunContext.emit
    last_event_emits = 0

    async def emit_marking_last_event(self: RunContext[None], event: CapabilityEvent, /) -> CapabilityEvent:
        nonlocal last_event_emits
        if store.is_last_event(event):
            last_event_emits += 1
            store.released.clear()
        return await emit(self, event)

    monkeypatch.setattr(RunContext, 'emit', emit_marking_last_event)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await _PLAN_EVENT_WORKFLOWS[scenario]() == 'done'
    # The status tools read before emitting, so the wait never engages: pin both sides of the
    # scaffolding before the fork's replay re-emits `last_event` without rerunning the handler.
    assert last_event_emits == 1, 'the tool should emit `last_event` once through the patched `emit`'
    assert store.released.is_set(), 'the handler never handled `last_event`'

    steps = await dbos.list_workflow_steps_async(workflow_id)
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'


class _IsolatingDurability(RecordingDurability):
    """Isolates concurrent tool calls as a start-order engine does, but gives them no unit (the base `dispatch_concurrent_unit`)."""

    engine_spec = replace(RecordingDurability.engine_spec, steps_identified_by_start_order=True)

    def isolates_tool_calls(self, ctx: RunContext[object]) -> bool:
        return self.in_durable_context


def _calling(*names: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=name) for name in names])

    return FunctionModel(respond)


async def test_nested_calls_run_one_at_a_time_but_not_another_run_s_calls() -> None:
    """Where a run isolates tool calls, the calls its tools make run one at a time; another run's calls don't."""
    modes: dict[str, str] = {}
    inner: Agent[object, str] = Agent(_calling('inner_tool'), name='inner')

    @inner.tool
    async def inner_tool(ctx: RunContext[object]) -> str:
        assert ctx.tool_manager is not None
        modes['inner run'] = ctx.tool_manager.get_parallel_execution_mode()
        return 'inner'

    outer: Agent[object, str] = Agent(_calling('delegate'), name='outer', capabilities=[_IsolatingDurability()])

    @outer.tool
    async def delegate(ctx: RunContext[object]) -> str:
        assert ctx.tool_manager is not None
        modes['nested in outer run'] = ctx.tool_manager.get_parallel_execution_mode()
        return (await inner.run('go')).output

    assert (await outer.run('go')).output == 'done'
    assert modes == {'nested in outer run': 'sequential', 'inner run': 'parallel'}


async def test_isolated_calls_run_as_usual_where_the_engine_gives_no_unit() -> None:
    """An engine whose `dispatch_concurrent_unit` returns `None` runs a response's concurrent calls as it would anyway."""
    started = {'first': anyio.Event(), 'second': anyio.Event()}

    async def meet(name: str, other: str) -> str:
        started[name].set()
        # Only returns if the other call starts while this one is running.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started[other].wait()
        return name

    agent: Agent[object, str] = Agent(
        _calling('first', 'second'), name='isolated', capabilities=[_IsolatingDurability()]
    )

    @agent.tool_plain
    async def first() -> str:
        return await meet('first', 'second')

    @agent.tool_plain
    async def second() -> str:
        return await meet('second', 'first')

    assert (await agent.run('go')).output == 'done'


class _UndeclaredDBOSDurability(DBOSDurability[None]):
    """`DBOSDurability`, whose spec doesn't say DBOS identifies steps by the order they start in."""

    engine_spec = replace(DBOSDurability.engine_spec, steps_identified_by_start_order=False)


class _UndeclaredDBOSEngine(DBOSEngine):
    def durability(self) -> DBOSDurability[None]:
        return _UndeclaredDBOSDurability()


async def test_the_suite_fails_a_start_order_engine_that_does_not_say_so(dbos: DBOS) -> None:
    """Concurrent calls swap their recorded results on DBOS, so the suite fails it unless its spec declares it."""
    with pytest.raises(
        AssertionError, match=r'returned another unit.s recorded result.*set `steps_identified_by_start_order`'
    ):
        await TestDBOS().test_concurrent_units_keep_their_results(_UndeclaredDBOSEngine())
    with pytest.raises(pytest.skip.Exception, match='sets `steps_identified_by_start_order`'):
        await TestDBOS().test_concurrent_units_keep_their_results(DBOSEngine())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one `AGENTS.md` at its root. Not async, since it writes the file."""
    root = tmp_path / 'repo'
    (root / '.git').mkdir(parents=True)
    (root / 'AGENTS.md').write_text('Root rules.', encoding='utf-8')
    return root


async def test_dbos_recovers_a_repo_context_load_recorded_before_it_looked_up_each_path_once(
    dbos: DBOS, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before `RepoContext` looked up each path once recovers with the repeated calls it recorded.

    Answering `False` for the patch stands in for the code before the upgrade, which never asked it. Not a VCR test:
    it pins the steps DBOS records as a run starts, not a model's behavior.
    """
    repo_agent = Agent(
        TestModel(custom_output_text='done'),
        name='repo_agent',
        deps_type=type(None),
        capabilities=[LocalWorkspace[None](repo), RepoContext[None](), DBOSDurability[None]()],
    )
    engine = DBOSEngine()
    marker = 'pydantic_ai_harness:repo_context_load_once'
    patch = DBOS.patch_async

    async def before_the_patch(patch_name: str) -> bool:
        return patch_name != marker and await patch(patch_name)

    with monkeypatch.context() as before_upgrade:
        before_upgrade.setattr(DBOS, 'patch_async', before_the_patch)
        recorded = await engine.run(repo_agent, 'go')
    assert recorded.output == 'done'
    assert recorded.units.count('capability__workspace.call') == snapshot(12)

    # After every step, before the model request, and in the middle of the load.
    last = len(recorded.units)
    for after in (None, last - 1, last - 4):
        recovered = await engine.recover(recorded, after=after)
        assert (recovered.output, recovered.units) == ('done', recorded.units)

    upgraded = await engine.run(repo_agent, 'go')
    assert upgraded.output == 'done'
    assert upgraded.units.count('capability__workspace.call') == snapshot(7)


async def test_dbos_replay_exports_no_spans_for_a_repo_context_load(
    dbos: DBOS, repo: Path, instrumented: Instrumented
) -> None:
    """Each workspace call of a load is traced in the step that makes it, so replaying the steps traces none again.

    Not a VCR test: it checks spans, which no provider response shows.
    """
    instrumentation, exporter = instrumented(False)
    agent = Agent(
        TestModel(custom_output_text='done'),
        name='traced_repo_agent',
        deps_type=type(None),
        capabilities=[LocalWorkspace[None](repo), RepoContext[None](), DBOSDurability[None](), instrumentation],
    )

    def workspace_spans() -> list[str]:
        return [span.name for span in exporter.get_finished_spans() if span.name.startswith('workspace ')]

    engine = DBOSEngine()
    recorded = await engine.run(agent, 'go')
    assert recorded.output == 'done'
    assert workspace_spans() == snapshot(
        [
            'workspace read_bytes',
            'workspace realpath',
            'workspace exists',
            'workspace stat',
            'workspace realpath',
            'workspace read_bytes',
        ]
    )

    exporter.clear()
    recovered = await engine.recover(recorded)
    assert recovered.output == 'done'
    assert workspace_spans() == []
