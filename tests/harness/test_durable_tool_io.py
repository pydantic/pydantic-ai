"""Every capability case's calls, run in a DBOS workflow: `DURABLE_DBOS`, half of D1.

DBOS runs function tools in workflow code, so a capability's tool I/O is only recorded when the
capability routes it through a `durable_operation` or a workspace call. Each case in
`tests/capability_cases.py` and `tests/harness/capability_cases.py` with `calls` makes them in a DBOS
workflow, one per response, then re-executes the workflow from after its last recorded step, the way
recovering a committed run does. No request may be made again, and the steps the run recorded must be
the ones the case's `durable_steps.dbos` lists. `tests/harness/test_durable_temporal_replay.py` runs
the same calls under Temporal.

Planning's tools also run with an event stream handler, whose steps for the events a tool emits must
replay in their recorded order. Shell's `shell` tool names its job in workflow code, so a recovered
workflow must report the job it started.

Prefect runs function tools in their own durable unit, which needs the toolset's `id`; until a Prefect
suite runs the calls, the construction test below checks every case Temporal runs supplies one.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import uuid
import warnings
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Generator
from dataclasses import replace
from pathlib import Path
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, AgentStreamEvent, RunContext, ToolDefinition, UserError
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, ValidatedToolArgs, durable_operation
from pydantic_ai.messages import CapabilityEvent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanCompletedEvent,
    PlanItem,
    Planning,
    PlanStatusChangedEvent,
)
from pydantic_ai_harness.shell import Shell
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._recording_durability import RecordingDurability

from ..append_only import skip_unless_installed
from ..capability_cases import DURABLE_DBOS, DURABLE_TEMPORAL, SCENARIO_RUNS, Scenario
from ._contracts import CASES, assert_cell_holds, contract_cases
from ._durable_cases import (
    assert_scenario_cell,
    build_case,
    counting_requests,
    installed,
    journal_breaks,
    observe_run,
    scenario_agent,
    scenario_breaks,
    streaming_one_call_per_response,
)

# Module scope builds the agents and registers their DBOS workflows, which DBOS requires before launch.
try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from pydantic_ai.durable_exec.prefect import PrefectDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos or prefect not installed', allow_module_level=True)


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_tool_io',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


def _call_tools(*calls: tuple[str, dict[str, Any]]) -> FunctionModel:
    """A model that calls every tool in `calls` in one response, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        if len([message for message in messages if isinstance(message, ModelRequest)]) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=name) for name, args in calls])

    return FunctionModel(respond)


def _case_agent(name: str) -> Agent[None, str] | str:
    calls = CASES[name].calls
    assert calls is not None
    directory = Path(tempfile.mkdtemp(prefix=f'harness_durable_tool_io_{name}_'))
    capabilities = build_case(name, directory)
    durability = DBOSDurability[None]()
    if any(cap.durable_unsupported_reason(durability.engine_spec) is not None for cap in capabilities):
        with pytest.raises(UserError, match='does not support durable execution') as exc_info:
            Agent(
                streaming_one_call_per_response(calls.made, calls.model_profile),
                name=f'{name}_agent',
                deps_type=type(None),
                capabilities=[*capabilities, durability],
            )
        return str(exc_info.value)
    return Agent(
        streaming_one_call_per_response(calls.made, calls.model_profile),
        name=f'{name}_agent',
        deps_type=type(None),
        capabilities=[*capabilities, durability],
    )


_AGENTS: dict[str, Agent[None, str]] = {}
"""The agent that makes each case's calls, for every case `DURABLE_DBOS` applies to whose dependency is installed."""
_BUILD_ERRORS: dict[str, str] = {}
"""The refusal each case's agent raised when it was built, which the case's `refused` cell must name."""
for _name, _case in CASES.items():
    if not (DURABLE_DBOS.applies(_name, _case) and installed(_name)):
        continue
    _built = _case_agent(_name)
    if isinstance(_built, str):
        _BUILD_ERRORS[_name] = _built
    else:
        _AGENTS[_name] = _built


def _workflow(agent: Agent[None, str]) -> Callable[[], Awaitable[str]]:
    @DBOS.workflow(name=f'{agent.name}_workflow')
    async def run() -> str:
        return (await agent.run('go')).output

    return run


_WORKFLOWS = {key: _workflow(agent) for key, agent in _AGENTS.items()}


@pytest.fixture
def count_requests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[], Counter[str]]:
    return counting_requests(monkeypatch, tmp_path)


def _after_last_step(steps: list[StepInfo]) -> int:
    """The `start_step` that re-executes a workflow from after its last recorded step, the way recovery does.

    Calling it again under the same ID is no replay: DBOS returns the stored result without running it. A fork reuses
    the steps before `start_step`, so starting past the last one's ID reuses every recorded step.
    """
    return steps[-1]['function_id'] + 1


async def _run_and_recover(
    name: str, dbos: DBOS, count_requests: Callable[[], Counter[str]]
) -> tuple[Counter[str], Counter[str], list[str]]:
    """The requests the case's first run made, those made by then and on recovery, and the steps the run recorded."""
    skip_unless_installed(name, CASES[name].requires)
    calls = CASES[name].calls
    assert calls is not None
    workflow_id = str(uuid.uuid4())
    with warnings.catch_warnings():
        if 'dbos' in calls.foreground_under:
            # The calls run in the foreground, and each run, the first and the recovered one, says so.
            warnings.filterwarnings('ignore', message=r'.* in the foreground', category=UserWarning)
        with SetWorkflowID(workflow_id):
            assert await _WORKFLOWS[name]() == 'done'
        first_run = count_requests()
        assert first_run == Counter(calls.durable_steps.requests), (
            f'the calls made {dict(first_run)}, not each of {calls.durable_steps.requests} once'
        )

        steps = await dbos.list_workflow_steps_async(workflow_id)
        handle = await DBOS.fork_workflow_async(workflow_id, _after_last_step(steps))
        # The default 1s result poll would add up to a second on top of the internal queue's own poll.
        assert await handle.get_result(polling_interval_sec=0.01) == 'done'
    return first_run, count_requests(), [step['function_name'] for step in steps]


@pytest.mark.parametrize('name', contract_cases(DURABLE_DBOS, runs_calls=True))
async def test_dbos_recovery_does_not_repeat_tool_requests(
    name: str, dbos: DBOS, count_requests: Callable[[], Counter[str]]
) -> None:
    if name in _BUILD_ERRORS:
        assert_cell_holds('dbos', DURABLE_DBOS, name, [f'agent construction refused: {_BUILD_ERRORS[name]}'])
        return
    first_run, recovered, steps = await _run_and_recover(name, dbos, count_requests)
    calls = CASES[name].calls
    assert calls is not None
    breaks = [] if recovered == first_run else [f'recovery made a request again: {first_run} became {recovered}']
    breaks += journal_breaks(
        # Every workflow with a workspace probes for concurrent units when its run starts, whatever its calls, so the
        # cases don't each pin that marker.
        [step for step in steps if step != 'DBOS.patch-pydantic_ai:concurrent_units'],
        prefix=f'{_AGENTS[name].name}__',
        model_requests=('model.request_stream',) if calls.durable_steps.streams else ('model.request',),
        calls=len(calls.made),
        follow_ups=calls.follow_ups_under('dbos'),
        expected=calls.durable_steps.dbos,
        engine='dbos',
    )
    assert_cell_holds('dbos', DURABLE_DBOS, name, breaks)


def _scenario_workflow(scenario: Scenario) -> Callable[[], Awaitable[list[str]]]:
    agent = scenario_agent(scenario, DBOSDurability[None]())

    @DBOS.workflow(name=f'{agent.name}_workflow')
    async def run() -> list[str]:
        return await observe_run(agent)

    return run


_SCENARIO_WORKFLOWS = {scenario: _scenario_workflow(scenario) for scenario in SCENARIO_RUNS}


@pytest.mark.parametrize('scenario', sorted(SCENARIO_RUNS))
async def test_a_scenario_observes_the_same_after_dbos_recovery(scenario: Scenario, dbos: DBOS) -> None:
    """The events and enqueued messages a run observes come back the same, each once, when recovery re-executes it."""
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        first = await _SCENARIO_WORKFLOWS[scenario]()
    steps = await dbos.list_workflow_steps_async(workflow_id)
    handle = await DBOS.fork_workflow_async(workflow_id, _after_last_step(steps))
    recovered = await handle.get_result(polling_interval_sec=0.01)
    assert_scenario_cell('dbos', scenario, scenario_breaks(scenario, first, recovered))


# Parametrized, so the browser-use CI job's `-k BrowserUse` selects it.
@pytest.mark.parametrize('name', ['BrowserUse'])
async def test_dbos_recovery_sends_the_browser_agents_requests_again(
    name: str, dbos: DBOS, count_requests: Callable[[], Counter[str]]
) -> None:
    """The break `DURABLE_DBOS` exempts `BrowserUse` for: recovery sends both browser-agent requests again (#14885).

    Once #14885 is fixed this fails, along with the exemption: delete both.
    """
    first_run, recovered, _ = await _run_and_recover(name, dbos, count_requests)
    assert name in DURABLE_DBOS.exempt
    assert recovered - first_run == Counter({'model.unprompted_request.3': 1, 'model.unprompted_request.4': 1})


async def test_dbos_recovery_sends_the_sub_agents_delegate_request_again(
    dbos: DBOS, count_requests: Callable[[], Counter[str]]
) -> None:
    """The break `DURABLE_DBOS` exempts `SubAgents` for: a plain delegation runs inline in the workflow, so recovery
    sends the delegate's model request again (#16919). Its steps are otherwise the ones its case lists.

    Once #16919 is fixed this fails, along with the cell: delete both.
    """
    first_run, recovered, steps = await _run_and_recover('SubAgents', dbos, count_requests)
    assert 'SubAgents' in DURABLE_DBOS.exempt
    assert recovered - first_run == Counter({'sub_agents.helper': 1})
    calls = CASES['SubAgents'].calls
    assert calls is not None
    assert (
        journal_breaks(
            steps,
            prefix=f'{_AGENTS["SubAgents"].name}__',
            model_requests=('model.request',),
            calls=len(calls.made),
            follow_ups=calls.follow_ups_under('dbos'),
            expected=calls.durable_steps.dbos,
            engine='dbos',
        )
        == []
    )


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
    assert Path(status.removeprefix('Status: ')).exists()
    assert (_SHELL_DIRECTORY / 'side-effects.txt').read_text().splitlines() == ['one']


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


@pytest.mark.parametrize(
    'name',
    [name for name, case in sorted(CASES.items()) if DURABLE_TEMPORAL.applies(name, case)],
)
def test_prefect_wraps_every_toolset_temporal_does(name: str, tmp_path: Path) -> None:
    """Prefect, like Temporal, runs each function tool in its own unit, named after the toolset's `id`, so it refuses
    the same id-less toolsets."""
    skip_unless_installed(name, CASES[name].requires)
    capabilities = build_case(name, tmp_path)
    prefect = PrefectDurability[None]()
    if any(cap.durable_unsupported_reason(prefect.engine_spec) is not None for cap in capabilities):
        with pytest.raises(UserError, match='does not support durable execution'):
            Agent(
                _call_tools(),
                name=f'wrapped_{uuid.uuid4().hex}',
                deps_type=type(None),
                capabilities=[*capabilities, prefect],
            )
        return
    Agent(
        _call_tools(),
        name=f'wrapped_{uuid.uuid4().hex}',
        deps_type=type(None),
        capabilities=[*capabilities, prefect],
    )


class _IsolatingDurability(RecordingDurability):
    """Gives concurrent tool calls units of their own, as an engine that identifies units by start order does."""

    engine_spec = replace(RecordingDurability.engine_spec, _steps_identified_by_start_order=True)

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
