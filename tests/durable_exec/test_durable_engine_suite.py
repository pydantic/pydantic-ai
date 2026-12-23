"""How `DurableEngineSuite` judges a cell, with a stand-in engine: what each level and recovery mode accepts.

`TestDBOS` (`tests/harness/test_durable_tool_io.py`) and `TestTemporal` (`tests/harness/test_durable_temporal_replay.py`)
run the suite end to end; these check the judgements their engines don't reach, such as a `restart` recovery.
They run a stand-in engine and scripted model, with no provider exchange to record, so none is a VCR test.
Each drives the suite through its public `test_case` and `test_scenario`, with a stand-in `DurableEngine` that returns
the `EngineRun`s and recoveries a test scripts, and the `support` and `recovery` tables and `cases` it declares.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pydantic_ai import Agent, CustomEvent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.conformance import CALLS, SCENARIO_RUNS, Calls, CapabilityBuilder, ScenarioRun
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalOperationNamer,
    OperationConfigRole,
)
from pydantic_ai.durable_exec._support import fell_back, ran_in_foreground
from pydantic_ai.durable_exec.conformance import (
    ANSWER,
    PROMPT,
    DurableEngineSuite,
    EngineRun,
    Recovery,
    Support,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

REFUSAL = UserError('not supported inside a durable unit')
RAISED = f'the run raised UserError: {REFUSAL}'


class _Config:
    """Never asked: the stand-in's agents run outside any durable context, so no operation is dispatched."""

    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> None:
        raise NotImplementedError

    def for_tool(
        self, role: OperationConfigRole, *, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> None:
        raise NotImplementedError


class _Backend(CallableOperationBackend[None]):
    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        raise NotImplementedError


class _Durability(BaseDurabilityCapability[None]):
    """The durability the stand-in engine puts on each agent: it runs nothing durably."""

    engine_spec = DurabilityEngineSpec(
        engine_name='stand-in',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
        wrapped_toolset_kinds=frozenset(),
    )

    @property
    def in_durable_context(self) -> bool:
        return False

    def get_durable_operation_backend(self) -> _Backend:
        return _Backend(namer=JournalOperationNamer(self.name), config=_Config())


@dataclass(kw_only=True)
class _Said(CustomEvent):
    text: str


def _builds_nothing(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    return []


def _refused_at_build(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    raise REFUSAL


def _script(follow_ups: int = 0) -> Calls:
    return Calls((('work', {}),), build=_builds_nothing, follow_ups=follow_ups)


def _works(act: Callable[[RunContext[None]], Awaitable[None]]) -> Calls:
    """Calls whose `work` call runs `act`, with the run's context."""

    def build(directory: Path, /) -> Sequence[AbstractToolset[None]]:
        async def work(ctx: RunContext[None]) -> str:
            await act(ctx)
            return 'ok'

        return [FunctionToolset([work], id='work')]

    return Calls((('work', {}),), build=build)


@dataclass
class _Engine:
    """Returns the runs it's given, in order: the first run, then each recovery.

    It runs the agent itself, so that the suite's recorder and the model's requests see a run, for the first run
    with `executes` and for each recovery with `reruns`.
    """

    runs: list[EngineRun]
    executes: bool = False
    reruns: bool = False
    name: str = 'stand-in'
    afters: list[int | None] = field(default_factory=list[int | None])
    agent: Agent[None, str] | None = None

    def durability(self) -> BaseDurabilityCapability[None]:
        return _Durability()

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        self.agent = agent
        if self.executes:
            await agent.run(prompt)
        return self.runs.pop(0)

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        self.afters.append(after)
        if self.reruns:
            assert self.agent is not None
            await self.agent.run(PROMPT)
        return self.runs.pop(0)


def _counted(*counts: dict[str, int]) -> Callable[[], Mapping[str, int]]:
    """The `count_requests` fixture's value: it returns `counts` in order, one per read the suite makes."""
    remaining = list(counts)
    return lambda: remaining.pop(0)


def _suite(support: dict[str, Support] | None = None, /, **attributes: object) -> DurableEngineSuite:
    suite_type = type('Suite', (DurableEngineSuite,), {'support': support or {}, **attributes})
    return suite_type()


async def _judge(
    suite: DurableEngineSuite,
    engine: _Engine,
    *counts: dict[str, int],
    directory: Path,
    can_fork_mid_run: bool = True,
    name: str = 'case',
    foreground: bool = False,
) -> None:
    """Run the cell `name` of `suite`, a case unless the suite has it as a scenario, under `engine`."""
    test = suite.test_scenario if name in suite.scenarios else suite.test_case
    # What the suite's autouse fixture keeps from `runs_background_in_foreground` when pytest runs the test.
    suite._runs_background_in_foreground = foreground  # pyright: ignore[reportPrivateUsage]
    await test(name, engine, can_fork_mid_run, _counted(*counts), directory)


async def _breaks(
    engine: _Engine,
    *counts: dict[str, int],
    directory: Path,
    script: Calls | None = None,
    can_fork_mid_run: bool = True,
    overrides: Mapping[str, object] | None = None,
    foreground: bool = False,
) -> list[str]:
    """How the run and its recovery break a `supported` cell: what its failure message lists, or nothing."""
    suite = _suite(cases={'case': script or _script()}, **(overrides or {}))
    try:
        await _judge(
            suite, engine, *counts, directory=directory, can_fork_mid_run=can_fork_mid_run, foreground=foreground
        )
    except AssertionError as error:
        return str(error).partition('\nassert')[0].removeprefix('case under stand-in: ').split('; ')
    return []


async def test_a_supported_cell_must_not_break(tmp_path: Path) -> None:
    """A `supported` cell fails on any break the run or its recovery shows.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    other = EngineRun('', 'other')
    engine = _Engine([other, other])
    with pytest.raises(AssertionError, match="case under stand-in: the run returned 'other', not 'done'"):
        await _judge(_suite(cases={'case': _script()}), engine, {}, {}, {}, directory=tmp_path)
    assert await _breaks(_Engine([EngineRun('', ANSWER)] * 2), {}, {}, {}, directory=tmp_path) == []


async def test_a_limited_cell_checks_its_limit(tmp_path: Path) -> None:
    """A `limited` cell must not break either, and its `check` asserts the limit.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def check(run: EngineRun) -> None:
        assert run.units == ['tool']

    cell = Support('limited', 'runs in the foreground', check=check, issue=1)
    suite = _suite({'case': cell}, cases={'case': _script()})
    held = EngineRun('', ANSWER, ['tool'])
    await _judge(suite, _Engine([held, held]), {}, {}, {}, directory=tmp_path)
    exceeded = EngineRun('', ANSWER, ['model'])
    with pytest.raises(AssertionError):
        await _judge(suite, _Engine([exceeded, exceeded]), {}, {}, {}, directory=tmp_path)


async def test_a_refused_cell_must_refuse_before_it_records_anything(tmp_path: Path) -> None:
    """A `refused` cell needs a matching `UserError`, raised before the run records anything.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    cell = Support('refused', 'unit', match='inside a durable', issue=1)
    suite = _suite({'case': cell}, cases={'case': _script()})
    refused = EngineRun('', REFUSAL, ['model'])
    await _judge(suite, _Engine([refused, refused]), {}, {}, directory=tmp_path)
    answered = EngineRun('', ANSWER)
    with pytest.raises(AssertionError, match='no longer raises'):
        await _judge(suite, _Engine([answered, answered]), {}, {}, {}, directory=tmp_path)
    lost = EngineRun('', REFUSAL)
    with pytest.raises(AssertionError, match='not before it records anything'):
        await _judge(suite, _Engine([refused, lost]), {}, {}, directory=tmp_path)


async def test_a_broken_cell_must_still_show_its_symptom(tmp_path: Path) -> None:
    """A `broken` cell needs a break matching its symptom, so it fails once the bug is fixed.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite({'case': Support('broken', 'loses an event', match='lost', issue=1)}, cases={'case': _script()})
    run = EngineRun('', ANSWER, observed=['event:a'])
    await _judge(suite, _Engine([run, EngineRun('', ANSWER)]), {}, {}, {}, directory=tmp_path)
    with pytest.raises(AssertionError, match='it now passes'):
        await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)
    other = EngineRun('', 'other')
    with pytest.raises(AssertionError, match=r"no longer shows 'lost': update its cell \(the run returned 'other'"):
        await _judge(suite, _Engine([other, other]), {}, {}, {}, directory=tmp_path)


async def test_a_broken_cell_fails_on_a_break_its_symptom_does_not_explain(tmp_path: Path) -> None:
    """A `broken` cell's other checks still apply: a break its `match` doesn't explain fails it, naming that break.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite({'case': Support('broken', 'loses an event', match='lost', issue=1)}, cases={'case': _script()})
    run = EngineRun('', 'other', observed=['event:a'])
    with pytest.raises(AssertionError) as error:
        await _judge(suite, _Engine([run, EngineRun('', 'other')]), {}, {}, {}, directory=tmp_path)
    assert str(error.value).partition('\nassert')[0] == (
        f"case under stand-in breaks beyond 'lost': the run returned 'other', not {ANSWER!r}"
    )


async def test_an_untested_cell_fails(tmp_path: Path) -> None:
    """An `untested` cell is a failure, not a skip.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite({'case': Support('untested', 'no suite', issue=1)}, cases={'case': _script()})
    run = EngineRun('', ANSWER)
    with pytest.raises(pytest.fail.Exception, match='run it, or declare it'):
        await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)


async def test_an_unlisted_cell_can_be_pending(tmp_path: Path) -> None:
    """With `unlisted='pending'`, an unlisted cell passes if nothing breaks, and is an xfail if something does.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite(unlisted='pending', cases={'case': _script()})
    run = EngineRun('', ANSWER)
    await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)
    other = EngineRun('', 'other')
    with pytest.raises(pytest.xfail.Exception, match='declare its support'):
        await _judge(suite, _Engine([other, other]), {}, {}, {}, directory=tmp_path)


async def test_the_first_run_must_answer_once_and_record_the_pinned_units(tmp_path: Path) -> None:
    """The first run must answer, make each counted request once and record the pinned units.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_units(self: DurableEngineSuite, name: str) -> tuple[str, ...]:
        return ('tool',)

    def model_request_unit(self: DurableEngineSuite, name: str) -> str:
        return 'model'

    pinned = {'model_request_unit': model_request_unit, 'expected_units': expected_units}
    run = EngineRun('', 'other', ['model', 'tool', 'model'])
    searched = {'search': 2}
    assert await _breaks(
        _Engine([run, run, run]), searched, searched, searched, directory=tmp_path, overrides=pinned
    ) == [
        f"the run returned 'other', not {ANSWER!r}",
        "a request was made more than once: {'search': 2}",
    ]
    followed = EngineRun('', ANSWER, ['model', 'tool', 'model', 'model'])
    engine = _Engine([followed, followed, followed])
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=_script(follow_ups=1), overrides=pinned) == []
    assert engine.afters == [None, 2]
    drifted = EngineRun('', ANSWER, ['model', 'other'])
    assert await _breaks(_Engine([drifted, drifted, drifted]), {}, {}, {}, directory=tmp_path, overrides=pinned) == [
        'the run recorded 1 `model` units, not one per call, one per follow-up and one to answer',
        "the calls record ('other',), not ('tool',). A recorded name is what a run from an earlier release recovers "
        'by: change it only with a compatibility note',
    ]


@dataclass
class _AsksTimes(_Engine):
    """Runs the agent `asks` times for the first run, each run asking the model once more."""

    asks: int = 1

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        for _ in range(self.asks):
            await agent.run(prompt)
        return self.runs.pop(0)


async def test_a_backgrounded_call_follows_up_unless_the_engine_runs_it_in_the_foreground(tmp_path: Path) -> None:
    """A case whose calls cause a follow-up asks the model once more for it, and not with
    `runs_background_in_foreground`; a count that matches the other setting says which to use.

    The case makes no call and declares one follow-up, so each time the stand-in runs the agent, it asks the model once:
    once is a run in the foreground, and twice one in the background.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    script = Calls((), build=_builds_nothing, follow_ups=1)
    run = EngineRun('', ANSWER)

    # With the fixture, a cell of the case's capability declares the limit, as the suite requires.
    declared = {'support': {'case.scenario': Support('limited', 'runs inline', check=lambda run: None, issue=1)}}

    async def breaks(asks: int, *, foreground: bool, overrides: Mapping[str, object] | None = None) -> list[str]:
        engine = _AsksTimes([run, run], asks=asks)
        if overrides is None and foreground:
            overrides = declared
        return await _breaks(
            engine, {}, {}, {}, directory=tmp_path, script=script, foreground=foreground, overrides=overrides
        )

    assert await breaks(2, foreground=False) == []
    assert await breaks(1, foreground=True) == []
    assert await breaks(1, foreground=False) == [
        'the run asked its model 1 times, not 2: once per call, per follow-up and to answer. No follow-up came, as '
        'when the engine runs a backgrounded call in the foreground: if it does, return `True` from the '
        '`runs_background_in_foreground` fixture'
    ]
    assert await breaks(2, foreground=True) == [
        'the run asked its model 2 times, not 1: once per call, per follow-up and to answer. A follow-up came, so the '
        'engine ran a backgrounded call in the background, but the `runs_background_in_foreground` fixture returns '
        '`True`'
    ]
    assert await breaks(3, foreground=False) == [
        'the run asked its model 3 times, not 2: once per call, per follow-up and to answer'
    ]
    # A `limited` cell owns its model request count.
    limited = {'support': {'case': Support('limited', 'asks once', check=lambda run: None, issue=1)}}
    assert await breaks(1, foreground=False, overrides=limited) == []
    # The case's own `limited` cell declares the limit the fixture needs, as a scenario's does.
    assert await breaks(1, foreground=True, overrides=limited) == []


@pytest.mark.parametrize('cell_name', ['case', 'case.scenario'])
@pytest.mark.parametrize(
    ('foreground', 'cell', 'error'),
    [
        (True, Support('supported'), r'returns `True` under stand-in, but `support` declares them `supported`'),
        (
            False,
            Support('limited', 'runs inline', check=ran_in_foreground, issue=1),
            r'returns `False` under stand-in, but `support` limits them by `ran_in_foreground`',
        ),
    ],
)
async def test_runs_background_in_foreground_agrees_with_the_cells(
    foreground: bool, cell: Support, error: str, cell_name: str, tmp_path: Path
) -> None:
    """A case whose calls cause follow-ups fails while `runs_background_in_foreground` disagrees with its
    capability's cells, its own or its scenarios'.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    cases = {'case': Calls((), build=_builds_nothing, follow_ups=1), 'other': _script()}
    support = {cell_name: cell, 'other.scenario': cell}
    with pytest.raises(pytest.fail.Exception, match=rf'{error}: {re.escape(cell_name)}$'):
        await _judge(_suite(support, cases=cases), _Engine([]), directory=tmp_path, foreground=foreground)
    if foreground:
        # A cell `support` leaves out is `supported`, so the fixture needs one declared `limited`.
        with pytest.raises(pytest.fail.Exception, match=r'declares no case cell `limited`'):
            await _judge(_suite(cases=cases), _Engine([]), directory=tmp_path, foreground=True)
    # A case without follow-ups isn't judged by its cells.
    other = EngineRun('', ANSWER)
    suite = _suite(support, cases=cases)
    await _judge(suite, _Engine([other, other]), {}, {}, {}, directory=tmp_path, name='other', foreground=foreground)


async def test_a_limited_cell_owns_its_model_request_count(tmp_path: Path) -> None:
    """A `limited` cell's run may record fewer model request units than the suite counts: its `check` asserts them.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_units(self: DurableEngineSuite, name: str) -> tuple[str, ...]:
        return ('fallback', 'tool')

    def model_request_unit(self: DurableEngineSuite, name: str) -> str:
        return 'model'

    cell = Support('limited', 'the fallback replaces a request', check=fell_back('model', 'fallback'), issue=1)
    suite = _suite(
        {'case': cell}, cases={'case': _script()}, model_request_unit=model_request_unit, expected_units=expected_units
    )
    fallback = EngineRun('', ANSWER, ['fallback', 'tool', 'model'])
    await _judge(suite, _Engine([fallback, fallback, fallback]), {}, {}, {}, directory=tmp_path)
    twice = EngineRun('', ANSWER, ['fallback', 'tool', 'model', 'model'])
    with pytest.raises(AssertionError, match='the run recorded 2 `model` and 1 `fallback` units'):
        await _judge(suite, _Engine([twice, twice, twice]), {}, {}, {}, directory=tmp_path)


async def test_a_unit_named_after_the_model_request_unit_counts_as_a_model_request(tmp_path: Path) -> None:
    """A unit that starts with the model request unit and a `:` is a model request, such as a fallback model's.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_units(self: DurableEngineSuite, name: str) -> tuple[str, ...]:
        return ('tool',)

    def model_request_unit(self: DurableEngineSuite, name: str) -> str:
        return 'model'

    pinned = {'model_request_unit': model_request_unit, 'expected_units': expected_units}
    fallback = EngineRun('', ANSWER, ['model: step', 'tool', 'model: fallback'])
    engine = _Engine([fallback, fallback, fallback])
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, overrides=pinned) == []
    # Only a `:` after the name makes it a model request: a unit that merely shares the prefix is one of the case's.
    lookalike = EngineRun('', ANSWER, ['model', 'tool', 'model', 'models'])
    assert await _breaks(
        _Engine([lookalike, lookalike, lookalike]), {}, {}, {}, directory=tmp_path, overrides=pinned
    ) == [
        "the calls record ('tool', 'models'), not ('tool',). A recorded name is what a run from an earlier release "
        'recovers by: change it only with a compatibility note',
    ]


async def test_pinned_units_need_the_model_request_unit(tmp_path: Path) -> None:
    """A suite that pins a case's units but not its model request unit fails, rather than pinning nothing.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_units(self: DurableEngineSuite, name: str) -> tuple[str, ...]:
        return ('tool',)

    suite = _suite(cases={'case': _script()}, expected_units=expected_units)
    run = EngineRun('', ANSWER, ['model', 'tool', 'model'])
    with pytest.raises(pytest.fail.Exception, match="`expected_units` pins 'case', but `model_request_unit` returns"):
        await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)


async def test_the_first_run_must_observe_what_a_scenario_expects(tmp_path: Path) -> None:
    """A scenario's run, which its recorder watches, must observe what the scenario expects; its request is counted.

    It runs the agent under a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    async def say(ctx: RunContext[None]) -> None:
        await ctx.emit(_Said(text='a'))

    run = EngineRun('', ANSWER)
    scenarios = {'scenario': ScenarioRun(_works(say), observed=('event:b',))}
    suite = _suite(scenarios=scenarios)
    engine = _Engine([run, run], executes=True, reruns=True)
    with pytest.raises(AssertionError) as error:
        await _judge(suite, engine, {}, {}, {}, directory=tmp_path, name='scenario')
    assert "the run observed ['event:a'], not ['event:b']" in str(error.value)
    scenarios = {'scenario': ScenarioRun(_works(say), observed=('event:a',))}
    engine = _Engine([run, run], executes=True, reruns=True)
    await _judge(_suite(scenarios=scenarios), engine, {}, {}, {}, directory=tmp_path, name='scenario')


async def test_the_defaults_pin_nothing_and_count_nothing(tmp_path: Path) -> None:
    """A suite that overrides nothing pins no unit names and counts no requests.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite()
    assert suite.expected_units('case') is None
    assert suite.marks('case') == ()
    assert suite.model_request_unit('case') is None
    assert suite.expected_requests('case') is None
    run = EngineRun('', ANSWER, ['model'])
    assert await _breaks(_Engine([run, run]), {}, {}, {}, directory=tmp_path) == []


def test_a_suite_runs_the_public_cases_and_scenarios_by_default() -> None:
    """A suite that doesn't set `cases` or `scenarios` runs every public case and scenario, so it can't run nothing.

    It reads the suite's class attributes, with no provider exchange to record, so it isn't a VCR test.
    """
    assert DurableEngineSuite.cases is CALLS
    assert DurableEngineSuite.scenarios is SCENARIO_RUNS
    assert CALLS and SCENARIO_RUNS


async def test_a_pinned_run_must_make_exactly_its_requests(tmp_path: Path) -> None:
    """A suite that pins a case's requests fails a run that makes one too few, one too many or another one.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_requests(self: DurableEngineSuite, name: str) -> dict[str, int]:
        return {'store.write': 1}

    async def breaks(made: dict[str, int]) -> list[str]:
        run = EngineRun('', ANSWER, ['model'])
        return await _breaks(
            _Engine([run, run]),
            made,
            made,
            made,
            directory=tmp_path,
            overrides={'expected_requests': expected_requests},
        )

    assert await breaks({'store.write': 1}) == []
    assert await breaks({}) == ["the run made {}, not {'store.write': 1}"]
    assert await breaks({'store.write': 1, 'store.read': 1}) == [
        "the run made {'store.write': 1, 'store.read': 1}, not {'store.write': 1}"
    ]


async def test_a_request_pinned_twice_is_no_repeat(tmp_path: Path) -> None:
    """A case whose run makes a request once per model request pins it at that count, and making it so passes.

    Only the pinned count is checked then: one more is a wrong count, not a repeat. It judges synthetic runs from a
    stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_requests(self: DurableEngineSuite, name: str) -> dict[str, int]:
        return {'spend.accrue': 2}

    async def breaks(made: dict[str, int]) -> list[str]:
        run = EngineRun('', ANSWER, ['model'])
        return await _breaks(
            _Engine([run, run]),
            made,
            made,
            made,
            directory=tmp_path,
            overrides={'expected_requests': expected_requests},
        )

    assert await breaks({'spend.accrue': 2}) == []
    assert await breaks({'spend.accrue': 3}) == ["the run made {'spend.accrue': 3}, not {'spend.accrue': 2}"]


async def test_a_replayed_recovery_must_be_the_same_and_repeat_no_request(tmp_path: Path) -> None:
    """A replayed recovery, whole or from part way, keeps the output, units and observations, and repeats no request.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    run = EngineRun('', ANSWER, ['model', 'tool', 'model'], ['event:a'])
    engine = _Engine(
        [
            run,
            EngineRun('', REFUSAL, ['model'], ['event:b']),
            EngineRun('', ANSWER, ['model', 'other'], ['event:a']),
        ]
    )
    assert await _breaks(engine, {'a': 1}, {'a': 1}, {'a': 2}, directory=tmp_path) == [
        'recovery returned UserError: not supported inside a durable unit, not ' + repr(ANSWER),
        "recovery recorded ['model'], not ['model', 'tool', 'model']",
        "recovery lost ['event:a']",
        "recovery added ['event:b']",
        "recovery made a request again: {'a': 1} became {'a': 2}",
    ]
    assert engine.afters == [None, 1]


async def test_a_recovery_that_cannot_fork_recovers_the_whole_record_only(tmp_path: Path) -> None:
    """An engine that can't recover a run from part of its record is only recovered from the whole record.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    run = EngineRun('', ANSWER, ['model', 'tool'])
    engine = _Engine([run, run])
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, can_fork_mid_run=False) == []
    assert engine.afters == [None]


async def test_a_restarted_recovery_makes_each_request_once_more(tmp_path: Path) -> None:
    """A restarted recovery makes each counted request exactly once more and returns the same output.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    restart = Recovery('restart', 'reruns the entry task', issue=1)
    run = EngineRun('', ANSWER, ['tool'])
    engine = _Engine([run, EngineRun('', ANSWER, ['tool'])])
    assert (
        await _breaks(engine, {'a': 1}, {'a': 1}, {'a': 2}, directory=tmp_path, overrides={'recovery': restart}) == []
    )
    engine = _Engine([run, EngineRun('', 'other', ['tool'])])
    assert await _breaks(engine, {'a': 1}, {'a': 1}, {'a': 3}, directory=tmp_path, overrides={'recovery': restart}) == [
        "a restart made {'a': 2} again, not each of {'a': 1} once",
        f"recovery returned 'other', not {ANSWER!r}",
    ]


async def test_a_restarted_recovery_must_observe_the_same(tmp_path: Path) -> None:
    """A restarted recovery runs the agent again, so it must observe each event and enqueued message once again.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    restart = Recovery('restart', 'reruns the entry task', issue=1)

    async def breaks(observed: list[str]) -> list[str]:
        run = EngineRun('', ANSWER, ['tool'], ['event:a'])
        engine = _Engine([run, EngineRun('', ANSWER, ['tool'], observed)])
        return await _breaks(engine, {}, {}, {}, directory=tmp_path, overrides={'recovery': restart})

    assert await breaks(['event:a']) == []
    assert await breaks([]) == ["recovery lost ['event:a']"]
    assert await breaks(['event:a', 'event:a']) == ["recovery added ['event:a']"]


async def test_a_refusal_mid_run_must_leave_its_record_unaffected(tmp_path: Path) -> None:
    """Recovering a run refused mid-run records the same units, raises the same refusal and makes no request again.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    run = EngineRun('', REFUSAL, ['model'])
    assert await _breaks(_Engine([run, EngineRun('', REFUSAL, ['model'])]), {}, {}, directory=tmp_path) == [RAISED]
    engine = _Engine([run, EngineRun('', ANSWER, ['model', 'tool'])])
    assert await _breaks(engine, {}, {'a': 1}, directory=tmp_path) == [
        RAISED,
        "recovering the refused run recorded ['model', 'tool'], not ['model']",
        f'recovering the refused run returned {ANSWER!r}, not the refusal',
        "recovering the refused run made a request again: {} became {'a': 1}",
    ]


async def test_a_refusal_when_the_case_is_built_is_judged_by_its_cell(tmp_path: Path) -> None:
    """A capability that refuses the engine as it's built records nothing, so a `refused` cell holds.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    cases = {'case': Calls((('work', {}),), build=_refused_at_build)}
    refused = _suite({'case': Support('refused', 'unit', match='inside a durable', issue=1)}, cases=cases)
    await refused.test_case('case', _Engine([]), True, dict, tmp_path)
    with pytest.raises(AssertionError, match='the run raised UserError'):
        await _suite(cases=cases).test_case('case', _Engine([]), True, dict, tmp_path)


def _needs_a_missing_dependency(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    raise ModuleNotFoundError("No module named 'missing_sdk'", name='missing_sdk')


def _hints_at_a_missing_dependency(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    missing = ModuleNotFoundError("No module named 'missing_sdk'", name='missing_sdk')
    raise ImportError('Install it with: pip install "missing-sdk"') from missing


def _imports_a_missing_name(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    raise ImportError("cannot import name 'gone' from 'installed_sdk'")


@pytest.mark.parametrize('build', [_needs_a_missing_dependency, _hints_at_a_missing_dependency])
async def test_a_case_whose_dependency_is_missing_is_skipped(
    build: CapabilityBuilder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case whose build can't find its optional dependency is skipped, not judged: no engine ran it.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.delenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', raising=False)
    suite = _suite(cases={'case': Calls((('work', {}),), build=build)})
    with pytest.raises(pytest.skip.Exception, match='case needs `missing_sdk`, from an optional dependency'):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


async def test_a_missing_dependency_fails_when_extras_are_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS` turns the skip into a failure, naming the missing module.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.setenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', 'true')
    suite = _suite(cases={'case': Calls((('work', {}),), build=_needs_a_missing_dependency)})
    with pytest.raises(
        pytest.fail.Exception, match=r'case needs `missing_sdk`.*`PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS`'
    ):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


async def test_an_import_error_that_is_no_missing_module_fails(tmp_path: Path) -> None:
    """A name a mismatched version lacks is a broken install, not a missing extra: the case fails.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite(cases={'case': Calls((('work', {}),), build=_imports_a_missing_name)})
    with pytest.raises(ImportError, match="cannot import name 'gone'"):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


def _misses_its_own_module(directory: Path, /) -> Sequence[AbstractCapability[None]]:
    raise ModuleNotFoundError("No module named 'pydantic_ai_harness.gone'", name='pydantic_ai_harness.gone')


async def test_a_module_missing_from_the_suites_own_packages_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module missing from `pydantic_ai` or `pydantic_ai_harness` is a broken install, not an extra: the case fails.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.delenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', raising=False)
    suite = _suite(cases={'case': Calls((('work', {}),), build=_misses_its_own_module)})
    with pytest.raises(ModuleNotFoundError, match=r'pydantic_ai_harness\.gone'):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


@pytest.mark.parametrize('value', ['0', 'false', ''])
async def test_extras_are_optional_unless_required(value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`0`, `false` or an empty value leave a missing extra a skip.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.setenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', value)
    suite = _suite(cases={'case': Calls((('work', {}),), build=_needs_a_missing_dependency)})
    with pytest.raises(pytest.skip.Exception):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


async def test_an_unknown_value_of_the_extras_variable_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value the suite doesn't know, such as `yes`, is an error rather than silently leaving extras optional.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.setenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', 'yes')
    suite = _suite(cases={'case': Calls((('work', {}),), build=_needs_a_missing_dependency)})
    with pytest.raises(ValueError, match='must be `1`, `true`, `0` or `false`'):
        await suite.test_case('case', _Engine([]), True, dict, tmp_path)


@dataclass
class _BrokenEngine(_Engine):
    def durability(self) -> BaseDurabilityCapability[None]:
        raise ModuleNotFoundError("No module named 'engine_sdk'", name='engine_sdk')


async def test_a_missing_module_in_the_engine_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a case's build can skip it: the engine's own code failing to import fails every cell.

    It runs a stand-in engine and build, with no provider exchange to record, so it isn't a VCR test.
    """
    monkeypatch.delenv('PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS', raising=False)
    suite = _suite(cases={'case': Calls((('work', {}),), build=_builds_nothing)})
    with pytest.raises(ModuleNotFoundError, match='engine_sdk'):
        await suite.test_case('case', _BrokenEngine([]), True, dict, tmp_path)


async def test_a_refused_unit_records_no_result(tmp_path: Path) -> None:
    """The unit a refusal raised in is failed, and only that one: an engine that recorded its result breaks the cell.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    run = EngineRun('', REFUSAL, ['model'], failed=['tool'])
    engine = _Engine([run, EngineRun('', REFUSAL, ['model'], failed=['tool'])])
    assert await _breaks(engine, {}, {}, directory=tmp_path) == [RAISED]
    completed = EngineRun('', REFUSAL, ['model', 'tool'], failed=['tool', 'other'])
    engine = _Engine([completed, EngineRun('', REFUSAL, ['model', 'tool'])])
    assert await _breaks(engine, {}, {}, directory=tmp_path) == [
        RAISED,
        "the refused run recorded more than the refused unit as failed: ['tool', 'other']",
        "the refused run also recorded a result for the unit that raised: ['tool']",
        "recovering the refused run failed [], not ['tool', 'other']",
    ]


async def test_a_refusal_mid_run_may_repeat_requests_under_a_restarting_engine(tmp_path: Path) -> None:
    """A restart makes every call again, so recovering a refused run under one doesn't have to repeat no request.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    restart = Recovery('restart', 'reruns the entry task', issue=1)
    run = EngineRun('', REFUSAL, ['model'])
    engine = _Engine([run, EngineRun('', REFUSAL, ['model'])])
    assert await _breaks(engine, {}, {'a': 1}, directory=tmp_path, overrides={'recovery': restart}) == [RAISED]


@pytest.mark.parametrize('recovery', [Recovery('replay'), Recovery('restart', 'reruns the entry task', issue=1)])
async def test_a_refusal_mid_run_must_keep_what_it_observed(recovery: Recovery, tmp_path: Path) -> None:
    """Recovering a refused run observes what the run did before it refused, each once, in any order.

    It runs a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    async def breaks(observed: list[str]) -> list[str]:
        run = EngineRun('', REFUSAL, ['model'], ['event:a', 'enqueued:b'])
        engine = _Engine([run, EngineRun('', REFUSAL, ['model'], observed)])
        return await _breaks(engine, {}, {}, directory=tmp_path, overrides={'recovery': recovery})

    assert await breaks(['enqueued:b', 'event:a']) == [RAISED]
    assert await breaks(['event:a', 'event:a']) == [
        RAISED,
        "recovering the refused run lost ['enqueued:b']",
        "recovering the refused run added ['event:a']",
    ]


async def test_a_nested_run_on_the_suite_model_is_answered_and_counted(tmp_path: Path) -> None:
    """A capability's own run on the run's model is counted, so a recovery that repeats it breaks the cell.

    It runs a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    async def ask(ctx: RunContext[None]) -> None:
        assert isinstance(ctx.model, FunctionModel)
        assert (await Agent(ctx.model).run('nested')).output == ANSWER

    nested = {'model.unprompted_request': 1}
    run = EngineRun('', ANSWER)
    script = _works(ask)

    def expected_requests(self: DurableEngineSuite, name: str) -> dict[str, int]:
        return nested

    pinned = {'expected_requests': expected_requests}
    engine = _Engine([run, run], executes=True)
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=script, overrides=pinned) == []
    engine = _Engine([run, run], executes=True, reruns=True)
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=script, overrides=pinned) == [
        "recovery made a request again: {'model.unprompted_request': 1} became "
        "{'model.unprompted_request': 1, 'model.unprompted_request.2': 1}"
    ]


async def test_a_restart_makes_a_nested_request_once_more(tmp_path: Path) -> None:
    """A restart runs a capability's own run on the run's model again, which counts as making its request once more.

    It runs a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    async def ask(ctx: RunContext[None]) -> None:
        assert isinstance(ctx.model, FunctionModel)
        assert (await Agent(ctx.model).run('nested')).output == ANSWER

    run = EngineRun('', ANSWER)
    restart = Recovery('restart', 'reruns the entry task', issue=1)
    engine = _Engine([run, run], executes=True, reruns=True)
    script = _works(ask)
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=script, overrides={'recovery': restart}) == []


async def test_each_nested_request_on_the_suite_model_is_counted_under_its_own_key(tmp_path: Path) -> None:
    """A second nested request is numbered, so a case pins how many its calls make, and a repeated one adds a key.

    The two nested requests are identical, as `BrowserUse`'s browser agent's are, so only their order tells them
    apart. It runs a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    async def ask(ctx: RunContext[None]) -> None:
        assert isinstance(ctx.model, FunctionModel)
        for _ in range(2):
            assert (await Agent(ctx.model).run('nested')).output == ANSWER

    nested = {'model.unprompted_request': 1, 'model.unprompted_request.2': 1}

    def expected_requests(self: DurableEngineSuite, name: str) -> dict[str, int]:
        return nested

    run = EngineRun('', ANSWER)
    engine = _Engine([run, run], executes=True)
    script = _works(ask)
    pinned = {'expected_requests': expected_requests}
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=script, overrides=pinned) == []


async def test_concurrent_units_cell_fails_a_recovery_that_answers_differently() -> None:
    """The concurrent-units cell also breaks when the recovered run doesn't return what the run did.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    engine = _Engine([EngineRun('', ANSWER), EngineRun('', 'other')])
    with pytest.raises(AssertionError, match="recovery returned 'other', not 'done'"):
        await _suite().test_concurrent_units_keep_their_results(engine)
    await _suite().test_concurrent_units_keep_their_results(_Engine([EngineRun('', ANSWER), EngineRun('', ANSWER)]))
