"""How `DurableEngineSuite` judges a cell, with a stand-in engine: what each level and recovery mode accepts.

`TestDBOS` (`tests/harness/test_durable_tool_io.py`) and `TestTemporal` (`tests/harness/test_durable_temporal_replay.py`)
run the suite end to end; these check the judgements their engines don't reach, such as a `restart` recovery.
Each drives the suite through its public `test_case` and `test_scenario`, with a stand-in `DurableEngine` that returns
the `EngineRun`s and recoveries a test scripts, and the `support` and `recovery` tables and `cases` it declares.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pydantic_ai import Agent, CustomEvent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalOperationNamer,
    OperationConfigRole,
)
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
from pydantic_ai.profiles import ModelProfile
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


@dataclass
class _Script:
    made: tuple[tuple[str, dict[str, object]], ...] = (('work', {}),)
    follow_ups: int = 0
    observed: tuple[str, ...] = ()
    model_profile: ModelProfile | None = None

    def build(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        return []


@dataclass
class _Works(_Script):
    """A script whose `work` call runs `act`, with the run's context."""

    act: Callable[[RunContext[None]], Awaitable[None]] = field(kw_only=True)

    def build(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        async def work(ctx: RunContext[None]) -> str:
            await self.act(ctx)
            return 'ok'

        return [FunctionToolset([work], id='work')]


@dataclass
class _RefusedAtBuild(_Script):
    def build(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        raise REFUSAL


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
) -> None:
    """Run the cell `name` of `suite`, a case unless the suite has it as a scenario, under `engine`."""
    test = suite.test_scenario if name in suite.scenarios else suite.test_case
    await test(name, engine, can_fork_mid_run, _counted(*counts), directory)


async def _breaks(
    engine: _Engine,
    *counts: dict[str, int],
    directory: Path,
    script: _Script | None = None,
    can_fork_mid_run: bool = True,
    overrides: Mapping[str, object] | None = None,
) -> list[str]:
    """How the run and its recovery break a `supported` cell: what its failure message lists, or nothing."""
    suite = _suite(cases={'case': script or _Script()}, **(overrides or {}))
    try:
        await _judge(suite, engine, *counts, directory=directory, can_fork_mid_run=can_fork_mid_run)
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
        await _judge(_suite(cases={'case': _Script()}), engine, {}, {}, {}, directory=tmp_path)
    assert await _breaks(_Engine([EngineRun('', ANSWER)] * 2), {}, {}, {}, directory=tmp_path) == []


async def test_a_limited_cell_checks_its_limit(tmp_path: Path) -> None:
    """A `limited` cell must not break either, and its `check` asserts the limit.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def check(run: EngineRun) -> None:
        assert run.units == ['tool']

    cell = Support('limited', 'runs in the foreground', check=check, issue=1)
    suite = _suite({'case': cell}, cases={'case': _Script()})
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
    suite = _suite({'case': cell}, cases={'case': _Script()})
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
    suite = _suite({'case': Support('broken', 'loses an event', match='lost', issue=1)}, cases={'case': _Script()})
    run = EngineRun('', ANSWER, observed=['event:a'])
    await _judge(suite, _Engine([run, EngineRun('', ANSWER)]), {}, {}, {}, directory=tmp_path)
    with pytest.raises(AssertionError, match='it now passes'):
        await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)


async def test_an_untested_cell_fails(tmp_path: Path) -> None:
    """An `untested` cell is a failure, not a skip.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite({'case': Support('untested', 'no suite', issue=1)}, cases={'case': _Script()})
    run = EngineRun('', ANSWER)
    with pytest.raises(pytest.fail.Exception, match='run it, or declare it'):
        await _judge(suite, _Engine([run, run]), {}, {}, {}, directory=tmp_path)


async def test_an_unlisted_cell_can_be_pending(tmp_path: Path) -> None:
    """With `unlisted='pending'`, an unlisted cell passes if nothing breaks, and is an xfail if something does.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """
    suite = _suite(unlisted='pending', cases={'case': _Script()})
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
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=_Script(follow_ups=1), overrides=pinned) == []
    assert engine.afters == [None, 2]
    drifted = EngineRun('', ANSWER, ['model', 'other'])
    assert await _breaks(_Engine([drifted, drifted, drifted]), {}, {}, {}, directory=tmp_path, overrides=pinned) == [
        'the run recorded 1 `model` units, not one per call, one per follow-up and one to answer',
        "the calls record ('other',), not ('tool',). A recorded name is what a run from an earlier release recovers "
        'by: change it only with a compatibility note',
    ]


async def test_pinned_units_need_the_model_request_unit(tmp_path: Path) -> None:
    """A suite that pins a case's units but not its model request unit fails, rather than pinning nothing.

    It judges synthetic runs from a stand-in engine, with no provider exchange to record, so it isn't a VCR test.
    """

    def expected_units(self: DurableEngineSuite, name: str) -> tuple[str, ...]:
        return ('tool',)

    suite = _suite(cases={'case': _Script()}, expected_units=expected_units)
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
    scenarios = {'scenario': _Works(act=say, observed=('event:b',))}
    suite = _suite(scenarios=scenarios)
    engine = _Engine([run, run], executes=True, reruns=True)
    with pytest.raises(AssertionError) as error:
        await _judge(suite, engine, {}, {}, {}, directory=tmp_path, name='scenario')
    assert "the run observed ['event:a'], not ['event:b']" in str(error.value)
    scenarios = {'scenario': _Works(act=say, observed=('event:a',))}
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
    cases = {'case': _RefusedAtBuild()}
    refused = _suite({'case': Support('refused', 'unit', match='inside a durable', issue=1)}, cases=cases)
    await refused.test_case('case', _Engine([]), True, dict, tmp_path)
    with pytest.raises(AssertionError, match='the run raised UserError'):
        await _suite(cases=cases).test_case('case', _Engine([]), True, dict, tmp_path)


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
    script = _Works(act=ask)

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
    script = _Works(act=ask)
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
    script = _Works(act=ask)
    pinned = {'expected_requests': expected_requests}
    assert await _breaks(engine, {}, {}, {}, directory=tmp_path, script=script, overrides=pinned) == []
