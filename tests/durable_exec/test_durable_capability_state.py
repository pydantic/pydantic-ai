"""`CapabilityState(..., tool_access='copy')` crosses into durable units and comes back in their recorded results.

The engine here journals each unit's JSON payload by name and position, and a run that finds a unit in the journal
returns the recorded payload without running the unit's body, as DBOS recovery, a Prefect cache hit or a Temporal
replay does. So a value only a tool changes survives a replay only if the change travels in the recorded result.

Not VCR tests: they pin the payloads the journal records and what a replay does with them, which no recorded provider
exchange shows, so the model is a `FunctionModel`.
"""

from __future__ import annotations

import asyncio
from copy import copy
from dataclasses import dataclass, field, replace
from typing import ClassVar

import anyio
import pytest
from pydantic import ValidationError

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai._capability_state import TOOL_CALL_OUTCOMES, CapabilityStateWrite
from pydantic_ai._enqueue import UnitSideEffects
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, CombinedCapability, Hooks, ValidatedToolArgs
from pydantic_ai.durable_exec import JSON_CODEC
from pydantic_ai.durable_exec._toolset import CallToolResult, tool_call_side_effects
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, RunCancelled, ToolFailed, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from .._inline_snapshot import snapshot
from .._timeouts import READINESS_WAIT_TIMEOUT
from .test_durable_unit_side_effects import JournalDurability


@dataclass
class Ledger(AbstractCapability[None]):
    """Tools record what they did in `entries`; a hook reports it when the run ends."""

    reports: list[list[str]] = field(default_factory=list[list[str]])

    @dataclass
    class Entries:
        items: list[str] = field(default_factory=list[str])

    @dataclass
    class Notes:
        items: list[str] = field(default_factory=list[str])

    entries: ClassVar[CapabilityState[Entries]] = CapabilityState(Entries, tool_access='copy')
    notes: ClassVar[CapabilityState[Notes]] = CapabilityState(Notes, tool_access='copy')
    hook_only: ClassVar[CapabilityState[Entries]] = CapabilityState(Entries)

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append(list(self.entries(ctx).items))
        return result


def _sequential_calls(*tool_names: str):
    """Calls each tool in its own response, then answers."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = (len(messages) - 1) // 2
        if step < len(tool_names):
            return ModelResponse(parts=[ToolCallPart(tool_names[step], {}, tool_call_id=f'call-{step}')])
        return ModelResponse(parts=[TextPart('done')])

    return model


def _parallel_calls(*tool_names: str):
    """Calls every tool in one response, then answers."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart(name, {}, tool_call_id=f'call-{name}') for name in tool_names],
            )
        return ModelResponse(parts=[TextPart('done')])

    return model


class _Barrier:
    """Lets each of `parties` callers through once all of them are waiting, so their durable units overlap."""

    def __init__(self, parties: int) -> None:
        self._waiting = parties
        self._released = asyncio.Event()

    async def wait(self) -> None:
        self._waiting -= 1
        if not self._waiting:
            self._released.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self._released.wait()


def _ledger_agent(journal: dict[tuple[str, int], object], ledger: Ledger, model: FunctionModel) -> Agent[None, str]:
    return Agent(model, name='ledger', deps_type=type(None), capabilities=[ledger, JournalDurability(journal)])


async def test_tool_changes_to_copy_state_survive_a_replay():
    journal: dict[tuple[str, int], object] = {}
    tool_runs: list[str] = []

    def build(ledger: Ledger) -> Agent[None, str]:
        agent = _ledger_agent(journal, ledger, FunctionModel(_sequential_calls('record', 'record')))

        @agent.tool
        def record(ctx: RunContext[None]) -> str:
            entries = ledger.entries(ctx)
            tool_runs.append(ctx.tool_call_id or '')
            entries.items.append(f'{ctx.tool_call_id} after {len(entries.items)}')
            return 'recorded'

        return agent

    first = Ledger()
    await build(first).run('Go')
    assert tool_runs == ['call-0', 'call-1']
    # The second call's unit started from the first call's change, which the run wrote back when the first unit ended.
    assert first.reports == [['call-0 after 0', 'call-1 after 1']]

    # Each tool call's recorded result carries its change, and the value it started from.
    tool_payloads = [payload for (name, _), payload in journal.items() if 'call_tool' in name]
    writes = [JSON_CODEC.load(CallToolResult, payload).side_effects for payload in tool_payloads]
    assert [effects.capability_state if effects else None for effects in writes] == [
        {
            'Ledger.entries': CapabilityStateWrite(
                base={'items': []},
                value={'items': ['call-0 after 0']},
            )
        },
        {
            'Ledger.entries': CapabilityStateWrite(
                base={'items': ['call-0 after 0']},
                value={'items': ['call-0 after 0', 'call-1 after 1']},
            )
        },
    ]

    # A replay runs no tool, and the run ends with the same value: the changes came from the recorded results.
    tool_runs.clear()
    replayed = Ledger()
    await build(replayed).run('Go')
    assert tool_runs == []
    assert replayed.reports == first.reports


@dataclass
class Limits(AbstractCapability[None]):
    """A hook limits each call, and reports the limits the call is left with."""

    reports: list[tuple[str, list[str]]] = field(default_factory=list[tuple[str, list[str]]])

    limits: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], scope='tool_call', tool_access='copy')

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        return copy(self)

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.limits(ctx).append(f'limits {call.tool_name}')
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        self.reports.append((call.tool_name, list(self.limits(ctx))))
        return result


async def test_tool_call_state_reaches_the_calls_unit_and_isnt_recorded_in_its_result():
    journal: dict[tuple[str, int], object] = {}
    seen: list[tuple[str, list[str]]] = []

    def build(limits: Limits) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(_sequential_calls('outer')),
            name='limited',
            deps_type=type(None),
            capabilities=[limits, JournalDurability(journal)],
        )

        @agent.tool
        async def outer(ctx: RunContext[None]) -> str:
            assert limits.limits(ctx) == ['limits outer']
            limits.limits(ctx).append('changed in the unit')
            assert ctx.tool_manager is not None
            return str(await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested')))

        @agent.tool
        def inner(ctx: RunContext[None]) -> str:
            seen.append(('inner', list(limits.limits(ctx))))
            return 'done'

        return agent

    first = Limits()
    await build(first).run('Go')
    assert seen == [('inner', ['limits inner'])]
    assert first.reports == [('inner', ['limits inner']), ('outer', ['limits outer'])]
    tool_payloads = [payload for (name, _), payload in journal.items() if 'call_tool' in name]
    assert tool_payloads and not any('capability_state' in str(payload) for payload in tool_payloads)

    replayed = Limits()
    await build(replayed).run('Go')
    assert len(seen) == 1
    assert replayed.reports == [('outer', ['limits outer'])]


async def test_refused_state_inside_a_unit_names_the_copy_option():
    ledger = Ledger()
    agent = _ledger_agent({}, ledger, FunctionModel(_sequential_calls('peek')))

    @agent.tool
    def peek(ctx: RunContext[None]) -> str:
        return str(ledger.hook_only(ctx).items)

    with pytest.raises(UserError) as exc_info:
        await agent.run('Go')
    assert str(exc_info.value) == (
        '`Ledger.hook_only` is not available inside a durable unit: capability state lives in the journal, and a '
        'change made here would be lost when the unit is replayed. Declare it with `CapabilityState(..., '
        "tool_access='copy')` to give tools a copy whose changes are recorded with the unit, or read it in a "
        'capability hook, which runs in journal-level code, and pass what the operation needs as an argument.'
    )


async def test_parallel_units_changing_the_same_state_raise():
    ledger = Ledger()
    agent = _ledger_agent({}, ledger, FunctionModel(_parallel_calls('first', 'second')))
    both_started = _Barrier(2)

    @agent.tool
    async def first(ctx: RunContext[None]) -> str:
        ledger.entries(ctx).items.append('first')
        await both_started.wait()
        return 'first'

    @agent.tool
    async def second(ctx: RunContext[None]) -> str:
        ledger.entries(ctx).items.append('second')
        await both_started.wait()
        return 'second'

    with pytest.raises(UserError) as exc_info:
        await agent.run('Go')
    assert str(exc_info.value) == snapshot(
        '`Ledger.entries` was changed by a tool call or durable unit, and while it ran, by another call running at the same time or by a hook. The call started from the value before the other change, so writing its value back would lose that change. Change the state from one call at a time, for example by making the tool `sequential`, or give values that change independently their own `CapabilityState`.'
    )


async def test_parallel_units_changing_different_states_or_only_reading_dont_conflict():
    journal: dict[tuple[str, int], object] = {}
    seen: list[list[str]] = []

    def build(ledger: Ledger) -> Agent[None, str]:
        agent = _ledger_agent(journal, ledger, FunctionModel(_parallel_calls('entry', 'note', 'read')))

        # Only the first run's units run, and they overlap: each waits until all three have started.
        all_started = _Barrier(3)

        @agent.tool
        async def entry(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('entry')
            await all_started.wait()
            return 'entry'

        @agent.tool
        async def note(ctx: RunContext[None]) -> str:
            ledger.notes(ctx).items.append('note')
            await all_started.wait()
            return 'note'

        @agent.tool
        async def read(ctx: RunContext[None]) -> str:
            seen.append(list(ledger.entries(ctx).items))
            await all_started.wait()
            return 'read'

        return agent

    first = Ledger()
    await build(first).run('Go')
    assert first.reports == [['entry']]
    # The reading call ran while the writing one did, so it saw the value from before.
    assert seen == [[]]

    replayed = Ledger()
    await build(replayed).run('Go')
    assert replayed.reports == first.reports


@dataclass
class _Seen(AbstractCapability[None]):
    reports: list[set[int]] = field(default_factory=list[set[int]])

    @dataclass
    class Ids:
        ids: set[int] = field(default_factory=set[int])

    seen: ClassVar[CapabilityState[Ids]] = CapabilityState(Ids, tool_access='copy')

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append(set(self.seen(ctx).ids))
        return result


async def test_a_set_in_copy_state_is_recorded_and_compared_regardless_of_its_order():
    """A replay or recovery in another process neither records a different change nor sees a false conflict.

    A set's iteration order depends on how it was built, and for strings on `PYTHONHASHSEED`, so it can differ in the
    process that replays or recovers a run. The recorded change lists its items sorted, and the run compares values, not
    dumps, so a base recorded in another order is still the value the run holds. Two ints that land in the same hash
    slot iterate in insertion order, which shows the same thing in one process.
    """
    assert list({9, 1}) != list({1, 9})
    journal: dict[tuple[str, int], object] = {}

    def build(seen: _Seen) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(_sequential_calls('add_two', 'add_five')),
            name='seen',
            deps_type=type(None),
            capabilities=[seen, JournalDurability(journal)],
        )

        @agent.tool
        def add_two(ctx: RunContext[None]) -> str:
            seen.seen(ctx).ids.update([9, 1])
            return 'added'

        @agent.tool
        def add_five(ctx: RunContext[None]) -> str:
            seen.seen(ctx).ids.add(5)
            return 'added'

        return agent

    first = _Seen()
    await build(first).run('Go')
    assert first.reports == [{1, 5, 9}]
    keys = [key for key in journal if 'call_tool' in key[0]]
    results = [JSON_CODEC.load(CallToolResult, journal[key]) for key in keys]
    writes = [effects.capability_state for result in results if (effects := tool_call_side_effects(result))]
    assert writes == snapshot(
        [
            {'_Seen.seen': CapabilityStateWrite(base={'ids': []}, value={'ids': [1, 9]})},
            {'_Seen.seen': CapabilityStateWrite(base={'ids': [1, 9]}, value={'ids': [1, 5, 9]})},
        ]
    )

    # The second call's change as a process that listed the set in another order recorded it: a replay still takes it.
    writes[1]['_Seen.seen'].base = {'ids': [9, 1]}
    journal[keys[1]] = JSON_CODEC.dump(CallToolResult, results[1])
    replayed = _Seen()
    await build(replayed).run('Go')
    assert replayed.reports == first.reports


@dataclass(frozen=True)
class _Tag:
    name: str


@dataclass
class _Tagged(AbstractCapability[None]):
    reports: list[set[str]] = field(default_factory=list[set[str]])

    @dataclass
    class Tags:
        tags: frozenset[_Tag] = frozenset()
        by_kind: dict[str, set[_Tag]] = field(default_factory=dict[str, set[_Tag]])

    tagged: ClassVar[CapabilityState[Tags]] = CapabilityState(Tags, tool_access='copy')

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append({tag.name for tag in self.tagged(ctx).tags})
        return result


async def test_a_set_of_dataclasses_in_copy_state_is_recorded_sorted_and_replayed():
    """A set whose items are dataclasses dumps to a list of dicts, sorted like any other set, and replays unchanged.

    Its items dump to dicts, which a Python `set` can't hold, so the dump is sorted from the value itself.
    """
    journal: dict[tuple[str, int], object] = {}

    def build(tagged: _Tagged) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(_sequential_calls('tag', 'tag_more')),
            name='tagged',
            deps_type=type(None),
            capabilities=[tagged, JournalDurability(journal)],
        )

        @agent.tool
        def tag(ctx: RunContext[None]) -> str:
            tags = tagged.tagged(ctx)
            tags.tags = frozenset({_Tag(name='b'), _Tag(name='a')})
            tags.by_kind['letter'] = {_Tag(name='z'), _Tag(name='y')}
            return 'tagged'

        @agent.tool
        def tag_more(ctx: RunContext[None]) -> str:
            tags = tagged.tagged(ctx)
            tags.tags = tags.tags | {_Tag(name='c')}
            return 'tagged'

        return agent

    first = _Tagged()
    await build(first).run('Go')
    assert first.reports == [{'a', 'b', 'c'}]
    keys = [key for key in journal if 'call_tool' in key[0]]
    results = [JSON_CODEC.load(CallToolResult, journal[key]) for key in keys]
    writes = [effects.capability_state for result in results if (effects := tool_call_side_effects(result))]
    assert writes == snapshot(
        [
            {
                '_Tagged.tagged': CapabilityStateWrite(
                    base={'tags': [], 'by_kind': {}},
                    value={
                        'tags': [{'name': 'a'}, {'name': 'b'}],
                        'by_kind': {'letter': [{'name': 'y'}, {'name': 'z'}]},
                    },
                )
            },
            {
                '_Tagged.tagged': CapabilityStateWrite(
                    base={
                        'tags': [{'name': 'a'}, {'name': 'b'}],
                        'by_kind': {'letter': [{'name': 'y'}, {'name': 'z'}]},
                    },
                    value={
                        'tags': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}],
                        'by_kind': {'letter': [{'name': 'y'}, {'name': 'z'}]},
                    },
                )
            },
        ]
    )

    replayed = _Tagged()
    await build(replayed).run('Go')
    assert replayed.reports == first.reports


def test_side_effects_without_state_changes_keep_their_payload_shape():
    """Results of units that change no capability state journal as they did before the field existed."""
    assert 'capability_state' not in JSON_CODEC.dump(UnitSideEffects, UnitSideEffects())
    assert not UnitSideEffects()
    assert UnitSideEffects(capability_state={'Ledger.entries': CapabilityStateWrite(base={}, value={})})


@dataclass
class _RecoverErrors(AbstractCapability[None]):
    """Turns a tool's unexpected error into its result, so the run goes on after it."""

    async def on_tool_execute_error(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return f'recovered from {error}'


@pytest.mark.parametrize('durable', [False, True], ids=['plain', 'journal'])
@pytest.mark.parametrize('error', ['model_retry', 'tool_failed', 'unexpected'])
async def test_a_tool_that_raises_after_changing_copy_state(durable: bool, error: str):
    """What a call changed before it raised: kept for an outcome the run continues from, dropped for any other error.

    The same with and without durable execution, and on a replay, which returns the recorded results.
    """
    journal: dict[tuple[str, int], object] = {}
    tool_runs: list[str] = []

    def build(ledger: Ledger) -> Agent[None, str]:
        capabilities: list[AbstractCapability[None]] = [ledger, _RecoverErrors()]
        if durable:
            capabilities.append(JournalDurability(journal))
        agent = Agent(
            FunctionModel(_sequential_calls('change', 'change')),
            name='ledger',
            deps_type=type(None),
            capabilities=capabilities,
        )

        @agent.tool
        def change(ctx: RunContext[None]) -> str:
            tool_runs.append(ctx.tool_call_id or '')
            ledger.entries(ctx).items.append(f'{ctx.tool_call_id}')
            if ctx.tool_call_id == 'call-0':
                if error == 'model_retry':
                    raise ModelRetry('Again.')
                if error == 'tool_failed':
                    raise ToolFailed('Failed.')
                raise RuntimeError('boom')
            return 'changed'

        return agent

    first = Ledger()
    await build(first).run('Go')
    assert tool_runs == ['call-0', 'call-1']
    expected = ['call-1'] if error == 'unexpected' else ['call-0', 'call-1']
    assert first.reports == [expected]

    replayed = Ledger()
    await build(replayed).run('Go')
    assert replayed.reports == first.reports


def _tool_call_outcomes() -> list[Exception]:
    return [
        ApprovalRequired(),
        CallDeferred(),
        ModelRetry('Again.'),
        ToolFailed('Failed.'),
        RunCancelled('Cancelled.'),
        ValidationError.from_exception_data('Tool', []),
    ]


def test_every_tool_call_outcome_is_covered_below():
    assert {type(outcome) for outcome in _tool_call_outcomes()} == set(TOOL_CALL_OUTCOMES)


@pytest.mark.parametrize('outcome', _tool_call_outcomes(), ids=lambda outcome: type(outcome).__name__)
async def test_a_unit_that_ends_with_an_outcome_records_the_state_it_changed(outcome: Exception):
    """A durable unit carries a change back only in a recorded result, so it must hold one for each of these."""
    journal: dict[tuple[str, int], object] = {}
    ledger = Ledger()
    agent = Agent(
        FunctionModel(_sequential_calls('change')),
        name='ledger',
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[ledger, JournalDurability(journal)],
    )

    @agent.tool
    def change(ctx: RunContext[None]) -> str:
        ledger.entries(ctx).items.append('changed')
        raise outcome

    await agent.run('Go')

    [payload] = [payload for (name, _), payload in journal.items() if 'call_tool' in name]
    effects = JSON_CODEC.load(CallToolResult, payload).side_effects
    assert effects is not None
    assert effects.capability_state == {
        'Ledger.entries': CapabilityStateWrite(base={'items': []}, value={'items': ['changed']})
    }


async def test_a_unit_that_fails_with_any_other_exception_records_nothing():
    journal: dict[tuple[str, int], object] = {}
    ledger = Ledger()
    agent = Agent(
        FunctionModel(_sequential_calls('change')),
        name='ledger',
        deps_type=type(None),
        capabilities=[ledger, JournalDurability(journal)],
    )

    @agent.tool
    def change(ctx: RunContext[None]) -> str:
        ledger.entries(ctx).items.append('changed')
        raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        await agent.run('Go')

    assert [payload for (name, _), payload in journal.items() if 'call_tool' in name] == []


async def test_a_failed_unit_delivers_its_message_but_drops_its_state_change():
    """A tool that changed copy state and enqueued before it raised leaves the message, but not the change (#19681).

    As in a run without durable execution, when a hook recovers the error: the failed call's change to its copy is
    dropped, while the message it enqueued reaches the model.
    """
    ledger = Ledger()

    async def recover(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return 'recovered'

    def build(*durability: JournalDurability) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(_sequential_calls('change')),
            name='ledger',
            deps_type=type(None),
            capabilities=[ledger, Hooks[None](tool_execute_error=recover), *durability],
        )

        @agent.tool
        async def change(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('changed')
            ctx.enqueue('The change failed halfway.')
            raise RuntimeError('boom')

        return agent

    plain = await build().run('Go')
    durable = await build(JournalDurability({})).run('Go')

    assert ledger.reports == [[], []]
    for result in (plain, durable):
        assert [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ] == ['Go', 'The change failed halfway.']


async def test_a_unit_change_to_state_two_capabilities_hold_under_one_key_raises():
    """The run finds the capability a unit's change belongs to by its key, so two that share it can't be told apart."""
    first, second = Ledger(), Ledger()
    agent = Agent(
        FunctionModel(_sequential_calls('record')),
        name='ledger',
        deps_type=type(None),
        capabilities=[first, second, JournalDurability({})],
    )

    @agent.tool
    def record(ctx: RunContext[None]) -> str:
        first.entries(ctx).items.append('recorded')
        return 'recorded'

    with pytest.raises(UserError) as exc_info:
        await agent.run('Go')
    assert str(exc_info.value) == snapshot(
        "More than one `Ledger` in this run holds `Ledger.entries` with `tool_access='copy'`, which a tool call or durable unit finds by the capability's `id`: construct each with a distinct `id`, such as `Ledger(id='...')`."
    )


async def test_a_replayed_change_to_state_no_capability_of_the_run_declares_raises():
    """A worker built with other capability `id`s than the run that recorded the unit can't place its change."""
    journal: dict[tuple[str, int], object] = {}

    def build(ledger: Ledger) -> Agent[None, str]:
        agent = _ledger_agent(journal, ledger, FunctionModel(_sequential_calls('record')))

        @agent.tool
        def record(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('recorded')
            return 'recorded'

        return agent

    await build(Ledger(id='recorded')).run('Go')

    with pytest.raises(UserError) as exc_info:
        await build(Ledger(id='renamed')).run('Go')
    assert str(exc_info.value) == snapshot(
        "A durable unit changed capability state 'recorded:Ledger.entries', but no capability of this run declares it: the worker that ran the unit must be built with the same capabilities, and `id`s, as the run's agent."
    )


@dataclass
class _Picks(AbstractCapability[None]):
    """Returns a run copy of another `id` from `for_run`, inside a `CombinedCapability` or on its own, as `Skills` does.

    The run copy's hooks read and change the value of the instance it was made from, which the tools hold.
    """

    in_container: bool = True
    seed: bool = True
    own_tools: bool = False
    origin: _Picks | None = None
    reports: list[list[str]] = field(default_factory=list[list[str]])
    seen: list[list[str]] = field(default_factory=list[list[str]])

    @dataclass
    class Names:
        items: list[str] = field(default_factory=list[str])

    names: ClassVar[CapabilityState[Names]] = CapabilityState(Names, tool_access='copy')

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        run = replace(self, id=f'{self.id}_run', origin=self)
        return CombinedCapability([run]) if self.in_container else run

    def get_toolset(self) -> FunctionToolset[None] | None:
        if not self.own_tools:
            return None
        toolset = FunctionToolset[None](id=f'{self.id}_tools')

        @toolset.tool
        def add(ctx: RunContext[None]) -> str:
            names = self.names(ctx)
            self.seen.append(list(names.items))
            names.items.append('added')
            return 'added'

        @toolset.tool
        def read(ctx: RunContext[None]) -> str:
            self.seen.append(list(self.names(ctx).items))
            return 'read'

        return toolset

    async def before_run(self, ctx: RunContext[None]) -> None:
        # Only the run copy's hooks run, and it always has an `origin`.
        assert self.origin is not None
        if self.seed:
            self.origin.names(ctx).items.append('seeded')

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        assert self.origin is not None
        self.origin.reports.append(list(self.origin.names(ctx).items))
        return result


@pytest.mark.parametrize('durable', [False, True], ids=['plain', 'journal'])
@pytest.mark.parametrize('in_container', [True, False], ids=['combined', 'renamed'])
@pytest.mark.parametrize('seed', [True, False], ids=['seeded', 'unseeded'])
async def test_copy_state_when_for_run_returns_another_id(durable: bool, in_container: bool, seed: bool):
    """A `for_run` that returns a capability of another `id`, or a `CombinedCapability`, which has none and doesn't
    declare the state, doesn't change the name the value crosses a durable unit under.

    A tool holds the instance the agent was built with, and inside a unit reads the value by that instance's `id`, so
    the unit starts from the run's value and the run takes back its change, as it does without durable execution.
    """
    journal: dict[tuple[str, int], object] = {}
    seen: list[list[str]] = []

    def build(picks: _Picks) -> Agent[None, str]:
        capabilities: list[AbstractCapability[None]] = [picks]
        if durable:
            capabilities.append(JournalDurability(journal))
        agent = Agent(
            FunctionModel(_sequential_calls('add', 'read')),
            name='picks',
            deps_type=type(None),
            capabilities=capabilities,
        )

        @agent.tool
        def add(ctx: RunContext[None]) -> str:
            names = picks.names(ctx)
            seen.append(list(names.items))
            names.items.append('added')
            return 'added'

        @agent.tool
        def read(ctx: RunContext[None]) -> str:
            seen.append(list(picks.names(ctx).items))
            return 'read'

        return agent

    seeded = ['seeded'] if seed else []
    first = _Picks(id='picks', in_container=in_container, seed=seed)
    await build(first).run('Go')
    assert seen == [seeded, [*seeded, 'added']]
    assert first.reports == [[*seeded, 'added']]
    if not durable:
        return

    [payload] = [payload for (name, _), payload in journal.items() if name.endswith('call_tool:add')]
    effects = JSON_CODEC.load(CallToolResult, payload).side_effects
    assert effects is not None
    assert effects.capability_state == {
        'picks:_Picks.names': CapabilityStateWrite(base={'items': seeded}, value={'items': [*seeded, 'added']})
    }

    # A replay runs no tool, and writes back the recorded change.
    seen.clear()
    replayed = _Picks(id='picks', in_container=in_container, seed=seed)
    await build(replayed).run('Go')
    assert seen == []
    assert replayed.reports == first.reports


@pytest.mark.parametrize('durable', [False, True], ids=['plain', 'journal'])
async def test_copy_state_of_a_tool_on_a_run_copy_of_another_id(durable: bool):
    """A tool of the run copy's own toolset reads and changes the value the run copy's hooks see.

    Under durable execution that toolset is added at run time, under another `id` than the one the agent was built
    with, so its calls run in the run's own code rather than in a unit, and no unit records the copy's key.
    """
    journal: dict[tuple[str, int], object] = {}
    picks = _Picks(id='picks', in_container=False, own_tools=True)
    capabilities: list[AbstractCapability[None]] = [picks]
    if durable:
        capabilities.append(JournalDurability(journal))
    agent = Agent(
        FunctionModel(_sequential_calls('add', 'read')),
        name='picks',
        deps_type=type(None),
        capabilities=capabilities,
    )
    await agent.run('Go')
    assert picks.seen == [['seeded'], ['seeded', 'added']]
    assert picks.reports == [['seeded', 'added']]
    assert not any('call_tool' in name for name, _ in journal)


async def test_a_tool_call_made_inside_a_unit_records_its_changes_in_that_unit():
    """A unit's tool call through the run's tool manager, as `SubAgents` makes, is recorded in that unit's result.

    So a replay that returns the unit's recorded result without running it has the nested call's state change and
    message, and a recovery that runs the unit again but takes the nested call's recorded result has them too.
    """
    journal: dict[tuple[str, int], object] = {}
    inner_runs: list[str] = []

    def build(ledger: Ledger) -> Agent[None, str]:
        agent = _ledger_agent(journal, ledger, FunctionModel(_sequential_calls('outer')))

        @agent.tool
        async def outer(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('outer')
            assert ctx.tool_manager is not None
            await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested'))
            return 'outer done'

        @agent.tool
        async def inner(ctx: RunContext[None]) -> str:
            inner_runs.append('inner')
            ledger.entries(ctx).items.append('inner')
            ctx.enqueue('noted by inner')
            return 'inner done'

        return agent

    async def run() -> tuple[list[list[str]], list[object]]:
        ledger = Ledger()
        result = await build(ledger).run('Go')
        queued: list[object] = [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and part.content != 'Go'
        ]
        return ledger.reports, queued

    # The nested call starts from the outer unit's change, so the two don't conflict.
    first = await run()
    assert first == ([['outer', 'inner']], ['noted by inner'])
    [outer_key] = [key for key in journal if key[0].endswith('call_tool:outer')]
    effects = JSON_CODEC.load(CallToolResult, journal[outer_key]).side_effects
    assert effects is not None
    assert effects.capability_state == {
        'Ledger.entries': CapabilityStateWrite(base={'items': []}, value={'items': ['outer', 'inner']})
    }

    # A replay returns the outer unit's recorded result without running it, or the nested call.
    assert await run() == first
    assert inner_runs == ['inner']

    # A recovery that runs the outer unit again takes the nested call's recorded result.
    del journal[outer_key]
    assert await run() == first
    assert inner_runs == ['inner']


@pytest.mark.parametrize('cancel', [False, True])
async def test_nested_tool_hooks_can_request_compaction_and_cancel_the_run(cancel: bool):
    class ControlRun(AbstractCapability[None]):
        async def after_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            result: object,
        ) -> object:
            if call.tool_name == 'inner':
                if cancel:
                    ctx.cancel()
                else:
                    ctx.request_compaction()
                requested.append(call.tool_name)
            return result

    requested: list[str] = []
    agent = Agent(
        FunctionModel(_sequential_calls('outer')),
        name='ledger',
        deps_type=type(None),
        capabilities=[ControlRun(), JournalDurability({})],
    )

    @agent.tool
    async def outer(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested'))
        return 'outer done'

    @agent.tool_plain
    async def inner() -> str:
        return 'inner done'

    if cancel:
        with pytest.raises(RunCancelled):
            await agent.run('Go')
    else:
        # Without a compactor the run warns when it processes the nested hook's request.
        with pytest.warns(UserWarning, match='Compaction was requested'):
            await agent.run('Go')
    assert requested == ['inner']


@dataclass
class _HookCounts(AbstractCapability[None]):
    """Counts the tool calls that ran in `tool_access='refuse'` state, from a hook only, as `ToolBudgets` does."""

    reports: list[list[str]] = field(default_factory=list[list[str]])

    calls: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str])

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        self.calls(ctx).append(call.tool_name)
        return result

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append(list(self.calls(ctx)))
        return result


async def test_hooks_of_a_tool_call_made_inside_a_unit_change_the_runs_refused_state():
    """The hooks of a unit's tool call through the run's tool manager, as `ToolBridge` and `SubAgents` make, change
    `tool_access='refuse'` state on the run's value, while the nested tool's own code is still refused it.

    The hooks run in the unit's code, so their change isn't recorded: a replay that returns the outer unit's recorded
    result without running it doesn't make it again.
    """
    journal: dict[tuple[str, int], object] = {}
    refusals: list[str] = []

    def build(counts: _HookCounts) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(_sequential_calls('outer')),
            name='ledger',
            deps_type=type(None),
            capabilities=[counts, JournalDurability(journal)],
        )

        @agent.tool
        async def outer(ctx: RunContext[None]) -> str:
            assert ctx.tool_manager is not None
            await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested'))
            return 'outer done'

        @agent.tool
        async def inner(ctx: RunContext[None]) -> str:
            with pytest.raises(UserError) as exc_info:
                counts.calls(ctx)
            refusals.append(str(exc_info.value))
            return 'inner done'

        return agent

    first = _HookCounts()
    await build(first).run('Go')
    assert first.reports == [['inner', 'outer']]
    assert refusals == snapshot(
        [
            "`_HookCounts.calls` is not available inside a durable unit: capability state lives in the journal, and a change made here would be lost when the unit is replayed. Declare it with `CapabilityState(..., tool_access='copy')` to give tools a copy whose changes are recorded with the unit, or read it in a capability hook, which runs in journal-level code, and pass what the operation needs as an argument."
        ]
    )

    replayed = _HookCounts()
    await build(replayed).run('Go')
    assert replayed.reports == [['outer']]


@dataclass
class _HookLedger(Ledger):
    """A `Ledger` whose `after_tool_execute` hook records what the nested `inner` call sees, and adds to it."""

    seen_by_hook: list[list[str]] = field(default_factory=list[list[str]])

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        if call.tool_name == 'inner':
            entries = self.entries(ctx)
            self.seen_by_hook.append(list(entries.items))
            entries.items.append('hook')
        return result


async def test_hooks_of_a_tool_call_made_inside_a_unit_change_copy_state_in_that_unit():
    """The hooks of a unit's tool call through the run's tool manager run in the unit's code, without a unit of their
    own: they see the outer tool's change and the nested tool's, and what they change is recorded in the outer unit's
    result, so a replay that returns it without running the unit has it too.
    """
    journal: dict[tuple[str, int], object] = {}

    def build(ledger: _HookLedger) -> Agent[None, str]:
        agent = _ledger_agent(journal, ledger, FunctionModel(_sequential_calls('outer')))

        @agent.tool
        async def outer(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('outer')
            assert ctx.tool_manager is not None
            await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='nested'))
            return 'outer done'

        @agent.tool
        async def inner(ctx: RunContext[None]) -> str:
            ledger.entries(ctx).items.append('inner')
            return 'inner done'

        return agent

    first = _HookLedger()
    await build(first).run('Go')
    assert first.seen_by_hook == [['outer', 'inner']]
    assert first.reports == [['outer', 'inner', 'hook']]
    [outer_key] = [key for key in journal if key[0].endswith('call_tool:outer')]
    effects = JSON_CODEC.load(CallToolResult, journal[outer_key]).side_effects
    assert effects is not None
    assert effects.capability_state == {
        'Ledger.entries': CapabilityStateWrite(base={'items': []}, value={'items': ['outer', 'inner', 'hook']})
    }

    replayed = _HookLedger()
    await build(replayed).run('Go')
    assert replayed.seen_by_hook == []
    assert replayed.reports == [['outer', 'inner', 'hook']]
