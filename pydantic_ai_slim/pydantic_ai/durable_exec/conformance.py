"""The conformance suite for Pydantic AI durable execution engines.

Subclass `DurableEngineSuite` in a pytest module and provide an `engine` fixture: each test runs one cell, a
capability case's calls or a scenario, under the engine, recovers it, and checks the cell's declared
[`Support`][pydantic_ai.durable_exec.conformance.Support] level. The cases and scenarios are the core capabilities'
[`CALLS`][pydantic_ai.capabilities.conformance.CALLS] and
[`SCENARIO_RUNS`][pydantic_ai.capabilities.conformance.SCENARIO_RUNS]; `pydantic_ai_harness.conformance`'s
`HarnessDurableEngineSuite` adds the Pydantic AI Harness cases. Requires pytest and the anyio pytest plugin.

A case whose capability needs an optional dependency that isn't installed is skipped, naming the missing module. Set
the `PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS` environment variable to `1` to fail it instead, so a CI job that installs
every extra can't skip a case unnoticed.

The suite's class, fixtures, `DurableEngine`, `EngineRun`, `Support`, `Recovery` and the level names are stable in 2.x.
Minor releases can add cases, scenarios and checks, or tighten them: a new cell runs as `supported`, so an engine that
fails it declares its support on upgrade, or sets `unlisted = 'pending'`.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

import anyio.lowlevel
import anyio.to_thread
import pytest

from ..agent import Agent
from ..capabilities import AbstractCapability, ValidatedToolArgs, durable_operation
from ..capabilities.conformance import CALLS, SCENARIO_RUNS, Calls, ScenarioRun, ToolCall
from ..exceptions import UserError
from ..messages import (
    AgentStreamEvent,
    CapabilityEvent,
    CustomEvent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from ..models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from ..profiles import ModelProfile
from ..run import AgentRunResult
from ..tools import RunContext, Tool, ToolDefinition
from ..toolsets import AbstractToolset
from ._base import BaseDurabilityCapability
from ._support import EngineRun, Recovery, RecoveryMode, Support, SupportLevel, ran_in_foreground

__all__ = (
    'DurableEngine',
    'DurableEngineSuite',
    'EngineRun',
    'Recovery',
    'RecoveryMode',
    'Support',
    'SupportLevel',
)

PROMPT = 'go'
"""The prompt the suite starts each run with, which tells its model requests apart from a nested run's."""

ANSWER = 'done'
"""What the suite's model answers once it has made its calls: every run's output."""

_UNPROMPTED_REQUEST = 'model.unprompted_request'
"""What the suite counts a model request without `PROMPT` under: a capability's own run on the run's model.

The `n`th such request of a cell, from the second on, is counted under `f'{_UNPROMPTED_REQUEST}.{n}'`: a nested run's
requests can't be told apart by content (`BrowserUse`'s browser agent sends one identical request per step), so each
one gets a key of its own, and a recovery that makes them again counts keys the first run didn't.
"""

_NESTED: Counter[str] = Counter()
"""The requests the suite counted itself since the current cell started: its model's, and those of the stand-ins
`pydantic_ai_harness.conformance` counts."""

_PROMPTED: list[int] = [0]
"""How many model requests with `PROMPT` the suite's model answered since the current cell started."""

_OBSERVED: dict[str, list[str]] = {}
"""What each scenario agent's recorder saw in its latest run, by agent name: an engine may run a copy of it."""


class DurableEngine(Protocol):
    """A durable engine, started in process for the suite: it runs an agent durably, and recovers the run."""

    @property
    def name(self) -> str:
        """The engine's name, for messages."""
        ...

    def durability(self) -> BaseDurabilityCapability[None]:
        """A new durability capability for the engine, which the suite puts last on each agent it builds."""
        ...

    async def run(self, agent: Agent[None, str], prompt: str) -> EngineRun:
        """Run `agent` with `prompt` durably, as the engine runs a workflow, and return what it recorded.

        A run that raises returns the error as its `output` rather than raising it. `EngineRun.units` holds only the
        units whose result the engine recorded; a unit that raised goes in `EngineRun.failed`.
        """
        ...

    async def recover(self, run: EngineRun, *, after: int | None = None) -> EngineRun:
        """Recover `run` from its record, as the engine does after a crash, and return the recovered run.

        Its `units` and `failed` report the recovered run's record the way `run` reports the first run's.

        With `after=k`, keep only the first `k` units of the record, as if the run had stopped there, so the rest
        runs again. Only called when the suite's `can_fork_mid_run` fixture is `True`.
        """
        ...


def _scripted_model(made: Sequence[ToolCall], profile: ModelProfile | None) -> FunctionModel:
    """A model that makes the calls in `made`, one per response, then answers `ANSWER`; call `i` has the ID `call_{i}`.

    Every request past the calls, such as one a call's follow-up causes, gets the answer. It streams when the run
    does, as it does when a capability listens for events. Each request with `PROMPT` is counted in `_PROMPTED`.

    A request whose first message isn't the run's `PROMPT` is a capability's own run on the run's model: it gets the
    answer and is counted, as recovery must not make it again. `profile` is the model's profile.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        if not any(isinstance(part, UserPromptPart) and part.content == PROMPT for part in messages[0].parts):
            made_before = sum(key.startswith(_UNPROMPTED_REQUEST) for key in _NESTED)
            _NESTED[f'{_UNPROMPTED_REQUEST}.{made_before + 1}' if made_before else _UNPROMPTED_REQUEST] += 1
            return ModelResponse(parts=[TextPart(ANSWER)])
        _PROMPTED[0] += 1
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step >= len(made):
            return ModelResponse(parts=[TextPart(ANSWER)])
        tool_name, args = made[step]
        return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id=f'call_{step}')])

    async def stream_response(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for part in respond(messages, info).parts:
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {0: DeltaToolCall(part.tool_name, json.dumps(part.args), tool_call_id=part.tool_call_id)}

    return FunctionModel(respond, stream_function=stream_response, profile=profile)


def _prompts(messages: Sequence[ModelMessage]) -> list[str]:
    """The user prompts in `messages` other than the run's own `PROMPT`: the enqueued ones."""
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart) and part.content != PROMPT
    ]


@dataclass
class _Recorder(AbstractCapability[None]):
    """Records what a scenario's run observes in workflow code: its events, then the messages enqueued into it."""

    agent_name: str

    async def before_run(self, ctx: RunContext[None]) -> None:
        _OBSERVED[self.agent_name] = []

    async def on_event(self, ctx: RunContext[None], *, event: AgentStreamEvent) -> None:
        seen = _OBSERVED.setdefault(self.agent_name, [])
        if isinstance(event, CustomEvent | CapabilityEvent):
            seen.append(f'event:{getattr(event, "text", type(event).__name__)}')
        elif isinstance(event, EnqueuedMessagesEvent):
            seen.extend(f'enqueued:{content}' for content in _prompts(event.messages))

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        _OBSERVED.setdefault(self.agent_name, []).extend(
            f'message:{prompt}' for prompt in _prompts(result.all_messages())
        )
        return result


CONCURRENT_UNITS = 'DurableEngineSuite.concurrent_units'
"""The cell of `test_concurrent_units_keep_their_results`, for `support`."""

_CONCURRENT_CALLS = ('first', 'second')
_second_unit_started = threading.Event()
"""Set when the second call's unit runs, which the first call's first unit waits for when it runs."""
_first_unit_returned: anyio.lowlevel.RunVar[tuple[object, anyio.Event]] = anyio.lowlevel.RunVar('_first_unit_returned')
"""Set once the first call's first unit returned, which the second call waits for, for at most half a second.

One per event loop, on any backend: an engine may run the agent on a new loop each time it replays the run, as Durable
Task does on each orchestration turn, and an event can't be awaited on a loop other than the one it was first awaited
on. Each is held with the `_first_unit_reset` it was made after, so a loop that outlives a reset, such as an engine's
worker loop, makes a new one rather than reuse an event a run before the reset already set.
"""
_first_unit_reset: list[object] = [object()]
"""A new object at each of the cell's resets, before its run and before its recovery."""


def _first_unit_event() -> anyio.Event:
    """The current loop's `_first_unit_returned` event since the latest reset."""
    reset = _first_unit_reset[0]
    held = _first_unit_returned.get(None)
    if held is None or held[0] is not reset:
        held = (reset, anyio.Event())
        _first_unit_returned.set(held)
    return held[1]


_swapped: list[str] = []
"""Each unit that returned another unit's recorded result."""


class _EchoAfterToolCall(AbstractCapability[None]):
    """After each tool call, records labels in durable units: two for the first call, one for the second.

    The second call starts its unit once the first call's first unit returned, or after half a second, and that unit
    only completes once the second call's unit has started: it starts between the first call's two. A replay that
    returns the first unit without reproducing when it completed starts the first call's second unit first, so an
    engine that identifies units by start order swaps them.
    """

    id = 'conformance_echo'

    @durable_operation('echo')
    async def echo(self, label: str) -> str:
        if label == f'{_CONCURRENT_CALLS[0]}:1':
            # A thread-safe event, with a timeout, as an engine may run units on a thread or in a process of its own.
            await anyio.to_thread.run_sync(_second_unit_started.wait, 5)  # workflow-nondeterminism-ok: in a unit
        elif label == _CONCURRENT_CALLS[1]:
            _second_unit_started.set()
        return label

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        first_unit_returned = _first_unit_event()
        if call.tool_name == _CONCURRENT_CALLS[0]:
            await self._check_echo(f'{call.tool_name}:1')
            first_unit_returned.set()
            await self._check_echo(f'{call.tool_name}:2')
        else:
            with anyio.move_on_after(0.5):
                await first_unit_returned.wait()
            # Lets the first call start its second unit first, once its first returned.
            for _ in range(20):
                await anyio.lowlevel.checkpoint()
            await self._check_echo(call.tool_name)
        return result

    async def _check_echo(self, label: str) -> None:
        if (echoed := await self.echo(label)) != label:
            _swapped.append(f'{label!r} returned {echoed!r}')


def _no_result() -> None:
    return None


def _concurrent_calls_agent(durability: BaseDurabilityCapability[None]) -> Agent[None, str]:
    """An agent whose model makes the `_CONCURRENT_CALLS` in one response, then answers `ANSWER`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart(ANSWER)])
        return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=name) for name in _CONCURRENT_CALLS])

    return Agent(
        FunctionModel(respond),
        name='concurrent_units_agent',
        deps_type=type(None),
        tools=[Tool(_no_result, name=name, takes_ctx=False) for name in _CONCURRENT_CALLS],
        capabilities=[_EchoAfterToolCall(), durability],
    )


@dataclass(frozen=True)
class _Fixtures:
    """The suite's fixtures a cell's test passes on to its checks."""

    can_fork_mid_run: bool
    count_requests: Callable[[], Mapping[str, int]]
    runs_background_in_foreground: bool


def _describe(output: str | BaseException) -> str:
    return f'{type(output).__name__}: {output}' if isinstance(output, BaseException) else repr(output)


def _unnumbered(counts: Counter[str]) -> Counter[str]:
    """`counts` with each numbered model request a capability's own run made counted as the first one."""
    unnumbered: Counter[str] = Counter()
    for key, count in counts.items():
        unnumbered[_UNPROMPTED_REQUEST if key.startswith(f'{_UNPROMPTED_REQUEST}.') else key] += count
    return unnumbered


def _repeated(counts: Mapping[str, int]) -> dict[str, int]:
    return {key: count for key, count in counts.items() if count > 1}


class DurableEngineSuite:
    """Subclass in your test suite and provide the `engine` fixture.

    Each test runs one cell under the engine: a case's calls (`test_case`) or a scenario (`test_scenario`). It runs
    the agent, recovers the run, and checks the cell's level in `support`. A cell `support` doesn't list is
    `supported`:

    - `supported`: the run returns the answer and makes each counted request once, or as many times as
      `expected_requests` pins it. Recovery from the whole record returns the same, records the same units, observes
      the same, and makes no counted request again. With `can_fork_mid_run`, recovery from the middle of the record
      returns and observes the same, and keeps the units before the cut. When `expected_units` names the units, the
      run records exactly those. A case whose calls cause follow-ups makes one model request per call, one per
      follow-up and one to answer, or none per follow-up with `runs_background_in_foreground`.
    - `limited`: the same, except that the cell's `check` asserts the limit, and owns the count of the model
      requests `expected_units` pins.
    - `refused`: the engine raises a [`UserError`][pydantic_ai.exceptions.UserError] matching `match`, before the
      refused operation records anything: at build or run start, or mid-run. A refused operation that runs in a unit
      leaves that one unit failed, with no result recorded for it. The units recorded before it are unaffected, so
      recovering the record records the same units, fails the same unit and refuses again, without a counted
      request.
    - `broken`: some check above fails with a message, or the run raises an error, that matches `match`, and every
      other check passes: a failure `match` doesn't explain fails the cell, naming it. Once the bug is fixed nothing
      matches, and the cell fails, saying to update it.

    A `restart` [`Recovery`][pydantic_ai.durable_exec.conformance.Recovery] makes the cells that check recovery
    equality limited: a recovery makes each counted request exactly once more, returns the same output, and observes
    the same.
    """

    pytestmark = pytest.mark.anyio

    support: ClassVar[Mapping[str, Support]] = {}
    """The cells that aren't `supported`, keyed by case or scenario name."""
    recovery: ClassVar[Recovery] = Recovery()
    """How the engine recovers a run."""
    unlisted: ClassVar[Literal['supported', 'pending']] = 'supported'
    """How to treat a cell `support` doesn't list. `'pending'` reports one that fails as an expected failure rather
    than an error, so a case or scenario a new release adds doesn't fail your CI until you declare its support."""
    cases: ClassVar[Mapping[str, Calls]] = CALLS
    """The cases the suite runs, by capability class name: the core capabilities' `CALLS` by default."""
    scenarios: ClassVar[Mapping[str, ScenarioRun]] = SCENARIO_RUNS
    """The scenarios the suite runs, named `<owner>.<scenario>`: `SCENARIO_RUNS` by default."""

    @pytest.fixture
    def engine(self) -> DurableEngine | AsyncIterator[DurableEngine]:
        raise NotImplementedError('provide an `engine` fixture')

    @pytest.fixture
    def can_fork_mid_run(self) -> bool:
        """Override to return `False` if the engine can't recover a run from part of its record. Document the limit."""
        return True

    @pytest.fixture
    def runs_background_in_foreground(self) -> bool:
        """Override to return `True` if the engine runs a backgrounded tool call in the foreground.

        An engine that runs tool calls one at a time does: a `BackgroundTools` call's result then comes back inline,
        as its tool return, so a case whose calls cause follow-ups causes none. The suite then expects no follow-up
        request, and fails the case while `support` declares any of its capability's cells `supported`, or none
        `limited`. Declare the cells the limit affects `limited`, and document the limit.
        """
        return False

    _runs_background_in_foreground: bool = False
    """The `runs_background_in_foreground` fixture's value for the current test."""

    @pytest.fixture(autouse=True)
    def _keep_runs_background_in_foreground(self, runs_background_in_foreground: bool) -> None:
        """Keep the fixture's value for `test_case` and `test_scenario`, whose parameters are stable."""
        self._runs_background_in_foreground = runs_background_in_foreground

    @pytest.fixture
    def count_requests(self) -> Callable[[], Mapping[str, int]]:
        """Count the requests the cases' stand-ins make from now on, by kind.

        The suite counts the model requests of a capability's own runs itself, and `HarnessDurableEngineSuite` the
        stores its cases use; the core cases' stand-ins make no other request. Override it to count the stand-ins
        of a case of your own.
        """
        return dict

    def expected_units(self, name: str) -> Sequence[str] | None:
        """The units a run of the case `name` records besides its model requests, in order, to pin their names.

        `None`, the default, leaves them unpinned. Pinning them needs `model_request_unit` as well: a case this pins
        fails while `model_request_unit` returns `None` for it.
        """
        return None

    def expected_requests(self, name: str) -> Mapping[str, int] | None:
        """The requests a run of the case `name` makes, by kind, to pin them.

        They're counted as `count_requests` counts them, together with the suite's own count of the model requests a
        capability's own run makes (`model.unprompted_request`).

        `None`, the default, only checks that the run makes none twice. Pinned, the run makes exactly those, so a case
        whose run makes a request once per model request, say, pins it at that count. Pinning them also fails a
        stand-in that stops making its request, which would otherwise leave recovery nothing to repeat.
        """
        return None

    def model_request_unit(self, name: str) -> str | None:
        """The unit the engine records for a model request of the case `name`, which `expected_units` leaves out.

        A unit counts as a model request when it is this name or starts with this name and a `:`, so an engine that
        names its unit after the model returns the name without it: under `ModelFallback`, the fallback model's
        request then counts as a model request too, rather than as one of the case's own units.

        A run streams its requests when a capability listens for events, which can rename the unit. Pinning needs it.
        """
        return None

    def marks(self, name: str) -> Collection[pytest.MarkDecorator]:
        """The pytest marks to put on the test of the case or scenario `name`."""
        return ()

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        for argname, names in (('case_name', self.cases), ('scenario_name', self.scenarios)):
            if argname in metafunc.fixturenames:
                params = [pytest.param(name, marks=self.marks(name), id=name) for name in sorted(names)]
                metafunc.parametrize(argname, params)

    async def test_case(
        self,
        case_name: str,
        engine: DurableEngine,
        can_fork_mid_run: bool,
        count_requests: Callable[[], Mapping[str, int]],
        tmp_path: Path,
    ) -> None:
        """A case's calls, made one per response, recover the way the cell says."""
        await self._check(
            case_name,
            self.cases[case_name],
            None,
            engine,
            _Fixtures(can_fork_mid_run, count_requests, self._runs_background_in_foreground),
            tmp_path,
        )

    async def test_scenario(
        self,
        scenario_name: str,
        engine: DurableEngine,
        can_fork_mid_run: bool,
        count_requests: Callable[[], Mapping[str, int]],
        tmp_path: Path,
    ) -> None:
        """What a scenario's run observes, its events and enqueued messages, comes back the same, each once."""
        scenario = self.scenarios[scenario_name]
        await self._check(
            scenario_name,
            scenario.calls,
            scenario.observed,
            engine,
            _Fixtures(can_fork_mid_run, count_requests, self._runs_background_in_foreground),
            tmp_path,
        )

    async def test_concurrent_units_keep_their_results(self, engine: DurableEngine) -> None:
        """Units of concurrent tool calls, which start in another order on a replay, each return their own result.

        An engine that identifies units by the order they start in swaps them, so it must set
        [`steps_identified_by_start_order`][pydantic_ai.durable_exec.DurabilityEngineSpec.steps_identified_by_start_order]
        on its spec, which skips this: the features that run work concurrently then handle it.
        """
        durability = engine.durability()
        if durability.engine_spec.steps_identified_by_start_order:
            pytest.skip(f'{engine.name} sets `steps_identified_by_start_order`')
        _swapped.clear()
        _second_unit_started.clear()
        _first_unit_reset[0] = object()
        run = await engine.run(_concurrent_calls_agent(durability), PROMPT)
        breaks = [] if run.output == ANSWER else [f'the run returned {_describe(run.output)}, not {ANSWER!r}']
        _first_unit_reset[0] = object()
        recovered = await engine.recover(run)
        if recovered.output != run.output:
            breaks.append(f'recovery returned {_describe(recovered.output)}, not {_describe(run.output)}')
        if _swapped:
            breaks.append(
                f"a unit returned another unit's recorded result ({', '.join(_swapped)}): set "
                '`steps_identified_by_start_order` on the engine spec'
            )
        self._assert_cell(CONCURRENT_UNITS, engine, run, breaks)

    async def _check(
        self,
        name: str,
        calls: Calls,
        observed: tuple[str, ...] | None,
        engine: DurableEngine,
        fixtures: _Fixtures,
        directory: Path,
    ) -> None:
        self._check_foreground_cells(name, engine, fixtures.runs_background_in_foreground)
        _NESTED.clear()
        _PROMPTED[0] = 0

        async def counts() -> Counter[str]:
            # The stand-ins may count in files, so the count is read off the event loop.
            counted = await anyio.to_thread.run_sync(fixtures.count_requests)  # workflow-nondeterminism-ok: test-side
            return Counter({**counted, **_NESTED})

        agent_name = re.sub(r'\W', '_', name) + '_agent'
        observer = None if observed is None else agent_name
        try:
            # A capability that refuses the engine may already refuse when it's built, which the cell's level judges
            # like any refusal.
            built = await _build(name, calls, directory)
            agent = _agent(agent_name, calls, built, engine.durability(), observer=observer)
        except UserError as error:
            run = EngineRun('', error)
        else:
            run = await _observed(engine.run(agent, PROMPT), observer)

        if isinstance(run.output, BaseException):
            breaks = [f'the run raised {_describe(run.output)}']
            breaks += await self._refusal_breaks(engine, run, observer, counts) if run.units or run.failed else []
        else:
            foreground = fixtures.runs_background_in_foreground
            breaks = self._run_breaks(name, calls, observed, run, await counts(), foreground=foreground)
            breaks += await self._recovery_breaks(engine, run, observer, fixtures.can_fork_mid_run, counts)
        self._assert_cell(name, engine, run, breaks)

    def _check_foreground_cells(self, name: str, engine: DurableEngine, foreground: bool) -> None:
        """Fail a follow-up case when its capability's cells disagree with `runs_background_in_foreground`.

        A follow-up case is one whose calls cause follow-ups. The capability's cells are its case's and its scenarios', named `<owner>.<scenario>` after it. With the fixture,
        none may be declared `supported`, and one must be `limited`, as a cell `support` doesn't list is `supported`;
        without it, none may be `limited` by `ran_in_foreground`, the check of a call that ran in the foreground.
        """
        calls = self.cases.get(name)
        if calls is None or not calls.follow_ups:
            return
        cells = {cell_name: cell for cell_name, cell in self.support.items() if cell_name.partition('.')[0] == name}
        disagreeing = sorted(
            cell_name
            for cell_name, cell in cells.items()
            if (cell.level == 'supported' if foreground else cell.check is ran_in_foreground)
        )
        if foreground and not disagreeing and not any(cell.level == 'limited' for cell in cells.values()):
            pytest.fail(
                f'`runs_background_in_foreground` returns `True` under {engine.name}, but `support` declares no '
                f'{name} cell `limited`: declare the limit on the cells it affects',
                pytrace=False,
            )
        if disagreeing:
            says = 'returns `True`' if foreground else 'returns `False`'
            declared = 'declares them `supported`' if foreground else 'limits them by `ran_in_foreground`'
            pytest.fail(
                f'`runs_background_in_foreground` {says} under {engine.name}, but `support` {declared}: '
                f'{", ".join(disagreeing)}',
                pytrace=False,
            )

    def _run_breaks(
        self,
        name: str,
        calls: Calls,
        observed: tuple[str, ...] | None,
        run: EngineRun,
        first: Counter[str],
        *,
        foreground: bool,
    ) -> list[str]:
        """How the first run breaks the cell: its answer, its requests, its units and what it observed."""
        breaks = [] if run.output == ANSWER else [f'the run returned {_describe(run.output)}, not {ANSWER!r}']
        follow_ups = 0 if foreground else calls.follow_ups
        breaks += self._follow_up_breaks(name, calls, follow_ups, foreground=foreground)
        expected_requests = self.expected_requests(name)
        if expected_requests is None:
            if repeated := _repeated(first):
                breaks.append(f'a request was made more than once: {repeated}')
        elif first != Counter(expected_requests):
            breaks.append(f'the run made {dict(first)}, not {dict(expected_requests)}')
        if observed is not None and tuple(run.observed) != observed:
            breaks.append(f'the run observed {run.observed}, not {list(observed)}')
        expected = self.expected_units(name)
        if expected is not None:
            breaks += self._unit_breaks(name, calls, follow_ups, run, expected)
        return breaks

    def _follow_up_breaks(self, name: str, calls: Calls, follow_ups: int, *, foreground: bool) -> list[str]:
        """How the first run's model requests break the follow-ups of a case whose calls cause them.

        The suite's model counts its requests in the test's process: an engine that makes them elsewhere leaves the
        count at zero, which isn't checked. A `limited` cell owns its model request count.
        """
        prompted = _PROMPTED[0]
        cell = self.support.get(name)
        if not calls.follow_ups or not prompted or (cell is not None and cell.level == 'limited'):
            return []
        expected = len(calls.made) + follow_ups + 1
        if prompted == expected:
            return []
        message = (
            f'the run asked its model {prompted} times, not {expected}: once per call, per follow-up and to answer'
        )
        if not foreground and prompted == len(calls.made) + 1:
            message += (
                '. No follow-up came, as when the engine runs a backgrounded call in the foreground: if it does, '
                'return `True` from the `runs_background_in_foreground` fixture'
            )
        elif foreground and prompted == len(calls.made) + calls.follow_ups + 1:
            message += (
                '. A follow-up came, so the engine ran a backgrounded call in the background, but the '
                '`runs_background_in_foreground` fixture returns `True`'
            )
        return [message]

    def _unit_breaks(
        self, name: str, calls: Calls, follow_ups: int, run: EngineRun, expected: Sequence[str]
    ) -> list[str]:
        """How the first run's units break the pin of `expected_units`: one model request per response, and the rest."""
        model_request = self.model_request_unit(name)
        if model_request is None:
            pytest.fail(
                f'`expected_units` pins {name!r}, but `model_request_unit` returns `None`, so the suite cannot tell '
                'the model requests from the units it pins',
                pytrace=False,
            )
        breaks: list[str] = []

        def is_request(unit: str) -> bool:
            return unit == model_request or unit.startswith(f'{model_request}:')

        requests = sum(map(is_request, run.units))
        cell = self.support.get(name)
        counted = cell is None or cell.level != 'limited'
        if counted and requests != len(calls.made) + follow_ups + 1:
            breaks.append(
                f'the run recorded {requests} `{model_request}` units, not one per call, one per follow-up and '
                'one to answer'
            )
        recorded = tuple(unit for unit in run.units if not is_request(unit))
        if recorded != tuple(expected):
            breaks.append(
                f'the calls record {recorded!r}, not {tuple(expected)!r}. A recorded name is what a run from an '
                'earlier release recovers by: change it only with a compatibility note'
            )
        return breaks

    async def _recovery_breaks(
        self,
        engine: DurableEngine,
        run: EngineRun,
        observer: str | None,
        can_fork_mid_run: bool,
        counts: Callable[[], Awaitable[Counter[str]]],
    ) -> list[str]:
        """How recovering `run` breaks the cell: under replay, it must recover the same and repeat no request."""
        first = await counts()
        recovered = await _observed(engine.recover(run), observer)
        after = await counts()
        if self.recovery.mode == 'restart':
            # A restart runs a capability's own run on the model again, which numbers its request as a later one.
            first, after = _unnumbered(first), _unnumbered(after)
            repeated = after - first
            breaks = (
                [] if repeated == first else [f'a restart made {dict(repeated)} again, not each of {dict(first)} once']
            )
            if recovered.output != run.output:
                breaks.append(f'recovery returned {_describe(recovered.output)}, not {run.output!r}')
            # A restart runs the agent again, so it observes each event and enqueued message again, once.
            return breaks + _observed_breaks('recovery', run, recovered)
        breaks = _differences('recovery', run, recovered)
        if after != first:
            breaks.append(f'recovery made a request again: {dict(first)} became {dict(after)}')
        if can_fork_mid_run and (kept := len(run.units) // 2):
            # The units past the cut run again against what the whole first run left behind, such as the files it
            # wrote, so they may differ from the first run's: the ones before it must not.
            recovered = await _observed(engine.recover(run, after=kept), observer)
            breaks += _differences(f'recovery from unit {kept}', run, recovered, kept=kept)
        return breaks

    async def _refusal_breaks(
        self, engine: DurableEngine, run: EngineRun, observer: str | None, counts: Callable[[], Awaitable[Counter[str]]]
    ) -> list[str]:
        """How a run refused mid-run breaks the rule that the units it recorded first are unaffected."""
        before = await counts()
        recovered = await _observed(engine.recover(run), observer)
        after = await counts()
        breaks: list[str] = []
        if len(run.failed) > 1:
            breaks.append(f'the refused run recorded more than the refused unit as failed: {run.failed}')
        if completed := sorted(set(run.failed) & set(run.units)):
            breaks.append(f'the refused run also recorded a result for the unit that raised: {completed}')
        if recovered.units != run.units:
            breaks.append(f'recovering the refused run recorded {recovered.units}, not {run.units}')
        if recovered.failed != run.failed:
            breaks.append(f'recovering the refused run failed {recovered.failed}, not {run.failed}')
        if not isinstance(recovered.output, UserError) or str(recovered.output) != str(run.output):
            breaks.append(f'recovering the refused run returned {_describe(recovered.output)}, not the refusal')
        if self.recovery.mode == 'replay' and after != before:
            breaks.append(f'recovering the refused run made a request again: {dict(before)} became {dict(after)}')
        return breaks + _observed_breaks('recovering the refused run', run, recovered)

    def _assert_cell(self, name: str, engine: DurableEngine, run: EngineRun, breaks: list[str]) -> None:
        cell = self.support.get(name)
        if cell is None:
            if breaks and self.unlisted == 'pending':
                pytest.xfail(f'{name} is pending under {engine.name}: declare its support ({"; ".join(breaks)})')
            cell = Support('supported')
        where = f'{name} under {engine.name}'
        if cell.level == 'untested':
            pytest.fail(f'{where} is declared `untested`: run it, or declare it `refused` or `broken`')
        elif cell.level in ('supported', 'limited'):
            assert not breaks, f'{where}: ' + '; '.join(breaks)
            if cell.check is not None:
                cell.check(run)
        elif cell.level == 'refused':
            assert cell.match is not None
            refused = isinstance(run.output, UserError) and re.search(cell.match, str(run.output)) is not None
            assert refused, (
                f'{where} no longer raises {cell.match!r}: update its cell ({"; ".join(breaks) or "it passes"})'
            )
            assert breaks[1:] == [], f'{where} is refused, but not before it records anything: ' + '; '.join(breaks[1:])
        else:
            assert cell.match is not None
            unexplained = [line for line in breaks if re.search(cell.match, line) is None]
            assert len(unexplained) < len(breaks), (
                f'{where} no longer shows {cell.match!r}: update its cell ({"; ".join(breaks) or "it now passes"})'
            )
            assert not unexplained, f'{where} breaks beyond {cell.match!r}: ' + '; '.join(unexplained)


_REQUIRE_EXTRAS_VARIABLE = 'PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS'
"""The environment variable that, set to `1` or `true`, fails a case whose extra isn't installed instead of skipping."""

_OWN_PACKAGES = ('pydantic_ai', 'pydantic_ai_harness')
"""Packages a case's build imports from, which are installed whenever the suite is: a module missing from one is a
broken install, not an extra."""


def _extras_required() -> bool:
    """Whether `PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS` asks to fail a case whose extra isn't installed."""
    value = os.environ.get(_REQUIRE_EXTRAS_VARIABLE, '').strip().lower()  # workflow-nondeterminism-ok: test-side
    if value in ('', '0', 'false'):
        return False
    if value in ('1', 'true'):
        return True
    raise ValueError(f'`{_REQUIRE_EXTRAS_VARIABLE}` must be `1`, `true`, `0` or `false`, not {value!r}')


async def _build(
    name: str, calls: Calls, directory: Path
) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
    """What the case `name`'s calls run against, skipping the case when its build can't find an optional module.

    Only a module that isn't installed skips it, and only one outside `pydantic_ai` and `pydantic_ai_harness`: any
    other `ImportError`, such as a name a mismatched version lacks, fails it. With
    `PYDANTIC_AI_REQUIRE_CONFORMANCE_EXTRAS` set, a missing module fails it too.
    """
    try:
        # A build may write the files its stand-ins read, so it runs off the event loop.
        return await anyio.to_thread.run_sync(calls.build, directory)  # workflow-nondeterminism-ok: test-side
    except ImportError as error:
        missing = _missing_module(error)
        if missing is None or missing.partition('.')[0] in _OWN_PACKAGES:
            raise
        message = f'{name} needs `{missing}`, from an optional dependency that is not installed'
        if _extras_required():
            pytest.fail(f'{message}, and `{_REQUIRE_EXTRAS_VARIABLE}` is set: {error}')
        pytest.skip(f'{message}: {error}')


def _missing_module(error: BaseException) -> str | None:
    """The module `error` says isn't installed, following the chain an install hint re-raises it under."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, ModuleNotFoundError):
            return current.name or str(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _agent(
    name: str,
    calls: Calls,
    built: Sequence[AbstractCapability[None] | AbstractToolset[None]],
    durability: BaseDurabilityCapability[None],
    *,
    observer: str | None,
) -> Agent[None, str]:
    """The agent that makes the calls of `calls` against `built`, under `durability`.

    With an `observer`, it streams, and records what it observes under that name.
    """
    return Agent(
        _scripted_model(calls.made, calls.model_profile),
        name=name,
        deps_type=type(None),
        toolsets=[part for part in built if isinstance(part, AbstractToolset)],
        capabilities=[
            *([] if observer is None else [_Recorder(observer)]),
            *(part for part in built if isinstance(part, AbstractCapability)),
            durability,
        ],
    )


async def _observed(running: Awaitable[EngineRun], observer: str | None) -> EngineRun:
    """The run `running` returns, with what the recorder named `observer`, if any, saw it observe."""
    run = await running
    if observer is not None:
        run.observed = _OBSERVED.pop(observer, [])
    return run


def _differences(label: str, run: EngineRun, recovered: EngineRun, *, kept: int | None = None) -> list[str]:
    """How `recovered` differs from `run`: its output, its units, and what it observed, with nothing lost or added.

    With `kept`, only the first `kept` units, which the recovery kept, must be the same.
    """
    breaks: list[str] = []
    if recovered.output != run.output:
        breaks.append(f'{label} returned {_describe(recovered.output)}, not {run.output!r}')
    if recovered.units[:kept] != run.units[:kept]:
        breaks.append(f'{label} recorded {recovered.units}, not {run.units}')
    return breaks + _observed_breaks(label, run, recovered)


def _observed_breaks(label: str, run: EngineRun, recovered: EngineRun) -> list[str]:
    """What `recovered` observed that `run` didn't, or the other way around: each event and message must be kept once."""
    lost = sorted((Counter(run.observed) - Counter(recovered.observed)).elements())
    added = sorted((Counter(recovered.observed) - Counter(run.observed)).elements())
    return ([f'{label} lost {lost}'] if lost else []) + ([f'{label} added {added}'] if added else [])
