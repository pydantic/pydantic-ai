"""`CapabilityState` gives a capability typed state per run, held by the run rather than the capability instance.

Network-free: these pin which run, activation and instance a value belongs to, which no recorded provider exchange
shows, so they drive `Agent.run` with a `FunctionModel`.
"""

from __future__ import annotations

import contextvars
import inspect
import itertools
import threading
import warnings
from copy import copy
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import ClassVar, assert_type

import anyio
import anyio.lowlevel
import pytest

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityState,
    CombinedCapability,
    DynamicCapability,
    ValidatedToolArgs,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import WorkspaceRef

from ._inline_snapshot import snapshot
from ._timeouts import READINESS_WAIT_TIMEOUT


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _calls(tool_name: str, times: int):
    """Calls `tool_name` once per response, `times` times, then answers with the last return."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        if len(returns) < times:
            return ModelResponse(parts=[ToolCallPart(tool_name, {})])
        return ModelResponse(parts=[TextPart(str(returns[-1].content) if returns else 'done')])

    return model_fn


@dataclass
class CallCounter(AbstractCapability[None]):
    """Counts the tool calls of each run, and reports the count when the run ends."""

    reports: dict[str, int] = field(default_factory=dict[str, int])

    @dataclass
    class Counts:
        calls: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        counts = self.counts(ctx)
        assert_type(counts, CallCounter.Counts)
        counts.calls += 1
        return result

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        assert isinstance(ctx.prompt, str)
        self.reports[ctx.prompt] = self.counts(ctx).calls
        return result


async def test_state_is_typed_and_counts_within_a_run() -> None:
    counter = CallCounter()
    agent = Agent(FunctionModel(_calls('ping', 3)), capabilities=[counter], deps_type=type(None))

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    await agent.run('one')
    await agent.run('two')

    # Each run starts from a fresh value, without a `for_run` copy.
    assert counter.reports == {'one': 3, 'two': 3}


async def test_concurrent_runs_of_one_agent_have_their_own_state() -> None:
    counter = CallCounter()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        prompt = first.parts[-1]
        assert isinstance(prompt, UserPromptPart)
        times = {'short': 2, 'long': 5}[str(prompt.content)]
        return _calls('ping', times)(messages, info)

    agent = Agent(FunctionModel(model_fn), capabilities=[counter], deps_type=type(None))

    @agent.tool_plain
    async def ping() -> str:
        # Hands control to the other run between every call, so the two runs interleave.
        await anyio.lowlevel.checkpoint()
        return 'pong'

    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.run, 'short')
        tg.start_soon(agent.run, 'long')

    assert counter.reports == {'short': 2, 'long': 5}


@dataclass
class Tally(AbstractCapability[None]):
    """Counts its activations in run-scoped and activation-scoped state, logging what each hook reads."""

    log: list[str] = field(default_factory=list[str])
    fail_activate: int = 0

    @dataclass
    class Counts:
        activations: int = 0

    run_counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)
    activation_counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts, scope='activation')

    async def on_activate(self, ctx: RunContext[None]) -> None:
        run, activation = self.run_counts(ctx), self.activation_counts(ctx)
        run.activations += 1
        activation.activations += 1
        self.log.append(f'{self.id}: activate run={run.activations} activation={activation.activations}')
        if self.fail_activate:
            self.fail_activate -= 1
            raise RuntimeError(f'{self.id} cannot activate')

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        self.log.append(f'{self.id}: deactivate activation={self.activation_counts(ctx).activations}')

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        run, activation = self.run_counts(ctx), self.activation_counts(ctx)
        self.log.append(f'{self.id}: after_run run={run.activations} activation={activation.activations}')
        return result


@dataclass
class CopiedTally(Tally):
    """A `Tally` whose state tools get a copy of, so a tool call, such as `load_capability`, works on its own copy."""

    run_counts: ClassVar[CapabilityState[Tally.Counts]] = CapabilityState(Tally.Counts, tool_access='copy')
    activation_counts: ClassVar[CapabilityState[Tally.Counts]] = CapabilityState(
        Tally.Counts, scope='activation', tool_access='copy'
    )


def _loads(log: list[str], *names: str):
    """Loads each of `names` in turn, one per response, then answers."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        log.append('model request')
        if len(returns) < len(names):
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': names[len(returns)]})])
        return ModelResponse(parts=[TextPart('done')])

    return model_fn


@pytest.mark.parametrize('tally', [Tally, CopiedTally])
async def test_activation_state_starts_fresh_when_a_capability_is_loaded_again(tally: type[Tally]) -> None:
    """A load that fails deactivates what it activated, and loading again activates it from fresh state.

    Run-scoped state carries on, so a limit kept there can't be reset by unloading and reloading. The hooks a
    `load_capability` call fires change the run's values, not the call's copies, so that holds for
    `tool_access='copy'` state too.
    """
    log: list[str] = []
    group = CombinedCapability[None](
        [tally(log=log, id='one'), tally(log=log, id='two', fail_activate=1)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    agent = Agent(FunctionModel(_loads(log, 'group', 'group')), capabilities=[group], deps_type=type(None))

    await agent.run('hi')

    assert log == snapshot(
        [
            'model request',
            'one: activate run=1 activation=1',
            'two: activate run=1 activation=1',
            'one: deactivate activation=1',
            'model request',
            'one: activate run=2 activation=1',
            'two: activate run=2 activation=1',
            'model request',
            'two: deactivate activation=1',
            'one: deactivate activation=1',
            'two: after_run run=2 activation=0',
            'one: after_run run=2 activation=0',
        ]
    )


async def test_a_wrapped_capability_drops_its_activation_state_when_the_wrapper_deactivates() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_loads(log)),
        capabilities=[WrapperCapability(wrapped=Tally(log=log, id='inner'))],
        deps_type=type(None),
    )

    await agent.run('hi')

    # `on_deactivate` reads the activation's state; `after_run`, which comes after it, gets a fresh value.
    assert log == snapshot(
        [
            'inner: activate run=1 activation=1',
            'model request',
            'inner: deactivate activation=1',
            'inner: after_run run=1 activation=0',
        ]
    )


@dataclass
class Copying(AbstractCapability[None]):
    """A capability whose `for_run` copy keeps the toolset it was built with, which holds the original instance."""

    @dataclass
    class Requests:
        seen: int = 0
        seeded: bool = False

    requests: ClassVar[CapabilityState[Requests]] = CapabilityState(Requests)

    def __post_init__(self) -> None:
        self.toolset = FunctionToolset[None](id='copying')
        capability = self

        @self.toolset.tool
        def requests_seen(ctx: RunContext[None]) -> str:
            requests = capability.requests(ctx)
            return f'seen={requests.seen} seeded={requests.seeded}'

    def get_toolset(self) -> FunctionToolset[None]:
        return self.toolset

    async def for_run(self, ctx: RunContext[None]) -> Copying:
        return copy(self)

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.requests(ctx).seeded = True

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.requests(ctx).seen += 1
        return request_context


async def test_a_for_run_copy_and_the_instance_it_was_made_from_share_state() -> None:
    agent = Agent(FunctionModel(_calls('requests_seen', 2)), capabilities=[Copying()], deps_type=type(None))

    result = await agent.run('hi')

    # The tool reads the original instance's state, which is the copy's, including what the copy's `before_run` set.
    assert result.output == 'seen=2 seeded=True'


@dataclass
class StartsFromState(AbstractCapability[None]):
    """A capability whose `for_run` computes a field from its state, which the run warns about."""

    @dataclass
    class Seed:
        value: int = 0

    seed: ClassVar[CapabilityState[Seed]] = CapabilityState(Seed)

    start: int = 0

    async def for_run(self, ctx: RunContext[None]) -> StartsFromState:
        return replace(self, start=self.seed(ctx).value)


async def test_for_run_warns_when_it_reads_or_changes_state() -> None:
    """The run can copy what `for_run` returns, and holds a value per instance, so the copy wouldn't see it."""
    agent = Agent(TestModel(), capabilities=[StartsFromState()], deps_type=type(None))

    with pytest.warns(PydanticAIDeprecationWarning) as warned:
        await agent.run('hi')
    assert [str(warning.message) for warning in warned] == snapshot(
        [
            "`StartsFromState.seed` shouldn't be used in `for_run`. Capability state lives on the run, held for each capability instance, and the run can copy the instance `for_run` returns, such as when it merges capabilities with the same `id`, so the copy the hooks run on wouldn't see it. Set up state in `before_run`, `on_activate` or another hook, and keep values `for_run` computes as fields on the instance it returns. This will raise a `UserError` in the next major version."
        ]
    )
    # It points at the `for_run` that read the state.
    assert [warning.filename for warning in warned] == [__file__]


@pytest.mark.parametrize('per_run_step', [False, True])
async def test_a_dynamic_capability_factory_uses_state_without_a_warning(per_run_step: bool) -> None:
    """A factory isn't the capability's own `for_run`, even on a per-step one's first step, which `for_run` runs."""
    counter = CallCounter()
    seen_by_factory: list[int] = []

    def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        seen_by_factory.append(counter.counts(ctx).calls)
        return None

    agent = Agent(
        FunctionModel(_calls('ping', 2)),
        capabilities=[counter, DynamicCapability[None](factory, per_run_step=per_run_step)],
        deps_type=type(None),
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        await agent.run('hi')

    # Called once per run, or from `for_run` and then once per step, reading the run's count each time.
    assert seen_by_factory == ([0, 0, 1, 2] if per_run_step else [0])


@dataclass
class AskedForWorkspace(AbstractCapability[None]):
    """A capability whose `get_workspace`, which runs before `for_run`, sets state its `for_run` copy reads."""

    @dataclass
    class Asked:
        asked: bool = False

    asked: ClassVar[CapabilityState[Asked]] = CapabilityState(Asked)

    seen: list[bool] = field(default_factory=list[bool])

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> None:
        self.asked(ctx).asked = True

    async def for_run(self, ctx: RunContext[None]) -> AskedForWorkspace:
        return copy(self)

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.seen.append(self.asked(ctx).asked)


async def test_state_set_before_for_run_moves_to_its_copy() -> None:
    capability = AskedForWorkspace()

    await Agent(TestModel(), capabilities=[capability], deps_type=type(None)).run('hi')

    assert capability.seen == [True]


async def test_a_run_for_run_starts_uses_its_own_state() -> None:
    """Only the state of the run resolving `for_run` is refused: a run it starts reads and changes its own."""
    counter = CallCounter()
    inner = Agent(FunctionModel(_calls('ping', 2)), capabilities=[counter], deps_type=type(None))

    @inner.tool_plain
    def ping() -> str:
        return 'pong'

    @dataclass
    class Delegating(AbstractCapability[None]):
        async def for_run(self, ctx: RunContext[None]) -> Delegating:
            await inner.run('inner')
            return self

    outer = Agent(TestModel(), capabilities=[Delegating(), counter], deps_type=type(None))

    await outer.run('outer')

    # The outer run's hooks read its state after `for_run`.
    assert counter.reports == {'inner': 2, 'outer': 0}


@dataclass
class Registered(AbstractCapability[None]):
    """A capability whose `for_run` makes a copy, so registering one instance twice makes two."""

    @dataclass
    class Requests:
        seen: int = 0

    requests: ClassVar[CapabilityState[Requests]] = CapabilityState(Requests)

    reports: list[int] = field(default_factory=list[int])

    async def for_run(self, ctx: RunContext[None]) -> Registered:
        return copy(self)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.requests(ctx).seen += 1
        return request_context

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append(self.requests(ctx).seen)
        return result


async def test_reading_state_through_an_instance_registered_twice_raises_while_two_copies_are_live() -> None:
    registered = Registered()
    agent = Agent(FunctionModel(_calls('by_original', 1)), capabilities=[registered, registered], deps_type=type(None))

    @agent.tool
    def by_original(ctx: RunContext[None]) -> str:
        return str(registered.requests(ctx).seen)

    with pytest.raises(UserError) as exc_info:
        await agent.run('hi')
    assert str(exc_info.value) == snapshot(
        "`Registered` is registered more than once in this run, and `for_run` made a copy for each, so its `CapabilityState` can't tell which one the original instance means: read it through the copy's own `ctx` hooks, or register the instance once."
    )


async def test_each_copy_of_an_instance_registered_twice_reads_its_own_state() -> None:
    registered = Registered()
    agent = Agent(FunctionModel(_calls('ping', 1)), capabilities=[registered, registered], deps_type=type(None))

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    await agent.run('hi')

    # Each copy counted the two model requests itself, and reported them from its own hook.
    assert registered.reports == [2, 2]


async def test_a_per_step_capability_copied_again_on_a_later_step_keeps_one_live_copy() -> None:
    registered = Registered(id='registered', description='Counts requests.', defer_loading=True)
    seen_by_tool: list[int] = []

    def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        # Dropped on the second step and returned again on the third, so `for_run` copies it twice.
        return None if ctx.run_step == 1 else registered

    agent = Agent(
        FunctionModel(_calls('ping', 3)),
        capabilities=[DynamicCapability[None](factory, per_run_step=True)],
        deps_type=type(None),
    )

    @agent.tool
    def ping(ctx: RunContext[None]) -> str:
        # Through the original instance, which the copy of the current step stands in for.
        requests = registered.requests(ctx)
        requests.seen += 1
        seen_by_tool.append(requests.seen)
        return 'pong'

    await agent.run('hi')

    # No call raised for two live copies: only one exists at a time. The second copy kept the first one's count.
    assert seen_by_tool == [1, 2, 3]


async def test_a_per_step_wrapper_copied_again_on_a_later_step_keeps_one_live_copy_of_what_it_wraps() -> None:
    registered = Registered(id='registered', description='Counts requests.', defer_loading=True)
    wrapper = WrapperCapability[None](wrapped=registered)
    seen_by_tool: list[int] = []

    def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        # The wrapper is dropped on the second step and returned again on the third, so what it wraps is copied twice.
        return None if ctx.run_step == 1 else wrapper

    agent = Agent(
        FunctionModel(_calls('ping', 3)),
        capabilities=[DynamicCapability[None](factory, per_run_step=True)],
        deps_type=type(None),
    )

    @agent.tool
    def ping(ctx: RunContext[None]) -> str:
        requests = registered.requests(ctx)
        requests.seen += 1
        seen_by_tool.append(requests.seen)
        return 'pong'

    await agent.run('hi')

    # No call raised for two live copies: the dropped wrapper's copy of `registered` was retired with it, and the
    # second copy kept its count.
    assert seen_by_tool == [1, 2, 3]


async def test_a_per_step_capability_copied_again_on_the_next_step_carries_run_state_but_not_activation_state() -> None:
    @dataclass
    class Recopied(Tally):
        async def for_run(self, ctx: RunContext[None]) -> Recopied:
            return copy(self)

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            run, activation = self.run_counts(ctx), self.activation_counts(ctx)
            self.log.append(f'{self.id}: deactivate run={run.activations} activation={activation.activations}')

    log: list[str] = []
    inner = Recopied(log=log, id='inner', description='Counts activations.', defer_loading=True)

    def factory(ctx: RunContext[None]) -> AbstractCapability[None]:
        # A new wrapper on every step, so `for_run` copies `inner` again while the previous step's copy is still in
        # the tree: it's retired, and deactivated, only once the new one is in place.
        return WrapperCapability[None](wrapped=inner)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        log.append('model request')
        if not returns:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'inner'})])
        if len(returns) < 3:
            return ModelResponse(parts=[ToolCallPart('ping', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[DynamicCapability[None](factory, per_run_step=True)],
        deps_type=type(None),
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    await agent.run('hi')

    # Each copy's `on_deactivate` reads the activation it releases, and the run's count, which the next copy carries
    # on; each copy's activation starts fresh.
    assert log == snapshot(
        [
            'model request',
            'inner: activate run=1 activation=1',
            'inner: deactivate run=1 activation=1',
            'inner: activate run=2 activation=1',
            'model request',
            'inner: deactivate run=2 activation=1',
            'inner: activate run=3 activation=1',
            'model request',
            'inner: deactivate run=3 activation=1',
            'inner: activate run=4 activation=1',
            'model request',
            'inner: deactivate run=4 activation=1',
            'inner: after_run run=4 activation=0',
        ]
    )


def test_hand_built_context_shares_state_only_with_its_copies() -> None:
    counter = CallCounter()
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    first = ctx.with_capability_state()
    counter.counts(first.attributed_to(counter)).calls += 1
    assert counter.counts(first).calls == 1
    assert counter.counts(ctx.with_capability_state()).calls == 0
    with pytest.raises(UserError, match='already has capability state'):
        first.with_capability_state()
    with pytest.raises(UserError, match=r'`CallCounter.counts` requires capability state.*with_capability_state'):
        counter.counts(ctx)


async def test_reading_state_after_the_run_ended_raises() -> None:
    contexts: list[RunContext[None]] = []

    @dataclass
    class Keeper(CallCounter):
        async def before_run(self, ctx: RunContext[None]) -> None:
            contexts.append(ctx)

    keeper = Keeper()
    await Agent(TestModel(), capabilities=[keeper], deps_type=type(None)).run('hi')

    with pytest.raises(UserError, match=r'`CallCounter.counts` is only available during an agent run, and this run'):
        keeper.counts(contexts[0])


async def test_for_run_outside_a_run_needs_no_state() -> None:
    """`for_run` called directly, as a capability that composes others may, has no run state to share copies through.

    A unit test: inside a run the context always holds the run's state.
    """
    capability = CombinedCapability[None]([StartsFromState(), CallCounter()])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    with pytest.raises(UserError, match=r'`StartsFromState.seed` requires capability state'):
        await capability.for_run(ctx)
    assert await CombinedCapability[None]([CallCounter()]).for_run(ctx) is not None


def test_class_var_in_state_type_name_does_not_make_it_a_class_var() -> None:
    @dataclass
    class ClassVarCounts:
        calls: int = 0

    with pytest.raises(RuntimeError) as exc_info:

        @dataclass
        class Misdeclared(AbstractCapability[None]):
            counts: CapabilityState[ClassVarCounts] = CapabilityState(ClassVarCounts)

    error = exc_info.value.__cause__ or exc_info.value
    assert isinstance(error, UserError)
    assert '`Misdeclared.counts` must be declared as `ClassVar[CapabilityState[...]]`' in str(error)


def test_state_must_be_declared_as_a_class_var() -> None:
    with pytest.raises(RuntimeError) as exc_info:

        @dataclass
        class Misdeclared(AbstractCapability[None]):
            counts: CapabilityState[int] = CapabilityState(int)

    # Python 3.11 wraps an error raised in `__set_name__` in a `RuntimeError`.
    error = exc_info.value.__cause__ or exc_info.value
    assert isinstance(error, UserError)
    assert str(error) == snapshot(
        '`Misdeclared.counts` must be declared as `ClassVar[CapabilityState[...]]`: state lives on the run, and '
        'configuration goes in fields.'
    )


def test_state_is_not_configuration() -> None:
    # Not a field, so not a constructor parameter and not in an agent spec.
    assert CallCounter.counts.scope == 'run'
    assert 'counts' not in {f.name for f in fields(CallCounter)}
    assert 'counts' not in inspect.signature(CallCounter).parameters
    assert (
        repr(Tally.activation_counts)
        == "CapabilityState(Tally.activation_counts, scope='activation', tool_access='refuse')"
    )


@dataclass
class Notebook(AbstractCapability[None]):
    """Tools write in `pages` and `margins`, which each tool call changes on its own copy; a hook reports them."""

    reports: list[tuple[list[str], list[str], int]] = field(default_factory=list[tuple[list[str], list[str], int]])

    @dataclass
    class Lines:
        lines: list[str] = field(default_factory=list[str])

    pages: ClassVar[CapabilityState[Lines]] = CapabilityState(Lines, tool_access='copy')
    margins: ClassVar[CapabilityState[Lines]] = CapabilityState(Lines, tool_access='copy')
    shared: ClassVar[CapabilityState[Lines]] = CapabilityState(Lines)

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        self.reports.append((self.pages(ctx).lines, self.margins(ctx).lines, len(self.shared(ctx).lines)))
        return result


def _in_parallel(*tool_names: str):
    """Calls every tool in one response, then answers."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(name, {}) for name in tool_names])
        return ModelResponse(parts=[TextPart('done')])

    return model_fn


class _AllStarted:
    """Lets each of `parties` tool calls through once all of them have started, so they overlap."""

    def __init__(self, parties: int) -> None:
        self._waiting = parties
        self._released = anyio.Event()

    async def wait(self) -> None:
        self._waiting -= 1
        if not self._waiting:
            self._released.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self._released.wait()


async def test_a_tool_call_changes_copy_state_on_its_own_copy() -> None:
    run_contexts: list[RunContext[None]] = []

    @dataclass
    class Capturing(Notebook):
        async def before_run(self, ctx: RunContext[None]) -> None:
            run_contexts.append(ctx)

    notebook = Capturing()
    seen_by_tool: list[list[str]] = []
    seen_by_run_during_call: list[list[str]] = []
    agent = Agent(FunctionModel(_calls('write', 2)), capabilities=[notebook], deps_type=type(None))

    @agent.tool
    async def write(ctx: RunContext[None]) -> str:
        page = notebook.pages(ctx)
        page.lines.append(f'line {len(page.lines)}')
        seen_by_tool.append(list(notebook.pages(ctx).lines))
        # The run's own value, read outside this call's scope, doesn't change while the call works on its copy.
        seen_by_run_during_call.append(contextvars.Context().run(lambda: list(notebook.pages(run_contexts[0]).lines)))
        return 'written'

    await agent.run('write')

    # Each call started from the value the previous one wrote back, once it returned.
    assert seen_by_tool == [['line 0'], ['line 0', 'line 1']]
    assert seen_by_run_during_call == [[], ['line 0']]
    assert notebook.reports == [(['line 0', 'line 1'], [], 0)]


async def test_code_that_outlives_its_tool_call_cant_use_the_calls_copies() -> None:
    notebook = Notebook()
    left_behind: list[contextvars.Context] = []
    errors: list[str] = []
    agent = Agent(FunctionModel(_calls('write', 2)), capabilities=[notebook], deps_type=type(None))

    @agent.tool
    async def write(ctx: RunContext[None]) -> str:
        if not left_behind:
            # Stands in for a task the call starts without awaiting it, which inherits the call's context.
            left_behind.append(contextvars.copy_context())
            return 'started'
        with pytest.raises(UserError) as exc_info:
            left_behind[0].run(partial(notebook.pages, ctx))
        errors.append(str(exc_info.value))
        return 'written'

    await agent.run('write')

    [error] = errors
    assert error == snapshot(
        "Capability state with `tool_access='copy'` was used by code that outlived the tool call it started in, such as a task the tool started without awaiting it. The call has already written its changes back, so a change made now would be lost: await the task before the tool returns."
    )


async def test_code_that_outlives_its_tool_call_can_still_make_tool_calls() -> None:
    """A task a tool starts without awaiting it can call tools after the tool returned, as before `CapabilityState`.

    The finished call only refuses its copies of `tool_access='copy'` state, so the nested call starts from the
    run's values.
    """
    returned, done = anyio.Event(), anyio.Event()
    results: list[object] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        if len(returns) < 2:
            return ModelResponse(parts=[ToolCallPart(['start', 'finish'][len(returns)], {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), deps_type=type(None))

    async def call_later(ctx: RunContext[None]) -> None:
        await returned.wait()
        assert ctx.tool_manager is not None
        results.append(await ctx.tool_manager.handle_call(ToolCallPart('echo', {})))
        done.set()

    async with anyio.create_task_group() as task_group:

        @agent.tool
        async def start(ctx: RunContext[None]) -> str:
            task_group.start_soon(call_later, ctx)
            return 'started'

        @agent.tool_plain
        async def finish() -> str:
            returned.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await done.wait()
            return 'finished'

        @agent.tool_plain
        def echo() -> str:
            return 'echoed'

        assert (await agent.run('start')).output == 'done'

    assert results == ['echoed']


async def test_parallel_tool_calls_changing_the_same_copy_state_raise() -> None:
    notebook = Notebook()
    agent = Agent(FunctionModel(_in_parallel('first', 'second')), capabilities=[notebook], deps_type=type(None))
    all_started = _AllStarted(2)

    @agent.tool
    async def first(ctx: RunContext[None]) -> str:
        notebook.pages(ctx).lines.append('first')
        await all_started.wait()
        return 'first'

    @agent.tool
    async def second(ctx: RunContext[None]) -> str:
        notebook.pages(ctx).lines.append('second')
        await all_started.wait()
        return 'second'

    with pytest.raises(
        UserError, match=r'^`Notebook\.pages` was changed by a tool call or durable unit, and while it ran'
    ):
        await agent.run('write')


async def test_a_sequential_tool_keeps_the_changes_of_parallel_calls_to_the_same_copy_state() -> None:
    notebook = Notebook()
    agent = Agent(FunctionModel(_in_parallel('write', 'write')), capabilities=[notebook], deps_type=type(None))

    @agent.tool(sequential=True)
    async def write(ctx: RunContext[None]) -> str:
        page = notebook.pages(ctx)
        page.lines.append(f'line {len(page.lines)}')
        await anyio.lowlevel.checkpoint()
        return 'written'

    await agent.run('write')

    assert notebook.reports == [(['line 0', 'line 1'], [], 0)]


async def test_the_same_tool_without_sequential_conflicts_on_parallel_calls() -> None:
    notebook = Notebook()
    agent = Agent(FunctionModel(_in_parallel('write', 'write')), capabilities=[notebook], deps_type=type(None))
    all_started = _AllStarted(2)

    @agent.tool
    async def write(ctx: RunContext[None]) -> str:
        notebook.pages(ctx).lines.append('line')
        await all_started.wait()
        return 'written'

    with pytest.raises(
        UserError, match=r'^`Notebook\.pages` was changed by a tool call or durable unit, and while it ran'
    ):
        await agent.run('write')


async def test_parallel_tool_calls_changing_different_states_or_only_reading_dont_conflict() -> None:
    notebook = Notebook()
    read: list[list[str]] = []
    agent = Agent(
        FunctionModel(_in_parallel('page', 'margin', 'look', 'tally', 'tally')),
        capabilities=[notebook],
        deps_type=type(None),
    )
    all_started = _AllStarted(5)

    @agent.tool
    async def page(ctx: RunContext[None]) -> str:
        notebook.pages(ctx).lines.append('page')
        await all_started.wait()
        return 'page'

    @agent.tool
    async def margin(ctx: RunContext[None]) -> str:
        notebook.margins(ctx).lines.append('margin')
        await all_started.wait()
        return 'margin'

    @agent.tool
    async def look(ctx: RunContext[None]) -> str:
        await all_started.wait()
        read.append(list(notebook.pages(ctx).lines))
        return 'look'

    @agent.tool
    async def tally(ctx: RunContext[None]) -> str:
        # `tool_access='refuse'` state isn't copied: parallel calls change the run's value, as before.
        notebook.shared(ctx).lines.append('tally')
        await all_started.wait()
        return 'tally'

    await agent.run('write')

    # The reading call started before the writing one finished, so it read the value from before.
    assert read == [[]]
    assert notebook.reports == [(['page'], ['margin'], 2)]


@dataclass
class Trail(AbstractCapability[None]):
    """Records what each call's hooks and tool see of its `scope='tool_call'` state."""

    seen: list[tuple[str, list[str]]] = field(default_factory=list[tuple[str, list[str]]])

    steps: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], scope='tool_call', tool_access='copy')

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        return copy(self)

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.steps(ctx).append(f'before {call.tool_name}')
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
        self.seen.append((f'after {call.tool_name}', list(self.steps(ctx))))
        return result


async def test_tool_call_state_is_fresh_for_each_call_and_not_written_back() -> None:
    trail = Trail()
    agent = Agent(FunctionModel(_calls('outer', 2)), capabilities=[trail], deps_type=type(None))

    @agent.tool
    async def outer(ctx: RunContext[None]) -> str:
        # `trail` is the instance the agent was built with, and the hooks ran on the run's copy of it.
        trail.steps(ctx).append('in outer')
        ambient = get_current_run_context()
        assert ambient is not None and trail.steps(ambient) is trail.steps(ctx)
        trail.seen.append(('outer', list(trail.steps(ctx))))
        assert ctx.tool_manager is not None
        return str(await ctx.tool_manager.handle_call(ToolCallPart('inner', {})))

    @agent.tool
    async def inner(ctx: RunContext[None]) -> str:
        trail.seen.append(('inner', list(trail.steps(ctx))))
        return 'done'

    await agent.run('go')
    assert (
        trail.seen
        == [
            ('outer', ['before outer', 'in outer']),
            ('inner', ['before inner']),
            ('after inner', ['before inner']),
            ('after outer', ['before outer']),
        ]
        * 2
    )


async def test_tool_call_state_outside_a_tool_call_raises() -> None:
    @dataclass
    class ReadsTooEarly(Trail):
        async def before_run(self, ctx: RunContext[None]) -> None:
            self.steps(ctx)

    with pytest.raises(UserError, match=r"`Trail.steps` has `scope='tool_call'`, so it's only available during a tool"):
        await Agent(TestModel(), capabilities=[ReadsTooEarly()], deps_type=type(None)).run('go')


def test_tool_call_state_needs_copy_access() -> None:
    with pytest.raises(UserError, match="needs `tool_access='copy'`"):
        CapabilityState(list[str], scope='tool_call')


async def test_parallel_sync_tools_reading_state_first_get_one_value() -> None:
    """Sync tools run on their own threads, so two can read a state for the first time at once: both get one value."""
    creations = itertools.count()
    both_creating = threading.Barrier(2, timeout=READINESS_WAIT_TIMEOUT)
    first_read = threading.Event()

    def new_allowance() -> list[str]:
        creation = next(creations)
        both_creating.wait()
        if creation == 1:
            # The second value is made only after the first read has returned, so without an atomic first read the
            # second would replace the value the first call already holds.
            assert first_read.wait(READINESS_WAIT_TIMEOUT)
        return []

    @dataclass
    class Quota(AbstractCapability[None]):
        reports: list[list[str]] = field(default_factory=list[list[str]])

        allowance: ClassVar[CapabilityState[list[str]]] = CapabilityState(new_allowance)

        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            self.reports.append(sorted(self.allowance(ctx)))
            return result

    quota = Quota()
    agent = Agent(FunctionModel(_in_parallel('first', 'second')), capabilities=[quota], deps_type=type(None))

    def take(ctx: RunContext[None], name: str) -> str:
        quota.allowance(ctx).append(name)
        first_read.set()
        return name

    @agent.tool
    def first(ctx: RunContext[None]) -> str:
        return take(ctx, 'first')

    @agent.tool
    def second(ctx: RunContext[None]) -> str:
        return take(ctx, 'second')

    await agent.run('take')

    assert quota.reports == [['first', 'second']]


def test_copy_state_needs_a_value_pydantic_can_serialize() -> None:
    class Opaque:
        pass

    def annotated() -> list[int]:
        return []

    assert CapabilityState(annotated, tool_access='copy').factory() == []
    message = snapshot(
        "`CapabilityState(..., tool_access='copy')` needs a factory that's a class, or a function with a return annotation Python can resolve, so the value can be serialized."
    )
    with pytest.raises(UserError) as exc_info:
        CapabilityState(lambda: 0, tool_access='copy')
    assert str(exc_info.value) == message
    # Nor can the hints of an object that isn't a function be read, such as a `partial`.
    with pytest.raises(UserError) as exc_info:
        CapabilityState(partial(list[int]), tool_access='copy')
    assert str(exc_info.value) == message
    with pytest.raises(
        UserError, match=r"^`CapabilityState\(\.\.\., tool_access='copy'\)` needs a value Pydantic can serialize"
    ):
        CapabilityState(Opaque, tool_access='copy')
    # `tool_access='refuse'` state is never serialized, so it can hold anything.
    assert CapabilityState(Opaque).tool_access == 'refuse'


async def test_copy_state_of_two_capabilities_of_one_class_needs_distinct_ids() -> None:
    def build(*notebooks: Notebook) -> Agent[None, str]:
        agent = Agent(FunctionModel(_calls('write', 1)), capabilities=list(notebooks), deps_type=type(None))

        @agent.tool
        async def write(ctx: RunContext[None]) -> str:
            for notebook in notebooks:
                notebook.pages(ctx).lines.append(notebook.id or '')
            return 'written'

        return agent

    # Without `id`s, the copies of their states can't be told apart.
    with pytest.raises(UserError) as exc_info:
        await build(Notebook(), Notebook()).run('write')
    assert str(exc_info.value) == snapshot(
        "More than one `Notebook` in this run holds `Notebook.pages` with `tool_access='copy'`, which a tool call or durable unit finds by the capability's `id`: construct each with a distinct `id`, such as `Notebook(id='...')`."
    )

    # The same when a hook read both before the call, so the run holds both values as the call starts.
    @dataclass
    class ReadsFirst(Notebook):
        async def before_run(self, ctx: RunContext[None]) -> None:
            self.pages(ctx)

    with pytest.raises(UserError) as exc_info:
        await build(ReadsFirst(), ReadsFirst()).run('write')
    assert str(exc_info.value) == snapshot(
        "More than one `ReadsFirst` in this run holds `Notebook.pages` with `tool_access='copy'`, which a tool call or durable unit finds by the capability's `id`: construct each with a distinct `id`, such as `ReadsFirst(id='...')`."
    )

    first, second = Notebook(id='first'), Notebook(id='second')
    await build(first, second).run('write')
    assert first.reports == [(['first'], [], 0)]
    assert second.reports == [(['second'], [], 0)]


async def test_copy_state_of_a_per_step_capability_copied_again_on_a_later_step_carries_over() -> None:
    @dataclass
    class CopiedNotebook(Notebook):
        async def for_run(self, ctx: RunContext[None]) -> CopiedNotebook:
            return copy(self)

    notebook = CopiedNotebook(id='notebook', description='Takes notes.', defer_loading=True)
    seen_by_tool: list[list[str]] = []

    def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        # Dropped on the second step and returned again on the third, so `for_run` copies it twice.
        return None if ctx.run_step == 1 else notebook

    agent = Agent(
        FunctionModel(_calls('write', 3)),
        capabilities=[DynamicCapability[None](factory, per_run_step=True)],
        deps_type=type(None),
    )

    @agent.tool
    def write(ctx: RunContext[None]) -> str:
        page = notebook.pages(ctx)
        page.lines.append(str(ctx.run_step))
        seen_by_tool.append(list(page.lines))
        return 'written'

    await agent.run('write')

    # The second copy holds the value the first one left, as `scope='run'` state outlasts a deactivation.
    assert seen_by_tool == [['1'], ['1', '2'], ['1', '2', '3']]


async def test_a_combination_activates_and_deactivates_on_a_context_built_outside_a_run():
    """A hook's unit test can drive a combination's activation hooks on a hand-built context, which holds no state."""
    log: list[str] = []

    @dataclass
    class Logged(AbstractCapability[None]):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            log.append('activate')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            log.append('deactivate')

    combined = CombinedCapability[None]([Logged()])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    await combined.on_activate(ctx)
    await combined.on_deactivate(ctx)

    assert log == ['activate', 'deactivate']
