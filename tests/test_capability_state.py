"""`CapabilityState` gives a capability typed state per run, held by the run rather than the capability instance.

Network-free: these pin which run, activation and instance a value belongs to, which no recorded provider exchange
shows, so they drive `Agent.run` with a `FunctionModel`.
"""

from __future__ import annotations

import inspect
from copy import copy
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, assert_type

import anyio
import anyio.lowlevel
import pytest

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, CombinedCapability, WrapperCapability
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

from ._inline_snapshot import snapshot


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
class CallCounter(AbstractCapability[Any]):
    """Counts the tool calls of each run, and reports the count when the run ends."""

    reports: dict[str, int] = field(default_factory=dict[str, int])

    @dataclass
    class Counts:
        calls: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)

    async def after_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
    ) -> Any:
        counts = self.counts(ctx)
        assert_type(counts, CallCounter.Counts)
        counts.calls += 1
        return result

    async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        assert isinstance(ctx.prompt, str)
        self.reports[ctx.prompt] = self.counts(ctx).calls
        return result


async def test_state_is_typed_and_counts_within_a_run() -> None:
    counter = CallCounter()
    agent = Agent(FunctionModel(_calls('ping', 3)), capabilities=[counter])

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

    agent = Agent(FunctionModel(model_fn), capabilities=[counter])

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
class Tally(AbstractCapability[Any]):
    """Counts its activations in run-scoped and activation-scoped state, logging what each hook reads."""

    log: list[str] = field(default_factory=list[str])
    fail_activate: int = 0

    @dataclass
    class Counts:
        activations: int = 0

    run_counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)
    activation_counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts, scope='activation')

    async def on_activate(self, ctx: RunContext[Any]) -> None:
        run, activation = self.run_counts(ctx), self.activation_counts(ctx)
        run.activations += 1
        activation.activations += 1
        self.log.append(f'{self.id}: activate run={run.activations} activation={activation.activations}')
        if self.fail_activate:
            self.fail_activate -= 1
            raise RuntimeError(f'{self.id} cannot activate')

    async def on_deactivate(self, ctx: RunContext[Any]) -> None:
        self.log.append(f'{self.id}: deactivate activation={self.activation_counts(ctx).activations}')

    async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        run, activation = self.run_counts(ctx), self.activation_counts(ctx)
        self.log.append(f'{self.id}: after_run run={run.activations} activation={activation.activations}')
        return result


def _loads(log: list[str], *names: str):
    """Loads each of `names` in turn, one per response, then answers."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        log.append('model request')
        if len(returns) < len(names):
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': names[len(returns)]})])
        return ModelResponse(parts=[TextPart('done')])

    return model_fn


async def test_activation_state_starts_fresh_when_a_capability_is_loaded_again() -> None:
    """A load that fails deactivates what it activated, and loading again activates it from fresh state.

    Run-scoped state carries on, so a limit kept there can't be reset by unloading and reloading.
    """
    log: list[str] = []
    group = CombinedCapability[Any](
        [Tally(log=log, id='one'), Tally(log=log, id='two', fail_activate=1)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    agent = Agent(FunctionModel(_loads(log, 'group', 'group')), capabilities=[group])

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
    agent = Agent(FunctionModel(_loads(log)), capabilities=[WrapperCapability(wrapped=Tally(log=log, id='inner'))])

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
class Copying(AbstractCapability[Any]):
    """A capability whose `for_run` copy keeps the toolset it was built with, which holds the original instance."""

    @dataclass
    class Requests:
        seen: int = 0
        seeded: bool = False

    requests: ClassVar[CapabilityState[Requests]] = CapabilityState(Requests)

    def __post_init__(self) -> None:
        self.toolset = FunctionToolset[Any](id='copying')
        capability = self

        @self.toolset.tool
        def requests_seen(ctx: RunContext[Any]) -> str:
            requests = capability.requests(ctx)
            return f'seen={requests.seen} seeded={requests.seeded}'

    def get_toolset(self) -> FunctionToolset[Any]:
        return self.toolset

    async def for_run(self, ctx: RunContext[Any]) -> Copying:
        self.requests(ctx).seeded = True
        return copy(self)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.requests(ctx).seen += 1
        return request_context


async def test_a_for_run_copy_and_the_instance_it_was_made_from_share_state() -> None:
    agent = Agent(FunctionModel(_calls('requests_seen', 2)), capabilities=[Copying()])

    result = await agent.run('hi')

    # The tool reads the original instance's state, which is the copy's, including what `for_run` set before copying.
    assert result.output == 'seen=2 seeded=True'


async def test_reading_state_outside_a_run_raises() -> None:
    counter = CallCounter()
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    with pytest.raises(UserError, match=r'`CallCounter.counts` is only available during an agent run: read it'):
        counter.counts(ctx)


async def test_reading_state_after_the_run_ended_raises() -> None:
    contexts: list[RunContext[Any]] = []

    @dataclass
    class Keeper(CallCounter):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            contexts.append(ctx)

    keeper = Keeper()
    await Agent(TestModel(), capabilities=[keeper]).run('hi')

    with pytest.raises(UserError, match=r'`CallCounter.counts` is only available during an agent run, and this run'):
        keeper.counts(contexts[0])


async def test_for_run_outside_a_run_needs_no_state() -> None:
    """`for_run` called directly, as a capability that composes others may, has no run state to share copies through.

    A unit test: inside a run the context always holds the run's state.
    """
    capability = CombinedCapability[Any]([Copying(), CallCounter()])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    with pytest.raises(UserError, match=r'`Copying.requests` is only available during an agent run'):
        await capability.for_run(ctx)
    assert await CombinedCapability[Any]([CallCounter()]).for_run(ctx) is not None


def test_state_must_be_declared_as_a_class_var() -> None:
    with pytest.raises(RuntimeError) as exc_info:

        @dataclass
        class Misdeclared(AbstractCapability[Any]):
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
    assert repr(Tally.activation_counts) == "CapabilityState(Tally.activation_counts, scope='activation')"
