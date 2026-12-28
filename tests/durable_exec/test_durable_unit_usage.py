"""What a durable unit adds to `ctx.usage` travels in its recorded result, so a replay counts it (#16262).

The engine is the journaling one of `test_durable_unit_side_effects`, opted into recording usage: a run that finds a
unit in the journal returns the recorded payload without running the unit's body.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import dataclasses
import pickle
from dataclasses import dataclass
from decimal import Decimal

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai._usage_view import UsageView, home_of, mark_home, root_usage
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.durable_exec._unit_usage import metering
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits

from .test_durable_unit_side_effects import JournalDurability


class UsageJournalDurability(JournalDurability):
    _records_unit_usage = True


def _delegate_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('delegated')], usage=RequestUsage(input_tokens=100))


delegate = Agent(FunctionModel(_delegate_model), name='usage_delegate')


def _lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    done = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if done or not info.function_tools:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    name = info.function_tools[0].name
    return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=name)], usage=RequestUsage(input_tokens=1))


@dataclass
class Spending(AbstractCapability[None]):
    """A durable operation called twice at once from `before_run`."""

    how: str = 'delegate'
    id: str | None = 'spending'
    overlap: asyncio.Barrier = dataclasses.field(default_factory=lambda: asyncio.Barrier(2))
    """Holds each delegating operation until both have started, and again until both have delegated."""

    async def before_run(self, ctx: RunContext[None]) -> None:
        await asyncio.gather(self.spend(ctx, 1), self.spend(ctx, 2))

    @durable_operation('spend')
    async def spend(self, ctx: RunContext[None], n: int) -> None:
        if self.how in ('delegate', 'isolated'):
            await self.overlap.wait()
            if self.how == 'delegate':
                await delegate.run('go', usage=ctx.usage)
            else:

                async def isolated() -> None:
                    await delegate.run('go', usage=ctx.usage)

                await asyncio.create_task(isolated(), context=contextvars.Context())
            await self.overlap.wait()
        else:
            ctx.usage.requests += 1
            await asyncio.sleep(0)
            ctx.usage.input_tokens += 7
            ctx.usage.cost = (ctx.usage.cost or Decimal(0)) + Decimal('0.5')
            ctx.usage.details = {**ctx.usage.details, 'hand': ctx.usage.details.get('hand', 0) + 1}


async def _twice(
    agent_factory: dict[str, str],
    usage_type: type[RunUsage] = RunUsage,
    engines: tuple[type[JournalDurability], type[JournalDurability]] = (UsageJournalDurability, UsageJournalDurability),
) -> tuple[RunUsage, RunUsage]:
    """Run once, recording the units, and again from the journal."""
    journal: dict[tuple[str, int], object] = {}
    results: list[RunUsage] = []
    for engine in engines:
        capabilities: list[AbstractCapability[None]] = [engine(journal)]
        if how := agent_factory.get('operation'):
            capabilities.append(Spending(how=how))
        agent = Agent(FunctionModel(_lead_model), name='usage_lead', deps_type=type(None), capabilities=capabilities)
        if tool := agent_factory.get('tool'):

            async def spend_tool(ctx: RunContext[None]) -> str:
                await delegate.run('go', usage=ctx.usage)
                return 'spent'

            async def call_spend_tool(ctx: RunContext[None]) -> str:
                assert ctx.tool_manager is not None
                await ctx.tool_manager.handle_call(ToolCallPart('spend_tool', {}, tool_call_id='nested'))
                return 'called'

            if tool == 'nested':
                agent.tool(call_spend_tool)
            agent.tool(spend_tool)
        results.append((await agent.run('go', usage=usage_type())).usage)
    return results[0], results[1]


@pytest.mark.parametrize('how', ['delegate', 'isolated'])
async def test_replay_counts_concurrent_operations(how: str):
    first, replay = await _twice({'operation': how})

    assert (first.requests, first.input_tokens) == (3, 201)
    assert replay == first


async def test_replay_counts_what_an_operation_writes_by_hand():
    first, replay = await _twice({'operation': 'hand'})

    assert (first.requests, first.input_tokens, first.cost, first.details) == (3, 15, Decimal('1.0'), {'hand': 2})
    assert replay == first


async def test_replay_counts_a_tool_delegation():
    first, replay = await _twice({'tool': 'direct'})

    assert (first.requests, first.input_tokens, first.tool_calls) == (3, 102, 1)
    assert replay == first


async def test_replay_counts_a_call_made_through_the_tool_manager():
    first, replay = await _twice({'tool': 'nested'})

    assert (first.requests, first.input_tokens) == (3, 102)
    assert replay == first


@pytest.mark.parametrize(
    'operation, requests, input_tokens', [('delegate', 5, 401), ('hand', 4, 22)], ids=['delegate', 'hand']
)
async def test_results_recorded_without_usage_replay_as_they_did(operation: str, requests: int, input_tokens: int):
    """A `JournalDurability` result carries no `usage_unit`, so it replays from `usage_delta` alone."""
    _, replay = await _twice({'operation': operation}, engines=(JournalDurability, UsageJournalDurability))

    assert (replay.requests, replay.input_tokens) == (requests, input_tokens)


async def test_a_usage_subclass_is_left_to_the_unit():
    class TaggedUsage(RunUsage):
        pass

    first, replay = await _twice({'operation': 'delegate', 'tool': 'direct'}, TaggedUsage)

    assert (first.requests, first.input_tokens) == (5, 302)
    # This pins main's behavior for a subclass, which isn't metered, not the intended result: each operation records the
    # change to the shared object, the other's delegate included, and the tool call records none.
    assert (replay.requests, replay.input_tokens) == (6, 402)


async def test_replayed_tool_usage_is_checked_against_the_limits():
    journal: dict[tuple[str, int], object] = {}
    for _ in range(2):
        agent = Agent(
            FunctionModel(_lead_model),
            name='usage_limited',
            deps_type=type(None),
            capabilities=[UsageJournalDurability(journal)],
        )

        @agent.tool
        async def spend_tool(ctx: RunContext[None]) -> str:
            await delegate.run('go', usage=ctx.usage)
            return 'spent'

        with pytest.raises(UsageLimitExceeded, match='input_tokens_limit'):
            await agent.run('go', usage_limits=UsageLimits(input_tokens_limit=50))


def test_copies_of_a_view_are_detached_from_the_run():
    """Not a VCR test: copying a view sends no request."""
    run = RunUsage(requests=1, input_tokens=10, details={'reasoning': 3})
    view = UsageView(run)

    before = copy.copy(view)
    deep = copy.deepcopy(view)
    pickled = pickle.loads(pickle.dumps(view))

    assert [type(u) for u in (before, deep, pickled)] == [RunUsage] * 3
    assert before == deep == pickled == run == view
    assert repr(view) == repr(run)
    view.incr(RunUsage(details={'reasoning': 5}))
    assert before.details == deep.details == pickled.details == {'reasoning': 3}
    assert (view - before).details == {'reasoning': 5}
    assert run.details == {'reasoning': 8}


def test_arithmetic_on_a_view_leaves_the_run_and_the_ledger_alone():
    """Not a VCR test: arithmetic on usage sends no request."""
    run = RunUsage(details={'reasoning': 3})
    view = UsageView(run)

    total = view + RunUsage(details={'reasoning': 5})
    rest = view - RunUsage(details={'reasoning': 1})

    assert (total.details, rest.details) == ({'reasoning': 8}, {'reasoning': 2})
    assert run.details == {'reasoning': 3}
    assert not view.spent.has_values()


def test_replacing_a_view_gives_a_detached_usage():
    """Not a VCR test: `dataclasses.replace` on a view sends no request."""
    run = RunUsage(requests=1)
    replaced = dataclasses.replace(UsageView(run), requests=4)
    replaced.incr(RunUsage(requests=1))

    assert (run.requests, replaced.requests) == (1, 5)
    assert root_usage(replaced) is replaced


def test_a_token_names_the_root_object():
    """Not a VCR test: the token is not visible through a run."""
    run = RunUsage()
    assert home_of(run) is None

    token = mark_home(UsageView(UsageView(run)))

    assert home_of(run) == mark_home(run) == token
    assert home_of(copy.copy(run)) is None


def test_a_view_records_a_float_written_to_it():
    """Not a VCR test: no `FunctionModel` run writes a float."""
    run = RunUsage(audio_seconds=2)
    view = UsageView(run)

    view.audio_seconds += 1.5

    assert (run.audio_seconds, view.spent.audio_seconds) == (3.5, 1.5)


def test_a_view_records_nothing_for_a_write_that_adds_nothing():
    """Not a VCR test: no `FunctionModel` run rewrites a value unchanged."""
    run = RunUsage(cost=Decimal('0.5'))
    view = UsageView(run)

    view.cost = Decimal('0.5')
    unset = UsageView(RunUsage())
    unset.cost = None

    assert not view.spent.has_values()
    assert not unset.spent.has_values()


def test_metering_leaves_a_tool_manager_on_another_usage_alone():
    """Not a VCR test: no run gives a unit a tool manager that counts somewhere else."""
    other = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool_manager = ToolManager[None](FunctionToolset[None](), ctx=other)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tool_manager=tool_manager)

    with metering(ctx):
        assert ctx.tool_manager is tool_manager
