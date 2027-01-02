"""`SpendLimits` and the records `InContextCompaction` requests and doesn't use."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation, localcontext

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    ModelFallback,
    WrapperCapability,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    RetryModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    InContextCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
from pydantic_ai_harness.spend_limits import (
    Budget,
    InMemorySpendStore,
    SpendLimitExceeded,
    SpendLimits,
)
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

pytestmark = pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)

SUMMARY = '<summary>The user asked for the files to be read, and they were.</summary>'
SELF_HOSTED = 'my-selfhosted-llama'
PRICE = Decimal('0.0001')
"""What `price` gives each response it's asked about."""


def _history() -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart('sys'), UserPromptPart('do the task')])]
    for index in range(3):
        messages.append(ModelResponse(parts=[ToolCallPart('read', {}, tool_call_id=f'c{index}')]))
        messages.append(ModelRequest(parts=[ToolReturnPart('read', 'word ' * 200, tool_call_id=f'c{index}')]))
    messages.append(ModelResponse(parts=[TextPart('done')]))
    return messages


def _record_usage() -> RequestUsage:
    return RequestUsage(input_tokens=900, output_tokens=60)


def _answer_usage() -> RequestUsage:
    return RequestUsage(input_tokens=100, output_tokens=5)


def _is_record_request(messages: list[ModelMessage]) -> bool:
    last = messages[-1].parts[-1]
    return isinstance(last, UserPromptPart) and '<compaction>' in str(last.content)


def _model(
    record: str = 'nothing',
    *,
    name: str = 'gpt-4o',
    record_usage: Callable[[], RequestUsage] = _record_usage,
    cost: object = None,
    tool_rounds: int = 0,
    conversation_fails: bool = False,
) -> FunctionModel:
    """Answer a record request with `record`, at the recorded `cost`, and any other with `done`."""
    rounds: list[None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _is_record_request(messages):
            usage = record_usage()
            if cost is not None:
                usage.cost = cost  # pyright: ignore[reportAttributeAccessIssue]
            return ModelResponse(parts=[TextPart(record)], usage=usage, model_name=name)
        if conversation_fails:
            raise ModelAPIError(name, 'down')
        if len(rounds) < tool_rounds:
            rounds.append(None)
            call = ToolCallPart('lookup', {}, tool_call_id=f't{len(rounds)}')
            return ModelResponse(parts=[call], usage=_answer_usage(), model_name=name)
        return ModelResponse(parts=[TextPart('done')], usage=_answer_usage(), model_name=name)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    return FunctionModel(respond, stream_function=stream, model_name=name)


@dataclass
class Price:
    seen: list[ModelResponse] = field(default_factory=list[ModelResponse])

    def __call__(self, response: ModelResponse) -> Decimal:
        self.seen.append(response)
        return PRICE


def _guard(price: Price | None = None, *, tokens: int | None = None) -> SpendLimits[None]:
    return SpendLimits[None](
        on_unpriced='raise',
        budgets=[Budget(name='cap', window='total', tokens=tokens, usd=Decimal('1E+31'))],
        store=InMemorySpendStore(),
        price=price,
    )


async def _spent(guard: SpendLimits[None]) -> tuple[int, int, Decimal]:
    spent = (await guard.status())[0].spent
    assert spent.unpriced_requests == 0
    return spent.requests, spent.tokens, spent.usd


async def _run(agent: Agent[None, str], usage_limits: UsageLimits | None = None) -> None:
    await agent.run('next', message_history=_history(), compact={'reason': 'threshold'}, usage_limits=usage_limits)


async def test_an_unused_record_is_charged_at_the_registry_cost() -> None:
    guard = _guard()
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    result = await agent.run('next', message_history=_history(), compact={'reason': 'threshold'})

    assert (result.usage.requests, result.usage.total_tokens) == (2, 1065)
    assert await _spent(guard) == (2, 1065, Decimal('0.00315'))


@pytest.mark.parametrize(
    'record', ['nothing', f'<summary>{"long " * 2000}</summary>'], ids=['no-summary', 'not-smaller']
)
async def test_price_is_not_called_for_an_unused_record(record: str) -> None:
    price = Price()
    guard = _guard(price)
    agent = Agent(_model(record), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    await _run(agent)

    assert await _spent(guard) == (2, 1065, PRICE + Decimal('0.00285'))
    assert [response.usage.total_tokens for response in price.seen] == [105]


@pytest.mark.parametrize('cost', ['0', '-0', '1E-30', '0.000000000123456789012345678901234567891234', '1E+30'])
async def test_a_complete_recorded_cost_is_charged(cost: str) -> None:
    guard = _guard(Price())
    model = _model(name=SELF_HOSTED, cost=Decimal(cost))

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    requests, tokens, usd = await _spent(guard)
    assert (requests, tokens) == (2, 1065)
    with localcontext(prec=60):
        assert usd == PRICE + Decimal(cost)


def _unmeasured() -> RequestUsage:
    return RequestUsage(input_tokens=900, output_tokens=60, unmeasured_requests=1)


@pytest.mark.parametrize(
    'cost',
    [None, Decimal('-1E-30'), Decimal(-1), Decimal('NaN'), Decimal('Infinity'), Decimal('-Infinity'), 0, 1],
    ids=['none', 'tiny-negative', 'negative', 'nan', 'inf', '-inf', 'int-0', 'int-1'],
)
async def test_a_record_without_a_valid_cost_stays_uncharged(cost: object) -> None:
    guard = _guard(Price())
    model = _model(name=SELF_HOSTED, cost=cost)

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    assert await _spent(guard) == (1, 105, PRICE)


async def test_a_record_with_a_partial_cost_stays_uncharged() -> None:
    guard = _guard(Price())
    model = _model(record_usage=_unmeasured, cost=Decimal('0.002'))

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    assert await _spent(guard) == (1, 105, PRICE)


async def test_a_signaling_nan_cost_fails_the_run_as_it_counts() -> None:
    guard = _guard(Price())
    model = _model(name=SELF_HOSTED, cost=Decimal('sNaN'))

    with pytest.raises(InvalidOperation):
        await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    assert await _spent(guard) == (0, 0, Decimal(0))


@pytest.mark.parametrize(
    ('name', 'expected'),
    [('gpt-4o', (2, 913, Decimal('0.00218'))), (SELF_HOSTED, (1, 105, PRICE))],
)
async def test_a_record_reply_that_reports_no_usage(name: str, expected: tuple[int, int, Decimal]) -> None:
    """`FunctionModel` estimates the usage, which only a registry model has a cost for."""
    guard = _guard(Price())
    model = _model(name=name, record_usage=RequestUsage)

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    assert await _spent(guard) == expected


async def test_an_unused_record_in_a_streamed_run() -> None:
    guard = _guard(Price())
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    async with agent.run_stream('next', message_history=_history(), compact={'reason': 'threshold'}) as result:
        await result.get_output()

    requests, tokens, usd = await _spent(guard)
    assert requests == 2
    assert tokens > 960
    assert usd == PRICE + Decimal('0.00285')


async def test_each_step_charges_its_own_unused_record() -> None:
    guard = _guard(Price())
    agent = Agent(
        _model(tool_rounds=2),
        deps_type=type(None),
        capabilities=[guard, CompactionThreshold(tokens=1), InContextCompaction()],
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    await agent.run('next', message_history=_history())

    assert await _spent(guard) == (6, 3 * 1065, 3 * (PRICE + Decimal('0.00285')))


async def test_concurrent_runs_each_charge_their_record() -> None:
    guard = _guard(Price())
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    await asyncio.gather(*[_run(agent) for _ in range(8)])

    assert await _spent(guard) == (16, 8 * 1065, 8 * (PRICE + Decimal('0.00285')))


async def test_a_record_over_a_usage_limit_is_charged() -> None:
    guard = _guard()
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    with pytest.raises(UsageLimitExceeded):
        await _run(agent, usage_limits=UsageLimits(total_tokens_limit=1000))

    assert await _spent(guard) == (2, 1065, Decimal('0.00315'))


async def test_a_token_budget_sees_the_record() -> None:
    guard = _guard(tokens=1000)
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    await _run(agent)
    with pytest.raises(SpendLimitExceeded, match='used 1065 of 1000 tokens'):
        await _run(agent)


async def test_a_fallback_conversation_model_charges_the_answering_record() -> None:
    def down(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelAPIError('primary', 'down')

    guard = _guard(Price())
    model = FallbackModel(FunctionModel(down, model_name='gpt-4o'), _model(name='gpt-4o-mini'))

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    assert await _spent(guard) == (2, 1065, PRICE + Decimal('0.000171'))


async def test_a_rejected_attempt_of_the_record_stays_uncharged() -> None:
    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'gpt-4o'

    guard = _guard(Price())
    model = FallbackModel(_model(), _model(name='gpt-4o-mini'), fallback_on=reject_primary)

    await _run(Agent(model, deps_type=type(None), capabilities=[guard, InContextCompaction()]))

    # The conversation's answer and its rejected attempt, then the record's answer.
    assert await _spent(guard) == (3, 1170, 2 * PRICE + Decimal('0.000171'))


@pytest.mark.parametrize('fallback_name', ['gpt-4o-mini', 'gpt-4o'])
async def test_each_model_fallback_attempt_charges_its_record(fallback_name: str) -> None:
    guard = _guard(Price())
    agent = Agent(
        _model(conversation_fails=True),
        deps_type=type(None),
        capabilities=[guard, InContextCompaction(), ModelFallback(_model(name=fallback_name))],
    )

    await _run(agent)

    requests, tokens, _ = await _spent(guard)
    assert (requests, tokens) == (3, 2025)


async def test_a_conversation_price_error_still_charges_the_record() -> None:
    def broken(response: ModelResponse) -> Decimal:
        raise KeyError(response.model_name)

    guard = SpendLimits[None](budgets=[Budget(name='cap', window='total')], store=InMemorySpendStore(), price=broken)
    agent = Agent(_model(), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    with pytest.raises(UserError, match=r'SpendLimits\.price'):
        await _run(agent)

    spent = (await guard.status())[0].spent
    assert (spent.requests, spent.tokens, spent.usd, spent.unpriced_requests) == (2, 1065, Decimal('0.00285'), 1)


@dataclass
class RejectFirstResponse(AbstractCapability[None]):
    rejected: bool = False

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if not self.rejected:
            self.rejected = True
            raise RetryModelRequest()
        return response


async def test_a_retried_request_charges_each_record() -> None:
    guard = _guard(Price())
    agent = Agent(
        _model(cost=Decimal('0.002')),
        deps_type=type(None),
        capabilities=[guard, RejectFirstResponse(), InContextCompaction()],
    )

    await _run(agent)

    assert await _spent(guard) == (4, 2130, 2 * PRICE + Decimal('0.004'))


async def test_a_record_ahead_of_a_used_summary_is_charged() -> None:
    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Short.')], usage=RequestUsage(input_tokens=50, output_tokens=5))

    guard = _guard(Price())
    agent = Agent(
        _model(cost=Decimal('0.002')),
        deps_type=type(None),
        capabilities=[
            guard,
            InContextCompaction(),
            SummarizingCompaction[None](FunctionModel(summarize), keep_messages=1),
        ],
    )

    await agent.compact_history(_history(), reason='threshold')

    assert await _spent(guard) == (2, 960 + 55, PRICE + Decimal('0.002'))


async def test_a_step_that_bills_no_response_stays_uncharged() -> None:
    guard = _guard(Price())
    agent = Agent(_model(conversation_fails=True), deps_type=type(None), capabilities=[guard, InContextCompaction()])

    with pytest.raises(ModelAPIError):
        await _run(agent)

    assert await _spent(guard) == (0, 0, Decimal(0))


# A tier that a later tier discards.


class Raises(AbstractCapability[None]):
    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        raise ModelAPIError('tier', 'down')


@dataclass
class Sums(WrapperCapability[None]):
    """Report the record's usage plus another call's, as a new object or in place."""

    in_place: bool = False

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        result = await self.wrapped.compact_history(ctx, request)
        assert result is not None
        if self.in_place:
            result.usage.incr(RequestUsage(input_tokens=1))
            return result
        usage = RequestUsage()
        usage.incr(result.usage)
        usage.incr(RequestUsage(input_tokens=1))
        return replace(result, usage=usage)


class Rewraps(WrapperCapability[None]):
    """Return new messages with the record's own usage."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        result = await self.wrapped.compact_history(ctx, request)
        assert result is not None
        return replace(result, messages=list(result.messages))


def _discarded(*tiers: AbstractCapability[None]) -> FallbackCompaction[None]:
    """Run `tiers` and then one that raises, falling back to a window that makes no model call."""
    return FallbackCompaction(
        fallback_chain=[
            TieredCompaction(tiers=[*tiers, Raises()], target_tokens=1),
            SlidingWindowCompaction(keep_messages=3),
        ]
    )


async def _run_tiers(
    chain: AbstractCapability[None], guard: SpendLimits[None], *, cost: Decimal | None = Decimal('0.002')
) -> None:
    agent = Agent(
        _model(SUMMARY, cost=cost),
        deps_type=type(None),
        capabilities=[guard, CompactionThreshold(tokens=1), chain],
    )
    await agent.run('next', message_history=_history())


@pytest.mark.parametrize(
    'tier',
    [
        InContextCompaction[None](),
        WrapperCapability[None](wrapped=InContextCompaction()),
        CombinedCapability[None]([InContextCompaction()]),
        FallbackCompaction[None](fallback_chain=[InContextCompaction()]),
        TieredCompaction[None](tiers=[InContextCompaction(), Raises()], target_tokens=1),
        Rewraps(wrapped=InContextCompaction()),
    ],
    ids=['direct', 'wrapper', 'combined', 'fallback', 'inner-tiered', 'new-messages'],
)
async def test_a_discarded_record_is_charged_once(tier: AbstractCapability[None]) -> None:
    guard = _guard(Price())

    await _run_tiers(_discarded(tier), guard)

    # `TieredCompaction` bills the discarded tiers as one response, which `price` is asked about.
    assert await _spent(guard) == (3, 1065, 2 * PRICE + Decimal('0.002'))


async def test_each_discarded_record_is_charged() -> None:
    guard = _guard(Price())

    await _run_tiers(_discarded(InContextCompaction(), InContextCompaction(id='second')), guard)

    assert await _spent(guard) == (4, 2025, 2 * PRICE + Decimal('0.004'))


@pytest.mark.parametrize(
    'tier',
    [
        Sums(wrapped=InContextCompaction()),
        Sums(wrapped=InContextCompaction(), in_place=True),
        TieredCompaction[None](tiers=[InContextCompaction()], target_tokens=1),
    ],
    ids=['summed', 'summed-in-place', 'nested-tiered-that-returns'],
)
async def test_a_discarded_summed_usage_stays_uncharged(tier: AbstractCapability[None]) -> None:
    guard = _guard(Price())

    await _run_tiers(_discarded(tier), guard)

    assert await _spent(guard) == (2, 105, 2 * PRICE)


async def test_a_discarded_record_with_no_recorded_cost_stays_uncharged() -> None:
    guard = _guard(Price())

    await _run_tiers(_discarded(InContextCompaction()), guard, cost=None)

    assert await _spent(guard) == (2, 105, 2 * PRICE)


async def test_a_record_a_tier_uses_is_charged_once() -> None:
    guard = _guard(Price())

    await _run_tiers(TieredCompaction(tiers=[InContextCompaction()], target_tokens=1), guard)

    # The compaction's own billed response and the answer, both priced by `price`.
    assert await _spent(guard) == (2, 1065, 2 * PRICE)


@pytest.mark.parametrize(
    ('input_tokens', 'output_tokens'),
    [(900, None), (900, '60'), (900, 60.5), (float('nan'), 60), (-5000, 60), (900, -1)],
    ids=['none', 'str', 'float', 'nan', 'negative-input', 'negative-output'],
)
@pytest.mark.parametrize('discarded', [False, True], ids=['standalone', 'discarded-tier'])
async def test_a_record_with_malformed_token_counts_stays_uncharged(
    input_tokens: object, output_tokens: object, discarded: bool
) -> None:
    def usage() -> RequestUsage:
        malformed = RequestUsage(cost=Decimal('0.002'))
        malformed.input_tokens = input_tokens  # pyright: ignore[reportAttributeAccessIssue]
        malformed.output_tokens = output_tokens  # pyright: ignore[reportAttributeAccessIssue]
        return malformed

    guard = _guard(Price())
    compaction = _discarded(InContextCompaction()) if discarded else InContextCompaction[None]()
    agent = Agent(
        _model(SUMMARY if discarded else 'nothing', record_usage=usage),
        deps_type=type(None),
        capabilities=[guard, CompactionThreshold(tokens=1), compaction],
    )

    await agent.run('next', message_history=_history())

    requests = 2 if discarded else 1
    assert await _spent(guard) == (requests, 105, requests * PRICE)


@dataclass
class Remembers(WrapperCapability[None]):
    """Keep the wrapped capability's last result."""

    results: list[CompactionResult | None] = field(default_factory=list[CompactionResult | None])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.results.append(await self.wrapped.compact_history(ctx, request))
        return self.results[-1]


@dataclass
class Restores(WrapperCapability[None]):
    """Fall back to the result `remembered` kept, when the wrapped capability raises."""

    remembered: Remembers

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        try:
            return await self.wrapped.compact_history(ctx, request)
        except ModelAPIError:
            return self.remembered.results[-1]


@pytest.mark.parametrize('nested', [False, True], ids=['returned', 'returned-as-a-tier'])
async def test_a_discarded_record_that_is_returned_after_all_is_charged_once(nested: bool) -> None:
    remembered = Remembers(wrapped=InContextCompaction())
    chain: AbstractCapability[None] = Restores(
        wrapped=TieredCompaction(tiers=[remembered, Raises()], target_tokens=1), remembered=remembered
    )
    if nested:
        chain = TieredCompaction(tiers=[chain], target_tokens=1)
    guard = _guard(Price())

    await _run_tiers(chain, guard)

    assert await _spent(guard) == (2, 1065, 2 * PRICE)


@dataclass
class Skips(WrapperCapability[None]):
    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        try:
            return await self.wrapped.compact_history(ctx, request)
        except ModelAPIError:
            return None


@pytest.mark.parametrize('discarded_first', [False, True], ids=['used-first', 'discarded-first'])
async def test_a_cached_record_response_used_once_and_discarded_once_is_charged_for_both(discarded_first: bool) -> None:
    record = ModelResponse(
        parts=[TextPart(SUMMARY)],
        usage=RequestUsage(input_tokens=900, output_tokens=60, cost=Decimal('0.002')),
        model_name='gpt-4o',
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _is_record_request(messages):
            return record
        return ModelResponse(parts=[TextPart('done')], usage=_answer_usage(), model_name='gpt-4o')

    guard = _guard(Price())
    inner = TieredCompaction[None](tiers=[InContextCompaction(id='second'), Raises()], target_tokens=1)
    tiers: list[AbstractCapability[None]] = [InContextCompaction(), Skips(wrapped=inner)]
    if discarded_first:
        tiers.reverse()
    agent = Agent(
        FunctionModel(respond, model_name='gpt-4o'),
        deps_type=type(None),
        capabilities=[guard, TieredCompaction(tiers=tiers, target_tokens=1)],
    )

    await agent.run('next', message_history=_history(), compact={'reason': 'manual'})

    assert await _spent(guard) == (3, 2025, 2 * PRICE + Decimal('0.002'))


@dataclass
class Rebuilds(WrapperCapability[None]):
    """Compacts with a request it builds itself, not the one core built or a copy of it."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        rebuilt = CompactionRequest(
            reason=request.reason, messages=request.messages, conversation_request=request.conversation_request
        )
        return await self.wrapped.compact_history(ctx, rebuilt)


@pytest.mark.parametrize(
    ('record', 'expected'),
    [('nothing', (2, 1065, PRICE + Decimal('0.002'))), (SUMMARY, (2, 1065, 2 * PRICE))],
    ids=['unused', 'used'],
)
async def test_a_wrapper_that_builds_its_own_request(record: str, expected: tuple[int, int, Decimal]) -> None:
    guard = _guard(Price())
    agent = Agent(
        _model(record, cost=Decimal('0.002')),
        deps_type=type(None),
        capabilities=[guard, Rebuilds(wrapped=InContextCompaction())],
    )

    await _run(agent)

    assert await _spent(guard) == expected


@pytest.mark.parametrize('tiered', [False, True], ids=['unused', 'discarded'])
async def test_a_handler_called_outside_a_compaction_still_counts_the_record(tiered: bool) -> None:
    """Not a VCR test: it calls a handler directly, outside core's compaction step, where no charge is collected."""
    model = _model(SUMMARY if tiered else 'nothing')
    handler: AbstractCapability[None] = InContextCompaction()
    if tiered:
        handler = TieredCompaction(tiers=[handler, Raises()], target_tokens=1)
    ctx = RunContext[None](deps=None, model=model, usage=RunUsage())
    request = CompactionRequest(
        reason='manual' if tiered else 'threshold',
        messages=[*_history(), ModelRequest(parts=[UserPromptPart('next')])],
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    if tiered:
        with pytest.raises(ModelAPIError):
            await handler.compact_history(ctx, request)
    else:
        assert await handler.compact_history(ctx, request) is None

    assert ctx.usage.total_tokens == 960


def test_spend_limits_declares_its_replay_patch_for_the_run_to_ask_as_it_starts() -> None:
    """Not a VCR test: it pins a declared durable trait, which no model request exercises."""
    assert SpendLimits[None]().durable_traits().replay_patches == (
        'pydantic_ai_harness.spend_limits.unused_compaction',
    )


def test_an_execution_recorded_before_the_patch_leaves_the_record_uncharged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('aws_durable_execution_sdk_python')
    from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable
    from tests.harness.aws_lambda.conftest import FakeDurableContext

    async def before_the_patch(self: AWSLambdaDurability[None], patch_id: str) -> bool:
        return False

    monkeypatch.setattr(AWSLambdaDurability, '_patched', before_the_patch)
    guard = _guard(Price())
    agent = Agent(
        _model(),
        name='unused',
        deps_type=type(None),
        capabilities=[guard, InContextCompaction(), AWSLambdaDurability()],
    )

    run_durable(lambda: _run(agent), context=FakeDurableContext())

    assert asyncio.run(_spent(guard)) == (1, 105, PRICE)
