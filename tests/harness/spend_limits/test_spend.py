"""Tests for the `spend` capability."""

from __future__ import annotations

import importlib
import json
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any, cast

import pytest
from inline_snapshot import snapshot
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NoOpTracer, Tracer

from pydantic_ai import Agent, UsageLimitUnavailableWarning, capture_run_messages
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CompactionRequest,
    CompactionResult,
    Hooks,
    ModelFallback,
    WrapModelRequestHandler,
)
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    DurabilityEngineSpec,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelHTTPError,
    ModelRetry,
    RetryModelRequest,
    SkipModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import CompletedStreamedResponse, ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness import HarnessDeprecationWarning, spend_limits
from pydantic_ai_harness.spend_limits import (
    Budget,
    InMemorySpendStore,
    RedisSpendStore,
    SpendEntry,
    SpendLimitExceeded,
    SpendLimits,
    SpendRecordedEvent,
    SpendSnapshot,
    Spent,
    UnpricedModelError,
    UnpricedModelWarning,
)
from pydantic_ai_harness.spend_limits._exceptions import SpendCompositionWarning
from pydantic_graph import End
from tests.capability_models import BilledThenFailsModel
from tests.continuation_utils import ScriptedContinuationModel, StreamSegment

pytestmark = [
    pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning'),
]


_EPOCH = datetime(2026, 7, 26, 12, 0, tzinfo=UTC)


class Clock:
    """A clock the tests move by hand, so windows and expiry are deterministic."""

    def __init__(self, now: datetime = _EPOCH) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


def _run_ctx(
    *,
    run_id: str | None = 'run-1',
    run_step: int = 0,
    conversation_id: str | None = 'conv-1',
    deps: Any = None,
    trace_include_content: bool = False,
    tracer: Tracer | None = None,
    root_capability: AbstractCapability[None] | None = None,
) -> RunContext[Any]:
    ctx = RunContext(
        deps=deps,
        model=TestModel(),
        usage=RunUsage(),
        run_id=run_id,
        conversation_id=conversation_id,
        trace_include_content=trace_include_content,
        tracer=tracer if tracer is not None else NoOpTracer(),
        root_capability=root_capability,
        _event_stream_buffer=[],
    )
    ctx.run_step = run_step
    return ctx


def _guard_ctx(guard: SpendLimits[Any], ctx: RunContext[Any] | None = None) -> RunContext[Any]:
    """A run context `guard` can emit its capability events from, as its hooks see during a run."""
    run_ctx = ctx if ctx is not None else _run_ctx()
    run_ctx._event_stream_buffer = []  # pyright: ignore[reportPrivateUsage]
    run_ctx._capability = guard  # pyright: ignore[reportPrivateUsage]
    run_ctx.capabilities = {'spend_limits': guard}
    return run_ctx


def _request_context() -> ModelRequestContext:
    return ModelRequestContext(
        model=TestModel(),
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )


class _UsageRequestContext:
    """Stands in for the provider-response record core keeps on a `ModelRequestContext`."""

    _usage_responses: tuple[ModelResponse, ...] = ()
    _usage_attempts: tuple[ModelRequestAttempt, ...] = ()
    _rejected_usage_responses: tuple[ModelResponse, ...] = ()


def _response(
    *,
    input_tokens: int = 1000,
    output_tokens: int = 100,
    model_name: str | None = 'gpt-4.1',
    provider_name: str | None = 'openai',
    provider_response_id: str | None = None,
) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content='ok')],
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        model_name=model_name,
        provider_name=provider_name,
        provider_response_id=provider_response_id,
    )


async def _record(
    guard: SpendLimits[Any],
    *,
    ctx: RunContext[Any] | None = None,
    response: ModelResponse | None = None,
    **kwargs: Any,
) -> ModelResponse:
    """Drive one accrual by standing in for the provider call the capability wraps."""
    recorded = response if response is not None else _response(**kwargs)
    request_context: Any = _UsageRequestContext()

    async def handler(request_context: ModelRequestContext) -> ModelResponse:
        usage_responses: tuple[ModelResponse, ...] = getattr(request_context, '_usage_responses')
        setattr(request_context, '_usage_responses', (*usage_responses, recorded))
        return recorded

    return await guard.wrap_model_request(
        _guard_ctx(guard, ctx),
        request_context=request_context,
        handler=handler,
    )


def _spec_budgets(*entries: Any) -> list[Any]:
    """Budget entries as a spec really delivers them: parsed YAML, unvalidated.

    `BudgetSpec` types the schema `from_spec` publishes to an editor; nothing enforces
    it at the boundary, which is the whole of what these tests cover.
    """
    return list(entries)


async def _gate(guard: SpendLimits[Any], *, ctx: RunContext[Any] | None = None) -> None:
    await guard.before_model_request(_guard_ctx(guard, ctx), _request_context())


def _recording_tracer() -> tuple[Tracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer('test'), exporter


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, f'expected one span, got {[s.name for s in spans]}'
    return spans[0]


def _scripted_usage() -> FunctionModel:
    """A model whose every response carries the same usage, for counting."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='ok')], usage=RequestUsage(input_tokens=1000, output_tokens=100))

    return FunctionModel(respond)


def _agent(
    guard: SpendLimits[None],
    *,
    usage: RequestUsage | None = None,
    model_name: str | None = None,
    provider_name: str | None = None,
    spend_events: list[SpendRecordedEvent] | None = None,
) -> Agent[None, str]:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content='ok')],
            usage=usage if usage is not None else RequestUsage(input_tokens=1000, output_tokens=100),
            provider_name=provider_name,
        )

    function_model: FunctionModel = FunctionModel(respond, model_name=model_name)
    capabilities: list[AbstractCapability[None]] = [guard]
    if spend_events is not None:
        hooks = Hooks[None]()

        @hooks.on.event(SpendRecordedEvent)
        async def record_spend(ctx: RunContext[None], event: SpendRecordedEvent) -> None:
            spend_events.append(event)

        class EventFunctionModel(FunctionModel):
            @asynccontextmanager
            async def request_stream(
                self,
                messages: list[ModelMessage],
                model_settings: ModelSettings | None,
                model_request_parameters: ModelRequestParameters,
                run_context: RunContext[Any] | None = None,
            ) -> AsyncGenerator[StreamedResponse, None]:
                response = await self.request(messages, model_settings, model_request_parameters)
                yield CompletedStreamedResponse(
                    response,
                    model_request_parameters=model_request_parameters,
                    replay_events=True,
                )

        function_model = EventFunctionModel(respond, model_name=model_name)
        capabilities.append(hooks)

    return Agent(function_model, deps_type=type(None), capabilities=capabilities)


def _no_price(response: ModelResponse) -> Decimal | None:
    """A price override that declines, so the registry is consulted instead."""
    return None


async def _call_get_spend(guard: SpendLimits[None]) -> str:
    """Drive `get_spend` the way the model would, and return what it reported."""
    calls = iter(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_spend', args={}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=1000, output_tokens=100),
            ),
            ModelResponse(parts=[TextPart(content='done')]),
        ]
    )
    agent = Agent(FunctionModel(lambda messages, info: next(calls)), deps_type=type(None), capabilities=[guard])
    result = await agent.run('hi')
    returns = [p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert len(returns) == 1
    return str(returns[0].content)


class TestBudgetConfiguration:
    """`Budget` rejects configurations whose store key would be ambiguous."""

    def test_name_must_not_be_empty(self):
        with pytest.raises(UserError, match='must be non-empty'):
            Budget(name='')

    def test_name_must_not_contain_the_separator(self):
        with pytest.raises(UserError, match='must not contain'):
            Budget(name='a|b')

    @pytest.mark.parametrize('warn_at', [0.0, 1.5, -0.2])
    def test_warn_at_must_be_a_fraction(self, warn_at: float):
        with pytest.raises(UserError, match='fraction'):
            Budget(usd=Decimal('1'), warn_at=warn_at)

    def test_warn_at_without_a_ceiling_is_refused(self):
        """A fraction of nothing can never fire, so it is a mistake, not a setting."""
        with pytest.raises(UserError, match='could never fire'):
            Budget(window='total', warn_at=0.8)

    @pytest.mark.parametrize('amount', ['NaN', 'Infinity', '-Infinity'])
    def test_a_non_finite_usd_ceiling_is_refused(self, amount: str):
        """`NaN <= 0` raises `InvalidOperation`, and an infinity reads as a ceiling nothing reaches."""
        with pytest.raises(UserError, match='must be a finite amount'):
            Budget(usd=Decimal(amount))

    def test_retain_defaults_to_the_window_horizon(self):
        assert Budget(window='conversation').ttl == timedelta(days=30)

    def test_retain_forever_never_expires(self):
        """A conversation resumed past the default horizon would otherwise start again from zero."""
        assert Budget(window='conversation', retain='forever').ttl is None

    def test_retain_may_name_its_own_horizon(self):
        assert Budget(window='run', retain=timedelta(hours=2)).ttl == timedelta(hours=2)

    def test_a_misspelt_retain_policy_is_refused(self):
        """The annotation is a `Literal`, which nothing enforces at run time."""
        with pytest.raises(UserError, match='must be a timedelta or one of'):
            Budget(retain='forevr')  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize('retain', [timedelta(0), timedelta(seconds=-1)])
    def test_a_non_positive_retain_is_refused(self, retain: timedelta):
        with pytest.raises(UserError, match='must be a positive duration'):
            Budget(retain=retain)

    @pytest.mark.parametrize(
        ('kwargs', 'match'),
        [
            ({'usd': Decimal('-5')}, 'usd must be positive'),
            ({'tokens': -100}, 'tokens must be positive'),
            ({'usd': Decimal('0')}, 'usd must be positive'),
            ({'tokens': 0}, 'tokens must be positive'),
        ],
    )
    def test_a_non_positive_ceiling_is_refused(self, kwargs: Any, match: str):
        """Zero has the negative case's property, and in a spec it far more likely means "no limit"."""
        with pytest.raises(UserError, match=match):
            Budget(**kwargs)

    def test_a_budget_without_limits_only_counts(self):
        assert Budget().enforces is False
        assert Budget(usd=Decimal('1')).enforces is True
        assert Budget(tokens=1).enforces is True

    def test_only_a_lifetime_window_is_kept_forever(self):
        assert Budget(window='total').ttl is None
        assert Budget(window='day').ttl == timedelta(hours=48)

    def test_a_conversation_counter_expires_on_a_long_horizon(self):
        """Its bucket never rolls over, so it needs a horizon; unbounded would grow the store forever."""
        assert Budget(window='conversation').ttl == timedelta(days=30)


class TestWindows:
    """A window rolls over by producing a different key, not by resetting a counter."""

    async def test_day_rolls_over_to_a_fresh_counter(self):
        clock = Clock()
        guard = SpendLimits(budgets=[Budget(window='day')], clock=clock, price=lambda r: Decimal('1'))

        await _record(guard)
        assert (await guard.status())[0].spent.usd == Decimal('1')

        clock.advance(timedelta(days=1))
        assert (await guard.status())[0].spent.usd == Decimal('0')

    async def test_month_bucket_is_year_and_month(self):
        clock = Clock()
        guard = SpendLimits(budgets=[Budget(window='month')], clock=clock)
        await _record(guard)

        assert (await guard.status())[0].key.endswith('|2026-07')

    async def test_total_never_rolls_over(self):
        clock = Clock()
        guard = SpendLimits(budgets=[Budget(window='total')], clock=clock, price=lambda r: Decimal('1'))
        await _record(guard)
        clock.advance(timedelta(days=400))

        assert (await guard.status())[0].spent.usd == Decimal('1')

    async def test_run_window_keys_on_the_run_id(self):
        guard = SpendLimits(budgets=[Budget(window='run')], price=lambda r: Decimal('1'))
        await _record(guard, ctx=_run_ctx(run_id='a'))
        await _record(guard, ctx=_run_ctx(run_id='b'))

        statuses = await guard.status(_run_ctx(run_id='a'))
        assert statuses[0].spent.usd == Decimal('1')

    async def test_conversation_window_keys_on_the_conversation_id(self):
        guard = SpendLimits(budgets=[Budget(window='conversation')], price=lambda r: Decimal('1'))
        await _record(guard, ctx=_run_ctx(run_id='r1', conversation_id='c1'))
        await _record(guard, ctx=_run_ctx(run_id='r2', conversation_id='c1'))

        assert (await guard.status(_run_ctx(conversation_id='c1')))[0].spent.requests == 2

    @pytest.mark.parametrize(
        ('window', 'ctx_kwargs'),
        [('run', {'run_id': None}), ('conversation', {'conversation_id': None})],
    )
    async def test_a_missing_identity_is_refused_rather_than_shared(self, window: Any, ctx_kwargs: Any):
        guard = SpendLimits(budgets=[Budget(window=window)])

        with pytest.raises(UserError, match='reports none'):
            await _record(guard, ctx=_run_ctx(**ctx_kwargs))


class TestKeyCollisions:
    """Two budgets share a counter only when they mean to."""

    async def test_budgets_sharing_a_window_share_one_counter(self):
        """A USD and a token ceiling on the same window are two limits on one counter."""
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('10'), window='day'), Budget(tokens=99_999, window='day')],
            price=lambda r: Decimal('1'),
        )
        await _record(guard)

        usd_budget, token_budget = await guard.status()
        assert usd_budget.key == token_budget.key
        assert usd_budget.spent.usd == Decimal('1')
        assert usd_budget.spent.requests == 1

    async def test_a_shared_counter_is_read_once_per_request(self):
        """Two ceilings on one window are one round trip, which matters against a network store."""
        reads: list[Sequence[str]] = []

        class Counting(InMemorySpendStore):
            async def get_many(self, keys: Sequence[str]) -> Mapping[str, Spent]:
                reads.append(list(keys))
                return await super().get_many(keys)

        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('10'), window='day'), Budget(tokens=99_999, window='day')],
            store=Counting(),
        )
        await _gate(guard)

        assert [len(keys) for keys in reads] == [1]

    async def test_a_run_id_cannot_impersonate_another_window(self):
        """Bucket values are not drawn from disjoint sets, so the window is part of the key."""
        guard = SpendLimits(budgets=[Budget(window='run'), Budget(window='total')])
        ctx = _run_ctx(run_id='total')

        run_budget, total_budget = await guard.status(ctx)
        assert run_budget.key != total_budget.key

    async def test_a_run_and_a_conversation_with_one_id_stay_apart(self):
        guard = SpendLimits(budgets=[Budget(window='run'), Budget(window='conversation')])
        ctx = _run_ctx(run_id='same', conversation_id='same')

        run_budget, conversation_budget = await guard.status(ctx)
        assert run_budget.key != conversation_budget.key


class TestScope:
    """`scope` partitions one counter; it does not select a store."""

    async def test_a_scope_that_returns_a_non_string_is_refused(self):
        """A tenant id is often an int or a UUID, and the annotation alone does not stop one."""
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('1'), scope=lambda ctx: ctx.deps)],  # pyright: ignore[reportArgumentType]
            price=lambda r: Decimal('0.4'),
        )

        with pytest.raises(UserError, match='must return a string; got int'):
            await _record(guard, ctx=_run_ctx(deps=7))

    async def test_tenants_count_separately(self):
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('1'), scope=lambda ctx: str(ctx.deps))],
            price=lambda r: Decimal('0.4'),
        )
        await _record(guard, ctx=_run_ctx(run_id='r1', deps='alice'))
        await _record(guard, ctx=_run_ctx(run_id='r2', deps='alice'))
        await _record(guard, ctx=_run_ctx(run_id='r3', deps='bob'))

        assert (await guard.status(scope='alice'))[0].spent.usd == Decimal('0.8')
        assert (await guard.status(scope='bob'))[0].spent.usd == Decimal('0.4')

    async def test_an_unscoped_budget_ignores_the_requested_scope(self):
        guard = SpendLimits(budgets=[Budget(window='day')], price=lambda r: Decimal('1'))
        await _record(guard)

        assert (await guard.status(scope='anything'))[0].spent.usd == Decimal('1')

    @pytest.mark.parametrize('resolved', ['', 'a|b', '*'])
    async def test_a_scope_key_that_would_collide_is_refused(self, resolved: str):
        """`'*'` included: it is how an unscoped budget is keyed, so it would share that counter."""
        guard = SpendLimits(budgets=[Budget(scope=lambda ctx: resolved)])

        with pytest.raises(UserError, match='must be non-empty and must not be'):
            await _record(guard)

    async def test_a_run_context_and_an_explicit_scope_together_are_refused(self):
        """Resolving one over the other silently reports one tenant's money under another's name."""
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('5'), scope=lambda ctx: str(ctx.deps), name='tenant')],
            price=lambda r: Decimal('1'),
        )
        await _record(guard, ctx=_run_ctx(deps='tenant-a'))
        ctx = _run_ctx(deps='tenant-a')

        with pytest.raises(UserError, match='not both'):
            await guard.status(ctx, scope='tenant-b')
        with pytest.raises(UserError, match='not both'):
            await guard.exhausted(ctx, scope='tenant-b')

        assert '|tenant-a|' in (await guard.status(ctx))[0].key
        assert (await guard.status(ctx))[0].spent.usd == Decimal('1')
        assert (await guard.status(scope='tenant-b'))[0].spent.usd == Decimal('0')


@dataclass
class _Account:
    id: str
    allowance_usd: Decimal | None = None
    allowance_tokens: int | None = None


def _account_budget(*, warn_at: float | None = None) -> Budget[_Account]:
    return Budget[_Account](
        usd=lambda ctx: ctx.deps.allowance_usd,
        scope=lambda ctx: ctx.deps.id,
        name='account',
        warn_at=warn_at,
    )


class TestResolvedCeiling:
    """A callable ceiling gives each scope partition its own allowance."""

    async def test_each_partition_is_held_to_its_own_ceiling(self):
        guard = SpendLimits(budgets=[_account_budget()], price=lambda r: Decimal('6'))
        small = _Account('u1', allowance_usd=Decimal('5'))
        large = _Account('u2', allowance_usd=Decimal('50'))
        await _record(guard, ctx=_run_ctx(run_id='r1', deps=small))
        await _record(guard, ctx=_run_ctx(run_id='r2', deps=large))

        with pytest.raises(SpendLimitExceeded, match=r"'account' exhausted for this day: spent \$6 of \$5"):
            await _gate(guard, ctx=_run_ctx(deps=small))
        await _gate(guard, ctx=_run_ctx(deps=large))

        [small_status] = await guard.status(_run_ctx(deps=small))
        [large_status] = await guard.status(_run_ctx(deps=large))
        assert small_status.budget is guard.budgets[0]
        assert (small_status.usd_limit, small_status.remaining_usd, small_status.exhausted) == (
            Decimal('5'),
            Decimal('-1'),
            True,
        )
        assert (large_status.usd_limit, large_status.remaining_usd, large_status.exhausted) == (
            Decimal('50'),
            Decimal('44'),
            False,
        )

    async def test_a_warning_fraction_applies_to_the_resolved_ceiling(self):
        guard = SpendLimits(budgets=[_account_budget(warn_at=0.5)], price=lambda r: Decimal('6'))
        ctx = _run_ctx(deps=_Account('u1', allowance_usd=Decimal('10')))
        await _record(guard, ctx=ctx)

        events: list[object] = list(ctx._event_stream_buffer or ())  # pyright: ignore[reportPrivateUsage]
        [event] = events
        assert isinstance(event, SpendRecordedEvent)
        [budget] = event.budgets
        assert (budget.usd_limit, budget.remaining_usd, budget.warning) == (Decimal('10'), Decimal('4'), True)

    async def test_a_token_ceiling_resolves_too(self):
        guard = SpendLimits(
            budgets=[Budget[_Account](tokens=lambda ctx: ctx.deps.allowance_tokens, scope=lambda ctx: ctx.deps.id)]
        )
        account = _Account('u1', allowance_tokens=1000)
        await _record(guard, ctx=_run_ctx(deps=account))

        with pytest.raises(SpendLimitExceeded, match='used 1100 of 1000 tokens'):
            await _gate(guard, ctx=_run_ctx(deps=account))
        assert (await guard.status(_run_ctx(deps=account)))[0].token_limit == 1000

    async def test_none_means_no_ceiling_for_that_partition(self):
        guard = SpendLimits(budgets=[_account_budget(warn_at=0.5)], price=lambda r: Decimal('6'))
        unlimited = _Account('u1')
        await _record(guard, ctx=_run_ctx(deps=unlimited))

        await _gate(guard, ctx=_run_ctx(deps=unlimited))
        [status] = await guard.status(_run_ctx(deps=unlimited))
        assert (status.remaining_usd, status.warning, status.exhausted) == (None, False, False)

    async def test_the_counter_key_does_not_depend_on_the_ceiling(self):
        """What is already spent carries over when an allowance changes."""
        guard = SpendLimits(budgets=[_account_budget()], price=lambda r: Decimal('6'))
        before = _run_ctx(deps=_Account('u1', allowance_usd=Decimal('5')))
        await _record(guard, ctx=before)

        [status] = await guard.status(_run_ctx(deps=_Account('u1', allowance_usd=Decimal('20'))))
        assert status.key == (await guard.status(before))[0].key
        assert (status.spent.usd, status.remaining_usd) == (Decimal('6'), Decimal('14'))

    @pytest.mark.parametrize(
        ('allowance', 'match'),
        [
            (6.5, 'must return Decimal or None; got float'),
            (Decimal('NaN'), "`usd` ceiling of budget 'account' must return a finite amount or None; got NaN"),
        ],
    )
    async def test_a_resolved_ceiling_is_validated(self, allowance: object, match: str):
        guard = SpendLimits(budgets=[_account_budget()])
        account = _Account('u1', allowance_usd=allowance)  # pyright: ignore[reportArgumentType]

        with pytest.raises(UserError, match=match):
            await _gate(guard, ctx=_run_ctx(deps=account))

    @pytest.mark.parametrize('allowance', [Decimal('0'), Decimal('-3')])
    async def test_an_allowance_of_zero_or_less_allows_nothing(self, allowance: Decimal):
        """A suspended account or a used-up plan is data, not a configuration error."""
        guard = SpendLimits(budgets=[_account_budget()])
        ctx = _run_ctx(deps=_Account('u1', allowance_usd=allowance))

        with pytest.raises(SpendLimitExceeded, match=rf'spent \$0 of \${allowance}'):
            await _gate(guard, ctx=ctx)
        assert await guard.exhausted(ctx) is True

    async def test_a_failing_ceiling_still_records_the_spend(self):
        """The response was billed whatever the callable does, so it is accrued before the ceiling is read."""

        def broken(ctx: RunContext[None]) -> Decimal | None:
            raise RuntimeError('allowance service down')

        guard = SpendLimits(
            budgets=[Budget[None](usd=broken, name='broken'), Budget[None](window='total', name='all')],
            price=lambda r: Decimal('1'),
        )

        with pytest.raises(RuntimeError, match='allowance service down'):
            await _record(guard)

        [status] = await guard.status()
        assert status.spent.usd == Decimal('1')

    async def test_a_boolean_token_ceiling_is_refused(self):
        guard = SpendLimits(budgets=[Budget[None](tokens=lambda ctx: True)])

        with pytest.raises(UserError, match="`tokens` ceiling of budget 'default' must return int or None; got bool"):
            await _gate(guard)

    async def test_status_without_a_run_omits_it_and_exhausted_names_it(self):
        guard = SpendLimits(budgets=[_account_budget(), Budget[_Account](window='total', name='all')])

        assert [status.budget.name for status in await guard.status(scope='u1')] == ['all']
        with pytest.raises(UserError, match=r"Cannot read budget\(s\) \['account'\]"):
            await guard.exhausted(scope='u1')

    def test_a_spec_cannot_carry_a_callable_ceiling(self):
        with pytest.raises(UserError, match="budget 'usd' callable cannot be expressed in a spec"):
            SpendLimits[None].from_spec(budgets=_spec_budgets({'usd': print}))


class TestEnforcement:
    """The gate refuses the next request once a window is spent."""

    async def test_a_usd_ceiling_stops_the_run(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.02'))], price=lambda r: Decimal('0.01'))
        agent = _agent(guard)

        await agent.run('hi')
        await agent.run('hi')
        with pytest.raises(SpendLimitExceeded, match=r'spent \$0.02 of \$0.02'):
            await agent.run('hi')

    async def test_a_token_ceiling_stops_the_run(self):
        guard = SpendLimits(budgets=[Budget(tokens=1000)])
        agent = _agent(guard)

        await agent.run('hi')
        with pytest.raises(SpendLimitExceeded, match='used 1100 of 1000 tokens'):
            await agent.run('hi')

    async def test_it_is_catchable_as_a_usage_limit(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.001'))], price=lambda r: Decimal('1'))
        await _record(guard)

        with pytest.raises(UsageLimitExceeded):
            await _gate(guard)

    async def test_a_counting_budget_never_stops_the_run(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1000'))
        agent = _agent(guard)

        await agent.run('hi')
        await agent.run('hi')

        assert (await guard.status())[0].spent.requests == 2

    async def test_no_budgets_means_the_store_is_not_called_at_all(self):
        """Not "called with nothing": a store may treat an empty batch as a caller error.

        A `SpendLimits` with no budgets has no key to read and no entry to apply, so the
        round trip buys nothing on a store that answers it and fails outright on one that
        does not.
        """

        class Exploding(InMemorySpendStore):
            async def get_many(self, keys: Sequence[str]) -> Mapping[str, Spent]:
                raise AssertionError('the gate read with no budgets configured')  # pragma: no cover

            async def add_many(self, entries: Sequence[SpendEntry]) -> Mapping[str, Spent]:
                raise AssertionError('the gate wrote with no budgets configured')  # pragma: no cover

        guard = SpendLimits[None](store=Exploding())

        await _gate(guard)
        await _record(guard)

        assert await guard.status() == ()

    async def test_budgets_survive_across_runs(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.01'), window='day')], price=lambda r: Decimal('0.01'))
        agent = _agent(guard)

        await agent.run('hi')
        with pytest.raises(SpendLimitExceeded):
            await agent.run('hi')


class _RetryOnceInnermost(AbstractCapability[None]):
    """Rejects the first response it has already awaited, from the innermost tier."""

    seen: int = 0

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost')

    async def wrap_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        response = await handler(request_context)
        self.seen += 1
        if self.seen == 1:
            raise ModelRetry('try again')
        return response


class TestOrdering:
    """Nothing may reject a response before it is counted."""

    async def test_a_response_rejected_by_a_later_capability_is_still_counted(self):
        """The accrual runs inside the wrap chain, so every `after_model_request` is outside it."""

        class RejectFirst(AbstractCapability[None]):
            seen: int = 0

            async def after_model_request(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
            ) -> ModelResponse:
                self.seen += 1
                if self.seen == 1:
                    raise ModelRetry('try again')
                return response

        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[guard, RejectFirst()])
        result = await agent.run('hi')

        assert result.usage.requests == 2
        assert (await guard.status())[0].spent.requests == 2

    async def test_a_response_a_wrapper_retries_on_is_still_counted(self):
        """A wrapper that rejects a response it awaited retries before `after_model_request` ever runs.

        Ordering cannot reach this one: the rejecting capability is not innermost and is
        listed *before* `SpendLimits`, so it wraps outside the accrual either way. Accruing
        in `after_model_request` left the provider billing two requests and the counter
        seeing one.
        """

        class RetryOnce(AbstractCapability[None]):
            seen: int = 0

            async def wrap_model_request(
                self,
                ctx: RunContext[None],
                *,
                request_context: ModelRequestContext,
                handler: WrapModelRequestHandler,
            ) -> ModelResponse:
                response = await handler(request_context)
                self.seen += 1
                if self.seen == 1:
                    raise ModelRetry('try again')
                return response

        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[RetryOnce(), guard])
        result = await agent.run('hi')

        assert result.usage.requests == 2
        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.usd == Decimal('2')

    async def test_a_request_the_provider_never_saw_is_not_counted(self):
        """`SkipModelRequest` reaches `after_model_request` but never reaches the wrapped handler."""

        class ServeFromCache(AbstractCapability[None]):
            async def before_model_request(
                self, ctx: RunContext[None], request_context: ModelRequestContext
            ) -> ModelRequestContext:
                raise SkipModelRequest(ModelResponse(parts=[TextPart(content='cached')]))

        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[ServeFromCache(), guard])
        result = await agent.run('hi')

        assert result.output == 'cached'
        assert (await guard.status())[0].spent == Spent()

    async def test_every_committed_provider_response_is_counted_instead_of_the_middleware_result(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        first = _response(input_tokens=10, output_tokens=1, provider_response_id='first')
        second = _response(input_tokens=20, output_tokens=2, provider_response_id='second')
        transformed = _response(input_tokens=900, output_tokens=99, provider_response_id='transformed')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return transformed

        result = await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        assert result is transformed
        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.tokens == 33

    async def test_identical_provider_responses_accrue_separately_and_replay_once(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda response: Decimal('1'))
        first = _response()
        second = replace(first)
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return second

        for _ in range(2):
            request_context = _UsageRequestContext()
            await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.usd == Decimal('2')

    async def test_every_committed_response_accrues_before_the_first_policy_error_is_raised(self):
        guard = SpendLimits(budgets=[Budget(window='total')], on_unpriced='raise')
        first = _response(model_name='unknown:first', provider_response_id='first')
        second = _response(model_name='unknown:second', provider_response_id='second')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return second

        with pytest.raises(UnpricedModelError):
            await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.unpriced_requests == 2

    async def test_every_committed_response_accrues_before_a_callback_error_is_raised(self):
        def reject_snapshot(snapshot: SpendSnapshot) -> None:
            raise RuntimeError('reporting failed')

        guard = SpendLimits(
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('1'),
            on_spend=reject_snapshot,
        )
        first = _response(provider_response_id='first')
        second = _response(provider_response_id='second')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return second

        with pytest.raises(RuntimeError, match='reporting failed'):
            await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        assert (await guard.status())[0].spent.requests == 2

    @pytest.mark.parametrize('invalid_price', [False, True])
    async def test_falsy_callback_error_outranks_pricing_error(self, invalid_price: bool):
        class ReportingError(Exception):
            def __bool__(self) -> bool:
                return False

        error = ReportingError('reporting failed')
        assert not error

        def reject_snapshot(snapshot: SpendSnapshot) -> None:
            raise error

        guard = SpendLimits(
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('-1') if invalid_price else None,
            on_unpriced='raise',
            on_spend=reject_snapshot,
        )
        with pytest.raises(ReportingError) as caught:
            await _record(guard, model_name='unknown:model')

        assert caught.value is error
        assert (await guard.status())[0].spent.requests == 1

    @pytest.mark.parametrize('callback_fails', [False, True])
    async def test_unpriced_warning_does_not_hide_an_existing_error(self, callback_fails: bool):
        def record(snapshot: SpendSnapshot) -> None:
            if callback_fails:
                raise LookupError('callback failed')

        guard = SpendLimits(
            budgets=[Budget(window='total', usd=Decimal('10'))],
            price=lambda response: Decimal('-1'),
            on_spend=record,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('error', UnpricedModelWarning)
            with pytest.raises(LookupError if callback_fails else UserError):
                await Agent(TestModel(), capabilities=[guard]).run('hello')

        assert (await guard.status())[0].spent.requests == 1

    async def test_a_failed_request_outranks_an_accrual_error(self):
        """A retryable rejection keeps propagating; a reporting error must not turn it into a dead run."""

        def reject_snapshot(snapshot: SpendSnapshot) -> None:
            raise RuntimeError('reporting failed')

        guard = SpendLimits(
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('1'),
            on_spend=reject_snapshot,
        )
        billed = _response(provider_response_id='billed')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (billed,))
            raise ModelRetry('rejected after billing')

        with pytest.raises(ModelRetry, match='rejected after billing'):
            await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        assert (await guard.status())[0].spent.requests == 1

    async def test_each_wrapper_invocation_accrues_only_new_provider_responses(self):
        snapshots: list[SpendSnapshot] = []
        guard = SpendLimits(
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('1'),
            on_spend=snapshots.append,
        )
        request_context: Any = _UsageRequestContext()
        responses = iter(
            [
                _response(provider_response_id='first'),
                _response(provider_response_id='second'),
            ]
        )

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            response = next(responses)
            usage_responses: tuple[ModelResponse, ...] = getattr(request_context, '_usage_responses')
            setattr(request_context, '_usage_responses', (*usage_responses, response))
            return response

        await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)
        await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        assert (await guard.status())[0].spent.requests == 2
        assert len(snapshots) == 2

    async def test_warning_errors_are_deferred_until_every_provider_response_accrues(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('10'), window='total')])
        first = _response(model_name='unknown:first', provider_response_id='first')
        second = _response(model_name='unknown:second', provider_response_id='second')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return second

        with warnings.catch_warnings():
            warnings.simplefilter('error', UnpricedModelWarning)
            with pytest.raises(UnpricedModelWarning):
                await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.unpriced_requests == 2

    async def test_pricing_errors_are_deferred_until_every_provider_response_accrues(self):
        def price(response: ModelResponse) -> Decimal:
            if response.provider_response_id == 'first':
                raise RuntimeError('pricing failed')
            return Decimal('1')

        guard = SpendLimits(budgets=[Budget(window='total')], price=price)
        first = _response(provider_response_id='first')
        second = _response(provider_response_id='second')
        request_context: Any = _UsageRequestContext()

        async def handler(request_context: ModelRequestContext) -> ModelResponse:
            setattr(request_context, '_usage_responses', (first, second))
            return second

        with pytest.raises(UserError, match='raised RuntimeError: pricing failed'):
            await guard.wrap_model_request(_guard_ctx(guard), request_context=request_context, handler=handler)

        spent = (await guard.status())[0].spent
        assert spent.requests == 2
        assert spent.unpriced_requests == 1

    async def test_an_innermost_capability_listed_after_still_counts_every_billed_response(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[guard, _RetryOnceInnermost()])

        result = await agent.run('hi')

        assert result.usage.requests == 2
        assert (await guard.status())[0].spent.requests == 2

    async def test_outer_spend_observes_usage_through_an_inner_context_copy(self):

        class CopyContext(AbstractCapability[None]):
            async def wrap_model_request(
                self,
                ctx: RunContext[None],
                *,
                request_context: ModelRequestContext,
                handler: WrapModelRequestHandler,
            ) -> ModelResponse:
                return await handler(replace(request_context, messages=list(request_context.messages)))

        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda response: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[guard, CopyContext()])

        await agent.run('hi')

        assert (await guard.status())[0].spent.requests == 1

    async def test_listing_spend_limits_last_counts_every_billed_response(self):
        """The opposite wrapper ordering produces the same complete accrual."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        agent = Agent(_scripted_usage(), deps_type=type(None), capabilities=[_RetryOnceInnermost(), guard])

        result = await agent.run('hi')

        assert result.usage.requests == 2
        assert (await guard.status())[0].spent.requests == 2

    def test_it_declares_innermost(self):
        assert SpendLimits[None]().get_ordering() == CapabilityOrdering(position='innermost')


class TestPricing:
    """What a response cost, and whether that number is real."""

    @pytest.mark.parametrize('custom_price', [False, True])
    async def test_omitted_usage_warns_for_token_budget_even_with_complete_price(self, custom_price: bool):
        guard = SpendLimits(
            budgets=[Budget(tokens=1000, window='total')],
            price=(lambda response: Decimal('0.02')) if custom_price else None,
        )
        agent = _agent(guard, usage=RequestUsage(unmeasured_requests=1))

        with pytest.warns(UsageLimitUnavailableWarning, match='token ceilings cannot be fully enforced'):
            result = await agent.run('hi')

        assert result.usage.unmeasured_requests == 1
        spent = (await guard.status())[0].spent
        assert spent.tokens == 0
        assert spent.requests == 1
        assert spent.usd == (Decimal('0.02') if custom_price else Decimal('0'))

    async def test_omitted_usage_warning_can_stop_run_after_accrual(self):
        guard = SpendLimits(budgets=[Budget(tokens=1000, window='total')])
        agent = _agent(guard, usage=RequestUsage(unmeasured_requests=1))

        with warnings.catch_warnings():
            warnings.simplefilter('error', UsageLimitUnavailableWarning)
            with pytest.raises(UsageLimitUnavailableWarning, match='token ceilings cannot be fully enforced'):
                await agent.run('hi')

        assert (await guard.status())[0].spent.requests == 1

    async def test_known_cost_subtotal_is_accrued_and_exhausts_the_next_run(self):
        usage = RequestUsage(web_searches=1, unmeasured_requests=1, details={'web_search_requests': 1})
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.005'), window='total')])
        events: list[SpendRecordedEvent] = []
        agent = _agent(guard, usage=usage, model_name='gpt-4o', provider_name='openai', spend_events=events)

        with pytest.warns(UnpricedModelWarning, match='known subtotal') as caught:
            result = await agent.run('first')

        assert len(caught) == 1
        assert result.usage.cost == Decimal('0.01')
        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0.01')
        assert spent.unpriced_requests == 1
        assert len(events) == 1
        assert events[0].usd == Decimal('0.01')
        assert events[0].priced is False

        with pytest.raises(SpendLimitExceeded):
            await agent.run('next')

    async def test_known_cost_subtotal_is_accrued_before_unpriced_policy_raises(self):
        usage = RequestUsage(web_searches=1, unmeasured_requests=1, details={'web_search_requests': 1})
        guard = SpendLimits(budgets=[Budget(window='total')], on_unpriced='raise')
        agent = _agent(guard, usage=usage, model_name='gpt-4o', provider_name='openai')

        with pytest.raises(UnpricedModelError):
            await agent.run('hi')

        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0.01')
        assert spent.unpriced_requests == 1

    async def test_pure_omission_remains_unpriced(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.005'), window='total')])
        events: list[SpendRecordedEvent] = []
        agent = _agent(
            guard,
            usage=RequestUsage(unmeasured_requests=1),
            model_name='gpt-4o',
            provider_name='openai',
            spend_events=events,
        )

        with pytest.warns(UnpricedModelWarning):
            result = await agent.run('hi')

        assert result.usage.cost is None
        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0')
        assert spent.unpriced_requests == 1
        assert len(events) == 1
        assert events[0].usd == Decimal('0')
        assert events[0].priced is False

    @pytest.mark.parametrize('amount', ['-1', 'NaN', 'Infinity', '-Infinity'])
    async def test_invalid_stored_partial_cost_is_not_accrued(self, amount: str):
        usage = RequestUsage(input_tokens=1000, unmeasured_requests=1, cost=Decimal(amount))
        guard = SpendLimits(budgets=[Budget(usd=Decimal('1'), window='total')])
        events: list[SpendRecordedEvent] = []
        agent = _agent(guard, usage=usage, model_name='gpt-4o', provider_name='openai', spend_events=events)

        with pytest.warns(UnpricedModelWarning, match='known subtotal'):
            await agent.run('hi')

        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0')
        assert spent.requests == 1
        assert spent.unpriced_requests == 1
        assert len(events) == 1
        assert events[0].usd == Decimal('0')
        assert events[0].priced is False

    async def test_explicit_price_override_wins_over_partial_registry_cost(self):
        usage = RequestUsage(web_searches=1, unmeasured_requests=1, details={'web_search_requests': 1})
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda response: Decimal('0.02'))
        events: list[SpendRecordedEvent] = []
        agent = _agent(guard, usage=usage, model_name='gpt-4o', provider_name='openai', spend_events=events)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', UnpricedModelWarning)
            await agent.run('hi')

        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0.02')
        assert spent.unpriced_requests == 0
        assert len(events) == 1
        assert events[0].usd == Decimal('0.02')
        assert events[0].priced is True
        assert [warning for warning in caught if issubclass(warning.category, UnpricedModelWarning)] == []

    async def test_the_registry_prices_a_known_model(self):
        guard = SpendLimits(budgets=[Budget(window='total')])
        await _record(guard)

        status = (await guard.status())[0]
        assert status.spent.usd > 0
        assert status.spent.unpriced_requests == 0

    async def test_the_price_override_wins(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('7'))
        await _record(guard)

        assert (await guard.status())[0].spent.usd == Decimal('7')

    async def test_an_override_returning_none_falls_through_to_the_registry(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=_no_price)
        await _record(guard)

        assert (await guard.status())[0].spent.usd > 0

    @pytest.mark.parametrize(
        'kwargs',
        [{'model_name': None}, {'model_name': 'not-a-real-model', 'provider_name': None}],
    )
    async def test_an_unpriceable_response_still_counts_tokens(self, kwargs: Any):
        guard = SpendLimits(budgets=[Budget(window='total')])
        await _record(guard, **kwargs)

        status = (await guard.status())[0]
        assert status.spent.usd == Decimal('0')
        assert status.spent.tokens == 1100
        assert status.spent.unpriced_requests == 1

    async def test_a_usage_shape_the_registry_rejects_is_treated_as_unpriced(self):
        """`genai-prices` raises ValueError on some shapes; letting it escape would skip `on_unpriced`."""
        guard = SpendLimits(budgets=[Budget(window='total')])
        response = ModelResponse(
            parts=[TextPart(content='x')],
            usage=RequestUsage(input_tokens=10, cache_read_tokens=500, output_tokens=5),
            model_name='gpt-4.1',
            provider_name='openai',
        )
        await _record(guard, response=response)

        spent = (await guard.status())[0].spent
        assert spent.unpriced_requests == 1
        assert spent.tokens == 15

    async def test_a_negative_price_is_refused(self):
        """A credit would move a budget away from its ceiling, so the gate would never close."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('-1'))

        with pytest.raises(UserError, match='returned a negative amount'):
            await _record(guard)

    @pytest.mark.parametrize('amount', ['NaN', 'Infinity', '-Infinity'])
    async def test_a_non_finite_price_is_refused(self, amount: str):
        """`NaN < 0` raises `InvalidOperation`, and an infinity would exhaust every budget at once."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal(amount))

        with pytest.raises(UserError, match='returned a non-finite amount'):
            await _record(guard)

    @pytest.mark.parametrize(('amount', 'message'), [('-1', 'negative amount'), ('NaN', 'non-finite amount')])
    async def test_a_rejected_price_still_records_the_response(self, amount: str, message: str):
        """The request was billed by the provider whatever the pricing function returned."""
        seen: list[SpendSnapshot] = []
        guard = SpendLimits(
            budgets=[Budget(window='total', name='audit')],
            price=lambda r: Decimal(amount),
            on_spend=seen.append,
        )

        with pytest.raises(UserError, match=message):
            await _record(guard)

        spent = (await guard.status())[0].spent
        assert spent.requests == 1
        assert spent.tokens > 0
        assert spent.usd == Decimal(0)
        assert spent.unpriced_requests == 1
        assert len(seen) == 1

    async def test_an_unpriced_response_warns_once_per_model_against_a_usd_ceiling(self):
        """A USD ceiling cannot be reached by requests nothing can price, so it says so -- once."""
        guard = SpendLimits(budgets=[Budget(usd=Decimal('5'), window='day')])

        with pytest.warns(UnpricedModelWarning, match='not-a-real-model') as caught:
            await _record(guard, model_name='not-a-real-model', provider_name=None)
            await _record(guard, model_name='not-a-real-model', provider_name=None)

        assert len(caught) == 1

    async def test_a_second_unpriced_model_warns_separately(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('5'), window='day')])

        with pytest.warns(UnpricedModelWarning) as caught:
            await _record(guard, model_name='unknown-one', provider_name=None)
            await _record(guard, model_name='unknown-two', provider_name=None)

        assert len(caught) == 2

    async def test_a_response_with_no_model_name_warns_under_one_label(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('5'), window='day')])

        with pytest.warns(UnpricedModelWarning, match='<unnamed>') as caught:
            await _record(guard, model_name=None)
            await _record(guard, model_name=None)

        assert len(caught) == 1

    async def test_a_token_only_ceiling_does_not_warn(self):
        """Tokens are counted whether or not a price was found, so that ceiling still holds."""
        guard = SpendLimits(budgets=[Budget(tokens=5000, window='day')])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await _record(guard, model_name='not-a-real-model', provider_name=None)

        assert [w for w in caught if issubclass(w.category, UnpricedModelWarning)] == []

    async def test_raising_does_not_also_warn(self):
        """`on_unpriced='raise'` already stops the run; a warning beside it would be noise."""
        guard = SpendLimits(budgets=[Budget(usd=Decimal('5'), window='day')], on_unpriced='raise')

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(UnpricedModelError):
                await _record(guard, model_name='not-a-real-model', provider_name=None)

        assert [w for w in caught if issubclass(w.category, UnpricedModelWarning)] == []

    async def test_a_priced_response_does_not_warn(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('5'), window='day')])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await _record(guard)

        assert [w for w in caught if issubclass(w.category, UnpricedModelWarning)] == []

    async def test_raising_on_a_model_the_registry_does_not_know(self):
        guard = SpendLimits(budgets=[Budget(window='total')], on_unpriced='raise')

        with pytest.raises(UnpricedModelError, match='not-a-real-model'):
            await _record(guard, model_name='not-a-real-model', provider_name=None)

    async def test_a_refused_response_is_still_counted(self):
        """The tokens were really spent, so dropping them would understate a token ceiling."""
        guard = SpendLimits(budgets=[Budget(tokens=5000, window='day')], on_unpriced='raise')

        with pytest.raises(UnpricedModelError):
            await _record(guard, model_name=None)

        spent = (await guard.status())[0].spent
        assert spent.tokens == 1100
        assert spent.requests == 1
        assert spent.unpriced_requests == 1

    async def test_a_refused_response_still_reaches_on_spend(self):
        """An audit that skipped exactly the unpriced responses would miss the ones that matter."""
        seen: list[SpendSnapshot] = []
        guard = SpendLimits(budgets=[Budget(window='total')], on_unpriced='raise', on_spend=seen.append)

        with pytest.raises(UnpricedModelError):
            await _record(guard, model_name=None)

        assert len(seen) == 1
        assert seen[0].priced is False
        assert seen[0].usage.input_tokens == 1000

    async def test_a_refused_response_is_still_reported(self):
        """A `SpendRecordedEvent` listener receives the refused unpriced response before the run fails."""
        events: list[SpendRecordedEvent] = []
        guard = SpendLimits[None](budgets=[Budget(window='total')], on_unpriced='raise')

        with pytest.raises(UnpricedModelError):
            await _agent(guard, spend_events=events).run('go')

        assert len(events) == 1
        assert events[0].priced is False
        assert events[0].usage.input_tokens == 1000

    async def test_raising_event_listener_does_not_suppress_on_spend(self):
        """A raising `SpendRecordedEvent` listener does not prevent `on_spend` from running on a priced response."""
        seen: list[SpendSnapshot] = []
        hooks = Hooks[None]()

        @hooks.on.event(SpendRecordedEvent)
        async def fail_listener(ctx: RunContext[None], event: SpendRecordedEvent) -> None:
            raise RuntimeError('listener failed')

        guard = SpendLimits[None](
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('1'),
            on_spend=seen.append,
        )
        agent = Agent(TestModel(), deps_type=type(None), capabilities=[guard, hooks])

        with pytest.raises(RuntimeError, match='listener failed'):
            await agent.run('go')

        assert len(seen) == 1
        assert seen[0].usd == Decimal('1')

    async def test_raising_event_listener_and_on_spend_preserves_first_error(self):
        """When both a `SpendRecordedEvent` listener and `on_spend` raise, the listener error propagates."""
        on_spend_called = False
        hooks = Hooks[None]()

        @hooks.on.event(SpendRecordedEvent)
        async def fail_listener(ctx: RunContext[None], event: SpendRecordedEvent) -> None:
            raise RuntimeError('listener failed')

        def fail_on_spend(snapshot: SpendSnapshot) -> None:
            nonlocal on_spend_called
            on_spend_called = True
            raise RuntimeError('on_spend failed')

        guard = SpendLimits[None](
            budgets=[Budget(window='total')],
            price=lambda response: Decimal('1'),
            on_spend=fail_on_spend,
        )
        agent = Agent(TestModel(), deps_type=type(None), capabilities=[guard, hooks])

        with pytest.raises(RuntimeError, match='listener failed'):
            await agent.run('go')

        assert on_spend_called is True

    async def test_raising_on_an_unpriceable_response(self):
        guard = SpendLimits(budgets=[Budget(window='total')], on_unpriced='raise')

        with pytest.raises(UnpricedModelError, match='<unnamed>'):
            await _record(guard, model_name=None)


class TestConfigurationFromData:
    """Values that arrive as plain data are checked, not trusted."""

    @pytest.mark.parametrize('window', ['weekly', 'daily', ''])
    def test_an_unknown_window_is_refused(self, window: str):
        """A `Literal` is not enforced at runtime, so a spec typo would reach `assert_never`."""
        with pytest.raises(UserError, match='window must be one of'):
            SpendLimits[None].from_spec(budgets=_spec_budgets({'window': window}))

    @pytest.mark.parametrize('policy', ['raises', 'Zero', ''])
    def test_an_unknown_unpriced_policy_is_refused(self, policy: str):
        """Anything but `'raise'` behaves as `'zero'`, so a typo would quietly make responses free."""
        with pytest.raises(UserError, match='on_unpriced must be one of'):
            SpendLimits[None](on_unpriced=policy)  # pyright: ignore[reportArgumentType]


class TestObservability:
    """Push through `on_spend`, pull through `status`."""

    async def test_on_spend_receives_the_response_usage_verbatim(self):
        seen: list[SpendSnapshot] = []
        guard = SpendLimits(budgets=[Budget(window='total')], on_spend=seen.append)
        await _record(guard)

        assert len(seen) == 1
        assert seen[0].usage.input_tokens == 1000
        assert seen[0].priced is True
        assert seen[0].budgets[0].budget.window == 'total'

    async def test_on_spend_may_be_async(self):
        seen: list[Decimal] = []

        async def record(snapshot: SpendSnapshot) -> None:
            seen.append(snapshot.usd)

        guard = SpendLimits[None](price=lambda r: Decimal('3'), on_spend=record)
        await _record(guard)

        assert seen == [Decimal('3')]

    async def test_status_reports_what_is_left(self):
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('10'), tokens=5000, warn_at=0.5)],
            price=lambda r: Decimal('6'),
        )
        await _record(guard)

        status = (await guard.status())[0]
        assert status.remaining_usd == Decimal('4')
        assert status.remaining_tokens == 3900
        assert status.warning is True
        assert status.exhausted is False

    async def test_a_token_ceiling_reports_as_exhausted(self):
        guard = SpendLimits(budgets=[Budget(tokens=1000)])
        await _record(guard)

        status = (await guard.status())[0]
        assert status.remaining_tokens == -100
        assert status.exhausted is True
        assert status.remaining_usd is None

    async def test_a_token_warning_fires_without_a_usd_limit(self):
        guard = SpendLimits(budgets=[Budget(tokens=2000, warn_at=0.5)])
        await _record(guard)

        assert (await guard.status())[0].warning is True

    async def test_no_warning_threshold_means_no_warning(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('0.0001'))], price=lambda r: Decimal('1'))
        await _record(guard)

        status = (await guard.status())[0]
        assert status.warning is False
        assert status.exhausted is True

    async def test_status_without_a_run_omits_what_it_cannot_resolve(self):
        guard = SpendLimits(
            budgets=[
                Budget(name='daily', window='day'),
                Budget(name='per-run', window='run'),
                Budget(name='per-tenant', scope=lambda ctx: 'acme'),
            ]
        )

        assert [s.budget.name for s in await guard.status()] == ['daily']
        assert [s.budget.name for s in await guard.status(scope='acme')] == ['daily', 'per-tenant']
        assert [s.budget.name for s in await guard.status(_run_ctx())] == ['daily', 'per-run', 'per-tenant']


class TestTracing:
    """Only a refusal is worth a span."""

    @pytest.mark.parametrize(
        ('budget', 'expected'),
        [
            pytest.param(
                Budget(usd=Decimal('0.001')),
                {'pydantic_ai.spend.limit_usd': 0.001, 'pydantic_ai.spend.spent_usd': 1.0},
                id='usd',
            ),
            pytest.param(
                Budget(tokens=1000),
                {'pydantic_ai.spend.limit_tokens': 1000, 'pydantic_ai.spend.spent_tokens': 1100},
                id='tokens',
            ),
        ],
    )
    async def test_a_refusal_records_a_span(self, budget: Budget, expected: dict[str, object]):
        tracer, exporter = _recording_tracer()
        guard = SpendLimits(budgets=[budget], price=lambda r: Decimal('1'))
        await _record(guard)

        with pytest.raises(SpendLimitExceeded):
            await _gate(guard, ctx=_run_ctx(tracer=tracer))

        span = _only_span(exporter)
        assert span.name == 'spend budget exhausted'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.id': 'spend_limits',
            'pydantic_ai.capability.namespace': 'spend',
            'pydantic_ai.spend.budget': 'default',
            'pydantic_ai.spend.window': 'day',
            **expected,
        }

    async def test_the_scope_key_is_content(self):
        tracer, exporter = _recording_tracer()
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('0.001'), scope=lambda ctx: str(ctx.deps))],
            price=lambda r: Decimal('1'),
        )
        await _record(guard, ctx=_run_ctx(deps='acme'))

        with pytest.raises(SpendLimitExceeded):
            await _gate(guard, ctx=_run_ctx(deps='acme', tracer=tracer, trace_include_content=True))

        assert dict(_only_span(exporter).attributes or {})['pydantic_ai.spend.scope'] == 'acme'

    async def test_accrual_records_nothing(self):
        tracer, exporter = _recording_tracer()
        guard = SpendLimits(budgets=[Budget(window='total')])
        await _record(guard, ctx=_run_ctx(tracer=tracer))

        assert exporter.get_finished_spans() == ()


class TestInMemoryStore:
    """The default store, and how it forgets."""

    async def test_an_unwritten_key_reads_as_zero(self):
        assert (await InMemorySpendStore().get_many(['nothing']))['nothing'] == Spent()

    async def test_a_lifetime_key_is_never_dropped(self):
        clock = Clock()
        store = InMemorySpendStore(clock=clock)
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=None)])
        clock.advance(timedelta(days=999))

        assert (await store.get_many(['k']))['k'].usd == Decimal('1')

    async def test_an_expired_key_is_dropped_on_access(self):
        clock = Clock()
        store = InMemorySpendStore(clock=clock)
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=1))])
        clock.advance(timedelta(hours=2))

        assert (await store.get_many(['k']))['k'] == Spent()

    async def test_a_rolled_over_key_is_swept_rather_than_kept(self):
        """A day key is never read again once the day turns, so only a sweep can drop it."""
        clock = Clock()
        store = InMemorySpendStore(clock=clock)
        await store.add_many(
            [SpendEntry(key='monday', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=48))]
        )
        clock.advance(timedelta(days=3))

        await store.add_many(
            [SpendEntry(key='thursday', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=48))]
        )

        assert len(store) == 1

    async def test_expiring_a_key_on_read_happens_under_the_lock(self):
        """`get_many` deletes the key it finds expired, which unlocked races the sweep inside `add_many`.

        Asserted through the lock rather than by racing threads: the interleaving that breaks
        it is real (`RuntimeError: dictionary changed size during iteration`) but not
        reproducible on demand, and a test that fails one run in fifty is not a regression test.
        """
        store = InMemorySpendStore(clock=(clock := Clock()))
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=1))])
        clock.advance(timedelta(hours=2))
        held: list[bool] = []
        real_lock = store._lock  # pyright: ignore[reportPrivateUsage]

        class _RecordingLock:
            def __enter__(self) -> None:
                real_lock.acquire()
                held.append(True)

            def __exit__(self, *exc_info: object) -> None:
                real_lock.release()

        object.__setattr__(store, '_lock', _RecordingLock())

        assert (await store.get_many(['k']))['k'] == Spent()
        assert held == [True], 'the expiring read ran outside the lock'

    async def test_the_sweep_is_amortised_but_length_still_excludes_dead_keys(self):
        """A full scan under the lock on every write blocks the loop once the dict is large."""
        clock = Clock()
        store = InMemorySpendStore(clock=clock)
        await store.add_many(
            [SpendEntry(key='monday', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=48))]
        )
        clock.advance(timedelta(days=3))
        await store.add_many(
            [SpendEntry(key='thursday', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=48))]
        )

        assert len(store) == 1
        assert (await store.get_many(['monday']))['monday'] == Spent()

    async def test_dead_entries_are_physically_dropped_once_the_sweep_runs(self):
        """`__len__` hides dead entries either way, so residency is read by rewinding the clock.

        An entry the sweep dropped stays gone when the clock goes back; one merely filtered by
        `__len__` counts again. That is the difference between reclaiming the memory and only
        hiding it, without reading the store's internals.
        """
        clock = Clock()
        store = InMemorySpendStore(clock=clock, sweep_every=4)
        for index in range(4):
            await store.add_many(
                [SpendEntry(key=f'k{index}', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=1))]
            )
        clock.advance(timedelta(hours=2))
        assert len(store) == 0

        for index in range(4):
            await store.add_many(
                [SpendEntry(key=f'n{index}', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=1))]
            )

        assert len(store) == 4
        clock.now = _EPOCH
        assert len(store) == 4, 'the rolled-over entries were hidden rather than dropped'

    async def test_a_reconciler_may_post_a_negative_delta(self):
        store = InMemorySpendStore()
        await store.add_many([SpendEntry(key='k', usd=Decimal('5'), tokens=10, requests=1, ttl=None)])
        corrected = (await store.add_many([SpendEntry(key='k', usd=Decimal('-2'), ttl=None)]))['k']

        assert corrected == Spent(usd=Decimal('3'), tokens=10, requests=1, unpriced_requests=0)

    async def test_every_entry_of_a_response_lands_together(self):
        store = InMemorySpendStore()

        totals = await store.add_many(
            [
                SpendEntry(key='day', usd=Decimal('1'), tokens=5, requests=1),
                SpendEntry(key='month', usd=Decimal('1'), tokens=5, requests=1),
            ]
        )

        assert totals == {
            'day': Spent(usd=Decimal('1'), tokens=5, requests=1),
            'month': Spent(usd=Decimal('1'), tokens=5, requests=1),
        }
        assert await store.get_many(['day', 'month']) == totals

    async def test_a_repeated_token_is_applied_once(self):
        """The in-process equivalent of the marker `RedisSpendStore` claims."""
        store = InMemorySpendStore()
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')

        await store.add_many([entry])
        totals = await store.add_many([entry])

        assert totals == {'k': Spent(usd=Decimal('1'), requests=1)}

    async def test_dedup_can_be_turned_off(self):
        store = InMemorySpendStore(dedup_retain=None)
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')

        await store.add_many([entry])
        totals = await store.add_many([entry])

        assert totals == {'k': Spent(usd=Decimal('2'), requests=2)}

    async def test_a_call_that_fails_does_not_consume_the_token(self):
        """The token is recorded once the counter has moved, not before it.

        Recorded first, a call that then failed left the token consumed and the retry
        that could have recorded the response was skipped as a replay of it. Two
        infinities are the smallest way to make the addition itself fail; any failure
        between the two writes has the same shape.
        """
        store = InMemorySpendStore()
        await store.add_many([SpendEntry(key='k', usd=Decimal('Infinity'))])

        with pytest.raises(InvalidOperation):
            await store.add_many([SpendEntry(key='k', usd=Decimal('-Infinity'), requests=1, token='resp-1')])

        retried = await store.add_many([SpendEntry(key='k', requests=1, token='resp-1')])

        assert retried['k'].requests == 1

    async def test_a_failing_entry_leaves_the_whole_response_unapplied(self):
        """The split write `add_many` exists to prevent, inside one process rather than across a network.

        Two infinities are the smallest way to make one entry's arithmetic raise; any
        failure part-way through a response has the same shape.
        """
        store = InMemorySpendStore()
        await store.add_many([SpendEntry(key='month', usd=Decimal('Infinity'))])

        with pytest.raises(InvalidOperation):
            await store.add_many(
                [
                    SpendEntry(key='day', usd=Decimal('1'), requests=1),
                    SpendEntry(key='month', usd=Decimal('-Infinity'), requests=1),
                ]
            )

        assert (await store.get_many(['day']))['day'] == Spent()

    async def test_a_token_is_remembered_no_longer_than_its_counter(self):
        """A marker outliving its window would skip a replay against a counter that rolled over."""
        clock = Clock()
        store = InMemorySpendStore(clock=clock, dedup_retain=timedelta(hours=24))
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, ttl=timedelta(hours=1), token='resp-1')
        await store.add_many([entry])

        clock.advance(timedelta(hours=2))

        assert await store.add_many([entry]) == {'k': Spent(usd=Decimal('1'), requests=1)}

    async def test_one_token_twice_in_a_call_is_applied_once(self):
        store = InMemorySpendStore()
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')

        assert await store.add_many([entry, entry]) == {'k': Spent(usd=Decimal('1'), requests=1)}

    async def test_an_application_s_own_decimal_precision_does_not_round_the_counter(self):
        """A store that took the caller's context would round the counter and then drift from it.

        The rounded total is what the next response is added to, so the error compounds rather
        than showing up once. `_snapshot.summed` pins the arithmetic for both stores.
        """
        store = InMemorySpendStore()
        entry = SpendEntry(key='k', usd=Decimal('0.000123456'), requests=1)

        with localcontext() as context:
            context.prec = 3
            first = await store.add_many([entry])
            second = await store.add_many([entry])

        assert first['k'].usd == Decimal('0.000123456')
        assert second['k'].usd == Decimal('0.000246912')

    async def test_a_token_past_its_horizon_is_forgotten(self):
        """`dedup_retain` is the window a replay is recognised in, not the counter's lifetime.

        The counter here never expires, so it is the marker's own horizon that decides:
        past it the response counts again. Remembering every token instead would grow with
        traffic, which is the price the bound buys.
        """
        clock = Clock()
        store = InMemorySpendStore(clock=clock, sweep_every=2, dedup_retain=timedelta(hours=1))
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')
        await store.add_many([entry])

        clock.advance(timedelta(hours=2))
        await store.add_many([SpendEntry(key='other', requests=1)])
        totals = await store.add_many([entry])

        assert totals == {'k': Spent(usd=Decimal('2'), requests=2)}


class FakeRedis:
    """The two coroutines `RedisSpendStore` uses, over a dict.

    `eval` stands in for the server running the script: the same increments, the same
    per-entry markers and the same expiry, applied as one step, which is what Redis
    guarantees. It reproduces the *result* the script is meant to produce and does not
    run the Lua, so what it pins is the store's contract rather than the script's
    correctness -- `integration_tests/redis/` is where the script itself is executed.

    Totals come back as strings, because that is what keeps a counter past `2**53`
    exact once a real server has put it through Lua.

    `HINCRBY` leaves an existing expiry alone, which is why a zero `ttl` has to clear
    one rather than skip the call: modelled here so a `retain='forever'` budget that
    kept a stale horizon shows up as a failure.
    """

    _FIELDS = ('usd_nanos', 'tokens', 'requests', 'unpriced')

    def __init__(self, *, bytes_keys: bool = False) -> None:
        self.hashes: dict[str, dict[str, int]] = {}
        self.expiries: dict[str, int] = {}
        self.markers: dict[str, int] = {}
        self.calls: list[str] = []
        self._bytes_keys = bytes_keys

    def _out(self, value: str) -> str | bytes:
        return value.encode() if self._bytes_keys else value

    async def hgetall(self, name: str) -> Mapping[str | bytes, str | bytes]:
        return {self._out(field): self._out(str(value)) for field, value in self.hashes.get(name, {}).items()}

    async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> Sequence[Sequence[str | bytes]]:
        self.calls.append(script)
        keys = [str(key) for key in keys_and_args[:numkeys]]
        arguments = [int(argument) for argument in keys_and_args[numkeys:]]
        count = arguments[0]
        rows: list[Sequence[str | bytes]] = []
        for index in range(count):
            key, marker = keys[index], keys[count + index]
            usd, tokens, requests, unpriced, ttl, marker_ttl = arguments[1 + index * 6 : 7 + index * 6]
            if marker_ttl <= 0 or marker not in self.markers:
                fields = self.hashes.setdefault(key, {})
                for field, amount in zip(self._FIELDS, (usd, tokens, requests, unpriced)):
                    fields[field] = fields.get(field, 0) + amount
                if ttl > 0:
                    self.expiries[key] = ttl
                else:
                    self.expiries.pop(key, None)
                # Written after the increments, not claimed before them: an increment that
                # errors must not leave a marker that would skip the retry.
                if marker_ttl > 0:
                    self.markers[marker] = marker_ttl
            totals = self.hashes.get(key, {})
            rows.append([self._out(str(totals.get(field, 0))) for field in self._FIELDS])
        return rows


class TestRedisStore:
    """A counter several workers share, without a Redis dependency."""

    async def test_an_absent_hash_reads_as_zero(self):
        assert (await RedisSpendStore(FakeRedis()).get_many(['k']))['k'] == Spent()

    @pytest.mark.parametrize('bytes_keys', [False, True])
    async def test_a_round_trip_keeps_the_exact_amount(self, bytes_keys: bool):
        client = FakeRedis(bytes_keys=bytes_keys)
        store = RedisSpendStore(client)

        added = (
            await store.add_many([SpendEntry(key='k', usd=Decimal('0.000123456'), tokens=7, requests=1, unpriced=1)])
        )['k']
        assert added == Spent(usd=Decimal('0.000123456'), tokens=7, requests=1, unpriced_requests=1)
        assert (await store.get_many(['k']))['k'] == added

    async def test_repeated_adds_do_not_drift(self):
        """A price with a fractional sub-unit, since a whole one cannot detect rounding at all.

        Float accumulation of this price already drifts by the 7th add, so 1000 is ample.
        """
        store = RedisSpendStore(FakeRedis())
        price = Decimal('0.000000675')  # a cheap model's real per-request cost
        for _ in range(1000):
            await store.add_many([SpendEntry(key='k', usd=price, requests=1)])

        assert (await store.get_many(['k']))['k'].usd == price * 1000

    async def test_a_ttl_is_applied_and_the_key_is_namespaced(self):
        client = FakeRedis()
        store = RedisSpendStore(client, prefix='acme')
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=2))])

        assert client.expiries == {'{acme}:k': 7200}

    async def test_every_key_carries_the_prefix_as_a_hash_tag(self):
        """A cluster hashes a tagged key by the tag alone, which is what puts a store's keys in one slot.

        Untagged, a day and a month window land in different slots and the script that
        applies them together is refused with `CROSSSLOT`.
        """
        client = FakeRedis()
        store = RedisSpendStore(client, prefix='acme')
        await store.add_many(
            [
                SpendEntry(key='b|day|*|2026-08-04', requests=1, token='r1'),
                SpendEntry(key='b|month|*|2026-08', requests=1, token='r1'),
            ]
        )

        assert set(client.hashes) == {'{acme}:b|day|*|2026-08-04', '{acme}:b|month|*|2026-08'}
        assert all(marker.startswith('{acme}:|dedup|') for marker in client.markers)

    @pytest.mark.parametrize('prefix', ['{acme}', ''])
    def test_a_prefix_that_would_break_the_hash_tag_is_refused(self, prefix: str):
        """A brace moves the tag; an empty prefix leaves `{}`, which is not a tag at all.

        Redis Cluster reads `{}` as no tag and hashes the whole key, so two windows land in
        different slots and the script that applies them together is refused.
        """
        with pytest.raises(UserError, match='must be non-empty and must not contain braces'):
            RedisSpendStore(FakeRedis(), prefix=prefix)

    async def test_a_response_is_one_round_trip_and_one_unit_of_work(self):
        """Split across commands, a failure between them leaves a window holding part of a response."""
        client = FakeRedis()
        await RedisSpendStore(client).add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1)])

        assert len(client.calls) == 1
        assert 'HINCRBY' in client.calls[0]
        assert 'EXPIRE' in client.calls[0]

    async def test_every_window_of_a_response_is_one_script(self):
        """The point of `add_many`: a failure cannot leave the day counted and the month not."""
        client = FakeRedis()
        totals = await RedisSpendStore(client).add_many(
            [
                SpendEntry(key='day', usd=Decimal('1'), tokens=5, requests=1, ttl=timedelta(hours=48)),
                SpendEntry(key='month', usd=Decimal('1'), tokens=5, requests=1, ttl=timedelta(days=62)),
            ]
        )

        assert len(client.calls) == 1
        assert totals == {
            'day': Spent(usd=Decimal('1'), tokens=5, requests=1),
            'month': Spent(usd=Decimal('1'), tokens=5, requests=1),
        }
        assert client.expiries == {
            '{pydantic-ai-harness:spend}:day': 172_800,
            '{pydantic-ai-harness:spend}:month': 5_356_800,
        }

    async def test_nothing_to_apply_is_not_a_round_trip(self):
        client = FakeRedis()

        assert await RedisSpendStore(client).add_many([]) == {}
        assert client.calls == []

    async def test_a_total_past_lua_s_exact_integer_range_stays_exact(self):
        """The counters are read back as strings, so nothing in the path is a double.

        Redis stores them exactly whatever happens: `HINCRBY` is 64-bit integer
        arithmetic and the increment arrives as a string. It is the *reply* that would
        round, once a Lua number holds it.
        """
        client = FakeRedis()
        client.hashes['{pydantic-ai-harness:spend}:k'] = {'usd_nanos': 2**53, 'tokens': 0, 'requests': 0, 'unpriced': 0}
        store = RedisSpendStore(client)

        added = (await store.add_many([SpendEntry(key='k', usd=Decimal('0.000000001'), requests=1)]))['k']

        assert added.usd == Decimal('9007199.254740993')
        assert (await store.get_many(['k']))['k'].usd == Decimal('9007199.254740993')

    async def test_a_repeated_token_is_applied_once(self):
        """A durable engine re-executing the accrual hands back the same response."""
        store = RedisSpendStore(FakeRedis())
        entry = SpendEntry(key='k', usd=Decimal('1'), tokens=5, requests=1, token='resp-1')

        first = await store.add_many([entry])
        second = await store.add_many([entry])

        assert first == second == {'k': Spent(usd=Decimal('1'), tokens=5, requests=1)}

    async def test_a_different_token_is_applied(self):
        """The marker is per response, not a lock on the key."""
        store = RedisSpendStore(FakeRedis())

        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')])
        totals = await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-2')])

        assert totals == {'k': Spent(usd=Decimal('2'), requests=2)}

    async def test_a_token_is_scoped_to_its_window(self):
        """One response reaches several windows, so a marker one window claimed cannot cover another."""
        store = RedisSpendStore(FakeRedis())

        await store.add_many([SpendEntry(key='day', usd=Decimal('1'), requests=1, token='resp-1')])
        totals = await store.add_many([SpendEntry(key='month', usd=Decimal('1'), requests=1, token='resp-1')])

        assert totals == {'month': Spent(usd=Decimal('1'), requests=1)}

    async def test_a_marker_is_held_no_longer_than_its_counter(self):
        """A marker outliving its window would skip a replay against a counter that rolled over,
        and the window would read as zero rather than as the response it should hold."""
        client = FakeRedis()
        store = RedisSpendStore(client, dedup_retain=timedelta(hours=24))

        await store.add_many([SpendEntry(key='k', requests=1, ttl=timedelta(hours=1), token='resp-1')])

        assert set(client.markers.values()) == {3600}
        assert client.expiries == {'{pydantic-ai-harness:spend}:k': 3600}

    async def test_dedup_can_be_turned_off(self):
        """A deployment that would rather not hold a marker per response can say so."""
        store = RedisSpendStore(FakeRedis(), dedup_retain=None)
        entry = SpendEntry(key='k', usd=Decimal('1'), requests=1, token='resp-1')

        await store.add_many([entry])
        totals = await store.add_many([entry])

        assert totals == {'k': Spent(usd=Decimal('2'), requests=2)}

    async def test_an_entry_with_no_token_is_always_applied(self):
        """A reconciler posting the same correction twice means it twice."""
        store = RedisSpendStore(FakeRedis())
        entry = SpendEntry(key='k', usd=Decimal('-1'))

        await store.add_many([entry])
        totals = await store.add_many([entry])

        assert totals == {'k': Spent(usd=Decimal('-2'))}

    async def test_a_counter_written_before_the_hash_tag_is_still_read(self):
        """Nothing an upgrade strands: the old key is read when the tagged one is absent."""
        client = FakeRedis()
        client.hashes['pydantic-ai-harness:spend:k'] = {'usd_nanos': 3_000_000_000, 'tokens': 8, 'requests': 2}

        assert (await RedisSpendStore(client).get_many(['k']))['k'] == Spent(usd=Decimal('3'), tokens=8, requests=2)

    async def test_a_counter_written_before_the_hash_tag_is_added_to_the_one_after_it(self):
        """The old name is read alongside the new one, so an upgrade counts both."""
        client = FakeRedis()
        client.hashes['pydantic-ai-harness:spend:k'] = {'usd_nanos': 3_000_000_000, 'tokens': 8, 'requests': 2}
        store = RedisSpendStore(client)

        totals = await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1)])

        assert totals == {'k': Spent(usd=Decimal('4'), tokens=9, requests=3)}
        assert (await store.get_many(['k']))['k'] == Spent(usd=Decimal('4'), tokens=9, requests=3)

    async def test_the_old_counter_is_never_added_twice(self):
        """Summed rather than moved, so repeating the read cannot repeat the amount."""
        client = FakeRedis()
        client.hashes['pydantic-ai-harness:spend:k'] = {'usd_nanos': 3_000_000_000, 'requests': 1}
        store = RedisSpendStore(client)

        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])
        totals = await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])

        assert totals == {'k': Spent(usd=Decimal('5'), requests=3)}

    async def test_a_write_to_the_old_name_after_the_new_one_exists_still_counts(self):
        """A rolling deploy leaves workers on an earlier release writing the old name for a while.

        Moving the old counter once would have read it before that write and never looked
        again, so the spend a still-running old worker recorded would be enforced against
        nothing.
        """
        client = FakeRedis()
        store = RedisSpendStore(client)
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])

        client.hashes['pydantic-ai-harness:spend:k'] = {'usd_nanos': 2_000_000_000, 'requests': 1}

        assert (await store.get_many(['k']))['k'] == Spent(usd=Decimal('3'), requests=2)
        totals = await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])
        assert totals == {'k': Spent(usd=Decimal('4'), requests=3)}

    async def test_one_key_twice_in_a_call_keeps_the_old_counter(self):
        """Two entries on one key report the running total, and neither loses the old name."""
        client = FakeRedis()
        client.hashes['pydantic-ai-harness:spend:k'] = {'usd_nanos': 3_000_000_000, 'requests': 1}
        store = RedisSpendStore(client)

        totals = await store.add_many(
            [
                SpendEntry(key='k', usd=Decimal('1'), requests=1),
                SpendEntry(key='k', usd=Decimal('1'), requests=1),
            ]
        )

        assert totals == {'k': Spent(usd=Decimal('5'), requests=3)}

    async def test_two_keys_that_would_share_a_marker_are_both_applied(self):
        """A key and a token joined on a separator collide; length-prefixed they cannot.

        `key='a|b'` with `token='c'` and `key='a'` with `token='b|c'` are different
        responses against different windows, and the second was dropped as a replay.
        """
        store = RedisSpendStore(FakeRedis())

        await store.add_many([SpendEntry(key='a|b', usd=Decimal('1'), requests=1, token='c')])
        totals = await store.add_many([SpendEntry(key='a', usd=Decimal('1'), requests=1, token='b|c')])

        assert totals == {'a': Spent(usd=Decimal('1'), requests=1)}

    @pytest.mark.parametrize(
        ('retain', 'expected'),
        [
            (timedelta(milliseconds=500), 1),
            (timedelta(seconds=1), 1),
            (timedelta(seconds=90), 90),
            # Rounding on `total_seconds()` truncated the remainder to milliseconds before
            # taking the ceiling, so a horizon with a finer tail expired early.
            (timedelta(seconds=1, microseconds=1), 2),
            (timedelta(seconds=2, microseconds=999), 3),
        ],
    )
    async def test_a_horizon_is_rounded_up_never_down(self, retain: timedelta, expected: int):
        """`EXPIRE` takes seconds and the script reads zero as "keep"; rounding down would never expire."""
        client = FakeRedis()
        await RedisSpendStore(client).add_many(
            [SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=retain)]
        )

        assert client.expiries == {'{pydantic-ai-harness:spend}:k': expected}

    async def test_moving_a_budget_to_forever_clears_the_old_horizon(self):
        """`HINCRBY` leaves an expiry in place, so skipping `EXPIRE` is not the same as no expiry.

        A counter written under a finite `retain` and then reconfigured to `'forever'` kept
        expiring on the horizon nothing in the configuration mentions any more, handing the
        ceiling back on a schedule. `InMemorySpendStore` drops the expiry on the next write;
        this is the same behavior.
        """
        client = FakeRedis()
        store = RedisSpendStore(client)
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=timedelta(hours=1))])
        assert client.expiries == {'{pydantic-ai-harness:spend}:k': 3600}

        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), tokens=1, requests=1, ttl=None)])

        assert client.expiries == {}
        assert 'PERSIST' in client.calls[-1]

    async def test_it_drives_the_gate(self):
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('0.02'), window='day')],
            store=RedisSpendStore(FakeRedis()),
            price=lambda r: Decimal('0.01'),
        )
        agent = _agent(guard)

        await agent.run('hi')
        await agent.run('hi')
        with pytest.raises(SpendLimitExceeded):
            await agent.run('hi')

    async def test_a_budget_named_for_the_marker_sentinel_still_counts(self):
        """A marker's name starts with the separator, which no budget key can.

        `store_key` is `name|window|scope|bucket` and `Budget.name` is refused empty, so a
        budget key never begins with one. That is what keeps counters and markers from naming
        each other in the namespace they share, and it means no configuration is off limits.
        """
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('10'), window='day', name='dedup')],
            store=RedisSpendStore(FakeRedis()),
            price=lambda r: Decimal('1'),
        )

        await _record(guard)

        spent = (await guard.status())[0].spent
        assert (spent.usd, spent.requests) == (Decimal('1'), 1)

    async def test_a_marker_cannot_be_named_by_a_budget_key(self):
        """The separator prefix, asserted on the names themselves rather than on a symptom."""
        client = FakeRedis()
        store = RedisSpendStore(client)

        await store.add_many([SpendEntry(key='dedup|1:a|1:b', usd=Decimal('1'), requests=1, token='t')])

        counters = [name for name in client.hashes]
        markers = list(client.markers)
        assert counters == ['{pydantic-ai-harness:spend}:dedup|1:a|1:b']
        assert markers == ['{pydantic-ai-harness:spend}:|dedup|13:dedup|1:a|1:b|1:t']
        assert not set(counters) & set(markers)

    async def test_an_application_s_own_decimal_precision_does_not_round_the_total(self):
        """The counter comes back exact, and merging the pre-hash-tag one must keep it that way."""
        client = FakeRedis()
        store = RedisSpendStore(client)
        client.hashes[f'{store.prefix}:k'] = {'usd_nanos': 1, 'requests': 1}

        with localcontext() as context:
            context.prec = 3
            added = await store.add_many([SpendEntry(key='k', usd=Decimal('0.000123456'), requests=1)])
            read = await store.get_many(['k'])

        assert added['k'].usd == Decimal('0.000123457')
        assert read['k'].usd == Decimal('0.000123457')


class _LegacyStore:
    """A store written against the released `SpendStore`: one key per call, and no token."""

    def __init__(self) -> None:
        self.writes: list[str] = []
        self._counters = InMemorySpendStore()

    async def get(self, key: str) -> Spent:
        return (await self._counters.get_many([key]))[key]

    async def add(
        self,
        key: str,
        *,
        usd: Decimal,
        tokens: int,
        requests: int,
        unpriced: int,
        ttl: timedelta | None,
    ) -> Spent:
        self.writes.append(key)
        entry = SpendEntry(key=key, usd=usd, tokens=tokens, requests=requests, unpriced=unpriced, ttl=ttl)
        return (await self._counters.add_many([entry]))[key]


class TestBatchAccrual:
    """One response reaches every window it counts against as one unit of work."""

    async def test_every_window_is_one_call(self):
        """Applied one at a time, a failure between them left the day counted and the month not."""
        calls: list[Sequence[str]] = []

        class Counting(InMemorySpendStore):
            async def add_many(self, entries: Sequence[SpendEntry]) -> Mapping[str, Spent]:
                calls.append([entry.key for entry in entries])
                return await super().add_many(entries)

        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('100'), window='day'), Budget(usd=Decimal('500'), window='month')],
            store=Counting(),
            price=lambda r: Decimal('1'),
        )
        await _record(guard)

        assert [len(keys) for keys in calls] == [2]
        assert [status.spent.usd for status in await guard.status()] == [Decimal('1'), Decimal('1')]

    async def test_windows_sharing_a_counter_are_one_entry(self):
        """A USD and a token ceiling on one window still add the response once."""
        calls: list[Sequence[str]] = []

        class Counting(InMemorySpendStore):
            async def add_many(self, entries: Sequence[SpendEntry]) -> Mapping[str, Spent]:
                calls.append([entry.key for entry in entries])
                return await super().add_many(entries)

        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('10'), window='day'), Budget(tokens=99_999, window='day')],
            store=Counting(),
            price=lambda r: Decimal('1'),
        )
        await _record(guard)

        assert [len(keys) for keys in calls] == [1]
        assert (await guard.status())[0].spent.usd == Decimal('1')


class TestIdempotentAccrual:
    """A durable engine re-executes the hooks around a response it already holds."""

    async def test_a_response_from_a_different_run_is_not_deduplicated(self):
        """The run identity prevents equal provider responses in separate runs from colliding."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        response = _response(provider_response_id='resp-1')

        await _record(guard, ctx=_run_ctx(run_id='first'), response=response)
        await _record(guard, ctx=_run_ctx(run_id='second'), response=response)

        assert (await guard.status())[0].spent == Spent(usd=Decimal('2'), tokens=2200, requests=2)

    async def test_the_same_response_position_needs_a_stable_run_id(self):
        """The run identity is part of the token whether or not the provider reports an id.

        `_agent_graph.resolve_run_id` honours a `run_id` the caller passes, which is how a
        replayed accrual stays idempotent. A fresh id is a different response as far as the
        token can tell, which prevents equal responses from separate runs colliding.
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        response = _response()

        await _record(guard, ctx=_run_ctx(run_id='same'), response=response)
        await _record(guard, ctx=_run_ctx(run_id='same'), response=response)
        await _record(guard, ctx=_run_ctx(run_id='other'), response=response)

        assert (await guard.status())[0].spent == Spent(usd=Decimal('2'), tokens=2200, requests=2)

    async def test_an_empty_provider_response_id_is_not_an_identity(self):
        """`ChatCompletion.id` is a plain required `str`, so a server can answer `""`.

        Read for presence rather than truth, every response from that provider names the
        same token and everything after the first is dropped as a replay of it -- the brake
        releasing late, which is the direction this capability exists to avoid. Core reads
        the same field for truth (`models/_continuation.py`, `models/openai/_chat_model.py`).
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        for step in range(3):
            await _record(guard, ctx=_run_ctx(run_step=step), response=_response(provider_response_id=''))

        assert (await guard.status())[0].spent.requests == 3

    async def test_a_provider_that_repeats_one_id_does_not_collapse_its_responses(self):
        """The response digest and run step mean a broken id does not stand alone.

        A server returning a constant `id` would otherwise have everything after the first
        response dropped as a replay of it, which is spend the ceiling never sees. A genuine
        replay retains the response's run position and therefore retains the same token.
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        for step in range(3):
            await _record(guard, ctx=_run_ctx(run_step=step), response=_response(provider_response_id='resp-const'))

        assert (await guard.status())[0].spent.requests == 3

    async def test_non_serializable_metadata_does_not_prevent_accrual(self):
        """Provider bookkeeping is not part of the replay identity."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        response = _response(provider_response_id='resp-1')
        response.metadata = {'sentinel': object()}
        response.provider_details = {'sentinel': object()}

        await _record(guard, response=response)

        assert (await guard.status())[0].spent.requests == 1

    async def test_different_content_at_the_same_position_is_not_deduplicated(self):
        """A repeated provider id does not hide a genuinely different response."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        await _record(guard, response=_response(provider_response_id='resp-1'))
        changed = _response(provider_response_id='resp-1')
        changed.parts = [TextPart(content='different')]
        await _record(guard, response=changed)

        assert (await guard.status())[0].spent.requests == 2

    async def test_scope_drift_reports_the_durable_execution_requirement(self):
        """A replayed accrual can carry totals keyed by the original scope."""

        class ReplayedAccrual(SpendLimits[str]):
            async def _accrue(self, entries: list[SpendEntry]) -> Mapping[str, Spent]:
                del entries
                return {'tenant|3:day|10:2026-07-26|8:original': Spent(requests=1)}

        guard = ReplayedAccrual(
            budgets=[Budget(window='day', name='tenant', scope=lambda ctx: ctx.deps)],
            price=lambda r: Decimal('1'),
        )

        with pytest.raises(UserError, match='returned a different value on replay'):
            await _record(guard, ctx=_run_ctx(deps='changed'))

    async def test_two_responses_of_one_run_both_count(self):
        """The marker identifies a response, so it must not swallow the next one."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        await _record(guard, response=_response(provider_response_id='resp-1'))
        await _record(guard, response=_response(provider_response_id='resp-2'))

        assert (await guard.status())[0].spent.requests == 2

    async def test_two_responses_that_would_share_a_token_both_count(self):
        """A provider name and a response id joined on a separator can collide.

        `provider_name='a|b'` with id `'c'` and `provider_name='a'` with id `'b|c'` named
        the same response, so the second one's spend was dropped as a replay of the first.
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        await _record(guard, response=_response(provider_name='a|b', provider_response_id='c'))
        await _record(guard, response=_response(provider_name='a', provider_response_id='b|c'))

        assert (await guard.status())[0].spent.requests == 2

    async def test_the_same_id_from_two_providers_is_two_responses(self):
        """Nothing makes a provider's request id unique across providers."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        await _record(guard, response=_response(provider_name='openai', provider_response_id='1'))
        await _record(guard, response=_response(provider_name='anthropic', provider_response_id='1'))

        assert (await guard.status())[0].spent.requests == 2


def _usage_response(input_tokens: int, output_tokens: int, cost: Decimal | None = None) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content='ok')],
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens, cost=cost),
    )


def _rejecting_fallback(*, reject_all: bool = False, primary_cost: Decimal | None = None) -> FallbackModel:
    """A `FallbackModel` whose primary's response is rejected, and with `reject_all` its fallback's too."""

    def reject(response: ModelResponse) -> bool:
        return reject_all or response.model_name == 'gpt-4o-mini'

    return FallbackModel(
        FunctionModel(lambda messages, info: _usage_response(100, 10, primary_cost), model_name='gpt-4o-mini'),
        FunctionModel(lambda messages, info: _usage_response(20, 2), model_name='gpt-4o'),
        fallback_on=reject,
    )


def _reject_any(response: ModelResponse) -> bool:
    return True


def _attempt(
    model_name: str = 'gpt-4o-mini',
    *,
    input_tokens: int = 100,
    output_tokens: int = 10,
    at: datetime = _EPOCH,
    duration: timedelta = timedelta(seconds=1),
    error: str | None = None,
) -> ModelRequestAttempt:
    return ModelRequestAttempt(
        model_name=model_name,
        provider_name='openai',
        outcome='rejected',
        error=error,
        timestamp=at,
        duration=duration,
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


@dataclass
class _RecordingSpendLimits(SpendLimits[AgentDepsT]):
    """Records the model of each response it accrues, and whether it was accrued as a failed attempt."""

    accrued: list[tuple[str | None, bool]] = field(default_factory=list[tuple[str | None, bool]])

    async def _accrue_safely(
        self,
        ctx: RunContext[AgentDepsT],
        response: ModelResponse,
        token: Callable[[], str],
        boundaries: Sequence[tuple[ModelResponse, Callable[[], str]]] = (),
        *,
        failed_attempt: bool = False,
    ) -> Exception | None:
        self.accrued.append((response.model_name, failed_attempt))
        return await super()._accrue_safely(ctx, response, token, boundaries, failed_attempt=failed_attempt)


class TestFallbackAttempts:
    """A response a `FallbackModel` rejected was billed, though the agent never acted on it."""

    async def test_a_rejected_response_is_charged_alongside_the_answer(self):
        priced: list[str | None] = []

        def price(response: ModelResponse) -> Decimal:
            priced.append(response.model_name)
            return Decimal(response.usage.input_tokens) / 100

        guard = SpendLimits[None](budgets=[Budget(window='total')], price=price)
        result = await Agent(_rejecting_fallback(), deps_type=type(None), capabilities=[guard]).run('hi')

        assert result.output == 'ok'
        assert priced == ['gpt-4o-mini', 'gpt-4o']
        assert (await guard.status())[0].spent == Spent(usd=Decimal('1.2'), tokens=132, requests=2)
        assert result.usage.input_tokens + result.usage.output_tokens == 132

    async def test_an_event_says_whether_it_is_for_a_rejected_response(self):
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        ctx = _guard_ctx(guard)
        await _record(guard, ctx=ctx, response=replace(_response(), failed_attempts=[_attempt()]))

        buffer = ctx._event_stream_buffer  # pyright: ignore[reportPrivateUsage]
        assert buffer is not None
        events = [event for event in buffer if isinstance(event, SpendRecordedEvent)]
        assert [(event.model, event.failed_attempt) for event in events] == [('gpt-4o-mini', True), ('gpt-4.1', False)]

    async def test_an_attempt_without_a_price_uses_the_cost_core_calculated(self):
        """`price` declining falls through to the cost core put on the attempt, then to the registry."""
        guard = SpendLimits[None](budgets=[Budget(window='total')], price=_no_price)
        result = await Agent(
            _rejecting_fallback(primary_cost=Decimal('0.001')), deps_type=type(None), capabilities=[guard]
        ).run('hi')

        answer = result.all_messages()[-1]
        assert isinstance(answer, ModelResponse)
        spent = (await guard.status())[0].spent
        assert spent.usd == Decimal('0.001') + answer.cost().total_price
        assert spent.unpriced_requests == 0

    @pytest.mark.parametrize('model_cost', [Decimal('-1'), Decimal('NaN'), Decimal('Infinity')])
    async def test_an_attempt_cost_that_is_not_a_valid_amount_is_not_trusted(self, model_cost: Decimal):
        """Core keeps a cost the model set itself, so one that would credit or poison a budget falls to the registry.

        The registry cannot price the attempt here, so it is recorded as unpriced rather than at the model's figure.
        """
        guard = SpendLimits[None](budgets=[Budget(window='total')])
        result = await Agent(
            _rejecting_fallback(primary_cost=model_cost), deps_type=type(None), capabilities=[guard]
        ).run('hi')

        answer = result.all_messages()[-1]
        assert isinstance(answer, ModelResponse)
        assert (await guard.status())[0].spent == Spent(
            usd=answer.cost().total_price, tokens=132, requests=2, unpriced_requests=1
        )

    async def test_every_rejected_response_is_charged_when_every_model_fails(self):
        """An attempt that raised before the provider answered carries no usage and is not charged."""

        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(status_code=503, model_name='down')

        model = FallbackModel(
            FunctionModel(unavailable, model_name='down'),
            FunctionModel(lambda messages, info: _usage_response(100, 10), model_name='gpt-4o-mini'),
            FunctionModel(lambda messages, info: _usage_response(20, 2), model_name='gpt-4o'),
            fallback_on=[ModelHTTPError, _reject_any],
        )
        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens))

        with pytest.raises(FallbackExceptionGroup):
            await Agent(model, deps_type=type(None), capabilities=[guard]).run('hi')

        assert (await guard.status())[0].spent == Spent(usd=Decimal('120'), tokens=132, requests=2)

    async def test_a_nested_rejection_is_charged_when_an_outer_fallback_recovers_from_the_inner_error(self):
        """The inner `FallbackModel`'s rejected response rides on the error it raises, which only the outer one falls back on."""

        def reject(response: ModelResponse) -> bool:
            return response.model_name == 'gpt-4o-mini'

        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(status_code=503, model_name='down')

        inner = FallbackModel(
            FunctionModel(lambda messages, info: _usage_response(100, 10), model_name='gpt-4o-mini'),
            FunctionModel(unavailable, model_name='down'),
            fallback_on=reject,
        )
        model = FallbackModel(
            inner,
            FunctionModel(lambda messages, info: _usage_response(20, 2), model_name='gpt-4o'),
            fallback_on=ModelHTTPError,
        )
        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens))

        await Agent(model, deps_type=type(None), capabilities=[guard]).run('hi')

        assert (await guard.status())[0].spent == Spent(usd=Decimal('120'), tokens=132, requests=2)

    @pytest.mark.parametrize('reject_all', [False, True])
    async def test_model_fallback_is_charged_like_fallback_model(self, reject_all: bool):
        """The `ModelFallback` capability bills the same chain to the same budget as `FallbackModel` does."""

        def reject(response: ModelResponse) -> bool:
            return reject_all or response.model_name == 'gpt-4o-mini'

        def chain() -> list[FunctionModel]:
            return [
                FunctionModel(lambda messages, info: _usage_response(100, 10), model_name='gpt-4o-mini'),
                FunctionModel(lambda messages, info: _usage_response(20, 2), model_name='gpt-4o'),
            ]

        spent: list[Spent] = []
        recorded: list[list[tuple[str | None, bool]]] = []
        for use_capability in (False, True):
            accrued: list[tuple[str | None, bool]] = []
            recorded.append(accrued)
            # An event listener would make the request streamed, where response handlers don't apply, so the
            # accruals are recorded where `SpendRecordedEvent.failed_attempt` comes from.
            guard = _RecordingSpendLimits[None](
                budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens), accrued=accrued
            )
            first, second = chain()
            if use_capability:
                agent = Agent(
                    first, deps_type=type(None), capabilities=[guard, ModelFallback(second, fallback_on=reject)]
                )
            else:
                agent = Agent(
                    FallbackModel(first, second, fallback_on=reject), deps_type=type(None), capabilities=[guard]
                )
            if reject_all:
                with pytest.raises(FallbackExceptionGroup):
                    await agent.run('hi')
            else:
                await agent.run('hi')
            spent.append((await guard.status())[0].spent)

        assert spent[0] == spent[1] == Spent(usd=Decimal('120'), tokens=132, requests=2)
        # A response either one rejected is reported as a failed attempt, not as the answer.
        assert recorded[0] == recorded[1] == [('gpt-4o-mini', True), ('gpt-4o', reject_all)]

    @pytest.mark.parametrize('moved_on_by', ['FallbackModel', 'ModelFallback'])
    async def test_a_streamed_attempt_billed_before_it_failed_is_charged_once(self, moved_on_by: str):
        """A stream that failed before its first event, after the provider reported usage, is charged once.

        Not a VCR test: a provider reporting usage on opening a stream and then failing before any output depends on
        its load, so it can't be recorded on demand.
        """

        async def answer_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'ok'

        def answer() -> FunctionModel:
            return FunctionModel(stream_function=answer_stream, model_name='gpt-4o')

        async def consume(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for _ in events:
                pass

        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens))
        if moved_on_by == 'FallbackModel':
            agent = Agent(
                FallbackModel(BilledThenFailsModel(answer()), answer()), deps_type=type(None), capabilities=[guard]
            )
        else:
            agent = Agent(
                BilledThenFailsModel(answer()), deps_type=type(None), capabilities=[guard, ModelFallback(answer())]
            )
        result = await agent.run('hi', event_stream_handler=consume)

        billed = result.response.usage.input_tokens
        assert (await guard.status())[0].spent == Spent(
            usd=Decimal(100 + billed), tokens=result.usage.total_tokens, requests=2
        )
        assert result.usage.input_tokens == 100 + billed

    async def test_a_capability_rejection_is_charged_once_when_a_later_attempt_is_recovered(self):
        """The response a recovery returns carries the rejected attempt, which was already charged as billed."""
        calls: list[int] = []

        def billed_then_failing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(1)
            if len(calls) == 1:
                return _usage_response(100, 10)
            raise ModelHTTPError(status_code=503, model_name='down')

        class RejectThenRecover(AbstractCapability[None]):
            async def after_model_request(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
            ) -> ModelResponse:
                if response.text == 'ok':
                    raise RetryModelRequest()
                return response

            async def on_model_request_error(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
            ) -> ModelResponse:
                return ModelResponse(parts=[TextPart('recovered')])

        accrued: list[tuple[str | None, bool]] = []
        guard = _RecordingSpendLimits[None](
            budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens), accrued=accrued
        )
        agent = Agent(
            FunctionModel(billed_then_failing, model_name='gpt-4o-mini'),
            deps_type=type(None),
            capabilities=[guard, RejectThenRecover()],
        )
        result = await agent.run('hi')

        assert result.output == 'recovered'
        assert accrued == [('gpt-4o-mini', True)]
        assert (await guard.status())[0].spent == Spent(usd=Decimal('100'), tokens=110, requests=1)
        assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.requests) == (100, 10, 1)

    async def test_rejected_responses_are_charged_when_an_outer_hook_recovers(self):
        """Recovery by a capability outside `SpendLimits` hides the group from the wrapper, not the charge."""

        class Recover(AbstractCapability[None]):
            async def on_model_request_error(
                self, ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
            ) -> ModelResponse:
                return ModelResponse(parts=[TextPart(content='recovered')])

        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        result = await Agent(
            _rejecting_fallback(reject_all=True), deps_type=type(None), capabilities=[Recover(), guard]
        ).run('hi')

        assert result.output == 'recovered'
        assert (await guard.status())[0].spent == Spent(usd=Decimal('2'), tokens=132, requests=2)

    async def test_two_spend_limits_each_charge_the_rejected_responses_once(self):
        first = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal('1'), id='first')
        second = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal('1'), id='second')

        with pytest.raises(FallbackExceptionGroup):
            await Agent(_rejecting_fallback(reject_all=True), deps_type=type(None), capabilities=[first, second]).run(
                'hi'
            )

        for guard in (first, second):
            assert (await guard.status())[0].spent == Spent(usd=Decimal('2'), tokens=132, requests=2)

    async def test_a_nested_fallback_model_charges_each_attempt_once(self):
        """The outer model records the inner one's attempts once, beside an unbilled attempt for the inner model."""
        model = FallbackModel(
            _rejecting_fallback(reject_all=True),
            FunctionModel(lambda messages, info: _usage_response(1, 1), model_name='gpt-4.1'),
            fallback_on=(FallbackExceptionGroup,),
        )
        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        result = await Agent(model, deps_type=type(None), capabilities=[guard]).run('hi')

        answer = result.all_messages()[-1]
        assert isinstance(answer, ModelResponse)
        assert [attempt.usage is not None for attempt in answer.failed_attempts or []] == [True, True, False]
        assert (await guard.status())[0].spent == Spent(usd=Decimal('3'), tokens=134, requests=3)

    async def test_an_error_that_is_not_a_fallback_group_charges_nothing(self):
        def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise RuntimeError('broken')

        guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        with pytest.raises(RuntimeError, match='broken'):
            await Agent(FunctionModel(broken), deps_type=type(None), capabilities=[guard]).run('hi')

        assert (await guard.status())[0].spent == Spent()

    async def test_a_pricing_error_does_not_outrank_the_group(self):
        """The request's own failure is what the run reports; the attempts are still recorded."""

        def price(response: ModelResponse) -> Decimal:
            raise ValueError('no rate card')

        guard = SpendLimits[None](budgets=[Budget(window='total')], price=price)

        with pytest.raises(FallbackExceptionGroup):
            await Agent(_rejecting_fallback(reject_all=True), deps_type=type(None), capabilities=[guard]).run('hi')

        assert (await guard.status())[0].spent == Spent(tokens=132, requests=2, unpriced_requests=2)

    async def test_a_replayed_attempt_is_charged_once(self):
        """An attempt's token comes from its response's, so a replay accrues neither twice.

        The attempts' timestamps and durations are read from the local clock, and their error text
        can carry a provider request id, so a re-executed request records different ones; they are
        not part of the replay identity.
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        answer = _response(provider_response_id='resp-1')

        for offset in range(2):
            replayed = replace(
                answer,
                failed_attempts=[
                    _attempt(
                        at=_EPOCH + timedelta(minutes=offset),
                        duration=timedelta(seconds=offset + 1),
                        error=f'rejected (request req-{offset})',
                    ),
                    _attempt(at=_EPOCH + timedelta(minutes=offset), duration=timedelta(seconds=offset + 1)),
                ],
            )
            await _record(guard, response=replayed)

        assert (await guard.status())[0].spent == Spent(usd=Decimal('3'), tokens=1320, requests=3)

    async def test_a_replayed_response_with_a_new_request_timing_is_charged_once(self):
        """A response's `request_timestamp` and `duration` are read from the local clock, so a replay records new ones.

        They aren't part of the replay identity, like its `timestamp`.
        """
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))
        answer = _response(provider_response_id='resp-1')

        for offset in range(2):
            replayed = replace(
                answer,
                request_timestamp=_EPOCH + timedelta(minutes=offset),
                duration=timedelta(seconds=offset + 1),
            )
            await _record(guard, response=replayed)

        assert (await guard.status())[0].spent.requests == 1

    async def test_a_replayed_unanswered_attempt_is_charged_once(self):
        """With no response to anchor them, attempts are identified by run position and content."""
        guard = SpendLimits(budgets=[Budget(window='total')], price=lambda r: Decimal('1'))

        async def fail(ctx: RunContext[Any], attempts: Sequence[ModelRequestAttempt]) -> None:
            request_context: Any = _UsageRequestContext()

            async def handler(request_context: Any) -> ModelResponse:
                request_context._usage_attempts = tuple(attempts)
                raise RuntimeError('every model failed')

            with pytest.raises(RuntimeError):
                await guard.wrap_model_request(_guard_ctx(guard, ctx), request_context=request_context, handler=handler)

        await fail(_run_ctx(), [_attempt(), _attempt('gpt-4o', at=_EPOCH + timedelta(minutes=1))])
        assert (await guard.status())[0].spent.requests == 2

        await fail(_run_ctx(), [_attempt(duration=timedelta(seconds=9), error='request req-2'), _attempt('gpt-4o')])
        assert (await guard.status())[0].spent.requests == 2

        await fail(_run_ctx(run_step=1), [_attempt(), _attempt('gpt-4o')])
        await fail(_run_ctx(), [_attempt(input_tokens=5)])
        assert (await guard.status())[0].spent.requests == 5


class _Journal(JournalCallableOperationBackend[None]):
    """Replay recorded durable units by name and occurrence, the way Temporal and DBOS do.

    With `journal_capabilities=False` the capability operations are not recorded, so a
    replayed accrual reaches the store again and only its token can recognise it.
    """

    def __init__(self, *, journal_capabilities: bool = True) -> None:
        super().__init__(
            agent_name='journal', config=RoleBasedOperationConfig(model=None, event=None, capability=None, tool=None)
        )
        self.journal_capabilities = journal_capabilities
        self.results: dict[tuple[str, int], object] = {}
        self.occurrences: dict[str, int] = {}

    async def execute(
        self,
        *,
        operation_id: object,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        occurrence = self.occurrences.get(name, 0)
        self.occurrences[name] = occurrence + 1
        if not self.journal_capabilities and '__capability__' in name:
            return await body()
        key = (name, occurrence)
        if key not in self.results:
            self.results[key] = await body()
        return self.results[key]

    def replay(self) -> None:
        """Start the run over from the beginning of the journal, as recovery does."""
        self.occurrences.clear()


class _JournalDurability(BaseDurabilityCapability[None]):
    engine_spec = DurabilityEngineSpec(
        engine_name='journal', durable_unit_noun='step', durable_container_noun='journal', codec=JSON_CODEC
    )

    def __init__(self, journal: _Journal) -> None:
        super().__init__()
        self.journal = journal

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> _Journal:
        return self.journal


class _CountingStore(InMemorySpendStore):
    """Count the accruals that reach the store, as opposed to the ones a journal replays."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[tuple[SpendEntry, ...]] = []

    async def add_many(self, entries: Sequence[SpendEntry]) -> Mapping[str, Spent]:
        self.batches.append(tuple(entries))
        return await super().add_many(entries)


def _segment(
    content: str, *, tokens: tuple[int, int], cost: str, suspended: bool, response_id: str | None
) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content)],
        model_name='scripted',
        state='suspended' if suspended else 'complete',
        provider_response_id=response_id,
        usage=RequestUsage(input_tokens=tokens[0], output_tokens=tokens[1], cost=Decimal(cost)),
    )


def _paused_then_finished(*, response_ids: bool = True, fail_between: bool = False) -> list[ModelResponse | Exception]:
    """An Anthropic `pause_turn` style chain: two separately billed segments merged into one turn.

    With `fail_between`, the request continuing the first segment fails once before it succeeds.
    """
    first = _segment('A', tokens=(7, 3), cost='0.010', suspended=True, response_id='a' if response_ids else None)
    second = _segment('B', tokens=(8, 3), cost='0.011', suspended=False, response_id='b' if response_ids else None)
    return [first, RuntimeError('continuation failed'), second] if fail_between else [first, second]


def _billed_cost(response: ModelResponse) -> Decimal | None:
    return response.usage.cost


def _failing_chains() -> dict[str, tuple[list[ModelResponse | Exception], list[list[tuple[int, Decimal]]], Spent]]:
    """Chains whose continuation fails once: the script, the store writes across both attempts, and the total.

    `three-segments` fails after a boundary was already accrued. `background-job` polls one job id
    and fails between two polls that carry no usage, so only the final poll adds to the first write.
    """
    failed = RuntimeError('continuation failed')
    return {
        'pause-turn': (
            _paused_then_finished(fail_between=True),
            [[(10, Decimal('0.010'))], [(11, Decimal('0.011'))]],
            Spent(usd=Decimal('0.021'), tokens=21, requests=1),
        ),
        'three-segments': (
            [
                _segment('A', tokens=(7, 3), cost='0.010', suspended=True, response_id='a'),
                _segment('B', tokens=(8, 3), cost='0.011', suspended=True, response_id='b'),
                failed,
                _segment('C', tokens=(4, 1), cost='0.005', suspended=False, response_id='c'),
            ],
            [[(10, Decimal('0.010'))], [(11, Decimal('0.011'))], [(5, Decimal('0.005'))]],
            Spent(usd=Decimal('0.026'), tokens=26, requests=1),
        ),
        'background-job': (
            [
                _segment('', tokens=(0, 0), cost='0', suspended=True, response_id='job'),
                failed,
                _segment('', tokens=(0, 0), cost='0', suspended=True, response_id='job'),
                _segment('done', tokens=(40, 2), cost='0.05', suspended=False, response_id='job'),
            ],
            [[(0, Decimal('0'))], [(42, Decimal('0.05'))]],
            Spent(usd=Decimal('0.05'), tokens=42, requests=1),
        ),
    }


class TestContinuationAccrual:
    """A continuation chain is merged into one response but billed segment by segment."""

    @pytest.mark.parametrize('chain', ['pause-turn', 'three-segments', 'background-job'])
    async def test_a_durable_retry_accrues_the_continuation_it_newly_billed(self, chain: str):
        """The segments charged before a failure are replayed on retry, and only the rest is billed.

        Regression test for https://github.com/pydantic/pydantic-ai/issues/9935: the retry accrued
        the merged response at the journal position the failed attempt had recorded for the
        segments it completed, so the journal replayed that record and the segments the retry
        billed never reached the store.
        """
        responses, batches, spent = _failing_chains()[chain]
        provider_calls = len(responses)
        journal = _Journal()
        store = _CountingStore()
        model = ScriptedContinuationModel(responses=responses)
        limits = SpendLimits[None](budgets=[Budget(window='total')], store=store, price=_billed_cost)
        agent = Agent(model, name='journal', deps_type=type(None), capabilities=[_JournalDurability(journal), limits])

        with pytest.raises(RuntimeError, match='continuation failed'):
            await agent.run('go', run_id='same-durable-task')
        journal.replay()
        usage = RunUsage()
        await agent.run('go', run_id='same-durable-task', usage=usage)

        assert model.request_calls == provider_calls
        assert (usage.total_tokens, usage.cost) == (spent.tokens, spent.usd)
        assert (await limits.status())[0].spent == spent
        assert [[(entry.tokens, entry.usd) for entry in batch] for batch in store.batches] == batches

    @pytest.mark.parametrize('chain', ['pause-turn', 'three-segments', 'background-job'])
    async def test_a_retry_whose_accruals_reach_the_store_again_charges_completed_segments_once(self, chain: str):
        """Recovery that cannot consult the recorded accruals is left to the store's tokens.

        Accruing the merged response whole presented a token the store had never seen and charged
        the completed segments twice.
        """
        responses, _, spent = _failing_chains()[chain]
        journal = _Journal(journal_capabilities=False)
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=_billed_cost)
        agent = Agent(
            ScriptedContinuationModel(responses=responses),
            name='journal',
            deps_type=type(None),
            capabilities=[_JournalDurability(journal), limits],
        )

        with pytest.raises(RuntimeError, match='continuation failed'):
            await agent.run('go', run_id='same-durable-task')
        journal.replay()
        await agent.run('go', run_id='same-durable-task')

        assert (await limits.status())[0].spent == spent

    async def test_a_retry_without_provider_response_ids_charges_the_replayed_segment_once(self):
        """The token is derived from the run position and the response content, not the provider's id."""
        journal = _Journal(journal_capabilities=False)
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=_billed_cost)
        agent = Agent(
            ScriptedContinuationModel(responses=_paused_then_finished(response_ids=False, fail_between=True)),
            name='journal',
            deps_type=type(None),
            capabilities=[_JournalDurability(journal), limits],
        )

        with pytest.raises(RuntimeError, match='continuation failed'):
            await agent.run('go', run_id='same-durable-task')
        journal.replay()
        await agent.run('go', run_id='same-durable-task')

        assert (await limits.status())[0].spent == Spent(usd=Decimal('0.021'), tokens=21, requests=1)

    @pytest.mark.parametrize('chain', ['pause-turn', 'three-segments', 'background-job'])
    @pytest.mark.parametrize('journal_capabilities', [True, False], ids=['journaled', 'store-token'])
    async def test_a_retry_charges_a_response_rejected_before_the_chain_once(
        self, chain: str, journal_capabilities: bool
    ):
        """A `FallbackModel` rejection ahead of the first segment is charged once when the chain fails partway.

        The failed run committed the rejection on the response merged up to the failure, which the retry
        reaches again only as a boundary: keyed to the retry's whole merged response, it was charged twice.
        """
        responses, _, spent = _failing_chains()[chain]

        def reject(response: ModelResponse) -> bool:
            return response.model_name == 'gpt-4o-mini'

        model = FallbackModel(
            FunctionModel(lambda messages, info: _usage_response(100, 10, Decimal('0.5')), model_name='gpt-4o-mini'),
            ScriptedContinuationModel(responses=responses),
            fallback_on=reject,
        )
        journal = _Journal(journal_capabilities=journal_capabilities)
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=_billed_cost)
        agent = Agent(model, name='journal', deps_type=type(None), capabilities=[_JournalDurability(journal), limits])

        with pytest.raises(RuntimeError, match='continuation failed'):
            await agent.run('go', run_id='same-durable-task')
        journal.replay()
        result = await agent.run('go', run_id='same-durable-task')

        answer = result.all_messages()[-1]
        assert isinstance(answer, ModelResponse)
        assert [attempt.model_name for attempt in answer.failed_attempts or []] == ['gpt-4o-mini']
        assert (await limits.status())[0].spent == Spent(
            usd=spent.usd + Decimal('0.5'), tokens=spent.tokens + 110, requests=2
        )

    @pytest.mark.parametrize('journal_capabilities', [True, False], ids=['journaled', 'store-token'])
    async def test_replaying_a_completed_chain_charges_nothing_again(self, journal_capabilities: bool):
        journal = _Journal(journal_capabilities=journal_capabilities)
        store = _CountingStore()
        model = ScriptedContinuationModel(responses=_paused_then_finished())
        limits = SpendLimits[None](budgets=[Budget(window='total')], store=store, price=_billed_cost)
        agent = Agent(model, name='journal', deps_type=type(None), capabilities=[_JournalDurability(journal), limits])

        await agent.run('go', run_id='same-durable-task')
        journal.replay()
        await agent.run('go', run_id='same-durable-task')

        final = (await limits.status())[0].spent
        assert model.request_calls == 2
        assert (final.tokens, final.usd, final.requests) == (21, Decimal('0.021'), 1)
        assert len(store.batches) == (2 if journal_capabilities else 4)

    async def test_a_chain_is_reported_once_with_its_combined_usage(self):
        """Accruing at each boundary changes what reaches the store, not what is reported."""
        snapshots: list[SpendSnapshot] = []
        store = _CountingStore()
        model = ScriptedContinuationModel(responses=_paused_then_finished())
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], store=store, price=_billed_cost, on_spend=snapshots.append
        )

        result = await Agent(model, deps_type=type(None), capabilities=[limits]).run('go')

        assert [(s.usage.total_tokens, s.usd) for s in snapshots] == [(21, Decimal('0.021'))]
        assert snapshots[0].budgets[0].spent == Spent(usd=Decimal('0.021'), tokens=21, requests=1)
        assert result.usage.total_tokens == 21
        assert len(store.batches) == 2

    async def test_a_streamed_chain_is_accrued_at_each_boundary(self):
        """The streamed composite reports its segments to the observers present when it was opened."""
        store = _CountingStore()
        model = ScriptedContinuationModel(
            segments=[
                StreamSegment(
                    texts=['A'], state='suspended', provider_response_id='a', input_tokens=7, output_tokens=3
                ),
                StreamSegment(texts=['B'], state='complete', provider_response_id='b', input_tokens=8, output_tokens=3),
            ]
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], store=store, price=lambda response: Decimal(response.usage.total_tokens)
        )

        async with Agent(model, deps_type=type(None), capabilities=[limits]).run_stream('go') as stream:
            assert await stream.get_output() == 'AB'

        assert (await limits.status())[0].spent == Spent(usd=Decimal('21'), tokens=21, requests=1)
        assert [[(entry.tokens, entry.requests) for entry in batch] for batch in store.batches] == [
            [(10, 1)],
            [(11, 0)],
        ]

    async def test_idle_polls_of_one_background_job_are_not_accrued(self):
        """Polls of one job replace the response, so only growth in its usage is new spend."""
        store = _CountingStore()
        polls: list[ModelResponse | Exception] = [
            _segment('', tokens=(0, 0), cost='0', suspended=True, response_id='job'),
            _segment('', tokens=(0, 0), cost='0', suspended=True, response_id='job'),
            _segment('done', tokens=(40, 2), cost='0.05', suspended=False, response_id='job'),
        ]
        limits = SpendLimits[None](budgets=[Budget(window='total')], store=store, price=_billed_cost)

        await Agent(ScriptedContinuationModel(responses=polls), deps_type=type(None), capabilities=[limits]).run('go')

        assert (await limits.status())[0].spent == Spent(usd=Decimal('0.05'), tokens=42, requests=1)
        assert [[(entry.tokens, entry.requests) for entry in batch] for batch in store.batches] == [
            [(0, 1)],
            [(42, 0)],
        ]

    async def test_a_resumed_chain_is_folded_from_the_response_it_resumes(self):
        """The suspended response a history ends in seeds the fold, so the boundaries match core's merge.

        That response was charged by the run that produced it, so only what was billed beyond it is accrued.
        """
        seed = _segment('A', tokens=(7, 3), cost='0.010', suspended=True, response_id='a')
        store = _CountingStore()
        model = ScriptedContinuationModel(
            responses=[
                _segment('B', tokens=(8, 3), cost='0.011', suspended=True, response_id='b'),
                _segment('C', tokens=(4, 1), cost='0.005', suspended=False, response_id='c'),
            ]
        )
        limits = SpendLimits[None](budgets=[Budget(window='total')], store=store, price=_billed_cost)

        result = await Agent(model, deps_type=type(None), capabilities=[limits]).run(
            message_history=[ModelRequest.user_text_prompt('go'), seed]
        )

        assert (await limits.status())[0].spent.tokens == result.usage.total_tokens == 16
        assert [[(entry.tokens, entry.usd) for entry in batch] for batch in store.batches] == [
            [(11, Decimal('0.011'))],
            [(5, Decimal('0.005'))],
        ]

    @pytest.mark.parametrize(
        ('resumed', 'billed'),
        [
            pytest.param([StreamSegment(['B'], 'complete', 'b', 8, 6)], 7 + 14, id='pause-turn'),
            # A background job's final poll reports its cumulative usage.
            pytest.param([StreamSegment(['B'], 'complete', 'a', 8, 6)], 14, id='background-poll'),
            pytest.param(
                [StreamSegment(['B'], 'suspended', 'b', 4, 1), StreamSegment(['C'], 'complete', 'c', 3, 1)],
                7 + 5 + 4,
                id='three-segment',
            ),
        ],
    )
    async def test_a_walk_away_and_the_run_resuming_it_charge_what_the_provider_billed(
        self, resumed: list[StreamSegment], billed: int
    ):
        """The run that walked away from a suspended response charged it, so the run that resumes it charges the rest."""
        limits = SpendLimits[None](
            budgets=[Budget(window='conversation'), Budget(window='total')],
            price=lambda response: Decimal(response.usage.total_tokens),
        )
        model = ScriptedContinuationModel(segments=[StreamSegment(['A'], 'suspended', 'a', 5, 2)])
        with capture_run_messages() as messages:
            async with Agent(model, deps_type=type(None), capabilities=[limits]).run_stream('go') as stream:
                async for _ in stream.stream_text(delta=True, debounce_by=None):  # pragma: no branch
                    break
        walked_away = messages[-1]
        assert isinstance(walked_away, ModelResponse) and walked_away.state == 'suspended'

        model = ScriptedContinuationModel(segments=resumed)
        async with Agent(model, deps_type=type(None), capabilities=[limits]).run_stream(
            message_history=messages
        ) as stream:
            await stream.get_output()

        conversation, total = await limits.status(_run_ctx(conversation_id=walked_away.conversation_id))
        assert conversation.spent == total.spent == Spent(usd=Decimal(billed), tokens=billed, requests=2)

    @pytest.mark.parametrize('failure', ['unpriced', 'raises'])
    async def test_a_boundary_that_cannot_be_priced_defers_to_the_merged_response(self, failure: str):
        """Pricing outcomes belong to the response that is reported, not to an intermediate merge."""

        def price(response: ModelResponse) -> Decimal | None:
            if response.state == 'complete':
                return Decimal('3')
            if failure == 'raises':
                raise RuntimeError('cannot price a partial turn')
            return None

        model = ScriptedContinuationModel(responses=_paused_then_finished())
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=price, on_unpriced='raise')

        await Agent(model, deps_type=type(None), capabilities=[limits]).run('go')

        assert (await limits.status())[0].spent == Spent(usd=Decimal('3'), tokens=21, requests=1)

    async def test_an_unpriced_chain_counts_one_unpriced_request(self):
        model = ScriptedContinuationModel(responses=_paused_then_finished())
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=lambda response: None)

        await Agent(model, deps_type=type(None), capabilities=[limits]).run('go')

        assert (await limits.status())[0].spent == Spent(tokens=21, requests=1, unpriced_requests=1)

    async def test_a_boundary_priced_above_the_whole_chain_posts_no_credit(self):
        def price(response: ModelResponse) -> Decimal:
            return Decimal('5') if response.state == 'suspended' else Decimal('3')

        model = ScriptedContinuationModel(responses=_paused_then_finished())
        limits = SpendLimits[None](budgets=[Budget(window='total')], price=price)

        await Agent(model, deps_type=type(None), capabilities=[limits]).run('go')

        assert (await limits.status())[0].spent == Spent(usd=Decimal('5'), tokens=21, requests=1)


class _AttemptsBeforeStream(WrapperModel):
    """Streams the wrapped model's response as one a `FallbackModel` fell back to, after a billed rejected attempt."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
            stream.failed_attempts = [_attempt()]
            yield stream


async def _stop_streaming(agent: Agent[None, str], *, at: str) -> RunUsage:
    """Stream the agent's first model response and raise once its text reaches `at`, returning the run's usage."""
    async with agent.iter('go') as run:
        with pytest.raises(RuntimeError, match='consumer stopped'):
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for text in stream.stream_text(debounce_by=None):  # pragma: no branch
                            if at in text:
                                raise RuntimeError('consumer stopped')
    return run.usage


async def _walk_away(agent: Agent[None, str]) -> tuple[list[ModelMessage], RunUsage]:
    """Close an event generator mid-stream, as a server does when its client disconnects, returning the run's messages and usage.

    Closing the generator sends `GeneratorExit` into the model request stream: a walk-away rather than a failure.
    """
    with capture_run_messages() as messages:
        async with agent.iter('go') as run:
            first = run.next_node
            assert not isinstance(first, End)
            node = await run.next(first)
            assert Agent.is_model_request_node(node)

            async def events() -> AsyncGenerator[AgentStreamEvent]:
                async with node.stream(run.ctx) as stream:
                    async for event in stream:  # pragma: no branch
                        yield event

            stream = events()
            await anext(stream)
            await stream.aclose()
    return messages, run.usage


class TestInterruptedStreams:
    """A stream the consumer stops was billed for what the provider produced before it stopped."""

    async def test_the_partial_response_is_charged_once(self):
        store = _CountingStore()
        model = ScriptedContinuationModel(
            segments=[
                StreamSegment(
                    texts=['A', 'B'], state='complete', provider_response_id='a', input_tokens=7, output_tokens=3
                )
            ]
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], store=store, price=lambda response: Decimal(response.usage.total_tokens)
        )

        usage = await _stop_streaming(Agent(model, deps_type=type(None), capabilities=[limits]), at='A')

        assert usage == RunUsage(input_tokens=7, output_tokens=3, requests=1)
        assert (await limits.status())[0].spent == Spent(usd=Decimal('10'), tokens=10, requests=1)
        assert [[(entry.tokens, entry.requests) for entry in batch] for batch in store.batches] == [[(10, 1)]]

    async def test_a_chain_stopped_mid_segment_is_charged_what_core_counted(self):
        """The merged response of a chain stopped during its second segment is accrued once, matching `RunUsage`."""
        store = _CountingStore()
        model = ScriptedContinuationModel(
            segments=[
                StreamSegment(
                    texts=['A'], state='suspended', provider_response_id='a', input_tokens=7, output_tokens=3
                ),
                StreamSegment(
                    texts=['B', 'C'], state='complete', provider_response_id='b', input_tokens=8, output_tokens=3
                ),
            ]
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], store=store, price=lambda response: Decimal(response.usage.total_tokens)
        )

        usage = await _stop_streaming(Agent(model, deps_type=type(None), capabilities=[limits]), at='B')

        assert usage.total_tokens == 21
        assert (await limits.status())[0].spent == Spent(usd=Decimal('21'), tokens=21, requests=1)
        assert [[(entry.tokens, entry.requests) for entry in batch] for batch in store.batches] == [[(21, 1)]]

    async def test_a_suspended_job_walked_away_from_is_charged_and_stays_resumable(self):
        """The partial response is charged by the run that walked away, which leaves the turn resumable."""
        store = _CountingStore()
        model = ScriptedContinuationModel(
            segments=[
                StreamSegment(
                    texts=['A', 'B'], state='suspended', provider_response_id='a', input_tokens=5, output_tokens=2
                ),
                StreamSegment(texts=['C'], state='complete', provider_response_id='b', input_tokens=8, output_tokens=6),
            ]
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], store=store, price=lambda response: Decimal(response.usage.total_tokens)
        )

        messages, _ = await _walk_away(Agent(model, deps_type=type(None), capabilities=[limits]))

        suspended = messages[-1]
        assert isinstance(suspended, ModelResponse)
        assert suspended.state == 'suspended'
        assert model.cancelled == []
        assert (await limits.status())[0].spent == Spent(usd=Decimal('7'), tokens=7, requests=1)
        assert [[(entry.tokens, entry.requests) for entry in batch] for batch in store.batches] == [[(7, 1)]]

    @pytest.mark.parametrize('stop', [False, True])
    async def test_a_walk_away_and_its_resume_are_charged_what_was_billed(self, stop: bool):
        """The walk-away counts its partial and the resume what it billed beyond it, also when the resume is stopped too.

        `RunUsage`, `SpendLimits` and the `chat` spans each add up to the 21 tokens the provider billed for the turn.
        """
        model = ScriptedContinuationModel(
            segments=[
                StreamSegment(
                    texts=['A', 'B'], state='suspended', provider_response_id='a', input_tokens=5, output_tokens=2
                ),
                StreamSegment(
                    texts=['C', 'D'], state='complete', provider_response_id='b', input_tokens=8, output_tokens=6
                ),
            ]
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], price=lambda response: Decimal(response.usage.total_tokens)
        )
        exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
        instrumentation = Instrumentation(settings=InstrumentationSettings(tracer_provider=tracer_provider))
        agent = Agent(model, deps_type=type(None), capabilities=[instrumentation, limits])

        messages, walked_away = await _walk_away(agent)
        assert walked_away.total_tokens == 7
        assert (await limits.status())[0].spent == Spent(usd=Decimal('7'), tokens=7, requests=1)

        if stop:
            with capture_run_messages() as resumed_messages:
                async with agent.iter(message_history=messages) as run:
                    with pytest.raises(RuntimeError, match='consumer stopped'):
                        async for node in run:  # pragma: no branch
                            if Agent.is_model_request_node(node):
                                async with node.stream(run.ctx) as stream:
                                    async for _ in stream.stream_text(debounce_by=None):  # pragma: no branch
                                        raise RuntimeError('consumer stopped')
            resumed = run.usage
            assert isinstance(resumed_messages[-1], ModelResponse)
            assert resumed_messages[-1].state == 'interrupted'
        else:
            async with agent.run_stream(message_history=messages) as result:
                await result.get_output()
            resumed = result.usage

        assert walked_away.total_tokens + resumed.total_tokens == 21
        assert (await limits.status())[0].spent == Spent(usd=Decimal('21'), tokens=21, requests=2)
        chat_spans = [span for span in exporter.get_finished_spans() if span.name.startswith('chat ')]
        assert len(chat_spans) == 2
        assert (
            sum(
                cast(int, (span.attributes or {})['gen_ai.usage.input_tokens'])
                + cast(int, (span.attributes or {})['gen_ai.usage.output_tokens'])
                for span in chat_spans
            )
            == 21
        )

    async def test_the_rejected_attempts_before_it_are_charged_too(self):
        model = _AttemptsBeforeStream(
            ScriptedContinuationModel(
                segments=[
                    StreamSegment(
                        texts=['A', 'B'], state='complete', provider_response_id='a', input_tokens=7, output_tokens=3
                    )
                ]
            )
        )
        limits = SpendLimits[None](
            budgets=[Budget(window='total')], price=lambda response: Decimal(response.usage.total_tokens)
        )

        usage = await _stop_streaming(Agent(model, deps_type=type(None), capabilities=[limits]), at='A')

        assert usage.total_tokens == 120
        assert (await limits.status())[0].spent == Spent(usd=Decimal('120'), tokens=120, requests=2)


@dataclass
class _SummarizeOnRequest(AbstractCapability[None]):
    """Requests compaction of the first step's request, and compacts it into a summary billed like a model call."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.run_step == 1:
            ctx.request_compaction(reason='threshold')
        return request_context

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-1:]],
            part=part,
            handler='summarize',
            usage=RequestUsage(input_tokens=1000, output_tokens=50),
        )


def _compacting_agent(
    model: FunctionModel, events: list[SpendRecordedEvent], *capabilities: AbstractCapability[None]
) -> Agent[None, str]:
    """An agent that compacts its first request, charging `SpendLimits` and recording what it accrues."""
    hooks = Hooks[None]()

    @hooks.on.event(SpendRecordedEvent)
    async def record_spend(ctx: RunContext[None], event: SpendRecordedEvent) -> None:
        events.append(event)

    guard = SpendLimits[None](budgets=[Budget(window='total')], price=lambda r: Decimal(r.usage.input_tokens))
    return Agent(model, deps_type=type(None), capabilities=[guard, hooks, _SummarizeOnRequest(), *capabilities])


async def _consume(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


def _fails_to_open(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelHTTPError(status_code=503, model_name='primary')


async def _answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'ok'


class TestDiscardedCompactions:
    """A compaction billed for an attempt whose stream then fails to open is charged as a failed attempt."""

    async def test_the_model_asking_for_a_retry(self):
        calls = 0

        async def retry_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ModelRetry('try again')
            yield 'ok'

        events: list[SpendRecordedEvent] = []
        agent = _compacting_agent(FunctionModel(stream_function=retry_then_answer, model_name='primary'), events)

        await agent.run('hi', event_stream_handler=_consume)

        assert [(event.model, event.failed_attempt) for event in events] == snapshot(
            [('primary', True), ('primary', False), ('primary', False)]
        )

    async def test_a_fallback_after_the_failure(self):
        events: list[SpendRecordedEvent] = []
        agent = _compacting_agent(
            FunctionModel(stream_function=_fails_to_open, model_name='primary'),
            events,
            ModelFallback(FunctionModel(stream_function=_answer, model_name='fallback')),
        )

        await agent.run('hi', event_stream_handler=_consume)

        assert [(event.model, event.failed_attempt) for event in events] == snapshot(
            [('primary', True), ('fallback', False), ('fallback', False)]
        )

    async def test_an_unrecovered_failure(self):
        events: list[SpendRecordedEvent] = []
        agent = _compacting_agent(FunctionModel(stream_function=_fails_to_open, model_name='primary'), events)

        with pytest.raises(ModelHTTPError):
            await agent.run('hi', event_stream_handler=_consume)

        assert [(event.model, event.failed_attempt) for event in events] == snapshot([('primary', True)])


class TestDeprecatedStore:
    """A store written against the released `SpendStore` keeps working, and says what it costs."""

    def test_it_warns_once_naming_what_is_lost(self):
        """`HarnessDeprecationWarning` rather than `DeprecationWarning`, which is the whole warning.

        Python filters `DeprecationWarning` out by default unless it is triggered from
        `__main__`, and this one is raised inside the package, so a library caller would
        see nothing at all. `HarnessDeprecationWarning` derives from `UserWarning`, which
        is shown by default and which the docs give one recipe for silencing.
        """
        with pytest.warns(HarnessDeprecationWarning) as warned:
            SpendLimits[None](budgets=[Budget(window='total')], store=_LegacyStore())

        assert len(warned) == 1
        message = str(warned[0].message)
        assert 'one window at a time' in message
        assert 'durable journal' in message
        assert 'removed in' not in message
        assert 'get_many' in message

    def test_a_batch_store_is_not_warned_about(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            SpendLimits[None](budgets=[Budget(window='total')], store=InMemorySpendStore())

    async def test_it_still_accrues_and_gates(self):
        with pytest.warns(HarnessDeprecationWarning):
            guard = SpendLimits(
                budgets=[Budget(usd=Decimal('0.02'), window='day')],
                store=_LegacyStore(),
                price=lambda r: Decimal('0.01'),
            )
        agent = _agent(guard)

        await agent.run('hi')
        await agent.run('hi')
        with pytest.raises(SpendLimitExceeded):
            await agent.run('hi')

    async def test_it_is_driven_one_window_per_call(self):
        """Which is what it is warned about: two windows are two writes, not one."""
        store = _LegacyStore()
        with pytest.warns(HarnessDeprecationWarning):
            guard = SpendLimits(
                budgets=[Budget(window='day'), Budget(window='month')],
                store=store,
                price=lambda r: Decimal('1'),
            )
        await _record(guard)

        assert len(store.writes) == 2

    async def test_a_replayed_response_counts_twice(self):
        """`SpendEntry.token` has nowhere to go on a store that never sees it."""
        with pytest.warns(HarnessDeprecationWarning):
            guard = SpendLimits(budgets=[Budget(window='total')], store=_LegacyStore(), price=lambda r: Decimal('1'))
        response = _response(provider_response_id='resp-1')

        await _record(guard, response=response)
        await _record(guard, response=response)

        assert (await guard.status())[0].spent.requests == 2


class TestUnreachableOverrides:
    """A subclass that overrode the single-key pair is told it is no longer on the path."""

    def test_a_single_key_override_is_reported(self):
        """`SpendLimits` drives `add_many`, so an audit bolted onto `add` stops running.

        Before the batch pair existed that override *was* the path, so a subclass upgrading
        into this loses whatever it added and gets nothing back saying so.
        """

        class Audited(InMemorySpendStore):
            async def add(
                self,
                key: str,
                *,
                usd: Decimal,
                tokens: int,
                requests: int,
                unpriced: int,
                ttl: timedelta | None,
            ) -> Spent:
                raise AssertionError('never reached, which is what the warning is about')  # pragma: no cover

        with pytest.warns(HarnessDeprecationWarning, match='never called'):
            Audited()

    async def test_a_subclass_that_moved_to_the_batch_pair_is_silent(self):
        """And its batch override really is driven, which is what makes the move the fix."""
        applied: list[int] = []

        class Moved(InMemorySpendStore):
            async def add(
                self,
                key: str,
                *,
                usd: Decimal,
                tokens: int,
                requests: int,
                unpriced: int,
                ttl: timedelta | None,
            ) -> Spent:
                raise AssertionError('never reached, and no longer claimed to be')  # pragma: no cover

            async def add_many(self, entries: Sequence[SpendEntry]) -> Mapping[str, Spent]:
                applied.append(len(entries))
                return await super().add_many(entries)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            store = Moved()

        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])

        assert applied == [1]

    def test_the_stores_themselves_are_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            InMemorySpendStore()
            RedisSpendStore(FakeRedis())

    def test_the_redis_store_reports_it_too(self):
        class Mirrored(RedisSpendStore):
            async def get(self, key: str) -> Spent:
                raise AssertionError('never reached, which is what the warning is about')  # pragma: no cover

        with pytest.warns(HarnessDeprecationWarning, match='never called'):
            Mirrored(FakeRedis())


class TestDeprecatedSingleKeyMethods:
    """The concrete stores' single-key pair warns about itself (#688).

    `SpendLimits` drives the batch pair, so the only caller that reaches `get` or `add` is an
    application holding a concrete store and calling it by hand -- the caller nothing else
    reaches.
    """

    async def test_in_memory_get_warns_and_still_reads(self):
        store = InMemorySpendStore()
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])

        with pytest.warns(HarnessDeprecationWarning, match='`InMemorySpendStore.get`'):
            assert (await store.get('k')).usd == Decimal('1')

    async def test_in_memory_add_warns_and_still_applies(self):
        store = InMemorySpendStore()

        with pytest.warns(HarnessDeprecationWarning, match='`InMemorySpendStore.add`'):
            added = await store.add('k', usd=Decimal('1'), tokens=1, requests=1, unpriced=0, ttl=None)

        assert added == Spent(usd=Decimal('1'), tokens=1, requests=1)

    async def test_redis_get_warns_and_still_reads(self):
        store = RedisSpendStore(FakeRedis())
        await store.add_many([SpendEntry(key='k', usd=Decimal('1'), requests=1)])

        with pytest.warns(HarnessDeprecationWarning, match='`RedisSpendStore.get`'):
            assert (await store.get('k')).usd == Decimal('1')

    async def test_redis_add_warns_and_still_applies(self):
        store = RedisSpendStore(FakeRedis())

        with pytest.warns(HarnessDeprecationWarning, match='`RedisSpendStore.add`'):
            added = await store.add('k', usd=Decimal('1'), tokens=1, requests=1, unpriced=0, ttl=None)

        assert added == Spent(usd=Decimal('1'), tokens=1, requests=1)

    async def test_the_warning_points_at_the_caller(self):
        """`stacklevel=2` lands the warning on the line that called the method, not inside the store."""
        with pytest.warns(HarnessDeprecationWarning) as warned:
            await InMemorySpendStore().get('k')

        assert warned[0].filename == __file__


class TestReportedPrecision:
    """What a caller is told stays exact whatever precision the application set."""

    async def test_a_lowered_precision_does_not_round_what_status_reports(self):
        """`Spent.usd` and the two numbers derived from it are pinned together.

        Rounded, a `warn_at` crossing reports the wrong side of itself and `remaining_usd`
        contradicts the `spent` on the same dataclass. Enforcement is unaffected -- `_check`
        compares directly and rounding cannot cross zero -- but the reading ships wrong.
        """
        store = InMemorySpendStore()
        guard = SpendLimits[None](budgets=[Budget(usd=Decimal('1234.56789'), window='total', warn_at=0.8)], store=store)
        await store.add_many([SpendEntry(key=(await guard.status())[0].key, usd=Decimal('987.654321'), requests=1)])

        with localcontext() as context:
            context.prec = 4
            status = (await guard.status())[0]

        assert status.spent.usd == Decimal('987.654321')
        assert status.remaining_usd == Decimal('246.913569')
        assert status.warning is True


class TestToolset:
    """The agent-facing tool is off unless asked for."""

    def test_no_toolset_by_default(self):
        assert SpendLimits[None]().get_toolset() is None

    async def test_the_tool_is_offered_to_the_model(self):
        offered: list[list[str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            offered.append(sorted(tool.name for tool in info.function_tools))
            return ModelResponse(parts=[TextPart(content='done')])

        guard = SpendLimits(budgets=[Budget(window='total')], tools=['get_spend'])
        agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[guard])
        await agent.run('hi')

        assert offered == [['get_spend']]

    async def test_the_tool_reports_each_budget(self):
        guard = SpendLimits[None](
            budgets=[Budget(name='daily', usd=Decimal('10'), window='day'), Budget(name='lifetime', window='total')],
            price=lambda r: Decimal('2'),
            tools=['get_spend'],
        )

        report = await _call_get_spend(guard)

        assert 'daily (day): $2 spent, $8 left' in report
        assert 'lifetime (total): $2 spent, no limit' in report

    async def test_the_tool_says_so_when_nothing_is_budgeted(self):
        assert await _call_get_spend(SpendLimits[None](tools=['get_spend'])) == 'No budgets are configured.'


class TestExhaustedGate:
    """The pre-flight check a durable workflow makes, which must not pass by inspecting nothing."""

    async def test_it_refuses_to_answer_about_a_budget_it_cannot_read(self):
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('5'), scope=lambda ctx: str(ctx.deps), name='tenant')],
            price=lambda r: Decimal('1'),
        )

        with pytest.raises(UserError, match='would pass having inspected nothing'):
            await guard.exhausted()

    async def test_it_answers_when_the_scope_is_named(self):
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('0.5'), scope=lambda ctx: str(ctx.deps), name='tenant')],
            price=lambda r: Decimal('1'),
        )
        await _record(guard, ctx=_run_ctx(deps='acme'))

        assert await guard.exhausted(scope='acme') is True
        assert await guard.exhausted(scope='other') is False

    async def test_status_still_reports_what_it_can(self):
        """The lenient reading a cost display wants stays lenient."""
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('5'), scope=lambda ctx: str(ctx.deps), name='tenant')],
            price=lambda r: Decimal('1'),
        )

        assert await guard.status() == ()


class TestNegativeCells:
    """Each of these asserted only its positive half, leaving the mutant that inverts it alive."""

    async def test_raise_lets_a_priced_response_through(self):
        """`on_unpriced='raise'` is about the unpriced ones; dropping `not priced` failed every run."""
        guard = SpendLimits[None](
            budgets=[Budget(usd=Decimal('100'))],
            price=lambda response: Decimal('1'),
            on_unpriced='raise',
        )

        result = await _agent(guard).run('hi')

        assert result.output == 'ok'

    async def test_a_scope_stays_out_of_the_span_without_content(self):
        """Dropping the `trace_include_content` half puts a tenant id in every trace."""
        tracer, exporter = _recording_tracer()
        guard = SpendLimits(
            budgets=[Budget(usd=Decimal('0.001'), scope=lambda ctx: str(ctx.deps))],
            price=lambda r: Decimal('1'),
        )
        await _record(guard, ctx=_run_ctx(deps='acme'))

        with pytest.raises(SpendLimitExceeded):
            await _gate(guard, ctx=_run_ctx(deps='acme', tracer=tracer))

        assert 'pydantic_ai.spend.scope' not in dict(_only_span(exporter).attributes or {})

    async def test_a_budget_below_its_warning_fraction_does_not_warn(self):
        """Only the crossed case was asserted, so `warning=True` for every budget also passed."""
        guard = SpendLimits(budgets=[Budget(usd=Decimal('100'), warn_at=0.8)], price=lambda r: Decimal('1'))
        await _record(guard)

        [status] = await guard.status()

        assert status.warning is False

    async def test_a_budget_over_its_warning_fraction_warns(self):
        guard = SpendLimits(budgets=[Budget(usd=Decimal('100'), warn_at=0.8)], price=lambda r: Decimal('90'))
        await _record(guard)

        [status] = await guard.status()

        assert status.warning is True


class TestDuplicateBudgets:
    """Sharing a counter is a feature; two ceilings of one kind on it is not."""

    def test_two_budgets_with_the_same_usd_ceiling_slot_are_refused(self):
        """They read as independent limits and behave as the smaller one."""
        with pytest.raises(UserError, match='would share one counter'):
            SpendLimits[None](budgets=[Budget(usd=Decimal('5')), Budget(usd=Decimal('100'))])

    def test_a_collision_a_later_budget_displaced_is_still_refused(self):
        """Remembering one budget per slot missed any collision the next budget overwrote."""
        with pytest.raises(UserError, match='would share one counter'):
            SpendLimits[None](
                budgets=[
                    Budget(usd=Decimal('100'), window='day'),
                    Budget(usd=Decimal('2000'), window='month'),
                    Budget(usd=Decimal('5'), window='day'),
                ]
            )

    def test_two_different_scope_callables_under_one_name_are_refused(self):
        """Two lambdas are two dimensions, and nothing stops them returning the same string."""
        with pytest.raises(UserError, match='different `scope` callables'):
            SpendLimits[None](
                budgets=[
                    Budget(usd=Decimal('5'), window='day', scope=lambda ctx: 'acme', name='tenant'),
                    Budget(usd=Decimal('100'), window='day', scope=lambda ctx: 'acme', name='tenant'),
                ],
            )

    def test_two_scope_dimensions_sharing_a_name_are_refused_across_metrics(self):
        """A USD tenant budget and a token user budget merge whenever the two ids coincide."""
        with pytest.raises(UserError, match='different `scope` callables'):
            SpendLimits[None](
                budgets=[
                    Budget(usd=Decimal('5'), window='day', scope=lambda ctx: 'acme', name='shared'),
                    Budget(tokens=1000, window='day', scope=lambda ctx: 'acme', name='shared'),
                ],
            )

    async def test_one_scope_callable_may_carry_both_ceilings(self):
        """Sharing the callable is how a scoped window deliberately shares its counter."""

        def scope(ctx: RunContext[Any]) -> str:
            return str(ctx.deps)

        guard = SpendLimits(
            budgets=[
                Budget(usd=Decimal('5'), window='day', scope=scope, name='tenant'),
                Budget(tokens=1000, window='day', scope=scope, name='tenant'),
            ],
            price=lambda r: Decimal('1'),
        )
        await _record(guard, ctx=_run_ctx(deps='acme'))

        usd_budget, token_budget = await guard.status(scope='acme')
        assert usd_budget.key == token_budget.key
        assert usd_budget.spent.usd == Decimal('1')
        assert token_budget.spent.tokens == 1100

    def test_a_usd_and_a_token_ceiling_may_share_a_counter(self):
        guard = SpendLimits[None](budgets=[Budget(usd=Decimal('5')), Budget(tokens=100)])

        assert len(guard.budgets) == 2

    def test_different_names_keep_them_apart(self):
        guard = SpendLimits[None](
            budgets=[Budget(usd=Decimal('5'), name='tight'), Budget(usd=Decimal('100'), name='loose')]
        )

        assert len(guard.budgets) == 2

    def test_co_keyed_budgets_disagreeing_on_retain_are_refused(self):
        """One counter has one expiry, so declaration order would decide when it rolls over."""
        with pytest.raises(UserError, match='different `retain` values'):
            SpendLimits[None](
                budgets=[
                    Budget(usd=Decimal('5'), window='conversation', name='cap'),
                    Budget(tokens=1000, window='conversation', name='cap', retain='forever'),
                ]
            )

    def test_co_keyed_budgets_agreeing_on_retain_are_allowed(self):
        guard = SpendLimits[None](
            budgets=[
                Budget(usd=Decimal('5'), window='conversation', name='cap', retain='forever'),
                Budget(tokens=1000, window='conversation', name='cap', retain='forever'),
            ]
        )

        assert len(guard.budgets) == 2

    def test_the_same_name_on_different_windows_may_differ_in_retain(self):
        """Different windows are different counters, so neither decides the other's expiry."""
        guard = SpendLimits[None](
            budgets=[
                Budget(usd=Decimal('5'), window='day', name='cap'),
                Budget(usd=Decimal('50'), window='month', name='cap', retain='forever'),
            ]
        )

        assert len(guard.budgets) == 2

    def test_deferred_loading_is_refused(self):
        """Both hooks are skipped until the model loads it, so the brake would not be holding."""
        with pytest.raises(UserError, match='`defer_loading` is not supported'):
            SpendLimits[None](budgets=[Budget(usd=Decimal('5'))], defer_loading=True, id='spend')


class TestSpec:
    """`Agent.from_spec` covers the fields a spec can express, and refuses the rest."""

    def test_the_spec_name_is_pinned(self):
        """Declared rather than inherited, so renaming the class cannot move the spec API."""
        assert SpendLimits.get_serialization_name() == 'SpendLimits'

    def test_budgets_are_built_from_mappings(self):
        guard = SpendLimits[None].from_spec(
            budgets=[{'usd': '100', 'window': 'day'}, {'tokens': 5000, 'name': 'tokens'}],
            on_unpriced='raise',
        )

        assert guard.budgets[0] == Budget(usd=Decimal('100'), window='day')
        assert guard.budgets[1] == Budget(tokens=5000, name='tokens')
        assert guard.on_unpriced == 'raise'

    def test_a_callable_field_is_refused(self):
        with pytest.raises(UserError, match=r"\['on_spend', 'price'\]"):
            SpendLimits[None].from_spec(price=_no_price, on_spend=print)

    def test_a_budget_must_be_a_mapping(self):
        with pytest.raises(UserError, match='must be a mapping'):
            SpendLimits[None].from_spec(budgets=_spec_budgets('100'))

    def test_every_number_a_spec_carries_is_coerced(self):
        """Only `usd` was converted, so the others reached `__post_init__` and compared str to int."""
        guard = SpendLimits[None].from_spec(budgets=_spec_budgets({'usd': '1', 'tokens': '5000', 'warn_at': '0.8'}))

        assert guard.budgets[0] == Budget(usd=Decimal('1'), tokens=5000, warn_at=0.8)

    def test_a_number_that_is_not_a_number_is_named(self):
        with pytest.raises(UserError, match="budget 'tokens' is not a number"):
            SpendLimits[None].from_spec(budgets=_spec_budgets({'tokens': 'lots'}))

        with pytest.raises(UserError, match=r"budget 'usd' is not a number: '\$5'"):
            SpendLimits[None].from_spec(budgets=_spec_budgets({'usd': '$5'}))

    def test_a_budget_scope_is_refused(self):
        with pytest.raises(UserError, match='cannot be expressed in a spec'):
            SpendLimits[None].from_spec(budgets=_spec_budgets({'scope': 'tenant'}))

    def test_an_unknown_spec_field_is_named(self):
        """`**unsupported` keeps the callable message specific, so it must not swallow the rest."""
        with pytest.raises(UserError, match=r"no spec field\(s\) \['budget'\]"):
            SpendLimits[None].from_spec(budget=[])

    def test_the_schema_carries_the_configuration_the_docs_document(self):
        """A `*args/**kwargs` signature published the bare name, marking every documented block invalid."""
        schema = json.dumps(AgentSpec.model_json_schema_with_capabilities([SpendLimits]), sort_keys=True)

        assert '"budgets"' in schema
        assert '"on_unpriced"' in schema
        assert '"tools"' in schema
        # The four runtime-only fields take callables or a live store and have no spec form.
        for runtime_only in ('"store"', '"price"', '"on_spend"', '"clock"', '"scope"'):
            assert runtime_only not in schema, runtime_only

    def test_the_schema_describes_a_budget_rather_than_an_open_object(self):
        """A `Sequence[Budget]` cannot generate -- `scope` is a callable -- so entries take `BudgetSpec`."""
        definitions = AgentSpec.model_json_schema_with_capabilities([SpendLimits])['$defs']

        assert definitions['spec_params_SpendLimits']['properties']['budgets']['items'] == {
            '$ref': '#/$defs/BudgetSpec'
        }
        entry = definitions['BudgetSpec']
        assert set(entry['properties']) == {'usd', 'tokens', 'window', 'warn_at', 'name', 'retain'}
        # A price given as a string so YAML cannot round it through a float.
        assert {'type': 'string'} in entry['properties']['usd']['anyOf']
        assert entry['additionalProperties'] is False

    async def test_the_documented_yaml_loads_and_the_budget_it_names_holds(self):
        """The README's example, through the real loader rather than through `from_spec` directly."""
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [
                    {
                        'SpendLimits': {
                            'budgets': [
                                {'usd': '100', 'window': 'day'},
                                {'usd': '2000', 'window': 'month', 'warn_at': 0.8},
                            ],
                            'on_unpriced': 'raise',
                        }
                    }
                ],
            },
            custom_capability_types=[SpendLimits],
        )

        # `on_unpriced: raise` reached the capability: `TestModel` names no model, so
        # nothing can price its response.
        with pytest.raises(UnpricedModelError):
            await agent.run('hi')

    async def test_a_spec_budget_refuses_a_request_once_it_is_spent(self):
        """A ceiling small enough to trip, so the loaded budget is shown to be wired to the gate."""
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [{'SpendLimits': {'budgets': [{'tokens': 1, 'window': 'total'}]}}],
            },
            custom_capability_types=[SpendLimits],
        )
        await agent.run('hi')

        with pytest.raises(SpendLimitExceeded, match='tokens'):
            await agent.run('hi')


class TestDurableClock:
    """Temporal's workflow sandbox restricts `datetime.now`, which these hooks read."""

    async def test_a_restricted_clock_is_re_raised_naming_the_replay_problem(self):
        """The sandbox refuses a symptom; the message names the replay behind it.

        A caller told only to pass the module through would silence the error and get a counter
        Temporal replays. Matched by class name so the translation costs no `temporalio` import;
        the fake stands in for the real exception, which `tests/spend/test_temporal.py`
        exercises end to end.
        """

        class RestrictedWorkflowAccessError(Exception):
            pass

        def restricted() -> datetime:
            raise RestrictedWorkflowAccessError('Cannot access datetime.datetime.now.__call__')

        guard = SpendLimits[None](budgets=[Budget(usd=Decimal('5'))], clock=restricted)

        with pytest.raises(UserError, match='needs a durability capability'):
            await _gate(guard)
        with pytest.raises(UserError, match='TemporalDurability'):
            await guard.status()

    async def test_any_other_clock_failure_is_left_alone(self):
        """Only the sandbox's refusal is translated; a broken clock still reports itself."""

        def broken() -> datetime:
            raise ZeroDivisionError('the clock is broken')

        guard = SpendLimits[None](budgets=[Budget(usd=Decimal('5'))], clock=broken)

        with pytest.raises(ZeroDivisionError, match='the clock is broken'):
            await _gate(guard)


def test_spend_composition_warning_is_a_deprecated_alias() -> None:
    """`SpendCompositionWarning` is no longer emitted, but importing it keeps working with a deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', HarnessDeprecationWarning)
        spend = importlib.import_module('pydantic_ai_harness.spend')
    with pytest.warns(
        HarnessDeprecationWarning, match='`pydantic_ai_harness.spend.SpendCompositionWarning` is deprecated'
    ):
        alias = spend.SpendCompositionWarning
    assert alias is SpendCompositionWarning
    assert 'SpendCompositionWarning' not in spend_limits.__all__

    with pytest.raises(AttributeError, match='has no attribute'):
        _ = spend.NotAnExport


def test_a_later_tools_replaces_an_earlier_one() -> None:
    merged = SpendLimits[None].combine([SpendLimits[None](tools=['get_spend']), SpendLimits[None](tools=[])])
    assert isinstance(merged, SpendLimits) and list(merged.tools) == []
