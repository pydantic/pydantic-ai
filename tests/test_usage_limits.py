import asyncio
import functools
import json
import operator
import re
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, getcontext, localcontext

import pytest
from genai_prices import Usage as GenaiPricesUsage, calc_price
from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    ApprovalRequired,
    BinaryImage,
    CostCalculationFailedWarning,
    CostNotFoundWarning,
    DeferredToolRequests,
    DeferredToolResults,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelRequestContext,
    ModelResponse,
    ModelResponseStreamEvent,
    RequestLimitApproachingWarning,
    RetryInfo,
    RunContext,
    TextPart,
    ToolApproved,
    ToolCallPart,
    ToolReturnPart,
    UsageLimitExceeded,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai._agent_graph import AgentNode, UserPromptNode
from pydantic_ai._genai_prices import best_effort_price, calculate_price_for_usage
from pydantic_ai._usage_reservations import reserved_requests
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    HandleDeferredToolCalls,
    WrapModelRequestHandler,
)
from pydantic_ai.durable_exec import replay_scope
from pydantic_ai.durable_exec._run_context import DurableRunContext
from pydantic_ai.exceptions import ModelRetry, PydanticAIDeprecationWarning
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import ToolOutput
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits

from ._inline_snapshot import snapshot
from .conftest import IsDatetime, IsInstance, IsNow, IsStr


def test_genai_prices():
    usage = GenaiPricesUsage(input_tokens=100, output_tokens=50)
    assert calc_price(usage, model_ref='gpt-4o').total_price == snapshot(Decimal('0.00075'))


def test_request_token_limit() -> None:
    test_agent = Agent(TestModel())

    with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the input_tokens_limit of 5 (input_tokens=59)')):
        test_agent.run_sync(
            'Hello, this prompt exceeds the request tokens limit.', usage_limits=UsageLimits(input_tokens_limit=5)
        )


def test_response_token_limit() -> None:
    test_agent = Agent(
        TestModel(custom_output_text='Unfortunately, this response exceeds the response tokens limit by a few!')
    )

    with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the output_tokens_limit of 5 (output_tokens=11)')):
        test_agent.run_sync('Hello', usage_limits=UsageLimits(output_tokens_limit=5))


def test_output_tokens_limit_refuses_over_limit_carried_in_usage() -> None:
    """Not a VCR test: the refusal happens before any request is sent, so there is no provider exchange to record."""
    test_agent = Agent(TestModel(custom_output_text='This response exceeds the response tokens limit by a few!'))

    usage = RunUsage(output_tokens=11)

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next request would exceed the output_tokens_limit of 5 (output_tokens=11)'),
    ):
        test_agent.run_sync('Hello', usage_limits=UsageLimits(output_tokens_limit=5), usage=usage)

    assert usage.requests == 0


def test_output_tokens_limit_allows_carried_in_usage_at_the_limit() -> None:
    """Not a VCR test: pins the strict `>` boundary with a stub response that reports zero output tokens, which a recorded response cannot."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=1))

    usage = RunUsage(output_tokens=5)
    result = Agent(FunctionModel(respond)).run_sync(
        'Hello', usage_limits=UsageLimits(output_tokens_limit=5), usage=usage
    )

    assert result.output == 'ok'
    assert usage.requests == 1


def test_output_tokens_limit_refuses_parent_request_after_delegated_child() -> None:
    """Not a VCR test: the parent's second request must never be sent, so there is nothing to record for it."""
    delegate_agent = Agent(TestModel(custom_output_text='this response has more than five tokens!'))
    parent_agent = Agent(TestModel(custom_output_text='I will call the tool.'))

    @parent_agent.tool
    async def delegate(ctx: RunContext[object]) -> str:
        await delegate_agent.run('go', usage=ctx.usage)
        return 'delegated'

    usage = RunUsage()
    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next request would exceed the output_tokens_limit of 5 (output_tokens=9)'),
    ):
        parent_agent.run_sync('go', usage_limits=UsageLimits(output_tokens_limit=5), usage=usage)

    # One request each for the parent and the delegate: the parent's second request is never sent.
    assert usage.requests == 2


async def test_output_tokens_limit_refuses_compact_history_before_compaction() -> None:
    """Not a VCR test: the refusal happens before the compaction hook, so there is no provider exchange to record."""
    compacted: list[CompactionRequest] = []

    class DeclineCompaction(AbstractCapability[object]):
        async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> CompactionResult | None:
            compacted.append(request)  # pragma: no cover

    agent = Agent(TestModel(), capabilities=[DeclineCompaction()])
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('a')]), ModelResponse(parts=[TextPart('b')])]

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next request would exceed the output_tokens_limit of 5 (output_tokens=11)'),
    ):
        await agent.compact_history(
            history, usage=RunUsage(output_tokens=11), usage_limits=UsageLimits(output_tokens_limit=5)
        )

    assert compacted == []


class SubmittedValue(BaseModel):
    value: str


class SubmitOutputIn(AbstractCapability[object]):
    def __init__(self, hook: str):
        self.hook = hook
        self.submitted: list[str] = []

    async def before_run(self, ctx: RunContext[object]) -> None:
        if self.hook == 'before_run':
            await ctx.submit_output('final_result', {'value': 'submitted'})
            self.submitted.append(self.hook)

    async def before_node_run(
        self, ctx: RunContext[object], *, node: AgentNode[object, object]
    ) -> AgentNode[object, object]:
        if self.hook == 'before_node_run' and isinstance(node, UserPromptNode):
            await ctx.submit_output('final_result', {'value': 'submitted'})
            self.submitted.append(self.hook)
        return node


@pytest.mark.parametrize(
    'hook, streamed',
    [
        ('before_run', False),
        ('before_run', True),
        ('before_node_run', False),
        ('before_node_run', True),
    ],
)
async def test_output_tokens_limit_refuses_hook_submitted_output(hook: str, streamed: bool) -> None:
    """Not a VCR test: the run must refuse before sending any request, so there is no provider exchange to record."""
    sent: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(1)  # pragma: no cover
        return ModelResponse(parts=[TextPart('hi')])  # pragma: no cover

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent.append(1)  # pragma: no cover
        yield 'hi'  # pragma: no cover

    submit_output = SubmitOutputIn(hook)
    agent = Agent(
        FunctionModel(respond, stream_function=stream),
        output_type=SubmittedValue,
        capabilities=[submit_output],
    )
    limits = UsageLimits(output_tokens_limit=5)
    match = re.escape('The next request would exceed the output_tokens_limit of 5 (output_tokens=11)')

    with pytest.raises(UsageLimitExceeded, match=match):
        if streamed:
            async with agent.run_stream('go', usage=RunUsage(output_tokens=11), usage_limits=limits) as result:
                await result.get_output()  # pragma: no cover
        else:
            await agent.run('go', usage=RunUsage(output_tokens=11), usage_limits=limits)

    assert submit_output.submitted == [hook]
    assert sent == []


def test_total_token_limit() -> None:
    test_agent = Agent(TestModel(custom_output_text='This utilizes 4 tokens!'))

    with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the total_tokens_limit of 50 (total_tokens=55)')):
        test_agent.run_sync('Hello', usage_limits=UsageLimits(total_tokens_limit=50))


def test_retry_limit() -> None:
    test_agent = Agent(TestModel())

    @test_agent.tool_plain
    async def foo(x: str) -> str:
        return x

    @test_agent.tool_plain
    async def bar(y: str) -> str:
        return y

    with pytest.raises(UsageLimitExceeded, match=re.escape('The next request would exceed the request_limit of 1')):
        test_agent.run_sync('Hello', usage_limits=UsageLimits(request_limit=1))


# The `RequestLimitApproachingWarning` tests below and `_looping_agent` are not VCR tests: the warning is core's
# request-count arithmetic, so no provider response observes it and a recording would pin nothing. A `FunctionModel`
# stands in for the provider to reach the run's 40th request cheaply.
def _looping_agent(calls_before_output: int) -> Agent[None, str]:
    """An agent whose model calls a tool `calls_before_output` times, then answers: that many requests plus one."""

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if sum(isinstance(m, ModelResponse) for m in messages) < calls_before_output:
            return ModelResponse(parts=[ToolCallPart('ping', {})])
        return ModelResponse(parts=[TextPart('done')])

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if sum(isinstance(m, ModelResponse) for m in messages) < calls_before_output:
            yield {0: DeltaToolCall(name='ping', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(model_function, stream_function=stream_function))

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    return agent


async def test_request_limit_approaching_warning_default_limits() -> None:
    agent = _looping_agent(44)  # 45 requests
    with pytest.warns(RequestLimitApproachingWarning, match=r'model request 40 of the 50 the default') as record:
        result = await agent.run('go')
    assert result.output == 'done'
    assert len(record) == 1
    assert 'UsageLimits(request_limit=50)' in str(record[0].message)
    assert 'UsageLimits(request_limit=200)' in str(record[0].message)

    with pytest.warns(RequestLimitApproachingWarning) as record:
        with pytest.raises(UsageLimitExceeded, match='The next request would exceed the request_limit of 50'):
            agent_forever = _looping_agent(1000)
            await agent_forever.run('go')
    assert len(record) == 1

    with pytest.warns(RequestLimitApproachingWarning) as record:
        async with agent.run_stream('go') as stream:
            await stream.get_output()
    assert len(record) == 1

    with pytest.warns(RequestLimitApproachingWarning) as record:
        async with agent.iter('go') as agent_run:
            async for _ in agent_run:
                pass
    assert len(record) == 1

    with pytest.warns(RequestLimitApproachingWarning) as record:
        async with agent.run_stream_events('go') as events:
            async for _ in events:
                pass
    assert len(record) == 1


def test_request_limit_approaching_warning_run_sync() -> None:
    with pytest.warns(RequestLimitApproachingWarning) as record:
        _looping_agent(44).run_sync('go')
    assert len(record) == 1


async def test_request_limit_approaching_warning_not_emitted() -> None:
    # Fewer than 40 requests with the default limits
    await _looping_agent(38).run('go')  # 39 requests

    # An explicit limit is the caller's choice, even when it equals the default
    agent = _looping_agent(44)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RequestLimitApproachingWarning)
        await agent.run('go', usage_limits=UsageLimits())
        await agent.run('go', usage_limits=UsageLimits(request_limit=50))
        await agent.run('go', usage_limits=UsageLimits(request_limit=None))


async def test_request_limit_approaching_warning_skipped_while_the_engine_replays() -> None:
    """A durable engine that reports replaying, like Temporal, doesn't warn again for a request that already warned."""
    agent = _looping_agent(44)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        with replay_scope(is_replaying=lambda: True):
            result = await agent.run('go')
    assert result.output == 'done'
    assert not [w for w in record if issubclass(w.category, RequestLimitApproachingWarning)]


async def test_request_limit_approaching_warning_as_error_does_not_fail_a_durable_run() -> None:
    """An error filter would fail a Temporal workflow task, which is retried forever, so a run in a replay scope drops it."""
    agent = _looping_agent(44)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RequestLimitApproachingWarning)
        with replay_scope():
            result = await agent.run('go')
    assert result.output == 'done'


async def test_request_limit_approaching_warning_as_error_fails_a_run_outside_a_durable_run() -> None:
    """The counterpart of the durable case: outside a replay scope, an error filter raises at the 40th request."""
    agent = _looping_agent(44)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RequestLimitApproachingWarning)
        with pytest.raises(RequestLimitApproachingWarning, match='model request 40'):
            await agent.run('go')


async def test_request_limit_approaching_warning_warns_in_a_durable_run_that_is_not_replaying() -> None:
    agent = _looping_agent(44)
    with pytest.warns(RequestLimitApproachingWarning) as record, replay_scope(is_replaying=lambda: False):
        await agent.run('go')
    assert len(record) == 1


async def test_streamed_text_limits() -> None:
    m = TestModel()

    test_agent = Agent(m)
    assert test_agent.name is None

    @test_agent.tool_plain
    async def ret_a(x: str) -> str:
        return f'{x}-apple'

    succeeded = False

    with pytest.raises(
        UsageLimitExceeded, match=re.escape('Exceeded the output_tokens_limit of 10 (output_tokens=13)')
    ):
        async with test_agent.run_stream('Hello', usage_limits=UsageLimits(output_tokens_limit=10)) as result:
            assert test_agent.name == 'test_agent'
            assert not result.is_complete
            assert result.all_messages() == snapshot(
                [
                    ModelRequest(
                        parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                        timestamp=IsNow(tz=UTC),
                        run_id=IsStr(),
                        conversation_id=IsStr(),
                    ),
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name='ret_a',
                                args={'x': 'a'},
                                tool_call_id=IsStr(),
                            )
                        ],
                        usage=RequestUsage(input_tokens=51, output_tokens=5),
                        model_name='test',
                        model_id='test:test',
                        timestamp=IsNow(tz=UTC),
                        provider_name='test',
                        run_id=IsStr(),
                        conversation_id=IsStr(),
                    ),
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                tool_name='ret_a',
                                content='a-apple',
                                timestamp=IsNow(tz=UTC),
                                tool_call_id=IsStr(),
                            )
                        ],
                        timestamp=IsNow(tz=UTC),
                        run_id=IsStr(),
                        conversation_id=IsStr(),
                    ),
                ]
            )
            assert result.usage == snapshot(
                RunUsage(
                    requests=2,
                    input_tokens=103,
                    output_tokens=10,
                    tool_calls=1,
                )
            )
            succeeded = True
            async for _ in result.stream_text(debounce_by=None):
                pass

    assert succeeded


async def test_streamed_output_tokens_limit_matches_run() -> None:
    """Regression test for #11854: a streamed `TestModel` run stays within an output token limit `run()` stays within."""
    agent = Agent(TestModel())

    @agent.tool_plain
    async def ret_a(x: str) -> str:
        return f'{x}-apple'

    run_result = await agent.run('Hello')
    assert run_result.usage == snapshot(RunUsage(input_tokens=103, output_tokens=14, requests=2, tool_calls=1))

    limits = UsageLimits(output_tokens_limit=run_result.usage.output_tokens)
    async with agent.run_stream('Hello', usage_limits=limits) as stream_result:
        await stream_result.get_output()

    assert stream_result.usage == run_result.usage


async def test_stream_text_enforces_output_token_limit_mid_stream() -> None:
    # Regression: `_stream_response_text` previously iterated `self._raw_stream_response`
    # directly, bypassing the usage-checking wrapper in `AgentStream.__aiter__`, so
    # `UsageLimitExceeded` would not raise during `stream_text()` even when the output
    # token limit was exceeded mid-stream.
    async def stream_function(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield 'one'
        yield 'two'
        yield 'three'

    agent = Agent(FunctionModel(stream_function=stream_function))

    collected: list[str] = []
    with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the output_tokens_limit of 2')):
        async with agent.run_stream('hi', usage_limits=UsageLimits(output_tokens_limit=2)) as result:
            async for text in result.stream_text(delta=True, debounce_by=None):
                collected.append(text)

    assert 0 < len(collected) < 3


def test_usage_so_far() -> None:
    test_agent = Agent(TestModel())

    with pytest.raises(
        UsageLimitExceeded, match=re.escape('Exceeded the total_tokens_limit of 105 (total_tokens=163)')
    ):
        test_agent.run_sync(
            'Hello, this prompt exceeds the request tokens limit.',
            usage_limits=UsageLimits(total_tokens_limit=105),
            usage=RunUsage(input_tokens=50, output_tokens=50),
        )


def test_usage_has_values_ignores_zero_details() -> None:
    """`has_values()` must treat an all-zero `details` dict as no values, per its docstring.

    A non-empty `details` dict is truthy, so the previous `any(asdict(...).values())` returned True
    even when every count was zero. This pins the pure-method behavior directly; no model is involved,
    so there is no VCR test to write.
    """
    assert RunUsage().has_values() is False
    assert RunUsage(details={'reasoning_tokens': 0}).has_values() is False
    assert RunUsage(input_tokens=1).has_values() is True
    assert RunUsage(details={'reasoning_tokens': 3}).has_values() is True
    # RequestUsage shares the same UsageBase implementation.
    assert RequestUsage(details={'x': 0}).has_values() is False


async def test_multi_agent_usage_no_incr():
    delegate_agent = Agent(TestModel(), output_type=int)

    controller_agent1 = Agent(TestModel())
    run_1_usages: list[RunUsage] = []

    @controller_agent1.tool
    async def delegate_to_other_agent1(ctx: RunContext, sentence: str) -> int:
        delegate_result = await delegate_agent.run(sentence)
        delegate_usage = delegate_result.usage
        run_1_usages.append(delegate_usage)
        assert delegate_usage == snapshot(RunUsage(requests=1, input_tokens=51, output_tokens=4))
        return delegate_result.output

    result1 = await controller_agent1.run('foobar')
    assert result1.output == snapshot('{"delegate_to_other_agent1":0}')
    run_1_usages.append(result1.usage)
    assert result1.usage == snapshot(RunUsage(requests=2, input_tokens=103, output_tokens=13, tool_calls=1))
    assert result1.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='foobar', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='delegate_to_other_agent1',
                        args={'sentence': 'a'},
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent1',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='delegate_to_other_agent1',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent1',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"delegate_to_other_agent1":0}')],
                usage=RequestUsage(input_tokens=52, output_tokens=8),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    controller_agent2 = Agent(TestModel())

    @controller_agent2.tool
    async def delegate_to_other_agent2(ctx: RunContext, sentence: str) -> int:
        delegate_result = await delegate_agent.run(sentence, usage=ctx.usage)
        delegate_usage = delegate_result.usage
        assert delegate_usage == snapshot(RunUsage(requests=2, input_tokens=102, output_tokens=9))
        return delegate_result.output

    result2 = await controller_agent2.run('foobar')
    assert result2.output == snapshot('{"delegate_to_other_agent2":0}')
    assert result2.usage == snapshot(RunUsage(requests=3, input_tokens=154, output_tokens=17, tool_calls=1))
    assert result2.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='foobar', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='delegate_to_other_agent2',
                        args={'sentence': 'a'},
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent2',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='delegate_to_other_agent2',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent2',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"delegate_to_other_agent2":0}')],
                usage=RequestUsage(input_tokens=52, output_tokens=8),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # confirm the usage from result2 is the sum of the usage from result1
    assert result2.usage == functools.reduce(operator.add, run_1_usages)

    result1_usage = result1.usage
    result1_usage.details = {'custom1': 10, 'custom2': 20, 'custom3': 0}
    assert result1_usage.opentelemetry_attributes() == {
        'gen_ai.usage.input_tokens': 103,
        'gen_ai.usage.output_tokens': 13,
        'gen_ai.usage.details.custom1': 10,
        'gen_ai.usage.details.custom2': 20,
        'gen_ai.usage.details.custom3': 0,
    }


def test_usage_opentelemetry_attributes_include_zero_details():
    """A zero-valued detail is a real measurement and must survive the OTel mapping.

    Providers report `reasoning_tokens=0` when a reasoning model didn't think on a given request;
    dropping it makes "didn't reason" indistinguishable from "doesn't report reasoning tokens".
    First-class token names stay excluded from `details.*` even at zero.
    """
    usage = RequestUsage(
        input_tokens=100,
        output_tokens=50,
        details={'reasoning_tokens': 0, 'input_tokens': 0, 'output_tokens': 0},
    )
    assert usage.opentelemetry_attributes() == {
        'gen_ai.usage.input_tokens': 100,
        'gen_ai.usage.output_tokens': 50,
        'gen_ai.usage.details.reasoning_tokens': 0,
    }

    # Provider data can put a `None` in `details` despite the `dict[str, int]` annotation, and `None` is
    # not a valid OTel attribute value, so it's the one thing the guard still drops.
    usage.details = {'reasoning_tokens': 0, 'unreported_tokens': None}  # pyright: ignore[reportAttributeAccessIssue]
    assert usage.opentelemetry_attributes() == {
        'gen_ai.usage.input_tokens': 100,
        'gen_ai.usage.output_tokens': 50,
        'gen_ai.usage.details.reasoning_tokens': 0,
    }


def test_opentelemetry_attributes_excludes_first_class_token_details():
    """`details` entries named like a first-class token attribute must never be emitted under `details.*`.

    Adapters stash `input_tokens`/`output_tokens` in `details` for different reasons (Anthropic's
    streaming carry-forward and pre-compaction raw counts, Cohere's billed units), but the name
    collides with the first-class `gen_ai.usage.{input,output}_tokens` attributes. Emitting the value
    under both makes consumers like Langfuse sum them and double-count tokens and cost, regardless of
    whether the two values happen to match. They stay accessible on `RequestUsage.details`; only the
    ambiguous OTel emission is dropped. Not reachable through the public API since it depends on an
    adapter leaving these keys in `details`, so pinned directly on the OTel attribute mapping.
    """
    usage = RequestUsage(
        input_tokens=100,
        output_tokens=50,
        # A matching value (Anthropic exact-copy case) and a differing one (Cohere billed-units /
        # Anthropic compaction case) are both dropped: the colliding name is what makes them ambiguous.
        details={'input_tokens': 100, 'output_tokens': 42, 'reasoning_tokens': 10},
    )
    assert usage.opentelemetry_attributes() == {
        'gen_ai.usage.input_tokens': 100,
        'gen_ai.usage.output_tokens': 50,
        'gen_ai.usage.details.reasoning_tokens': 10,
    }


async def test_multi_agent_usage_sync():
    """As in `test_multi_agent_usage_async`, with a sync tool."""
    controller_agent = Agent(TestModel())

    @controller_agent.tool
    def delegate_to_other_agent(ctx: RunContext, sentence: str) -> int:
        new_usage = RunUsage(requests=5, input_tokens=2, output_tokens=3)
        ctx.usage.incr(new_usage)
        return 0

    result = await controller_agent.run('foobar')
    assert result.output == snapshot('{"delegate_to_other_agent":0}')
    assert result.usage == snapshot(RunUsage(requests=7, input_tokens=105, output_tokens=16, tool_calls=1))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='foobar', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='delegate_to_other_agent',
                        args={'sentence': 'a'},
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='delegate_to_other_agent',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__delegate_to_other_agent',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"delegate_to_other_agent":0}')],
                usage=RequestUsage(input_tokens=52, output_tokens=8),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_request_usage_basics():
    usage = RequestUsage()
    assert usage.output_audio_tokens == 0
    assert usage.requests == 1


def test_usage_arbitrary_fields():
    usage = RequestUsage(future_tokens=1, label='original')

    assert usage == snapshot(RequestUsage(future_tokens=1, label='original'))
    assert usage == RequestUsage(future_tokens=1, label='original')
    assert usage != RequestUsage(future_tokens=2, label='original')
    assert usage != object()
    assert RunUsage(requests=0, future_tokens=1) == snapshot(RunUsage(future_tokens=1))
    assert RunUsage(requests=0) == RunUsage()

    result = usage + RequestUsage(future_tokens=2, label='increment')
    assert result == RequestUsage(future_tokens=3, label='original')


@pytest.mark.parametrize('usage_type', [RequestUsage, RunUsage])
def test_usage_arbitrary_fields_pydantic_roundtrip(
    usage_type: type[RequestUsage] | type[RunUsage],
):
    usage = usage_type(
        input_tokens=5,
        details={'reasoning_tokens': 3},
        future_tokens=42,
        label='original',
        zero_tokens=0,
    )
    adapter = TypeAdapter(usage_type)

    loaded = adapter.validate_json(adapter.dump_json(usage))
    assert loaded == usage
    assert loaded.__dict__['future_tokens'] == 42
    assert adapter.validate_python(usage) is usage


@pytest.mark.parametrize('usage_type', [RequestUsage, RunUsage])
def test_usage_reserved_fields_not_loaded_as_arbitrary(
    usage_type: type[RequestUsage] | type[RunUsage],
):
    loaded = TypeAdapter(usage_type).validate_python({'input_tokens': 5, 'cache_hit_ratio': 0.5})

    assert loaded == usage_type(input_tokens=5)
    assert 'cache_hit_ratio' not in loaded.__dict__


@pytest.mark.parametrize('usage_type', [RequestUsage, RunUsage])
def test_usage_details_none_deserialization(
    usage_type: type[RequestUsage] | type[RunUsage],
):
    loaded = TypeAdapter(usage_type).validate_python({'details': None})

    assert loaded.details == {}


@pytest.mark.parametrize('usage_type', [RequestUsage, RunUsage])
def test_usage_legacy_token_aliases_deserialization(
    usage_type: type[RequestUsage] | type[RunUsage],
):
    """Usage stored under the pre-rename token names still counts on both usage classes.

    `RunUsage` redeclared the token fields without the validation aliases `UsageBase` carries, so a
    stored payload read back with zeroed counts and a `UsageLimits` check let a run spend past a budget
    the stored totals had already crossed. Parametrizing over both classes pins their parity.

    Not a VCR test: this exercises stored-payload validation and the `UsageLimits` check entirely
    in-process, with no provider request, so no cassette applies.
    """
    adapter = TypeAdapter(usage_type)
    legacy = adapter.validate_json(b'{"request_tokens":15,"response_tokens":6}')

    assert legacy == usage_type(input_tokens=15, output_tokens=6)
    assert legacy.total_tokens == 21

    # The current names win when a payload carries both spellings, and a `None` legacy count reads as zero.
    assert adapter.validate_python(
        {'input_tokens': 7, 'request_tokens': 15, 'output_tokens': 8, 'response_tokens': 6}
    ) == usage_type(input_tokens=7, output_tokens=8)
    assert adapter.validate_python({'request_tokens': None, 'response_tokens': None}) == usage_type()

    # Stored usage is written back under the current names only.
    serialized = json.loads(adapter.dump_json(legacy))
    assert (serialized['input_tokens'], serialized['output_tokens']) == (15, 6)
    assert 'request_tokens' not in serialized
    assert 'response_tokens' not in serialized

    if usage_type is RunUsage:
        assert isinstance(legacy, RunUsage)
        with pytest.raises(UsageLimitExceeded, match='total_tokens_limit of 20'):
            UsageLimits(total_tokens_limit=20).check_before_request(legacy)


def test_usage_arbitrary_fields_pydantic_serialization_filters():
    class ArbitraryValue(BaseModel):
        included: int
        excluded: int

    adapter = TypeAdapter(RequestUsage)
    usage = RequestUsage(
        input_tokens=5,
        future_tokens=42,
        label=None,
        breakdown={'a': 1, 'b': 2},
        model=ArbitraryValue(included=1, excluded=2),
        timestamp=datetime(2020, 1, 2),
        unknown=object(),
    )

    assert adapter.dump_python(usage, include={'input_tokens'}) == {'input_tokens': 5}
    assert adapter.dump_python(
        usage,
        include={'input_tokens', 'future_tokens', 'label'},
        exclude_none=True,
    ) == {'input_tokens': 5, 'future_tokens': 42}

    serialized = adapter.dump_python(usage, exclude={'future_tokens'})
    assert 'future_tokens' not in serialized
    assert serialized['label'] is None
    assert adapter.dump_python(usage, include={'future_tokens': True}) == {'future_tokens': 42}
    assert 'future_tokens' not in adapter.dump_python(
        usage,
        exclude={'future_tokens': ...},  # pyright: ignore[reportArgumentType]
    )

    assert adapter.dump_python(usage, include={'breakdown': {'a'}}) == {'breakdown': {'a': 1}}
    assert adapter.dump_python(usage, exclude={'breakdown': {'a'}})['breakdown'] == {'b': 2}
    assert adapter.dump_python(
        usage,
        mode='json',
        include={'model': {'included'}, 'timestamp': True, 'unknown': True},
        fallback=lambda _: 'fallback',
    ) == {
        'model': {'included': 1},
        'timestamp': '2020-01-02T00:00:00',
        'unknown': 'fallback',
    }


def test_usage_pydantic_core_serialization_subclass():
    @dataclass(repr=False, init=False, eq=False)
    class CustomUsage(RequestUsage):
        custom_tokens: int = 7

    usage = CustomUsage(future_tokens=42)

    assert to_jsonable_python(usage) == snapshot(
        {
            'input_tokens': 0,
            'cache_write_tokens': 0,
            'cache_write_1h_tokens': 0,
            'cache_read_tokens': 0,
            'output_tokens': 0,
            'output_reasoning_tokens': 0,
            'input_audio_tokens': 0,
            'cache_audio_read_tokens': 0,
            'output_audio_tokens': 0,
            'audio_seconds': 0.0,
            'details': {},
            'cost': None,
            'custom_tokens': 7,
            'future_tokens': 42,
        }
    )


def test_cache_hit_ratio():
    """Pure arithmetic on usage fields -- no model request to record."""
    assert RequestUsage(input_tokens=1000, cache_read_tokens=900).cache_hit_ratio == 0.9
    assert RequestUsage().cache_hit_ratio == 0.0
    assert RequestUsage(input_tokens=1000).cache_hit_ratio == 0.0

    run_usage = RunUsage()
    run_usage.incr(RequestUsage(input_tokens=1000, cache_read_tokens=900))
    run_usage.incr(RequestUsage(input_tokens=500, cache_read_tokens=300))
    assert run_usage.cache_hit_ratio == 0.8


def test_add_usages():
    usage = RunUsage(
        requests=2,
        input_tokens=10,
        output_tokens=20,
        output_audio_tokens=70,
        cache_read_tokens=30,
        cache_write_tokens=40,
        input_audio_tokens=50,
        cache_audio_read_tokens=60,
        tool_calls=3,
        details={
            'custom1': 10,
            'custom2': 20,
        },
    )
    assert usage + usage == snapshot(
        RunUsage(
            requests=4,
            input_tokens=20,
            output_tokens=40,
            cache_write_tokens=80,
            cache_read_tokens=60,
            input_audio_tokens=100,
            output_audio_tokens=140,
            cache_audio_read_tokens=120,
            tool_calls=6,
            details={'custom1': 20, 'custom2': 40},
        )
    )
    assert usage + RunUsage() == usage
    assert RunUsage() + RunUsage() == RunUsage()


def test_output_audio_tokens_increment():
    """Test that output_audio_tokens is correctly incremented in _incr_usage_tokens."""
    usage1 = RequestUsage(
        input_tokens=10,
        output_tokens=20,
        output_audio_tokens=15,
    )
    usage2 = RequestUsage(
        input_tokens=5,
        output_tokens=10,
        output_audio_tokens=8,
    )
    result = usage1 + usage2
    assert result.output_audio_tokens == 23
    assert result.input_tokens == 15
    assert result.output_tokens == 30

    # Also test through RunUsage.incr with RequestUsage
    run_usage = RunUsage(requests=1, output_audio_tokens=10)
    run_usage.incr(RequestUsage(output_audio_tokens=5))
    assert run_usage.output_audio_tokens == 15


def test_add_usages_with_none_detail_value():
    """Test that None values in details are skipped when incrementing usage."""
    usage = RunUsage(
        requests=1,
        input_tokens=10,
        output_tokens=20,
        details={'reasoning_tokens': 5},
    )

    # Create a usage with None in details (simulating model response with missing detail)
    incr_usage = RunUsage(
        requests=1,
        input_tokens=5,
        output_tokens=10,
    )
    # Manually set a None value in details to simulate edge case from model responses
    incr_usage.details = {'reasoning_tokens': None, 'other_tokens': 10}  # type: ignore[dict-item]

    result = usage + incr_usage
    assert result == snapshot(
        RunUsage(
            requests=2,
            input_tokens=15,
            output_tokens=30,
            details={'reasoning_tokens': 5, 'other_tokens': 10},
        )
    )


def test_add_request_usages_does_not_mutate_original():
    """Test that __add__ does not mutate the original object's details dict (issue #4605)."""
    u1 = RequestUsage(input_tokens=10, details={'reasoning_tokens': 5})
    u2 = RequestUsage(input_tokens=20, details={'reasoning_tokens': 3})

    result = u1 + u2

    # The result should have the summed details
    assert result.details == {'reasoning_tokens': 8}
    # The original must NOT be mutated
    assert u1.details == {'reasoning_tokens': 5}
    # They must be independent dict objects
    assert u1.details is not result.details


def test_add_run_usages_does_not_mutate_original():
    """Test that __add__ does not mutate the original object's details dict (issue #4605)."""
    r1 = RunUsage(requests=1, input_tokens=10, details={'reasoning_tokens': 50})
    r2 = RunUsage(requests=1, input_tokens=20, details={'reasoning_tokens': 30})

    result = r1 + r2

    assert result.details == {'reasoning_tokens': 80}
    assert r1.details == {'reasoning_tokens': 50}
    assert r1.details is not result.details


def test_add_usage_repeated_calls_stable():
    """Test that repeated __add__ calls return consistent results (issue #4605).

    This simulates `AgentStream.usage` being read multiple times:
        return self._initial_run_ctx_usage + self._raw_stream_response.usage
    """
    initial = RunUsage(requests=1, input_tokens=500, details={})
    stream = RequestUsage(input_tokens=500, output_tokens=200, details={'reasoning_tokens': 150})

    results = [initial + stream for _ in range(3)]

    # All calls must return the same values
    for r in results:
        assert r.details == {'reasoning_tokens': 150}
    # The initial usage must remain unchanged
    assert initial.details == {}


async def test_tool_call_limit() -> None:
    test_agent = Agent(TestModel())

    @test_agent.tool_plain
    async def ret_a(x: str) -> str:
        return f'{x}-apple'

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next tool call(s) would exceed the tool_calls_limit of 0 (tool_calls=1).'),
    ):
        await test_agent.run('Hello', usage_limits=UsageLimits(tool_calls_limit=0))

    result = await test_agent.run('Hello', usage_limits=UsageLimits(tool_calls_limit=1))
    assert result.usage == snapshot(RunUsage(requests=2, input_tokens=103, output_tokens=14, tool_calls=1))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id='pyd_ai_tool_call_id__ret_a')],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='ret_a',
                        content='a-apple',
                        tool_call_id='pyd_ai_tool_call_id__ret_a',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=52, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_output_tool_not_counted() -> None:
    """Test that output tools are not counted in tool_calls usage metric."""
    test_agent = Agent(TestModel())

    @test_agent.tool_plain
    async def regular_tool(x: str) -> str:
        return f'{x}-processed'

    class MyOutput(BaseModel):
        result: str

    result_regular = await test_agent.run('test')
    assert result_regular.usage == snapshot(RunUsage(requests=2, input_tokens=103, output_tokens=14, tool_calls=1))
    assert result_regular.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='regular_tool', args={'x': 'a'}, tool_call_id='pyd_ai_tool_call_id__regular_tool'
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='regular_tool',
                        content='a-processed',
                        tool_call_id='pyd_ai_tool_call_id__regular_tool',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"regular_tool":"a-processed"}')],
                usage=RequestUsage(input_tokens=52, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    test_agent_with_output = Agent(TestModel(), output_type=ToolOutput(MyOutput))

    @test_agent_with_output.tool_plain
    async def another_regular_tool(x: str) -> str:
        return f'{x}-processed'

    result_output = await test_agent_with_output.run('test')

    assert result_output.usage == snapshot(RunUsage(requests=2, input_tokens=103, output_tokens=15, tool_calls=1))
    assert result_output.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='another_regular_tool',
                        args={'x': 'a'},
                        tool_call_id='pyd_ai_tool_call_id__another_regular_tool',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='another_regular_tool',
                        content='a-processed',
                        tool_call_id='pyd_ai_tool_call_id__another_regular_tool',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'result': 'a'},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=52, output_tokens=10),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_output_tool_allowed_at_limit() -> None:
    """Test that output tools can be called even when at the tool_calls_limit."""

    class MyOutput(BaseModel):
        result: str

    def call_output_after_regular(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('regular_tool', {'x': 'test'}, 'call_1'),
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        else:
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'result': 'success'}, 'call_2'),
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

    test_agent = Agent(FunctionModel(call_output_after_regular), output_type=ToolOutput(MyOutput))

    @test_agent.tool_plain
    async def regular_tool(x: str) -> str:
        return f'{x}-processed'

    result = await test_agent.run('test', usage_limits=UsageLimits(tool_calls_limit=1))

    assert result.output.result == 'success'
    assert result.usage == snapshot(RunUsage(requests=2, input_tokens=20, output_tokens=10, tool_calls=1))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='regular_tool', args={'x': 'test'}, tool_call_id='call_1')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:call_output_after_regular:',
                model_id='function:function:call_output_after_regular:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='regular_tool',
                        content='test-processed',
                        tool_call_id='call_1',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args={'result': 'success'}, tool_call_id='call_2', tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:call_output_after_regular:',
                model_id='function:function:call_output_after_regular:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='call_2',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_failed_tool_calls_not_counted() -> None:
    """Test that failed tool calls (raising ModelRetry) are not counted in usage or against limits."""
    test_agent = Agent(TestModel())

    call_count = 0

    @test_agent.tool_plain
    async def flaky_tool(x: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ModelRetry('Temporary failure, please retry')
        return f'{x}-success'

    result = await test_agent.run('test', usage_limits=UsageLimits(tool_calls_limit=1))
    assert call_count == 2
    assert result.usage == snapshot(RunUsage(requests=3, input_tokens=168, output_tokens=29, tool_calls=1))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='flaky_tool', args={'x': 'a'}, tool_call_id='pyd_ai_tool_call_id__flaky_tool'
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Temporary failure, please retry',
                        tool_name='flaky_tool',
                        tool_call_id='pyd_ai_tool_call_id__flaky_tool',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='flaky_tool', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=58, output_tokens=10),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='flaky_tool',
                        content='a-success',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"flaky_tool":"a-success"}')],
                usage=RequestUsage(input_tokens=59, output_tokens=14),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_parallel_tool_calls_limit_enforced():
    """Parallel tool calls must not exceed the limit and should raise immediately."""
    executed_tools: list[str] = []

    model_call_count = 0

    def test_model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_call_count
        model_call_count += 1

        if model_call_count == 1:
            # First response: 5 parallel tool calls (within limit)
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_a', {}, 'call_1'),
                    ToolCallPart('tool_b', {}, 'call_2'),
                    ToolCallPart('tool_c', {}, 'call_3'),
                    ToolCallPart('tool_a', {}, 'call_4'),
                    ToolCallPart('tool_b', {}, 'call_5'),
                ]
            )
        else:
            assert model_call_count == 2
            # Second response: 3 parallel tool calls (would exceed limit of 6)
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_c', {}, 'call_6'),
                    ToolCallPart('tool_a', {}, 'call_7'),
                    ToolCallPart('tool_b', {}, 'call_8'),
                ]
            )

    test_model = FunctionModel(test_model_function)
    agent = Agent(test_model)

    @agent.tool_plain
    async def tool_a() -> str:
        await asyncio.sleep(0.01)
        executed_tools.append('a')
        return 'result a'

    @agent.tool_plain
    async def tool_b() -> str:
        await asyncio.sleep(0.01)
        executed_tools.append('b')
        return 'result b'

    @agent.tool_plain
    async def tool_c() -> str:
        await asyncio.sleep(0.01)
        executed_tools.append('c')
        return 'result c'

    # Run with tool call limit of 6; expecting an error when trying to execute 3 more tools
    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next tool call(s) would exceed the tool_calls_limit of 6 (tool_calls=8).'),
    ):
        await agent.run('Use tools', usage_limits=UsageLimits(tool_calls_limit=6))

    # Only the first batch of 5 tools should have executed
    assert len(executed_tools) == 5


async def test_tool_calls_limit_counts_calls_approved_inline():
    """Calls a `HandleDeferredToolCalls` handler approves count against `tool_calls_limit` before they run.

    Approving on resume with `deferred_tool_results` already counted them, and calls without `requires_approval`
    are counted before any runs, so none of the approved calls run either.

    This is about the framework's own deferred-call accounting, which is deterministic and independent of any provider,
    so a `FunctionModel` stands in for a recorded run.
    """
    executed: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('Deleted.')])  # pragma: no cover
        return ModelResponse(parts=[ToolCallPart('delete', {}, tool_call_id=f'call_{i}') for i in range(3)])

    def approve_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})

    agent = Agent(FunctionModel(model), deps_type=type(None), capabilities=[HandleDeferredToolCalls(approve_all)])

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        executed.append('delete')  # pragma: no cover
        return 'deleted'  # pragma: no cover

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next tool call(s) would exceed the tool_calls_limit of 2 (tool_calls=3).'),
    ):
        await agent.run('Delete', usage_limits=UsageLimits(tool_calls_limit=2))
    assert executed == []


async def test_tool_calls_limit_counts_plain_and_inline_approved_calls_together():
    """In a batch mixing plain calls and calls approved inline, the approved calls count on top of the plain ones.

    The plain calls run first and are counted as they run, so the check before the approved calls sees them: two of
    each under a limit of 3 runs the plain calls and none of the approved ones.

    This is the framework's own tool-call accounting, with no provider-specific request to record, so a
    `FunctionModel` stands in for a recorded run.
    """
    executed: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('Done.')])  # pragma: no cover
        return ModelResponse(
            parts=[
                *(ToolCallPart('read', {}, tool_call_id=f'read_{i}') for i in range(2)),
                *(ToolCallPart('delete', {}, tool_call_id=f'delete_{i}') for i in range(2)),
            ]
        )

    def approve_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})

    agent = Agent(FunctionModel(model), deps_type=type(None), capabilities=[HandleDeferredToolCalls(approve_all)])

    @agent.tool_plain
    def read() -> str:
        executed.append('read')
        return 'read'

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        executed.append('delete')  # pragma: no cover
        return 'deleted'  # pragma: no cover

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('The next tool call(s) would exceed the tool_calls_limit of 3 (tool_calls=4).'),
    ):
        await agent.run('Read, then delete', usage_limits=UsageLimits(tool_calls_limit=3))
    assert executed == ['read', 'read']


@pytest.mark.parametrize(('approve', 'tool_calls_limit', 'expected_executed'), [(True, 3, 3), (False, 1, 0)])
async def test_tool_calls_limit_inline_approvals_within_limit(
    approve: bool, tool_calls_limit: int, expected_executed: int
):
    """Approved calls that fit under the limit run and are counted once; denied calls aren't counted.

    The limit check for deferred calls runs in the run loop before any request is sent, independent of any provider,
    so a `FunctionModel` stands in for a recorded run.
    """
    executed: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('Done.')])
        return ModelResponse(parts=[ToolCallPart('delete', {}, tool_call_id=f'call_{i}') for i in range(3)])

    def handler(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approvals={call.tool_call_id: approve for call in requests.approvals})

    agent = Agent(FunctionModel(model), deps_type=type(None), capabilities=[HandleDeferredToolCalls(handler)])

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        executed.append('delete')
        return 'deleted'

    result = await agent.run('Delete', usage_limits=UsageLimits(tool_calls_limit=tool_calls_limit))
    assert result.output == 'Done.'
    assert len(executed) == expected_executed
    assert result.usage.tool_calls == expected_executed


async def _assert_no_tool_calls_reserved(usage: RunUsage) -> None:
    """A run sharing `usage` can still make the one call left under its limit, so no call is left reserved."""
    agent = Agent(TestModel())

    @agent.tool_plain
    def noop() -> None:
        pass

    await agent.run('Go', usage=usage, usage_limits=UsageLimits(tool_calls_limit=usage.tool_calls + 1))


def _delegating_agent(*, delegations: int, child_tool_calls: int) -> Agent[object, str]:
    """A parent that delegates `delegations` tasks in parallel to a child run sharing its usage and limits."""

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls_made = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if calls_made < child_tool_calls:
            return ModelResponse(parts=[ToolCallPart('work', tool_call_id=f'work_{calls_made}')])
        return ModelResponse(parts=[TextPart('worked')])

    child = Agent(FunctionModel(child_model))

    @child.tool_plain
    async def work() -> str:
        await asyncio.sleep(0)  # let the sibling delegates interleave
        return 'done'

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate', tool_call_id=f'delegate_{i}') for i in range(delegations)]
            )
        return ModelResponse(parts=[TextPart('all delegated')])

    parent = Agent(FunctionModel(parent_model))

    @parent.tool
    async def delegate(ctx: RunContext[object]) -> str:
        result = await child.run('Work', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output

    return parent


@pytest.mark.parametrize(
    ('delegations', 'child_tool_calls', 'tool_calls_limit'),
    [
        pytest.param(2, 1, 4, id='parallel'),
        pytest.param(1, 2, 3, id='sequential'),
    ],
)
async def test_tool_calls_limit_is_exact_across_runs_sharing_usage(
    delegations: int, child_tool_calls: int, tool_calls_limit: int
) -> None:
    """Delegate runs sharing the parent's usage count the delegating calls and each other's calls in flight.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs calls held in flight at chosen points a recording can't order.
    """
    agent = _delegating_agent(delegations=delegations, child_tool_calls=child_tool_calls)
    usage = RunUsage()
    result = await agent.run('Delegate', usage=usage, usage_limits=UsageLimits(tool_calls_limit=tool_calls_limit))
    assert result.output == 'all delegated'
    assert usage.tool_calls == tool_calls_limit
    await _assert_no_tool_calls_reserved(usage)

    # One tool call fewer and a delegate's call is refused, where it used to be counted only after it ran.
    agent = _delegating_agent(delegations=delegations, child_tool_calls=child_tool_calls)
    usage = RunUsage()
    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape(
            f'The next tool call(s) would exceed the tool_calls_limit of {tool_calls_limit - 1} '
            f'(tool_calls={tool_calls_limit}).'
        ),
    ):
        await agent.run('Delegate', usage=usage, usage_limits=UsageLimits(tool_calls_limit=tool_calls_limit - 1))
    assert usage.tool_calls < tool_calls_limit - 1
    await _assert_no_tool_calls_reserved(usage)


async def test_tool_call_counted_inside_another_keeps_its_reservation() -> None:
    """A delegate's own counted call releases only its own reservation, not the delegating call's.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs calls held in flight at chosen points a recording can't order.
    """

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', tool_call_id='work')])
        return ModelResponse(parts=[TextPart('worked')])

    child = Agent(FunctionModel(child_model))

    @child.tool_plain
    def work() -> str:
        return 'done'

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('delegate', tool_call_id='delegate')])
        return ModelResponse(parts=[TextPart('delegated')])

    parent = Agent(FunctionModel(parent_model))

    @parent.tool
    async def delegate(ctx: RunContext[object]) -> str:
        # Without limits of its own, the delegate reserves nothing, but its call is still counted.
        result = await child.run('Work', usage=ctx.usage)
        # The delegating call is still reserved, so a second delegate's call would take the tree past the limit.
        with pytest.raises(UsageLimitExceeded):
            await child.run('Work', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output

    usage = RunUsage()
    await parent.run('Delegate', usage=usage, usage_limits=UsageLimits(tool_calls_limit=2))
    assert usage.tool_calls == 2
    await _assert_no_tool_calls_reserved(usage)


async def test_tool_call_approved_with_override_args_is_released_once_counted() -> None:
    """An approval's `override_args` replace the call part, but its reservation is still released when it's counted.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs calls held in flight at chosen points a recording can't order.
    """

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', tool_call_id='work')])
        return ModelResponse(parts=[TextPart('worked')])

    child = Agent(FunctionModel(child_model))

    @child.tool_plain
    def work() -> str:
        return 'done'

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('quick', {'value': 'original'}, tool_call_id='quick'),
                    ToolCallPart('delegate', tool_call_id='delegate'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    parent = Agent(FunctionModel(parent_model), output_type=[str, DeferredToolRequests])

    quick_ran = asyncio.Event()

    @parent.tool_plain(requires_approval=True)
    def quick(value: str) -> str:
        quick_ran.set()
        return value

    @parent.tool(requires_approval=True)
    async def delegate(ctx: RunContext[object]) -> str:
        await quick_ran.wait()  # start the delegate once `quick` is counted
        result = await child.run('Work', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output

    first = await parent.run('Go')
    assert isinstance(first.output, DeferredToolRequests)
    usage = RunUsage()
    result = await parent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(
            approvals={'quick': ToolApproved(override_args={'value': 'overridden'}), 'delegate': True}
        ),
        usage=usage,
        usage_limits=UsageLimits(tool_calls_limit=3),
    )
    assert result.output == 'done'
    assert usage.tool_calls == 3
    await _assert_no_tool_calls_reserved(usage)


async def test_tool_call_denied_on_resume_is_released_before_it_would_run() -> None:
    """A call denied on resume never runs, so a delegate running alongside it isn't charged for it.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs calls held in flight at chosen points a recording can't order.
    """

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', tool_call_id='work')])
        return ModelResponse(parts=[TextPart('worked')])

    child = Agent(FunctionModel(child_model))

    @child.tool_plain
    def work() -> str:
        return 'done'

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('denied', tool_call_id='denied'), ToolCallPart('delegate', tool_call_id='delegate')]
            )
        return ModelResponse(parts=[TextPart('done')])

    parent = Agent(FunctionModel(parent_model), output_type=[str, DeferredToolRequests])

    @parent.tool_plain(requires_approval=True)
    def denied() -> str:
        raise AssertionError('denied calls never run')  # pragma: no cover

    @parent.tool(requires_approval=True)
    async def delegate(ctx: RunContext[object]) -> str:
        result = await child.run('Work', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output

    first = await parent.run('Go')
    assert isinstance(first.output, DeferredToolRequests)
    usage = RunUsage()
    result = await parent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'denied': False, 'delegate': True}),
        usage=usage,
        usage_limits=UsageLimits(tool_calls_limit=2),
    )
    assert result.output == 'done'
    assert usage.tool_calls == 2
    await _assert_no_tool_calls_reserved(usage)


async def test_tool_calls_limit_counts_call_approved_inline() -> None:
    """A call that defers is released from the batch, and counted once it's approved inline and runs.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs calls held in flight at chosen points a recording can't order.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('guarded', tool_call_id='guarded')])
        return ModelResponse(parts=[TextPart('done')])

    async def approve(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults:
        return DeferredToolResults(approvals={call.tool_call_id: True for call in requests.approvals})

    agent = Agent(FunctionModel(model), capabilities=[HandleDeferredToolCalls(handler=approve)])

    @agent.tool
    def guarded(ctx: RunContext[object]) -> str:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return 'ran'

    usage = RunUsage()
    result = await agent.run('Go', usage=usage, usage_limits=UsageLimits(tool_calls_limit=1))
    assert result.output == 'done'
    assert usage.tool_calls == 1
    await _assert_no_tool_calls_reserved(usage)


def test_usage_unknown_provider():
    assert RequestUsage.extract({}, provider='unknown', provider_url='', provider_fallback='') == RequestUsage()


def test_usage_limits_explicit_zero():
    """Explicit 0 token limits round-trip correctly (regression: zero is not coerced to None)."""
    limits = UsageLimits(input_tokens_limit=0)
    assert limits.input_tokens_limit == 0

    limits = UsageLimits(output_tokens_limit=0)
    assert limits.output_tokens_limit == 0

    limits = UsageLimits()
    assert limits.input_tokens_limit is None

    limits = UsageLimits(input_tokens_limit=100)
    assert limits.input_tokens_limit == 100


@pytest.mark.parametrize(
    ('stream', 'usage_limits'),
    [
        (False, UsageLimits(input_tokens_limit=10)),
        (False, UsageLimits(output_tokens_limit=1)),
        (False, UsageLimits(cost_limit=Decimal('0.00001'))),
        # Token limits are also checked while a response streams, so only the cost limit reaches the post-stream check.
        (True, UsageLimits(cost_limit=Decimal('0.00001'))),
    ],
    ids=['input-tokens', 'output-tokens', 'cost', 'cost-streamed'],
)
@pytest.mark.parametrize('prompt', [None, 'Carry on.'], ids=['resume', 'new-prompt'])
async def test_response_over_limit_is_kept_in_captured_messages(
    stream: bool, usage_limits: UsageLimits, prompt: str | None
) -> None:
    """The response that crosses a token or cost limit was already billed, so it's kept in the captured messages.

    The run stopped before acting on it, so it's interrupted: continuing without a new prompt runs its tool calls,
    and continuing with one closes them out. Neither requests the response again.
    """
    calls = 0
    tool_calls = 0
    returned: list[ModelResponse] = []

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            returned.append(ModelResponse(parts=[ToolCallPart('add', '{"a": 1, "b": 2}', tool_call_id='call-1')]))
            return returned[0]
        return ModelResponse(parts=[TextPart('3')])

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        nonlocal calls
        calls += 1
        yield {0: DeltaToolCall(name='add', json_args='{"a": 1, "b": 2}', tool_call_id='call-1')}

    async def drain_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    # A model name genai-prices knows, so the response is priced.
    agent = Agent(FunctionModel(model_function, stream_function=stream_function, model_name='gpt-4o'))

    @agent.tool_plain
    def add(a: int, b: int) -> int:
        nonlocal tool_calls
        tool_calls += 1
        return a + b

    run_usage = RunUsage()
    with capture_run_messages() as messages:
        with pytest.raises(UsageLimitExceeded):
            await agent.run(
                'What is 1 + 2?',
                usage=run_usage,
                usage_limits=usage_limits,
                event_stream_handler=drain_events if stream else None,
            )

    assert calls == 1
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is 1 + 2?', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='add', args='{"a": 1, "b": 2}', tool_call_id='call-1')],
                # Streamed and non-streamed `FunctionModel` responses estimate usage differently.
                usage=IsInstance(RequestUsage),
                model_name='gpt-4o',
                model_id='function:gpt-4o',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )
    # The response is committed to history, so its step is counted.
    assert run_usage.requests == 1
    # Only the committed copy is marked: a response object the model or a hook returned is left as it was.
    assert [response.state for response in returned] == ([] if stream else ['complete'])

    result = await agent.run(prompt, message_history=messages)

    assert result.output == '3'
    assert calls == 2
    new_parts = [part for message in result.new_messages() for part in message.parts]
    if prompt is None:
        assert tool_calls == 1
        assert new_parts == snapshot(
            [
                ToolReturnPart(tool_name='add', content=3, tool_call_id='call-1', timestamp=IsDatetime()),
                TextPart(content='3'),
            ]
        )
    else:
        assert tool_calls == 0
        assert new_parts == snapshot(
            [UserPromptPart(content='Carry on.', timestamp=IsDatetime()), TextPart(content='3')]
        )
        # The new prompt closed out the over-limit response's tool call before it was sent.
        assert result.all_messages()[2] == snapshot(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='add',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call-1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=IsDatetime(),
                        outcome='interrupted',
                    )
                ]
            )
        )


# ── per_request_input_tokens_limit ──────────────────────────────────────


def test_per_request_input_tokens_limit_post_response() -> None:
    """When count_tokens_before_request=False (default), the limit is checked
    against the provider-reported input_tokens after the response."""
    test_agent = Agent(TestModel())

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('Exceeded the per_request_input_tokens_limit of 5 (request_input_tokens=51)'),
    ):
        test_agent.run_sync('Hello', usage_limits=UsageLimits(per_request_input_tokens_limit=5))


def test_per_request_input_tokens_limit_not_exceeded() -> None:
    """When per-request input tokens are below the limit, no error is raised."""
    test_agent = Agent(TestModel())

    result = test_agent.run_sync('Hello', usage_limits=UsageLimits(per_request_input_tokens_limit=100))
    assert result.output == 'success (no tool calls)'


def test_per_request_input_tokens_limit_is_not_cumulative() -> None:
    """The limit applies to each request's input independently, not the running total.

    A multi-request run whose cumulative input exceeds the limit still succeeds,
    because no single request's input does. An equivalent cumulative
    `input_tokens_limit` raises on the same run, which pins the difference.
    """

    async def tool_a() -> str:
        return 'done'

    async def tool_b() -> str:
        return 'done'

    def build_agent() -> Agent[None]:
        return Agent(TestModel(call_tools=['tool_a', 'tool_b']), tools=[tool_a, tool_b])

    # No single request's input exceeds 100, so the per-request limit does not fire...
    result = build_agent().run_sync('run tools', usage_limits=UsageLimits(per_request_input_tokens_limit=100))
    assert result.usage == snapshot(RunUsage(input_tokens=106, output_tokens=14, requests=2, tool_calls=2))
    assert result.usage.input_tokens > 100  # ...even though the cumulative input does exceed 100

    # An equivalent cumulative limit raises on the same run, proving the checks differ.
    with pytest.raises(
        UsageLimitExceeded, match=re.escape('Exceeded the input_tokens_limit of 100 (input_tokens=106)')
    ):
        build_agent().run_sync('run tools', usage_limits=UsageLimits(input_tokens_limit=100))


async def test_per_request_input_tokens_limit_streaming() -> None:
    """The limit is enforced while streaming, mirroring `input_tokens_limit`.

    `run_stream` fetches the first event on entry, so the limit raises as soon as the
    request's input token count is known rather than only at the post-response check.
    Like `input_tokens_limit`, this bites for providers that report input usage at stream
    start; for those that report it at the end it falls through to the post-response
    check. `TestModel` reports it up front.
    """
    agent = Agent(TestModel(custom_output_text='a longer streamed reply that would be consumed'))

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('Exceeded the per_request_input_tokens_limit of 5 (request_input_tokens=51)'),
    ):
        # run_stream aborts on entry once the request's input size is known, so the body never runs
        async with agent.run_stream('Hello', usage_limits=UsageLimits(per_request_input_tokens_limit=5)):
            pass  # pragma: no cover


@pytest.mark.parametrize(
    'limits',
    [UsageLimits(output_tokens_limit=1000), UsageLimits(per_request_input_tokens_limit=1000)],
    ids=['output_tokens', 'per_request_input_tokens'],
)
async def test_streamed_token_limit_check_does_not_build_the_response(
    limits: UsageLimits, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building the response costs more the longer it gets, so the per-event limit check must not do it.

    Not a VCR test: a cassette records requests and responses, and can't observe how often the response is built.
    """

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for _ in range(20):
            yield 'word '

    builds = 0
    original_get = StreamedResponse.get

    def counting_get(self: StreamedResponse) -> ModelResponse:
        nonlocal builds
        builds += 1
        return original_get(self)

    monkeypatch.setattr(StreamedResponse, 'get', counting_get)
    agent = Agent(FunctionModel(stream_function=stream_function))

    async def builds_while_streaming(usage_limits: UsageLimits | None) -> int:
        nonlocal builds
        counted: list[int] = []
        async with agent.iter('Hello', usage_limits=usage_limits) as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        builds = 0
                        async for _ in stream:
                            pass
                        counted.append(builds)
        [count] = counted
        return count

    assert await builds_while_streaming(limits) == await builds_while_streaming(None)


@dataclass
class _UsageAfterLastEventStream(StreamedResponse):
    """Streams an image, then reports the request's usage, as a provider's trailing usage-only chunk does.

    A file part has no deltas, so it gets no `PartEndEvent`: no event follows the usage.
    """

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        yield self._parts_manager.handle_part(
            vendor_part_id=0, part=FilePart(content=BinaryImage(data=b'fake-png', media_type='image/png'))
        )
        self._usage = RequestUsage(input_tokens=100, output_tokens=5)

    @property
    def model_name(self) -> str:
        return 'usage-after-last-event'

    @property
    def provider_name(self) -> None:
        return None

    @property
    def provider_url(self) -> None:
        return None

    @property
    def timestamp(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)


class _UsageAfterLastEventModel(Model):
    """A streaming image model whose usage arrives after its last event, so no per-event limit check sees it."""

    def __init__(self) -> None:
        super().__init__(profile=ModelProfile(supports_image_output=True))
        self.calls = 0

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        raise NotImplementedError  # pragma: no cover

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self.calls += 1
        yield _UsageAfterLastEventStream(model_request_parameters=model_request_parameters)

    @property
    def model_name(self) -> str:
        return 'usage-after-last-event'

    @property
    def system(self) -> str:
        return 'test'


async def _drain_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


async def test_per_request_input_tokens_limit_streaming_usage_after_last_event() -> None:
    """For a provider that reports input usage at the end of the stream, the limit falls through to the post-response check.

    The response was billed, so it's kept in the messages, interrupted.
    """
    agent = Agent(_UsageAfterLastEventModel(), output_type=BinaryImage)

    with capture_run_messages() as messages:
        with pytest.raises(
            UsageLimitExceeded,
            match=re.escape('Exceeded the per_request_input_tokens_limit of 50 (request_input_tokens=100)'),
        ):
            await agent.run(
                'Hello',
                usage_limits=UsageLimits(per_request_input_tokens_limit=50),
                event_stream_handler=_drain_events,
            )

    response = messages[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'interrupted'


async def test_per_request_input_tokens_limit_stops_a_wrap_model_request_retry_usage_after_last_event() -> None:
    """A response over the limit isn't requested again when `wrap_model_request` asks for a retry.

    Its usage arrives after its last event, so the limit is only known once the stream has finished.
    """

    class RetryEveryResponse(AbstractCapability[object]):
        async def wrap_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            await handler(request_context)
            raise ModelRetry('try again')

    model = _UsageAfterLastEventModel()
    agent = Agent(model, output_type=BinaryImage, capabilities=[RetryEveryResponse()])

    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape('Exceeded the per_request_input_tokens_limit of 50 (request_input_tokens=100)'),
    ):
        await agent.run(
            'Hello', usage_limits=UsageLimits(per_request_input_tokens_limit=50), event_stream_handler=_drain_events
        )

    assert model.calls == 1


# --- Cost pricing helpers and cost limits ---------------------------------------------------------
#
# `TestModel`/`FunctionModel` are unknown to genai-prices, so most pricing helpers and cost-limit guards are
# exercised directly here. Public graph wiring is covered below for the unpriceable-run warning and in
# `tests/models/test_anthropic.py` against a priceable model.


def test_calculate_price_for_usage_provider_name():
    price = calculate_price_for_usage(RequestUsage(input_tokens=1000), model_name='gpt-4o', provider_name='openai')
    assert price.total_price == snapshot(Decimal('0.0025'))


def test_calculate_price_for_usage_provider_api_url():
    price = calculate_price_for_usage(
        RequestUsage(input_tokens=1000), model_name='gpt-4o', provider_api_url='https://api.openai.com/v1'
    )
    assert price.total_price == snapshot(Decimal('0.0025'))


def test_calculate_price_for_usage_api_url_falls_back_to_provider_name():
    """An unresolvable `provider_api_url` raises `LookupError` internally and falls back to `provider_name`."""
    price = calculate_price_for_usage(
        RequestUsage(input_tokens=1000),
        model_name='gpt-4o',
        provider_api_url='https://nope.invalid/v1',
        provider_name='openai',
    )
    assert price.total_price == snapshot(Decimal('0.0025'))


def test_best_effort_price_known_model():
    price = best_effort_price(RequestUsage(input_tokens=1000), model_name='gpt-4o', provider_name='openai')
    assert price is not None
    assert price.total_price == snapshot(Decimal('0.0025'))


def test_best_effort_price_without_model_name_returns_none():
    """A response with no model name (e.g. synthetic, from a capability) has nothing to look up."""
    assert best_effort_price(RequestUsage(input_tokens=10), model_name=None) is None


def test_best_effort_price_unknown_model_returns_none():
    """Pricing must never fail a run: an unknown model yields `None` instead of raising `LookupError`."""
    assert best_effort_price(RequestUsage(input_tokens=10), model_name='function', provider_name='function') is None


def test_best_effort_price_unpriceable_usage_returns_none():
    """genai-prices raises `ValueError` for a breakdown it can't decompose; that must degrade, not warn.

    `cache_read_tokens` is a subset of `input_tokens`, so exceeding it implies a negative uncached
    remainder. This drives the real `calc_price` rather than a monkeypatched exception, so it also pins
    that genai-prices still signals this with `ValueError`.
    """
    usage = RequestUsage(input_tokens=100, cache_read_tokens=150, output_tokens=10)
    with warnings.catch_warnings():
        warnings.simplefilter('error', CostCalculationFailedWarning)
        assert best_effort_price(usage, model_name='gpt-4o', provider_name='openai') is None


def test_best_effort_price_unexpected_error_warns(monkeypatch: pytest.MonkeyPatch):
    """An unexpected (non-lookup) pricing error is downgraded to a warning, never raised."""

    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError('kaboom')

    monkeypatch.setattr('pydantic_ai._genai_prices.calc_price', boom)
    with pytest.warns(CostCalculationFailedWarning, match='Failed to get cost: RuntimeError: kaboom'):
        price = best_effort_price(RequestUsage(input_tokens=10), model_name='gpt-4o', provider_name='openai')
    assert price is None


def test_check_cost_disabled_by_default():
    """The default `cost_limit` is `None`, so a run with a real cost is not constrained (regression: not 0)."""
    assert UsageLimits().cost_limit is None
    UsageLimits().check_cost(RunUsage(cost=Decimal('1.23')))


def test_check_cost_warns_when_no_cost_available():
    with pytest.warns(CostNotFoundWarning, match='`cost_limit` is set but cannot be enforced'):
        UsageLimits(cost_limit=Decimal('0.01')).check_cost(RunUsage())


async def test_completed_run_warns_when_cost_unavailable() -> None:
    with pytest.warns(CostNotFoundWarning, match='`cost_limit` is set but cannot be enforced'):
        result = await Agent(TestModel()).run('hello', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))
    assert result.usage.cost is None


def test_check_cost_can_skip_unavailable_cost_warning(recwarn: pytest.WarningsRecorder):
    UsageLimits(cost_limit=Decimal('0.01')).check_cost(RunUsage(), warn_if_cost_unavailable=False)
    assert [w for w in recwarn.list if issubclass(w.category, CostNotFoundWarning)] == []


def test_check_cost_within_limit_is_silent(recwarn: pytest.WarningsRecorder):
    UsageLimits(cost_limit=Decimal('0.01')).check_cost(RunUsage(cost=Decimal('0.005')))
    assert [w for w in recwarn.list if issubclass(w.category, CostNotFoundWarning)] == []


async def test_cost_not_found_warning_waits_until_run_is_complete(recwarn: pytest.WarningsRecorder):
    calls = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='noop', args={}, tool_call_id='call-1')], usage=RequestUsage()
            )
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.005')))

    agent = Agent(FunctionModel(model_function))

    @agent.tool_plain
    def noop() -> None:
        pass

    result = await agent.run('go', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))

    assert result.usage.cost == Decimal('0.005')
    assert [w for w in recwarn.list if issubclass(w.category, CostNotFoundWarning)] == []


def test_check_cost_exceeded():
    with pytest.raises(
        UsageLimitExceeded, match=re.escape("Exceeded the `cost_limit` of 0.01 (`usage.cost`=Decimal('0.02'))")
    ):
        UsageLimits(cost_limit=Decimal('0.01')).check_cost(RunUsage(cost=Decimal('0.02')))


def test_check_before_request_cost_exceeded():
    with pytest.raises(
        UsageLimitExceeded,
        match=re.escape("The next request would exceed the `cost_limit` of 0.01 (`cost`=Decimal('0.02'))"),
    ):
        UsageLimits(cost_limit=Decimal('0.01')).check_before_request(RunUsage(cost=Decimal('0.02')))


def test_check_before_request_cost_within_limit():
    UsageLimits(cost_limit=Decimal('0.01')).check_before_request(RunUsage(cost=Decimal('0.005')))


# The tests below are not VCR tests: the defect is core's own `Decimal` arithmetic, so a recorded
# provider response would pin nothing. A `FunctionModel` reports the sub-cent costs a caller's lowered
# `decimal` precision used to round away, which hid the accumulated cost from `UsageLimits.cost_limit`.
def test_cost_limit_enforced_under_lowered_decimal_precision() -> None:
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.01004')))

    with localcontext() as ctx:
        ctx.prec = 3
        with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the `cost_limit` of 0.01')):
            Agent(FunctionModel(model_function)).run_sync('go', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))
        assert getcontext().prec == 3


def test_accumulated_cost_stays_exact_under_lowered_decimal_precision() -> None:
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if sum(isinstance(m, ModelResponse) for m in messages) < 1:
            return ModelResponse(parts=[ToolCallPart('ping', {})], usage=RequestUsage(cost=Decimal('100.000')))
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.00004')))

    agent = Agent(FunctionModel(model_function))

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    with localcontext() as ctx:
        ctx.prec = 6
        result = agent.run_sync('go')
        assert getcontext().prec == 6

    assert result.usage.cost == Decimal('100.00004')


def test_cost_limit_equality_still_allowed_under_lowered_decimal_precision() -> None:
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.01')))

    with localcontext() as ctx:
        ctx.prec = 3
        result = Agent(FunctionModel(model_function)).run_sync(
            'go', usage_limits=UsageLimits(cost_limit=Decimal('0.01'))
        )
        assert getcontext().prec == 3

    assert result.usage.cost == Decimal('0.01')


def test_usage_difference_stays_exact_under_lowered_decimal_precision() -> None:
    before = RunUsage(cost=Decimal('1'))
    after = RunUsage(cost=Decimal('1.01004'))

    with localcontext() as ctx:
        ctx.prec = 3
        delta = after - before
        assert getcontext().prec == 3
        with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the `cost_limit` of 0.0100')):
            UsageLimits(cost_limit=Decimal('0.0100')).check_cost(delta)

    assert delta.cost == Decimal('0.01004')


def test_resumed_response_cost_stays_exact_under_lowered_decimal_precision() -> None:
    """A run resuming a suspended response counts the merged cost less what the suspended part already cost."""

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(cost=Decimal('0.01004')))

    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('go'),
        ModelResponse(parts=[TextPart('working')], usage=RequestUsage(cost=Decimal('1')), state='suspended'),
    ]

    with localcontext() as ctx:
        ctx.prec = 3
        with pytest.raises(UsageLimitExceeded, match=re.escape('Exceeded the `cost_limit` of 0.0100')):
            Agent(FunctionModel(model_function)).run_sync(
                message_history=history, usage_limits=UsageLimits(cost_limit=Decimal('0.0100'))
            )
        assert getcontext().prec == 3


async def test_streamed_usage_cost_stays_exact_under_lowered_decimal_precision() -> None:
    """While a response streams, `result.usage` adds its estimated price to the cost the run already has."""

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    agent = Agent(FunctionModel(stream_function=stream_function, model_name='gpt-4o'))

    with localcontext() as ctx:
        ctx.prec = 3
        async with agent.run_stream('go', usage=RunUsage(cost=Decimal('100'))) as result:
            cost = result.usage.cost
            assert getcontext().prec == 3

    assert cost is not None
    assert cost > Decimal('100')


def test_higher_decimal_precision_is_kept_for_cost() -> None:
    """A caller's precision above the floor applies, so a cost needing more than 28 digits stays exact."""
    with localcontext() as ctx:
        ctx.prec = 40
        total = RunUsage(cost=Decimal('1234567890123456789012345678.1'))
        total.incr(RequestUsage(cost=Decimal('0.2')))
        delta = total - RunUsage(cost=Decimal('0.1'))
        assert getcontext().prec == 40

    assert total.cost == Decimal('1234567890123456789012345678.3')
    assert delta.cost == Decimal('1234567890123456789012345678.2')


async def test_calling_usage_like_a_v1_method_warns_and_returns_the_usage():
    """`result.usage()` from V1 code warns instead of raising `TypeError`, which `except Exception` would hide."""
    agent = Agent(TestModel())
    result = await agent.run('Hello')

    with pytest.warns(PydanticAIDeprecationWarning, match=re.escape('use `.usage` instead of `.usage()`')):
        usage = result.usage()  # pyright: ignore[reportDeprecated]
    assert usage is result.usage

    async with agent.run_stream('Hello') as stream:
        await stream.get_output()
    # A stream builds its usage on each access, so this compares values rather than identity.
    with pytest.warns(PydanticAIDeprecationWarning, match=re.escape('use `.usage` instead of `.usage()`')):
        assert stream.usage() == stream.usage  # pyright: ignore[reportDeprecated]


def _request_delegating_agent(*, delegations: int, child_model: FunctionModel) -> Agent[object, str]:
    """A parent that delegates `delegations` tasks in parallel to a child run sharing its usage and limits."""
    child = Agent(child_model)

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate', tool_call_id=f'delegate_{i}') for i in range(delegations)]
            )
        return ModelResponse(parts=[TextPart('all delegated')])

    parent = Agent(FunctionModel(parent_model))

    @parent.tool
    async def delegate(ctx: RunContext[object]) -> str:
        result = await child.run('Work', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output

    return parent


async def _assert_no_requests_reserved(usage: RunUsage) -> None:
    """A run sharing `usage` can still make the one request left under its limit, so no request is left reserved."""
    await Agent(TestModel()).run('Go', usage=usage, usage_limits=UsageLimits(request_limit=usage.requests + 1))


@pytest.mark.parametrize(
    ('delegations', 'request_limit', 'expected_sent'),
    [
        pytest.param(2, 4, 2, id='within-the-limit'),
        pytest.param(5, 3, 2, id='parallel-past-the-limit'),
        pytest.param(2, 3, 2, id='one-past-the-limit'),
    ],
)
async def test_request_limit_is_exact_across_runs_sharing_usage(
    delegations: int, request_limit: int, expected_sent: int
) -> None:
    """Delegate runs sharing the parent's usage count each other's requests in flight, so the limit isn't passed.

    A child's request is held in flight until every delegate has sent one, or one is refused, so the delegates overlap
    however the event loop schedules them.

    Not a VCR test: it pins the framework's own reservation bookkeeping across runs sharing a `RunUsage`, which is
    deterministic and provider-independent, and needs requests held in flight at chosen points a recording can't order.
    """
    sent = 0
    all_sent = asyncio.Event()

    async def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal sent
        sent += 1
        if sent == delegations:
            all_sent.set()
        await all_sent.wait()
        return ModelResponse(parts=[TextPart('worked')])

    agent = _request_delegating_agent(delegations=delegations, child_model=FunctionModel(child_model))
    usage = RunUsage()
    if delegations <= request_limit - 2:
        result = await agent.run('Delegate', usage=usage, usage_limits=UsageLimits(request_limit=request_limit))
        assert result.output == 'all delegated'
        assert usage.requests == request_limit
    else:
        with pytest.raises(
            UsageLimitExceeded, match=f'The next request would exceed the request_limit of {request_limit}'
        ):
            await agent.run('Delegate', usage=usage, usage_limits=UsageLimits(request_limit=request_limit))
    assert sent == expected_sent
    await _assert_no_requests_reserved(usage)


class _Suspend(BaseException):
    """Stands in for the exception a durable engine raises to wait, which isn't an `Exception`."""


@pytest.mark.parametrize(
    'failure',
    [
        pytest.param(RuntimeError('boom'), id='error'),
        pytest.param(asyncio.CancelledError(), id='cancel'),
        pytest.param(_Suspend(), id='suspend'),
    ],
)
async def test_failed_request_releases_its_reservation(failure: BaseException) -> None:
    """A request that fails, is cancelled or suspends the run leaves nothing reserved, and isn't counted.

    A suspended run must not keep its reservation across the suspension, or the run that resumes counts it twice.

    Not a VCR test: it pins the framework's own reservation bookkeeping, which is deterministic and
    provider-independent, and the failures can't be recorded from a provider.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise failure

    usage = RunUsage()
    with pytest.raises(type(failure)):
        await Agent(FunctionModel(model)).run('Go', usage=usage, usage_limits=UsageLimits(request_limit=1))
    assert usage.requests == 0
    assert reserved_requests(usage) == 0
    await _assert_no_requests_reserved(usage)


class _NestedRunBeforeRequest(AbstractCapability[object]):
    """Runs a nested agent on the shared usage and limits from `before_model_request`."""

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await Agent(TestModel()).run('nested', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return request_context  # pragma: no cover - the nested run is refused first


class _NestedRunWrappingRequest(AbstractCapability[object]):
    """Runs a nested agent on the shared usage and limits from `wrap_model_request`."""

    async def wrap_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        await Agent(TestModel()).run('nested', usage=ctx.usage, usage_limits=ctx.usage_limits)
        return await handler(request_context)  # pragma: no cover - the nested run is refused first


@pytest.mark.parametrize('capability', [_NestedRunBeforeRequest(), _NestedRunWrappingRequest()])
async def test_nested_run_from_a_model_request_hook_counts_the_parents_in_flight_request(
    capability: AbstractCapability[object],
) -> None:
    """A run started from a model-request hook on the shared usage sees the parent's reserved request.

    Under `request_limit=1` the parent's request holds the only slot, so the nested run is refused before it
    sends a second request.

    Not a VCR test: it pins the framework's own reservation bookkeeping, which is deterministic and
    provider-independent.
    """
    usage = RunUsage()
    with pytest.raises(UsageLimitExceeded, match='The next request would exceed the request_limit of 1'):
        await Agent(TestModel(), capabilities=[capability]).run(
            'Go', usage=usage, usage_limits=UsageLimits(request_limit=1)
        )
    assert usage.requests == 0
    await _assert_no_requests_reserved(usage)


async def test_in_flight_request_stays_out_of_usage_and_the_serialized_run_context() -> None:
    """While a request is in flight it's reserved in the ledger only: `RunUsage` and the run context a durable unit gets don't carry it.

    A durable unit's `RunContext` is rebuilt from `usage` and `usage_limits`, so the limits it's handed leave out the
    reserved request instead, and the unit's copy of `usage` is the run's own.

    Not a VCR test: it pins the framework's own reservation bookkeeping, which is deterministic and
    provider-independent, and reads the run context in the middle of a request.
    """
    seen: list[tuple[RunUsage, RunUsage, UsageLimits | None, int]] = []

    class Peek(AbstractCapability[object]):
        async def wrap_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            serialized = DurableRunContext.serialize_run_context(ctx)
            seen.append(
                (
                    deepcopy(ctx.usage),
                    deepcopy(serialized['usage']),
                    serialized['usage_limits'],
                    reserved_requests(ctx.usage),
                )
            )
            return await handler(request_context)

    usage = RunUsage()
    await Agent(TestModel(), capabilities=[Peek()]).run('Go', usage=usage, usage_limits=UsageLimits(request_limit=5))
    [(usage_in_flight, serialized_usage, serialized_limits, reserved)] = seen
    assert usage_in_flight == RunUsage()
    assert reserved == 1
    assert serialized_usage == RunUsage()
    assert serialized_limits == UsageLimits(request_limit=4)
    assert reserved_requests(usage) == 0
