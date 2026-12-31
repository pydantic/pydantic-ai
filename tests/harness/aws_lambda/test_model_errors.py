"""A model step's error reaches workflow code with its own class, though the SDK fails the step with its own error that
keeps only the message; and a request a retry can't fix isn't retried (#13318)."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator

import pytest
from aws_durable_execution_sdk_python.config import Duration
from aws_durable_execution_sdk_python.exceptions import DurableExecutionsError
from aws_durable_execution_sdk_python.retries import RetryDecision, RetryPresets
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, RunUsage
from pydantic_ai.capabilities import ModelFallback, NativeCompaction
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    ModelRequestRejectedError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

from .conftest import FakeDurableContext


class _ApplicationModelError(ModelHTTPError):
    """A model error class an application defines, which only Pydantic AI's own classes are rebuilt as."""


class _Out(BaseModel):
    x: int


def _answer_out(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'x': 1})])


def _falling_back_agent(primary: FunctionModel) -> Agent[None, _Out]:
    """An agent whose model request falls back to `backup` on the error `primary` fails with."""
    return Agent(
        primary,
        name='a',
        output_type=_Out,
        capabilities=[ModelFallback('backup'), AWSLambdaDurability(models={'backup': FunctionModel(_answer_out)})],
    )


class TestModelErrorsAcrossSteps:
    """A model step's error reaches workflow code with its own class, though the SDK fails the step with its own
    error that keeps only the message; and a request a retry can't fix isn't retried (#13318)."""

    def test_unsupported_feature_falls_back_without_a_retry(self) -> None:
        """A model whose profile can't serve Tool Output raises `ModelFeatureUnsupportedError` in its step, which
        fails once and reaches `ModelFallback` as itself."""
        agent = _falling_back_agent(
            FunctionModel(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=False))
        )
        ctx = FakeDurableContext(sdk_failures=True)

        result = run_durable(lambda: agent.run('go'), context=ctx)

        assert result.output == _Out(x=1)
        assert ctx.retry_decisions == [('a__model.request', 1, False)]
        [failed] = ctx.failed
        assert not isinstance(failed.error, ModelAPIError)

    def test_rejected_request_fails_once_and_replays_as_itself(self) -> None:
        def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError.for_category(
                ModelRequestRejectedError, status_code=400, model_name='primary', body={'error': 'bad request'}
            )

        agent = Agent(FunctionModel(reject), name='a', capabilities=[AWSLambdaDurability()])
        first = FakeDurableContext(sdk_failures=True)
        with pytest.raises(ModelRequestRejectedError) as raised:
            run_durable(lambda: agent.run('go'), context=first)
        assert first.retry_decisions == [('a__model.request', 1, False)]
        assert isinstance(raised.value, ModelHTTPError)
        assert (raised.value.status_code, raised.value.body) == (400, {'error': 'bad request'})

        # A replay serves the failed step from its checkpoint and raises the same error.
        resumed = FakeDurableContext(journal=first.operations, sdk_failures=True)
        with pytest.raises(ModelRequestRejectedError):
            run_durable(lambda: agent.run('go'), context=resumed)
        assert resumed.invoked == []

    def test_retried_server_error_falls_back_once_retries_run_out(self) -> None:
        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary')

        ctx = FakeDurableContext(sdk_failures=True)

        result = run_durable(lambda: _falling_back_agent(FunctionModel(unavailable)).run('go'), context=ctx)

        assert result.output == _Out(x=1)
        # The SDK's default strategy retries five times, and then the step fails with the server error.
        assert ctx.retry_decisions == [('a__model.request', attempt, attempt < 6) for attempt in range(1, 7)]

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(ModelHTTPError(500, 'primary', body=b'\xff'), id='unencodable-body'),
            pytest.param(_ApplicationModelError(500, 'primary'), id='application-defined-class'),
        ],
    )
    def test_error_that_cant_cross_fails_as_the_sdks_error(self, error: ModelHTTPError) -> None:
        def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise error

        agent = Agent(
            FunctionModel(fail),
            name='a',
            capabilities=[AWSLambdaDurability(step_config={'retry_strategy': RetryPresets.none()})],
        )
        with pytest.raises(DurableExecutionsError) as raised:
            run_durable(lambda: agent.run('go'), context=FakeDurableContext(sdk_failures=True))
        assert str(raised.value) == str(error)

    def test_unusable_response_crosses_without_its_body(self) -> None:
        def empty(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelEmptyResponseError('primary', 'The model returned an empty response.', body={'completion': 'x'})

        agent = Agent(FunctionModel(empty), name='a', capabilities=[AWSLambdaDurability()])
        ctx = FakeDurableContext(sdk_failures=True)
        with pytest.raises(ModelEmptyResponseError) as raised:
            run_durable(lambda: agent.run('go'), context=ctx)
        # The SDK records and shows the failed step's message, which leaves the response body out, as `str()` does.
        assert raised.value.body is None
        [failed] = ctx.failed
        assert 'completion' not in str(failed.error)
        assert ctx.retry_decisions == [('a__model.request', 1, False)]

    def test_compaction_error_crosses_as_itself(self) -> None:
        """A model error from a compaction step, which isn't timed like a request's, crosses as itself too."""

        class RejectingCompaction(FunctionModel):
            async def compact_messages(
                self, request_context: ModelRequestContext, *, instructions: str | None = None
            ) -> ModelResponse:
                raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

        model = RejectingCompaction(_answer_out, profile=ModelProfile(supports_compaction_on_demand=True))
        agent = Agent(model, name='a', capabilities=[NativeCompaction(), AWSLambdaDurability()])
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('Hello')]),
            ModelResponse(parts=[TextPart('Hello!')]),
        ]
        ctx = FakeDurableContext(sdk_failures=True)

        with pytest.raises(ModelRequestRejectedError):
            run_durable(lambda: agent.run('go', message_history=history, compact=True), context=ctx)
        assert ctx.retry_decisions == [('a__model.compact_messages', 1, False)]

    def test_stream_through_a_fallback_model_fails_as_itself(self) -> None:
        """A stream a `FallbackModel` candidate failed after output reaches the run as the model error, still marked as
        having streamed, so `ModelFallback` doesn't fall back from it and its usage counts, even through the SDK's
        step error."""
        answered: list[str] = []

        async def backup(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            # A stream that produced output isn't fallen back from.
            answered.append('backup')  # pragma: no cover
            yield 'from backup'  # pragma: no cover

        async def primary(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"x": ')}
            raise ModelHTTPError(500, 'primary')

        async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for _ in stream:
                pass

        agent = Agent(
            FallbackModel(FunctionModel(stream_function=primary, model_name='primary')),
            name='a',
            deps_type=type(None),
            output_type=_Out,
            capabilities=[
                ModelFallback('backup'),
                AWSLambdaDurability(
                    models={'backup': FunctionModel(stream_function=backup, model_name='backup')},
                    event_stream_handler=handler,
                    step_config={'retry_strategy': RetryPresets.none()},
                ),
            ],
        )
        usage = RunUsage()

        with pytest.raises(ModelHTTPError):
            run_durable(lambda: agent.run('go', usage=usage), context=FakeDurableContext(sdk_failures=True))
        assert answered == []
        assert usage.requests == 1

    def test_user_retry_strategy_sees_the_model_error(self) -> None:
        seen: list[type[Exception]] = []

        def strategy(error: Exception, attempts_made: int) -> RetryDecision:
            seen.append(type(error))
            return RetryDecision.no_retry()

        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary')

        agent = Agent(
            FunctionModel(unavailable),
            name='a',
            capabilities=[AWSLambdaDurability(step_config={'retry_strategy': strategy})],
        )
        with pytest.raises(ModelHTTPError):
            run_durable(lambda: agent.run('go'), context=FakeDurableContext(sdk_failures=True))
        assert seen == [ModelHTTPError]


class _FailingCountModel(FunctionModel):
    """A model whose token count refuses the request, or fails with `error`."""

    def __init__(self, error: ModelHTTPError | None) -> None:
        super().__init__(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=error is not None))
        self.error = error
        self.counts = 0

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        self.counts += 1
        # A real model refuses what its profile can't serve here, before it sends anything.
        self.prepare_request(model_settings, model_request_parameters)
        assert self.error is not None
        raise self.error


_REJECTED = ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

_COUNT_ERRORS = [
    pytest.param(None, ModelFeatureUnsupportedError, 1, id='refusal'),
    pytest.param(_REJECTED, type(_REJECTED), 1, id='400'),
    pytest.param(ModelHTTPError(500, 'primary'), ModelHTTPError, 6, id='500'),
]


@pytest.mark.parametrize(('error', 'raised_as', 'attempts'), _COUNT_ERRORS)
def test_token_count_error_crosses_as_itself(
    error: ModelHTTPError | None, raised_as: type[Exception], attempts: int
) -> None:
    model = _FailingCountModel(error)
    agent = Agent(model, name='a', output_type=_Out, capabilities=[AWSLambdaDurability()])
    ctx = FakeDurableContext(sdk_failures=True)

    with pytest.raises(Exception) as raised:
        run_durable(lambda: agent.run('go', usage_limits=UsageLimits(count_tokens_before_request=True)), context=ctx)

    assert (type(raised.value), model.counts) == (raised_as, attempts)


def test_token_count_retry_waits_the_model_errors_retry_after() -> None:
    model = _FailingCountModel(ModelHTTPError(429, 'primary', headers={'Retry-After': '30'}))
    agent = Agent(model, name='a', output_type=_Out, capabilities=[AWSLambdaDurability()])
    ctx = FakeDurableContext()

    with pytest.raises(Exception):
        run_durable(lambda: agent.run('go', usage_limits=UsageLimits(count_tokens_before_request=True)), context=ctx)

    [operation] = ctx.failed
    assert operation.name == 'a__model.count_tokens'
    assert operation.config is not None and operation.config.retry_strategy is not None
    assert isinstance(operation.error, Exception)
    assert operation.config.retry_strategy(operation.error, 1) == RetryDecision.retry(Duration(seconds=30))
