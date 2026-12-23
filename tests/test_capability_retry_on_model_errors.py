"""The `RetryOnModelErrors` capability.

These are offline tests with `FunctionModel` rather than recorded requests to providers: which errors are retried,
how long the agent waits between attempts and what each attempt records doesn't depend on the provider, and a
scripted model can fail on cue with the normalized errors every model raises. Custom waits are recorded through
`Agent.using_sleep` rather than slept; the tests that exercise the default sleep intercept `anyio.sleep` instead.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import AsyncIterator, Generator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart, _agent_graph
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import (
    TRANSIENT_MODEL_ERRORS,
    BatchModelRequests,
    Hooks,
    ModelFallback,
    RetryOnModelErrors,
)
from pydantic_ai.exceptions import (
    ContentFilterError,
    FallbackExceptionGroup,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelRequestTimeout,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    OutputTokenLimitExceeded,
    RetryModelRequest,
    UnsupportedSettingWarning,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import ModelRequestAttempt
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.batch import BatchRequest, EncodedBatchRequest
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .batch_utils import FAST_BATCH_SETTINGS, SlowBatchTestModel
from .clock_utils import Clock
from .durable_exec.test_durable_unit_side_effects import JournalDurability


def _http_error(
    category: type[ModelRateLimitError | ModelQuotaExceededError | ModelUnavailableError | ModelServerError],
    model_name: str,
    *,
    status_code: int = 503,
    headers: dict[str, str] | None = None,
) -> ModelHTTPError:
    return ModelHTTPError.for_category(category, status_code=status_code, model_name=model_name, headers=headers)


def _flaky(name: str, errors: list[Exception], answered: list[str]) -> FunctionModel:
    """A model that raises each of `errors` in turn, then answers."""
    remaining = list(errors)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append(name)
        if remaining:
            raise remaining.pop(0)
        return ModelResponse(parts=[TextPart(f'{name} answered')])

    return FunctionModel(respond, model_name=name)


@contextmanager
def _recorded_sleeps() -> Generator[list[float]]:
    """Record the waits the agent makes between attempts instead of sleeping."""
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    with Agent.using_sleep(sleep):
        yield delays


@pytest.fixture
def stock_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(anyio, 'sleep', sleep)
    return delays


def _kinds(attempts: Sequence[ModelRequestAttempt] | None) -> list[tuple[str, str, str | None, float | None]]:
    return [(a.model_name, a.kind, (a.error or '').split(':')[0] or None, a.retry_after) for a in attempts or []]


async def test_retries_a_transient_error_on_the_same_model():
    """A server error is retried on the same model, which the answering response lists as retried attempts."""
    answered: list[str] = []
    model = _flaky('primary', [_http_error(ModelServerError, 'primary', status_code=500)] * 2, answered)
    agent = Agent(model, capabilities=[RetryOnModelErrors()])

    with _recorded_sleeps() as delays:
        result = await agent.run('x')

    assert result.output == 'primary answered'
    assert answered == ['primary'] * 3
    assert _kinds(result.response.failed_attempts) == snapshot(
        [('primary', 'retry', 'ModelServerError', None), ('primary', 'retry', 'ModelServerError', None)]
    )
    # A step counts once, however many attempts it took.
    assert result.usage.requests == 1
    # Exponential backoff from `initial_delay`, with up to half of each wait taken off as jitter.
    assert len(delays) == 2
    assert 0.5 <= delays[0] <= 1
    assert 1 <= delays[1] <= 2


async def test_gives_up_after_max_attempts():
    """Once `max_attempts` attempts have failed, the last error is raised as is."""
    answered: list[str] = []
    errors: list[Exception] = [ModelConnectionError('primary', f'reset {i}') for i in range(5)]
    agent = Agent(_flaky('primary', errors, answered), capabilities=[RetryOnModelErrors(max_attempts=4)])

    with _recorded_sleeps() as delays, pytest.raises(ModelConnectionError, match='reset 3'):
        await agent.run('x')

    assert answered == ['primary'] * 4
    assert len(delays) == 3


@pytest.mark.parametrize('custom_sleep', [False, True], ids=['default sleep', 'custom sleep'])
async def test_only_skips_default_sleep_at_the_graph_attempt_limit(
    monkeypatch: pytest.MonkeyPatch, stock_sleeps: list[float], custom_sleep: bool
):
    monkeypatch.setattr(_agent_graph, 'MAX_MODEL_REQUEST_ATTEMPTS', 3)
    answered: list[str] = []
    primary = _flaky('primary', [ModelOverloadedError('primary', 'overloaded', retry_after=1)] * 2, answered)
    fallback = _flaky('fallback', [ModelOverloadedError('fallback', 'overloaded', retry_after=1)], answered)
    agent = Agent(primary, capabilities=[ModelFallback(fallback), RetryOnModelErrors(max_attempts=2)])

    sleep = _recorded_sleeps() if custom_sleep else nullcontext(stock_sleeps)
    with sleep as delays, pytest.raises(UserError, match='maximum of 3 times'):
        await agent.run('x')

    assert answered == ['primary', 'primary', 'fallback']
    assert delays == ([1, 1] if custom_sleep else [1])


async def test_counts_attempts_at_a_wrapped_model():
    """A model wrapped in another, as durable execution wraps it, is the same model on every attempt."""
    answered: list[str] = []
    errors: list[Exception] = [ModelConnectionError('primary', f'reset {i}') for i in range(3)]
    agent = Agent(WrapperModel(_flaky('primary', errors, answered)), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps(), pytest.raises(ModelConnectionError, match='reset 2'):
        await agent.run('x')
    assert answered == ['primary'] * 3


async def test_one_attempt_never_retries():
    answered: list[str] = []
    agent = Agent(
        _flaky('primary', [ModelTimeoutError('primary', 'timed out')], answered),
        capabilities=[RetryOnModelErrors(max_attempts=1)],
    )
    with _recorded_sleeps() as delays, pytest.raises(ModelTimeoutError):
        await agent.run('x')
    assert (answered, delays) == (['primary'], [])


@pytest.mark.parametrize(
    'error',
    [
        _http_error(ModelRateLimitError, 'primary', status_code=429),
        _http_error(ModelUnavailableError, 'primary'),
        _http_error(ModelOverloadedError, 'primary', status_code=529),
        _http_error(ModelServerError, 'primary', status_code=502),
        ModelConnectionError('primary', 'connection reset', phase='read'),
        ModelTimeoutError('primary', 'read timed out'),
        ModelEmptyResponseError('primary', 'Streamed response ended without content or tool calls'),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_retries_transient_errors_by_default(error: ModelAPIError):
    answered: list[str] = []
    agent = Agent(_flaky('primary', [error], answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'primary answered'
    assert answered == ['primary', 'primary']


@pytest.mark.parametrize(
    'error',
    [
        ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary'),
        ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='primary'),
        ModelHTTPError.for_category(ModelNotFoundError, status_code=404, model_name='primary'),
        ModelHTTPError.for_category(ModelContextWindowExceededError, status_code=400, model_name='primary'),
        _http_error(ModelQuotaExceededError, 'primary', status_code=402),
        ModelAPIError('primary', 'uncategorized'),
        ValueError('not a model error'),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_does_not_retry_permanent_errors_by_default(error: Exception):
    """A rejected request or exhausted quota fails the same way when sent again, so it's raised at once."""
    answered: list[str] = []
    agent = Agent(_flaky('primary', [error], answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps() as delays, pytest.raises(type(error)):
        await agent.run('x')
    assert (answered, delays) == (['primary'], [])


def test_transient_model_errors_is_the_default_retry_on():
    """`TRANSIENT_MODEL_ERRORS` is the default in Python and, by name, in a spec."""
    assert inspect.signature(RetryOnModelErrors).parameters['retry_on'].default is TRANSIENT_MODEL_ERRORS
    spec_default = inspect.signature(RetryOnModelErrors.from_spec).parameters['retry_on'].default
    assert spec_default == tuple(error.__name__ for error in TRANSIENT_MODEL_ERRORS)


async def test_retry_on_extends_transient_model_errors():
    """`TRANSIENT_MODEL_ERRORS` can be extended with another error, and the transient ones are still retried."""
    answered: list[str] = []
    errors: list[Exception] = [
        _http_error(ModelQuotaExceededError, 'primary', status_code=402),
        _http_error(ModelRateLimitError, 'primary', status_code=429),
    ]
    agent = Agent(
        _flaky('primary', errors, answered),
        capabilities=[RetryOnModelErrors(retry_on=(*TRANSIENT_MODEL_ERRORS, ModelQuotaExceededError))],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'primary answered'
    assert answered == ['primary'] * 3
    assert isinstance(errors[1], TRANSIENT_MODEL_ERRORS)
    assert not isinstance(errors[0], TRANSIENT_MODEL_ERRORS)


async def test_retry_on_takes_exception_types_and_handlers():
    """`retry_on` takes the forms `fallback_on` does: exception types and sync or async exception handlers."""
    answered: list[str] = []

    async def is_flaky_rejection(error: Exception) -> bool:
        return isinstance(error, ModelRequestRejectedError) and 'flaky' in str(error)

    errors: list[Exception] = [
        ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary', body='flaky'),
        _http_error(ModelQuotaExceededError, 'primary', status_code=402),
    ]
    agent = Agent(
        _flaky('primary', errors, answered),
        capabilities=[RetryOnModelErrors(retry_on=[ModelQuotaExceededError, is_flaky_rejection])],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'primary answered'
    assert answered == ['primary'] * 3


async def test_does_not_retry_when_the_provider_says_it_would_not_help():
    """An `x-should-retry: false` header stops retries on the same model, whatever `retry_on` says."""
    answered: list[str] = []
    error = _http_error(ModelServerError, 'primary', status_code=500, headers={'x-should-retry': 'false'})
    agent = Agent(_flaky('primary', [error], answered), capabilities=[RetryOnModelErrors(retry_on=(Exception,))])
    with _recorded_sleeps() as delays, pytest.raises(ModelServerError):
        await agent.run('x')
    assert (answered, delays) == (['primary'], [])


async def test_x_should_retry_true_does_not_override_retry_on():
    """The application chooses what is retried: `x-should-retry: true` on an error it didn't choose isn't retried."""
    answered: list[str] = []
    error = ModelHTTPError.for_category(
        ModelRequestRejectedError, status_code=409, model_name='primary', headers={'x-should-retry': 'true'}
    )
    agent = Agent(_flaky('primary', [error], answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps(), pytest.raises(ModelRequestRejectedError):
        await agent.run('x')
    assert answered == ['primary']


async def test_waits_as_long_as_the_provider_asks():
    """The error's `retry_after` is waited exactly, and recorded on the attempt."""
    answered: list[str] = []
    errors: list[Exception] = [
        _http_error(ModelRateLimitError, 'primary', status_code=429, headers={'retry-after-ms': '2500'}),
        _http_error(ModelRateLimitError, 'primary', status_code=429, headers={'retry-after': '0'}),
    ]
    agent = Agent(_flaky('primary', errors, answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert delays == [2.5, 0]
    assert _kinds(result.response.failed_attempts) == snapshot(
        [('primary', 'retry', 'ModelRateLimitError', 2.5), ('primary', 'retry', 'ModelRateLimitError', 0.0)]
    )


async def test_does_not_wait_longer_than_max_delay():
    """A provider asking for a longer wait than `max_delay` isn't retried, and the backoff is capped at it."""
    answered: list[str] = []
    errors: list[Exception] = [
        ModelConnectionError('primary', 'reset'),
        ModelConnectionError('primary', 'reset'),
        _http_error(ModelRateLimitError, 'primary', status_code=429, headers={'retry-after': '120'}),
    ]
    agent = Agent(
        _flaky('primary', errors, answered),
        capabilities=[RetryOnModelErrors(max_attempts=5, initial_delay=4, max_delay=6)],
    )
    with _recorded_sleeps() as delays, pytest.raises(ModelRateLimitError):
        await agent.run('x')
    assert answered == ['primary'] * 3
    assert len(delays) == 2
    assert 2 <= delays[0] <= 4
    # Doubled to 8, capped at 6.
    assert 3 <= delays[1] <= 6


async def test_does_not_wait_past_the_run_deadline():
    """A wait that would outlast the run's `timeout=` isn't made: the error is raised while the run still has time."""
    answered: list[str] = []
    agent = Agent(
        _flaky('primary', [ModelConnectionError('primary', 'reset')], answered),
        capabilities=[RetryOnModelErrors(initial_delay=30, max_delay=30)],
    )
    with _recorded_sleeps() as delays, pytest.raises(ModelConnectionError):
        await agent.run('x', timeout=10)
    assert (answered, delays) == (['primary'], [])


async def test_backoff_jitter_is_replay_stable():
    """The jitter is derived from the run, so the same run waits the same delays, and other runs differ."""

    async def delays_for(run_id: str) -> list[float]:
        answered: list[str] = []
        errors: list[Exception] = [ModelConnectionError('primary', 'reset')] * 2
        agent = Agent(_flaky('primary', errors, answered), capabilities=[RetryOnModelErrors()])
        with _recorded_sleeps() as delays:
            await agent.run('x', run_id=run_id)
        return delays

    first = await delays_for('run-1')
    assert await delays_for('run-1') == first
    assert await delays_for('run-2') != first


async def test_each_request_step_gets_its_own_budget():
    """The attempt count starts over for each request step of a run."""
    answered: list[str] = []
    steps = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal steps
        answered.append('primary')
        if len(answered) % 2:
            raise ModelConnectionError('primary', 'reset')
        steps += 1
        if steps == 1:
            return ModelResponse(parts=[ToolCallPart('get_value', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond, model_name='primary'), capabilities=[RetryOnModelErrors(max_attempts=2)])

    @agent.tool_plain
    def get_value() -> int:
        return 1

    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'done'
    assert answered == ['primary'] * 4


async def test_two_instances_count_the_same_attempts():
    """Two instances with different `retry_on` each stop at their own `max_attempts` of the same attempts at a model."""
    answered: list[str] = []
    errors: list[Exception] = [
        _http_error(ModelServerError, 'primary', status_code=500),
        _http_error(ModelRateLimitError, 'primary', status_code=429),
        _http_error(ModelServerError, 'primary', status_code=500),
        _http_error(ModelRateLimitError, 'primary', status_code=429),
    ]
    agent = Agent(
        _flaky('primary', errors, answered),
        capabilities=[
            RetryOnModelErrors(retry_on=ModelServerError, max_attempts=3),
            RetryOnModelErrors(retry_on=ModelRateLimitError, max_attempts=3),
        ],
    )
    with _recorded_sleeps(), pytest.raises(ModelServerError):
        await agent.run('x')
    assert answered == ['primary'] * 3


async def test_an_instance_registered_twice_counts_each_registration_apart():
    """Each registration of one instance counts the attempts on its own, as two instances do."""
    answered: list[str] = []
    errors: list[Exception] = [_http_error(ModelServerError, 'primary', status_code=500)] * 2
    retry = RetryOnModelErrors(max_attempts=3)
    agent = Agent(_flaky('primary', errors, answered), capabilities=[retry, retry])
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'primary answered'
    assert answered == ['primary'] * 3


async def test_concurrent_runs_keep_their_own_budget():
    """Two runs of one agent at the same time each get `max_attempts` attempts, however their attempts interleave."""
    answered: list[str] = []
    both_attempted = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append('primary')
        if len(answered) <= 2:
            # Each run's first attempt fails once both runs have made one, so their attempts interleave.
            if len(answered) == 2:
                both_attempted.set()
            await both_attempted.wait()
            raise ModelConnectionError('primary', 'reset')
        return ModelResponse(parts=[TextPart('primary answered')])

    agent = Agent(FunctionModel(respond, model_name='primary'), capabilities=[RetryOnModelErrors(max_attempts=2)])
    outputs: list[str] = []

    async def run() -> None:
        outputs.append((await agent.run('x')).output)

    with _recorded_sleeps():
        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            tg.start_soon(run)
    assert outputs == ['primary answered'] * 2
    assert answered == ['primary'] * 4


async def test_a_durable_recovery_counts_the_same_attempts():
    """A recovery after a durable tool call counts each step's attempts again over the journaled responses.

    The attempts live on the run, in hooks that run in the durable container's code: the recovery rebuilds them as it
    replays the run, so a retried attempt whose response was journaled is replayed as the same attempt, and the step
    after the tool call gets its own budget.
    """
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both runs, as a worker's agent would hold.
    retry = RetryOnModelErrors[None](max_attempts=2)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        # The first attempt of each step fails, in each run: a failed request isn't journaled.
        if model_calls.count(answered) % 2:
            raise ModelConnectionError('primary', 'reset')
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(respond, model_name='primary'),
            name='retry_on_model_errors_journal',
            deps_type=type(None),
            capabilities=[retry, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        return agent

    # The worker crashes on the second attempt of the step after the tool call.
    with _recorded_sleeps() as delays, pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('x')
    assert model_calls == [0, 0, 1, 1]
    assert (tool_runs, len(delays)) == (['look'], 2)

    crash = False
    with _recorded_sleeps() as delays:
        result = await build().run('x')

    assert result.output == 'done'
    # The first step's failed attempt was sent again, and its retry was replayed from the journal along with the tool
    # call. The step after it was retried once within its two attempts.
    assert model_calls == [0, 0, 1, 1, 0, 1, 1]
    assert (tool_runs, len(delays)) == (['look'], 2)
    assert _kinds(result.response.failed_attempts) == snapshot([('primary', 'retry', 'ModelConnectionError', None)])


async def test_a_usage_limit_is_not_retried():
    """A `UsageLimitExceeded` raised during a request ends the run, even when `retry_on` matches every error."""
    calls: list[str] = []

    def over_limit(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('over_limit')
        raise UsageLimitExceeded('The next request would exceed the input_tokens_limit of 5')

    agent = Agent(
        FunctionModel(over_limit, model_name='over_limit'), capabilities=[RetryOnModelErrors(retry_on=(Exception,))]
    )
    with _recorded_sleeps() as delays, pytest.raises(UsageLimitExceeded):
        await agent.run('x')
    assert (calls, delays) == (['over_limit'], [])


# --- Provider SDK retries and request deadlines ---


def _recording(
    name: str,
    errors: list[Exception],
    settings: list[ModelSettings | None],
    own: ModelSettings | None = None,
    model_class: type[FunctionModel] = FunctionModel,
) -> FunctionModel:
    """A model that records the settings each attempt is sent with, raises each of `errors` in turn, then answers."""
    remaining = list(errors)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        settings.append(info.model_settings)
        if remaining:
            raise remaining.pop(0)
        return ModelResponse(parts=[TextPart(f'{name} answered')])

    return model_class(respond, model_name=name, settings=own)


async def test_turns_off_provider_sdk_retries():
    """The capability is the one retry owner: every attempt is sent with `max_retries=0`."""
    settings: list[ModelSettings | None] = []
    agent = Agent(
        _recording('primary', [ModelConnectionError('primary', 'reset')], settings),
        capabilities=[RetryOnModelErrors()],
    )
    with _recorded_sleeps():
        await agent.run('x')
    assert [(s or {}).get('max_retries') for s in settings] == [0, 0]


async def test_an_explicit_max_retries_is_kept():
    """A `max_retries` the application set, on the agent or on a fallback model, is sent as is."""
    primary_settings: list[ModelSettings | None] = []
    backup_settings: list[ModelSettings | None] = []
    primary = _recording('primary', [ModelConnectionError('primary', 'reset')] * 2, primary_settings)
    backup = _recording('backup', [], backup_settings, own={'max_retries': 5})
    agent = Agent(
        primary,
        model_settings={'max_retries': 1},
        capabilities=[RetryOnModelErrors(max_attempts=2), ModelFallback(backup)],
    )
    with _recorded_sleeps():
        await agent.run('x')
    assert [(s or {}).get('max_retries') for s in primary_settings] == [1, 1]
    # The agent's setting is sent to the fallback model too, which applies its own on top, as without the capability.
    assert [(s or {}).get('max_retries') for s in backup_settings] == [1]

    backup_settings.clear()
    primary = _recording('primary', [ModelConnectionError('primary', 'reset')] * 2, [])
    agent = Agent(primary, capabilities=[RetryOnModelErrors(max_attempts=2), ModelFallback(backup)])
    with _recorded_sleeps():
        await agent.run('x')
    # The fallback model's own `max_retries` isn't overridden.
    assert [(s or {}).get('max_retries') for s in backup_settings] == [5]


class _NoSdkRetriesModel(FunctionModel):
    unsupported_settings = frozenset({'max_retries'})


async def test_a_model_without_sdk_retries_is_not_sent_max_retries():
    """A model that ignores `max_retries` isn't sent it, so it doesn't warn about it."""
    answering = _recording('primary', [], [], model_class=_NoSdkRetriesModel)
    with pytest.warns(UserWarning, match='max_retries'):
        await Agent(answering, model_settings={'max_retries': 0}).run('x')

    settings: list[ModelSettings | None] = []
    model = _recording('primary', [ModelConnectionError('primary', 'reset')], settings, model_class=_NoSdkRetriesModel)
    agent = Agent(model, capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps():
        await agent.run('x')
    assert [(s or {}).get('max_retries') for s in settings] == [None, None]


async def test_retries_share_the_request_deadline():
    """A retry gets what's left of the first attempt's `request_timeout`, so the deadline covers every retry."""
    settings: list[ModelSettings | None] = []
    agent = Agent(
        _recording('primary', [ModelConnectionError('primary', 'reset')], settings),
        model_settings={'request_timeout': 60},
        capabilities=[RetryOnModelErrors(initial_delay=0)],
    )
    with _recorded_sleeps():
        await agent.run('x')
    timeouts = [(s or {}).get('request_timeout') for s in settings]
    assert timeouts[0] == 60
    assert timeouts[1] is not None and 0 < timeouts[1] < 60


async def test_a_fallback_model_gets_a_fresh_request_deadline():
    """The model a `ModelFallback` moves on to is sent the whole `request_timeout`, not what the last one left."""
    primary_settings: list[ModelSettings | None] = []
    backup_settings: list[ModelSettings | None] = []
    primary = _recording('primary', [ModelConnectionError('primary', 'reset')] * 2, primary_settings)
    backup = _recording('backup', [], backup_settings)
    agent = Agent(
        primary,
        model_settings={'request_timeout': 60},
        capabilities=[RetryOnModelErrors(max_attempts=2, initial_delay=0), ModelFallback(backup)],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'backup answered'
    primary_timeouts = [(s or {}).get('request_timeout') for s in primary_settings]
    assert primary_timeouts[0] == 60
    assert primary_timeouts[1] is not None and 0 < primary_timeouts[1] < 60
    assert [(s or {}).get('request_timeout') for s in backup_settings] == [60]


async def test_a_retry_that_runs_out_of_time_reports_what_was_left(monkeypatch: pytest.MonkeyPatch):
    """The `ModelRequestTimeout` of a retry names the rest of the deadline it was sent with, as the docs say."""
    calls: list[str] = []
    clock = Clock()
    clock.install(monkeypatch)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        if len(calls) > 1:
            # Move the event loop's clock past the deadline rather than wait for it.
            clock.advance(120)
            await anyio.sleep_forever()
        raise ModelConnectionError('primary', 'reset')

    agent = Agent(
        FunctionModel(respond, model_name='primary'),
        model_settings={'request_timeout': 60},
        capabilities=[RetryOnModelErrors(initial_delay=0)],
    )
    with _recorded_sleeps(), pytest.raises(ModelRequestTimeout) as exc_info:
        await agent.run('x')
    assert len(calls) == 2
    assert 0 < exc_info.value.timeout < 60


async def test_does_not_wait_past_the_request_deadline():
    """A wait that would outlast the request's `request_timeout` isn't made, so a `ModelFallback` can move on."""
    answered: list[str] = []
    primary = _flaky('primary', [ModelConnectionError('primary', 'reset')], answered)
    backup = _flaky('backup', [], answered)
    agent = Agent(
        primary,
        model_settings={'request_timeout': 5},
        capabilities=[RetryOnModelErrors(initial_delay=10, max_delay=10), ModelFallback(backup)],
    )
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert result.output == 'backup answered'
    assert (answered, delays) == (['primary', 'backup'], [])


class _FailingOnceBatchModel(SlowBatchTestModel):
    """Fails the request in its first batch with an error batching doesn't submit again, and records what it encodes."""

    def __init__(self) -> None:
        super().__init__(model_name='batched')
        self.encoded_settings: list[ModelSettings | None] = []
        self.failures = 1

    async def batch_encode(self, request: BatchRequest) -> EncodedBatchRequest:
        self.encoded_settings.append(request.model_settings)
        return await super().batch_encode(request)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if self.failures:
            self.failures -= 1
            raise ModelHTTPError(400, self.model_name, body={'error': 'invalid request'})
        return await super().request(messages, model_settings, model_request_parameters)


async def test_retries_a_batched_request_in_a_new_batch():
    """With `BatchModelRequests`, a retry goes into a new batch on the same model, sent `max_retries=0` like any."""
    model = _FailingOnceBatchModel()
    agent = Agent(
        model,
        capabilities=[RetryOnModelErrors(retry_on=ModelHTTPError), BatchModelRequests(**FAST_BATCH_SETTINGS)],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'success (no tool calls)'
    assert len(model.created) == 2
    assert [(s or {}).get('max_retries') for s in model.encoded_settings] == [0, 0]


# --- With `ModelFallback` ---


@pytest.mark.parametrize('retry_first', [True, False], ids=['retry-listed-first', 'fallback-listed-first'])
async def test_each_fallback_model_gets_its_own_budget(retry_first: bool):
    """Each model in a `ModelFallback` chain is retried before the chain moves on, whichever capability comes first.

    The answering response lists every attempt, retries and fallbacks, in the order they were made.
    """
    answered: list[str] = []
    primary = _flaky('primary', [_http_error(ModelUnavailableError, 'primary')] * 3, answered)
    backup = _flaky('backup', [_http_error(ModelServerError, 'backup', status_code=500)], answered)
    retry = RetryOnModelErrors(max_attempts=2)
    fallback = ModelFallback(backup)
    agent = Agent(primary, capabilities=[retry, fallback] if retry_first else [fallback, retry])

    with _recorded_sleeps() as delays:
        result = await agent.run('x')

    assert result.output == 'backup answered'
    assert answered == ['primary', 'primary', 'backup', 'backup']
    assert _kinds(result.response.failed_attempts) == snapshot(
        [
            ('primary', 'retry', 'ModelUnavailableError', None),
            ('primary', 'fallback', 'ModelUnavailableError', None),
            ('backup', 'retry', 'ModelServerError', None),
        ]
    )
    # No wait before falling back to another model.
    assert len(delays) == 2


async def test_each_pass_gets_a_fresh_budget_on_a_one_model_chain():
    """A `ModelFallback` pass that starts over on the model the last pass ended on retries it `max_attempts` times."""
    answered: list[str] = []
    model = _flaky('primary', [_http_error(ModelUnavailableError, 'primary')] * 10, answered)
    agent = Agent(
        model,
        capabilities=[
            ModelFallback(model, passes=2, initial_delay=0),
            RetryOnModelErrors(max_attempts=3, initial_delay=0),
        ],
    )
    with _recorded_sleeps() as delays, pytest.raises(FallbackExceptionGroup) as exc_info:
        await agent.run('x')
    assert answered == ['primary'] * 6
    assert [kind for _, kind, _, _ in _kinds(exc_info.value.attempts)] == ['retry', 'retry', 'fallback'] * 2
    # Two retries in each pass, and the wait between the passes.
    assert len(delays) == 5


async def test_each_pass_gets_a_fresh_budget_on_a_multi_model_chain():
    """Every model in a later pass is retried `max_attempts` times again."""
    answered: list[str] = []
    primary = _flaky('primary', [_http_error(ModelUnavailableError, 'primary')] * 10, answered)
    backup = _flaky('backup', [_http_error(ModelUnavailableError, 'backup')] * 10, answered)
    agent = Agent(
        primary,
        capabilities=[
            ModelFallback(backup, passes=2, initial_delay=0),
            RetryOnModelErrors(max_attempts=2, initial_delay=0),
        ],
    )
    with _recorded_sleeps(), pytest.raises(FallbackExceptionGroup):
        await agent.run('x')
    assert answered == ['primary', 'primary', 'backup', 'backup'] * 2


async def test_each_pass_gets_a_fresh_request_deadline(monkeypatch: pytest.MonkeyPatch):
    """A pass that starts over on the model the last pass ended on is sent the whole `request_timeout` again.

    Each attempt moves the event loop's clock forward by 4s rather than taking that long.
    """
    clock = Clock()
    clock.install(monkeypatch)
    timeouts: list[float | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        timeouts.append((info.model_settings or {}).get('request_timeout'))
        clock.advance(4)
        raise _http_error(ModelUnavailableError, 'primary')

    model = FunctionModel(respond, model_name='primary')
    agent = Agent(
        model,
        model_settings={'request_timeout': 10},
        capabilities=[
            ModelFallback(model, passes=2, initial_delay=0),
            RetryOnModelErrors(max_attempts=3, initial_delay=0),
        ],
    )
    with _recorded_sleeps(), pytest.raises(FallbackExceptionGroup):
        await agent.run('x')
    assert [round(timeout or 0) for timeout in timeouts] == [10, 6, 2, 10, 6, 2]


async def test_an_error_not_retried_falls_back_at_once():
    """An error `retry_on` doesn't cover, or one the provider says not to retry, moves on to the next model."""
    answered: list[str] = []
    primary = _flaky('primary', [_http_error(ModelQuotaExceededError, 'primary', status_code=402)], answered)
    backup = _flaky('backup', [], answered)
    agent = Agent(primary, capabilities=[ModelFallback(backup), RetryOnModelErrors()])
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert result.output == 'backup answered'
    assert (answered, delays) == (['primary', 'backup'], [])
    assert _kinds(result.response.failed_attempts) == snapshot(
        [('primary', 'fallback', 'ModelQuotaExceededError', None)]
    )


async def test_an_exhausted_chain_lists_every_attempt():
    answered: list[str] = []
    primary = _flaky('primary', [ModelConnectionError('primary', 'reset')] * 2, answered)
    backup = _flaky('backup', [ModelConnectionError('backup', 'reset')] * 2, answered)
    agent = Agent(primary, capabilities=[ModelFallback(backup), RetryOnModelErrors(max_attempts=2)])
    with _recorded_sleeps(), pytest.raises(FallbackExceptionGroup) as exc_info:
        await agent.run('x')
    assert _kinds(exc_info.value.attempts) == snapshot(
        [
            ('primary', 'retry', 'ModelConnectionError', None),
            ('primary', 'fallback', 'ModelConnectionError', None),
            ('backup', 'retry', 'ModelConnectionError', None),
            ('backup', 'fallback', 'ModelConnectionError', None),
        ]
    )


async def test_a_hook_retrying_the_same_model_records_a_retry():
    """Any hook raising `RetryModelRequest` without a model records the attempt it moved on from as a retry."""
    answered: list[str] = []

    async def retry_once(
        ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        raise RetryModelRequest()

    hooks = Hooks()
    hooks.on.model_request_error(retry_once)
    agent = Agent(_flaky('primary', [ModelAPIError('primary', 'boom')], answered), capabilities=[hooks])
    result = await agent.run('x')
    assert _kinds(result.response.failed_attempts) == snapshot([('primary', 'retry', 'ModelAPIError', None)])


async def test_a_hook_moving_to_the_same_model_shares_the_budget():
    """Only a new `ModelFallback` pass starts a fresh budget at the same model, not any hook that names it."""
    answered: list[str] = []
    moved: list[int] = []

    async def move_once(
        ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        if moved:
            raise error
        moved.append(request_context.attempt)
        raise RetryModelRequest(request_context.model)

    hooks = Hooks()
    hooks.on.model_request_error(move_once)
    model = _flaky('primary', [_http_error(ModelUnavailableError, 'primary')] * 10, answered)
    agent = Agent(model, capabilities=[hooks, RetryOnModelErrors(max_attempts=3, initial_delay=0)])
    with _recorded_sleeps(), pytest.raises(ModelUnavailableError):
        await agent.run('x')
    # Three attempts, then the hook's one more, which has no attempts left to retry it.
    assert (answered, moved) == (['primary'] * 4, [3])


# --- Response handlers ---


def _answers(name: str, texts: list[str], answered: list[str]) -> FunctionModel:
    remaining = list(texts)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append(name)
        return ModelResponse(parts=[TextPart(remaining.pop(0))], usage=RequestUsage(input_tokens=10, output_tokens=5))

    return FunctionModel(respond, model_name=name)


def _is_refusal(response: ModelResponse) -> bool:
    return response.text == 'nope'


async def test_retries_a_rejected_response():
    """A response handler in `retry_on` rejects a response, and the same model is attempted again."""
    answered: list[str] = []
    agent = Agent(
        _answers('primary', ['nope', 'hello'], answered), capabilities=[RetryOnModelErrors(retry_on=_is_refusal)]
    )
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert result.output == 'hello'
    assert len(delays) == 1
    attempts = result.response.failed_attempts or []
    assert [(a.model_name, a.outcome, a.kind, a.usage) for a in attempts] == snapshot(
        [('primary', 'rejected', 'retry', RequestUsage(input_tokens=10, output_tokens=5))]
    )
    # The rejected response was billed, so it counts towards the run's usage.
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.requests) == (20, 10, 1)


async def test_does_not_wait_after_rejecting_the_last_graph_attempt(
    monkeypatch: pytest.MonkeyPatch, stock_sleeps: list[float]
):
    monkeypatch.setattr(_agent_graph, 'MAX_MODEL_REQUEST_ATTEMPTS', 3)
    answered: list[str] = []
    agent = Agent(
        _answers('primary', ['nope', 'nope'], answered),
        capabilities=[
            ModelFallback(_answers('fallback', ['nope'], answered), fallback_on=_is_refusal),
            RetryOnModelErrors(retry_on=_is_refusal, max_attempts=2, max_delay=1),
        ],
    )

    with pytest.raises(UserError, match='maximum of 3 times'):
        await agent.run('x')

    assert answered == ['primary', 'primary', 'fallback']
    assert len(stock_sleeps) == 1
    assert 0.5 <= stock_sleeps[0] <= 1


async def test_accepts_the_last_rejected_response():
    """Once its attempts are used up, a rejected response is accepted, so an outer `ModelFallback` can judge it."""
    answered: list[str] = []
    agent = Agent(
        _answers('primary', ['nope', 'nope'], answered),
        capabilities=[RetryOnModelErrors(retry_on=[ModelAPIError, _is_refusal], max_attempts=2)],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'nope'
    assert answered == ['primary', 'primary']


async def test_a_rejected_response_falls_back_once_retries_run_out():
    answered: list[str] = []
    agent = Agent(
        _answers('primary', ['nope', 'nope'], answered),
        capabilities=[
            RetryOnModelErrors(retry_on=_is_refusal, max_attempts=2),
            ModelFallback(_answers('backup', ['from backup'], answered), fallback_on=_is_refusal),
        ],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'from backup'
    assert [(a.model_name, a.kind) for a in result.response.failed_attempts or []] == snapshot(
        [('primary', 'retry'), ('primary', 'fallback')]
    )


async def test_a_rejected_response_is_not_retried_past_the_run_deadline():
    answered: list[str] = []
    agent = Agent(
        _answers('primary', ['nope'], answered),
        capabilities=[RetryOnModelErrors(retry_on=_is_refusal, initial_delay=30, max_delay=30)],
    )
    with _recorded_sleeps() as delays:
        result = await agent.run('x', timeout=10)
    assert (result.output, answered, delays) == ('nope', ['primary'], [])


async def test_response_handlers_are_not_applied_to_a_streamed_response():
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'nope'

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[RetryOnModelErrors(retry_on=_is_refusal)])
    with pytest.warns(UserWarning, match='`RetryOnModelErrors` response handlers in `retry_on` are not applied'):
        async with agent.run_stream('x') as result:
            assert await result.get_output() == 'nope'


def _refuses_once(answered: list[str]) -> FunctionModel:
    """A model whose first response its provider's content filter ended, with no output, and which then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append('primary')
        if len(answered) == 1:
            return ModelResponse(parts=[], finish_reason='content_filter')
        return ModelResponse(parts=[TextPart('hello')])

    return FunctionModel(respond, model_name='primary')


async def test_does_not_retry_a_refusal_by_default():
    """The same model refusing again is the likely outcome, so a refusal isn't retried unless `retry_on` asks."""
    answered: list[str] = []
    agent = Agent(_refuses_once(answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps() as delays, pytest.raises(ContentFilterError):
        await agent.run('x')
    assert (answered, delays) == (['primary'], [])


async def test_retry_on_content_filter_error_retries_a_refusal():
    """`ContentFilterError` in `retry_on` stands for a refused response, as it does in `ModelFallback`'s `fallback_on`."""
    answered: list[str] = []
    agent = Agent(_refuses_once(answered), capabilities=[RetryOnModelErrors(retry_on=ContentFilterError)])
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'hello'
    assert [(a.outcome, a.kind) for a in result.response.failed_attempts or []] == snapshot([('rejected', 'retry')])


async def test_retry_on_content_filter_error_accepts_a_streamed_response_without_a_warning():
    """A streamed response has already reached the consumer, so it isn't judged, and there's no handler to warn about."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'streamed'

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[RetryOnModelErrors(retry_on=ContentFilterError)])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        async with agent.run_stream('x') as result:
            assert await result.get_output() == 'streamed'


async def test_retry_on_output_token_limit_exceeded_retries_a_cut_off_response():
    """`OutputTokenLimitExceeded` in `retry_on` stands for a response the output token limit cut off, as in `fallback_on`."""
    answered: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append('primary')
        if len(answered) == 1:
            return ModelResponse(parts=[TextPart('cut')], finish_reason='length')
        return ModelResponse(parts=[TextPart('hello')])

    agent = Agent(
        FunctionModel(respond, model_name='primary'),
        capabilities=[RetryOnModelErrors(retry_on=OutputTokenLimitExceeded)],
    )
    with _recorded_sleeps():
        result = await agent.run('x')
    assert result.output == 'hello'
    assert [(a.outcome, a.kind) for a in result.response.failed_attempts or []] == snapshot([('rejected', 'retry')])


def _ends_with_error_once(answered: list[str]) -> FunctionModel:
    """A model whose provider ends its first response with an error and no output, and which then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered.append('primary')
        if len(answered) == 1:
            return ModelResponse(parts=[], finish_reason='error')
        return ModelResponse(parts=[TextPart('hello')])

    return FunctionModel(respond, model_name='primary')


async def test_retries_an_empty_error_response_by_default():
    """`ModelEmptyResponseError` in the default `retry_on` stands for an empty response the provider ended with an error.

    It's retried on the same model with backoff, instead of getting the agent's retry prompt.
    """
    answered: list[str] = []
    agent = Agent(_ends_with_error_once(answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert result.output == 'hello'
    assert answered == ['primary', 'primary']
    assert [(a.outcome, a.kind) for a in result.response.failed_attempts or []] == snapshot([('rejected', 'retry')])
    assert len(delays) == 1
    assert 0.5 <= delays[0] <= 1
    # Retried within the request step, so the model never saw a retry prompt.
    assert len(result.all_messages()) == 2


async def test_an_empty_error_response_gets_the_retry_prompt_when_not_named():
    answered: list[str] = []
    agent = Agent(_ends_with_error_once(answered), capabilities=[RetryOnModelErrors(retry_on=ModelServerError)])
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert (result.output, answered, delays) == ('hello', ['primary', 'primary'], [])
    assert len(result.all_messages()) == 4


# --- Streaming ---


def _stream_model(fail_after_output: bool, answered: list[str]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        answered.append('primary')
        if len(answered) == 1:
            if fail_after_output:
                yield 'partial'
            raise _http_error(ModelOverloadedError, 'primary', status_code=529)
        yield 'streamed'

    return FunctionModel(stream_function=stream, model_name='primary')


async def test_retries_a_stream_that_fails_before_any_output():
    answered: list[str] = []
    agent = Agent(_stream_model(False, answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps():
        async with agent.run_stream('x') as result:
            assert await result.get_output() == 'streamed'
    assert answered == ['primary', 'primary']


async def test_does_not_retry_a_stream_after_output_reached_the_consumer():
    answered: list[str] = []
    agent = Agent(_stream_model(True, answered), capabilities=[RetryOnModelErrors()])
    with _recorded_sleeps(), pytest.raises(ModelOverloadedError):
        async with agent.run_stream('x') as result:
            await result.get_output()
    assert answered == ['primary']


# --- Configuration ---


@pytest.mark.parametrize(
    'kwargs, message',
    [
        ({'max_attempts': 0}, '`RetryOnModelErrors` `max_attempts` must be at least 1, got 0.'),
        ({'initial_delay': -1}, '`RetryOnModelErrors` `initial_delay` and `max_delay` must not be negative.'),
        ({'max_delay': -1}, '`RetryOnModelErrors` `initial_delay` and `max_delay` must not be negative.'),
        (
            {'retry_on': []},
            '`RetryOnModelErrors` created with an empty `retry_on`: all exceptions will propagate and all responses '
            'will be accepted. Use `retry_on=TRANSIENT_MODEL_ERRORS` for the default behavior.',
        ),
    ],
)
def test_invalid_configuration(kwargs: dict[str, object], message: str):
    with pytest.raises(UserError) as exc_info:
        RetryOnModelErrors(**kwargs)  # pyright: ignore[reportArgumentType]
    assert str(exc_info.value) == message


async def test_from_spec_defaults_to_transient_errors():
    answered: list[str] = []
    errors: list[Exception] = [
        _http_error(ModelRateLimitError, 'primary', status_code=429),
        ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary'),
    ]
    agent = Agent.from_spec({'capabilities': ['RetryOnModelErrors']}, model=_flaky('primary', errors, answered))
    with _recorded_sleeps(), pytest.raises(ModelRequestRejectedError):
        await agent.run('x')
    assert answered == ['primary', 'primary']


async def test_from_spec_with_arguments():
    answered: list[str] = []
    spec = {
        'capabilities': [
            {'RetryOnModelErrors': {'retry_on': 'ModelRequestRejectedError', 'max_attempts': 3, 'initial_delay': 0}}
        ]
    }
    errors: list[Exception] = [
        ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')
    ] * 2
    agent = Agent.from_spec(spec, model=_flaky('primary', errors, answered))
    with _recorded_sleeps() as delays:
        result = await agent.run('x')
    assert result.output == 'primary answered'
    assert delays == [0, 0]
    assert AgentSpec.model_validate(spec).capabilities[0].name == 'RetryOnModelErrors'


def test_from_spec_rejects_unknown_error_names():
    with pytest.raises(
        ValueError,
        match="`RetryOnModelErrors` `retry_on` in an agent spec takes names of `ModelAPIError` classes, `ContentFilterError` and `OutputTokenLimitExceeded`, got \\['UserError'\\]",
    ):
        Agent.from_spec({'capabilities': [{'RetryOnModelErrors': {'retry_on': ['ModelServerError', 'UserError']}}]})


def test_retry_on_takes_unsupported_setting_warning_subclasses_as_exception_types():
    """Only the fallback owners treat `UnsupportedSettingWarning` specially; `retry_on` takes it like any exception."""

    class MyWarning(UnsupportedSettingWarning):
        pass

    RetryOnModelErrors(retry_on=(MyWarning,))
