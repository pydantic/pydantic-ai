from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

import anyio

from pydantic_ai import _agent_graph
from pydantic_ai._agent_graph import _agent_graph_sleep  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._capability_state import CapabilityState
from pydantic_ai._fallback import (
    TRANSIENT_MODEL_ERRORS,
    FallbackOn,
    FallbackPredicates,
    SpecModelError,
    jittered_backoff,
    spec_error_types,
    warn_response_handlers_not_applied,
)
from pydantic_ai._utils import replace_no_init
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    RetryModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models._unwrap import unwrap_model
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, CapabilityOrdering
from .model_fallback import ModelFallback

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

__all__ = ('TRANSIENT_MODEL_ERRORS', 'RetryOnModelErrors')

# `TRANSIENT_MODEL_ERRORS` by name, for the spec schema.
_DEFAULT_SPEC_RETRY_ON: tuple[SpecModelError, ...] = (
    'ModelRateLimitError',
    'ModelUnavailableError',
    'ModelServerError',
    'ModelConnectionError',
    'ModelEmptyResponseError',
)


@dataclass
class _Attempts:
    """The attempts a run has made at the model of its current request step."""

    step: int | None = None
    """The run step the current attempt is in."""
    model: Model | None = None
    """The model the current attempt is at, without the wrappers applied to it."""
    attempt: int = 1
    """Which attempt in a row at `model` in this step the current one is, counting from 1."""
    deadline: float | None = None
    """When the `request_timeout` of the first of those attempts runs out, on anyio's clock, if it has one."""


@dataclass(init=False)
class RetryOnModelErrors(AbstractCapability[AgentDepsT]):
    """Attempt the same model again when a request to it fails with a transient error.

    By default, a request is retried when it fails with an error that waiting may fix: a
    [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError], a
    [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError] (including an overloaded model), a
    [`ModelServerError`][pydantic_ai.exceptions.ModelServerError], a
    [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] (including a transport timeout or an
    HTTP 408), or a [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError], including an empty
    response the provider ended with `finish_reason='error'`:

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import RetryOnModelErrors

    agent = Agent('openai:gpt-6.1-sol', capabilities=[RetryOnModelErrors(max_attempts=4)])
    ```

    Before each retry it waits as long as the error's
    [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] asks, or else an exponentially growing,
    jittered delay. A request is not retried when the wait would be longer than `max_delay` or would end after the
    run's [deadline][pydantic_ai.tools.RunContext.deadline], or when the provider said with an `x-should-retry: false`
    header that retrying won't help (see
    [`ModelHTTPError.provider_retry_hint`][pydantic_ai.exceptions.ModelHTTPError.provider_retry_hint]). The error is
    then raised as is, so a [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] can move on to another model.

    With a `ModelFallback`, each model in the chain gets `max_attempts` attempts of its own, whatever order the two
    capabilities are listed in: the request is retried on one model, and falls back to the next once its attempts
    are used up.

    Each attempt is an attempt within the same request step, like a `ModelFallback` attempt: the model never sees
    a retry prompt, and the answering response lists the attempts before it in
    [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts], each retried one with
    `kind='retry'`. A streamed request is retried when it fails before any of its output has reached you, but not
    after.
    """

    max_attempts: int
    """How many times a request is attempted on one model, the first attempt included."""

    initial_delay: float
    """Seconds to wait before the first retry when the error doesn't say how long; doubled for each retry after it."""

    max_delay: float
    """The longest wait before a retry, in seconds.

    The exponential backoff stops growing here. A provider that asks for a longer wait in `retry_after` isn't
    retried at all: the error is raised, so a `ModelFallback` can move on to another model at once.
    """

    _predicates: FallbackPredicates = field(repr=False)

    # Only the model request hooks read and change it, in the run's own code, which a durable engine replays, so the
    # default `tool_access='refuse'` keeps it out of every durable unit's payload. It holds a `Model`, which couldn't
    # be serialized into one anyway.
    _attempts: ClassVar[CapabilityState[_Attempts]] = CapabilityState(_Attempts)

    def __init__(
        self,
        *,
        retry_on: FallbackOn = TRANSIENT_MODEL_ERRORS,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ):
        """Initialize the retry capability.

        Args:
            retry_on: Conditions that trigger a retry, in the same forms as `ModelFallback`'s `fallback_on`:

                - A tuple of exception types: `(ModelRateLimitError, ModelUnavailableError)`
                - An exception handler (sync or async): `lambda exc: isinstance(exc, MyError)`
                - A response handler (sync or async): `def check(r: ModelResponse) -> bool`
                - A sequence mixing all of the above: `[ModelRateLimitError, exc_handler, response_handler]`

                Defaults to [`TRANSIENT_MODEL_ERRORS`][pydantic_ai.capabilities.TRANSIENT_MODEL_ERRORS], the
                transient errors listed above. `ModelEmptyResponseError` there also stands for an empty response
                the provider ended with `finish_reason='error'`, which the agent would otherwise send the retry
                prompt, or, when the output type allows `None`, accept as `None`. The default leaves a refusal, a
                response with `finish_reason='content_filter'`, to a `ModelFallback`: the same model usually refuses
                again. Naming
                [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] retries a refusal, empty or with
                partial text, as it falls back from one in `fallback_on`, and naming
                [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] likewise retries a
                response the output token limit cut off. Handler type is auto-detected by inspecting type
                hints on the first parameter: a handler whose first parameter is hinted as `ModelResponse` is a
                response handler, and any other is an exception handler. Response handlers only apply to
                non-streamed requests: a streamed response has already reached the consumer by the time it
                could be judged, so it's accepted as is, with a `UserWarning`.
            max_attempts: How many times a request is attempted on one model, the first attempt included. `1`
                never retries. The agent attempts a request at most 100 times across all its models, after which
                it raises a `UserError` rather than the last error.
            initial_delay: Seconds to wait before the first retry when the error doesn't say how long. The wait
                doubles for each retry after it, up to `max_delay`, and a random part of up to half of it is taken
                off, so that runs failing at the same moment don't all retry at the same moment too.
            max_delay: The longest wait before a retry, in seconds. An error whose `retry_after` asks for longer is
                raised instead of retried.
        """
        super().__init__()
        if max_attempts < 1:
            raise UserError(f'`RetryOnModelErrors` `max_attempts` must be at least 1, got {max_attempts!r}.')
        if initial_delay < 0 or max_delay < 0:
            raise UserError('`RetryOnModelErrors` `initial_delay` and `max_delay` must not be negative.')
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self._predicates = FallbackPredicates.parse(
            retry_on,
            owner='RetryOnModelErrors',
            param='retry_on',
            default='TRANSIENT_MODEL_ERRORS',
        )

    def get_ordering(self) -> CapabilityOrdering:
        # Inside `ModelFallback`, which is innermost too: the error and after hooks run innermost-first and the
        # first `RetryModelRequest` answers for the chain, so this one retries the current model before
        # `ModelFallback` would move on from it, and only lets the error or response through once its attempts
        # at that model are used up.
        return CapabilityOrdering(position='innermost', wrapped_by=(ModelFallback,))

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> RetryOnModelErrors[AgentDepsT]:
        """Return a fresh copy, so an instance registered more than once counts each registration's attempts.

        The attempts themselves are per-run capability state, kept for each `for_run` copy apart from the others.
        """
        return replace_no_init(self)

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Count the attempt about to be made, and keep the provider SDK from retrying it.

        An attempt is one more at the same model, or the first at another one, whichever capability asked for it, so
        a `ModelFallback` moving on to its next model starts a fresh budget, and two of these capabilities share one
        per model. A new `ModelFallback` pass also starts a fresh budget when it starts over on the model the last
        pass ended on. A retry gets what's left of the first attempt's `request_timeout` rather than a fresh one, so
        the deadline covers the retries and the waits between them.
        """
        # The model may be wrapped by now, e.g. by a durable-execution capability, and wasn't on the previous attempt.
        model = unwrap_model(request_context.model)
        settings: ModelSettings = merge_model_settings(model.settings, request_context.model_settings) or {}
        updates: ModelSettings = {}
        new_pass = request_context._new_fallback_pass  # pyright: ignore[reportPrivateUsage]
        attempts = self._attempts(ctx)
        if attempts.step == ctx.run_step and model is attempts.model and not new_pass:
            attempts.attempt += 1
            if attempts.deadline is not None:
                updates['request_timeout'] = max(attempts.deadline - _now(), 0.0)
        else:
            attempts.step = ctx.run_step
            attempts.model = model
            attempts.attempt = 1
            timeout = settings.get('request_timeout')
            attempts.deadline = _now() + timeout if timeout is not None else None
        # This capability is the one retry owner, so `max_attempts` is the number of requests sent, unless the
        # application set an SDK retry count of its own. A model that ignores the setting would warn about it.
        if 'max_retries' not in settings and 'max_retries' not in model._unsupported_settings():  # pyright: ignore[reportPrivateUsage]
            updates['max_retries'] = 0
        if updates:
            request_context.model_settings = {**(request_context.model_settings or {}), **updates}
        return request_context

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        if isinstance(error, UsageLimitExceeded) or self._attempts(ctx).attempt >= self.max_attempts:
            raise error
        if isinstance(error, ModelHTTPError) and error.provider_retry_hint is False:
            # The provider said retrying won't help, as the OpenAI and Anthropic SDKs would have heeded.
            raise error
        if not await self._predicates.matches(error):
            raise error
        retry_after = error.retry_after if isinstance(error, ModelAPIError) else None
        if (delay := self._delay(ctx, retry_after)) is None:
            raise error
        await self._retry_later(attempt=request_context.attempt, delay=delay)

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        predicates = self._predicates
        if not (
            predicates.response_handlers
            or predicates.content_filter
            or predicates.output_token_limit
            or predicates.empty_error_response
        ):
            return response
        if request_context.streaming:
            # A streamed response has already reached the consumer, and this capability doesn't judge one, so it's
            # accepted without consulting the response handlers, with a warning when there are any.
            if self._predicates.response_handlers:
                warn_response_handlers_not_applied('RetryOnModelErrors', 'retry_on')
            return response
        if self._attempts(ctx).attempt >= self.max_attempts or not await self._predicates.matches(response):
            return response
        if (delay := self._delay(ctx, None)) is None:
            return response
        # The core records the rejected response's tokens and cost before the next attempt, and lists the attempt
        # on the response that answers.
        await self._retry_later(attempt=request_context.attempt, delay=delay)

    def _delay(self, ctx: RunContext[AgentDepsT], retry_after: float | None) -> float | None:
        """How long to wait before the next attempt, or `None` if the request shouldn't be retried."""
        attempts = self._attempts(ctx)
        if retry_after is not None:
            if retry_after > self.max_delay:
                return None
            delay = max(retry_after, 0.0)
        else:
            delay = jittered_backoff(
                ctx,
                attempts.attempt,
                initial_delay=self.initial_delay,
                max_delay=self.max_delay,
                key=str(attempts.attempt),
            )
        if (remaining := ctx.remaining_time()) is not None and delay >= remaining:
            # The run would time out while waiting; raising now lets a `ModelFallback` try another model instead.
            return None
        if attempts.deadline is not None and delay >= attempts.deadline - _now():
            # So would the request; another model gets a fresh deadline.
            return None
        return delay

    async def _retry_later(self, *, attempt: int, delay: float) -> NoReturn:
        await _agent_graph_sleep(delay, skip_unrecorded_default=attempt >= _agent_graph.MAX_MODEL_REQUEST_ATTEMPTS)
        raise RetryModelRequest()

    @classmethod
    def from_spec(
        cls,
        *,
        retry_on: SpecModelError | Sequence[SpecModelError] = _DEFAULT_SPEC_RETRY_ON,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ) -> RetryOnModelErrors[Any]:
        """Build from an agent spec, which names the exceptions to retry on.

        `retry_on` takes the names of exception classes in [`pydantic_ai.exceptions`][pydantic_ai.exceptions] that
        subclass [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], `ContentFilterError` or
        `OutputTokenLimitExceeded`; exception and response handlers can only be passed to `RetryOnModelErrors(...)`
        directly.

        YAML form:

            capabilities:
              - RetryOnModelErrors: {}
              - RetryOnModelErrors:
                  retry_on: [ModelRateLimitError, ModelOverloadedError]
                  max_attempts: 5
        """
        error_types = spec_error_types(retry_on, owner='RetryOnModelErrors', param='retry_on')
        return cls(retry_on=error_types, max_attempts=max_attempts, initial_delay=initial_delay, max_delay=max_delay)


def _now() -> float:
    # The clock a `request_timeout` deadline is set on: the workflow's on Temporal, which replays it.
    return anyio.current_time()  # workflow-nondeterminism-ok: the clock `request_timeout` runs on, replayed by Temporal
