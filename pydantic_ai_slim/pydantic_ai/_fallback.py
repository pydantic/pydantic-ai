"""The core shared by both ways to fall back between models.

[`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] walks its chain inside a single model
request, so it also works outside an agent (`direct.model_request`, a standalone `Model`); the
[`ModelFallback`][pydantic_ai.capabilities.ModelFallback] capability walks it through the agent's own attempt
loop, one [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] at a time. Everything they
have in common lives here, so a fix lands once and the two can never disagree:

- what counts as a failure (`FallbackPredicates`), and what an exhausted chain raises (`FallbackChain`);
- the records and spans of the attempts that failed (`AttemptLog`), which the agent's attempt loop also
  keeps for any capability that raises `RetryModelRequest`;
- opening a candidate's stream so that an error before its first event can still fall back
  (`request_stream_until_first_event`), and the warning for response handlers on a streamed request;
- pinning a suspended response to the model that started it;
- the jittered exponential backoff that `RetryOnModelErrors` waits between attempts and `ModelFallback` between
  passes (`jittered_backoff`).
"""

from __future__ import annotations as _annotations

import hashlib
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeGuard, TypeVar, assert_never, cast, get_args

from opentelemetry.trace import Span, Tracer

from . import exceptions as _exceptions
from ._model_request_attempts import (
    AttemptStart,
    carried_attempts,
    carry_partial_response,
    failed_attempt,
    record_attempt_span,
)
from ._unsupported_settings import raise_warnings as raise_unsupported_setting_warnings
from ._utils import PeekableAsyncStream, await_maybe, get_first_param_type, is_str_dict
from .exceptions import (
    ContentFilterError,
    FallbackExceptionGroup,
    IncompleteToolCall,
    ModelAPIError,
    ModelConnectionError,
    ModelEmptyResponseError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
    OutputTokenLimitExceeded,
    UnsupportedSettingWarning,
    UserError,
)
from .messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    ModelMessage,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ThinkingPart,
)
from .models._request_timeout import stream_under_deadline

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .models import Model, ModelRequestParameters, StreamedResponse
    from .models._request_timeout import RequestDeadline
    from .settings import ModelSettings

__all__ = (
    'TRANSIENT_MODEL_ERRORS',
    'ExceptionHandler',
    'ResponseHandler',
    'FallbackOn',
    'FallbackPredicates',
    'has_no_actionable_output',
    'SpecModelError',
    'SpecFallbackError',
    'SPEC_FALLBACK_ERRORS',
    'spec_list',
    'spec_error_types',
    'FallbackChain',
    'AttemptLog',
    'request_stream_until_first_event',
    'warn_response_handlers_not_applied',
    'jittered_backoff',
    'ResponseRejected',
    'raise_fallback_exception_group',
    'stamp_continuation_pin',
    'continuation_pin',
    'FALLBACK_MODEL_PIN_KEY',
)

TRANSIENT_MODEL_ERRORS: tuple[type[ModelAPIError], ...] = (
    ModelRateLimitError,
    ModelUnavailableError,
    ModelServerError,
    ModelConnectionError,
    ModelEmptyResponseError,
)
"""The model errors that waiting may fix, which [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors]
retries by default.

[`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError],
[`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError] (including an overloaded model),
[`ModelServerError`][pydantic_ai.exceptions.ModelServerError],
[`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] (including a transport timeout or an HTTP
408) and [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError], which in `retry_on` also stands
for an empty response the provider ended with `finish_reason='error'`. Extend it to retry another error too, as in
`retry_on=(*TRANSIENT_MODEL_ERRORS, MyError)`, or check an error against it with
`isinstance(error, TRANSIENT_MODEL_ERRORS)`.
"""


FALLBACK_MODEL_PIN_KEY = 'fallback_model_id'
"""Where `FallbackModel` pins a suspended response to the inner model that started it."""


def stamp_continuation_pin(response: ModelResponse | StreamedResponse, model_id: str, *, key: str) -> None:
    """Record which model produced a suspended response, so its continuation goes back to it.

    Stored in `metadata['__pydantic_ai__']` to keep framework routing state apart from provider data.
    `response` is a `ModelResponse` or a `StreamedResponse`, whose metadata ends up on the response.
    """
    metadata = response.metadata if response.metadata is not None else {}
    response.metadata = metadata
    pydantic_ai_meta = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    if not is_str_dict(pydantic_ai_meta):
        pydantic_ai_meta = {}
        metadata[_PYDANTIC_AI_METADATA_KEY] = pydantic_ai_meta
    pydantic_ai_meta[key] = model_id


def continuation_pin(response: ModelResponse, *, key: str) -> str | None:
    """The model a suspended response was pinned to by `stamp_continuation_pin` under `key`, if any."""
    pydantic_ai_meta = (response.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    model_id = pydantic_ai_meta.get(key) if is_str_dict(pydantic_ai_meta) else None
    return model_id if isinstance(model_id, str) else None


ExceptionHandler = Callable[[Exception], Awaitable[bool]] | Callable[[Exception], bool]
"""A sync or async callable that decides whether an exception should trigger fallback."""

ResponseHandler = Callable[[ModelResponse], Awaitable[bool]] | Callable[[ModelResponse], bool]
"""A sync or async callable that decides whether a model response should trigger fallback."""

FallbackOn = (
    type[Exception]
    | tuple[type[Exception], ...]
    | ExceptionHandler
    | ResponseHandler
    | Sequence[type[Exception] | ExceptionHandler | ResponseHandler]
)
"""The type of the `fallback_on` parameter to [`ModelFallback`][pydantic_ai.capabilities.ModelFallback]
and [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], and of the `retry_on` parameter to
[`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors]."""


SpecModelError = Literal[
    'ModelAPIError',
    'ModelHTTPError',
    'ModelRateLimitError',
    'ModelQuotaExceededError',
    'ModelUnavailableError',
    'ModelOverloadedError',
    'ModelServerError',
    'ModelConnectionError',
    'ModelTimeoutError',
    'ModelRequestRejectedError',
    'ModelContextWindowExceededError',
    'ModelAuthenticationError',
    'ModelNotFoundError',
    'ModelSchemaTooComplexError',
    'ModelFeatureUnsupportedError',
    'ModelRequestTimeout',
    'ModelEmptyResponseError',
    'ModelInvalidResponseError',
    'ContentFilterError',
    'OutputTokenLimitExceeded',
]
"""The exceptions an agent spec can name in `ModelFallback`'s `fallback_on` and `RetryOnModelErrors`' `retry_on`.

Every public `ModelAPIError` class, `ContentFilterError` and `OutputTokenLimitExceeded`.
"""

SpecFallbackError = Literal[SpecModelError, 'UnsupportedSettingWarning']
"""The exceptions an agent spec can name in a `ModelFallback`'s `fallback_on`: those `RetryOnModelErrors` takes, and
`UnsupportedSettingWarning`."""

_ExceptionT = TypeVar('_ExceptionT', bound=Exception)

_SPEC_MODEL_ERRORS: dict[str, type[ModelAPIError | ContentFilterError | OutputTokenLimitExceeded]] = {
    name: getattr(_exceptions, name) for name in get_args(SpecModelError)
}


SPEC_FALLBACK_ERRORS: dict[
    str, type[ModelAPIError | ContentFilterError | OutputTokenLimitExceeded | UnsupportedSettingWarning]
] = {name: getattr(_exceptions, name) for name in get_args(SpecFallbackError)}


def spec_list(value: object, *, owner: str, param: str) -> Sequence[object]:
    """A spec argument given as one name or a list of them, as a list.

    Anything else, like a mapping, whose keys iterating would silently take as the names, is rejected.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return cast(Sequence[object], value)
    raise UserError(f'`{owner}` `{param}` in an agent spec must be a name or a list of names, got {value!r}.')


def spec_error_types(
    value: object, *, owner: str, param: str
) -> tuple[type[ModelAPIError | ContentFilterError | OutputTokenLimitExceeded], ...]:
    """The `ModelAPIError` classes, `ContentFilterError` or `OutputTokenLimitExceeded` a spec argument names."""
    return spec_exception_types(value, _SPEC_MODEL_ERRORS, owner=owner, param=param)


def spec_exception_types(
    value: object, known: Mapping[str, type[_ExceptionT]], *, owner: str, param: str
) -> tuple[type[_ExceptionT], ...]:
    """The classes in `known` a spec argument names, rejecting any other name.

    The error message names `ModelAPIError` classes as a group and every other known class by name.
    """
    # Spec arguments reach here unvalidated: the annotations are what the published spec schema
    # advertises, not something that rejects other values on the way in.
    given = spec_list(value, owner=owner, param=param)
    error_types = tuple(known[name] for name in given if isinstance(name, str) and name in known)
    if len(error_types) != len(given):
        unknown = [name for name in given if not (isinstance(name, str) and name in known)]
        others = [f'`{name}`' for name, cls in known.items() if not issubclass(cls, ModelAPIError)]
        takes = ', '.join(['names of `ModelAPIError` classes', *others[:-1]]) + f' and {others[-1]}'
        raise UserError(
            f'`{owner}` `{param}` in an agent spec takes {takes}, got {unknown!r}. Valid names: {", ".join(known)}.'
        )
    return error_types


class ResponseRejected(Exception):
    """Raised within a `FallbackExceptionGroup` when model responses are rejected by a response handler."""

    def __init__(self, rejected_count: int):
        super().__init__(f'{rejected_count} model response(s) rejected by fallback_on handler')


def _is_exception_type(value: Any) -> TypeGuard[type[Exception]]:
    """Check if value is a single exception type."""
    return isinstance(value, type) and issubclass(value, Exception)


def _exception_types_to_handler(exception_types: tuple[type[Exception], ...]) -> ExceptionHandler:
    """Create an exception handler from a tuple of exception types."""

    def handler(exc: Exception) -> bool:
        return isinstance(exc, exception_types)

    return handler


def has_no_actionable_output(response: ModelResponse) -> bool:
    """Whether `response` has nothing the agent can act on: no parts, or only thinking and blank text.

    Unless the agent ends the run first, as for a refusal, it sends such a response the retry prompt, or, when the
    output type allows `None`, accepts it as `None`.
    """
    # An empty `TextPart` carries no text output: adapters keep such parts (e.g. when a gateway returns a text item
    # with `text: null`) so their IDs round-trip. Neither does one holding only whitespace: a model that answers with
    # a line break said nothing.
    return all(
        isinstance(p, ThinkingPart) or (isinstance(p, TextPart) and not p.content.strip()) for p in response.parts
    )


@dataclass
class FallbackPredicates:
    """The parsed `fallback_on` predicates, split by what they inspect."""

    exception_handlers: list[ExceptionHandler]
    response_handlers: list[ResponseHandler]
    content_filter: bool = False
    """Whether the predicates name `ContentFilterError`, so a response the provider's content filter ended matches.

    The agent only raises `ContentFilterError` once a response is accepted, too late to fall back from or retry the
    error, so the exception type stands for any response with `finish_reason='content_filter'`, with or without
    partial output, which the provider says to discard. Streamed responses skip it, without a warning: a streamed
    refusal is accepted, and only response handlers judge a streamed response.
    """
    output_token_limit: bool = False
    """Whether the predicates name `OutputTokenLimitExceeded`, so a response the output token limit cut off matches.

    Like `content_filter`, the exception type stands for any response with `finish_reason='length'`, as the agent only
    raises the error once a response is accepted: one with no usable output, but also text that was cut off, which is
    otherwise the run's output, and the rare response with complete output, such as tool calls that all parse, that
    still reached the limit. Streamed responses skip it, without a warning, like refusals.
    """
    empty_error_response: bool = False
    """Whether the predicates name `ModelEmptyResponseError`, so an empty response the provider ended with an error matches.

    That's a response with `finish_reason='error'` and no actionable output, such as Gemini's `MALFORMED_FUNCTION_CALL`
    or Bedrock's `malformed_model_output`, which the agent would otherwise send the retry prompt, or, when the output
    type allows `None`, accept as `None`. A response with text doesn't match: that's the output. Streamed responses
    skip it without a warning, like refusals.
    """

    unsupported_setting: bool = False
    """Whether `fallback_on` names `UnsupportedSettingWarning`, so a model that would ignore a setting the request
    relies on is moved on from.

    The model raises the warning as the attempt's error instead of emitting it (see `judging_settings`), before
    anything is sent, so it's recorded as a failed attempt like any other error `fallback_on` matches.
    """

    @classmethod
    def parse(
        cls,
        fallback_on: FallbackOn,
        *,
        owner: str,
        default: str,
        param: str = 'fallback_on',
        judges_settings: bool = False,
    ) -> FallbackPredicates:
        """Parse the `fallback_on` argument, or another argument of the same form, into exception and response handlers.

        `owner` and `param` name the class and argument in the error raised for an empty value, so the message
        points at whichever entry point the user actually called, and `default` is that class's default it suggests.
        `judges_settings` is for the fallback owners, which move on from a model that would ignore a setting when
        `UnsupportedSettingWarning` is named; elsewhere it's an exception type like any other.
        """
        predicates = cls(exception_handlers=[], response_handlers=[])
        if _is_exception_type(fallback_on):
            # Single exception type
            predicates._add_exception_type(fallback_on, param=param, judges_settings=judges_settings)
        elif callable(fallback_on):
            # Single callable - auto-detect by type hints
            predicates._add_handler(fallback_on)
        elif isinstance(fallback_on, Sequence) and not isinstance(fallback_on, (str, bytes)):
            # Sequence of mixed handlers/types
            for item in fallback_on:
                if _is_exception_type(item):
                    predicates._add_exception_type(item, param=param, judges_settings=judges_settings)
                elif callable(item):
                    predicates._add_handler(item)
                else:
                    # Types guarantee all items are exception types or callables
                    assert_never(item)
        else:
            assert_never(fallback_on)  # type: ignore[arg-type]  # pyright can't narrow str/bytes exclusion

        if not predicates.exception_handlers and not predicates.response_handlers:
            raise UserError(
                f'`{owner}` created with an empty `{param}`: all exceptions will propagate and all responses '
                f'will be accepted. Use `{param}={default}` for the default behavior.'
            )
        return predicates

    def _add_exception_type(self, exception_type: type[Exception], *, param: str, judges_settings: bool) -> None:
        self.exception_handlers.append(_exception_types_to_handler((exception_type,)))
        # Only the class itself and its subclasses: `UnexpectedModelBehavior`, `ModelAPIError` or `Exception` doesn't
        # name refusals, cut-off or empty responses. `IncompleteToolCall` names only a cut-off tool call, not every
        # cut-off response.
        if issubclass(exception_type, ContentFilterError):
            self.content_filter = True
        elif issubclass(exception_type, ModelEmptyResponseError):
            self.empty_error_response = True
        elif issubclass(exception_type, OutputTokenLimitExceeded) and not issubclass(
            exception_type, IncompleteToolCall
        ):
            self.output_token_limit = True
        if not judges_settings:
            return
        if exception_type is UnsupportedSettingWarning:
            self.unsupported_setting = True
        elif issubclass(exception_type, UnsupportedSettingWarning):
            # A model raises `UnsupportedSettingWarning` itself, which a subclass's handler would never match.
            raise UserError(
                f'`{param}` takes `UnsupportedSettingWarning` itself, not its subclass `{exception_type.__name__}`.'
            )

    def judging_settings(self) -> AbstractContextManager[None]:
        """Around an attempt, have the model raise the `UnsupportedSettingWarning` it would emit, if `fallback_on` names it."""
        return raise_unsupported_setting_warnings() if self.unsupported_setting else nullcontext()

    def _add_handler(self, handler: Callable[..., Any]) -> None:
        """Add a handler, auto-detecting its type by inspecting type hints."""
        # A response handler's first parameter is annotated as exactly `ModelResponse` (no `Optional`, no subclass);
        # anything else, including no annotation, is an exception handler.
        if get_first_param_type(handler) is ModelResponse:
            self.response_handlers.append(handler)
        else:
            self.exception_handlers.append(handler)

    async def matches(self, value: Exception | ModelResponse, *, streamed: bool = False) -> bool:
        """Check if any handler matches `value`, an error or a response.

        A `streamed` response is only judged by the response handlers, as a streamed refusal, cut-off or empty
        `finish_reason='error'` response is accepted (see `content_filter`).
        """
        if (
            isinstance(value, ModelResponse)
            and not streamed
            and (
                (self.content_filter and value.finish_reason == 'content_filter')
                or (self.output_token_limit and value.finish_reason == 'length')
                or (self.empty_error_response and value.finish_reason == 'error' and has_no_actionable_output(value))
            )
        ):
            return True
        handlers = self.exception_handlers if isinstance(value, Exception) else self.response_handlers
        for handler in handlers:
            # pyright can't narrow handler's param type from the isinstance check on value
            result = await await_maybe(handler(value))  # type: ignore[arg-type]
            if result:
                return True
        return False


def raise_fallback_exception_group(
    exceptions: list[Exception],
    rejected_responses: list[ModelResponse],
    attempts: list[ModelRequestAttempt],
    *,
    owner: str,
) -> NoReturn:
    """Raise a `FallbackExceptionGroup` combining exceptions and response rejections.

    Args:
        exceptions: Exceptions raised by models.
        rejected_responses: Responses rejected by `fallback_on` handlers.
        attempts: Every attempt that was made, in order.
        owner: The class whose chain was exhausted, named in the group's message.
    """
    all_errors = list(exceptions)
    if rejected_responses:
        all_errors.append(ResponseRejected(len(rejected_responses)))
    group = FallbackExceptionGroup(f'All models from {owner} failed', all_errors)
    group.attempts = attempts
    raise group


@dataclass
class AttemptLog:
    """The attempts at a request that failed before one produced the response, in order.

    Each is a [`ModelRequestAttempt`][pydantic_ai.messages.ModelRequestAttempt], which goes on the response
    that answers or on the `FallbackExceptionGroup` that ends the request, and an ERROR child span of the
    request's `chat` span when the request is instrumented.
    """

    attempts: list[ModelRequestAttempt] = field(default_factory=list[ModelRequestAttempt])

    def record(
        self,
        model: Model,
        failure: Exception | ModelResponse,
        start: AttemptStart,
        *,
        parent: Span | None,
        tracer: Tracer | None,
        rejected_status: str = 'Response rejected',
        kind: Literal['retry', 'fallback'] = 'fallback',
    ) -> None:
        """Record that the attempt at `model` started at `start` failed with `failure`, an error or a rejected response.

        `parent` is the request's `chat` span and `tracer` the one it was opened with; without both, only the
        record is kept. `rejected_status` is the span's status for a rejected response (see `record_attempt_span`).
        `kind` says whether the request moved on from the attempt to the same model or another one.
        """
        # A nested `FallbackModel` recorded the attempts it made itself, and their usage was billed too. They're on
        # the response it answered with, the group it raised when every model failed, or an error it didn't fall
        # back on (see `carry_attempts`).
        if isinstance(failure, ModelResponse):
            self.attempts.extend(failure.failed_attempts or [])
        elif isinstance(failure, FallbackExceptionGroup):
            self.attempts.extend(failure.attempts)
        else:
            self.attempts.extend(carried_attempts(failure))
        attempt = failed_attempt(model, failure, start=start, duration=start.elapsed(), kind=kind)
        self.attempts.append(attempt)
        if parent is not None and tracer is not None and not start.replayed():
            record_attempt_span(
                attempt,
                failure,
                model=model,
                index=len(self.attempts) - 1,
                parent=parent,
                tracer=tracer,
                rejected_status=rejected_status,
            )

    def attach(self, response: ModelResponse) -> ModelResponse:
        """`response`, carrying the attempts that failed before it."""
        if not self.attempts:
            return response
        return replace(response, failed_attempts=[*self.attempts, *(response.failed_attempts or [])])

    def attach_to_stream(self, stream: StreamedResponse) -> None:
        """Have the response `stream` produces carry the attempts that failed before it was opened."""
        if self.attempts:
            stream.failed_attempts = [*self.attempts, *(stream.failed_attempts or [])]


@dataclass
class FallbackChain:
    """One request's way down a fallback chain: what `fallback_on` moved on from, and the attempts that failed.

    `FallbackModel` keeps one per request, and the `ModelFallback` capability one per request step. The capability
    leaves `log` to the agent's attempt loop, which records every attempt a hook moves on from.
    """

    predicates: FallbackPredicates
    owner: str
    """The class whose chain this is, named in the group raised when it is exhausted."""
    exceptions: list[Exception] = field(default_factory=list[Exception])
    rejected_responses: list[ModelResponse] = field(default_factory=list[ModelResponse])
    log: AttemptLog = field(default_factory=AttemptLog)

    async def falls_back(self, failure: Exception | ModelResponse, *, streamed: bool = False) -> bool:
        """Whether `fallback_on` moves on from `failure`, an error or a response, noting it for the group if so.

        A `streamed` response is only judged by the response handlers.
        """
        if not await self.predicates.matches(failure, streamed=streamed):
            return False
        if isinstance(failure, Exception):
            self.exceptions.append(failure)
        else:
            self.rejected_responses.append(failure)
        return True

    def exhausted(self) -> NoReturn:
        """Raise the `FallbackExceptionGroup` for a chain with no model left to attempt."""
        raise_fallback_exception_group(self.exceptions, self.rejected_responses, self.log.attempts, owner=self.owner)

    def warn_if_streamed_responses_unjudged(self) -> None:
        """Warn that a streamed request accepts its response without consulting the response handlers."""
        if self.predicates.response_handlers:
            warn_response_handlers_not_applied(self.owner)


def jittered_backoff(ctx: RunContext[Any], n: int, *, initial_delay: float, max_delay: float, key: str) -> float:
    """The wait before the `n`th retry, counting from 1: `initial_delay` doubled for each retry before it, up to `max_delay`.

    Up to half of it is taken off at random, so that runs failing at the same moment don't all retry at the same
    moment too. The random part is derived from the run's ID, step and `key` rather than drawn, so a durable execution
    engine replaying the run waits the same delay it recorded.
    """
    backoff = min(initial_delay * 2 ** (n - 1), max_delay)
    digest = hashlib.blake2b(f'{ctx.run_id}:{ctx.run_step}:{key}'.encode(), digest_size=8).digest()
    return backoff * (1 - int.from_bytes(digest, 'big') / 2**64 / 2)


def warn_response_handlers_not_applied(owner: str, param: str = 'fallback_on') -> None:
    """Warn that `owner`'s response handlers in `param` can't judge a streamed response, which is accepted as is."""
    warnings.warn(
        f'`{owner}` response handlers in `{param}` are not applied to streamed requests, '
        'so the streamed response is accepted as is. A request is streamed whenever something consumes '
        "the run's events, such as `run_stream()`, `run_stream_events()`, `iter()` with `node.stream()`, "
        'an `event_stream_handler`, or an event listener or hook.',
        UserWarning,
        stacklevel=2,
    )


@asynccontextmanager
async def request_stream_until_first_event(
    model: Model,
    deadline: RequestDeadline | None,
    messages: list[ModelMessage],
    model_settings: ModelSettings | None,
    model_request_parameters: ModelRequestParameters,
    run_context: RunContext[Any] | None,
) -> AsyncGenerator[StreamedResponse]:
    """Open `model`'s stream and wait for its first event before handing it over.

    Providers can accept a streamed request and then report a failure before producing any output,
    like an OpenAI Responses `response.failed` after `response.created`, or a Bedrock throttling
    error as the first stream event. Waiting for the first event means such an error is raised here,
    while the request can still fall back to another model. The event is replayed to the consumer,
    so the stream it gets is unchanged. A stream that ends without any event is handed over as is. The stream
    is opened under `deadline`, if any, so waiting for the first event counts towards `request_timeout` like every
    event after it, and is what `first_event_timeout` bounds.

    Shared by `FallbackModel` for each candidate and by the agent's primed stream, which the `ModelFallback`
    capability relies on.
    """
    async with stream_under_deadline(
        deadline, model.request_stream(messages, model_settings, model_request_parameters, run_context)
    ) as response:
        events: PeekableAsyncStream[ModelResponseStreamEvent, AsyncIterator[ModelResponseStreamEvent]] = (
            PeekableAsyncStream(aiter(response))
        )
        try:
            await events.peek()
        except Exception as error:
            # The provider may have billed for the stream before it failed, like the input tokens it reported on
            # opening it. The stream is discarded, so its usage goes on the error, for the attempt record.
            # Best-effort: a custom `get()` that raises on a failed stream mustn't replace the error that fallback and
            # retry decide on.
            with suppress(Exception):
                if (partial := response.get()).usage.has_values():
                    carry_partial_response(error, partial)
            raise
        # `StreamedResponse.__aiter__` hands out the iterator stored here, so the consumer gets the peeked event too.
        response._event_iterator = events  # pyright: ignore[reportPrivateUsage]
        yield response
