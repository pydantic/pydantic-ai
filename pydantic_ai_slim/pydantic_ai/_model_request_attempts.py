"""Record the attempts at a model request that failed before one produced the response, or before all of them failed.

An attempt is recorded twice: as a [`ModelRequestAttempt`][pydantic_ai.messages.ModelRequestAttempt] on the
response that answered (or on the `FallbackExceptionGroup` when none did), and, when the request is
instrumented, as an ERROR child span of the request's `chat` span. Both are built here, so every place
that makes more than one attempt at a request records them the same way.
"""

from __future__ import annotations as _annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal

from opentelemetry.trace import Span, Status, StatusCode, Tracer, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ._durable_replay import ReplaySnapshot, snapshot as replay_snapshot
from ._genai_prices import fill_response_cost
from ._instrumentation import (
    model_attributes,
    record_exception,
    response_attributes,
    set_error_status,
    set_provider_request_id,
    span_include_content,
)
from .exceptions import FallbackExceptionGroup, ModelAPIError
from .messages import (
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseEndEvent,
    ModelResponseEndStatus,
    ModelResponseOrigin,
    ModelResponseStartEvent,
)

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .models import Model

__all__ = (
    'AttemptStart',
    'AttemptTiming',
    'attempt_timing',
    'carried_attempts',
    'carried_partial_response',
    'carry_attempts',
    'carry_partial_response',
    'describe_error',
    'failed_attempt',
    'mark_attempt_timing',
    'record_attempt_span',
    'response_end_event',
    'response_start_event',
)

ATTEMPT_ATTRIBUTE = 'pydantic_ai.model_request.attempt'
"""The zero-based position of an attempt among the attempts at its request."""


@dataclass(frozen=True)
class AttemptStart:
    """When an attempt started: a wall-clock timestamp for the record, and a monotonic one to time it by."""

    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    _monotonic_ns: int = field(default_factory=perf_counter_ns)
    _replay: ReplaySnapshot | None = field(default_factory=replay_snapshot)

    def replayed(self) -> bool:
        """Whether the attempt was replayed by a durable engine, so its telemetry was recorded when it ran."""
        return self._replay is not None and self._replay.replayed()

    def elapsed(self) -> timedelta:
        """How long it has been since the attempt started, unaffected by changes to the system clock."""
        return timedelta(microseconds=(perf_counter_ns() - self._monotonic_ns) / 1e3)


@dataclass(frozen=True)
class AttemptTiming:
    """When a durable unit's model request started, and how long it ran until it raised or returned."""

    timestamp: datetime
    duration: timedelta

    @classmethod
    def since(cls, start: AttemptStart) -> AttemptTiming:
        """The timing of a request that started at `start` and ends now."""
        return cls(start.timestamp, start.elapsed())


_ATTEMPT_TIMING = '_pydantic_ai_attempt_timing'


def mark_attempt_timing(target: object, timing: AttemptStart | AttemptTiming) -> None:
    """Mark `target` with the timing of the durable unit that produced it: one that started at `timing`, or `timing`.

    `target` is the error the unit ended with, or the stream that replays the response it returned (see
    `DurableModel.request_stream`). The run records a failed attempt in workflow code, around the unit rather than
    inside it, so a replay, which hands over the unit's recorded result without running it, would time the attempt
    again. The mark rides on what the engine records, so the attempt keeps the timing it had when it ran (see
    `failed_attempt`). A model that raises the same error object again is marked again, so the mark is that of the
    latest unit it ended.
    """
    if isinstance(timing, AttemptStart):
        timing = AttemptTiming.since(timing)
    setattr(target, _ATTEMPT_TIMING, timing)


def attempt_timing(target: object) -> AttemptTiming | None:
    """The timing `mark_attempt_timing` put on `target`, if any."""
    timing = getattr(target, _ATTEMPT_TIMING, None)
    return timing if isinstance(timing, AttemptTiming) else None


_CARRIED_ATTEMPTS = '_pydantic_ai_failed_attempts'


def carry_attempts(error: BaseException, attempts: list[ModelRequestAttempt]) -> None:
    """Carry the attempts a model made before `error` ended its request, so the run still counts their usage.

    A model that makes attempts of its own, like `FallbackModel`, lists them on the response that answers, or on the
    `FallbackExceptionGroup` when every one failed. When the request ends with another error instead, like a
    cancellation, a timeout or an error `fallback_on` doesn't cover, the rejected responses among them were still
    billed, so they ride on that error to the run, after any an inner model carried.
    """
    # A group lists the attempts itself.
    if attempts and not isinstance(error, FallbackExceptionGroup):
        carried = carried_attempts(error)
        setattr(error, _CARRIED_ATTEMPTS, [*carried, *(attempt for attempt in attempts if attempt not in carried)])


def carried_attempts(error: BaseException) -> list[ModelRequestAttempt]:
    """The attempts `carry_attempts` put on `error`, if any."""
    attempts: list[ModelRequestAttempt] = getattr(error, _CARRIED_ATTEMPTS, [])
    return attempts


_CARRIED_PARTIAL_RESPONSE = '_pydantic_ai_partial_response'


def carry_partial_response(error: BaseException, response: ModelResponse) -> None:
    """Carry what a stream that failed with `error` before its first event was billed for, so the run still counts it.

    A provider can report usage when it opens a stream, like the input tokens of Anthropic's `message_start`, and
    then fail before any output reaches the consumer. The request can still fall back or retry then, so the
    `StreamedResponse` is discarded, and its partial response rides on the error to the attempt record instead.
    """
    setattr(error, _CARRIED_PARTIAL_RESPONSE, response)


def carried_partial_response(error: BaseException) -> ModelResponse | None:
    """The partial response `carry_partial_response` put on `error`, if any."""
    response: ModelResponse | None = getattr(error, _CARRIED_PARTIAL_RESPONSE, None)
    return response


def failed_attempt(
    model: Model,
    failure: Exception | ModelResponse,
    *,
    start: AttemptStart,
    duration: timedelta,
    kind: Literal['retry', 'fallback'] = 'fallback',
    timing: AttemptTiming | None = None,
) -> ModelRequestAttempt:
    """Describe an attempt at a request to `model` that raised `failure`, or returned the rejected response `failure`.

    `kind` says whether the request moved on from it to the same model or another one. A rejected response's cost is
    filled in first, so the attempt carries it, as is that of a stream the error ended after the provider billed for
    it (see `carry_partial_response`). An error timed inside the durable unit that raised it (see `mark_attempt_timing`)
    keeps that timing instead of `start` and `duration`, so a replay records the attempt as it ran, as does a response
    given the `timing` of the durable units that streamed it.
    """
    timestamp = start.timestamp
    if timing is not None:
        timestamp, duration = timing.timestamp, timing.duration
    if isinstance(failure, Exception):
        if (marked := attempt_timing(failure)) is not None:
            # Timed inside the durable unit that raised it, so a replay of the unit keeps what it recorded.
            timestamp, duration = marked.timestamp, marked.duration
        if (partial := carried_partial_response(failure)) is not None:
            fill_response_cost(partial)
        return ModelRequestAttempt(
            model_name=model.model_name,
            provider_name=model.system,
            outcome='error',
            error=describe_error(failure),
            timestamp=timestamp,
            duration=duration,
            usage=partial.usage if partial is not None else None,
            kind=kind,
            retry_after=failure.retry_after if isinstance(failure, ModelAPIError) else None,
        )
    fill_response_cost(failure)
    return ModelRequestAttempt(
        model_name=failure.model_name or model.model_name,
        provider_name=failure.provider_name or model.system,
        outcome='rejected',
        timestamp=timestamp,
        duration=duration,
        usage=failure.usage,
        kind=kind,
    )


def response_start_event(origin: ModelResponseOrigin, response: ModelResponse) -> ModelResponseStartEvent:
    """The `ModelResponseStartEvent` of the response `origin` names, `response` being it as streamed so far.

    The agent stream and the durable model streams both build their starts here, so the two can't drift apart.
    """
    return ModelResponseStartEvent(
        origin=origin,
        model_name=response.model_name,
        provider_name=response.provider_name,
        # The attempt at the request step that this response replaces, if it's not the first.
        replaces=None if origin.attempt == 1 else replace(origin, attempt=origin.attempt - 1).response_id,
    )


def response_end_event(
    origin: ModelResponseOrigin,
    status: ModelResponseEndStatus,
    response: ModelResponse,
    run_context: RunContext[Any],
    *,
    error: Exception | None = None,
    model_id: str | None = None,
) -> ModelResponseEndEvent:
    """The `ModelResponseEndEvent` with `status` of the response `origin` names, stamped with the run it belongs to.

    A stream that stopped before it finished leaves its response `'incomplete'`, which is recorded as `'interrupted'`,
    as the run records a partial response it stopped. The agent stream and the durable model streams both build their
    ends here, so the two can't drift apart.

    A `model_id` fills the response's when it has none, as the agent stream does for the response it records.
    """
    state = response.state
    if status in ('failed', 'interrupted') and state == 'incomplete':
        state = 'interrupted'
    return ModelResponseEndEvent(
        origin=origin,
        status=status,
        response=replace(
            response,
            state=state,
            model_id=response.model_id or model_id,
            run_id=run_context.run_id,
            conversation_id=run_context.conversation_id,
        ),
        error=None if error is None else describe_error(error),
    )


def record_attempt_span(
    attempt: ModelRequestAttempt,
    failure: Exception | ModelResponse,
    *,
    model: Model,
    index: int,
    parent: Span,
    tracer: Tracer,
    rejected_status: str = 'Response rejected',
) -> None:
    """Record a failed attempt as an ERROR child span of `parent`, the request's `chat` span.

    `rejected_status` is the span's status description when `failure` is a rejected response, which says what
    rejected it where that's known.

    The `chat` span keeps its own outcome, that of the model that answered, the way a failed tool call
    gets its own ERROR span under an agent run that goes on to succeed. The span is only opened once
    the attempt has failed, back-dated to when it started, so the answering attempt, which `chat`
    already describes, gets none, and spans the tried model opened itself, like a decision model's
    `decide`, sit beside this span rather than inside it. It is deliberately not named `chat`, so
    model-call views don't count it as a model call, but a rejected response's usage and cost are
    recorded on it, since they were billed. An error's message and stack trace follow `parent`'s
    `include_content`, since a provider's error response can echo the request.

    Best-effort: telemetry never changes the outcome of the request.
    """
    with suppress(Exception):
        attributes: dict[str, AttributeValue] = {**model_attributes(model), ATTEMPT_ATTRIBUTE: index}
        if isinstance(failure, ModelResponse):
            attributes.update(response_attributes(failure, failure.model_name))
        start_time = _to_ns(attempt.timestamp)
        span = tracer.start_span(
            f'model request attempt {model.model_name}',
            context=set_span_in_context(parent),
            attributes=attributes,
            start_time=start_time,
        )
        # Ended even if describing the failure raises, or the span would never be exported.
        try:
            if isinstance(failure, Exception):
                include_content = span_include_content(parent)
                record_exception(span, failure, include_content=include_content)
                set_error_status(span, failure, include_content=include_content)
                set_provider_request_id(span, failure)
            else:
                span.set_status(Status(StatusCode.ERROR, rejected_status))
        finally:
            span.end(start_time + round(attempt.duration.total_seconds() * 1e9))


def _to_ns(value: datetime) -> int:
    return int(value.timestamp() * 1e9)


def describe_error(error: Exception) -> str:
    """Describe an error as `'ExceptionType: message'`, the way an OTel span's ERROR status does."""
    name = type(error).__name__
    try:
        message = str(error)
    except Exception:
        # An exception whose `__str__` raises shouldn't cost the attempt its record.
        return name
    return f'{name}: {message}' if message else name
