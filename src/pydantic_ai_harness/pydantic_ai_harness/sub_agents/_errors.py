"""Classify and format sub-agent and model errors into actionable summaries and details."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic_ai.exceptions import (
    ContentFilterError,
    FallbackExceptionGroup,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelFeatureUnsupportedError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestTimeout,
    ModelSchemaTooComplexError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from pydantic_ai_harness._typeguards import is_str_keyed_dict


@dataclass(frozen=True, kw_only=True)
class ClassifiedError:
    """Structured classification of a provider or model failure."""

    summary: str
    action: str


def _numeric(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and 0 <= value < math.inf:
        return float(value)
    return None


def _body_retry_after(body: object, *, now: float) -> float | None:
    # The ChatGPT subscription backend's `usage_limit_reached` body (see `pydantic_ai/_model_errors.py`) gives
    # `resets_in_seconds`, or `resets_at` as a Unix timestamp in seconds, at the top level or under `error`.
    if not is_str_keyed_dict(body):
        return None
    nested = body.get('error')
    sources = (body, nested) if is_str_keyed_dict(nested) else (body,)
    for source in sources:
        if (seconds := _numeric(source.get('resets_in_seconds'))) is not None:
            return seconds
        if (resets_at := _numeric(source.get('resets_at'))) is not None:
            return max(0.0, resets_at - now)
    return None


def extract_retry_after(exc: BaseException, *, now: float | None = None) -> float | None:
    """Seconds until retry or reset reported by `exc` (via `retry_after` or error body fields), or `None`."""
    if not isinstance(exc, ModelAPIError):
        return None
    if (seconds := _numeric(exc.retry_after)) is not None:
        return seconds
    return _body_retry_after(exc.body, now=time.time() if now is None else now)


def format_reset_time(timestamp: float) -> str | None:
    """`timestamp` as `2026-12-21 15:00:00 UTC`, rounded up to the second, or `None` when out of range."""
    try:
        return f'{datetime.fromtimestamp(math.ceil(timestamp), UTC):%Y-%m-%d %H:%M:%S} UTC'
    except (ValueError, OverflowError, OSError):
        return None


def format_reset_duration(seconds: float) -> str:
    """Human-readable reset or wait duration such as `3 days`, `2 hours`, `15 minutes`, or `45s`."""
    total = max(1, int(round(seconds)))
    if total >= 86400:
        days = round(total / 86400)
        return f'{days} day' if days == 1 else f'{days} days'
    if total >= 3600:
        hours = round(total / 3600)
        return f'{hours} hour' if hours == 1 else f'{hours} hours'
    if total >= 60:
        minutes = round(total / 60)
        return f'{minutes} minute' if minutes == 1 else f'{minutes} minutes'
    return f'{total}s'


def _model_label(exc: BaseException, model_name: str | None) -> str:
    name = model_name or (exc.model_name if isinstance(exc, ModelAPIError) and exc.model_name else None)
    return name or 'the model'


def _when(retry_after: float | None, *, at: float | None, relative: str, absolute: str) -> str:
    """` (resets in 2 hours)`, or ` (resets at ... UTC)` when `at` is the time now, so saved text stays true."""
    if retry_after is None:
        return ''
    if at is not None and (time_text := format_reset_time(at + retry_after)) is not None:
        return f' ({absolute} {time_text})'
    return f' ({relative} {format_reset_duration(retry_after)})'


def _classify_limit_error(
    exc: BaseException, *, target: str, retry_after: float | None, at: float | None
) -> ClassifiedError | None:
    if isinstance(exc, ModelQuotaExceededError):
        reset = _when(retry_after, at=at, relative='resets in', absolute='resets at')
        return ClassifiedError(
            summary=f'Usage limit reached on {target}{reset}.',
            action=(
                f'Quota is exhausted for {target}{reset}; do not retry on it. '
                'Use another model if one is available, or handle the work directly.'
            ),
        )
    if isinstance(exc, ModelRateLimitError):
        wait = _when(retry_after, at=at, relative='retry in', absolute='retry after')
        return ClassifiedError(
            summary=f'Rate limit reached on {target}{wait}.',
            action=f'Wait before retrying on {target}{wait}, or use another model if one is available.',
        )
    return None


def _classify_request_error(exc: BaseException, *, target: str) -> ClassifiedError | None:
    if isinstance(exc, ModelContextWindowExceededError):
        return ClassifiedError(
            summary=f'Context window exceeded on {target}.',
            action='Split the task into smaller pieces, pass less context, or use a model with a larger context window.',
        )
    if isinstance(exc, ModelAuthenticationError):
        return ClassifiedError(
            summary=f'Authentication failed on {target}.',
            action='Credentials for this model are missing or invalid; use another model if one is available.',
        )
    if isinstance(exc, ModelNotFoundError):
        return ClassifiedError(
            summary=f'Model not found: {target}.',
            action='This model is unavailable on the current account; use another model if one is available.',
        )
    if isinstance(exc, ContentFilterError):
        return ClassifiedError(
            summary=f'Content filtered by {target}.',
            action='The provider blocked the response; rephrase the prompt or use another model.',
        )
    if isinstance(exc, (ModelFeatureUnsupportedError, ModelSchemaTooComplexError)):
        return ClassifiedError(
            summary=f'Request rejected by {target} (unsupported feature or schema).',
            action='Use another model that supports these parameters, if one is available.',
        )
    return None


def _classify_transient_error(exc: BaseException, *, target: str) -> ClassifiedError | None:
    if isinstance(exc, (ModelOverloadedError, ModelUnavailableError, ModelServerError)):
        return ClassifiedError(
            summary=f'Provider temporarily unavailable on {target}.',
            action='Retry shortly or use another model if one is available.',
        )
    if isinstance(exc, (ModelTimeoutError, ModelRequestTimeout, ModelConnectionError)):
        return ClassifiedError(
            summary=f'Request timed out or lost connection on {target}.',
            action='Retry the task or use another model if one is available.',
        )
    return None


def _shared_failure(group: FallbackExceptionGroup, *, now: float) -> tuple[Exception, float | None] | None:
    """One of `group`'s errors and the soonest retry when each reports one, if all of them are the same kind of failure."""
    errors: tuple[Exception, ...] = group.exceptions
    kinds = {
        _classify_limit_error(exc, target='', retry_after=None, at=None)
        or _classify_request_error(exc, target='')
        or _classify_transient_error(exc, target='')
        for exc in errors
    }
    if len(kinds) > 1 or None in kinds:
        return None
    waits = [wait for exc in errors if (wait := extract_retry_after(exc, now=now)) is not None]
    return errors[0], min(waits) if len(waits) == len(errors) else None


def classify_model_error(
    exc: BaseException, *, model_name: str | None = None, now: float | None = None, absolute: bool = False
) -> ClassifiedError | None:
    """Classify a model or provider exception into a human-readable summary and actionable guidance.

    `absolute` states reset times as UTC timestamps instead of durations, for text that is saved and read later.
    A `FallbackExceptionGroup` is classified when all its models failed the same way.
    """
    target = _model_label(exc, model_name)
    now = time.time() if now is None else now
    if isinstance(exc, FallbackExceptionGroup):
        if (shared := _shared_failure(exc, now=now)) is None:
            return None
        exc, retry_after = shared
        target = f'every model tried for {target}'
    else:
        retry_after = extract_retry_after(exc, now=now)
    return (
        _classify_limit_error(exc, target=target, retry_after=retry_after, at=now if absolute else None)
        or _classify_request_error(exc, target=target)
        or _classify_transient_error(exc, target=target)
    )


def format_classified_error(
    exc: BaseException, *, model_name: str | None = None, now: float | None = None
) -> tuple[str, str | None]:
    """Format a task exception, returning `(output, error_summary)` with `error_summary` set only when classified."""
    classified = classify_model_error(exc, model_name=model_name, now=now)
    raw = f'{type(exc).__name__}: {exc}'
    if classified is None:
        return raw, None
    return f'{classified.summary}\nAction: {classified.action}\nDetails: {raw}', classified.summary


def error_summary_line(output: str, *, max_len: int = 120) -> str:
    """First non-empty line of a failure output, truncated cleanly for compact rows and headers."""
    line = next((part.strip() for part in output.splitlines() if part.strip()), '')
    if len(line) <= max_len:
        return line
    return line[: max_len - 1].rstrip() + '…'
