"""Classify and format sub-agent and model errors into actionable summaries and details."""

from __future__ import annotations

import time
from dataclasses import dataclass

from pydantic_ai.exceptions import (
    ContentFilterError,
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

    kind: str
    summary: str
    action: str
    retry_after: float | None = None
    model_name: str | None = None


def _numeric(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    return None


def _body_retry_after(body: object, *, now: float) -> float | None:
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
    if exc.retry_after is not None and exc.retry_after >= 0:
        return float(exc.retry_after)
    return _body_retry_after(exc.body, now=time.time() if now is None else now)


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


def _classify_limit_error(exc: BaseException, *, target: str, retry_after: float | None) -> ClassifiedError | None:
    if isinstance(exc, ModelQuotaExceededError):
        reset = f' (resets in {format_reset_duration(retry_after)})' if retry_after is not None else ''
        return ClassifiedError(
            kind='quota',
            summary=f'Usage limit reached on {target}{reset}.',
            action=(
                f'Quota is exhausted for {target}{reset}; do not retry on it. '
                'Delegate on another available model or handle the work directly.'
            ),
            retry_after=retry_after,
            model_name=target,
        )
    if isinstance(exc, ModelRateLimitError):
        wait = f' (retry in {format_reset_duration(retry_after)})' if retry_after is not None else ''
        return ClassifiedError(
            kind='rate_limit',
            summary=f'Rate limit reached on {target}{wait}.',
            action=f'Wait before retrying on {target}{wait}, or delegate on another available model.',
            retry_after=retry_after,
            model_name=target,
        )
    return None


def _classify_request_error(exc: BaseException, *, target: str) -> ClassifiedError | None:
    if isinstance(exc, ModelContextWindowExceededError):
        return ClassifiedError(
            kind='context_window',
            summary=f'Context window exceeded on {target}.',
            action='Split the task into smaller pieces, pass less context, or delegate to a model with a larger context window.',
            model_name=target,
        )
    if isinstance(exc, ModelAuthenticationError):
        return ClassifiedError(
            kind='auth',
            summary=f'Authentication failed on {target}.',
            action='Credentials for this model are missing or invalid; delegate on another available model.',
            model_name=target,
        )
    if isinstance(exc, ModelNotFoundError):
        return ClassifiedError(
            kind='not_found',
            summary=f'Model not found: {target}.',
            action='This model is unavailable on the current account; delegate on another available model.',
            model_name=target,
        )
    if isinstance(exc, ContentFilterError):
        return ClassifiedError(
            kind='content_filter',
            summary=f'Content filtered by {target}.',
            action='The provider blocked the response; rephrase the prompt or delegate on another model.',
            model_name=target,
        )
    if isinstance(exc, (ModelFeatureUnsupportedError, ModelSchemaTooComplexError)):
        return ClassifiedError(
            kind='unsupported',
            summary=f'Request rejected by {target} (unsupported feature or schema).',
            action='Delegate on another available model that supports these parameters.',
            model_name=target,
        )
    return None


def _classify_transient_error(exc: BaseException, *, target: str, retry_after: float | None) -> ClassifiedError | None:
    if isinstance(exc, (ModelOverloadedError, ModelUnavailableError, ModelServerError)):
        return ClassifiedError(
            kind='unavailable',
            summary=f'Provider temporarily unavailable on {target}.',
            action='Retry shortly or delegate on another available model.',
            retry_after=retry_after,
            model_name=target,
        )
    if isinstance(exc, (ModelTimeoutError, ModelRequestTimeout, ModelConnectionError)):
        return ClassifiedError(
            kind='timeout',
            summary=f'Request timed out or lost connection on {target}.',
            action='Retry the task or delegate on another available model.',
            retry_after=retry_after,
            model_name=target,
        )
    return None


def classify_model_error(
    exc: BaseException, *, model_name: str | None = None, now: float | None = None
) -> ClassifiedError | None:
    """Classify a model or provider exception into a human-readable summary and actionable guidance."""
    target = _model_label(exc, model_name)
    retry_after = extract_retry_after(exc, now=now)
    return (
        _classify_limit_error(exc, target=target, retry_after=retry_after)
        or _classify_request_error(exc, target=target)
        or _classify_transient_error(exc, target=target, retry_after=retry_after)
    )


def format_task_error(exc: BaseException, *, model_name: str | None = None, now: float | None = None) -> str:
    """Format a task exception: classified model errors include summary, action, and details; others stay raw."""
    classified = classify_model_error(exc, model_name=model_name, now=now)
    raw = f'{type(exc).__name__}: {exc}'
    if classified is None:
        return raw
    return f'{classified.summary}\nAction: {classified.action}\nDetails: {raw}'


def error_summary_line(output: str, *, max_len: int = 120) -> str:
    """First non-empty line of a failure output, truncated cleanly for compact rows and headers."""
    line = next((part.strip() for part in output.splitlines() if part.strip()), '')
    if len(line) <= max_len:
        return line
    return line[: max_len - 1].rstrip() + '…'


def classified_error_summary(output: str, *, max_len: int = 120) -> str:
    """Trusted one-line summary for a classified provider/model error, or `''` for untrusted raw child output."""
    if '\nAction: ' not in output:
        return ''
    return error_summary_line(output, max_len=max_len)
