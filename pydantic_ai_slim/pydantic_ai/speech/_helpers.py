"""Shared internal validation helpers for speech synthesis model adapters."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import cast

from pydantic_ai.exceptions import UserError

from .settings import SpeechSettings

__all__ = ('reject_header_control_chars', 'validate_speech_extra_body', 'validate_speech_settings')


def reject_header_control_chars(headers: Mapping[str, str]) -> None:
    """Reject HTTP header names or values containing CR, LF, or NUL without echoing them."""
    for key, value in headers.items():
        if any(c in '\r\n\x00' for c in key) or any(c in '\r\n\x00' for c in value):
            raise UserError('HTTP header names and values must not contain control characters.')


def validate_speech_extra_body(
    extra_body: object,
    *,
    forbidden: Collection[str],
    forbidden_error: str,
) -> dict[str, object] | None:
    """Validate `extra_body` is a string-keyed dict without echoing raw values into errors."""
    if extra_body is None:
        return None
    if not isinstance(extra_body, dict) or not all(isinstance(k, str) for k in cast(dict[object, object], extra_body)):
        raise UserError('`extra_body` must be a dict with string keys.')
    extra_dict = cast(dict[str, object], extra_body)
    if set(forbidden) & extra_dict.keys():
        raise UserError(forbidden_error)
    return extra_dict


def validate_speech_settings(settings: SpeechSettings) -> None:
    """Validate provider-independent `SpeechSettings` invariants before sending a request."""
    sample_rate = settings.get('sample_rate')
    if sample_rate is not None and (
        not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0
    ):
        raise UserError('`sample_rate` must be a positive integer.')

    speed = settings.get('speed')
    if speed is not None and (not isinstance(speed, (int, float)) or isinstance(speed, bool) or speed <= 0):
        raise UserError('`speed` must be a positive number.')

    timeout = settings.get('timeout')
    if timeout is not None and (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or (isinstance(timeout, float) and not math.isfinite(timeout))
        or timeout <= 0
    ):
        raise UserError('`timeout` must be a positive finite number.')

    extra_headers = settings.get('extra_headers')
    if extra_headers is not None:
        if not isinstance(extra_headers, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in cast(Mapping[object, object], extra_headers).items()
        ):
            raise UserError('`extra_headers` must be a dict with string keys and string values.')
        reject_header_control_chars(extra_headers)
