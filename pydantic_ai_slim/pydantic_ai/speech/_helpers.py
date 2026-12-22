"""Shared internal validation helpers for speech synthesis model adapters."""

from __future__ import annotations

import math

from pydantic_ai.exceptions import UserError

from .settings import SpeechSettings

__all__ = ('validate_speech_settings',)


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
