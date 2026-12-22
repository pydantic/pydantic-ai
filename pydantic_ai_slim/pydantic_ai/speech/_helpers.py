"""Shared internal validation helpers for speech synthesis model adapters."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from pydantic_ai.exceptions import UserError

from .settings import SpeechSettings

__all__ = (
    'merge_headers',
    'validate_extra_body',
    'validate_speech_settings',
    'warn_unsupported_setting',
)


def merge_headers(base: Mapping[str, str], extra: Mapping[str, str] | None) -> dict[str, str]:
    """Merge `extra` headers onto `base` case-insensitively (lazy import to keep `import pydantic_ai` light)."""
    from ..transcription._helpers import merge_headers as _merge_headers

    return _merge_headers(base, extra)


def validate_extra_body(
    extra_body: object,
    *,
    forbidden: Collection[str] = (),
    forbidden_error: str | None = None,
) -> dict[str, object] | None:
    """Validate an `extra_body` mapping (lazy import to keep `import pydantic_ai` light)."""
    from ..transcription._helpers import validate_extra_body as _validate_extra_body

    return _validate_extra_body(extra_body, forbidden=forbidden, forbidden_error=forbidden_error)


def warn_unsupported_setting(model_name: str, setting: str, *, stacklevel: int = 3) -> None:
    """Emit a bounded `UnsupportedSettingWarning` (lazy import to keep `import pydantic_ai` light)."""
    from ..transcription._helpers import warn_unsupported_setting as _warn_unsupported_setting

    _warn_unsupported_setting(model_name, setting, stacklevel=stacklevel + 1)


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
    if timeout is not None and (not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0):
        raise UserError('`timeout` must be a positive number.')
