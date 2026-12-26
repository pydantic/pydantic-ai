"""Lightweight modality-agnostic helpers shared by provider adapters (e.g. speech and transcription)."""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping
from typing import cast

from .exceptions import UnsupportedSettingWarning, UserError

__all__ = ('merge_headers', 'validate_extra_body', 'warn_unsupported_setting')


def warn_unsupported_setting(model_name: str, setting: str, *, stacklevel: int = 3) -> None:
    """Emit a bounded per-model `UnsupportedSettingWarning` for an unsupported setting."""
    warnings.warn(
        f'The `{setting}` setting is not supported by model {model_name!r} and will be ignored.',
        UnsupportedSettingWarning,
        stacklevel=stacklevel,
    )


def merge_headers(base: Mapping[str, str], extra: Mapping[str, str] | None) -> dict[str, str]:
    """Merge `extra` headers onto `base` case-insensitively so overrides replace default headers."""
    if not extra:
        return dict(base)
    override_lower = {k.lower() for k in extra}
    merged = {k: v for k, v in base.items() if k.lower() not in override_lower}
    merged.update(extra)
    return merged


def validate_extra_body(
    extra_body: object,
    *,
    forbidden: Collection[str] = (),
    forbidden_error: str | None = None,
) -> dict[str, object] | None:
    """Validate `extra_body` is a string-keyed dict and reject reserved keys without echoing raw values."""
    if extra_body is None:
        return None
    if not isinstance(extra_body, dict) or not all(isinstance(k, str) for k in cast(dict[object, object], extra_body)):
        raise UserError('`extra_body` must be a dict with string keys.')
    extra_dict = cast(dict[str, object], extra_body)
    if overlapping := set(forbidden) & extra_dict.keys():
        if forbidden_error is not None:
            raise UserError(forbidden_error)
        keys = ', '.join(f'`{k}`' for k in sorted(overlapping))
        raise UserError(f'Cannot set {keys} via `extra_body`; pass `model` and `audio` directly.')
    return extra_dict
