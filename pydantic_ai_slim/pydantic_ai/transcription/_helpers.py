"""Shared internal helpers for transcription model adapters."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import assert_never

from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, UploadedFile, VideoUrl
from pydantic_ai.models import _download_item  # pyright: ignore[reportPrivateUsage]

from .profiles import TranscriptionModelProfile
from .settings import TranscriptionSettings

_MEDIA_TYPE_RE = re.compile(r'^[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+$')


def normalize_media_type(media_type: str) -> str:
    """Strip MIME parameters (e.g. `; codecs=opus`), normalize case, and validate `type/subtype` syntax."""
    normalized = media_type.split(';', 1)[0].strip().lower()
    if not _MEDIA_TYPE_RE.fullmatch(normalized):
        raise UserError(f'Invalid media type {media_type!r}.')
    return normalized


async def download_audio_bytes(audio: AudioUrl | VideoUrl | BinaryContent | UploadedFile) -> tuple[bytes, str]:
    """Resolve an `AudioUrl`, `VideoUrl`, or `BinaryContent` into `(bytes, raw_media_type)`."""
    if isinstance(audio, UploadedFile):
        raise UserError('This transcription model does not support `UploadedFile` inputs')
    if isinstance(audio, (AudioUrl, VideoUrl)):
        downloaded = await _download_item(audio, data_format='bytes')
        return downloaded['data'], downloaded['data_type']
    elif isinstance(audio, BinaryContent):
        return audio.data, audio.media_type
    else:
        assert_never(audio)


def warn_dropped_languages(model_name: str, *, stacklevel: int = 3) -> None:
    """Emit a bounded per-model warning when a single-language model ignores extra language hints."""
    # Fixed message per model so Python's default warning registry stays bounded and warns once per model.
    warnings.warn(
        f'Model {model_name!r} only accepts a single language hint; using the first entry and ignoring the rest.',
        UnsupportedSettingWarning,
        stacklevel=stacklevel,
    )


def warn_unsupported_setting(model_name: str, setting: str, *, stacklevel: int = 3) -> None:
    """Emit a bounded per-model `UnsupportedSettingWarning` for an unsupported setting."""
    warnings.warn(
        f'The `{setting}` setting is not supported by model {model_name!r} and will be ignored.',
        UnsupportedSettingWarning,
        stacklevel=stacklevel,
    )


def warn_unsupported_common_settings(
    model_name: str,
    settings: TranscriptionSettings,
    profile: TranscriptionModelProfile,
    *,
    stacklevel: int = 3,
) -> None:
    """Emit `UnsupportedSettingWarning` for shared `TranscriptionSettings` this model's profile doesn't support."""
    if settings.get('diarize') and not profile.get('supports_diarization'):
        warn_unsupported_setting(model_name, 'diarize', stacklevel=stacklevel + 1)
    if settings.get('keyterms') and not profile.get('supports_keyterms'):
        warn_unsupported_setting(model_name, 'keyterms', stacklevel=stacklevel + 1)
    timestamps = settings.get('timestamps')
    if timestamps and not profile.get('supports_timestamps'):
        warn_unsupported_setting(model_name, 'timestamps', stacklevel=stacklevel + 1)
    elif isinstance(timestamps, str) and timestamps not in profile.get(
        'supported_timestamp_granularities', frozenset()
    ):
        warn_unsupported_setting(model_name, f'timestamps={timestamps!r}', stacklevel=stacklevel + 1)


def merge_headers(base: Mapping[str, str], extra: Mapping[str, str] | None) -> dict[str, str]:
    """Merge `extra` headers onto `base` case-insensitively so overrides replace default headers."""
    if not extra:
        return dict(base)
    override_lower = {k.lower() for k in extra}
    merged = {k: v for k, v in base.items() if k.lower() not in override_lower}
    merged.update(extra)
    return merged


def merge_extra_query(
    params: list[tuple[str, str]],
    extra_query: Mapping[str, str | int | float | bool | Sequence[str]] | None,
) -> list[tuple[str, str]]:
    """Append `extra_query` pairs onto a query-parameter list, expanding sequences into repeated keys."""
    if not extra_query:
        return params
    merged = list(params)
    for key, value in extra_query.items():
        if isinstance(value, bool):
            merged.append((key, 'true' if value else 'false'))
        elif isinstance(value, str):
            merged.append((key, value))
        elif isinstance(value, Sequence):
            for item in value:
                merged.append((key, item))
        else:
            merged.append((key, str(value)))
    return merged
