"""Shared internal helpers for transcription model adapters."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypeVar, assert_never

import httpx2
from pydantic import TypeAdapter, ValidationError

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UnsupportedSettingWarning, UserError
from pydantic_ai.messages import (
    AudioUrl,
    BinaryContent,
    SpeechTimestamp,
    SpeechTimestampGranularity,
    UploadedFile,
    VideoUrl,
)
from pydantic_ai.models import _download_item  # pyright: ignore[reportPrivateUsage]

from .profiles import TranscriptionModelProfile
from .settings import TranscriptionSettings


class _UnusedHttpError(Exception):  # pragma: lax no cover
    pass


if TYPE_CHECKING:
    from httpx import (
        HTTPStatusError as _HttpxStatusError,
        TimeoutException as _HttpxTimeoutException,
        TransportError as _HttpxTransportError,
    )
else:
    try:
        from httpx import (
            HTTPStatusError as _HttpxStatusError,
            TimeoutException as _HttpxTimeoutException,
            TransportError as _HttpxTransportError,
        )
    except ImportError:  # pragma: lax no cover
        _HttpxStatusError = _UnusedHttpError
        _HttpxTransportError = _UnusedHttpError
        _HttpxTimeoutException = _UnusedHttpError

_MEDIA_TYPE_RE = re.compile(r'^[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+$')
_EXTRA_BODY_ADAPTER: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])

_ResponseT = TypeVar('_ResponseT')

AUDIO_FILE_EXTENSIONS: dict[str, str] = {
    'audio/flac': 'flac',
    'audio/x-flac': 'flac',
    'audio/mpeg': 'mp3',
    'audio/mp3': 'mp3',
    'audio/mpga': 'mpga',
    'audio/mp4': 'm4a',
    'audio/m4a': 'm4a',
    'audio/x-m4a': 'm4a',
    'audio/mp4a-latm': 'm4a',
    'audio/ogg': 'ogg',
    'audio/wav': 'wav',
    'audio/x-wav': 'wav',
    'audio/wave': 'wav',
    'audio/webm': 'webm',
    'video/webm': 'webm',
    'video/mp4': 'mp4',
    'video/mpeg': 'mpeg',
}
"""Filename extension per media type accepted by Whisper-style multipart transcription endpoints.

Several aliases are listed per format because `mimetypes` guesses differ across platforms and Python versions.
"""


class TimedTextItem(NamedTuple):
    """Normalized word or segment item used by `map_verbose_timestamps`."""

    text: str
    start: float
    end: float
    raw: dict[str, object]


if TYPE_CHECKING:

    class _HttpResponse(_model_errors.HTTPStatusResponse, Protocol):
        @property
        def text(self) -> str: ...

        def json(self) -> object: ...

    class _AsyncPostClient(Protocol):
        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str] | None = ...,
            params: tuple[tuple[str, str], ...] | None = ...,
            json: dict[str, object] | None = ...,
            content: bytes | None = ...,
            files: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] | None = ...,
            timeout: float = ...,
            follow_redirects: bool = ...,
        ) -> _HttpResponse: ...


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


def is_hosted_endpoint(base_url: str, hosts: Collection[str]) -> bool:
    """Return `True` only for HTTPS URLs targeting one of the provider's canonical cloud `hosts`."""
    parsed = httpx2.URL(base_url)
    return parsed.scheme == 'https' and parsed.host in hosts


def resolve_audio_extension(
    media_type: str,
    extensions: Mapping[str, str],
    *,
    error_message: str,
) -> tuple[str, str]:
    """Normalize `media_type` and resolve its multipart upload filename extension."""
    # Strip MIME parameters like `; codecs=opus` (common on browser MediaRecorder uploads) before matching.
    base_media_type = normalize_media_type(media_type)
    extension = extensions.get(base_media_type)
    if extension is None:
        raise UserError(f'{error_message}, got media type {media_type!r}')
    return extension, base_media_type


def resolve_single_language(
    model_name: str,
    languages: Sequence[str] | None,
    *,
    stacklevel: int = 3,
) -> str | None:
    """Return the first language hint for single-language endpoints, warning if extra entries are dropped."""
    if not languages:
        return None
    if len(languages) > 1:
        warn_dropped_languages(model_name, stacklevel=stacklevel + 1)
    return languages[0]


def validate_extra_body(
    extra_body: object,
    *,
    forbidden: Collection[str] = (),
    forbidden_error: str | None = None,
) -> dict[str, object] | None:
    """Validate an `extra_body` mapping and reject reserved request keys."""
    if extra_body is None:
        return None
    try:
        extra_dict = _EXTRA_BODY_ADAPTER.validate_python(extra_body)
    except ValidationError as e:
        raise UserError(f'`extra_body` must be a dict with string keys: {e}') from e
    if overlapping := set(forbidden) & extra_dict.keys():
        if forbidden_error is not None:
            raise UserError(forbidden_error)
        keys = ', '.join(f'`{k}`' for k in sorted(overlapping))
        raise UserError(f'Cannot set {keys} via `extra_body`; pass `model` and `audio` directly.')
    return extra_dict


def serialize_form_value(value: object) -> str:
    """Serialize an `extra_body` value for a multipart form field."""
    return json.dumps(value) if isinstance(value, (dict, list)) else str(value)


def build_timestamp(
    text: str,
    start_seconds: float,
    end_seconds: float,
    *,
    granularity: SpeechTimestampGranularity,
    speaker_id: str | None = None,
) -> SpeechTimestamp:
    """Build a millisecond `SpeechTimestamp` from second offsets."""
    return SpeechTimestamp(
        text=text,
        start_ms=round(start_seconds * 1000),
        duration_ms=max(0, round((end_seconds - start_seconds) * 1000)),
        granularity=granularity,
        speaker_id=speaker_id,
    )


def _dump_verbose_extras(
    *,
    segments: Sequence[TimedTextItem] | None = None,
    words: Sequence[TimedTextItem] | None = None,
) -> dict[str, list[dict[str, object]]]:
    extra: dict[str, list[dict[str, object]]] = {}
    if segments:
        extra['segments'] = [segment.raw for segment in segments]
    if words:
        extra['words'] = [word.raw for word in words]
    return extra


def map_verbose_timestamps(
    *,
    words: Sequence[TimedTextItem] | None,
    segments: Sequence[TimedTextItem] | None,
    timestamps_setting: bool | SpeechTimestampGranularity | None,
) -> tuple[list[SpeechTimestamp], dict[str, list[dict[str, object]]]]:
    """Map Whisper-style `words` and `segments` onto `SpeechTimestamp` entries and remaining `provider_details`."""
    if timestamps_setting is False:
        return [], _dump_verbose_extras(segments=segments, words=words)
    if words and (timestamps_setting == 'word' or not segments):
        mapped = [build_timestamp(w.text, w.start, w.end, granularity='word') for w in words]
        return mapped, _dump_verbose_extras(segments=segments)
    if segments:
        mapped = [build_timestamp(s.text, s.start, s.end, granularity='segment') for s in segments]
        return mapped, _dump_verbose_extras(words=words)
    return [], {}


async def post_json(
    client: _AsyncPostClient,
    url: str,
    *,
    model_name: str,
    response_adapter: TypeAdapter[_ResponseT],
    headers: dict[str, str],
    params: tuple[tuple[str, str], ...] | None = None,
    json_body: dict[str, object] | None = None,
    content: bytes | None = None,
    files: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] | None = None,
    timeout: float | None = None,
) -> tuple[_ResponseT, Mapping[str, str]]:
    """Send a POST request without redirects and decode/validate its JSON object response."""
    try:
        if timeout is not None:
            response = await client.post(
                url,
                headers=headers,
                params=params,
                json=json_body,
                content=content,
                files=files,
                timeout=timeout,
                follow_redirects=False,
            )
        else:
            response = await client.post(
                url,
                headers=headers,
                params=params,
                json=json_body,
                content=content,
                files=files,
                follow_redirects=False,
            )
    except (httpx2.HTTPStatusError, _HttpxStatusError) as e:
        raise _model_errors.transport_status_error(model_name, e.response) from e
    except (httpx2.TransportError, _HttpxTransportError) as e:
        raise _model_errors.connection_error(
            model_name, str(e), e, timeout=isinstance(e, (httpx2.TimeoutException, _HttpxTimeoutException))
        ) from e

    if response.status_code >= 300:
        raise _model_errors.transport_status_error(model_name, response)

    try:
        raw_payload = response.json()
    except ValueError as e:
        raise ModelAPIError(model_name=model_name, message=f'Invalid JSON response: {e}') from e
    if not isinstance(raw_payload, dict):
        raise ModelAPIError(model_name=model_name, message=f'Expected a JSON object response, got: {raw_payload!r}')
    try:
        parsed = response_adapter.validate_python(raw_payload)
    except ValidationError as e:
        raise UnexpectedModelBehavior(f'Invalid response from {model_name}: {e}', response.text) from e
    return parsed, response.headers
