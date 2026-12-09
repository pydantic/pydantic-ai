from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import SpeechTimestamp, UploadedFile
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    merge_extra_query,
    merge_headers,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from pydantic_ai.providers.cohere import CohereProvider
except ImportError as _import_error:
    raise ImportError(
        'Please install `cohere` to use the Cohere transcription model, '
        'you can use the `cohere` optional group — `pip install "pydantic-ai-slim[cohere]"`'
    ) from _import_error

LatestCohereTranscriptionModelNames = Literal[
    'cohere-transcribe-2.0',
    'cohere-transcribe-2.0-nano',
    'cohere-transcribe-03-2026',
]
"""Latest Cohere Transcribe batch speech-to-text models."""

CohereTranscriptionModelName = str | LatestCohereTranscriptionModelNames
"""Possible Cohere transcription model names."""

_FILE_EXTENSIONS: dict[str, str] = {
    'audio/flac': 'flac',
    'audio/x-flac': 'flac',
    'audio/mpeg': 'mp3',
    'audio/mp3': 'mp3',
    'audio/mpga': 'mpga',
    'audio/ogg': 'ogg',
    'audio/wav': 'wav',
    'audio/x-wav': 'wav',
    'audio/wave': 'wav',
}

_COHERE_NON_CONTENT_SETTINGS = frozenset({'cohere_temperature', 'cohere_transcript_mode'})


class CohereTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Cohere audio transcription request (`POST /v2/audio/transcriptions`)."""

    # ALL FIELDS MUST BE `cohere_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    cohere_temperature: float
    """Sampling temperature between `0` and `1`."""

    cohere_transcript_mode: Literal['clean', 'verbatim']
    """Formatting mode for `cohere-transcribe-2.0` models: `'clean'` strips disfluencies, `'verbatim'` keeps them."""


@dataclass(init=False, eq=False)
class CohereTranscriptionModel(TranscriptionModel):
    """Cohere Transcribe batch speech-to-text model implementation.

    Calls Cohere's `/v2/audio/transcriptions` endpoint using
    [`CohereProvider`][pydantic_ai.providers.cohere.CohereProvider]'s configured HTTP transport and credentials,
    supporting `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano`, and `cohere-transcribe-03-2026`.
    """

    _model_name: CohereTranscriptionModelName = field(repr=False)
    _provider: CohereProvider = field(repr=False)

    def __init__(
        self,
        model_name: CohereTranscriptionModelName,
        *,
        provider: Literal['cohere'] | Provider[Any] = 'cohere',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize a Cohere transcription model.

        Args:
            model_name: Cohere Transcribe model ID (e.g. `'cohere-transcribe-2.0'`, `'cohere-transcribe-03-2026'`).
            provider: `'cohere'` (default) or a [`CohereProvider`][pydantic_ai.providers.cohere.CohereProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, CohereProvider):
            raise UserError('`CohereTranscriptionModel` requires a `CohereProvider` or `provider="cohere"`.')
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        supports_timestamps = self._model_name != 'cohere-transcribe-03-2026'
        return {
            'supports_multiple_languages': False,
            'supports_url_passthrough': False,
            'supports_uploaded_files': False,
            'supports_diarization': False,
            'supports_timestamps': supports_timestamps,
            'supported_timestamp_granularities': frozenset({'word'}) if supports_timestamps else frozenset(),
            'supports_keyterms': False,
            'supports_prompt': False,
            'non_content_settings': _COHERE_NON_CONTENT_SETTINGS,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url.rstrip('/')

    @property
    def model_name(self) -> CohereTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using Cohere's `/v2/audio/transcriptions` endpoint."""
        check_allow_model_requests()
        typed_settings = cast(CohereTranscriptionSettings, self.prepare_transcribe(audio, settings))
        if isinstance(audio, UploadedFile):
            raise UserError('Cohere transcription does not support `UploadedFile` inputs')

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, typed_settings, profile)

        multipart = await _build_multipart(self.model_name, audio, typed_settings, profile)
        headers = self._headers(typed_settings)
        params = tuple(merge_extra_query([], typed_settings.get('extra_query'))) or None
        payload, request_id = await self._post_transcription(
            multipart=multipart, headers=headers, params=params, timeout=typed_settings.get('timeout')
        )
        return self._map_response(payload, typed_settings, request_id=request_id)

    def _headers(self, settings: CohereTranscriptionSettings) -> dict[str, str]:
        wrapper = self._provider.client._client_wrapper  # pyright: ignore[reportPrivateUsage]
        return merge_headers(wrapper.get_headers(), settings.get('extra_headers'))

    async def _post_transcription(
        self,
        *,
        multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]],
        headers: dict[str, str],
        params: tuple[tuple[str, str], ...] | None,
        timeout: float | None,
    ) -> tuple[dict[str, Any], str | None]:
        http_client: httpx.AsyncClient = (
            self._provider.client._client_wrapper.httpx_client.httpx_client  # pyright: ignore[reportPrivateUsage]
        )
        url = f'{self.base_url}/v2/audio/transcriptions'
        try:
            if timeout is not None:
                response = await http_client.post(
                    url, headers=headers, params=params, files=multipart, timeout=timeout, follow_redirects=False
                )
            else:
                response = await http_client.post(
                    url, headers=headers, params=params, files=multipart, follow_redirects=False
                )
        except httpx.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx.TimeoutException)
            ) from e

        if response.status_code >= 300:
            raise _model_errors.transport_status_error(self.model_name, response)

        try:
            payload = response.json()
        except ValueError as e:
            raise ModelAPIError(model_name=self.model_name, message=f'Invalid JSON response: {e}') from e
        if not isinstance(payload, dict):
            raise ModelAPIError(
                model_name=self.model_name, message=f'Expected a JSON object response, got: {payload!r}'
            )
        request_id = response.headers.get('x-request-id') or response.headers.get('x-debug-trace-id')
        return cast(dict[str, Any], payload), request_id

    def _map_response(
        self,
        payload: dict[str, Any],
        settings: CohereTranscriptionSettings,
        *,
        request_id: str | None,
    ) -> TranscriptionResult:
        timestamps = _map_timestamps(payload, settings.get('timestamps'))
        duration = payload.get('duration')
        if isinstance(duration, (int, float)):
            usage = RequestUsage(audio_seconds=float(duration)) if duration > 0 else RequestUsage()
        else:
            usage = RequestUsage(unmeasured_requests=1)

        language = payload.get('language')
        provider_details: dict[str, Any] = {}
        if isinstance(duration, (int, float)):
            provider_details['duration'] = duration
        if isinstance(segments := payload.get('segments'), list) and segments:
            provider_details['segments'] = segments

        return TranscriptionResult(
            str(payload.get('text') or ''),
            language=language if isinstance(language, str) and language and language != 'auto' else None,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=request_id,
            provider_details=provider_details or None,
        )


async def _build_multipart(
    model_name: str,
    audio: TranscriptionInput,
    settings: CohereTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]]:
    assert not isinstance(audio, UploadedFile)
    data, media_type = await download_audio_bytes(audio)
    base_media_type = normalize_media_type(media_type)
    extension = _FILE_EXTENSIONS.get(base_media_type)
    if extension is None:
        raise UserError(
            f'Cohere transcription supports FLAC, MP3, MPEG, MPGA, Ogg, and WAV audio, got media type {media_type!r}'
        )

    # Cohere's multipart parser requires all form fields to appear before the `file` part.
    multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] = [
        ('model', (None, model_name)),
    ]
    _append_fields(multipart, model_name, settings, profile)
    multipart.append(('file', (f'audio.{extension}', data, base_media_type)))
    return multipart


def _resolve_language(model_name: str, settings: CohereTranscriptionSettings) -> str:
    languages = settings.get('languages')
    if languages:
        if len(languages) > 1:
            warn_dropped_languages(model_name, stacklevel=5)
        return languages[0]
    if model_name == 'cohere-transcribe-03-2026':
        raise UserError("Cohere model 'cohere-transcribe-03-2026' requires `languages` (e.g. `['en']`).")
    return 'auto'


def _extract_extra_body(settings: CohereTranscriptionSettings) -> dict[str, Any] | None:
    extra_body = settings.get('extra_body')
    if not isinstance(extra_body, dict):
        return None
    extra_dict = cast(dict[str, Any], extra_body)
    if 'file' in extra_dict:
        raise UserError('Cannot override `file` via `extra_body`; pass audio via the `audio` argument.')
    return extra_dict


def _append_fields(
    multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]],
    model_name: str,
    settings: CohereTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> None:
    multipart.append(('language', (None, _resolve_language(model_name, settings))))
    extra_dict = _extract_extra_body(settings)

    if profile.get('supports_timestamps') and (not extra_dict or 'response_format' not in extra_dict):
        multipart.append(('response_format', (None, 'verbose_json')))
    if (temperature := settings.get('cohere_temperature')) is not None:
        multipart.append(('temperature', (None, str(temperature))))
    if (mode := settings.get('cohere_transcript_mode')) is not None:
        multipart.append(('transcript_mode', (None, mode)))
    if settings.get('timestamps') in (True, 'word') and profile.get('supports_timestamps'):
        multipart.append(('timestamp_granularities[]', (None, 'word')))

    if extra_dict:
        for key, value in extra_dict.items():
            multipart.append((key, (None, json.dumps(value) if isinstance(value, (dict, list)) else str(value))))


def _map_timestamps(
    payload: dict[str, Any], timestamps_setting: bool | Literal['word', 'segment'] | None
) -> list[SpeechTimestamp]:
    if timestamps_setting is False:
        return []
    raw_words: list[dict[str, Any]] = []
    if isinstance(top_words := payload.get('words'), list):
        raw_words.extend(cast(list[dict[str, Any]], top_words))
    elif isinstance(segments := payload.get('segments'), list):
        for seg in cast(list[dict[str, Any]], segments):
            if isinstance(seg_words := seg.get('words'), list):
                raw_words.extend(cast(list[dict[str, Any]], seg_words))

    mapped: list[SpeechTimestamp] = []
    for item in raw_words:
        start = item.get('start')
        end = item.get('end')
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        mapped.append(
            SpeechTimestamp(
                text=str(item.get('word') or item.get('text') or ''),
                start_ms=round(float(start) * 1000),
                duration_ms=max(0, round((float(end) - float(start)) * 1000)),
                granularity='word',
            )
        )
    return mapped
