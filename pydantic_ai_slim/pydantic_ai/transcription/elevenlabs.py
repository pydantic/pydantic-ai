from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, SpeechTimestamp, UploadedFile, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    merge_extra_query,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

LatestElevenLabsTranscriptionModelNames = Literal[
    'scribe_v3',
    'scribe_v2',
    'scribe_v2_medical',
    'scribe_v1',
]
"""Latest ElevenLabs Scribe batch transcription models."""

ElevenLabsTranscriptionModelName = str | LatestElevenLabsTranscriptionModelNames
"""Possible ElevenLabs transcription model names."""

_ELEVENLABS_NON_CONTENT_SETTINGS = frozenset(
    {
        'elevenlabs_tag_audio_events',
        'elevenlabs_num_speakers',
        'elevenlabs_diarization_threshold',
        'elevenlabs_timestamps_granularity',
        'elevenlabs_use_multi_channel',
        'elevenlabs_file_format',
        'elevenlabs_enable_logging',
        'elevenlabs_entity_detection',
        'elevenlabs_temperature',
        'elevenlabs_seed',
    }
)


class ElevenLabsTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for an ElevenLabs Scribe transcription request."""

    # ALL FIELDS MUST BE `elevenlabs_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    elevenlabs_tag_audio_events: bool
    """Whether to tag non-speech audio events such as `(laughter)` or `(applause)`. Defaults to API default (`True`)."""

    elevenlabs_num_speakers: int
    """Maximum number of speakers (1–32) to assist diarization."""

    elevenlabs_diarization_threshold: float
    """Diarization sensitivity threshold (0.1–0.4). Only valid when `diarize=True` and `elevenlabs_num_speakers` is unset."""

    elevenlabs_timestamps_granularity: Literal['none', 'word', 'character']
    """ElevenLabs timestamp granularity (`'none'`, `'word'`, or `'character'`)."""

    elevenlabs_use_multi_channel: bool
    """Transcribe up to 5 discrete audio channels independently."""

    elevenlabs_file_format: Literal['other', 'pcm_s16le_16']
    """Input audio format (`'other'` default, or `'pcm_s16le_16'` for 16 kHz mono 16-bit PCM)."""

    elevenlabs_enable_logging: bool
    """Set to `False` for zero-retention mode on enterprise plans."""

    elevenlabs_entity_detection: str | list[str]
    """Entity detection categories to extract (e.g. `'all'`, `'pii'`, or a list of categories)."""

    elevenlabs_temperature: float
    """Sampling temperature between 0 and 2."""

    elevenlabs_seed: int
    """Random seed for deterministic sampling."""


@dataclass(init=False, eq=False)
class ElevenLabsTranscriptionModel(TranscriptionModel):
    """ElevenLabs Scribe batch transcription model implementation.

    Uses [`ElevenLabsProvider`][pydantic_ai.providers.elevenlabs.ElevenLabsProvider] directly over
    `httpx2` (no extra SDK dependency), supporting `cloud_storage_url` passthrough, speaker diarization,
    `keyterms`, audio-event tagging, and multi-channel responses.
    """

    _model_name: ElevenLabsTranscriptionModelName = field(repr=False)
    _provider: ElevenLabsProvider = field(repr=False)

    def __init__(
        self,
        model_name: ElevenLabsTranscriptionModelName,
        *,
        provider: Literal['elevenlabs'] | Provider[Any] = 'elevenlabs',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize an ElevenLabs Scribe transcription model.

        Args:
            model_name: Scribe model ID (e.g. `'scribe_v3'`, `'scribe_v2'`).
            provider: `'elevenlabs'` (default) or an [`ElevenLabsProvider`][pydantic_ai.providers.elevenlabs.ElevenLabsProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, ElevenLabsProvider):
            raise UserError(
                '`ElevenLabsTranscriptionModel` requires an `ElevenLabsProvider` or `provider="elevenlabs"`.'
            )
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        is_v3 = self._model_name.startswith('scribe_v3')
        is_v2_plus = not self._model_name.startswith('scribe_v1')
        return {
            'supports_multiple_languages': is_v3,
            'supports_url_passthrough': True,
            'supports_uploaded_files': False,
            'supports_diarization': True,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'word'}),
            'supports_keyterms': is_v2_plus,
            'supports_prompt': False,
            'non_content_settings': _ELEVENLABS_NON_CONTENT_SETTINGS,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> ElevenLabsTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using ElevenLabs' `/v1/speech-to-text` endpoint."""
        check_allow_model_requests()
        settings = cast(ElevenLabsTranscriptionSettings, self.prepare_transcribe(audio, settings))
        if isinstance(audio, UploadedFile):
            raise UserError('ElevenLabs transcription does not support `UploadedFile` inputs')

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        form_fields = _build_form_fields(self.model_name, settings, profile)
        multipart = await _build_multipart(audio, form_fields, profile)

        headers: dict[str, str] = {'xi-api-key': self._provider.api_key}
        if extra_headers := settings.get('extra_headers'):
            headers.update(extra_headers)

        params = _build_query_params(settings)
        timeout = settings.get('timeout')
        url = f'{self.base_url}/v1/speech-to-text'
        try:
            if timeout is not None:
                response = await self._provider.client.post(
                    url,
                    headers=headers,
                    params=params,
                    files=multipart,
                    timeout=timeout,
                    follow_redirects=False,
                )
            else:
                response = await self._provider.client.post(
                    url, headers=headers, params=params, files=multipart, follow_redirects=False
                )
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e

        if response.status_code >= 400:
            raise _model_errors.transport_status_error(self.model_name, response)

        try:
            payload = response.json()
        except ValueError as e:
            raise ModelAPIError(model_name=self.model_name, message=f'Invalid JSON response: {e}') from e
        if not isinstance(payload, dict):
            raise ModelAPIError(
                model_name=self.model_name, message=f'Expected a JSON object response, got: {payload!r}'
            )

        return self._map_response(cast(dict[str, Any], payload), request_id=response.headers.get('request-id'))

    def _map_response(self, payload: dict[str, Any], *, request_id: str | None) -> TranscriptionResult:
        text, raw_words, language_code, language_probability, transcripts = _extract_channel_payload(payload)
        timestamps, audio_events = _map_words(raw_words)
        provider_details = _collect_provider_details(
            payload, language_code, language_probability, transcripts, audio_events
        )
        usage = _map_usage(payload.get('audio_duration'))
        response_id = payload.get('transcription_id') or request_id
        return TranscriptionResult(
            text,
            language=language_code if isinstance(language_code, str) and language_code else None,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=response_id if isinstance(response_id, str) else None,
            provider_details=provider_details or None,
        )


async def _build_multipart(
    audio: AudioUrl | VideoUrl | BinaryContent,
    form_fields: dict[str, str | list[str]],
    profile: TranscriptionModelProfile,
) -> list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]]:
    multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] = []
    if isinstance(audio, (AudioUrl, VideoUrl)) and not audio.force_download and profile.get('supports_url_passthrough'):
        form_fields['cloud_storage_url'] = audio.url
    else:
        data, media_type = await download_audio_bytes(audio)
        multipart.append(('file', ('audio', data, normalize_media_type(media_type))))
    for key, value in form_fields.items():
        if isinstance(value, list):
            multipart.extend((key, (None, item)) for item in value)
        else:
            multipart.append((key, (None, value)))
    return multipart


def _build_query_params(settings: ElevenLabsTranscriptionSettings) -> tuple[tuple[str, str], ...] | None:
    query_params: list[tuple[str, str]] = []
    if isinstance((enable_logging := settings.get('elevenlabs_enable_logging')), bool):
        query_params.append(('enable_logging', 'true' if enable_logging else 'false'))
    extra_query = settings.get('extra_query')
    if query_params and extra_query and 'enable_logging' in extra_query:
        raise UserError('Cannot set both `elevenlabs_enable_logging` and `extra_query["enable_logging"]`.')
    query_params = merge_extra_query(query_params, extra_query)
    return tuple(query_params) if query_params else None


def _extract_channel_payload(
    payload: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], Any, Any, list[dict[str, Any]] | None]:
    transcripts = payload.get('transcripts')
    if isinstance(transcripts, list) and 'text' not in payload:
        chunks = cast(list[dict[str, Any]], transcripts)
        text = '\n'.join(str(chunk.get('text', '')) for chunk in chunks)
        raw_words = [w for chunk in chunks for w in cast(list[dict[str, Any]], chunk.get('words') or [])]
        language_code = chunks[0].get('language_code') if chunks else None
        language_probability = chunks[0].get('language_probability') if chunks else None
        return text, raw_words, language_code, language_probability, chunks
    return (
        str(payload.get('text', '')),
        cast(list[dict[str, Any]], payload.get('words') or []),
        payload.get('language_code'),
        payload.get('language_probability'),
        cast(list[dict[str, Any]], transcripts) if isinstance(transcripts, list) else None,
    )


def _map_usage(duration: Any) -> RequestUsage:
    if isinstance(duration, (int, float)):
        return RequestUsage(audio_seconds=float(duration)) if duration > 0 else RequestUsage()
    return RequestUsage(unmeasured_requests=1)


def _build_form_fields(
    model_name: str,
    settings: ElevenLabsTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> dict[str, str | list[str]]:
    fields: dict[str, str | list[str]] = {'model_id': model_name}
    _append_language_fields(fields, model_name, settings.get('languages'), profile)

    if (granularity := _resolve_granularity(settings)) is not None:
        fields['timestamps_granularity'] = granularity
    if (diarize := settings.get('diarize')) is not None:
        fields['diarize'] = 'true' if diarize else 'false'
    if (keyterms := settings.get('keyterms')) and profile.get('supports_keyterms'):
        fields['keyterms'] = list(keyterms)

    _append_optional_fields(fields, settings)
    return fields


def _append_language_fields(
    fields: dict[str, str | list[str]],
    model_name: str,
    languages: list[str] | None,
    profile: TranscriptionModelProfile,
) -> None:
    if not languages:
        return
    fields['language_code'] = languages[0]
    if len(languages) <= 1:
        return
    if profile.get('supports_multiple_languages'):
        fields['secondary_language_codes'] = list(languages[1:])
    else:
        warn_dropped_languages(model_name, stacklevel=4)


def _resolve_granularity(settings: ElevenLabsTranscriptionSettings) -> str | None:
    if (explicit := settings.get('elevenlabs_timestamps_granularity')) is not None:
        return explicit
    timestamps = settings.get('timestamps')
    if timestamps is False:
        return 'none'
    if timestamps in (True, 'word'):
        return 'word'
    return None


def _append_optional_fields(fields: dict[str, str | list[str]], settings: ElevenLabsTranscriptionSettings) -> None:
    bool_map = (
        ('elevenlabs_tag_audio_events', 'tag_audio_events'),
        ('elevenlabs_use_multi_channel', 'use_multi_channel'),
    )
    fields.update(
        {wire: 'true' if val else 'false' for key, wire in bool_map if isinstance((val := settings.get(key)), bool)}
    )

    scalar_map = (
        ('elevenlabs_num_speakers', 'num_speakers'),
        ('elevenlabs_diarization_threshold', 'diarization_threshold'),
        ('elevenlabs_file_format', 'file_format'),
        ('elevenlabs_temperature', 'temperature'),
        ('elevenlabs_seed', 'seed'),
    )
    fields.update({wire: str(val) for key, wire in scalar_map if (val := settings.get(key)) is not None})

    if (entities := settings.get('elevenlabs_entity_detection')) is not None:
        fields['entity_detection'] = list(entities) if isinstance(entities, list) else entities

    if isinstance(extra_body := settings.get('extra_body'), dict):
        fields.update(
            {
                key: json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                for key, value in cast(dict[str, Any], extra_body).items()
            }
        )


def _map_words(raw_words: list[dict[str, Any]]) -> tuple[list[SpeechTimestamp], list[dict[str, Any]]]:
    timestamps: list[SpeechTimestamp] = []
    audio_events: list[dict[str, Any]] = []
    for item in raw_words:
        item_type = item.get('type')
        if item_type == 'spacing':
            continue
        if item_type == 'audio_event':
            audio_events.append(item)
            continue
        start = item.get('start')
        end = item.get('end')
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        speaker_id = item.get('speaker_id')
        timestamps.append(
            SpeechTimestamp(
                text=str(item.get('text', '')),
                start_ms=round(float(start) * 1000),
                duration_ms=max(0, round((float(end) - float(start)) * 1000)),
                granularity='word',
                speaker_id=speaker_id if isinstance(speaker_id, str) else None,
            )
        )
    return timestamps, audio_events


def _collect_provider_details(
    payload: dict[str, Any],
    language_code: Any,
    language_probability: Any,
    transcripts: Any,
    audio_events: list[dict[str, Any]],
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if language_code is not None:
        details['language_code'] = language_code
    if language_probability is not None:
        details['language_probability'] = language_probability
    for key in ('entities', 'additional_formats', 'speaker_names'):
        if key in payload and payload[key] is not None:
            details[key] = payload[key]
    if isinstance(transcripts, list):
        details['transcripts'] = transcripts
    if audio_events:
        details['audio_events'] = audio_events
    return details
