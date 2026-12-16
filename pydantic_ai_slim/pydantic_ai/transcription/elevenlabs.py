from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Required, cast

from pydantic import ConfigDict, JsonValue, TypeAdapter, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import AudioUrl, SpeechTimestamp, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    build_timestamp,
    download_audio_bytes,
    is_hosted_endpoint,
    merge_extra_query,
    merge_headers,
    normalize_media_type,
    post_json,
    resolve_single_language,
    serialize_form_value,
    validate_extra_body,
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

_ELEVENLABS_CLOUD_HOSTS = frozenset(
    {
        'api.elevenlabs.io',
        'api.eu.residency.elevenlabs.io',
        'api.in.residency.elevenlabs.io',
        'api.sg.residency.elevenlabs.io',
    }
)


@with_config(ConfigDict(extra='allow'))
class _ElevenLabsWord(TypedDict, total=False):
    text: Required[str]
    start: float | None
    end: float | None
    type: str | None
    speaker_id: str | None


@with_config(ConfigDict(extra='allow'))
class _ElevenLabsChannelTranscript(TypedDict, total=False):
    text: Required[str]
    language_code: str | None
    language_probability: float | None
    words: list[_ElevenLabsWord] | None


class _ElevenLabsResponse(TypedDict, total=False):
    text: str | None
    language_code: str | None
    language_probability: float | None
    transcription_id: str | None
    audio_duration_secs: float | None
    words: list[_ElevenLabsWord] | None
    transcripts: list[_ElevenLabsChannelTranscript] | None
    entities: JsonValue | None
    additional_formats: JsonValue | None
    speaker_names: JsonValue | None


_ELEVENLABS_RESPONSE_ADAPTER = TypeAdapter(_ElevenLabsResponse)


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
    """Transcribe up to 5 discrete audio channels independently; word timestamps are merged chronologically across channels."""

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
        # Scribe v3 adds `secondary_language_codes` for multi-language hints:
        # https://elevenlabs.io/docs/overview/capabilities/speech-to-text
        is_v3 = self._model_name.startswith('scribe_v3')
        # `keyterms` prompting is supported on Scribe v2 and later, not Scribe v1;
        # batch `/v1/speech-to-text` supports `cloud_storage_url`, `diarize`, and
        # `timestamps_granularity` (`none`, `word`, `character` — no `segment`):
        # https://elevenlabs.io/docs/api-reference/speech-to-text/convert
        # Default URL passthrough only on ElevenLabs' canonical HTTPS cloud hosts
        # (including https://elevenlabs.io/docs/product-guides/administration/data-residency)
        # so custom proxy `base_url`s use local SSRF-checked downloads unless opted in via
        # `profile={'supports_url_passthrough': True}`.
        is_v2_plus = not self._model_name.startswith('scribe_v1')
        return {
            'supports_multiple_languages': is_v3,
            'supports_url_passthrough': is_hosted_endpoint(self.base_url, _ELEVENLABS_CLOUD_HOSTS),
            'supports_uploaded_files': False,
            'supports_diarization': True,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'word'}),
            'supports_keyterms': is_v2_plus,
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

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        form_fields = _build_form_fields(self.model_name, settings, profile)
        multipart = await _build_multipart(audio, form_fields, profile)

        headers = merge_headers({'xi-api-key': self._provider.api_key}, settings.get('extra_headers'))
        params = _build_query_params(settings)
        url = f'{self.base_url}/v1/speech-to-text'
        payload, response_headers = await post_json(
            self._provider.client,
            url,
            model_name=self.model_name,
            response_adapter=_ELEVENLABS_RESPONSE_ADAPTER,
            headers=headers,
            params=params,
            files=multipart,
            timeout=settings.get('timeout'),
        )
        return self._map_response(payload, request_id=response_headers.get('request-id'))

    def _map_response(self, payload: _ElevenLabsResponse, *, request_id: str | None) -> TranscriptionResult:
        if 'text' not in payload and not payload.get('transcripts'):
            raise UnexpectedModelBehavior(f'Invalid response from {self.model_name}: missing `text` and `transcripts`')
        text, raw_words, language_code, language_probability, transcripts = _extract_channel_payload(payload)
        timestamps, audio_events = _map_words(raw_words)
        if transcripts is not None and 'text' not in payload:
            timestamps.sort(key=lambda ts: ts.start_ms)
        provider_details = _collect_provider_details(
            payload, language_code, language_probability, transcripts, audio_events
        )
        usage = _map_usage(payload.get('audio_duration_secs'))
        response_id = payload.get('transcription_id') or request_id
        return TranscriptionResult(
            text,
            language=language_code or None,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=response_id,
            provider_details=provider_details or None,
        )


async def _build_multipart(
    audio: TranscriptionInput,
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
    payload: _ElevenLabsResponse,
) -> tuple[str, list[_ElevenLabsWord], str | None, float | None, list[_ElevenLabsChannelTranscript] | None]:
    transcripts = payload.get('transcripts')
    if transcripts is not None and 'text' not in payload:
        text = '\n'.join(chunk['text'] for chunk in transcripts)
        raw_words = [w for chunk in transcripts for w in (chunk.get('words') or [])]
        language_code = transcripts[0].get('language_code') if transcripts else None
        language_probability = transcripts[0].get('language_probability') if transcripts else None
        return text, raw_words, language_code, language_probability, transcripts
    return (
        payload.get('text') or '',
        payload.get('words') or [],
        payload.get('language_code'),
        payload.get('language_probability'),
        transcripts,
    )


def _map_usage(duration: float | None) -> RequestUsage:
    if duration is not None:
        return RequestUsage(audio_seconds=duration) if duration > 0 else RequestUsage()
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
    if languages and profile.get('supports_multiple_languages'):
        fields['language_code'] = languages[0]
        if len(languages) > 1:
            fields['secondary_language_codes'] = list(languages[1:])
        return
    if (selected := resolve_single_language(model_name, languages, stacklevel=5)) is not None:
        fields['language_code'] = selected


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

    _append_extra_body(fields, settings)


def _append_extra_body(fields: dict[str, str | list[str]], settings: ElevenLabsTranscriptionSettings) -> None:
    extra_dict = validate_extra_body(
        settings.get('extra_body'),
        forbidden={'model_id', 'file', 'cloud_storage_url'},
    )
    if extra_dict is not None:
        fields.update({key: serialize_form_value(value) for key, value in extra_dict.items()})


def _map_words(raw_words: list[_ElevenLabsWord]) -> tuple[list[SpeechTimestamp], list[_ElevenLabsWord]]:
    timestamps: list[SpeechTimestamp] = []
    audio_events: list[_ElevenLabsWord] = []
    for item in raw_words:
        item_type = item.get('type')
        if item_type == 'spacing':
            continue
        if item_type == 'audio_event':
            audio_events.append(item)
            continue
        start = item.get('start')
        end = item.get('end')
        if start is None or end is None:
            continue
        timestamps.append(
            build_timestamp(
                item['text'],
                start,
                end,
                granularity='word',
                speaker_id=item.get('speaker_id'),
            )
        )
    return timestamps, audio_events


def _collect_provider_details(
    payload: _ElevenLabsResponse,
    language_code: str | None,
    language_probability: float | None,
    transcripts: list[_ElevenLabsChannelTranscript] | None,
    audio_events: list[_ElevenLabsWord],
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if language_code is not None:
        details['language_code'] = language_code
    if language_probability is not None:
        details['language_probability'] = language_probability
    if (entities := payload.get('entities')) is not None:
        details['entities'] = entities
    if (additional_formats := payload.get('additional_formats')) is not None:
        details['additional_formats'] = additional_formats
    if (speaker_names := payload.get('speaker_names')) is not None:
        details['speaker_names'] = speaker_names
    if transcripts is not None:
        details['transcripts'] = transcripts
    if audio_events:
        details['audio_events'] = audio_events
    return details
