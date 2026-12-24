from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Required, cast

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import SpeechTimestamp
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import infer_provider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    AUDIO_FILE_EXTENSIONS,
    build_timestamp,
    download_audio_bytes,
    merge_extra_query,
    merge_headers,
    post_json,
    resolve_audio_extension,
    resolve_single_language,
    serialize_form_value,
    validate_extra_body,
    warn_unsupported_common_settings,
)
from ._languages import normalize_language
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

if TYPE_CHECKING:
    import httpx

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

# Cohere `/v2/audio/transcriptions` accepts flac, mp3, mpeg, mpga, ogg, and wav:
# https://docs.cohere.com/reference/create-transcription
_COHERE_SUPPORTED_EXTENSIONS = frozenset({'flac', 'mp3', 'mpeg', 'mpga', 'ogg', 'wav'})
_FILE_EXTENSIONS: dict[str, str] = {
    media_type: ext for media_type, ext in AUDIO_FILE_EXTENSIONS.items() if ext in _COHERE_SUPPORTED_EXTENSIONS
}


class _CohereWord(TypedDict, total=False):
    word: str | None
    text: str | None
    start: float | None
    end: float | None


@with_config(ConfigDict(extra='allow'))
class _CohereSegment(TypedDict, total=False):
    text: str | None
    words: list[_CohereWord] | None


class _CohereResponse(TypedDict, total=False):
    text: Required[str]
    language: str | None
    duration: float | None
    words: list[_CohereWord] | None
    segments: list[_CohereSegment] | None


_COHERE_RESPONSE_ADAPTER = TypeAdapter(_CohereResponse)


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
        provider: Literal['cohere'] | CohereProvider = 'cohere',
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
        # `cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano` support `verbose_json` word
        # timestamps, whereas `cohere-transcribe-03-2026` returns text only; neither supports multi-language
        # hints, URL passthrough, diarization, or keyterms:
        # https://docs.cohere.com/reference/create-transcription
        supports_timestamps = self._model_name != 'cohere-transcribe-03-2026'
        return {
            'supports_multiple_languages': False,
            'supports_url_passthrough': False,
            'supports_diarization': False,
            'supported_timestamp_granularities': frozenset({'word'}) if supports_timestamps else frozenset(),
            'supports_keyterms': False,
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
    ) -> tuple[_CohereResponse, str | None]:
        http_client: httpx.AsyncClient = (
            self._provider.client._client_wrapper.httpx_client.httpx_client  # pyright: ignore[reportPrivateUsage]
        )
        url = f'{self.base_url}/v2/audio/transcriptions'
        payload, response_headers = await post_json(
            http_client,
            url,
            model_name=self.model_name,
            response_adapter=_COHERE_RESPONSE_ADAPTER,
            headers=headers,
            params=params,
            files=multipart,
            timeout=timeout,
        )
        request_id = response_headers.get('x-request-id') or response_headers.get('x-debug-trace-id')
        return payload, request_id

    def _map_response(
        self,
        payload: _CohereResponse,
        settings: CohereTranscriptionSettings,
        *,
        request_id: str | None,
    ) -> TranscriptionResult:
        timestamps = _map_timestamps(payload, settings.get('timestamps'))
        duration = payload.get('duration')
        if duration is not None:
            usage = RequestUsage(audio_seconds=duration) if duration > 0 else RequestUsage()
        else:
            usage = RequestUsage(unmeasured_requests=1)

        language = payload.get('language')
        provider_details: dict[str, Any] = {}
        if duration is not None:
            provider_details['duration'] = duration
        if language is not None:
            provider_details['language'] = language
        if segments := payload.get('segments'):
            provider_details['segments'] = segments

        return TranscriptionResult(
            payload['text'],
            language=normalize_language(language),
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
    data, media_type = await download_audio_bytes(audio)
    extension, base_media_type = resolve_audio_extension(
        media_type,
        _FILE_EXTENSIONS,
        error_message='Cohere transcription supports FLAC, MP3, MPEG, MPGA, Ogg, and WAV audio',
    )

    # Observed against `POST https://api.cohere.com/v2/audio/transcriptions`
    # (https://docs.cohere.com/reference/create-transcription): Cohere's streaming multipart parser
    # rejects form fields placed after `file`.
    multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] = [
        ('model', (None, model_name)),
    ]
    _append_fields(multipart, model_name, settings, profile)
    multipart.append(('file', (f'audio.{extension}', data, base_media_type)))
    return multipart


def _resolve_language(model_name: str, settings: CohereTranscriptionSettings) -> str:
    if (selected := resolve_single_language(model_name, settings.get('languages'), stacklevel=6)) is not None:
        return selected
    # `cohere-transcribe-2.0` models accept `language='auto'`, whereas `cohere-transcribe-03-2026`
    # requires an explicit ISO-639-1 language: https://docs.cohere.com/docs/audio-transcription-quickstart
    if model_name == 'cohere-transcribe-03-2026':
        raise UserError("Cohere model 'cohere-transcribe-03-2026' requires `languages` (e.g. `['en']`).")
    return 'auto'


def _append_fields(
    multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]],
    model_name: str,
    settings: CohereTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> None:
    multipart.append(('language', (None, _resolve_language(model_name, settings))))
    extra_dict = validate_extra_body(
        settings.get('extra_body'),
        forbidden={'file'},
        forbidden_error='Cannot override `file` via `extra_body`; pass audio via the `audio` argument.',
    )

    supports_timestamps = bool(profile.get('supported_timestamp_granularities'))
    if supports_timestamps and (not extra_dict or 'response_format' not in extra_dict):
        multipart.append(('response_format', (None, 'verbose_json')))
    if (temperature := settings.get('cohere_temperature')) is not None:
        multipart.append(('temperature', (None, str(temperature))))
    if (mode := settings.get('cohere_transcript_mode')) is not None:
        multipart.append(('transcript_mode', (None, mode)))
    if settings.get('timestamps') in (True, 'word') and supports_timestamps:
        multipart.append(('timestamp_granularities[]', (None, 'word')))

    if extra_dict:
        for key, value in extra_dict.items():
            multipart.append((key, (None, serialize_form_value(value))))


def _map_timestamps(
    payload: _CohereResponse, timestamps_setting: bool | Literal['word', 'segment'] | None
) -> list[SpeechTimestamp]:
    if timestamps_setting is False:
        return []
    raw_words: list[_CohereWord] = []
    if (top_words := payload.get('words')) is not None:
        raw_words.extend(top_words)
    elif (segments := payload.get('segments')) is not None:
        for seg in segments:
            if seg_words := seg.get('words'):
                raw_words.extend(seg_words)

    mapped: list[SpeechTimestamp] = []
    for item in raw_words:
        start = item.get('start')
        end = item.get('end')
        if start is None or end is None:
            continue
        mapped.append(
            build_timestamp(
                item.get('word') or item.get('text') or '',
                start,
                end,
                granularity='word',
            )
        )
    return mapped
