from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AudioUrl, SpeechTimestamp, SpeechTimestampGranularity, UploadedFile, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.models._decode_errors import check_json_response, map_decode_errors
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from groq import NOT_GIVEN, AsyncGroq, NotGiven
    from groq.types.audio import Transcription as GroqTranscription, Translation as GroqTranslation

    from pydantic_ai.models.groq import _map_api_errors  # pyright: ignore[reportPrivateUsage]
except ImportError as _import_error:
    raise ImportError(
        'Please install `groq` to use the Groq transcription model, '
        'you can use the `groq` optional group — `pip install "pydantic-ai-slim[groq]"`'
    ) from _import_error

LatestGroqTranscriptionModelNames = Literal[
    'whisper-large-v3-turbo',
    'whisper-large-v3',
]
"""Latest Groq batch transcription models."""

GroqTranscriptionModelName = str | LatestGroqTranscriptionModelNames
"""Possible Groq transcription model names."""

_FILE_EXTENSIONS: dict[str, str] = {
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


class GroqTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Groq Whisper transcription request."""

    # ALL FIELDS MUST BE `groq_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    groq_prompt: str
    """Text to guide the model's style or spelling (up to 224 tokens)."""

    groq_temperature: float
    """Sampling temperature between 0 and 1."""

    groq_response_format: Literal['json', 'verbose_json']
    """Response format to request. Defaults to `'verbose_json'` (zero extra latency for segments on Groq,
    and required so Groq returns `duration` for billing and `language`).
    """

    groq_task: Literal['transcribe', 'translate']
    """`'transcribe'` (default) keeps the source language; `'translate'` translates audio to English
    via `/openai/v1/audio/translations` (supported by `whisper-large-v3`, not `whisper-large-v3-turbo`).
    """


@dataclass(init=False, eq=False)
class GroqTranscriptionModel(TranscriptionModel):
    """Groq Whisper transcription model implementation.

    Supports Groq's native `url` server-side fetch (up to 100 MB when `AudioUrl.force_download=False`),
    defaults to `verbose_json` so `usage.audio_seconds` and `cost()` work out of the box, and maps
    `x_groq.id` to `provider_response_id`.
    """

    _model_name: GroqTranscriptionModelName = field(repr=False)
    _provider: Provider[AsyncGroq] = field(repr=False)

    def __init__(
        self,
        model_name: GroqTranscriptionModelName,
        *,
        provider: Literal['groq', 'gateway/groq'] | Provider[AsyncGroq] = 'groq',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize a Groq transcription model.

        Args:
            model_name: The Groq Whisper model name (e.g. `'whisper-large-v3-turbo'` or `'whisper-large-v3'`).
            provider: `'groq'` (default), `'gateway/groq'`, or a [`GroqProvider`][pydantic_ai.providers.groq.GroqProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        return {
            'supports_multiple_languages': False,
            'supports_url_passthrough': True,
            'supports_uploaded_files': False,
            'supports_diarization': False,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
            'supports_keyterms': False,
            'supports_prompt': True,
        }

    @property
    def _client(self) -> AsyncGroq:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> GroqTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe (or translate) audio using Groq's Whisper API."""
        check_allow_model_requests()
        settings = cast(GroqTranscriptionSettings, self.prepare_transcribe(audio, settings))
        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)

        task = settings.get('groq_task', 'transcribe')
        if task == 'translate' and self.model_name == 'whisper-large-v3-turbo':
            raise UserError(
                "Groq model 'whisper-large-v3-turbo' does not support `groq_task='translate'`; use 'whisper-large-v3'."
            )

        file, url = await _prepare_groq_audio(audio, profile)
        timestamps_setting = settings.get('timestamps')
        response_format = _resolve_response_format(settings, timestamps_setting)
        prompt = settings.get('groq_prompt')
        timeout = settings.get('timeout')

        with _map_api_errors(self.model_name), map_decode_errors(self.model_name):
            response: GroqTranscription | GroqTranslation
            if task == 'translate':
                response = await self._client.audio.translations.create(
                    model=self.model_name,
                    file=file,
                    url=url,
                    prompt=prompt if prompt is not None else NOT_GIVEN,
                    response_format=response_format,
                    temperature=settings.get('groq_temperature', NOT_GIVEN),
                    timeout=timeout if timeout is not None else NOT_GIVEN,
                    extra_headers=settings.get('extra_headers'),
                    extra_body=settings.get('extra_body'),
                )
            else:
                language = _resolve_language(self.model_name, settings.get('languages'))
                granularities: list[Literal['word', 'segment']] | NotGiven = (
                    [timestamps_setting]
                    if response_format == 'verbose_json' and isinstance(timestamps_setting, str)
                    else NOT_GIVEN
                )
                response = await self._client.audio.transcriptions.create(
                    model=self.model_name,
                    file=file,
                    url=url,
                    language=language,
                    prompt=prompt if prompt is not None else NOT_GIVEN,
                    response_format=response_format,
                    temperature=settings.get('groq_temperature', NOT_GIVEN),
                    timestamp_granularities=granularities,
                    timeout=timeout if timeout is not None else NOT_GIVEN,
                    extra_headers=settings.get('extra_headers'),
                    extra_body=settings.get('extra_body'),
                )

        return self._map_response(check_json_response(self.model_name, response), timestamps_setting)

    def _map_response(
        self,
        response: GroqTranscription | GroqTranslation,
        timestamps_setting: bool | SpeechTimestampGranularity | None,
    ) -> TranscriptionResult:
        extra: dict[str, Any] = dict(response.model_extra or {})
        duration = extra.get('duration')
        language = extra.get('language')
        x_groq = extra.get('x_groq')
        provider_response_id: Any = cast(dict[str, Any], x_groq).get('id') if isinstance(x_groq, dict) else None

        timestamps, extra_timestamps = _map_timestamps(extra, timestamps_setting)
        provider_details: dict[str, Any] = {}
        if language is not None:
            provider_details['language'] = language
        if duration is not None:
            provider_details['duration'] = duration
        provider_details.update(extra_timestamps)

        if isinstance(duration, (int, float)):
            usage = RequestUsage(audio_seconds=float(duration)) if duration > 0 else RequestUsage()
        else:
            usage = RequestUsage(unmeasured_requests=1)

        return TranscriptionResult(
            response.text,
            language=language if isinstance(language, str) and language else None,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=provider_response_id if isinstance(provider_response_id, str) else None,
            provider_details=provider_details or None,
        )


async def _prepare_groq_audio(
    audio: TranscriptionInput,
    profile: TranscriptionModelProfile,
) -> tuple[tuple[str, bytes, str] | NotGiven, str | NotGiven]:
    if isinstance(audio, UploadedFile):
        raise UserError('Groq transcription does not support `UploadedFile` inputs')
    if isinstance(audio, (AudioUrl, VideoUrl)) and not audio.force_download and profile.get('supports_url_passthrough'):
        return NOT_GIVEN, audio.url
    data, media_type = await download_audio_bytes(audio)
    base_media_type = normalize_media_type(media_type)
    extension = _FILE_EXTENSIONS.get(base_media_type)
    if extension is None:
        raise UserError(
            'Groq transcription supports FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV, and WebM audio, '
            f'got media type {media_type!r}'
        )
    return (f'audio.{extension}', data, base_media_type), NOT_GIVEN


def _resolve_response_format(
    settings: GroqTranscriptionSettings,
    timestamps_setting: bool | Literal['word', 'segment'] | None,
) -> Literal['json', 'verbose_json']:
    explicit = settings.get('groq_response_format')
    if explicit is not None:
        return explicit
    return 'json' if timestamps_setting is False else 'verbose_json'


def _resolve_language(model_name: str, languages: list[str] | None) -> str | NotGiven:
    if not languages:
        return NOT_GIVEN
    if len(languages) > 1:
        warn_dropped_languages(model_name, stacklevel=3)
    return languages[0]


def _map_groq_words(words: list[dict[str, Any]]) -> list[SpeechTimestamp]:
    return [
        SpeechTimestamp(
            text=str(word['word']),
            start_ms=round(float(word['start']) * 1000),
            duration_ms=max(0, round((float(word['end']) - float(word['start'])) * 1000)),
            granularity='word',
        )
        for word in words
    ]


def _map_groq_segments(segments: list[dict[str, Any]]) -> list[SpeechTimestamp]:
    return [
        SpeechTimestamp(
            text=str(segment['text']),
            start_ms=round(float(segment['start']) * 1000),
            duration_ms=max(0, round((float(segment['end']) - float(segment['start'])) * 1000)),
            granularity='segment',
        )
        for segment in segments
    ]


def _groq_extra_details(
    *,
    segments: list[dict[str, Any]] | None = None,
    words: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if segments:
        extra['segments'] = segments
    if words:
        extra['words'] = words
    return extra


def _map_timestamps(
    extra: dict[str, Any],
    timestamps_setting: bool | SpeechTimestampGranularity | None,
) -> tuple[list[SpeechTimestamp], dict[str, Any]]:
    raw_words = extra.get('words')
    raw_segments = extra.get('segments')
    words = cast(list[dict[str, Any]], raw_words) if isinstance(raw_words, list) else None
    segments = cast(list[dict[str, Any]], raw_segments) if isinstance(raw_segments, list) else None
    if timestamps_setting is False:
        return [], _groq_extra_details(segments=segments, words=words)
    if words and (timestamps_setting == 'word' or not segments):
        return _map_groq_words(words), _groq_extra_details(segments=segments)
    if segments:
        return _map_groq_segments(segments), _groq_extra_details(words=words)
    return [], {}
