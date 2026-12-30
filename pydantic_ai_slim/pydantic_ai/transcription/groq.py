from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Required, cast

from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UnexpectedModelBehavior, UnsupportedSettingWarning
from pydantic_ai.messages import AudioUrl, SpeechTimestampGranularity, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.models._decode_errors import check_json_response, map_decode_errors
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    AUDIO_FILE_EXTENSIONS,
    TimedTextItem,
    download_audio_bytes,
    is_hosted_endpoint,
    map_verbose_timestamps,
    resolve_audio_extension,
    resolve_single_language,
    warn_unsupported_common_settings,
)
from ._languages import normalize_language
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from groq import NOT_GIVEN, AsyncGroq, NotGiven
    from groq.types.audio import Transcription as GroqTranscription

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

_GROQ_CLOUD_HOSTS = frozenset({'api.groq.com'})

GroqTranscriptionModelName = str | LatestGroqTranscriptionModelNames
"""Possible Groq transcription model names."""


class _GroqWord(TypedDict):
    word: Required[str]
    start: Required[float]
    end: Required[float]


@with_config(ConfigDict(extra='allow'))
class _GroqSegment(TypedDict):
    text: Required[str]
    start: Required[float]
    end: Required[float]


class _XGroqMeta(TypedDict, total=False):
    id: str | None


class _GroqTranscriptionExtras(TypedDict, total=False):
    duration: float | None
    language: str | None
    words: list[_GroqWord] | None
    segments: list[_GroqSegment] | None
    x_groq: _XGroqMeta | None


_GROQ_EXTRAS_ADAPTER = TypeAdapter(_GroqTranscriptionExtras)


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
        # Verified against `groq.types.audio.transcription_create_params.TranscriptionCreateParams`
        # (single `language` str, `url` field for remote audio, `word` and `segment`
        # `timestamp_granularities` with `verbose_json`, no diarization or keyterms)
        # and https://console.groq.com/docs/speech-to-text.
        # Default URL passthrough only on Groq's canonical HTTPS host so custom/self-hosted
        # endpoints use local SSRF-checked downloads unless opted in via `profile={'supports_url_passthrough': True}`.
        return {
            'supports_multiple_languages': False,
            'supports_url_passthrough': is_hosted_endpoint(self.base_url, _GROQ_CLOUD_HOSTS),
            'supports_diarization': False,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
            'supports_keyterms': False,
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
        """Transcribe audio using Groq's Whisper API."""
        check_allow_model_requests()
        settings = cast(GroqTranscriptionSettings, self.prepare_transcribe(audio, settings))
        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)

        file, url = await _prepare_groq_audio(audio, profile)
        timestamps_setting = settings.get('timestamps')
        response_format = _resolve_response_format(self.model_name, settings, profile, timestamps_setting)
        language = resolve_single_language(self.model_name, settings.get('languages'), stacklevel=4)
        prompt = settings.get('groq_prompt')
        timeout = settings.get('timeout')
        granularities: list[Literal['word', 'segment']] | NotGiven = (
            [timestamps_setting]
            if response_format == 'verbose_json' and isinstance(timestamps_setting, str)
            else NOT_GIVEN
        )

        with _map_api_errors(self.model_name), map_decode_errors(self.model_name):
            response = await self._client.audio.transcriptions.create(
                model=self.model_name,
                file=file,
                url=url,
                language=language if language is not None else NOT_GIVEN,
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
        response: GroqTranscription,
        timestamps_setting: bool | SpeechTimestampGranularity | None,
    ) -> TranscriptionResult:
        try:
            extra = _GROQ_EXTRAS_ADAPTER.validate_python(response.model_extra or {})
        except ValidationError as e:
            raise UnexpectedModelBehavior(f'Invalid response from {self.model_name}: {e}') from e

        duration = extra.get('duration')
        language = extra.get('language')
        x_groq = extra.get('x_groq')
        provider_response_id = x_groq.get('id') if x_groq is not None else None

        raw_words = extra.get('words')
        raw_segments = extra.get('segments')
        words = [TimedTextItem(w['word'], w['start'], w['end'], dict(w)) for w in raw_words] if raw_words else None
        segments = (
            [TimedTextItem(s['text'], s['start'], s['end'], dict(s)) for s in raw_segments] if raw_segments else None
        )
        timestamps, extra_timestamps = map_verbose_timestamps(
            words=words, segments=segments, timestamps_setting=timestamps_setting
        )

        provider_details: dict[str, Any] = {}
        if language is not None:
            provider_details['language'] = language
        if duration is not None:
            provider_details['duration'] = duration
        provider_details.update(extra_timestamps)

        if duration is not None:
            usage = RequestUsage(audio_seconds=duration) if duration > 0 else RequestUsage()
        else:
            usage = RequestUsage(unmeasured_requests=1)

        return TranscriptionResult(
            response.text,
            language=normalize_language(language),
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=provider_response_id,
            provider_details=provider_details or None,
        )


async def _prepare_groq_audio(
    audio: TranscriptionInput,
    profile: TranscriptionModelProfile,
) -> tuple[tuple[str, bytes, str] | NotGiven, str | NotGiven]:
    if isinstance(audio, (AudioUrl, VideoUrl)) and not audio.force_download and profile.get('supports_url_passthrough'):
        return NOT_GIVEN, audio.url
    data, media_type = await download_audio_bytes(audio)
    # Verified against `groq.types.audio.transcription_create_params.TranscriptionCreateParams` (`file` formats).
    extension, base_media_type = resolve_audio_extension(
        media_type,
        AUDIO_FILE_EXTENSIONS,
        error_message='Groq transcription supports FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV, and WebM audio',
    )
    return (f'audio.{extension}', data, base_media_type), NOT_GIVEN


def _resolve_response_format(
    model_name: str,
    settings: GroqTranscriptionSettings,
    profile: TranscriptionModelProfile,
    timestamps_setting: bool | Literal['word', 'segment'] | None,
) -> Literal['json', 'verbose_json']:
    explicit = settings.get('groq_response_format')
    if explicit is not None:
        if explicit == 'json' and timestamps_setting and profile.get('supported_timestamp_granularities'):
            warnings.warn(
                f"Model {model_name!r}: `timestamps` is ignored when `groq_response_format='json'`.",
                UnsupportedSettingWarning,
                stacklevel=3,
            )
        return explicit
    return 'verbose_json'
