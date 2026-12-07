from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import AudioUrl, SpeechTimestamp, UploadedFile, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
    warn_unsupported_setting,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from mistralai.client import Mistral
    from mistralai.client.errors import MistralError
    from mistralai.client.models import File as MistralFile, TranscriptionResponse

    from pydantic_ai.models.mistral import _map_status_error  # pyright: ignore[reportPrivateUsage]
except ImportError as _import_error:
    raise ImportError(
        'Please install `mistralai` to use the Mistral transcription model, '
        'you can use the `mistral` optional group — `pip install "pydantic-ai-slim[mistral]"`'
    ) from _import_error

LatestMistralTranscriptionModelNames = Literal[
    'voxtral-mini-transcribe-3-0',
    'voxtral-small-transcribe-3-0',
    'voxtral-mini-2602',
    'voxtral-mini-latest',
]
"""Latest Mistral Voxtral batch transcription models."""

MistralTranscriptionModelName = str | LatestMistralTranscriptionModelNames
"""Possible Mistral transcription model names."""

_MISTRAL_NON_CONTENT_SETTINGS = frozenset({'mistral_temperature'})

_FILE_EXTENSIONS: dict[str, str] = {
    'audio/flac': 'flac',
    'audio/x-flac': 'flac',
    'audio/mpeg': 'mp3',
    'audio/mp3': 'mp3',
    'audio/mp4': 'm4a',
    'audio/m4a': 'm4a',
    'audio/x-m4a': 'm4a',
    'audio/ogg': 'ogg',
    'audio/wav': 'wav',
    'audio/x-wav': 'wav',
    'audio/wave': 'wav',
    'audio/webm': 'webm',
    'video/webm': 'webm',
    'video/mp4': 'mp4',
}


class MistralTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Mistral Voxtral transcription request."""

    # ALL FIELDS MUST BE `mistral_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    mistral_temperature: float
    """Sampling temperature for the transcription."""


@dataclass(init=False, eq=False)
class MistralTranscriptionModel(TranscriptionModel):
    """Mistral Voxtral transcription model implementation.

    Supports Mistral's `/v1/audio/transcriptions` endpoint with direct URL passthrough (`file_url`),
    uploaded file IDs (`UploadedFile` with `provider_name='mistral'`), segment timestamps, speaker
    diarization, and `keyterms` (`context_bias`).
    """

    _model_name: MistralTranscriptionModelName = field(repr=False)
    _provider: Provider[Mistral] = field(repr=False)

    def __init__(
        self,
        model_name: MistralTranscriptionModelName,
        *,
        provider: Literal['mistral'] | Provider[Mistral] = 'mistral',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize a Mistral transcription model.

        Args:
            model_name: The name of the Mistral Voxtral model to use (e.g. `'voxtral-mini-transcribe-3-0'`).
            provider: `'mistral'` (default) or a [`MistralProvider`][pydantic_ai.providers.mistral.MistralProvider].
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
            'supports_uploaded_files': True,
            'supports_diarization': True,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'segment'}),
            'supports_keyterms': True,
            'supports_prompt': False,
            'non_content_settings': _MISTRAL_NON_CONTENT_SETTINGS,
        }

    @property
    def _client(self) -> Mistral:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> MistralTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using Mistral's Voxtral audio transcriptions endpoint."""
        check_allow_model_requests()
        settings = cast(MistralTranscriptionSettings, self.prepare_transcribe(audio, settings))
        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        if settings.get('extra_body') is not None:
            warn_unsupported_setting(self.model_name, 'extra_body')

        file, file_url, file_id = await _prepare_mistral_audio(audio, profile)
        language = _resolve_language(self.model_name, settings.get('languages'))
        diarize = bool(settings.get('diarize', False))
        timestamps = settings.get('timestamps')
        granularities: list[Literal['segment', 'word']] | None = (
            ['segment'] if diarize or timestamps in (True, 'segment') else None
        )
        keyterms = settings.get('keyterms')
        timeout = settings.get('timeout')

        try:
            response = await self._client.audio.transcriptions.complete_async(
                model=self.model_name,
                file=file,
                file_url=file_url,
                file_id=file_id,
                language=language,
                temperature=settings.get('mistral_temperature'),
                diarize=diarize,
                context_bias=list(keyterms) if keyterms else None,
                timestamp_granularities=granularities,
                timeout_ms=int(timeout * 1000) if timeout is not None else None,
                http_headers=settings.get('extra_headers'),
            )
        except MistralError as e:
            if e.status_code >= 400:
                raise _map_status_error(e, self.model_name) from e
            raise ModelAPIError(model_name=self.model_name, message=e.message) from e  # pragma: lax no cover
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e

        return self._map_response(response)

    def _map_response(self, response: TranscriptionResponse) -> TranscriptionResult:
        timestamps = [
            SpeechTimestamp(
                text=segment.text,
                start_ms=round((segment.start or 0.0) * 1000),
                duration_ms=max(0, round(((segment.end or 0.0) - (segment.start or 0.0)) * 1000)),
                granularity='segment',
                speaker_id=segment.speaker_id if isinstance(segment.speaker_id, str) else None,
            )
            for segment in (response.segments or ())
        ]
        provider_details: dict[str, Any] = {}
        if isinstance(response.usage.service_tier, str):
            provider_details['service_tier'] = response.usage.service_tier

        return TranscriptionResult(
            response.text,
            language=response.language,
            timestamps=timestamps,
            usage=_map_usage(response),
            model_name=response.model or self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_details=provider_details or None,
        )


async def _prepare_mistral_audio(
    audio: TranscriptionInput,
    profile: TranscriptionModelProfile,
) -> tuple[MistralFile | None, str | None, str | None]:
    if isinstance(audio, UploadedFile):
        if audio.provider_name != 'mistral':
            raise UserError(
                f"Mistral transcription requires `UploadedFile(provider_name='mistral')`, got {audio.provider_name!r}"
            )
        return None, None, audio.file_id
    if isinstance(audio, (AudioUrl, VideoUrl)) and not audio.force_download and profile.get('supports_url_passthrough'):
        return None, audio.url, None
    data, media_type = await download_audio_bytes(audio)
    base_media_type = normalize_media_type(media_type)
    extension = _FILE_EXTENSIONS.get(base_media_type, 'bin')
    return MistralFile(file_name=f'audio.{extension}', content=data, content_type=base_media_type), None, None


def _resolve_language(model_name: str, languages: list[str] | None) -> str | None:
    if not languages:
        return None
    if len(languages) > 1:
        warn_dropped_languages(model_name, stacklevel=3)
    return languages[0]


def _map_usage(response: TranscriptionResponse) -> RequestUsage:
    # Mistral Voxtral returns both `prompt_audio_seconds` and token counts; prefer `audio_seconds`
    # when present so audio-hour models price accurately without double-billing hybrid entries.
    usage = response.usage
    audio_seconds = usage.prompt_audio_seconds
    if isinstance(audio_seconds, (int, float)) and audio_seconds > 0:
        return RequestUsage(audio_seconds=float(audio_seconds))
    if usage.prompt_tokens or usage.completion_tokens:
        return RequestUsage(
            input_tokens=usage.prompt_tokens or 0,
            output_tokens=usage.completion_tokens or 0,
        )
    return RequestUsage(unmeasured_requests=1)
