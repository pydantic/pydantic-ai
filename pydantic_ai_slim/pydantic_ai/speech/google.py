from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, cast

import httpx2

from pydantic_ai._adapter_helpers import validate_extra_body, warn_unsupported_setting
from pydantic_ai._audio_utils import pcm_from_wav
from pydantic_ai._model_errors import connection_error, google_status_error, google_transport_status_error
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import BinaryAudio
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.models._decode_errors import map_decode_errors
from pydantic_ai.models._google_common import caller_api_version
from pydantic_ai.models._transport_errors import transport_error_message
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._audio import (
    output_format_media_type,
    parse_pcm_sample_rate,
    pcm_duration_seconds,
    pcm_to_wav,
    placeholder_wav_header,
    repair_wav_header,
    wav_metadata,
)
from .base import SpeechModel
from .profiles import SpeechModelProfile, SpeechModelProfileSpec
from .result import SpeechAudioChunk, SpeechFinishEvent, SpeechResult, SpeechStreamEvent, StreamedSpeechResponse
from .settings import SpeechOutputFormat, SpeechSettings

try:
    from google.auth.exceptions import (
        RefreshError as GoogleAuthRefreshError,
        TransportError as GoogleAuthTransportError,
    )
    from google.genai import Client, errors
    from google.genai.types import (
        GenerateContentConfigDict,
        GenerateContentResponse,
        HttpOptionsDict,
        MultiSpeakerVoiceConfigDict,
        PrebuiltVoiceConfigDict,
        SpeakerVoiceConfigDict,
        SpeechConfigDict,
        VoiceConfigDict,
    )

    from pydantic_ai.models.google import (
        _map_google_credential_error,  # pyright: ignore[reportPrivateUsage]
        _metadata_as_usage,  # pyright: ignore[reportPrivateUsage]
        _move_caller_user_agent,  # pyright: ignore[reportPrivateUsage]
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install `google-genai` to use the Google speech model, '
        'you can use the `google` optional group — `pip install "pydantic-ai-slim[google]"`'
    ) from _import_error

LatestGoogleSpeechModelNames = Literal[
    'gemini-3.8-flash-tts',
    'gemini-3.8-flash-lite-tts',
    'gemini-3.1-flash-tts-preview',
    'gemini-2.5-flash-preview-tts',
    'gemini-2.5-pro-preview-tts',
]
"""Live-verified Gemini text-to-speech models."""

GoogleSpeechModelName = str | LatestGoogleSpeechModelNames
"""Possible Google speech model names."""

# Source: Gemini speech-generation docs (`audio/L16;codec=pcm;rate=24000`, 24 kHz mono 16-bit PCM only;
# `wav` is produced locally by wrapping/repairing the PCM stream via `pcm_to_wav`/`placeholder_wav_header`).
_SUPPORTED_FORMATS: frozenset[SpeechOutputFormat] = frozenset({'pcm', 'wav'})
_GOOGLE_SAMPLE_RATE = 24000


class GoogleSpeechModelProfile(SpeechModelProfile, total=False):
    """Profile fields specific to [`GoogleSpeechModel`][pydantic_ai.speech.google.GoogleSpeechModel]."""

    google_default_stream_output_format: SpeechOutputFormat
    """Default output format used by `generate_stream()` when `output_format` is omitted."""


class GoogleSpeechSettings(SpeechSettings, total=False):
    """Settings used for a Google Gemini text-to-speech request."""

    # ALL FIELDS MUST BE `google_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    google_instructions: str
    """Style or delivery instructions prepended to the text prompt."""

    google_multi_speaker_voices: Mapping[str, str]
    """Map of speaker alias to prebuilt Gemini voice name for multi-speaker synthesis.

    Raises [`UserError`][pydantic_ai.exceptions.UserError] if combined with `voice`.
    """


@dataclass(init=False, eq=False)
class GoogleSpeechModel(SpeechModel):
    """Google Gemini text-to-speech model implementation (`generate_content` / `generate_content_stream`)."""

    _model_name: GoogleSpeechModelName = field(repr=False)
    _provider: Provider[Client] = field(repr=False)

    def __init__(
        self,
        model_name: GoogleSpeechModelName,
        *,
        provider: Literal['google'] | Provider[Client] = 'google',
        settings: SpeechSettings | None = None,
        profile: GoogleSpeechModelProfile | SpeechModelProfileSpec | None = None,
    ) -> None:
        self._model_name = model_name
        self._provider = infer_provider(provider) if isinstance(provider, str) else provider
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> GoogleSpeechModelProfile:
        # Recorded cassettes (`test_google_gemini_38_flash_tts_stream`) show `gemini-3.8-*` streaming
        # `audio/l16; rate=24000` PCM chunks; default to `'wav'` to match its non-streaming WAV output.
        default_stream_format: SpeechOutputFormat = 'wav' if self._model_name.startswith('gemini-3.8') else 'pcm'
        return {
            'supports_streaming': True,
            'supports_timestamps': False,
            'supported_output_formats': _SUPPORTED_FORMATS,
            'google_default_stream_output_format': default_stream_format,
        }

    @property
    def profile(self) -> GoogleSpeechModelProfile:
        """The resolved capability profile for this Google speech model."""
        return cast(GoogleSpeechModelProfile, super().profile)

    @property
    def _client(self) -> Client:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> GoogleSpeechModelName:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    def _prepare_request(
        self, text: str, settings: GoogleSpeechSettings
    ) -> tuple[str, GenerateContentConfigDict, SpeechOutputFormat | None]:
        requested_format = settings.get('output_format')
        supported_formats = self.profile.get('supported_output_formats') or frozenset()
        if requested_format is not None and requested_format not in supported_formats:
            raise UserError(
                f'Google Gemini TTS does not support `output_format={requested_format!r}`. '
                f'Expected one of {sorted(supported_formats)!r}.'
            )

        sample_rate = settings.get('sample_rate')
        if sample_rate is not None and sample_rate != _GOOGLE_SAMPLE_RATE:
            raise UserError(
                f'Google Gemini TTS uses a fixed {_GOOGLE_SAMPLE_RATE} Hz sample rate; got `sample_rate={sample_rate}`.'
            )

        # `google.genai.types.SpeechConfig` only exposes `voice_config`, `language_code`,
        # `multi_speaker_voice_config`, and `text_normalization` (no speaking-rate/speed field).
        if settings.get('speed') is not None:
            warn_unsupported_setting(self.model_name, 'speed', stacklevel=4)
        # `google.genai.types.SpeechConfig.language_code` exists in the SDK, but is not yet live-verified on Gemini TTS.
        if settings.get('language') is not None:
            warn_unsupported_setting(self.model_name, 'language', stacklevel=4)
        if settings.get('timestamps') and not self.profile.get('supports_timestamps'):
            warn_unsupported_setting(self.model_name, 'timestamps', stacklevel=4)

        speech_config = _build_speech_config(self.model_name, settings)
        http_options = _build_google_http_options(self.model_name, self._client, settings)
        config = GenerateContentConfigDict(
            response_modalities=['AUDIO'],
            speech_config=speech_config,
            http_options=http_options or None,
        )
        # Gemini speech-generation docs guide style/tone through the prompt text itself rather than a
        # separate system-instruction parameter.
        instructions = settings.get('google_instructions')
        contents = f'{instructions}\n\n{text}' if instructions else text
        return contents, config, requested_format

    def _map_error(self, error: Exception) -> Exception:
        if isinstance(error, errors.APIError):
            if (status_code := error.code) >= 400:
                return google_status_error(
                    self.model_name,
                    status_code=status_code,
                    status=error.status if isinstance(error.status, str) else None,
                    message=error.message,
                    body=cast(object, error.details),  # pyright: ignore[reportUnknownMemberType]
                    headers=dict(error.response.headers) if error.response is not None else None,  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                )
            return ModelAPIError(model_name=self.model_name, message=str(error))
        if isinstance(error, httpx2.HTTPStatusError):
            return google_transport_status_error(self.model_name, error.response)
        if isinstance(error, httpx2.TransportError):
            return connection_error(
                self.model_name,
                transport_error_message(error),
                error,
                timeout=isinstance(error, httpx2.TimeoutException),
            )
        if isinstance(error, (GoogleAuthTransportError, GoogleAuthRefreshError)):
            return _map_google_credential_error(self.model_name, error)
        return error  # pragma: lax no cover

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` using Gemini `generate_content` with `response_modalities=['AUDIO']`."""
        check_allow_model_requests()
        text, merged = self.prepare_generate(text, settings)
        contents, config, requested_format = self._prepare_request(text, cast(GoogleSpeechSettings, merged))

        try:
            with map_decode_errors(self.model_name, errors.UnknownApiResponseError):
                response = await self._client.aio.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
        except (
            errors.APIError,
            httpx2.HTTPStatusError,
            httpx2.TransportError,
            GoogleAuthTransportError,
            GoogleAuthRefreshError,
        ) as e:
            raise self._map_error(e) from e

        audio_bytes, raw_mime = _extract_audio_bytes(self.model_name, response)
        converted, output_format, sample_rate, duration = _normalize_google_audio(
            audio_bytes, raw_mime, requested_format
        )
        return SpeechResult(
            audio=BinaryAudio(data=converted, media_type=output_format_media_type(output_format)),
            text=text,
            output_format=output_format,
            sample_rate=sample_rate,
            duration_seconds=duration,
            model_name=response.model_version or self.model_name,
            provider_name=self.system,
            usage=_metadata_as_usage(response, self.system, self.base_url),
            provider_response_id=response.response_id,
            provider_url=self.base_url,
        )

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream synthesized audio using Gemini `generate_content_stream`."""
        check_allow_model_requests()
        text, merged = self.prepare_generate(text, settings)
        contents, config, requested_format = self._prepare_request(text, cast(GoogleSpeechSettings, merged))
        default_format: SpeechOutputFormat = self.profile.get('google_default_stream_output_format') or 'pcm'
        stream_format: SpeechOutputFormat = requested_format or default_format
        try:
            with map_decode_errors(self.model_name, errors.UnknownApiResponseError):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
        except (
            errors.APIError,
            httpx2.HTTPStatusError,
            httpx2.TransportError,
            GoogleAuthTransportError,
            GoogleAuthRefreshError,
        ) as e:
            raise self._map_error(e) from e

        streamed_response = StreamedSpeechResponse(
            text=text,
            media_type=output_format_media_type(stream_format),
            output_format=stream_format,
            model_name=self.model_name,
            provider_name=self.system,
            event_stream=self._iter_stream_events(stream, stream_format),
            sample_rate=_GOOGLE_SAMPLE_RATE,
            provider_url=self.base_url,
        )
        try:
            yield streamed_response
        finally:
            if isinstance(stream, AsyncGenerator):
                await cast(AsyncGenerator[GenerateContentResponse, None], stream).aclose()

    async def _iter_stream_events(
        self,
        stream: AsyncIterator[GenerateContentResponse],
        requested_format: SpeechOutputFormat | None,
    ) -> AsyncIterator[SpeechStreamEvent]:
        last_response: GenerateContentResponse | None = None
        emitted_wav_header = False
        emitted_audio = False
        try:
            async for chunk in stream:
                last_response = chunk
                for data, raw_mime in _iter_response_audio(chunk):
                    data, emitted_wav_header = _convert_stream_chunk(
                        data, raw_mime, requested_format=requested_format, emitted_wav_header=emitted_wav_header
                    )
                    emitted_audio = True
                    yield SpeechAudioChunk(data)
        except (
            errors.APIError,
            httpx2.HTTPStatusError,
            httpx2.TransportError,
            GoogleAuthTransportError,
            GoogleAuthRefreshError,
        ) as e:
            raise self._map_error(e) from e

        if not emitted_audio:
            raise UnexpectedModelBehavior(f'Google Gemini TTS model {self.model_name!r} returned no audio data.')

        if last_response is not None:
            yield SpeechFinishEvent(
                usage=_metadata_as_usage(last_response, self.system, self.base_url),
                model_name=last_response.model_version or self.model_name,
                provider_response_id=last_response.response_id,
            )
        else:  # pragma: no cover
            yield SpeechFinishEvent(usage=RequestUsage(unmeasured_requests=1))


def _build_google_http_options(
    model_name: str,
    client: Client,
    settings: GoogleSpeechSettings,
) -> HttpOptionsDict:
    http_options: HttpOptionsDict = {}
    if (api_version := caller_api_version(client)) is not None:
        http_options['api_version'] = api_version
    if extra_headers := settings.get('extra_headers'):
        headers = dict(extra_headers)
        client_headers = client._api_client._http_options.headers or {}  # pyright: ignore[reportPrivateUsage]
        _move_caller_user_agent(headers, client_headers)
        http_options['headers'] = headers
    if (extra_body := settings.get('extra_body')) is not None:
        http_options['extra_body'] = validate_extra_body(extra_body)
    if (timeout := settings.get('timeout')) is not None:
        # `google-genai` treats `timeout=0` as no timeout; match `models/google.py`.
        http_options['timeout'] = int(timeout * 1000) or 1
    return http_options


def _build_speech_config(model_name: str, settings: GoogleSpeechSettings) -> SpeechConfigDict | None:
    multi = settings.get('google_multi_speaker_voices')
    voice = settings.get('voice')
    if multi:
        if voice is not None:
            raise UserError(
                f'Model {model_name!r}: cannot set both `voice` and `google_multi_speaker_voices`; '
                'omit `voice` for multi-speaker synthesis.'
            )
        speaker_configs: list[SpeakerVoiceConfigDict] = [
            SpeakerVoiceConfigDict(
                speaker=speaker,
                voice_config=VoiceConfigDict(prebuilt_voice_config=PrebuiltVoiceConfigDict(voice_name=voice_name)),
            )
            for speaker, voice_name in multi.items()
        ]
        return SpeechConfigDict(
            multi_speaker_voice_config=MultiSpeakerVoiceConfigDict(speaker_voice_configs=speaker_configs)
        )
    if voice is not None:
        return SpeechConfigDict(
            voice_config=VoiceConfigDict(prebuilt_voice_config=PrebuiltVoiceConfigDict(voice_name=voice))
        )
    return None


def _iter_response_audio(response: GenerateContentResponse) -> list[tuple[bytes, str]]:
    items: list[tuple[bytes, str]] = []
    for candidate in response.candidates or []:
        if candidate.content is None:
            continue
        for part in candidate.content.parts or []:
            if part.inline_data is not None and part.inline_data.data:
                items.append((part.inline_data.data, part.inline_data.mime_type or ''))
    return items


def _extract_audio_bytes(model_name: str, response: GenerateContentResponse) -> tuple[bytes, str]:
    items = _iter_response_audio(response)
    if not items:
        raise UnexpectedModelBehavior(f'Google Gemini TTS model {model_name!r} returned no audio data.')
    mime_type = next((mime for _, mime in items if mime), '')
    return b''.join(data for data, _ in items), mime_type


def _is_wav_chunk(data: bytes, raw_mime: str) -> bool:
    return raw_mime.lower().startswith('audio/wav') or (
        len(data) >= 12 and data[:4] == b'RIFF' and data[8:12] == b'WAVE'
    )


def _unwrap_google_wav_to_pcm(data: bytes, *, fallback_rate: int) -> tuple[bytes, int]:
    repaired = repair_wav_header(data)
    wav_rate, _ = wav_metadata(repaired)
    sample_rate = wav_rate or fallback_rate
    try:
        pcm = pcm_from_wav(
            repaired,
            sample_rate=sample_rate,
            error_prefix='Cannot unwrap Google Gemini WAV audio to PCM',
        )
    except UserError as e:
        raise UnexpectedModelBehavior(
            'Google Gemini TTS returned invalid WAV audio that could not be unwrapped to PCM.'
        ) from e
    return pcm, sample_rate


def _convert_stream_chunk(
    data: bytes,
    raw_mime: str,
    *,
    requested_format: SpeechOutputFormat | None,
    emitted_wav_header: bool,
) -> tuple[bytes, bool]:
    is_wav = _is_wav_chunk(data, raw_mime)
    sample_rate = parse_pcm_sample_rate(raw_mime) or _GOOGLE_SAMPLE_RATE
    if is_wav and (requested_format in {'pcm', 'wav'} or emitted_wav_header):
        data, sample_rate = _unwrap_google_wav_to_pcm(data, fallback_rate=sample_rate)
        is_wav = False
    if requested_format == 'wav' and not emitted_wav_header:
        # Prefix raw PCM stream with a placeholder WAV header; `StreamedSpeechResult.get_result()` patches final length.
        return placeholder_wav_header(sample_rate) + data, True
    return data, emitted_wav_header or is_wav


def _normalize_google_audio(
    data: bytes,
    raw_mime: str,
    requested_format: SpeechOutputFormat | None,
) -> tuple[bytes, SpeechOutputFormat, int, float | None]:
    is_wav = _is_wav_chunk(data, raw_mime)
    sample_rate = parse_pcm_sample_rate(raw_mime) or _GOOGLE_SAMPLE_RATE
    if is_wav:
        repaired = repair_wav_header(data)
        wav_rate, wav_duration = wav_metadata(repaired)
        sample_rate = wav_rate or sample_rate
        if requested_format == 'pcm':
            pcm, sample_rate = _unwrap_google_wav_to_pcm(repaired, fallback_rate=sample_rate)
            return pcm, 'pcm', sample_rate, pcm_duration_seconds(len(pcm), sample_rate)
        return repaired, 'wav', sample_rate, wav_duration

    if requested_format == 'wav':
        wrapped = pcm_to_wav(data, sample_rate)
        return wrapped, 'wav', sample_rate, pcm_duration_seconds(len(data), sample_rate)
    return data, 'pcm', sample_rate, pcm_duration_seconds(len(data), sample_rate)
