from __future__ import annotations

import json
import re
import warnings
from base64 import b64decode
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UnsupportedSettingWarning, UserError
from pydantic_ai.messages import BinaryAudio, SpeechTimestamp
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import infer_provider
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.usage import RequestUsage

from ._audio import finalize_audio_metadata, output_format_media_type
from ._helpers import merge_headers, validate_extra_body
from .base import SpeechModel
from .profiles import SpeechModelProfile, SpeechModelProfileSpec
from .result import (
    SpeechAudioChunk,
    SpeechFinishEvent,
    SpeechResult,
    SpeechStreamEvent,
    SpeechTimestampEvent,
    StreamedSpeechResponse,
)
from .settings import SpeechOutputFormat, SpeechSettings

LatestElevenLabsSpeechModelNames = Literal[
    'eleven_v3',
    'eleven_flash_v2_5',
    'eleven_turbo_v2_5',
    'eleven_multilingual_v2',
]
"""Latest ElevenLabs text-to-speech models."""

ElevenLabsSpeechModelName = str | LatestElevenLabsSpeechModelNames
"""Possible ElevenLabs speech model names."""

_SUPPORTED_FORMATS: frozenset[SpeechOutputFormat] = frozenset({'mp3', 'wav', 'pcm', 'opus'})

_DEFAULT_FORMAT_SPECS: dict[SpeechOutputFormat, str] = {
    'mp3': 'mp3_44100_128',
    'pcm': 'pcm_24000',
    'opus': 'opus_48000_64',
    'wav': 'wav_24000',
}

_FORMAT_BY_RATE: dict[SpeechOutputFormat, dict[int, str]] = {
    'mp3': {22050: 'mp3_22050_32', 24000: 'mp3_24000_48', 44100: 'mp3_44100_128'},
    'pcm': {8000: 'pcm_8000', 16000: 'pcm_16000', 22050: 'pcm_22050', 24000: 'pcm_24000', 44100: 'pcm_44100'},
    'opus': {48000: 'opus_48000_64'},
    'wav': {8000: 'wav_8000', 16000: 'wav_16000', 22050: 'wav_22050', 24000: 'wav_24000', 44100: 'wav_44100'},
}

_SPEC_RATE_RE = re.compile(r'^[a-z]+_(\d+)(?:_\d+)?$')


class ElevenLabsSpeechSettings(SpeechSettings, total=False):
    """Settings used for an ElevenLabs text-to-speech request."""

    # ALL FIELDS MUST BE `elevenlabs_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    elevenlabs_output_format: str
    """Exact ElevenLabs `output_format` specifier (e.g. `'mp3_22050_32'`, `'pcm_24000'`, `'ulaw_8000'`).

    Overrides shared `output_format` and `sample_rate` with an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning].
    """

    elevenlabs_stability: float
    """Voice stability (0.0–1.0)."""

    elevenlabs_similarity_boost: float
    """Voice similarity boost (0.0–1.0)."""

    elevenlabs_style: float
    """Style exaggeration (0.0–1.0)."""

    elevenlabs_use_speaker_boost: bool
    """Enable speaker boost."""

    elevenlabs_previous_text: str
    """Preceding text to improve prosody continuity across requests."""

    elevenlabs_next_text: str
    """Following text to improve prosody continuity across requests."""

    elevenlabs_previous_request_ids: Sequence[str]
    """IDs of previous synthesis requests for continuity."""

    elevenlabs_next_request_ids: Sequence[str]
    """IDs of subsequent synthesis requests for continuity."""

    elevenlabs_seed: int
    """Random seed for deterministic synthesis."""

    elevenlabs_apply_text_normalization: Literal['auto', 'on', 'off']
    """Text normalization mode (`'auto'`, `'on'`, or `'off'`)."""


@dataclass(init=False, eq=False)
class ElevenLabsSpeechModel(SpeechModel):
    """ElevenLabs text-to-speech model implementation over `httpx2` (zero extra dependencies)."""

    _model_name: ElevenLabsSpeechModelName = field(repr=False)
    _provider: ElevenLabsProvider = field(repr=False)

    def __init__(
        self,
        model_name: ElevenLabsSpeechModelName,
        *,
        provider: Literal['elevenlabs'] | ElevenLabsProvider = 'elevenlabs',
        settings: SpeechSettings | None = None,
        profile: SpeechModelProfileSpec | None = None,
    ) -> None:
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, ElevenLabsProvider):
            raise UserError('`ElevenLabsSpeechModel` requires an `ElevenLabsProvider` or `provider="elevenlabs"`.')
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> SpeechModelProfile:
        return {
            'supports_streaming': True,
            'supports_timestamps': True,
            'supported_output_formats': _SUPPORTED_FORMATS,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> ElevenLabsSpeechModelName:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    def _prepare_request(
        self, text: str, settings: ElevenLabsSpeechSettings
    ) -> tuple[str, str, str, int | None, dict[str, str], dict[str, object], bool]:
        voice = settings.get('voice')
        if not voice:
            raise UserError('ElevenLabs speech synthesis requires `settings={"voice": "<voice_id>"}`.')

        format_spec, output_format, sample_rate = _resolve_output_format(self.model_name, settings)
        body: dict[str, object] = {'text': text, 'model_id': self.model_name}
        if (language := settings.get('language')) is not None:
            body['language_code'] = language

        voice_settings: dict[str, object] = {}
        if (speed := settings.get('speed')) is not None:
            voice_settings['speed'] = speed
        for key, wire in (
            ('elevenlabs_stability', 'stability'),
            ('elevenlabs_similarity_boost', 'similarity_boost'),
            ('elevenlabs_style', 'style'),
            ('elevenlabs_use_speaker_boost', 'use_speaker_boost'),
        ):
            if (value := settings.get(key)) is not None:
                voice_settings[wire] = value
        if voice_settings:
            body['voice_settings'] = voice_settings

        for key, wire in (
            ('elevenlabs_previous_text', 'previous_text'),
            ('elevenlabs_next_text', 'next_text'),
            ('elevenlabs_seed', 'seed'),
            ('elevenlabs_apply_text_normalization', 'apply_text_normalization'),
        ):
            if (value := settings.get(key)) is not None:
                body[wire] = value
        if (prev_ids := settings.get('elevenlabs_previous_request_ids')) is not None:
            body['previous_request_ids'] = list(prev_ids)
        if (next_ids := settings.get('elevenlabs_next_request_ids')) is not None:
            body['next_request_ids'] = list(next_ids)

        extra_dict = validate_extra_body(
            settings.get('extra_body'),
            forbidden={'text', 'model_id'},
            forbidden_error='Cannot set `text` or `model_id` via `extra_body`; pass them through `generate()` and model construction.',
        )
        if extra_dict is not None:
            body.update(extra_dict)

        headers = merge_headers({'xi-api-key': self._provider.api_key}, settings.get('extra_headers'))
        wants_timestamps = bool(settings.get('timestamps'))
        return voice, format_spec, output_format, sample_rate, headers, body, wants_timestamps

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` using ElevenLabs `/v1/text-to-speech/{voice_id}` (or `/with-timestamps`)."""
        check_allow_model_requests()
        self._provider._refresh_http_client()  # pyright: ignore[reportPrivateUsage]
        text, merged = self.prepare_generate(text, settings)
        voice, format_spec, output_format, sample_rate, headers, body, wants_timestamps = self._prepare_request(
            text, cast(ElevenLabsSpeechSettings, merged)
        )
        suffix = '/with-timestamps' if wants_timestamps else ''
        url = f'{self.base_url}/v1/text-to-speech/{voice}{suffix}'
        timeout = merged.get('timeout')

        try:
            kwargs: dict[str, Any] = {
                'headers': headers,
                'params': (('output_format', format_spec),),
                'json': body,
                'follow_redirects': False,
            }
            if timeout is not None:
                kwargs['timeout'] = timeout
            response = await self._provider.client.post(url, **kwargs)
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e

        if response.status_code >= 300:
            raise _model_errors.transport_status_error(self.model_name, response)

        audio_bytes, timestamps, provider_details = _decode_elevenlabs_response(
            self.model_name, response.content, response.text, response.headers, wants_timestamps=wants_timestamps
        )

        audio_bytes, sample_rate, duration_seconds = finalize_audio_metadata(audio_bytes, output_format, sample_rate)

        media_type = _media_type_for_spec(output_format, format_spec)
        return SpeechResult(
            audio=BinaryAudio(data=audio_bytes, media_type=media_type),
            text=text,
            output_format=output_format,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            timestamps=timestamps,
            model_name=self.model_name,
            provider_name=self.system,
            usage=_usage_from_headers(response.headers, text),
            provider_details=provider_details or None,
            provider_response_id=response.headers.get('request-id'),
            provider_url=self.base_url,
        )

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream synthesized audio from ElevenLabs `/stream` (or `/stream/with-timestamps`)."""
        check_allow_model_requests()
        self._provider._refresh_http_client()  # pyright: ignore[reportPrivateUsage]
        text, merged = self.prepare_generate(text, settings)
        voice, format_spec, output_format, sample_rate, headers, body, wants_timestamps = self._prepare_request(
            text, cast(ElevenLabsSpeechSettings, merged)
        )
        suffix = '/stream/with-timestamps' if wants_timestamps else '/stream'
        url = f'{self.base_url}/v1/text-to-speech/{voice}{suffix}'
        timeout = merged.get('timeout')
        kwargs: dict[str, Any] = {
            'headers': headers,
            'params': (('output_format', format_spec),),
            'json': body,
            'follow_redirects': False,
        }
        if timeout is not None:
            kwargs['timeout'] = timeout

        try:
            async with self._provider.client.stream('POST', url, **kwargs) as response:
                if response.status_code >= 300:
                    await response.aread()
                    raise _model_errors.transport_status_error(self.model_name, response)

                usage = _usage_from_headers(response.headers, text)
                provider_details: dict[str, Any] = {}
                if (history_id := response.headers.get('history-item-id')) is not None:
                    provider_details['history_item_id'] = history_id
                media_type = _media_type_for_spec(output_format, format_spec)

                async def event_stream() -> AsyncIterator[SpeechStreamEvent]:
                    async for event in _iter_elevenlabs_events(
                        self.model_name, response, wants_timestamps=wants_timestamps, usage=usage
                    ):
                        yield event

                yield StreamedSpeechResponse(
                    text=text,
                    media_type=media_type,
                    output_format=output_format,
                    model_name=self.model_name,
                    provider_name=self.system,
                    event_stream=event_stream(),
                    sample_rate=sample_rate,
                    provider_url=self.base_url,
                    provider_response_id=response.headers.get('request-id'),
                    provider_details=provider_details or None,
                    usage=usage,
                )
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e


def _resolve_output_format(model_name: str, settings: ElevenLabsSpeechSettings) -> tuple[str, str, int | None]:
    explicit = settings.get('elevenlabs_output_format')
    shared_format = settings.get('output_format')
    sample_rate = settings.get('sample_rate')
    if explicit is not None:
        if shared_format is not None:
            warnings.warn(
                f'Model {model_name!r}: `output_format` is ignored because `elevenlabs_output_format` takes precedence.',
                UnsupportedSettingWarning,
                stacklevel=4,
            )
        if sample_rate is not None:
            warnings.warn(
                f'Model {model_name!r}: `sample_rate` is ignored because `elevenlabs_output_format` takes precedence.',
                UnsupportedSettingWarning,
                stacklevel=4,
            )
        prefix = explicit.split('_', 1)[0]
        match = _SPEC_RATE_RE.match(explicit)
        parsed_rate = int(match.group(1)) if match else None
        return explicit, prefix, parsed_rate

    fmt: SpeechOutputFormat = shared_format or 'mp3'
    if fmt not in _SUPPORTED_FORMATS:
        raise UserError(
            f'ElevenLabs speech synthesis does not support `output_format={fmt!r}`. '
            f'Expected one of {sorted(_SUPPORTED_FORMATS)!r}, or pass `elevenlabs_output_format`.'
        )
    if sample_rate is None:
        spec = _DEFAULT_FORMAT_SPECS[fmt]
        match = _SPEC_RATE_RE.match(spec)
        return spec, fmt, int(match.group(1)) if match else None
    rates = _FORMAT_BY_RATE[fmt]
    if sample_rate not in rates:
        raise UserError(
            f'ElevenLabs does not support `sample_rate={sample_rate}` for `output_format={fmt!r}`. '
            f'Supported rates: {sorted(rates)!r}.'
        )
    return rates[sample_rate], fmt, sample_rate


def _media_type_for_spec(output_format: str, format_spec: str) -> str:
    if output_format in _SUPPORTED_FORMATS:
        return output_format_media_type(output_format)
    if format_spec.startswith(('ulaw_', 'alaw_')):
        return 'audio/basic'
    return f'audio/{output_format}'


def _usage_from_headers(headers: Mapping[str, str], text: str) -> RequestUsage:
    raw_cost = headers.get('character-cost')
    if raw_cost is not None:
        try:
            return RequestUsage(input_characters=int(raw_cost))
        except ValueError:
            pass
    return RequestUsage(input_characters=len(text))


def _parse_json_object(model_name: str, text: str) -> dict[str, object]:
    try:
        payload = json.loads(text)
    except ValueError as e:
        raise ModelAPIError(model_name=model_name, message=f'Invalid JSON response: {e}') from e
    if not isinstance(payload, dict):
        raise ModelAPIError(model_name=model_name, message=f'Expected a JSON object response, got: {payload!r}')
    return cast(dict[str, object], payload)


class _StreamResponse(Protocol):
    def aiter_lines(self) -> AsyncIterator[str]: ...

    def aiter_bytes(self) -> AsyncIterator[bytes]: ...


def _decode_elevenlabs_response(
    model_name: str,
    content: bytes,
    text: str,
    headers: Mapping[str, str],
    *,
    wants_timestamps: bool,
) -> tuple[bytes, list[SpeechTimestamp], dict[str, Any]]:
    provider_details: dict[str, Any] = {}
    if (history_id := headers.get('history-item-id')) is not None:
        provider_details['history_item_id'] = history_id
    if not wants_timestamps:
        return content, [], provider_details

    payload = _parse_json_object(model_name, text)
    audio_b64 = payload.get('audio_base64')
    if not isinstance(audio_b64, str):
        raise UnexpectedModelBehavior(
            f'Invalid ElevenLabs response from {model_name!r}: missing `audio_base64`.',
            text,
        )
    timestamps: list[SpeechTimestamp] = []
    alignment = payload.get('alignment')
    if isinstance(alignment, dict):
        timestamps = _alignment_to_words(cast(dict[str, object], alignment))
        provider_details['alignment'] = alignment
    if (normalized := payload.get('normalized_alignment')) is not None:
        provider_details['normalized_alignment'] = normalized
    return b64decode(audio_b64), timestamps, provider_details


async def _iter_elevenlabs_timestamp_events(
    model_name: str,
    response: _StreamResponse,
) -> AsyncIterator[SpeechStreamEvent]:
    accumulator = _CharWordAccumulator()
    async for line in response.aiter_lines():
        if not line.strip():
            continue
        payload = _parse_json_object(model_name, line)
        audio_b64 = payload.get('audio_base64')
        if isinstance(audio_b64, str) and audio_b64:
            yield SpeechAudioChunk(b64decode(audio_b64))
        alignment = payload.get('alignment')
        if isinstance(alignment, dict):
            if words := accumulator.feed(cast(dict[str, object], alignment)):
                yield SpeechTimestampEvent(words)
    if tail := accumulator.flush():
        yield SpeechTimestampEvent(tail)


async def _iter_elevenlabs_events(
    model_name: str,
    response: _StreamResponse,
    *,
    wants_timestamps: bool,
    usage: RequestUsage,
) -> AsyncIterator[SpeechStreamEvent]:
    try:
        if wants_timestamps:
            async for event in _iter_elevenlabs_timestamp_events(model_name, response):
                yield event
        else:
            async for data in response.aiter_bytes():
                if data:
                    yield SpeechAudioChunk(data)
        yield SpeechFinishEvent(usage=usage)
    except httpx2.TransportError as e:
        raise _model_errors.connection_error(
            model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
        ) from e


class _CharWordAccumulator:
    """Groups character-level timing across alignment chunks without splitting words at chunk boundaries."""

    def __init__(self) -> None:
        self._pieces: list[str] = []
        self._word_start_ms = 0
        self._word_end_ms = 0

    def feed(self, alignment: Mapping[str, object]) -> list[SpeechTimestamp]:
        chars = alignment.get('characters')
        starts = alignment.get('character_start_times_seconds')
        ends = alignment.get('character_end_times_seconds')
        if not isinstance(chars, list) or not isinstance(starts, list) or not isinstance(ends, list):
            return []

        words: list[SpeechTimestamp] = []
        for char, start_ms, end_ms in _iter_alignment_chars(
            cast(list[object], chars), cast(list[object], starts), cast(list[object], ends)
        ):
            if char.isspace():
                words.extend(self.flush())
                continue
            if not self._pieces:
                self._word_start_ms = start_ms
            self._pieces.append(char)
            self._word_end_ms = end_ms
        return words

    def flush(self) -> list[SpeechTimestamp]:
        if not self._pieces:
            return []
        timestamp = SpeechTimestamp(
            text=''.join(self._pieces),
            start_ms=self._word_start_ms,
            duration_ms=max(0, self._word_end_ms - self._word_start_ms),
        )
        self._pieces.clear()
        return [timestamp]


def _alignment_to_words(alignment: Mapping[str, object]) -> list[SpeechTimestamp]:
    accumulator = _CharWordAccumulator()
    return [*accumulator.feed(alignment), *accumulator.flush()]


def _iter_alignment_chars(chars: list[object], starts: list[object], ends: list[object]) -> list[tuple[str, int, int]]:
    return [
        (char, round(start_s * 1000), round(end_s * 1000))
        for char, start_s, end_s in zip(chars, starts, ends, strict=False)
        if isinstance(char, str) and isinstance(start_s, (int, float)) and isinstance(end_s, (int, float))
    ]
