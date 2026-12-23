from __future__ import annotations

from base64 import b64decode
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, cast

from pydantic_ai._adapter_helpers import merge_headers, validate_extra_body, warn_unsupported_setting
from pydantic_ai._utils import require_provider
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import BinaryAudio, SpeechTimestamp
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import infer_provider
from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.usage import RequestUsage

from ._audio import finalize_audio_metadata, output_format_media_type
from ._http import SpeechHttpStreamResponse, iter_speech_events, parse_json_object, post_speech, stream_speech
from .base import SpeechModel
from .profiles import SpeechModelProfile, SpeechModelProfileSpec
from .result import (
    SpeechAudioChunk,
    SpeechResult,
    SpeechStreamEvent,
    SpeechTimestampEvent,
    StreamedSpeechResponse,
)
from .settings import SpeechOutputFormat, SpeechSettings

LatestFishAudioSpeechModelNames = Literal[
    's3-pro',
    's3-pro-free',
    'drama-3',
    's2-pro',
    's1',
]
"""Live-verified Fish Audio text-to-speech models."""

FishAudioSpeechModelName = str | LatestFishAudioSpeechModelNames
"""Possible Fish Audio speech model names."""

# Source: Fish Audio `POST /v1/tts` API reference (`docs.fish.audio`): `format` enum is
# `mp3`, `wav`, `pcm`, `opus` (live probe on 2026-12-22 confirmed `flac` returns HTTP 400).
_SUPPORTED_FORMATS: frozenset[SpeechOutputFormat] = frozenset({'mp3', 'wav', 'pcm', 'opus'})
# Source: Fish Audio `POST /v1/tts` API reference (`docs.fish.audio`): default `sample_rate` is
# 44100 Hz for `mp3`/`wav`/`pcm` (vs 48000 Hz for `opus`). Only applied when `output_format in {'wav', 'pcm'}`.
_DEFAULT_SAMPLE_RATE = 44100


class FishAudioSpeechSettings(SpeechSettings, total=False):
    """Settings used for a Fish Audio text-to-speech request."""

    # ALL FIELDS MUST BE `fishaudio_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    fishaudio_volume: float
    """Output volume adjustment in dB (`prosody.volume`)."""

    fishaudio_temperature: float
    """Sampling temperature controlling expressiveness."""

    fishaudio_top_p: float
    """Top-p nucleus sampling threshold."""

    fishaudio_latency: Literal['normal', 'balanced', 'low']
    """Latency/quality trade-off mode."""

    fishaudio_chunk_length: int
    """Target text chunk length (100–300 recommended)."""

    fishaudio_normalize: bool
    """Whether to apply text normalization (numbers, dates, symbols)."""

    fishaudio_mp3_bitrate: Literal[64, 128, 192]
    """MP3 bitrate in kbps when `output_format='mp3'`."""

    fishaudio_opus_bitrate: Literal[-1000, 24, 32, 48, 64]
    """Opus bitrate in kbps when `output_format='opus'` (`-1000` for auto)."""

    fishaudio_pronunciation_dictionary: Mapping[str, str]
    """Map of terms to replacement pronunciations."""


@dataclass(init=False, eq=False)
class FishAudioSpeechModel(SpeechModel):
    """Fish Audio text-to-speech model implementation over `httpx2` (zero extra dependencies)."""

    _model_name: FishAudioSpeechModelName = field(repr=False)
    _provider: FishAudioProvider = field(repr=False)

    def __init__(
        self,
        model_name: FishAudioSpeechModelName,
        *,
        provider: Literal['fishaudio'] | FishAudioProvider = 'fishaudio',
        settings: SpeechSettings | None = None,
        profile: SpeechModelProfileSpec | None = None,
    ) -> None:
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        self._provider = require_provider(resolved, FishAudioProvider, 'FishAudioSpeechModel', 'fishaudio')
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
    def model_name(self) -> FishAudioSpeechModelName:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    def _prepare_request(
        self, text: str, settings: FishAudioSpeechSettings
    ) -> tuple[SpeechOutputFormat, int | None, dict[str, str], dict[str, object], bool]:
        output_format: SpeechOutputFormat = settings.get('output_format') or 'mp3'
        supported_formats = self.profile.get('supported_output_formats') or frozenset()
        if output_format not in supported_formats:
            raise UserError(
                f'Fish Audio speech synthesis does not support `output_format={output_format!r}`. '
                f'Expected one of {sorted(supported_formats)!r}.'
            )

        sample_rate = settings.get('sample_rate')
        headers = _build_fish_headers(self.model_name, self._provider.api_key, settings.get('extra_headers'))
        body = _build_fish_body(text, output_format, sample_rate, settings)
        wants_timestamps = bool(settings.get('timestamps'))
        if wants_timestamps and not self.profile.get('supports_timestamps'):
            warn_unsupported_setting(self.model_name, 'timestamps', stacklevel=4)
            wants_timestamps = False
        raw_rate = body.get('sample_rate')
        body_rate = raw_rate if isinstance(raw_rate, int) and not isinstance(raw_rate, bool) and raw_rate > 0 else None
        effective_rate = body_rate or (_DEFAULT_SAMPLE_RATE if output_format in {'wav', 'pcm'} else None)
        return output_format, effective_rate, headers, body, wants_timestamps

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` using Fish Audio `POST /v1/tts` (or `POST /v1/tts/with-timestamp`)."""
        check_allow_model_requests()
        self._provider._refresh_http_client()  # pyright: ignore[reportPrivateUsage]
        text, merged = self.prepare_generate(text, settings)
        output_format, sample_rate, headers, body, wants_timestamps = self._prepare_request(
            text, cast(FishAudioSpeechSettings, merged)
        )
        path = '/v1/tts/with-timestamp' if wants_timestamps else '/v1/tts'
        response = await post_speech(
            self._provider.client,
            f'{self.base_url}{path}',
            model_name=self.model_name,
            headers=headers,
            body=body,
            timeout=merged.get('timeout'),
        )

        audio_bytes, timestamps = _decode_fish_response(
            self.model_name, response.content, response.text, wants_timestamps=wants_timestamps
        )
        # Verified live (2026-12-22): Fish Audio emits placeholder `riff=0xffffff24 data=0xffffff00` WAV headers.
        audio_bytes, sample_rate, duration_seconds = finalize_audio_metadata(audio_bytes, output_format, sample_rate)
        return SpeechResult(
            audio=BinaryAudio(data=audio_bytes, media_type=output_format_media_type(output_format)),
            text=text,
            output_format=output_format,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            timestamps=timestamps,
            model_name=self.model_name,
            provider_name=self.system,
            usage=_fish_usage(text),
            provider_response_id=response.headers.get('x-fish-trace-id'),
            provider_url=self.base_url,
        )

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream synthesized audio from Fish Audio `/v1/tts` (or `/v1/tts/stream/with-timestamp` SSE)."""
        check_allow_model_requests()
        self._provider._refresh_http_client()  # pyright: ignore[reportPrivateUsage]
        text, merged = self.prepare_generate(text, settings)
        output_format, sample_rate, headers, body, wants_timestamps = self._prepare_request(
            text, cast(FishAudioSpeechSettings, merged)
        )
        path = '/v1/tts/stream/with-timestamp' if wants_timestamps else '/v1/tts'
        usage = _fish_usage(text)
        async with stream_speech(
            self._provider.client,
            f'{self.base_url}{path}',
            model_name=self.model_name,
            headers=headers,
            body=body,
            timeout=merged.get('timeout'),
        ) as response:
            events = _iter_fish_sse_events(self.model_name, response) if wants_timestamps else None
            yield StreamedSpeechResponse(
                text=text,
                media_type=output_format_media_type(output_format),
                output_format=output_format,
                model_name=self.model_name,
                provider_name=self.system,
                event_stream=iter_speech_events(self.model_name, response, usage=usage, events=events),
                sample_rate=sample_rate,
                provider_url=self.base_url,
                provider_response_id=response.headers.get('x-fish-trace-id'),
                usage=usage,
            )


def _build_fish_headers(model_name: str, api_key: str, extra_headers: Mapping[str, str] | None) -> dict[str, str]:
    if extra_headers:
        for key, value in extra_headers.items():
            if key.lower() == 'model' and value != model_name:
                raise UserError(
                    f'Cannot override mandatory Fish Audio `model` header ({model_name!r}) via `extra_headers`.'
                )
    return merge_headers({'Authorization': f'Bearer {api_key}', 'model': model_name}, extra_headers)


def _build_fish_body(
    text: str,
    output_format: SpeechOutputFormat,
    sample_rate: int | None,
    settings: FishAudioSpeechSettings,
) -> dict[str, object]:
    body: dict[str, object] = {'text': text, 'format': output_format}
    if sample_rate is not None:
        body['sample_rate'] = sample_rate
    if (voice := settings.get('voice')) is not None:
        body['reference_id'] = voice
    if (language := settings.get('language')) is not None:
        body['language'] = language

    prosody: dict[str, float] = {}
    if (speed := settings.get('speed')) is not None:
        prosody['speed'] = speed
    if (volume := settings.get('fishaudio_volume')) is not None:
        prosody['volume'] = volume
    if prosody:
        body['prosody'] = prosody

    for key, wire in (
        ('fishaudio_temperature', 'temperature'),
        ('fishaudio_top_p', 'top_p'),
        ('fishaudio_latency', 'latency'),
        ('fishaudio_chunk_length', 'chunk_length'),
        ('fishaudio_normalize', 'normalize'),
        ('fishaudio_mp3_bitrate', 'mp3_bitrate'),
        ('fishaudio_opus_bitrate', 'opus_bitrate'),
    ):
        if (value := settings.get(key)) is not None:
            body[wire] = value

    if (pron_dict := settings.get('fishaudio_pronunciation_dictionary')) is not None:
        body['pronunciation_dictionary'] = dict(pron_dict)

    extra_dict = validate_extra_body(
        settings.get('extra_body'),
        forbidden={'text', 'format'},
        forbidden_error='Cannot set `text` or `format` via `extra_body`; pass them through `generate()` and `settings`.',
    )
    if extra_dict is not None:
        body.update(extra_dict)
    return body


def _fish_usage(text: str) -> RequestUsage:
    # Fish Audio bills TTS by UTF-8 input bytes; `genai-prices` v2 has no `input_bytes` unit yet.
    return RequestUsage(details={'input_utf8_bytes': len(text.encode('utf-8'))})


def _map_word_segments(raw_segments: object, *, offset_seconds: float = 0.0) -> list[SpeechTimestamp]:
    if not isinstance(raw_segments, list):
        return []
    words: list[SpeechTimestamp] = []
    for item in cast(list[object], raw_segments):
        if not isinstance(item, dict):
            continue
        item_dict = cast(dict[str, object], item)
        word = item_dict.get('text')
        start = item_dict.get('start')
        end = item_dict.get('end')
        if not isinstance(word, str) or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        start_ms = round((start + offset_seconds) * 1000)
        end_ms = round((end + offset_seconds) * 1000)
        words.append(SpeechTimestamp(text=word, start_ms=start_ms, duration_ms=max(0, end_ms - start_ms)))
    return words


def _decode_fish_response(
    model_name: str,
    content: bytes,
    text: str,
    *,
    wants_timestamps: bool,
) -> tuple[bytes, list[SpeechTimestamp]]:
    if not wants_timestamps:
        return content, []
    payload = parse_json_object(model_name, text)
    audio_b64 = payload.get('audio_base64')
    if not isinstance(audio_b64, str):
        raise UnexpectedModelBehavior(f'Invalid Fish Audio response from {model_name!r}: missing `audio_base64`.')
    return b64decode(audio_b64), _map_word_segments(payload.get('alignment'))


async def _iter_fish_sse_events(
    model_name: str, response: SpeechHttpStreamResponse
) -> AsyncIterator[SpeechStreamEvent]:
    # Fish Audio SSE emits cumulative `alignment.segments` per `chunk_seq`; track emitted counts to avoid duplicates.
    seen_counts: dict[int, int] = {}
    async for line in response.aiter_lines():
        stripped = line.strip()
        if not stripped.startswith('data:'):
            continue
        payload = parse_json_object(model_name, stripped[5:].strip())
        audio_b64 = payload.get('audio_base64')
        if isinstance(audio_b64, str) and audio_b64:
            yield SpeechAudioChunk(b64decode(audio_b64))
        new_words = _extract_new_sse_words(payload, seen_counts)
        if new_words:
            yield SpeechTimestampEvent(new_words)


def _extract_new_sse_words(payload: dict[str, object], seen_counts: dict[int, int]) -> list[SpeechTimestamp]:
    alignment = payload.get('alignment')
    if not isinstance(alignment, dict):
        return []
    raw_segments = cast(dict[str, object], alignment).get('segments')
    if not isinstance(raw_segments, list):
        return []
    segments = cast(list[object], raw_segments)
    raw_seq = payload.get('chunk_seq')
    chunk_seq = raw_seq if isinstance(raw_seq, int) else 0
    prev_count = seen_counts.get(chunk_seq, 0)
    if len(segments) <= prev_count:
        return []
    seen_counts[chunk_seq] = len(segments)
    raw_offset = payload.get('chunk_audio_offset_sec')
    offset = float(raw_offset) if isinstance(raw_offset, (int, float)) else 0.0
    return _map_word_segments(segments[prev_count:], offset_seconds=offset)
