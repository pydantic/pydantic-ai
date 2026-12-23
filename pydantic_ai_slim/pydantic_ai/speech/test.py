from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from pydantic_ai.messages import BinaryAudio, SpeechTimestamp
from pydantic_ai.usage import RequestUsage

from ._audio import finalize_audio_metadata, output_format_media_type, pcm_to_wav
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

_DEFAULT_SAMPLE_RATE = 24000
_SILENT_PCM_BYTES = b'\x00\x00' * 240  # 10 ms of 24 kHz mono PCM16 silence


def _test_audio_bytes(output_format: SpeechOutputFormat, sample_rate: int) -> bytes:
    if output_format == 'wav':
        return pcm_to_wav(_SILENT_PCM_BYTES, sample_rate)
    if output_format == 'pcm':
        return _SILENT_PCM_BYTES
    # Minimal valid-enough frame header bytes for deterministic offline tests.
    return b'ID3\x04\x00\x00\x00\x00\x00\x00' if output_format == 'mp3' else _SILENT_PCM_BYTES


@dataclass(init=False, eq=False)
class TestSpeechModel(SpeechModel):
    """A deterministic speech synthesis model for offline testing.

    Records the text and settings of the most recent call on `last_text` and `last_settings`, and
    supports both `generate()` and `generate_stream()`.

    When `audio` is not supplied, `'wav'` and `'pcm'` return valid silent audio bytes and `'mp3'`
    returns minimal silent frame header bytes; `'opus'`, `'flac'`, and `'aac'` return placeholder
    silent PCM bytes tagged with the requested media type rather than codec-encoded frames.
    """

    __test__ = False

    _model_name: str
    _provider_name: str
    audio: bytes | None
    output_format: SpeechOutputFormat
    sample_rate: int
    last_text: str | None = None
    last_settings: SpeechSettings | None = None

    def __init__(
        self,
        model_name: str = 'test',
        *,
        provider_name: str = 'test',
        audio: bytes | None = None,
        output_format: SpeechOutputFormat = 'wav',
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        settings: SpeechSettings | None = None,
        profile: SpeechModelProfileSpec | None = None,
    ) -> None:
        self._model_name = model_name
        self._provider_name = provider_name
        self.audio = audio
        self.output_format = output_format
        self.sample_rate = sample_rate
        self.last_text = None
        self.last_settings = None
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> SpeechModelProfile:
        return {
            'supports_streaming': True,
            'supports_timestamps': True,
            'supported_output_formats': frozenset({'mp3', 'wav', 'pcm', 'opus', 'flac', 'aac'}),
        }

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider_name

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        text, settings = self.prepare_generate(text, settings)
        self.last_text = text
        self.last_settings = settings
        output_format = settings.get('output_format') or self.output_format
        sample_rate = settings.get('sample_rate') or self.sample_rate
        audio_data = self.audio if self.audio is not None else _test_audio_bytes(output_format, sample_rate)
        media_type = output_format_media_type(output_format)
        timestamps = (
            [SpeechTimestamp(text=word, start_ms=i * 100, duration_ms=100) for i, word in enumerate(text.split())]
            if settings.get('timestamps')
            else []
        )
        audio_data, sample_rate_out, duration = finalize_audio_metadata(audio_data, output_format, sample_rate)
        return SpeechResult(
            audio=BinaryAudio(data=audio_data, media_type=media_type),
            text=text,
            output_format=output_format,
            sample_rate=sample_rate_out if output_format in {'wav', 'pcm'} else None,
            duration_seconds=duration,
            timestamps=timestamps,
            model_name=self.model_name,
            provider_name=self.system,
            usage=RequestUsage(input_characters=len(text)),
            provider_response_id=str(uuid.uuid4()),
        )

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        text, settings = self.prepare_generate(text, settings)
        self.last_text = text
        self.last_settings = settings
        output_format = settings.get('output_format') or self.output_format
        sample_rate = settings.get('sample_rate') or self.sample_rate
        audio_data = self.audio if self.audio is not None else _test_audio_bytes(output_format, sample_rate)
        media_type = output_format_media_type(output_format)
        usage = RequestUsage(input_characters=len(text))
        mid = len(audio_data) // 2

        async def event_stream() -> AsyncIterator[SpeechStreamEvent]:
            if settings.get('timestamps'):
                yield SpeechTimestampEvent(
                    [
                        SpeechTimestamp(text=word, start_ms=i * 100, duration_ms=100)
                        for i, word in enumerate(text.split())
                    ]
                )
            if mid:
                yield SpeechAudioChunk(audio_data[:mid])
            yield SpeechAudioChunk(audio_data[mid:])
            yield SpeechFinishEvent(usage=usage)

        yield StreamedSpeechResponse(
            text=text,
            media_type=media_type,
            output_format=output_format,
            model_name=self.model_name,
            provider_name=self.system,
            event_stream=event_stream(),
            sample_rate=sample_rate if output_format in {'wav', 'pcm'} else None,
            provider_response_id=str(uuid.uuid4()),
        )
