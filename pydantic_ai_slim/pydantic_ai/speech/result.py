from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Iterator, Sequence
from contextlib import aclosing
from dataclasses import KW_ONLY, dataclass, field
from datetime import datetime
from time import perf_counter
from typing import Any, Literal, TypeAlias, assert_never, cast

from genai_prices import types as genai_types

from pydantic_ai._genai_prices import calculate_price_for_usage
from pydantic_ai._sync_stream import SyncStreamBridge
from pydantic_ai._utils import now_utc as _now_utc, redact_url
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import BinaryAudio, SpeechPart, SpeechTimestamp
from pydantic_ai.usage import RequestUsage

from ._audio import finalize_audio_metadata, pcm_to_wav
from .settings import SpeechOutputFormat


@dataclass(frozen=True)
class SpeechAudioChunk:
    """A chunk of synthesized audio bytes yielded during streaming."""

    data: bytes


@dataclass(frozen=True)
class SpeechTimestampEvent:
    """Word-level alignment timestamps yielded during streaming."""

    timestamps: list[SpeechTimestamp]


@dataclass(frozen=True)
class SpeechFinishEvent:
    """Final usage event yielded when a speech stream completes."""

    usage: RequestUsage
    _: KW_ONLY
    model_name: str | None = None
    provider_response_id: str | None = None


SpeechStreamEvent: TypeAlias = SpeechAudioChunk | SpeechTimestampEvent | SpeechFinishEvent
"""Events yielded by [`StreamedSpeechResult.stream_events`][pydantic_ai.speech.StreamedSpeechResult.stream_events]."""


@dataclass
class SpeechResult:
    """The result of a text-to-speech synthesis operation.

    Example:
    ```python
    from pydantic_ai import SpeechGenerator

    generator = SpeechGenerator('openai:gpt-4o-mini-tts')


    async def main():
        result = await generator.generate('Hello world!', settings={'voice': 'alloy'})
        print(len(result.audio.data) > 0)
        #> True
    ```
    """

    audio: BinaryAudio
    """The synthesized audio bytes and canonical media type."""

    _: KW_ONLY

    text: str
    """The input text that was synthesized."""

    output_format: SpeechOutputFormat | str
    """Normalized output format name (`'mp3'`, `'wav'`, `'pcm'`, `'opus'`, `'flac'`, `'aac'`)."""

    model_name: str
    """The name of the model that synthesized the audio."""

    provider_name: str
    """The name of the provider (e.g. `'openai'`, `'elevenlabs'`, `'google'`)."""

    sample_rate: int | None = None
    """Output sample rate in Hz, when known (always set for `'pcm'` and `'wav'`)."""

    duration_seconds: float | None = None
    """Audio duration in seconds, when reported or computable from PCM/WAV."""

    timestamps: Sequence[SpeechTimestamp] = field(default_factory=list[SpeechTimestamp])
    """Word-level alignment timestamps, empty when not requested or unsupported."""

    timestamp: datetime = field(default_factory=_now_utc)
    """When the speech synthesis request was made."""

    usage: RequestUsage = field(default_factory=RequestUsage)
    """Usage statistics for this request (tokens, `input_characters`, or `unmeasured_requests`)."""

    provider_details: dict[str, Any] | None = None
    """Provider-specific details from the response."""

    provider_response_id: str | None = None
    """Unique identifier for this response from the provider, if available."""

    provider_url: str | None = None
    """Provider API URL, if available."""

    def __post_init__(self) -> None:
        if self.provider_url is not None:
            self.provider_url = redact_url(self.provider_url)

    def to_wav(self) -> BinaryAudio:
        """Return WAV audio: pass-through for WAV, wrapped for mono 16-bit PCM, or `UserError` for compressed formats."""
        if self.output_format == 'wav':
            return self.audio
        if self.output_format == 'pcm':
            if self.sample_rate is None:
                raise UserError('Cannot convert raw PCM audio to WAV without a known `sample_rate`.')
            return BinaryAudio(data=pcm_to_wav(self.audio.data, self.sample_rate), media_type='audio/wav')
        raise UserError(
            f'Cannot convert {self.output_format!r} audio to WAV; request `output_format="wav"` or `"pcm"` instead.'
        )

    def cost(self) -> genai_types.PriceCalculation:
        """Calculate the cost of the speech synthesis request via `genai-prices`.

        Raises:
            ValueError: If `model_name` is empty or the response omitted usage (`usage.unmeasured_requests` is non-zero).
            LookupError: If pricing data is not available for this model/provider.
        """
        if not self.model_name:
            raise ValueError('Model name is required to calculate price')
        if self.usage.unmeasured_requests:
            raise ValueError(
                'Cannot calculate the price of a response that omitted usage information '
                '(`usage.unmeasured_requests` is non-zero)'
            )
        return calculate_price_for_usage(
            self.usage,
            model_name=self.model_name,
            provider_api_url=self.provider_url,
            provider_name=self.provider_name,
            genai_request_timestamp=self.timestamp,
            price_context=self.provider_details,
        )

    def to_speech_part(
        self,
        *,
        speaker: Literal['user', 'assistant'] = 'assistant',
    ) -> SpeechPart:
        """Convert this speech result into a [`SpeechPart`][pydantic_ai.messages.SpeechPart] for message history."""
        provider_details = _to_speech_part_details(
            self.provider_response_id,
            dict(self.provider_details) if self.provider_details is not None else None,
        )
        audio = self.to_wav() if self.output_format == 'pcm' else self.audio
        return SpeechPart(
            speaker=speaker,
            transcript=self.text,
            audio=audio,
            timestamps=list(self.timestamps) or None,
            provider_name=self.provider_name or None,
            provider_details=provider_details,
        )


def _to_speech_part_details(
    provider_response_id: str | None,
    provider_details: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if provider_response_id is None:
        return provider_details
    return {'response_id': provider_response_id, **(provider_details or {})}


class StreamedSpeechResponse:
    """Low-level streaming response returned by `SpeechModel.generate_stream()`."""

    def __init__(
        self,
        *,
        text: str,
        media_type: str,
        output_format: SpeechOutputFormat | str,
        model_name: str,
        provider_name: str,
        event_stream: AsyncIterator[SpeechStreamEvent],
        sample_rate: int | None = None,
        provider_url: str | None = None,
        provider_response_id: str | None = None,
        provider_details: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
        usage: RequestUsage | None = None,
    ) -> None:
        self.text = text
        self.media_type = media_type
        self.output_format = output_format
        self.model_name = model_name
        self.provider_name = provider_name
        self.sample_rate = sample_rate
        self.provider_url = redact_url(provider_url) if provider_url is not None else None
        self.provider_response_id = provider_response_id
        self.provider_details = provider_details
        self.timestamp = timestamp or _now_utc()
        self.usage = usage or RequestUsage()
        self.timestamps: list[SpeechTimestamp] = []
        self._event_stream = event_stream
        self._first_chunk_time: float | None = None

    def time_to_first_chunk(self, request_start: float) -> float | None:
        """Return seconds from `request_start` (a `perf_counter()` reading) to the first audio chunk, if seen."""
        if self._first_chunk_time is None:
            return None
        return self._first_chunk_time - request_start

    async def stream_events(self) -> AsyncIterator[SpeechStreamEvent]:
        """Yield provider stream events while tracking first-chunk timing, timestamps, and final usage."""
        try:
            async for event in self._event_stream:
                if isinstance(event, SpeechAudioChunk):
                    if self._first_chunk_time is None and event.data:
                        self._first_chunk_time = perf_counter()
                elif isinstance(event, SpeechTimestampEvent):
                    self.timestamps.extend(event.timestamps)
                elif isinstance(event, SpeechFinishEvent):
                    self.usage = event.usage
                    self.model_name = event.model_name or self.model_name
                    self.provider_response_id = event.provider_response_id or self.provider_response_id
                else:
                    assert_never(event)
                yield event
        finally:
            stream: object = self._event_stream
            if isinstance(stream, AsyncGenerator):
                await cast(AsyncGenerator[SpeechStreamEvent, None], stream).aclose()


class StreamedSpeechResult:
    """High-level async streaming result yielded by `SpeechGenerator.generate_stream()`.

    Audio chunks are dropped after iteration unless `retain_audio=True`. Calling `get_result()` on an
    uniterated stream drains the stream and returns a complete [`SpeechResult`][pydantic_ai.speech.SpeechResult].
    """

    def __init__(self, response: StreamedSpeechResponse, *, retain_audio: bool = False) -> None:
        self._response = response
        self._retain_audio = retain_audio
        self._chunks: list[bytes] = []
        self._audio_bytes = 0
        self._started = False
        self._finished = False

    @property
    def media_type(self) -> str:
        return self._response.media_type

    @property
    def output_format(self) -> SpeechOutputFormat | str:
        return self._response.output_format

    @property
    def sample_rate(self) -> int | None:
        return self._response.sample_rate

    @property
    def timestamps(self) -> list[SpeechTimestamp]:
        return self._response.timestamps

    @property
    def usage(self) -> RequestUsage:
        return self._response.usage

    @property
    def provider_response_id(self) -> str | None:
        return self._response.provider_response_id

    @property
    def audio_bytes(self) -> int:
        """Total audio bytes received from the stream so far."""
        return self._audio_bytes

    def time_to_first_chunk(self, request_start: float) -> float | None:
        return self._response.time_to_first_chunk(request_start)

    async def stream_events(self) -> AsyncGenerator[SpeechStreamEvent]:
        """Yield `SpeechStreamEvent` items from the stream."""
        if self._started:
            raise UserError('Speech stream has already been consumed.')
        self._started = True
        events = self._response.stream_events()
        try:
            async for event in events:
                if isinstance(event, SpeechAudioChunk):
                    self._audio_bytes += len(event.data)
                    if self._retain_audio:
                        self._chunks.append(event.data)
                yield event
        finally:
            if isinstance(events, AsyncGenerator):  # pragma: no branch
                await cast(AsyncGenerator[SpeechStreamEvent, None], events).aclose()
        self._finished = True

    async def stream_audio(self) -> AsyncGenerator[bytes]:
        """Yield raw audio byte chunks from the stream."""
        async with aclosing(self.stream_events()) as events:
            async for event in events:
                if isinstance(event, SpeechAudioChunk):
                    yield event.data

    async def get_result(self) -> SpeechResult:
        """Return the complete `SpeechResult`, draining the stream first if uniterated.

        Raises:
            UserError: If the stream was already consumed with `retain_audio=False`.
        """
        if not self._started:
            self._retain_audio = True
            async for _ in self.stream_events():
                pass
        elif not self._finished:
            raise UserError('Cannot call `get_result()` while the stream is still incomplete.')
        elif not self._retain_audio:
            raise UserError('Cannot call `get_result()` after consuming a stream without `retain_audio=True`.')

        data, sample_rate, duration_seconds = finalize_audio_metadata(
            b''.join(self._chunks),
            self._response.output_format,
            self._response.sample_rate,
        )
        return SpeechResult(
            audio=BinaryAudio(data=data, media_type=self._response.media_type),
            text=self._response.text,
            output_format=self._response.output_format,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            timestamps=list(self._response.timestamps),
            model_name=self._response.model_name,
            provider_name=self._response.provider_name,
            timestamp=self._response.timestamp,
            usage=self._response.usage,
            provider_details=self._response.provider_details,
            provider_response_id=self._response.provider_response_id,
            provider_url=self._response.provider_url,
        )


class SyncStreamedSpeechResult:
    """Synchronous wrapper over [`StreamedSpeechResult`][pydantic_ai.speech.StreamedSpeechResult], backed by `SyncStreamBridge`."""

    def __init__(self, bridge: SyncStreamBridge[StreamedSpeechResult]) -> None:
        self._bridge = bridge

    @property
    def media_type(self) -> str:
        return self._bridge.stream.media_type

    @property
    def output_format(self) -> SpeechOutputFormat | str:
        return self._bridge.stream.output_format

    @property
    def sample_rate(self) -> int | None:
        return self._bridge.stream.sample_rate

    @property
    def timestamps(self) -> list[SpeechTimestamp]:
        return self._bridge.stream.timestamps

    @property
    def usage(self) -> RequestUsage:
        return self._bridge.stream.usage

    @property
    def provider_response_id(self) -> str | None:
        return self._bridge.stream.provider_response_id

    def stream_events(self) -> Iterator[SpeechStreamEvent]:
        """Synchronously iterate `SpeechStreamEvent` items."""
        return self._bridge.stream_sync(self._bridge.stream.stream_events)

    def stream_audio(self) -> Iterator[bytes]:
        """Synchronously iterate raw audio byte chunks."""
        return self._bridge.stream_sync(self._bridge.stream.stream_audio)

    def get_result(self) -> SpeechResult:
        """Return the complete `SpeechResult`, draining the stream if uniterated."""
        return self._bridge.call(self._bridge.stream.get_result)
