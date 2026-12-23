"""Tests for the core `pydantic_ai.speech` package, `usage.input_characters`, and MIME parameter handling."""

from __future__ import annotations

import io
import json
import struct
import wave
from contextlib import aclosing
from copy import deepcopy
from decimal import Decimal
from typing import NoReturn

import pytest

from pydantic_ai import (
    AudioUrl,
    BinaryAudio,
    BinaryContent,
    SpeechGenerator,
    SpeechModel,
    SpeechResult,
    SpeechSettings,
)
from pydantic_ai.exceptions import ModelAPIError, ModelFeatureUnsupportedError, UserError
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.speech import (
    DEFAULT_SPEECH_PROFILE,
    InstrumentedSpeechModel,
    SpeechAudioChunk,
    SpeechFinishEvent,
    SpeechTimestampEvent,
    StreamedSpeechResponse,
    StreamedSpeechResult,
    TestSpeechModel,
    WrapperSpeechModel,
    infer_speech_model,
    merge_speech_profile,
    merge_speech_settings,
)
from pydantic_ai.speech._audio import (
    parse_pcm_sample_rate,
    pcm_duration_seconds,
    pcm_to_wav,
    repair_wav_header,
    wav_metadata,
)
from pydantic_ai.usage import RequestUsage

from .conftest import try_import

with try_import() as otel_imports_successful:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

with try_import() as optional_speech_providers_installed:
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.speech.google import GoogleSpeechModel
    from pydantic_ai.speech.openai import OpenAISpeechModel

pytestmark = [pytest.mark.usefixtures('allow_model_requests')]


def _placeholder_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Build a WAV buffer with `0xFFFFFFFF` placeholder RIFF and `data` chunk sizes."""
    valid = bytearray(pcm_to_wav(pcm_bytes, sample_rate))
    struct.pack_into('<I', valid, 4, 0xFFFFFFFF)
    struct.pack_into('<I', valid, 40, 0xFFFFFFFF)
    return bytes(valid)


# ---------------------------------------------------------------------------
# SpeechGenerator, TestSpeechModel, WrapperSpeechModel
# ---------------------------------------------------------------------------


async def test_speech_generator_generate_and_override():
    """Not a VCR test: verifies `SpeechGenerator.override()` and `TestSpeechModel` in-process contract."""
    test_model = TestSpeechModel('custom-model', provider_name='custom')
    generator = SpeechGenerator('openai:gpt-4o-mini-tts', settings={'voice': 'alloy'})

    with generator.override(model=test_model):
        result = await generator.generate('Hello world!', settings={'output_format': 'wav', 'timestamps': True})

    assert test_model.last_text == 'Hello world!'
    assert test_model.last_settings == {'voice': 'alloy', 'output_format': 'wav', 'timestamps': True}
    assert result.model_name == 'custom-model'
    assert result.provider_name == 'custom'
    assert result.output_format == 'wav'
    assert result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(0.01)
    assert [ts.text for ts in result.timestamps] == ['Hello', 'world!']
    assert result.usage.input_characters == len('Hello world!')

    part = result.to_speech_part()
    assert part.speaker == 'assistant'
    assert part.transcript == 'Hello world!'
    assert part.audio == result.audio
    assert part.id is None
    assert part.provider_details is not None
    assert 'response_id' in part.provider_details


def test_speech_generator_generate_sync():
    """Not a VCR test: verifies sync wrapper delegation on `TestSpeechModel` in process."""
    test_model = TestSpeechModel()
    generator = SpeechGenerator(test_model)
    result = generator.generate_sync('Hi there.')
    assert result.output_format == 'wav'
    assert test_model.last_text == 'Hi there.'


async def test_speech_generator_stream_and_retain_audio():
    """Not a VCR test: verifies `retain_audio` buffer semantics and draining on `TestSpeechModel`."""
    test_model = TestSpeechModel()
    generator = SpeechGenerator(test_model)

    # retain_audio=True allows get_result() after iterating chunks.
    async with generator.generate_stream('Hello world!', settings={'timestamps': True}, retain_audio=True) as stream:
        events = [event async for event in stream.stream_events()]
        result = await stream.get_result()

    assert any(isinstance(e, SpeechTimestampEvent) for e in events)
    assert any(isinstance(e, SpeechAudioChunk) for e in events)
    assert any(isinstance(e, SpeechFinishEvent) for e in events)
    assert result.audio.data
    assert [ts.text for ts in result.timestamps] == ['Hello', 'world!']
    assert result.usage.input_characters == len('Hello world!')

    # retain_audio=False drops chunks after iteration and raises on get_result().
    async with generator.generate_stream('Hello again.') as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        assert chunks
        with pytest.raises(UserError, match='retain_audio=True'):
            await stream.get_result()

    # Uniterated stream supports get_result() directly.
    async with generator.generate_stream('Drain me.') as stream:
        drained = await stream.get_result()
    assert drained.audio.data
    assert drained.usage.input_characters == len('Drain me.')


def test_speech_generator_stream_sync():
    """Not a VCR test: verifies `SyncStreamedSpeechResult` bridge behavior on `TestSpeechModel`."""
    test_model = TestSpeechModel()
    generator = SpeechGenerator(test_model)
    with generator.generate_stream_sync('Sync stream.', retain_audio=True) as stream:
        chunks = list(stream.stream_audio())
        result = stream.get_result()
    assert b''.join(chunks) == result.audio.data
    assert result.output_format == 'wav'


async def test_stream_double_consume_and_incomplete_get_result():
    """Not a VCR test: exercises client-side double-consume and early-break guard errors."""
    test_model = TestSpeechModel()
    async with test_model.generate_stream('Hello') as resp:
        stream = StreamedSpeechResult(resp, retain_audio=True)
        async with aclosing(stream.stream_events()) as events:
            await anext(events)
        with pytest.raises(UserError, match='already been consumed'):
            async for _ in stream.stream_events():
                pass  # pragma: no cover
        with pytest.raises(UserError, match='incomplete'):
            await stream.get_result()


async def test_stream_repairs_placeholder_wav_header():
    """Not a VCR test: exercises split-chunk WAV header repair across synthetic chunk boundaries."""
    pcm = b'\x01\x00' * 2400  # 0.1s at 24 kHz
    bad_wav = _placeholder_wav(pcm, 24000)

    async def events():
        yield SpeechAudioChunk(bad_wav[:20])
        yield SpeechAudioChunk(bad_wav[20:])
        yield SpeechFinishEvent(usage=RequestUsage(input_tokens=1, output_tokens=5))

    resp = StreamedSpeechResponse(
        text='Hi.',
        media_type='audio/wav',
        output_format='wav',
        model_name='gpt-4o-mini-tts',
        provider_name='openai',
        event_stream=events(),
    )
    stream = StreamedSpeechResult(resp)
    result = await stream.get_result()
    assert result.duration_seconds == pytest.approx(0.1)
    assert result.sample_rate == 24000
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getnframes() == 2400


def test_deepcopy_wrapper_and_instrumented_model():
    """Not a VCR test: verifies in-process `deepcopy` and attribute delegation on wrapper models."""
    base = TestSpeechModel()
    wrapped = WrapperSpeechModel(base)
    copied_wrapped = deepcopy(wrapped)
    assert copied_wrapped.model_name == base.model_name
    assert copied_wrapped is not wrapped
    assert copied_wrapped.wrapped is not wrapped.wrapped

    inst = InstrumentedSpeechModel(base)
    with pytest.raises(AttributeError):
        _ = inst.nonexistent_attribute


# ---------------------------------------------------------------------------
# infer_speech_model & validation
# ---------------------------------------------------------------------------


def test_infer_speech_model_validates_before_factory():
    """Not a VCR test: checks pre-request provider validation fails before invoking `provider_factory`."""
    calls: list[str] = []

    def factory(name: str) -> NoReturn:
        calls.append(name)  # pragma: no cover
        raise AssertionError('provider_factory should not be called for unsupported providers')  # pragma: no cover

    with pytest.raises(UserError, match='does not support speech generation'):
        infer_speech_model('anthropic:claude-3', provider_factory=factory)
    with pytest.raises(UserError, match='does not support speech generation'):
        infer_speech_model('gateway/elevenlabs:eleven_v3', provider_factory=factory)
    with pytest.raises(UserError, match='does not support speech generation'):
        infer_speech_model('fish-audio:s3-pro', provider_factory=factory)
    assert calls == []

    with pytest.raises(ValueError, match='provider prefix'):
        infer_speech_model('gpt-4o-mini-tts')


async def test_speech_model_default_stream_unsupported():
    """Not a VCR test: verifies default `SpeechModel.generate_stream` raises for batch-only subclasses."""

    class _BatchOnlySpeechModel(SpeechModel):
        @property
        def model_name(self) -> str:
            return 'batch-only'

        @property
        def system(self) -> str:
            return 'custom'

        async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
            raise NotImplementedError

    model = _BatchOnlySpeechModel()
    assert model.system == 'custom'
    assert not model.supports_streaming
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        async with model.generate_stream('Hi.'):
            pass  # pragma: no cover
    assert exc_info.value.feature == 'speech_streaming'


async def test_validate_speech_settings_and_text():
    """Not a VCR test: verifies pre-request validation rejects invalid text and settings locally."""
    model = TestSpeechModel()
    with pytest.raises(UserError, match='non-empty string'):
        await model.generate('   ')
    with pytest.raises(UserError, match='sample_rate'):
        await model.generate('Hi.', settings={'sample_rate': 0})
    with pytest.raises(UserError, match='sample_rate'):
        await model.generate('Hi.', settings={'sample_rate': True})
    with pytest.raises(UserError, match='speed'):
        await model.generate('Hi.', settings={'speed': -1.0})
    with pytest.raises(UserError, match='timeout'):
        await model.generate('Hi.', settings={'timeout': 0})


def test_profile_and_settings_merge():
    """Not a VCR test: verifies pure in-process dict merge helpers for profiles and settings."""
    assert DEFAULT_SPEECH_PROFILE.get('supports_streaming') is False
    merged = merge_speech_profile(DEFAULT_SPEECH_PROFILE, {'supports_streaming': True})
    assert merged.get('supports_streaming') is True
    assert merge_speech_settings({'voice': 'a'}, {'speed': 1.2}) == {'voice': 'a', 'speed': 1.2}
    assert merge_speech_settings(None, {'voice': 'a'}) == {'voice': 'a'}
    assert merge_speech_settings({'voice': 'a'}, None) == {'voice': 'a'}


# ---------------------------------------------------------------------------
# SpeechResult, WAV repair, PCM helpers, MIME handling, usage.input_characters
# ---------------------------------------------------------------------------


def test_speech_result_to_wav_and_cost():
    """Not a VCR test: verifies local WAV wrapping, error guards, and `genai-prices` cost calculation."""
    pcm = b'\x00\x00' * 2400
    pcm_result = SpeechResult(
        audio=BinaryAudio(data=pcm, media_type='audio/pcm'),
        text='Hello',
        output_format='pcm',
        sample_rate=24000,
        model_name='tts-1',
        provider_name='openai',
        usage=RequestUsage(input_characters=5),
    )
    wav_audio = pcm_result.to_wav()
    assert wav_audio.media_type == 'audio/wav'
    with wave.open(io.BytesIO(wav_audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 2400

    # Pass-through when already WAV.
    wav_result = SpeechResult(
        audio=wav_audio,
        text='Hello',
        output_format='wav',
        model_name='tts-1',
        provider_name='openai',
        usage=RequestUsage(input_characters=5),
    )
    assert wav_result.to_wav() is wav_audio
    assert wav_result.cost().total_price > 0

    # Missing sample_rate on PCM raises.
    no_rate = SpeechResult(
        audio=BinaryAudio(data=pcm, media_type='audio/pcm'),
        text='Hello',
        output_format='pcm',
        model_name='tts-1',
        provider_name='openai',
    )
    with pytest.raises(UserError, match='sample_rate'):
        no_rate.to_wav()

    # Compressed format raises.
    mp3_result = SpeechResult(
        audio=BinaryAudio(data=b'ID3', media_type='audio/mpeg'),
        text='Hello',
        output_format='mp3',
        model_name='',
        provider_name='openai',
        usage=RequestUsage(unmeasured_requests=1),
    )
    with pytest.raises(UserError, match='mp3'):
        mp3_result.to_wav()
    with pytest.raises(ValueError, match='Model name is required'):
        mp3_result.cost()

    unmeasured = SpeechResult(
        audio=wav_audio,
        text='Hello',
        output_format='wav',
        model_name='gpt-4o-mini-tts',
        provider_name='openai',
        usage=RequestUsage(unmeasured_requests=1),
    )
    with pytest.raises(ValueError, match='unmeasured_requests'):
        unmeasured.cost()


def test_repair_wav_header_and_helpers():
    """Not a VCR test: verifies binary WAV header patching (including JUNK chunks) and MIME parsing helpers."""
    pcm = b'\x02\x00' * 1200  # 0.05s at 24 kHz
    bad = _placeholder_wav(pcm, 24000)
    with wave.open(io.BytesIO(bad), 'rb') as wav:
        assert wav.getnframes() != 1200

    repaired = repair_wav_header(bad)
    rate, duration = wav_metadata(repaired)
    assert rate == 24000
    assert duration == pytest.approx(0.05)
    with wave.open(io.BytesIO(repaired), 'rb') as wav:
        assert wav.getnframes() == 1200

    # Valid WAV, WAV with empty 0-byte JUNK chunk before data, and non-WAV.
    assert repair_wav_header(repaired) == repaired
    assert repair_wav_header(b'not a wav') == b'not a wav'
    junk_wav = bytearray(bad[:12] + b'JUNK\x00\x00\x00\x00' + bad[12:])
    repaired_junk = repair_wav_header(bytes(junk_wav))
    with wave.open(io.BytesIO(repaired_junk), 'rb') as wav:
        assert wav.getnframes() == 1200
    assert parse_pcm_sample_rate('audio/L16;codec=pcm;rate=24000') == 24000
    assert parse_pcm_sample_rate('audio/l16; rate=16000; channels=1') == 16000
    assert parse_pcm_sample_rate('audio/wav') is None
    assert pcm_duration_seconds(48000, 24000) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ('media_type', 'expected_format'),
    [
        ('audio/pcm', 'pcm'),
        ('audio/opus', 'opus'),
    ],
)
def test_speech_audio_media_types(media_type: str, expected_format: str):
    """Not a VCR test: verifies canonical speech audio media type format lookup."""
    assert BinaryAudio(data=b'bytes', media_type=media_type).format == expected_format
    assert BinaryContent(data=b'bytes', media_type=media_type).format == expected_format
    assert AudioUrl(url='https://example.com/a', media_type=media_type).format == expected_format


def test_pcm_speech_result_to_speech_part_round_trip():
    """Not a VCR test: verifies PCM `to_speech_part()` wraps WAV so sample rate survives history round-trip."""
    from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, SpeechPart

    pcm_result = SpeechResult(
        audio=BinaryAudio(data=b'\x00\x00' * 120, media_type='audio/pcm'),
        text='Hi.',
        output_format='pcm',
        sample_rate=24000,
        model_name='m',
        provider_name='p',
    )
    part = pcm_result.to_speech_part()
    assert part.audio is not None
    assert part.audio.media_type == 'audio/wav'
    raw = ModelMessagesTypeAdapter.dump_json([ModelResponse(parts=[part])])
    reloaded = ModelMessagesTypeAdapter.validate_json(raw)
    assert isinstance(reloaded[0], ModelResponse)
    reloaded_part = reloaded[0].parts[0]
    assert isinstance(reloaded_part, SpeechPart)
    assert reloaded_part.audio is not None
    with wave.open(io.BytesIO(reloaded_part.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 120


def test_binary_content_narrow_type_unchanged_for_audio():
    """Not a VCR test: verifies `BinaryContent.narrow_type` leaves audio content unchanged in process."""
    item = BinaryContent(data=b'bytes', media_type='audio/wav')
    narrowed = BinaryContent.narrow_type(item)
    assert type(narrowed) is BinaryContent


def test_usage_input_characters_serialization_and_arithmetic():
    """Not a VCR test: verifies `RequestUsage.input_characters` Pydantic serialization and arithmetic."""
    from pydantic import TypeAdapter

    adapter = TypeAdapter(RequestUsage)
    empty = RequestUsage()
    assert 'input_characters' not in adapter.dump_python(empty)
    assert 'gen_ai.usage.details.input_characters' not in empty.opentelemetry_attributes()

    a = RequestUsage(input_characters=10)
    b = RequestUsage(input_characters=5)
    assert adapter.dump_python(a)['input_characters'] == 10
    assert (a + b).input_characters == 15
    a.incr(b)
    assert a.input_characters == 15
    assert a.opentelemetry_attributes() == {'gen_ai.usage.details.input_characters': 15}


# ---------------------------------------------------------------------------
# InstrumentedSpeechModel telemetry & metrics
# ---------------------------------------------------------------------------


async def test_test_speech_model_custom_audio_duration():
    """Not a VCR test: verifies `TestSpeechModel` computes duration from caller-supplied PCM bytes."""
    custom_pcm = b'\x00\x00' * 4800  # 0.2s at 24 kHz
    model = TestSpeechModel(audio=custom_pcm, output_format='pcm', sample_rate=24000)
    result = await model.generate('Hi.')
    assert result.duration_seconds == pytest.approx(0.2)


@pytest.mark.skipif(not otel_imports_successful(), reason='opentelemetry-sdk not installed')
async def test_instrumented_speech_model_spans_and_metrics():
    """Not a VCR test: captures in-memory OTel spans and metrics to verify redaction, cost, and TTFC."""
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    options = InstrumentationSettings(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        include_content=True,
    )

    class _GatewayCostModel(TestSpeechModel):
        async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
            result = await super().generate(text, settings=settings)
            result.usage.cost = Decimal('0.0123')
            result.usage.input_tokens = 3
            result.usage.output_tokens = 12
            return result

    model = InstrumentedSpeechModel(_GatewayCostModel('tts-test', provider_name='gateway'), options=options)
    await model.generate(
        'Secret hello',
        settings={
            'voice': 'alloy',
            'output_format': 'wav',
            'extra_headers': {'Authorization': 'secret'},
            'extra_body': {'token': 'secret'},
        },
    )

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert spans[0].name == 'speech_generation tts-test'
    assert attrs['gen_ai.operation.name'] == 'speech_generation'
    assert attrs['gen_ai.output.type'] == 'speech'
    assert attrs['pydantic_ai.request.voice'] == 'alloy'
    assert attrs['pydantic_ai.request.output_format'] == 'wav'
    assert attrs['pydantic_ai.speech.input_text'] == 'Secret hello'
    assert attrs['operation.cost'] == pytest.approx(0.0123)
    recorded_settings = json.loads(str(attrs['pydantic_ai.speech.settings']))
    assert 'extra_headers' not in recorded_settings
    assert 'extra_body' not in recorded_settings

    # include_content=False omits input_text and settings, and early break still finalizes span/metrics.
    exporter.clear()
    options_no_content = InstrumentationSettings(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        include_content=False,
    )
    model_no_content = InstrumentedSpeechModel(TestSpeechModel('tts-test'), options=options_no_content)
    async with model_no_content.generate_stream('Private', settings={'voice': 'alloy'}) as resp:
        stream = StreamedSpeechResult(resp)
        async for _ in stream.stream_audio():
            break

    stream_spans = exporter.get_finished_spans()
    assert len(stream_spans) == 1
    sattrs = dict(stream_spans[0].attributes or {})
    assert 'pydantic_ai.speech.input_text' not in sattrs
    assert 'pydantic_ai.speech.settings' not in sattrs
    assert sattrs['pydantic_ai.request.voice'] == 'alloy'
    assert 'pydantic_ai.speech.audio_bytes' in sattrs
    assert 'pydantic_ai.speech.duration_seconds' not in sattrs
    assert 'gen_ai.client.operation.time_to_first_chunk' in sattrs

    exporter.clear()
    async with model_no_content.generate_stream('PCM', settings={'voice': 'alloy', 'output_format': 'pcm'}) as resp:
        pcm_stream = StreamedSpeechResult(resp)
        async for _ in pcm_stream.stream_audio():
            pass
    pcm_span = exporter.get_finished_spans()[0]
    pcm_attrs = dict(pcm_span.attributes or {})
    assert isinstance(pcm_attrs['pydantic_ai.speech.duration_seconds'], float)
    assert pcm_attrs['pydantic_ai.speech.duration_seconds'] > 0

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names = {
        metric.name
        for resource in metrics_data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert 'gen_ai.client.operation.time_to_first_chunk' in metric_names


@pytest.mark.skipif(not otel_imports_successful(), reason='opentelemetry-sdk not installed')
async def test_instrumented_speech_model_redacts_error_when_include_content_false():
    """Not a VCR test: triggers a synthetic exception to verify OTel error redaction."""
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    options = InstrumentationSettings(tracer_provider=tracer_provider, include_content=False)

    class _FailingSpeechModel(TestSpeechModel):
        async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
            raise RuntimeError('secret provider detail')

    model = InstrumentedSpeechModel(_FailingSpeechModel(), options=options)
    with pytest.raises(RuntimeError, match='secret provider detail'):
        await model.generate('Private')

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert 'secret provider detail' not in str(spans[0].status.description or '')
    for event in spans[0].events:
        assert 'secret provider detail' not in str(event.attributes or {})


async def test_speech_core_edge_cases():
    """Not a VCR test: exercises local wrapper/result/audio/profile/infer edge paths with no provider wire call."""
    # Profile callable override, SpeechModel.__init_subclass__ sync generate, WrapperSpeechModel properties.
    model = TestSpeechModel(
        'm1',
        provider_name='p1',
        output_format='mp3',
        profile=lambda p: {**p, 'supports_timestamps': False},
    )
    assert model.profile.get('supports_timestamps') is False
    assert model.supports_streaming is True
    assert model.base_url is None
    assert model.settings is None

    wrapped = WrapperSpeechModel(model)
    assert wrapped.system == 'p1'
    assert wrapped.profile.get('supports_timestamps') is False
    assert wrapped.base_url is None
    assert wrapped.supports_streaming is True
    assert wrapped.settings is None
    with pytest.raises(AttributeError):
        _ = wrapped.missing_attr

    # TestSpeechModel mp3/aac/empty-audio branches.
    mp3_res = await model.generate('Hi.')
    assert mp3_res.output_format == 'mp3'
    assert mp3_res.sample_rate is None
    empty_model = TestSpeechModel(audio=b'', output_format='pcm')
    async with empty_model.generate_stream('Hi.') as resp:
        stream = StreamedSpeechResult(resp, retain_audio=True)
        assert stream.media_type == 'audio/pcm'
        assert stream.output_format == 'pcm'
        assert stream.sample_rate == 24000
        assert stream.timestamps == []
        assert stream.usage.input_characters == 0
        assert stream.provider_response_id is not None
        assert stream.audio_bytes == 0
        assert stream.time_to_first_chunk(0.0) is None
        res = await stream.get_result()
        assert res.audio.data == b''
        assert stream.time_to_first_chunk(0.0) is None

    # StreamedSpeechResponse with non-generator event stream & repeated finalize.
    class _SingleEventIter:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> _SingleEventIter:
            return self

        async def __anext__(self) -> SpeechAudioChunk | SpeechFinishEvent:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return SpeechFinishEvent(usage=RequestUsage())

    raw_resp = StreamedSpeechResponse(
        text='Hi.',
        media_type='audio/wav',
        output_format='wav',
        model_name='m',
        provider_name='p',
        event_stream=_SingleEventIter(),
    )
    assert [e async for e in raw_resp.stream_events()]
    assert StreamedSpeechResult(raw_resp).audio_bytes == 0

    # merge_speech_profile with None/empty overrides.
    assert merge_speech_profile(None, None) == {}
    assert merge_speech_profile(None, {'supports_streaming': True}) == {'supports_streaming': True}

    # _audio edge branches: zero rate, short/non-RIFF, missing data chunk, odd chunk size, partial header patch.
    assert pcm_duration_seconds(100, 0) == 0.0
    assert repair_wav_header(b'RIFF\x00\x00\x00\x00WAVE') == b'RIFF\x00\x00\x00\x00WAVE'
    truncated_chunk = b'RIFF\x20\x00\x00\x00WAVEJUNK\x99\x00\x00\x00'
    assert repair_wav_header(truncated_chunk) == truncated_chunk
    valid_wav = bytearray(pcm_to_wav(b'\x00\x00' * 10, 24000))
    riff_only_bad = bytearray(valid_wav)
    struct.pack_into('<I', riff_only_bad, 4, 0xFFFFFFFF)
    assert repair_wav_header(bytes(riff_only_bad)) == bytes(valid_wav)
    data_only_bad = bytearray(valid_wav)
    struct.pack_into('<I', data_only_bad, 40, 0xFFFFFFFF)
    assert repair_wav_header(bytes(data_only_bad)) == bytes(valid_wav)
    assert wav_metadata(b'not-a-wav') == (None, None)
    assert wav_metadata(b'RIFF\x20\x00\x00\x00WAVEfmt \x10\x00\x00\x00' + b'\x00' * 16) == (0, None)
    assert wav_metadata(truncated_chunk) == (None, None)

    # Non-Audio SpeechModel.generate_stream fallback & infer_speech_model provider branches.
    class _SyncGenSpeechModel(SpeechModel):
        @property
        def model_name(self) -> str:
            return 'sync'

        @property
        def system(self) -> str:
            return 'sync'

        def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:  # type: ignore[override]
            raise NotImplementedError

    sync_model = _SyncGenSpeechModel()
    assert sync_model.model_name == 'sync'
    assert sync_model.system == 'sync'

    # infer_speech_model: existing SpeechModel, gateway valid/invalid, elevenlabs/fishaudio wrong provider, google.
    assert infer_speech_model(model) is model
    from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
    from pydantic_ai.providers.fishaudio import FishAudioProvider

    with pytest.raises(UserError, match='ElevenLabsProvider'):
        infer_speech_model('elevenlabs:eleven_v3', provider_factory=lambda _: FishAudioProvider(api_key='k'))
    with pytest.raises(UserError, match='FishAudioProvider'):
        infer_speech_model('fishaudio:s3-pro', provider_factory=lambda _: ElevenLabsProvider(api_key='k'))
    el_model = infer_speech_model('elevenlabs:eleven_v3', provider_factory=lambda _: ElevenLabsProvider(api_key='k'))
    assert el_model.system == 'elevenlabs'
    fa_model = infer_speech_model('fishaudio:s3-pro', provider_factory=lambda _: FishAudioProvider(api_key='k'))
    assert fa_model.system == 'fishaudio'
    other_model = TestSpeechModel('other')
    gen = SpeechGenerator(model)
    with gen.override(model=other_model):
        assert (await gen.generate('Hi.')).model_name == 'other'
    with gen.override():
        assert (await gen.generate('Hi.')).model_name == model.model_name
    assert (await gen.generate('Hi.')).model_name == model.model_name
    with pytest.raises(UserError, match='timeout'):
        await model.generate('Hi.', settings={'timeout': float('nan')})
    with pytest.raises(UserError, match='timeout'):
        await model.generate('Hi.', settings={'timeout': float('inf')})
    with pytest.raises(UserError, match='timeout'):
        await model.generate('Hi.', settings={'timeout': 0})
    assert (await model.generate('Hi.', settings={'timeout': 5})).output_format == 'mp3'

    # TestSpeechModel pcm without custom audio, SpeechResult without provider_response_id, StreamedSpeechResponse branches.
    assert (await TestSpeechModel(output_format='pcm').generate('Hi.')).output_format == 'pcm'
    part_no_id = SpeechResult(
        audio=BinaryAudio(data=b'x', media_type='audio/mpeg'),
        text='Hi',
        output_format='mp3',
        model_name='m',
        provider_name='p',
        provider_details={'k': 'v'},
    ).to_speech_part()
    assert part_no_id.provider_details == {'k': 'v'}
    async with TestSpeechModel().generate_stream('Hi.') as two_chunk_resp:
        evs = [e async for e in two_chunk_resp.stream_events()]
        assert len([e for e in evs if isinstance(e, SpeechAudioChunk)]) == 2

    # instrument_speech_model with InstrumentationSettings and SpeechGenerator.instrument_all(True).
    from pydantic_ai.speech import instrument_speech_model

    inst_default = instrument_speech_model(model, True)
    assert isinstance(inst_default, InstrumentedSpeechModel)
    assert instrument_speech_model(inst_default, True) is inst_default
    assert isinstance(instrument_speech_model(model, InstrumentationSettings()), InstrumentedSpeechModel)
    SpeechGenerator.instrument_all(True)
    try:
        assert isinstance(SpeechGenerator(model)._resolve_model(), InstrumentedSpeechModel)  # pyright: ignore[reportPrivateUsage]
    finally:
        SpeechGenerator.instrument_all(False)


def test_sync_stream_properties_and_events():
    """Not a VCR test: verifies `SyncStreamedSpeechResult` property forwarding outside a running event loop."""
    gen = SpeechGenerator(TestSpeechModel())
    with gen.generate_stream_sync('Hi.', retain_audio=True) as sstream:
        assert sstream.media_type == 'audio/wav'
        assert sstream.output_format == 'wav'
        assert sstream.sample_rate == 24000
        assert sstream.timestamps == []
        assert sstream.usage.input_characters == 0
        assert sstream.provider_response_id is not None
        assert list(sstream.stream_events())
        assert sstream.get_result().output_format == 'wav'
    with pytest.raises(RuntimeError, match='abort'):
        with gen.generate_stream_sync('Hi.'):
            raise RuntimeError('abort')


@pytest.mark.skipif(not optional_speech_providers_installed(), reason='openai and google-genai not installed')
@pytest.mark.parametrize(
    ('spec', 'expected_provider', 'expected_model_name', 'expected_system'),
    [
        ('openai:tts-1', 'openai', 'tts-1', 'openai'),
        ('gateway/openai:tts-1', 'gateway/openai', 'tts-1', 'openai'),
        ('google:gemini-2.5-flash-preview-tts', 'google', 'gemini-2.5-flash-preview-tts', 'google'),
        ('google-cloud:gemini-2.5-flash-preview-tts', 'google-cloud', 'gemini-2.5-flash-preview-tts', 'google'),
        (
            'gateway/google-cloud:gemini-2.5-flash-preview-tts',
            'gateway/google-cloud',
            'gemini-2.5-flash-preview-tts',
            'google',
        ),
    ],
)
def test_infer_speech_model_optional_providers(
    spec: str, expected_provider: str, expected_model_name: str, expected_system: str
):
    """Not a VCR test: verifies `infer_speech_model` string dispatch for optional providers with a fake factory."""
    from unittest.mock import MagicMock

    assert GoogleProvider is not None and OpenAIProvider is not None
    assert GoogleSpeechModel is not None and OpenAISpeechModel is not None
    if expected_system == 'openai':
        provider = OpenAIProvider(api_key='test-key')
        expected_type: type[SpeechModel] = OpenAISpeechModel
    else:
        provider = GoogleProvider(api_key='test-key')
        expected_type = GoogleSpeechModel
    provider_factory = MagicMock(return_value=provider)

    model = infer_speech_model(spec, provider_factory=provider_factory)

    assert isinstance(model, expected_type)
    assert model.model_name == expected_model_name
    assert model.system == expected_system
    provider_factory.assert_called_once_with(expected_provider)


@pytest.mark.skipif(not otel_imports_successful(), reason='opentelemetry-sdk not installed')
async def test_instrumented_speech_model_edge_cases():
    """Not a VCR test: exercises OTel span attributes for timestamps, missing IDs, and non-string code settings."""
    ts_exporter = InMemorySpanExporter()
    ts_provider = TracerProvider()
    ts_provider.add_span_processor(SimpleSpanProcessor(ts_exporter))
    inst_ts = InstrumentedSpeechModel(
        TestSpeechModel(),
        options=InstrumentationSettings(tracer_provider=ts_provider, include_content=False),
    )
    async with inst_ts.generate_stream('Hi.', settings={'timestamps': True}) as inst_resp:
        assert [e async for e in inst_resp.stream_events()]
    ts_spans = ts_exporter.get_finished_spans()
    assert len(ts_spans) == 1
    assert ts_spans[0].name == 'speech_generation test'
    assert ts_spans[0].attributes is not None
    assert ts_spans[0].attributes.get('pydantic_ai.request.timestamps') is True
    assert 'pydantic_ai.speech.input_text' not in ts_spans[0].attributes

    class _NoIdTestSpeechModel(TestSpeechModel):
        async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
            res = await super().generate(text, settings=settings)
            res.provider_response_id = None
            return res

    mp3_exporter = InMemorySpanExporter()
    mp3_provider = TracerProvider()
    mp3_provider.add_span_processor(SimpleSpanProcessor(mp3_exporter))
    inst_mp3 = InstrumentedSpeechModel(
        _NoIdTestSpeechModel(output_format='mp3'),
        options=InstrumentationSettings(tracer_provider=mp3_provider, include_content=False),
    )
    await inst_mp3.generate('Hi.', settings={'voice': 123, 'speed': 1.0, 'output_format': 'mp3'})  # type: ignore[typeddict-item]
    await inst_mp3.generate('Hi.', settings={'output_format': 'mp3'})
    mp3_spans = mp3_exporter.get_finished_spans()
    assert len(mp3_spans) == 2
    assert mp3_spans[0].attributes is not None
    assert mp3_spans[0].attributes.get('pydantic_ai.request.voice') == 123
    assert mp3_spans[0].attributes.get('pydantic_ai.request.speed') == 1.0
    assert mp3_spans[0].attributes.get('pydantic_ai.speech.output_format') == 'mp3'
    assert 'gen_ai.response.id' not in mp3_spans[0].attributes
    assert mp3_spans[1].attributes is not None
    assert mp3_spans[1].attributes.get('pydantic_ai.speech.output_format') == 'mp3'
    assert 'gen_ai.response.id' not in mp3_spans[1].attributes

    # Verify error paths never echo extra_headers, extra_body, or audio payloads into span status/events.
    from pydantic_ai.speech._helpers import validate_speech_extra_body
    from pydantic_ai.speech._http import parse_json_object

    redaction_exporter = InMemorySpanExporter()
    redaction_provider = TracerProvider()
    redaction_provider.add_span_processor(SimpleSpanProcessor(redaction_exporter))
    redaction_model = InstrumentedSpeechModel(
        TestSpeechModel(),
        options=InstrumentationSettings(tracer_provider=redaction_provider, include_content=True),
    )
    with pytest.raises(UserError, match='string keys and string values') as hdr_err:
        await redaction_model.generate('Hi.', settings={'extra_headers': {'Authorization': 987654}})  # type: ignore[dict-item]
    assert '987654' not in str(hdr_err.value)
    with pytest.raises(UserError, match='control characters') as hdr_ctrl_err:
        await redaction_model.generate('Hi.', settings={'extra_headers': {'Authorization': 'Bearer sk-HDR\n'}})
    assert 'sk-HDR' not in str(hdr_ctrl_err.value)
    assert redaction_exporter.get_finished_spans() == ()
    with pytest.raises(UserError, match='string keys') as body_err:
        validate_speech_extra_body('{"api_secret": "SECRET_VAL"}', forbidden=(), forbidden_error='err')
    assert 'SECRET_VAL' not in str(body_err.value)
    with pytest.raises(UserError, match='forbidden'):
        validate_speech_extra_body({'text': 'x'}, forbidden={'text'}, forbidden_error='forbidden')
    assert validate_speech_extra_body(None, forbidden=(), forbidden_error='err') is None

    class _AudioDecodeErrorModel(TestSpeechModel):
        async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
            parse_json_object('m', '["BASE64_AUDIO_SECRET"]')
            raise AssertionError('unreachable')  # pragma: no cover

    decode_err_model = InstrumentedSpeechModel(
        _AudioDecodeErrorModel(),
        options=InstrumentationSettings(tracer_provider=redaction_provider, include_content=True),
    )
    with pytest.raises(ModelAPIError, match='got list') as api_err:
        await decode_err_model.generate('Hi.')
    assert 'BASE64_AUDIO_SECRET' not in str(api_err.value)
    err_spans = redaction_exporter.get_finished_spans()
    assert len(err_spans) == 1
    assert 'BASE64_AUDIO_SECRET' not in (err_spans[0].status.description or '')
    for event in err_spans[0].events:
        assert 'BASE64_AUDIO_SECRET' not in str((event.attributes or {}).get('exception.message', ''))

    # Header control characters are rejected before dispatch without echoing the secret value.
    import httpx2

    from pydantic_ai.speech._http import post_speech, request_kwargs

    with pytest.raises(UserError, match='control characters') as ctrl_err:
        request_kwargs({'Authorization': 'Bearer sk-SECRET\n'}, {})
    assert 'sk-SECRET' not in str(ctrl_err.value)
    assert ctrl_err.value.__cause__ is None

    def raise_protocol(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.LocalProtocolError("Illegal header value b'Bearer sk-PROTO-SECRET\\n'", request=request)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(raise_protocol)) as client:
        with pytest.raises(ModelAPIError, match=r'\[redacted\]') as proto_err:
            await post_speech(
                client, 'https://example.com/tts', model_name='m', headers={'X-Ok': '1'}, body={'text': 'hi'}
            )
    assert 'sk-PROTO-SECRET' not in str(proto_err.value)
