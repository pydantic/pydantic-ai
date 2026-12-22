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
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError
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
            async for _ in events:
                break
        with pytest.raises(UserError, match='already been consumed'):
            async for _ in stream.stream_events():
                pass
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
        calls.append(name)
        raise AssertionError('provider_factory should not be called for unsupported providers')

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
    assert not model.supports_streaming
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        async with model.generate_stream('Hi.'):
            pass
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
        ('audio/ogg; codecs=opus', 'oga'),
        ('audio/pcm; rate=24000', 'pcm'),
        ('audio/L16;codec=pcm;rate=24000', 'pcm'),
        ('audio/l16; rate=24000; channels=1', 'pcm'),
        ('audio/opus', 'opus'),
        ('audio/webm', 'webm'),
        ('audio/mp4', 'm4a'),
        ('audio/x-m4a', 'm4a'),
    ],
)
def test_parameterized_audio_media_types(media_type: str, expected_format: str):
    """Not a VCR test: verifies pure MIME-type parameter stripping and format lookup."""
    assert BinaryAudio(data=b'bytes', media_type=media_type).format == expected_format
    assert BinaryContent(data=b'bytes', media_type=media_type).format == expected_format
    assert AudioUrl(url='https://example.com/a', media_type=media_type).format == expected_format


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

    a = RequestUsage(input_characters=10)
    b = RequestUsage(input_characters=5)
    assert adapter.dump_python(a)['input_characters'] == 10
    assert (a + b).input_characters == 15
    a.incr(b)
    assert a.input_characters == 15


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
    assert 'gen_ai.client.operation.time_to_first_chunk' in sattrs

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
