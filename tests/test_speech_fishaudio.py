"""Tests for `FishAudioSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import io
import json
import struct
import wave

import httpx2
import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.speech import SpeechAudioChunk, SpeechFinishEvent, SpeechTimestampEvent
from pydantic_ai.speech.fishaudio import FishAudioSpeechModel

from .conftest import RequestCapture

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
]


@pytest.mark.vcr
async def test_fishaudio_generate_wav_repairs_header(fishaudio_api_key: str, request_capture: RequestCapture):
    model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )
    generator = SpeechGenerator(model)

    result = await generator.generate('Hi.', settings={'output_format': 'wav'})

    assert result.output_format == 'wav'
    assert result.audio.media_type == 'audio/wav'
    assert result.sample_rate == 44100
    assert result.duration_seconds is not None and result.duration_seconds > 0
    assert result.usage.details == {'input_utf8_bytes': len(b'Hi.')}
    assert struct.unpack_from('<I', result.audio.data, 4)[0] == len(result.audio.data) - 8
    assert result.audio.data[36:40] == b'data'
    assert struct.unpack_from('<I', result.audio.data, 40)[0] == len(result.audio.data) - 44
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 44100
        assert wav.getnframes() == (len(result.audio.data) - 44) // (wav.getsampwidth() * wav.getnchannels())

    assert request_capture.headers[0]['model'] == 's3-pro'
    assert request_capture.body('/v1/tts')['format'] == 'wav'


@pytest.mark.vcr
async def test_fishaudio_generate_with_timestamps(fishaudio_api_key: str, request_capture: RequestCapture):
    model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )

    result = await model.generate('Hi there.', settings={'output_format': 'mp3', 'timestamps': True})

    assert result.output_format == 'mp3'
    assert result.audio.media_type == 'audio/mpeg'
    assert len(result.audio.data) > 0
    assert [ts.text for ts in result.timestamps] == ['Hi', 'there']
    assert result.provider_details is not None
    assert 'alignment' in result.provider_details
    assert request_capture.headers[0]['model'] == 's3-pro'


@pytest.mark.vcr
async def test_fishaudio_stream_with_timestamps(fishaudio_api_key: str, request_capture: RequestCapture):
    model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )
    generator = SpeechGenerator(model)

    async with generator.generate_stream(
        'Hi there.', settings={'output_format': 'mp3', 'timestamps': True}, retain_audio=True
    ) as stream:
        events = [event async for event in stream.stream_events()]
        result = await stream.get_result()

    assert any(isinstance(e, SpeechAudioChunk) for e in events)
    assert any(isinstance(e, SpeechTimestampEvent) for e in events)
    assert any(isinstance(e, SpeechFinishEvent) for e in events)
    # Cumulative SSE segments must be deduplicated cleanly.
    assert [ts.text for ts in result.timestamps] == ['Hi', 'there']
    assert result.usage.details == {'input_utf8_bytes': len(b'Hi there.')}
    assert request_capture.headers[0]['model'] == 's3-pro'


async def test_fishaudio_validation_errors():
    """Not a VCR test: both invalid settings are rejected before any HTTP request is made."""
    model = FishAudioSpeechModel('s3-pro', provider=FishAudioProvider(api_key='test-key'))

    with pytest.raises(UserError, match='flac'):
        await model.generate('Hi.', settings={'output_format': 'flac'})
    with pytest.raises(UserError, match='model'):
        await model.generate('Hi.', settings={'extra_headers': {'Model': 'drama-3'}})


async def test_fishaudio_extra_body_sample_rate_updates_metadata():
    """Not a VCR test: verifies `extra_body` override precedence and metadata rate without calling the live API."""
    pcm = b'\x00\x00' * 24000  # 1 second at 24 kHz mono 16-bit
    sent_bodies: list[dict[str, object]] = []

    def ok_pcm(request: httpx2.Request) -> httpx2.Response:
        sent_bodies.append(json.loads(request.content))
        return httpx2.Response(200, content=pcm, headers={'content-type': 'audio/pcm'})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(ok_pcm), timeout=30)
    model = FishAudioSpeechModel('s3-pro', provider=FishAudioProvider(api_key='test-key', http_client=client))

    result = await model.generate(
        'Hi.', settings={'output_format': 'pcm', 'sample_rate': 16000, 'extra_body': {'sample_rate': 24000}}
    )

    assert sent_bodies[0]['sample_rate'] == 24000
    assert result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(1.0)
    with wave.open(io.BytesIO(result.to_wav().data), 'rb') as wav:
        assert wav.getframerate() == 24000

    async with model.generate_stream(
        'Hi.', settings={'output_format': 'pcm', 'sample_rate': 16000, 'extra_body': {'sample_rate': 24000}}
    ) as stream:
        assert stream.sample_rate == 24000
    assert sent_bodies[1]['sample_rate'] == 24000

    bad_rate = await model.generate('Hi.', settings={'output_format': 'pcm', 'extra_body': {'sample_rate': -1}})
    assert bad_rate.sample_rate == 44100
