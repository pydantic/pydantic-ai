"""Tests for `OpenAISpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import io
import struct
import wave

import httpx2
import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError

from .conftest import RequestCapture, try_import

with try_import() as openai_imports_successful:
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.speech.openai import OpenAISpeechModel, OpenAISpeechSettings

pytestmark = [
    pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


@pytest.mark.vcr
async def test_openai_gpt4o_mini_tts_sse_default(openai_api_key: str, request_capture: RequestCapture):
    model = OpenAISpeechModel(
        'gpt-4o-mini-tts', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
    generator = SpeechGenerator(model)

    result = await generator.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'wav'})

    assert result.output_format == 'wav'
    assert result.audio.media_type == 'audio/wav'
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.cost().total_price > 0
    assert result.duration_seconds is not None and result.duration_seconds > 0
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0

    body = request_capture.body('/audio/speech')
    assert body['stream_format'] == 'sse'
    assert body['voice'] == 'alloy'
    assert body['response_format'] == 'wav'


@pytest.mark.vcr
async def test_openai_tts1_wav_repairs_header_and_counts_chars(openai_api_key: str, request_capture: RequestCapture):
    model = OpenAISpeechModel(
        'tts-1', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )

    result = await model.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'wav'})

    assert result.output_format == 'wav'
    assert result.usage.input_characters == len('Hi.')
    assert result.cost().total_price > 0
    assert struct.unpack_from('<I', result.audio.data, 4)[0] == len(result.audio.data) - 8
    assert result.audio.data[36:40] == b'data'
    assert struct.unpack_from('<I', result.audio.data, 40)[0] == len(result.audio.data) - 44
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == (len(result.audio.data) - 44) // (wav.getsampwidth() * wav.getnchannels())

    body = request_capture.body('/audio/speech')
    assert 'stream_format' not in body


@pytest.mark.vcr
async def test_openai_gpt4o_mini_tts_stream_sse(openai_api_key: str):
    model = OpenAISpeechModel('gpt-4o-mini-tts', provider=OpenAIProvider(api_key=openai_api_key))
    generator = SpeechGenerator(model)

    async with generator.generate_stream(
        'Hi.', settings={'voice': 'alloy', 'output_format': 'wav'}, retain_audio=True
    ) as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        result = await stream.get_result()

    assert chunks
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0


async def test_openai_validation_errors_and_warnings():
    """Not a VCR test: pre-request validation never hits the wire and warning cases use a synthetic transport response."""

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'ID3', headers={'content-type': 'audio/mpeg'})

    model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
    )

    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.')
    with pytest.raises(UserError, match='24000'):
        await model.generate('Hi.', settings={'voice': 'alloy', 'sample_rate': 16000})
    with pytest.raises(UserError, match='sse'):
        settings: OpenAISpeechSettings = {'voice': 'alloy', 'openai_stream_format': 'sse'}
        await model.generate('Hi.', settings=settings)

    with pytest.warns(UnsupportedSettingWarning, match='openai_instructions'):
        instructions_settings: OpenAISpeechSettings = {'voice': 'alloy', 'openai_instructions': 'calm'}
        await model.generate('Hi.', settings=instructions_settings)
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        await model.generate('Hi.', settings={'voice': 'alloy', 'timestamps': True})
