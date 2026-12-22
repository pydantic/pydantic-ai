"""Tests for `GoogleSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import base64
import io
import json
import wave

import httpx2
import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UnexpectedModelBehavior, UnsupportedSettingWarning, UserError

from .conftest import try_import

with try_import() as google_imports_successful:
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.speech.google import GoogleSpeechModel, GoogleSpeechSettings

pytestmark = [
    pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


@pytest.mark.vcr
async def test_google_gemini_25_flash_tts_pcm(gemini_api_key: str):
    model = GoogleSpeechModel('gemini-2.5-flash-preview-tts', provider=GoogleProvider(api_key=gemini_api_key))
    generator = SpeechGenerator(model)

    result = await generator.generate('Say: Hello there.', settings={'voice': 'Kore'})

    assert result.output_format == 'pcm'
    assert result.audio.media_type == 'audio/pcm'
    assert result.sample_rate == 24000
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    wav_audio = result.to_wav()
    with wave.open(io.BytesIO(wav_audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0


@pytest.mark.vcr
async def test_google_gemini_31_flash_tts_wrapped_wav(gemini_api_key: str):
    model = GoogleSpeechModel('gemini-3.1-flash-tts-preview', provider=GoogleProvider(api_key=gemini_api_key))

    result = await model.generate('Say: Hi.', settings={'voice': 'Kore', 'output_format': 'wav'})

    assert result.output_format == 'wav'
    assert result.audio.media_type == 'audio/wav'
    assert result.sample_rate == 24000
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0


@pytest.mark.vcr
async def test_google_gemini_38_flash_tts_native_wav(gemini_api_key: str):
    model = GoogleSpeechModel('gemini-3.8-flash-lite-tts', provider=GoogleProvider(api_key=gemini_api_key))

    result = await model.generate('Say: Hello there.', settings={'voice': 'Kore'})

    assert result.output_format == 'wav'
    assert result.audio.media_type == 'audio/wav'
    assert result.sample_rate == 24000
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_response_id is not None


@pytest.mark.vcr
async def test_google_gemini_38_flash_tts_stream(gemini_api_key: str):
    model = GoogleSpeechModel('gemini-3.8-flash-lite-tts', provider=GoogleProvider(api_key=gemini_api_key))
    generator = SpeechGenerator(model)

    async with generator.generate_stream('Say: Hello there.', settings={'voice': 'Kore'}, retain_audio=True) as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        result = await stream.get_result()

    assert chunks
    assert result.output_format == 'wav'
    assert result.usage.output_tokens > 0
    assert result.audio.data[:4] == b'RIFF'
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == (len(result.audio.data) - 44) // (wav.getsampwidth() * wav.getnchannels())


async def test_google_validation_and_warnings():
    """Not a VCR test: invalid settings fail before any request and the WAV-stream check needs a hand-built SSE body."""
    pcm_b64 = base64.b64encode(b'\x00\x00' * 240).decode()
    body = {
        'candidates': [
            {'content': {'parts': [{'inlineData': {'mimeType': 'audio/L16;codec=pcm;rate=24000', 'data': pcm_b64}}]}}
        ],
        'usageMetadata': {'promptTokenCount': 2, 'candidatesTokenCount': 5, 'totalTokenCount': 7},
    }

    def ok_google(request: httpx2.Request) -> httpx2.Response:
        if 'streamGenerateContent' in str(request.url):
            event = f'data: {json.dumps(body)}\n\n'
            return httpx2.Response(
                200,
                content=(event + event).encode(),
                headers={'content-type': 'text/event-stream'},
            )
        return httpx2.Response(200, json=body)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(ok_google), timeout=30)
    model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(api_key='test-key', http_client=client),
    )

    with pytest.raises(UserError, match='pcm'):
        await model.generate('Say: Hi.', settings={'output_format': 'mp3'})
    with pytest.raises(UserError, match='24000'):
        await model.generate('Say: Hi.', settings={'sample_rate': 16000})

    with pytest.warns(UnsupportedSettingWarning, match='speed'):
        await model.generate('Say: Hi.', settings={'speed': 1.2})
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        await model.generate('Say: Hi.', settings={'timestamps': True})
    with pytest.warns(UnsupportedSettingWarning, match='`google_multi_speaker_voices` takes precedence'):
        settings: GoogleSpeechSettings = {
            'voice': 'Kore',
            'google_multi_speaker_voices': {'Alice': 'Kore', 'Bob': 'Puck'},
        }
        await model.generate('Say: Hi.', settings=settings)

    # Streaming raw PCM with output_format='wav' produces valid WAV bytes.
    generator = SpeechGenerator(model)
    async with generator.generate_stream(
        'Say: Hi.', settings={'voice': 'Kore', 'output_format': 'wav'}, retain_audio=True
    ) as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        result = await stream.get_result()
    assert b''.join(chunks)[:4] == b'RIFF'
    assert result.output_format == 'wav'
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 480


async def test_google_stream_empty_audio_raises():
    """Not a VCR test: simulates an empty SSE response with no inline audio to exercise the empty-stream guard."""

    def empty_stream(request: httpx2.Request) -> httpx2.Response:
        body: dict[str, object] = {'candidates': [{'content': {'parts': []}}]}
        return httpx2.Response(
            200,
            content=f'data: {json.dumps(body)}\n\n'.encode(),
            headers={'content-type': 'text/event-stream'},
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(empty_stream), timeout=30)
    model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(api_key='test-key', http_client=client),
    )

    async with model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}) as stream:
        with pytest.raises(UnexpectedModelBehavior, match='returned no audio data'):
            _ = [event async for event in stream.stream_events()]
