"""Tests for `GoogleSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import io
import wave

import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.speech.google import GoogleSpeechModel, GoogleSpeechSettings

from .conftest import try_import

with try_import() as google_imports_successful:
    from google import genai  # noqa: F401

pytestmark = [
    pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
    pytest.mark.anyio,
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


async def test_google_validation_and_warnings():
    model = GoogleSpeechModel('gemini-3.8-flash-tts', provider=GoogleProvider(api_key='test-key'))

    with pytest.raises(UserError, match='pcm'):
        await model.generate('Say: Hi.', settings={'output_format': 'mp3'})
    with pytest.raises(UserError, match='24000'):
        await model.generate('Say: Hi.', settings={'sample_rate': 16000})

    with pytest.warns(UnsupportedSettingWarning, match='speed'):
        model._prepare_request('Say: Hi.', {'speed': 1.2})
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        model._prepare_request('Say: Hi.', {'timestamps': True})
    with pytest.warns(UnsupportedSettingWarning, match='voice'):
        settings: GoogleSpeechSettings = {
            'voice': 'Kore',
            'google_multi_speaker_voices': {'Alice': 'Kore', 'Bob': 'Puck'},
        }
        model._prepare_request('Say: Hi.', settings)
