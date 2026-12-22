"""Tests for `ElevenLabsSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.speech import SpeechAudioChunk, SpeechFinishEvent, SpeechTimestampEvent
from pydantic_ai.speech.elevenlabs import ElevenLabsSpeechModel, ElevenLabsSpeechSettings

from .conftest import RequestCapture

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
    pytest.mark.anyio,
]

_VOICE_ID = 'JBFqnCBsd6RMkjVDRZzb'


@pytest.mark.vcr
async def test_elevenlabs_generate_mp3(elevenlabs_api_key: str, request_capture: RequestCapture):
    model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(api_key=elevenlabs_api_key, http_client=request_capture.client),
    )
    generator = SpeechGenerator(model)

    settings: ElevenLabsSpeechSettings = {'voice': _VOICE_ID, 'elevenlabs_output_format': 'mp3_22050_32'}
    result = await generator.generate('Hi.', settings=settings)

    assert result.output_format == 'mp3'
    assert result.audio.media_type == 'audio/mpeg'
    assert len(result.audio.data) > 0
    assert result.usage.input_characters == 1
    assert result.provider_details is not None
    assert 'history_item_id' in result.provider_details

    assert request_capture.body(f'/v1/text-to-speech/{_VOICE_ID}')['model_id'] == 'eleven_flash_v2_5'


@pytest.mark.vcr
async def test_elevenlabs_generate_with_timestamps(elevenlabs_api_key: str):
    model = ElevenLabsSpeechModel('eleven_flash_v2_5', provider=ElevenLabsProvider(api_key=elevenlabs_api_key))

    settings: ElevenLabsSpeechSettings = {
        'voice': _VOICE_ID,
        'elevenlabs_output_format': 'mp3_22050_32',
        'timestamps': True,
    }
    result = await model.generate('Hi.', settings=settings)

    assert result.output_format == 'mp3'
    assert len(result.audio.data) > 0
    assert [ts.text for ts in result.timestamps] == ['Hi.']
    assert result.timestamps[0].start_ms == 0
    assert result.timestamps[0].duration_ms > 0
    assert result.provider_details is not None
    assert 'alignment' in result.provider_details


@pytest.mark.vcr
async def test_elevenlabs_stream_with_timestamps(elevenlabs_api_key: str):
    model = ElevenLabsSpeechModel('eleven_flash_v2_5', provider=ElevenLabsProvider(api_key=elevenlabs_api_key))
    generator = SpeechGenerator(model)

    settings: ElevenLabsSpeechSettings = {
        'voice': _VOICE_ID,
        'elevenlabs_output_format': 'mp3_22050_32',
        'timestamps': True,
    }
    async with generator.generate_stream('Hi.', settings=settings, retain_audio=True) as stream:
        events = [event async for event in stream.stream_events()]
        result = await stream.get_result()

    assert any(isinstance(e, SpeechAudioChunk) for e in events)
    assert any(isinstance(e, SpeechTimestampEvent) for e in events)
    assert any(isinstance(e, SpeechFinishEvent) for e in events)
    assert [ts.text for ts in result.timestamps] == ['Hi.']
    assert result.usage.input_characters == 1


async def test_elevenlabs_validation_and_format_warnings():
    model = ElevenLabsSpeechModel('eleven_flash_v2_5', provider=ElevenLabsProvider(api_key='test-key'))

    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.')
    with pytest.raises(UserError, match='flac'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'flac'})
    with pytest.raises(UserError, match='sample_rate'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'pcm', 'sample_rate': 12345})

    with pytest.warns(UnsupportedSettingWarning, match='output_format'):
        settings: ElevenLabsSpeechSettings = {
            'voice': _VOICE_ID,
            'output_format': 'wav',
            'elevenlabs_output_format': 'mp3_22050_32',
        }
        model._prepare_request('Hi.', settings)
