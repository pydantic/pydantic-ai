"""Tests for `ElevenLabsSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import json

import httpx2
import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.speech import SpeechAudioChunk, SpeechFinishEvent, SpeechTimestampEvent
from pydantic_ai.speech.elevenlabs import ElevenLabsSpeechModel, ElevenLabsSpeechSettings

from .conftest import RequestCapture

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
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
    """Not a VCR test: validation fails before any request and cross-chunk merge needs a hand-built NDJSON response."""

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=b'ID3',
            headers={'content-type': 'audio/mpeg', 'character-cost': '1'},
        )

    model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
    )

    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.')
    with pytest.raises(UserError, match='flac'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'flac'})
    with pytest.raises(UserError, match='sample_rate'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'pcm', 'sample_rate': 12345})

    with pytest.warns(UnsupportedSettingWarning, match='`elevenlabs_output_format` takes precedence'):
        settings: ElevenLabsSpeechSettings = {
            'voice': _VOICE_ID,
            'output_format': 'wav',
            'elevenlabs_output_format': 'mp3_22050_32',
        }
        await model.generate('Hi.', settings=settings)

    # Cross-chunk word splitting is merged into a single SpeechTimestamp.
    lines = [
        json.dumps(
            {
                'audio_base64': 'SUQz',
                'alignment': {
                    'characters': ['H', 'e'],
                    'character_start_times_seconds': [0.0, 0.1],
                    'character_end_times_seconds': [0.1, 0.2],
                },
            }
        ),
        json.dumps(
            {
                'audio_base64': '',
                'alignment': {
                    'characters': ['l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd'],
                    'character_start_times_seconds': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    'character_end_times_seconds': [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
                },
            }
        ),
    ]

    def ok_ndjson(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=('\n'.join(lines) + '\n').encode(),
            headers={'content-type': 'application/json', 'character-cost': '11'},
        )

    stream_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_ndjson))
        ),
    )
    generator = SpeechGenerator(stream_model)
    async with generator.generate_stream(
        'Hello world', settings={'voice': _VOICE_ID, 'timestamps': True}, retain_audio=True
    ) as stream:
        result = await stream.get_result()
    assert [ts.text for ts in result.timestamps] == ['Hello', 'world']
