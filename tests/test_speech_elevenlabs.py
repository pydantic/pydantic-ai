"""Tests for `ElevenLabsSpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import json

import httpx2
import pytest

from pydantic_ai import SpeechGenerator
from pydantic_ai.exceptions import UserError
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
    assert 'alignment' not in result.provider_details
    assert 'normalized_alignment' not in result.provider_details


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


async def test_elevenlabs_validation_and_cross_chunk_timestamps():
    """Not a VCR test: validation fails before any request and cross-chunk merge needs a hand-built NDJSON response."""
    model = ElevenLabsSpeechModel('eleven_flash_v2_5', provider=ElevenLabsProvider(api_key='test-key'))

    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.')
    with pytest.raises(UserError, match='flac'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'flac'})
    with pytest.raises(UserError, match='sample_rate'):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'pcm', 'sample_rate': 12345})

    with pytest.raises(UserError, match='cannot set both `output_format` and `elevenlabs_output_format`'):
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


async def test_elevenlabs_edge_cases_and_errors():
    """Not a VCR test: exercises ElevenLabs settings, error mapping, and alignment edge paths with synthetic responses."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
    from pydantic_ai.providers.fishaudio import FishAudioProvider
    from pydantic_ai.speech._http import parse_json_object
    from pydantic_ai.speech.elevenlabs import (
        _CharWordAccumulator,  # pyright: ignore[reportPrivateUsage]
        _decode_elevenlabs_response,  # pyright: ignore[reportPrivateUsage]
        _media_type_for_spec,  # pyright: ignore[reportPrivateUsage]
        _usage_from_headers,  # pyright: ignore[reportPrivateUsage]
    )

    with pytest.raises(UserError, match='ElevenLabsProvider'):
        ElevenLabsSpeechModel('eleven_flash_v2_5', provider=FishAudioProvider(api_key='k'))  # type: ignore[arg-type]

    captured_requests: list[httpx2.Request] = []

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(request)
        return httpx2.Response(
            200,
            content=b'ID3',
            headers={'content-type': 'audio/mpeg', 'character-cost': 'not-an-int', 'history-item-id': 'h1'},
        )

    model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
    )
    assert model.base_url.startswith('https://')
    assert model.system == 'elevenlabs'
    assert model.profile.get('supports_streaming') is True
    settings: ElevenLabsSpeechSettings = {
        'voice': _VOICE_ID,
        'language': 'en',
        'speed': 1.1,
        'output_format': 'pcm',
        'sample_rate': 24000,
        'timeout': 5.0,
        'elevenlabs_stability': 0.5,
        'elevenlabs_similarity_boost': 0.7,
        'elevenlabs_style': 0.2,
        'elevenlabs_use_speaker_boost': True,
        'elevenlabs_previous_text': 'prev',
        'elevenlabs_next_text': 'next',
        'elevenlabs_seed': 42,
        'elevenlabs_apply_text_normalization': 'on',
        'elevenlabs_previous_request_ids': ['r1'],
        'elevenlabs_next_request_ids': ['r2'],
        'extra_body': {'optimize_streaming_latency': 1},
    }
    res = await model.generate('Hi.', settings=settings)
    assert res.usage.input_characters == len('Hi.')
    assert res.provider_details == {'history_item_id': 'h1'}
    assert len(captured_requests) == 1
    assert captured_requests[0].url.params['output_format'] == 'pcm_24000'
    assert json.loads(captured_requests[0].content) == {
        'text': 'Hi.',
        'model_id': 'eleven_flash_v2_5',
        'language_code': 'en',
        'voice_settings': {
            'speed': 1.1,
            'stability': 0.5,
            'similarity_boost': 0.7,
            'style': 0.2,
            'use_speaker_boost': True,
        },
        'previous_text': 'prev',
        'next_text': 'next',
        'previous_request_ids': ['r1'],
        'next_request_ids': ['r2'],
        'seed': 42,
        'apply_text_normalization': 'on',
        'optimize_streaming_latency': 1,
    }

    await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'pcm', 'sample_rate': 48000})
    assert captured_requests[-1].url.params['output_format'] == 'pcm_48000'

    async with model.generate_stream('Hi.', settings={'voice': _VOICE_ID, 'timeout': 5.0}) as stream:
        assert [e async for e in stream.stream_events()]

    with pytest.raises(UserError, match='cannot set both `sample_rate` and `elevenlabs_output_format`'):
        override_settings: ElevenLabsSpeechSettings = {
            'voice': _VOICE_ID,
            'sample_rate': 24000,
            'elevenlabs_output_format': 'ulaw_8000',
        }
        await model.generate('Hi.', settings=override_settings)

    assert _media_type_for_spec('ulaw', 'ulaw_8000') == 'audio/basic'
    assert _media_type_for_spec('alaw', 'alaw_8000') == 'audio/x-alaw-basic'
    assert _media_type_for_spec('opus', 'opus_48000_64') == 'audio/opus'
    assert _media_type_for_spec('custom', 'custom_123') == 'audio/custom'
    assert _usage_from_headers({}, 'abc').input_characters == 3

    with pytest.raises(UnexpectedModelBehavior, match='Invalid JSON'):
        parse_json_object('eleven_flash_v2_5', '{bad')
    with pytest.raises(UnexpectedModelBehavior, match='Expected a JSON object'):
        parse_json_object('eleven_flash_v2_5', '[]')
    with pytest.raises(UnexpectedModelBehavior, match='missing `audio_base64`') as el_err:
        _decode_elevenlabs_response(
            'eleven_flash_v2_5', b'', '{"audio_secret":"AAA_SECRET"}', {}, wants_timestamps=True
        )
    assert 'AAA_SECRET' not in str(el_err.value)
    assert 'AAA_SECRET' not in str(el_err.value.body)

    acc = _CharWordAccumulator()
    assert acc.feed({'characters': 'bad'}) == []
    assert (
        acc.feed(
            {
                'characters': ['a', 'b'],
                'character_start_times_seconds': [0.0, 0.1],
                'character_end_times_seconds': [0.1, 0.2],
            }
        )
        == []
    )
    assert [w.text for w in acc.flush()] == ['ab']

    # Transport & HTTP status error mapping for both generate() and generate_stream().
    def status_500(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, text='server error')

    err_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
    )
    with pytest.raises(ModelHTTPError):
        await err_model.generate('Hi.', settings={'voice': _VOICE_ID})
    with pytest.raises(ModelHTTPError):
        async with err_model.generate_stream('Hi.', settings={'voice': _VOICE_ID}):
            pass  # pragma: no cover

    def raise_conn(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down', request=request)

    conn_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_conn))
        ),
    )
    with pytest.raises(ModelAPIError):
        await conn_model.generate('Hi.', settings={'voice': _VOICE_ID})
    with pytest.raises(ModelAPIError):
        async with conn_model.generate_stream('Hi.', settings={'voice': _VOICE_ID}):
            pass  # pragma: no cover

    # String provider resolution, HTTPStatusError direct raise, alignment=None, empty flush, blank NDJSON line, mid-stream error.
    from collections.abc import AsyncIterator
    from unittest.mock import patch

    with patch('pydantic_ai.speech.elevenlabs.infer_provider', return_value=model._provider):  # pyright: ignore[reportPrivateUsage]
        assert ElevenLabsSpeechModel('eleven_flash_v2_5', provider='elevenlabs').system == 'elevenlabs'
    assert (
        _decode_elevenlabs_response('eleven_flash_v2_5', b'', '{"audio_base64":"AA=="}', {}, wants_timestamps=True)[1]
        == []
    )
    assert acc.flush() == []

    def raise_http_status(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('500', request=request, response=httpx2.Response(500, text='err', request=request))

    hs_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_http_status))
        ),
    )
    with pytest.raises(ModelHTTPError):
        await hs_model.generate('Hi.', settings={'voice': _VOICE_ID})
    with pytest.raises(ModelHTTPError):
        async with hs_model.generate_stream('Hi.', settings={'voice': _VOICE_ID}):
            pass  # pragma: no cover

    def ndjson_no_tail(request: httpx2.Request) -> httpx2.Response:
        body = (
            '\n'
            + json.dumps(
                {
                    'audio_base64': '',
                    'alignment': {
                        'characters': ['a', ' '],
                        'character_start_times_seconds': [0.0, 0.1],
                        'character_end_times_seconds': [0.1, 0.2],
                    },
                }
            )
            + '\n'
        )
        return httpx2.Response(200, content=body.encode(), headers={'content-type': 'application/json'})

    nt_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ndjson_no_tail))
        ),
    )
    async with nt_model.generate_stream('a ', settings={'voice': _VOICE_ID, 'timestamps': True}) as stream:
        assert [e async for e in stream.stream_events()]

    class _EmptyThenFail(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b''
            raise httpx2.ReadError('cut')

    def empty_then_fail(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=_EmptyThenFail(), headers={'content-type': 'audio/mpeg'})

    fail_model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(empty_then_fail))
        ),
    )
    from pydantic_ai.speech._http import iter_speech_events
    from pydantic_ai.usage import RequestUsage

    class _FakeELResp:
        @property
        def status_code(self) -> int:  # pragma: no cover
            return 200

        @property
        def headers(self) -> dict[str, str]:  # pragma: no cover
            return {}

        async def aread(self) -> bytes:  # pragma: no cover
            return b''

        def aiter_lines(self) -> AsyncIterator[str]:  # pragma: no cover
            async def _gen() -> AsyncIterator[str]:
                yield ''

            return _gen()

        def aiter_bytes(self) -> AsyncIterator[bytes]:
            async def _gen() -> AsyncIterator[bytes]:
                yield b''
                yield b'ID3'

            return _gen()

    assert [e async for e in iter_speech_events('eleven_flash_v2_5', _FakeELResp(), usage=RequestUsage())]

    with pytest.raises(ModelAPIError):
        async with fail_model.generate_stream('Hi.', settings={'voice': _VOICE_ID}) as stream:
            _ = [e async for e in stream.stream_events()]


async def test_elevenlabs_voice_path_encoding_and_profile_overrides():
    """Not a VCR test: verifies `voice` is percent-encoded in URLs and `profile=` overrides gate formats/timestamps."""
    captured_urls: list[str] = []

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        captured_urls.append(request.url.raw_path.decode())
        return httpx2.Response(200, content=b'ID3', headers={'content-type': 'audio/mpeg'})

    model = ElevenLabsSpeechModel(
        'eleven_flash_v2_5',
        provider=ElevenLabsProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
        profile={'supported_output_formats': frozenset({'mp3'}), 'supports_timestamps': False},
    )
    with pytest.raises(UserError, match="\\['mp3'\\]"):
        await model.generate('Hi.', settings={'voice': _VOICE_ID, 'output_format': 'wav'})
    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.', settings={'voice': '.'})
    with pytest.raises(UserError, match='voice'):
        await model.generate('Hi.', settings={'voice': '..'})

    tricky_voice = '../../v1/voices/add?foo=1#bar'
    with pytest.warns(UserWarning, match='timestamps'):
        await model.generate('Hi.', settings={'voice': tricky_voice, 'timestamps': True})
    async with model.generate_stream('Hi.', settings={'voice': tricky_voice, 'timestamps': False}) as stream:
        _ = [e async for e in stream.stream_events()]

    expected_voice = '..%2F..%2Fv1%2Fvoices%2Fadd%3Ffoo%3D1%23bar'
    assert captured_urls[0].startswith(f'/v1/text-to-speech/{expected_voice}?')
    assert captured_urls[1].startswith(f'/v1/text-to-speech/{expected_voice}/stream?')
