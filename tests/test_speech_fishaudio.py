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


async def test_fishaudio_edge_cases_and_errors():
    """Not a VCR test: exercises Fish Audio options, error mapping, and incremental SSE segment slicing locally."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
    from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
    from pydantic_ai.speech._http import parse_json_object
    from pydantic_ai.speech.fishaudio import (
        FishAudioSpeechSettings,
        _decode_fish_response,  # pyright: ignore[reportPrivateUsage]
        _extract_new_sse_words,  # pyright: ignore[reportPrivateUsage]
        _map_word_segments,  # pyright: ignore[reportPrivateUsage]
    )

    with pytest.raises(UserError, match='FishAudioProvider'):
        FishAudioSpeechModel('s3-pro', provider=ElevenLabsProvider(api_key='k'))  # type: ignore[arg-type]

    captured_requests: list[httpx2.Request] = []

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(request)
        return httpx2.Response(200, content=b'ID3', headers={'content-type': 'audio/mpeg'})

    model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
    )
    assert model.base_url.startswith('https://')
    assert model.profile.get('supports_streaming') is True
    settings: FishAudioSpeechSettings = {
        'voice': 'ref-1',
        'language': 'en',
        'speed': 1.1,
        'timeout': 5.0,
        'fishaudio_volume': 0,
        'fishaudio_temperature': 0.7,
        'fishaudio_top_p': 0.9,
        'fishaudio_latency': 'low',
        'fishaudio_chunk_length': 200,
        'fishaudio_normalize': True,
        'fishaudio_mp3_bitrate': 128,
        'fishaudio_opus_bitrate': 64,
        'fishaudio_pronunciation_dictionary': {'API': 'A P I'},
        'extra_headers': {'X-Test': '1'},
    }
    assert (await model.generate('Hi.', settings=settings)).output_format == 'mp3'
    assert captured_requests[0].headers['authorization'] == 'Bearer test-key'
    assert captured_requests[0].headers['model'] == 's3-pro'
    assert captured_requests[0].headers['x-test'] == '1'
    assert json.loads(captured_requests[0].content) == {
        'text': 'Hi.',
        'format': 'mp3',
        'reference_id': 'ref-1',
        'language': 'en',
        'prosody': {'speed': 1.1, 'volume': 0},
        'temperature': 0.7,
        'top_p': 0.9,
        'latency': 'low',
        'chunk_length': 200,
        'normalize': True,
        'mp3_bitrate': 128,
        'opus_bitrate': 64,
        'pronunciation_dictionary': {'API': 'A P I'},
    }
    async with model.generate_stream('Hi.', settings={'output_format': 'mp3'}) as stream:
        assert [e async for e in stream.stream_events()]

    restricted_fish = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
        profile={'supported_output_formats': frozenset({'mp3'}), 'supports_timestamps': False},
    )
    with pytest.raises(UserError, match="\\['mp3'\\]"):
        await restricted_fish.generate('Hi.', settings={'output_format': 'wav'})
    with pytest.warns(UserWarning, match='timestamps'):
        await restricted_fish.generate('Hi.', settings={'timestamps': True})

    with pytest.raises(ModelAPIError, match='Invalid JSON'):
        parse_json_object('s3-pro', '{bad')
    with pytest.raises(ModelAPIError, match='Expected a JSON object'):
        parse_json_object('s3-pro', '[]')
    with pytest.raises(UnexpectedModelBehavior, match='missing `audio_base64`') as fish_err:
        _decode_fish_response('s3-pro', b'', '{"audio_secret":"FISH_SECRET"}', wants_timestamps=True)
    assert 'FISH_SECRET' not in str(fish_err.value)
    assert 'FISH_SECRET' not in str(fish_err.value.body)

    assert _map_word_segments('bad') == []
    assert _map_word_segments(['skip', {'text': 1}, {'text': 'ok', 'start': 0.0, 'end': 0.2}])
    seen: dict[int, int] = {}
    assert _extract_new_sse_words({}, seen) == []
    assert _extract_new_sse_words({'alignment': {'segments': 'bad'}}, seen) == []
    first = _extract_new_sse_words(
        {'chunk_seq': 1, 'alignment': {'segments': [{'text': 'a', 'start': 0.0, 'end': 0.1}]}}, seen
    )
    assert [w.text for w in first] == ['a']
    # Same cumulative length yields nothing; new tail only maps the added segment.
    assert (
        _extract_new_sse_words(
            {'chunk_seq': 1, 'alignment': {'segments': [{'text': 'a', 'start': 0.0, 'end': 0.1}]}}, seen
        )
        == []
    )
    second = _extract_new_sse_words(
        {
            'chunk_seq': 1,
            'chunk_audio_offset_sec': 1.0,
            'alignment': {
                'segments': [
                    {'bad': True},  # skipped without crashing; only tail segment is mapped
                    {'text': 'b', 'start': 0.1, 'end': 0.2},
                ]
            },
        },
        seen,
    )
    assert [w.text for w in second] == ['b']
    assert second[0].start_ms == 1100

    # Status & transport error paths.
    def status_500(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, text='boom')

    err_model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
    )
    with pytest.raises(ModelHTTPError):
        await err_model.generate('Hi.')
    with pytest.raises(ModelHTTPError):
        async with err_model.generate_stream('Hi.'):
            pass  # pragma: no cover

    def raise_conn(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down', request=request)

    conn_model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_conn))
        ),
    )
    with pytest.raises(ModelAPIError):
        await conn_model.generate('Hi.')
    with pytest.raises(ModelAPIError):
        async with conn_model.generate_stream('Hi.'):
            pass  # pragma: no cover

    # String provider resolution, direct HTTPStatusError, alignment=None, empty SSE audio_base64, empty byte chunk & mid-stream error.
    from collections.abc import AsyncIterator
    from unittest.mock import patch

    with patch('pydantic_ai.speech.fishaudio.infer_provider', return_value=model._provider):  # pyright: ignore[reportPrivateUsage]
        assert FishAudioSpeechModel('s3-pro', provider='fishaudio').system == 'fishaudio'
    assert _decode_fish_response('s3-pro', b'', '{"audio_base64":"AA=="}', wants_timestamps=True)[1] == []

    def raise_http_status(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('500', request=request, response=httpx2.Response(500, text='err', request=request))

    hs_model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_http_status))
        ),
    )
    with pytest.raises(ModelHTTPError):
        await hs_model.generate('Hi.')
    with pytest.raises(ModelHTTPError):
        async with hs_model.generate_stream('Hi.'):
            pass  # pragma: no cover

    def sse_empty_audio(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, content=b'data: {"audio_base64":""}\n\n', headers={'content-type': 'text/event-stream'}
        )

    se_model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(sse_empty_audio))
        ),
    )
    async with se_model.generate_stream('Hi.', settings={'timestamps': True}) as stream:
        assert [e async for e in stream.stream_events()]

    class _EmptyThenFail(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b''
            raise httpx2.ReadError('cut')

    def empty_then_fail(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=_EmptyThenFail(), headers={'content-type': 'audio/mpeg'})

    fail_model = FishAudioSpeechModel(
        's3-pro',
        provider=FishAudioProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(empty_then_fail))
        ),
    )
    from pydantic_ai.speech._http import iter_speech_events
    from pydantic_ai.usage import RequestUsage

    class _FakeFishResp:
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

    assert [e async for e in iter_speech_events('s3-pro', _FakeFishResp(), usage=RequestUsage())]

    with pytest.raises(ModelAPIError):
        async with fail_model.generate_stream('Hi.') as stream:
            _ = [e async for e in stream.stream_events()]
