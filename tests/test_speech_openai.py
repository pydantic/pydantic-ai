"""Tests for `OpenAISpeechModel` with live-recorded VCR cassettes."""

from __future__ import annotations

import io
import json
import struct
import wave
from decimal import Decimal

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import RequestUsage, SpeechGenerator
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
    assert result.usage == snapshot(RequestUsage(input_tokens=2, output_tokens=27, output_audio_tokens=27))
    assert result.cost().total_price == snapshot(Decimal('0.0003252'))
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
    with pytest.warns(UnsupportedSettingWarning, match='language'):
        await model.generate('Hi.', settings={'voice': 'alloy', 'language': 'pt-BR'})
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        await model.generate('Hi.', settings={'voice': 'alloy', 'timestamps': True})


async def test_openai_edge_cases_and_errors():
    """Not a VCR test: exercises OpenAI adapter validation, SSE parsing, and SDK error mapping with synthetic responses."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
    from pydantic_ai.speech.openai import _parse_sse_body  # pyright: ignore[reportPrivateUsage]

    # Unsupported format & raw transport/status/connection errors.
    def status_500(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={'error': {'message': 'boom', 'type': 'server_error', 'code': 'err'}})

    err_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
    )
    assert err_model.base_url.startswith('https://')
    assert err_model.system == 'openai'
    assert err_model.profile.get('supports_streaming') is True
    assert err_model.profile.get('openai_supports_instructions') is False
    assert err_model.profile.get('openai_supports_sse_stream_format') is False
    mini_model = OpenAISpeechModel(
        'gpt-4o-mini-tts',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
    )
    assert mini_model.profile.get('openai_supports_instructions') is True
    assert mini_model.profile.get('openai_supports_sse_stream_format') is True
    override_model = OpenAISpeechModel(
        'custom-tts',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
        profile={'openai_supports_instructions': True, 'openai_supports_sse_stream_format': True},
    )
    assert override_model.profile.get('openai_supports_instructions') is True
    assert override_model.profile.get('openai_supports_sse_stream_format') is True
    with pytest.raises(UserError, match='output_format'):
        await err_model.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'ogg'})  # type: ignore[typeddict-item]
    with pytest.raises(ModelHTTPError):
        await err_model.generate('Hi.', settings={'voice': 'alloy'})
    with pytest.raises(ModelHTTPError):
        async with err_model.generate_stream('Hi.', settings={'voice': 'alloy'}) as stream:
            _ = [e async for e in stream.stream_events()]  # pragma: no cover

    # httpx2.HTTPStatusError & connection error paths.
    def raise_http_status(request: httpx2.Request) -> httpx2.Response:
        resp = httpx2.Response(429, json={'error': {'message': 'rate'}}, request=request)
        raise httpx2.HTTPStatusError('429', request=request, response=resp)

    http_err_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_http_status))
        ),
    )
    with pytest.raises(ModelHTTPError):
        await http_err_model.generate('Hi.', settings={'voice': 'alloy'})

    def raise_conn(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down', request=request)

    conn_err_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_conn))
        ),
    )
    with pytest.raises(ModelAPIError):
        await conn_err_model.generate('Hi.', settings={'voice': 'alloy'})

    # Non-SSE audio stream for tts-1 and gpt-4o-mini-tts SSE without usage.
    def ok_raw_audio(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b'ID3abc', headers={'content-type': 'audio/mpeg'})

    raw_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_raw_audio))
        ),
    )
    async with raw_model.generate_stream('Hi.', settings={'voice': 'alloy'}) as stream:
        events = [e async for e in stream.stream_events()]
    assert events

    def sse_no_usage(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=b'data: {"type":"speech.audio.delta","audio":"AQID"}\n\ndata: {"type":"speech.audio.done"}\n\ndata: [DONE]\n\n',
            headers={'content-type': 'text/event-stream'},
        )

    mini_model = OpenAISpeechModel(
        'gpt-4o-mini-tts',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(sse_no_usage))
        ),
    )
    res = await mini_model.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'mp3'})
    assert res.usage.unmeasured_requests == 1

    # SSE parser edge cases.
    assert _parse_sse_body('gpt-4o-mini-tts', 'data: {"type":"other"}\ndata: {"type":"speech.audio.delta"}\n') == (
        b'',
        None,
    )
    with pytest.raises(UnexpectedModelBehavior, match='Invalid SSE event'):
        _parse_sse_body('gpt-4o-mini-tts', 'data: {not-json')
    with pytest.raises(UnexpectedModelBehavior, match='Expected JSON object'):
        _parse_sse_body('gpt-4o-mini-tts', 'data: [1, 2]')

    # Provider string resolution, token-billed default usage, empty raw byte chunk, and mid-stream error.
    from collections.abc import AsyncIterator
    from unittest.mock import patch

    prov = OpenAIProvider(
        api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_raw_audio))
    )
    with patch('pydantic_ai.speech.openai.infer_provider', return_value=prov):
        by_name = OpenAISpeechModel('gpt-4o-mini-tts', provider='openai')
    assert by_name._default_usage('Hi.').unmeasured_requests == 1  # pyright: ignore[reportPrivateUsage]

    class _EmptyThenData(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b''
            yield b'ID3'

    def empty_then_data(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=_EmptyThenData(), headers={'content-type': 'audio/mpeg'})

    chunk_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(empty_then_data))
        ),
    )
    async with chunk_model.generate_stream('Hi.', settings={'voice': 'alloy'}) as stream:
        assert [e async for e in stream.stream_events()]

    from openai import APIConnectionError

    class _FailingStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'ID3'
            raise APIConnectionError(request=httpx2.Request('POST', 'https://api.openai.com/v1/audio/speech'))

    def failing_stream(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=_FailingStream(), headers={'content-type': 'audio/mpeg'})

    fail_stream_model = OpenAISpeechModel(
        'tts-1',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(failing_stream))
        ),
    )

    captured_no_done: list[dict[str, object]] = []

    def sse_no_done(request: httpx2.Request) -> httpx2.Response:
        captured_no_done.append(json.loads(request.content))
        return httpx2.Response(
            200,
            content=b'data: {"type":"speech.audio.delta","audio":"AQID"}\n\ndata: [DONE]\n\n',
            headers={'content-type': 'text/event-stream'},
        )

    no_done_model = OpenAISpeechModel(
        'gpt-4o-mini-tts',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(sse_no_done))
        ),
    )
    no_done_settings: OpenAISpeechSettings = {
        'voice': 'alloy',
        'output_format': 'mp3',
        'openai_instructions': 'calm',
    }
    assert (await no_done_model.generate('Hi.', settings=no_done_settings)).usage.unmeasured_requests == 1
    assert captured_no_done[0]['instructions'] == 'calm'
    no_sse_mini = OpenAISpeechModel(
        'gpt-4o-mini-tts',
        provider=OpenAIProvider(
            api_key='test-key',
            http_client=httpx2.AsyncClient(
                transport=httpx2.MockTransport(
                    lambda req: httpx2.Response(200, content=b'ID3', headers={'content-type': 'audio/mpeg'})
                )
            ),
        ),
        profile={'openai_supports_sse_stream_format': False},
    )
    no_sse_res = await no_sse_mini.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'mp3'})
    assert no_sse_res.usage.unmeasured_requests == 1
    assert no_sse_res.usage.input_characters == 0
    with pytest.raises(UnexpectedModelBehavior, match='Invalid SSE event') as sse_err:
        _parse_sse_body('gpt-4o-mini-tts', 'data: {OPENAI_AUDIO_SECRET')
    assert 'OPENAI_AUDIO_SECRET' not in str(sse_err.value)
    assert 'OPENAI_AUDIO_SECRET' not in str(sse_err.value.body)
    with pytest.raises(UnexpectedModelBehavior, match='Expected JSON object SSE event') as sse_type_err:
        _parse_sse_body('gpt-4o-mini-tts', 'data: ["OPENAI_AUDIO_SECRET"]')
    assert 'OPENAI_AUDIO_SECRET' not in str(sse_type_err.value)
    assert 'OPENAI_AUDIO_SECRET' not in str(sse_type_err.value.body)

    class _FakeBytesResp:
        async def iter_lines(self) -> AsyncIterator[str]:
            yield ''  # pragma: no cover

        async def iter_bytes(self) -> AsyncIterator[bytes]:
            yield b''
            yield b'ID3'

    assert [
        e
        async for e in raw_model._iter_stream_events(_FakeBytesResp(), 'Hi.', 'audio')  # pyright: ignore[reportPrivateUsage]
    ]

    with pytest.raises(ModelAPIError):
        async with fail_stream_model.generate_stream('Hi.', settings={'voice': 'alloy'}) as stream:
            _ = [e async for e in stream.stream_events()]


async def test_openai_profile_overrides_and_audio_stream_format():
    """Not a VCR test: verifies `profile=` overrides and `openai_stream_format='audio'` wire body/usage."""
    import json

    captured: list[httpx2.Request] = []

    def ok_mp3(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(200, content=b'ID3', headers={'content-type': 'audio/mpeg'})

    model = OpenAISpeechModel(
        'gpt-4o-mini-tts',
        provider=OpenAIProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_mp3))
        ),
        profile={'supported_output_formats': frozenset({'mp3'}), 'supports_timestamps': True},
    )
    with pytest.raises(UserError, match="\\['mp3'\\]"):
        await model.generate('Hi.', settings={'voice': 'alloy', 'output_format': 'wav'})

    audio_settings: OpenAISpeechSettings = {'voice': 'alloy', 'openai_stream_format': 'audio', 'timestamps': True}
    result = await model.generate('Hi.', settings=audio_settings)
    assert json.loads(captured[0].content)['stream_format'] == 'audio'
    assert result.usage.unmeasured_requests == 1
