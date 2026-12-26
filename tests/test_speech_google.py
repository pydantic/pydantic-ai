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
    generator = SpeechGenerator(model, instrument=True)

    async with generator.generate_stream('Say: Hello there.', settings={'voice': 'Kore'}, retain_audio=True) as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        result = await stream.get_result()

    assert chunks
    assert result.output_format == 'wav'
    assert result.usage.output_tokens > 0
    assert result.model_name == 'gemini-3.8-flash-lite-tts'
    assert result.provider_response_id == 'Yzsqa5iLM_XGxdIPtJOumAs'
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
        'modelVersion': 'gemini-2.5-flash-preview-tts-001',
        'responseId': 'resp-25',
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
    with pytest.warns(UnsupportedSettingWarning, match='language'):
        await model.generate('Say: Hi.', settings={'language': 'pt-BR'})
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        await model.generate('Say: Hi.', settings={'timestamps': True})
    with pytest.raises(UserError, match='cannot set both `voice` and `google_multi_speaker_voices`'):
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

    # Gemini 2.5 defaults to raw PCM when streaming without explicit `output_format`,
    # and late identity fields propagate through `InstrumentedSpeechModel`.
    instrumented = SpeechGenerator(model, instrument=True)
    async with instrumented.generate_stream('Say: Hi.', settings={'voice': 'Kore'}, retain_audio=True) as stream:
        pcm_result = await stream.get_result()
    assert pcm_result.output_format == 'pcm'
    assert pcm_result.audio.media_type == 'audio/pcm'
    assert not pcm_result.audio.data.startswith(b'RIFF')
    assert pcm_result.model_name == 'gemini-2.5-flash-preview-tts-001'
    assert pcm_result.provider_response_id == 'resp-25'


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


async def test_google_edge_cases_and_errors():
    """Not a VCR test: exercises Google adapter error mapping, http_options, and WAV/PCM unwrapping synthetically."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
    from pydantic_ai.speech.google import (
        _convert_stream_chunk,  # pyright: ignore[reportPrivateUsage]
        _extract_audio_bytes,  # pyright: ignore[reportPrivateUsage]
        _normalize_google_audio,  # pyright: ignore[reportPrivateUsage]
    )

    captured_requests: list[httpx2.Request] = []

    def status_500(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(request)
        return httpx2.Response(500, json={'error': {'code': 500, 'message': 'boom', 'status': 'INTERNAL'}})

    err_model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(status_500))
        ),
    )
    assert err_model.base_url.startswith('https://')
    assert err_model.system == 'google'
    assert err_model.profile.get('supports_streaming') is True
    with pytest.raises(ModelHTTPError):
        opts_settings: GoogleSpeechSettings = {
            'voice': 'Kore',
            'google_instructions': 'calm',
            'extra_headers': {'X-Test': '1'},
            'extra_body': {'custom': 1},
            'timeout': 5.0,
        }
        await err_model.generate('Say: Hi.', settings=opts_settings)
    assert len(captured_requests) == 1
    assert json.loads(captured_requests[0].content)['contents'][0]['parts'][0]['text'] == 'calm\n\nSay: Hi.'
    with pytest.raises(UserError, match='string keys') as body_err:
        await err_model.generate('Say: Hi.', settings={'voice': 'Kore', 'extra_body': {1: 'SECRET_VAL'}})
    assert 'SECRET_VAL' not in str(body_err.value)
    with pytest.raises(UserError, match='string keys'):
        await err_model.generate('Say: Hi.', settings={'voice': 'Kore', 'extra_body': ['bad']})
    with pytest.raises(ModelHTTPError):
        async with err_model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}) as stream:
            _ = [event async for event in stream.stream_events()]

    def raise_conn(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down', request=request)

    conn_model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(raise_conn))
        ),
    )
    with pytest.raises(ModelAPIError):
        await conn_model.generate('Say: Hi.', settings={'voice': 'Kore'})

    # _normalize_google_audio & _convert_stream_chunk WAV->PCM unwrapping and empty response guard.
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b'\x00\x00' * 100)
    wav_bytes = buf.getvalue()
    pcm_out, fmt, rate, _ = _normalize_google_audio(wav_bytes, 'audio/wav', 'pcm')
    assert fmt == 'pcm' and rate == 24000 and len(pcm_out) == 200
    chunk_pcm, _ = _convert_stream_chunk(wav_bytes, 'audio/wav', requested_format='pcm', emitted_wav_header=False)
    assert len(chunk_pcm) == 200

    # Non-24 kHz provider WAV unwraps cleanly in streaming; malformed WAV raises UnexpectedModelBehavior (not UserError).
    buf_16k = io.BytesIO()
    with wave.open(buf_16k, 'wb') as wav_16k:
        wav_16k.setnchannels(1)
        wav_16k.setsampwidth(2)
        wav_16k.setframerate(16000)
        wav_16k.writeframes(b'\x00\x00' * 80)
    chunk_16k, _ = _convert_stream_chunk(
        buf_16k.getvalue(), 'audio/wav', requested_format='pcm', emitted_wav_header=False
    )
    assert len(chunk_16k) == 160
    bad_wav = b'RIFF\x00\x00\x00\x00WAVEbad'
    with pytest.raises(UnexpectedModelBehavior, match='invalid WAV audio') as batch_wav_err:
        _normalize_google_audio(bad_wav, 'audio/wav', 'pcm')
    assert 'Resample' not in str(batch_wav_err.value)
    with pytest.raises(UnexpectedModelBehavior, match='invalid WAV audio') as stream_wav_err:
        _convert_stream_chunk(bad_wav, 'audio/wav', requested_format='pcm', emitted_wav_header=False)
    assert 'Resample' not in str(stream_wav_err.value)

    from google.genai.types import GenerateContentResponse

    with pytest.raises(UnexpectedModelBehavior, match='returned no audio data'):
        _extract_audio_bytes('gemini-2.5-flash-preview-tts', GenerateContentResponse(candidates=[]))

    # Provider string resolution, _map_error branches, api_version, multi_speaker without voice, candidate.content=None.
    from unittest.mock import AsyncMock, patch

    from google.auth.exceptions import RefreshError
    from google.genai import Client as GenAIClient, errors as genai_errors
    from google.genai.types import Candidate, HttpOptions

    with patch('pydantic_ai.speech.google.infer_provider', return_value=err_model._provider):  # pyright: ignore[reportPrivateUsage]
        assert GoogleSpeechModel('gemini-2.5-flash-preview-tts', provider='google').system == 'google'

    assert isinstance(err_model._map_error(genai_errors.APIError(200, {})), ModelAPIError)  # pyright: ignore[reportPrivateUsage]
    req = httpx2.Request('POST', 'https://example.com')
    assert isinstance(
        err_model._map_error(httpx2.HTTPStatusError('500', request=req, response=httpx2.Response(500, request=req))),  # pyright: ignore[reportPrivateUsage]
        ModelHTTPError,
    )
    assert isinstance(err_model._map_error(httpx2.ConnectError('down', request=req)), ModelAPIError)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(err_model._map_error(RefreshError('bad creds')), ModelAPIError)  # pyright: ignore[reportPrivateUsage]

    with patch.object(
        err_model._client.aio.models,  # pyright: ignore[reportPrivateUsage]
        'generate_content_stream',
        new=AsyncMock(side_effect=httpx2.ConnectError('down', request=req)),
    ):
        with pytest.raises(ModelAPIError):
            async with err_model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}):
                pass  # pragma: no cover

    ver_client = GenAIClient(api_key='test-key', http_options=HttpOptions(api_version='v1beta'))
    ver_model = GoogleSpeechModel('gemini-2.5-flash-preview-tts', provider=GoogleProvider(client=ver_client))
    ver_settings: GoogleSpeechSettings = {'google_multi_speaker_voices': {'Alice': 'Kore'}}
    with patch('pydantic_ai.speech.google.caller_api_version', return_value='v1beta'):
        assert ver_model._prepare_request('Hi.', ver_settings)[1].get('http_options') == {'api_version': 'v1beta'}  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(UnexpectedModelBehavior, match='returned no audio data'):
        _extract_audio_bytes('gemini-2.5-flash-preview-tts', GenerateContentResponse(candidates=[Candidate()]))


async def test_google_stream_closes_provider_stream_on_early_exit():
    """Not a VCR test: verifies `generate_stream` closes the provider stream on early break and uniterated exit."""
    from unittest.mock import AsyncMock, patch

    from google.genai.types import Blob, Candidate, Content, GenerateContentResponse, Part

    closed_count = 0
    chunk = GenerateContentResponse(
        candidates=[
            Candidate(
                content=Content(
                    parts=[Part(inline_data=Blob(mime_type='audio/L16;codec=pcm;rate=24000', data=b'\x00\x00' * 120))]
                )
            )
        ]
    )

    async def fake_stream():
        nonlocal closed_count
        try:
            yield chunk
        finally:
            closed_count += 1

    model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(api_key='test-key'),
    )
    with patch.object(
        model._client.aio.models,  # pyright: ignore[reportPrivateUsage]
        'generate_content_stream',
        new=AsyncMock(return_value=fake_stream()),
    ):
        async with model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}) as stream:
            await anext(stream.stream_events())

    assert closed_count == 1

    uniterated = fake_stream()
    with patch.object(
        model._client.aio.models,  # pyright: ignore[reportPrivateUsage]
        'generate_content_stream',
        new=AsyncMock(return_value=uniterated),
    ):
        async with model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}):
            pass

    with pytest.raises(StopAsyncIteration):
        await uniterated.asend(None)

    class PlainAsyncIterator:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> PlainAsyncIterator:
            return self

        async def __anext__(self) -> GenerateContentResponse:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return chunk

    with patch.object(
        model._client.aio.models,  # pyright: ignore[reportPrivateUsage]
        'generate_content_stream',
        new=AsyncMock(return_value=PlainAsyncIterator()),
    ):
        async with model.generate_stream('Say: Hi.', settings={'voice': 'Kore'}) as stream:
            assert [event async for event in stream.stream_events()]


async def test_google_profile_overrides_and_multi_speaker_payload():
    """Not a VCR test: verifies `profile=` overrides and `google_multi_speaker_voices` wire payload."""
    captured: list[httpx2.Request] = []
    pcm_b64 = base64.b64encode(b'\x00\x00' * 120).decode()
    body = {
        'candidates': [
            {'content': {'parts': [{'inlineData': {'mimeType': 'audio/L16;codec=pcm;rate=24000', 'data': pcm_b64}}]}}
        ]
    }

    def ok_google(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(200, json=body)

    model = GoogleSpeechModel(
        'gemini-2.5-flash-preview-tts',
        provider=GoogleProvider(
            api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_google))
        ),
        profile={
            'supported_output_formats': frozenset({'pcm'}),
            'supports_timestamps': True,
            'google_default_stream_output_format': 'wav',
        },
    )
    with pytest.raises(UserError, match="\\['pcm'\\]"):
        await model.generate('Hi.', settings={'voice': 'Kore', 'output_format': 'wav'})

    ms_settings: GoogleSpeechSettings = {
        'google_multi_speaker_voices': {'Alice': 'Kore', 'Bob': 'Puck'},
        'google_instructions': 'calm',
        'timestamps': True,
    }
    await model.generate('Hello.', settings=ms_settings)

    payload = json.loads(captured[0].content)
    assert payload['contents'][0]['parts'][0]['text'] == 'calm\n\nHello.'
    assert payload['generationConfig']['speechConfig'] == {
        'multi_speaker_voice_config': {
            'speaker_voice_configs': [
                {'speaker': 'Alice', 'voice_config': {'prebuilt_voice_config': {'voice_name': 'Kore'}}},
                {'speaker': 'Bob', 'voice_config': {'prebuilt_voice_config': {'voice_name': 'Puck'}}},
            ]
        }
    }


async def test_google_stream_unwraps_subsequent_wav_chunks():
    """Not a VCR test: verifies multi-chunk WAV-wrapped streams keep a single RIFF header and combined PCM."""
    from pydantic_ai.speech._audio import pcm_to_wav

    pcm1 = b'\x01\x00' * 120
    pcm2 = b'\x02\x00' * 120
    wav1_b64 = base64.b64encode(pcm_to_wav(pcm1, 24000)).decode()
    wav2_b64 = base64.b64encode(pcm_to_wav(pcm2, 24000)).decode()

    def sse_event(b64: str) -> str:
        body: dict[str, object] = {
            'candidates': [{'content': {'parts': [{'inlineData': {'mimeType': 'audio/l16; rate=24000', 'data': b64}}]}}]
        }
        return f'data: {json.dumps(body)}\n\n'

    def stream_wav_chunks(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=(sse_event(wav1_b64) + sse_event(wav2_b64)).encode(),
            headers={'content-type': 'text/event-stream'},
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(stream_wav_chunks), timeout=30)
    model = GoogleSpeechModel(
        'gemini-3.1-flash-tts-preview',
        provider=GoogleProvider(api_key='test-key', http_client=client),
    )
    generator = SpeechGenerator(model)
    async with generator.generate_stream(
        'Say: Hi.', settings={'voice': 'Kore', 'output_format': 'wav'}, retain_audio=True
    ) as stream:
        chunks = [chunk async for chunk in stream.stream_audio()]
        result = await stream.get_result()

    joined = b''.join(chunks)
    assert joined.count(b'RIFF') == 1
    assert result.output_format == 'wav'
    assert result.audio.data.count(b'RIFF') == 1
    with wave.open(io.BytesIO(result.audio.data), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 240
        assert wav.readframes(wav.getnframes()) == pcm1 + pcm2
