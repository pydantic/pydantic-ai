"""Tests for multi-provider transcription adapters (Mistral, Groq, ElevenLabs, Deepgram, AssemblyAI, Google Cloud)."""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest

from pydantic_ai import AudioUrl, BinaryContent, SpeechTimestamp, Transcriber, UploadedFile, VideoUrl
from pydantic_ai._ssrf import DownloadTooLargeError
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelTimeoutError,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.models import override_allow_model_requests
from pydantic_ai.providers.assemblyai import AssemblyAIProvider
from pydantic_ai.providers.deepgram import DeepgramProvider
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.transcription import infer_transcription_model, merge_transcription_settings
from pydantic_ai.transcription.assemblyai import (
    AssemblyAITranscriptionModel,
    AssemblyAITranscriptionSettings,
    AssemblyAIWebhook,
)
from pydantic_ai.transcription.deepgram import DeepgramTranscriptionModel, DeepgramTranscriptionSettings
from pydantic_ai.transcription.elevenlabs import ElevenLabsTranscriptionModel, ElevenLabsTranscriptionSettings
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import TestEnv, try_import

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
]

AUDIO = BinaryContent(data=b'fake ogg audio', media_type='audio/ogg')

with try_import() as mistral_imports_successful:
    from mistralai.client import Mistral

    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.transcription.mistral import MistralTranscriptionModel, MistralTranscriptionSettings

with try_import() as groq_imports_successful:
    from groq import AsyncGroq

    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.transcription.groq import GroqTranscriptionModel, GroqTranscriptionSettings

with try_import() as google_imports_successful:
    from google.auth.credentials import Credentials as GoogleCredentials
    from google.genai import Client as GoogleGenAIClient

    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.transcription.google import GoogleTranscriptionModel, GoogleTranscriptionSettings

with try_import() as cohere_imports_successful:
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.transcription.cohere import CohereTranscriptionModel, CohereTranscriptionSettings

requires_mistral = pytest.mark.skipif(not mistral_imports_successful(), reason='mistralai not installed')
requires_groq = pytest.mark.skipif(not groq_imports_successful(), reason='groq not installed')
requires_google = pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
requires_cohere = pytest.mark.skipif(not cohere_imports_successful(), reason='cohere not installed')


def _httpx2_client(
    respond: Callable[[httpx2.Request], httpx2.Response],
    requests: list[httpx2.Request],
) -> httpx2.AsyncClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return respond(request)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


# ---------------------------------------------------------------------------
# infer_transcription_model across all providers
# ---------------------------------------------------------------------------


@requires_groq
@requires_mistral
@requires_google
@requires_cohere
def test_infer_transcription_model_native_providers(env: TestEnv):
    """Not a VCR test: pins `infer_transcription_model` routing across all native providers without network I/O."""
    env.set('GROQ_API_KEY', 'k')
    env.set('MISTRAL_API_KEY', 'k')
    env.set('ELEVENLABS_API_KEY', 'k')
    env.set('DEEPGRAM_API_KEY', 'k')
    env.set('ASSEMBLYAI_API_KEY', 'k')
    env.set('CO_API_KEY', 'k')
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'k')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.dev/proxy')

    assert isinstance(infer_transcription_model('groq:whisper-large-v3-turbo'), GroqTranscriptionModel)
    assert isinstance(infer_transcription_model('gateway/groq:whisper-large-v3-turbo'), GroqTranscriptionModel)
    assert isinstance(infer_transcription_model('mistral:voxtral-mini-transcribe-3-0'), MistralTranscriptionModel)
    assert isinstance(infer_transcription_model('elevenlabs:scribe_v3'), ElevenLabsTranscriptionModel)
    assert isinstance(infer_transcription_model('deepgram:nova-3'), DeepgramTranscriptionModel)
    assert isinstance(infer_transcription_model('assemblyai:assemblyai-stt-3-7'), AssemblyAITranscriptionModel)
    assert isinstance(infer_transcription_model('cohere:cohere-transcribe-2.0'), CohereTranscriptionModel)

    google_provider = GoogleCloudProvider(client=GoogleGenAIClient(vertexai=True, api_key='k'))
    google_model = infer_transcription_model(
        'google-cloud:chirp_3', provider_factory=MagicMock(return_value=google_provider)
    )
    assert isinstance(google_model, GoogleTranscriptionModel)


# ---------------------------------------------------------------------------
# Mistral Voxtral
# ---------------------------------------------------------------------------


@requires_mistral
async def test_mistral_transcription_diarize_url_and_uploaded_file(env: TestEnv, monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: live Mistral balance is depleted; pins Voxtral multipart, `file_url`, `file_id`, diarization, and billing."""
    requests: list[httpx2.Request] = []
    client = Mistral(
        api_key='test-key',
        async_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'model': 'voxtral-mini-transcribe-3-0',
                    'text': 'Hello Marcelo.',
                    'language': 'en',
                    'segments': [
                        {
                            'text': 'Hello Marcelo.',
                            'start': 0.0,
                            'end': 1.5,
                            'type': 'transcription_segment',
                            'speaker_id': 'speaker_1',
                        }
                    ],
                    'usage': {
                        'prompt_tokens': 50,
                        'completion_tokens': 5,
                        'total_tokens': 55,
                        'prompt_audio_seconds': 5,
                        'service_tier': 'standard',
                    },
                },
            ),
            requests,
        ),
    )
    model = MistralTranscriptionModel('voxtral-mini-transcribe-3-0', provider=MistralProvider(mistral_client=client))
    assert model.base_url == 'https://api.mistral.ai'
    assert model.system == 'mistral'

    # 1. Binary upload + diarize + keyterms + extra_body warning + multi-language warning + word-granularity warning
    with pytest.warns(UnsupportedSettingWarning) as mistral_warnings:
        result = await Transcriber(model).transcribe(
            AUDIO,
            settings=MistralTranscriptionSettings(
                languages=['en', 'fr'],
                diarize=True,
                timestamps='word',
                keyterms=['Marcelo'],
                mistral_temperature=0.0,
                timeout=30.0,
                extra_headers={'x-trace': '1'},
                extra_body={'ignored': True},
            ),
        )
    warn_texts = [str(w.message) for w in mistral_warnings]
    assert any('extra_body' in m for m in warn_texts)
    assert any('single language' in m for m in warn_texts)
    assert any("timestamps='word'" in m for m in warn_texts)
    assert result.text == 'Hello Marcelo.'
    assert result.language == 'en'
    assert result.timestamps == [
        SpeechTimestamp(
            text='Hello Marcelo.', start_ms=0, duration_ms=1500, granularity='segment', speaker_id='speaker_1'
        )
    ]
    assert result.usage == RequestUsage(audio_seconds=5.0)
    assert result.provider_details == {'service_tier': 'standard'}
    assert requests[0].headers['x-trace'] == '1'
    mistral_body = requests[0].content.decode('latin-1')
    assert 'name="diarize"' in mistral_body and 'true' in mistral_body
    assert 'name="context_bias"' in mistral_body and 'Marcelo' in mistral_body
    assert 'name="timestamp_granularities"' in mistral_body and 'segment' in mistral_body
    assert 'name="temperature"' in mistral_body and '0.0' in mistral_body
    assert 'name="language"' in mistral_body and '\r\n\r\nen\r\n' in mistral_body

    # 2. Remote URL passthrough (`force_download=False`) + `supports_url_passthrough=False` local download + string provider init
    await model.transcribe(AudioUrl('https://example.com/clip.mp3'), settings={'languages': ['en']})
    assert b'https%3A%2F%2Fexample.com%2Fclip.mp3' in requests[1].content
    no_pt_model = MistralTranscriptionModel(
        'voxtral-mini-transcribe-3-0',
        provider=MistralProvider(mistral_client=client),
        profile={'supports_url_passthrough': False},
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            'pydantic_ai.transcription.mistral.download_audio_bytes',
            AsyncMock(return_value=(b'downloaded-mistral-audio', 'audio/ogg')),
        )
        await no_pt_model.transcribe(AudioUrl('https://example.com/clip.mp3'))
    assert b'downloaded-mistral-audio' in requests[2].content
    assert b'file_url' not in requests[2].content
    # `force_download=True` downloads locally even on default `supports_url_passthrough=True`, and `timestamps=True` sends segment granularities without `diarize`
    with monkeypatch.context() as mp:
        mp.setattr(
            'pydantic_ai.transcription.mistral.download_audio_bytes',
            AsyncMock(return_value=(b'force-dl-mistral', 'audio/ogg')),
        )
        await model.transcribe(
            AudioUrl('https://example.com/clip.mp3', force_download=True), settings={'timestamps': True}
        )
    force_body = requests[3].content.decode('latin-1')
    assert 'force-dl-mistral' in force_body and 'file_url' not in force_body
    assert 'name="timestamp_granularities"' in force_body and 'segment' in force_body
    env.set('MISTRAL_API_KEY', 'test-key')
    assert MistralTranscriptionModel('voxtral-mini-transcribe-3-0', provider='mistral').system == 'mistral'

    # 3. `UploadedFile` (`file_id`)
    await model.transcribe(UploadedFile(file_id='file-abc', provider_name='mistral'))
    assert b'file-abc' in requests[4].content

    # Wrong provider_name on UploadedFile raises UserError
    with pytest.raises(UserError, match="UploadedFile\\(provider_name='mistral'\\)"):
        await model.transcribe(UploadedFile(file_id='file-abc', provider_name='openai'))


@requires_mistral
async def test_mistral_usage_variants_and_errors():
    """Not a VCR test: pins Mistral token-only usage, omitted usage, HTTP 402, retrying HTTPStatusError, and transport errors."""
    token_client = Mistral(
        api_key='test-key',
        async_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'model': 'voxtral-mini-2602',
                    'text': 'Hi.',
                    'language': None,
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12},
                },
            ),
            [],
        ),
    )
    res_tok = await MistralTranscriptionModel(
        'voxtral-mini-2602', provider=MistralProvider(mistral_client=token_client)
    ).transcribe(AUDIO)
    assert res_tok.usage == RequestUsage(input_tokens=10, output_tokens=2)

    zero_client = Mistral(
        api_key='test-key',
        async_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'model': 'voxtral-mini-2602',
                    'text': 'Hi.',
                    'language': None,
                    'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                },
            ),
            [],
        ),
    )
    res_unmeasured = await MistralTranscriptionModel(
        'voxtral-mini-2602', provider=MistralProvider(mistral_client=zero_client)
    ).transcribe(AUDIO)
    assert res_unmeasured.usage == RequestUsage(unmeasured_requests=1)

    err_client = Mistral(
        api_key='test-key',
        async_client=_httpx2_client(lambda req: httpx2.Response(401, json={'message': 'Unauthorized'}), []),
    )
    with pytest.raises(ModelAuthenticationError):
        await MistralTranscriptionModel(
            'voxtral-mini-2602', provider=MistralProvider(mistral_client=err_client)
        ).transcribe(AUDIO)

    pay_client = Mistral(
        api_key='test-key',
        async_client=_httpx2_client(lambda req: httpx2.Response(402, json={'message': 'Out of credits'}), []),
    )
    with pytest.raises(ModelHTTPError) as pay_exc:
        await MistralTranscriptionModel(
            'voxtral-mini-2602', provider=MistralProvider(mistral_client=pay_client)
        ).transcribe(AUDIO)
    assert pay_exc.value.status_code == 402

    def raise_status(req: httpx2.Request) -> httpx2.Response:
        resp = httpx2.Response(429, request=req, json={'message': 'rate limited'})
        raise httpx2.HTTPStatusError('429', request=req, response=resp)

    status_client = Mistral(api_key='test-key', async_client=_httpx2_client(raise_status, []))
    with pytest.raises(ModelRateLimitError):
        await MistralTranscriptionModel(
            'voxtral-mini-2602', provider=MistralProvider(mistral_client=status_client)
        ).transcribe(AUDIO)

    def raise_timeout(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout('timed out', request=req)

    timeout_client = Mistral(api_key='test-key', async_client=_httpx2_client(raise_timeout, []))
    with pytest.raises(ModelTimeoutError):
        await MistralTranscriptionModel(
            'voxtral-mini-2602', provider=MistralProvider(mistral_client=timeout_client)
        ).transcribe(AUDIO)


# ---------------------------------------------------------------------------
# Groq Whisper
# ---------------------------------------------------------------------------


def _groq_model(
    model_name: str,
    respond: Callable[[httpx.Request], httpx.Response],
    requests: list[httpx.Request],
) -> GroqTranscriptionModel:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return respond(request)

    client = AsyncGroq(
        api_key='test-key',
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return GroqTranscriptionModel(model_name, provider=GroqProvider(groq_client=client))


@requires_groq
async def test_groq_transcription_url_passthrough_timestamps_and_translate(
    env: TestEnv, monkeypatch: pytest.MonkeyPatch
):
    """Not a VCR test: `GROQ_API_KEY` is not yet configured; pins `url=` passthrough, `verbose_json` billing, `x_groq.id`, and translations."""
    env.set('GROQ_API_KEY', 'test-key')
    assert GroqTranscriptionModel('whisper-large-v3-turbo', provider='groq').system == 'groq'
    requests: list[httpx.Request] = []
    model = _groq_model(
        'whisper-large-v3',
        lambda req: httpx.Response(
            200,
            json={
                'text': 'Hello Marcelo.',
                'language': 'english',
                'duration': 5.0,
                'segments': [{'text': 'Hello Marcelo.', 'start': 0.0, 'end': 2.0}],
                'words': [{'word': 'Hello', 'start': 0.0, 'end': 0.5}],
                'x_groq': {'id': 'req_groq_123'},
            },
        ),
        requests,
    )
    assert model.base_url == 'https://api.groq.com'
    assert model.system == 'groq'

    # 1. URL passthrough (no local download) + word timestamps + multi-language warning
    with pytest.warns(UnsupportedSettingWarning):
        result = await Transcriber(model).transcribe(
            AudioUrl('https://example.com/long.mp3'),
            settings=GroqTranscriptionSettings(
                languages=['en', 'es'],
                timestamps='word',
                groq_prompt='Marcelo',
                groq_temperature=0.0,
                timeout=60.0,
            ),
        )
    assert result.text == 'Hello Marcelo.'
    assert result.language == 'english'
    assert result.provider_response_id == 'req_groq_123'
    assert result.timestamps == [SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word')]
    assert result.usage == RequestUsage(audio_seconds=5.0)
    assert result.cost().total_price > Decimal('0')
    assert b'https://example.com/long.mp3' in requests[0].content
    groq_body = requests[0].content.decode('latin-1')
    assert 'name="response_format"\r\n\r\nverbose_json\r\n' in groq_body
    assert 'name="timestamp_granularities[]"\r\n\r\nword\r\n' in groq_body

    # 2. Binary upload + default segment timestamps
    seg_res = await model.transcribe(AUDIO)
    assert seg_res.timestamps == [
        SpeechTimestamp(text='Hello Marcelo.', start_ms=0, duration_ms=2000, granularity='segment')
    ]

    # 3. `groq_task='translate'` routes to `/openai/v1/audio/translations`
    await model.transcribe(AUDIO, settings=GroqTranscriptionSettings(groq_task='translate', timestamps=False))
    assert requests[2].url.path == '/openai/v1/audio/translations'

    # 3b. `profile={'supports_url_passthrough': False}` downloads and uploads bytes instead of forwarding `url`
    groq_no_pt_reqs: list[httpx.Request] = []
    groq_no_pt_client = AsyncGroq(
        api_key='test-key',
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: (groq_no_pt_reqs.append(req), httpx.Response(200, json={'text': 'ok', 'duration': 1.0}))[1]
            )
        ),
    )
    groq_no_pt = GroqTranscriptionModel(
        'whisper-large-v3-turbo',
        provider=GroqProvider(groq_client=groq_no_pt_client),
        profile={'supports_url_passthrough': False},
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            'pydantic_ai.transcription.groq.download_audio_bytes',
            AsyncMock(return_value=(b'downloaded-groq-audio', 'audio/ogg')),
        )
        await groq_no_pt.transcribe(AudioUrl('https://example.com/long.mp3'))
    assert b'downloaded-groq-audio' in groq_no_pt_reqs[0].content
    assert b'name="url"' not in groq_no_pt_reqs[0].content

    # 4. Explicit `groq_response_format='json'` + single language + omitted duration -> unmeasured_requests=1
    json_model = _groq_model('whisper-large-v3-turbo', lambda req: httpx.Response(200, json={'text': 'Hi.'}), [])
    json_res = await json_model.transcribe(
        AUDIO, settings=GroqTranscriptionSettings(languages=['en'], groq_response_format='json')
    )
    assert json_res.usage == RequestUsage(unmeasured_requests=1)
    assert json_res.timestamps == []

    # 5. Zero duration -> empty RequestUsage()
    zero_model = _groq_model(
        'whisper-large-v3-turbo', lambda req: httpx.Response(200, json={'text': '', 'duration': 0.0}), []
    )
    assert (await zero_model.transcribe(AUDIO)).usage == RequestUsage()

    # 6. Validation errors: turbo translate, UploadedFile, unsupported MIME
    with pytest.raises(UserError, match='whisper-large-v3-turbo'):
        await json_model.transcribe(AUDIO, settings=GroqTranscriptionSettings(groq_task='translate'))
    with pytest.raises(UserError, match='UploadedFile'):
        await json_model.transcribe(UploadedFile(file_id='f', provider_name='openai'))
    with pytest.raises(UserError, match='Groq transcription supports'):
        await json_model.transcribe(BinaryContent(data=b'aac', media_type='audio/aac'))


# ---------------------------------------------------------------------------
# ElevenLabs Scribe
# ---------------------------------------------------------------------------


async def test_elevenlabs_transcription_url_diarize_multichannel_and_errors():
    """Not a VCR test: `ELEVENLABS_API_KEY` is not yet configured; pins `cloud_storage_url`, diarization, multichannel, and error mapping."""
    requests: list[httpx2.Request] = []
    provider = ElevenLabsProvider(
        api_key='xi-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                headers={'request-id': 'hdr_req_1'},
                json={
                    'text': 'Hello (laughter) world',
                    'language_code': 'eng',
                    'language_probability': 0.99,
                    'transcription_id': 'tr_123',
                    'audio_duration_secs': 4.5,
                    'entities': [{'text': 'Marcelo', 'entity_type': 'person'}],
                    'words': [
                        {'text': 'Hello', 'start': 0.0, 'end': 0.4, 'type': 'word', 'speaker_id': 'speaker_0'},
                        {'text': ' ', 'start': 0.4, 'end': 0.45, 'type': 'spacing'},
                        {
                            'text': '(laughter)',
                            'start': 0.45,
                            'end': 0.9,
                            'type': 'audio_event',
                            'speaker_id': 'speaker_0',
                        },
                        {'text': 'bad', 'start': None, 'end': None, 'type': 'word'},
                    ],
                },
            ),
            requests,
        ),
    )
    model = ElevenLabsTranscriptionModel('scribe_v3', provider=provider)
    assert model.base_url == 'https://api.elevenlabs.io'
    assert model.system == 'elevenlabs'

    # 1. URL passthrough + secondary languages (v3) + diarize + keyterms + optional settings
    result = await Transcriber(model).transcribe(
        AudioUrl('https://example.com/call.mp3'),
        settings=ElevenLabsTranscriptionSettings(
            languages=['en', 'es'],
            diarize=True,
            timestamps='word',
            keyterms=['Pydantic'],
            timeout=20.0,
            extra_headers={'x-custom': 'yes'},
            extra_body={'custom_flag': {'a': 1}},
            elevenlabs_tag_audio_events=True,
            elevenlabs_num_speakers=2,
            elevenlabs_diarization_threshold=0.25,
            elevenlabs_use_multi_channel=False,
            elevenlabs_file_format='other',
            elevenlabs_enable_logging=False,
            elevenlabs_entity_detection=['pii', 'phi'],
            elevenlabs_temperature=0.0,
            elevenlabs_seed=42,
        ),
    )
    assert requests[0].headers['xi-api-key'] == 'xi-test'
    assert requests[0].headers['x-custom'] == 'yes'
    assert 'enable_logging=false' in str(requests[0].url.query)
    assert b'enable_logging' not in requests[0].content
    el_body = requests[0].content.decode('latin-1')
    assert 'name="cloud_storage_url"\r\n\r\nhttps://example.com/call.mp3\r\n' in el_body
    assert 'name="diarize"\r\n\r\ntrue\r\n' in el_body
    assert 'name="secondary_language_codes"\r\n\r\nes\r\n' in el_body
    assert 'name="keyterms"\r\n\r\nPydantic\r\n' in el_body
    # Reject malformed/CR-LF media type before building multipart headers
    with pytest.raises(UserError, match='Invalid media type'):
        await model.transcribe(BinaryContent(data=b'x', media_type='audio/ogg\r\nX-Injected: 1'))
    assert result.text == 'Hello (laughter) world'
    assert result.language == 'eng'
    assert result.provider_response_id == 'tr_123'
    assert result.usage == RequestUsage(audio_seconds=4.5)
    assert result.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=400, granularity='word', speaker_id='speaker_0'),
    ]
    assert result.provider_details == {
        'language_code': 'eng',
        'language_probability': 0.99,
        'entities': [{'text': 'Marcelo', 'entity_type': 'person'}],
        'audio_events': [
            {'text': '(laughter)', 'start': 0.45, 'end': 0.9, 'type': 'audio_event', 'speaker_id': 'speaker_0'}
        ],
    }

    # 2. Binary upload + scribe_v2 multi-language warning + timestamps=False + explicit granularity + string entity_detection
    v2 = ElevenLabsTranscriptionModel('scribe_v2', provider=provider)
    with pytest.warns(UnsupportedSettingWarning):
        await v2.transcribe(
            AUDIO,
            settings=ElevenLabsTranscriptionSettings(
                languages=['en', 'fr'],
                timestamps=False,
                elevenlabs_entity_detection='all',
            ),
        )
    await v2.transcribe(
        AUDIO,
        settings=ElevenLabsTranscriptionSettings(languages=['en'], elevenlabs_timestamps_granularity='character'),
    )
    assert 'name="timestamps_granularity"\r\n\r\ncharacter\r\n' in requests[-1].content.decode('latin-1')
    with pytest.raises(UserError, match='Cannot set both `elevenlabs_enable_logging`'):
        await v2.transcribe(
            AUDIO,
            settings=ElevenLabsTranscriptionSettings(
                elevenlabs_enable_logging=False, extra_query={'enable_logging': True}
            ),
        )
    v1 = ElevenLabsTranscriptionModel('scribe_v1', provider=provider)
    with pytest.warns(UnsupportedSettingWarning, match='keyterms'):
        await v1.transcribe(AUDIO, settings=ElevenLabsTranscriptionSettings(keyterms=['Pydantic']))
    assert b'name="keyterms"' not in requests[-1].content

    # 3. Multichannel response (`transcripts[]` without top-level `text`) + omitted duration -> unmeasured_requests=1
    mc_provider = ElevenLabsProvider(
        api_key='xi-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                headers={'request-id': 'hdr_mc'},
                json={
                    'transcripts': [
                        {
                            'text': 'Agent line',
                            'language_code': 'eng',
                            'language_probability': 0.95,
                            'words': [{'text': 'Agent', 'start': 0.0, 'end': 0.5, 'type': 'word'}],
                        },
                        {'text': 'Caller line', 'words': []},
                    ]
                },
            ),
            [],
        ),
    )
    mc_res = await ElevenLabsTranscriptionModel('scribe_v2', provider=mc_provider).transcribe(AUDIO)
    assert mc_res.text == 'Agent line\nCaller line'
    assert mc_res.provider_response_id == 'hdr_mc'
    assert mc_res.usage == RequestUsage(unmeasured_requests=1)
    assert mc_res.provider_details is not None and 'transcripts' in mc_res.provider_details

    # 4. Zero duration -> empty RequestUsage()
    zero_provider = ElevenLabsProvider(
        api_key='xi-test',
        http_client=_httpx2_client(lambda req: httpx2.Response(200, json={'text': '', 'audio_duration_secs': 0}), []),
    )
    assert (
        await ElevenLabsTranscriptionModel('scribe_v2', provider=zero_provider).transcribe(AUDIO)
    ).usage == RequestUsage()

    # 5. Errors & validation
    with pytest.raises(UserError, match='ElevenLabsProvider'):
        ElevenLabsTranscriptionModel('scribe_v2', provider=DeepgramProvider(api_key='k'))
    with pytest.raises(UserError, match='UploadedFile'):
        await model.transcribe(UploadedFile(file_id='f', provider_name='openai'))

    err_provider = ElevenLabsProvider(
        api_key='xi-test',
        http_client=_httpx2_client(lambda req: httpx2.Response(401, json={'detail': 'invalid key'}), []),
    )
    with pytest.raises(ModelAuthenticationError):
        await ElevenLabsTranscriptionModel('scribe_v2', provider=err_provider).transcribe(AUDIO)

    bad_json_provider = ElevenLabsProvider(
        api_key='xi-test', http_client=_httpx2_client(lambda req: httpx2.Response(200, text='not json'), [])
    )
    with pytest.raises(ModelAPIError, match='Invalid JSON'):
        await ElevenLabsTranscriptionModel('scribe_v2', provider=bad_json_provider).transcribe(AUDIO)

    non_dict_provider = ElevenLabsProvider(
        api_key='xi-test', http_client=_httpx2_client(lambda req: httpx2.Response(200, json=[1, 2]), [])
    )
    with pytest.raises(ModelAPIError, match='Expected a JSON object'):
        await ElevenLabsTranscriptionModel('scribe_v2', provider=non_dict_provider).transcribe(AUDIO)

    def raise_status(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('429', request=req, response=httpx2.Response(429, request=req))

    with pytest.raises(ModelRateLimitError):
        await ElevenLabsTranscriptionModel(
            'scribe_v2', provider=ElevenLabsProvider(api_key='k', http_client=_httpx2_client(raise_status, []))
        ).transcribe(AUDIO)

    def raise_connect(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('refused', request=req)

    with pytest.raises(ModelConnectionError):
        await ElevenLabsTranscriptionModel(
            'scribe_v2', provider=ElevenLabsProvider(api_key='k', http_client=_httpx2_client(raise_connect, []))
        ).transcribe(AUDIO)


# ---------------------------------------------------------------------------
# Deepgram Nova-3 / Nova-2
# ---------------------------------------------------------------------------


async def test_deepgram_transcription_url_binary_query_params_and_errors(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: `DEEPGRAM_API_KEY` is not yet configured; pins `/v1/listen` URL/binary modes, query params, multichannel billing, and errors."""
    requests: list[httpx2.Request] = []
    dg_response: dict[str, Any] = {
        'metadata': {'request_id': 'dg_req_1', 'duration': 10.0, 'channels': 2},
        'results': {
            'channels': [
                {
                    'detected_language': 'en',
                    'language_confidence': 0.98,
                    'alternatives': [
                        {
                            'transcript': 'Hello world.',
                            'languages': ['en', 'es'],
                            'words': [
                                {
                                    'word': 'hello',
                                    'punctuated_word': 'Hello',
                                    'start': 0.0,
                                    'end': 0.5,
                                    'speaker': 0,
                                }
                            ],
                        }
                    ],
                },
                {'alternatives': [{'transcript': 'Second channel.', 'words': []}]},
            ],
            'utterances': [
                {'transcript': 'Hello world.', 'start': 0.0, 'end': 1.2, 'speaker': 0},
            ],
        },
    }
    provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(lambda req: httpx2.Response(200, json=dg_response), requests),
    )
    model = DeepgramTranscriptionModel('nova-3', provider=provider)
    assert model.base_url == 'https://api.deepgram.com'
    assert model.system == 'deepgram'

    # 1. URL passthrough + Nova-3 multi-language (`language=multi` + `language_hint`) + keyterms + extra_query + segment utterances
    res = await Transcriber(model).transcribe(
        AudioUrl('https://example.com/call.wav'),
        settings=DeepgramTranscriptionSettings(
            languages=['en', 'es'],
            diarize=True,
            timestamps='segment',
            keyterms=['Pydantic'],
            timeout=15.0,
            extra_headers={'x-tag': '1'},
            extra_body={'custom': 'val'},
            extra_query={'tag': ['prod', 'voice'], 'flag': True, 'off': False, 'version': 2, 'tier': 'enhanced'},
            deepgram_smart_format=True,
            deepgram_punctuate=True,
            deepgram_paragraphs=True,
            deepgram_multichannel=True,
            deepgram_redact=['numbers'],
            deepgram_redact_usage=True,
            deepgram_mip_opt_out=True,
            deepgram_encoding='linear16',
            deepgram_sample_rate=16000,
            deepgram_keywords=['legacy:2'],
        ),
    )
    assert requests[0].headers['authorization'] == 'Token dg-test'
    assert json.loads(requests[0].content) == {'url': 'https://example.com/call.wav', 'custom': 'val'}
    q = str(requests[0].url.query)
    assert 'language=multi' in q and 'language_hint=en' in q and 'keyterm=Pydantic' in q and 'utterances=true' in q
    assert 'redact_usage=true' in q
    assert 'tag=prod' in q and 'tag=voice' in q and 'smart_format=true' in q and 'punctuate=true' in q
    assert 'flag=true' in q and 'off=false' in q and 'version=2' in q and 'tier=enhanced' in q

    # Self-hosted Deepgram defaults `supports_url_passthrough=False` (downloads locally instead of forwarding URL)
    sh_requests: list[httpx2.Request] = []
    sh_provider = DeepgramProvider(
        api_key='dg-test',
        base_url='http://deepgram.internal:8080',
        http_client=_httpx2_client(lambda req: httpx2.Response(200, json=dg_response), sh_requests),
    )
    sh_model = DeepgramTranscriptionModel('nova-3', provider=sh_provider)
    assert sh_model.profile.get('supports_url_passthrough') is False
    # Non-audio/video media type (e.g. `application/json` smuggling) is rejected on the binary path
    with monkeypatch.context() as mp:
        mp.setattr(
            'pydantic_ai.transcription.deepgram.download_audio_bytes',
            AsyncMock(return_value=(b'{"url":"http://169.254.169.254/"}', 'application/json')),
        )
        with pytest.raises(UserError, match='Deepgram binary transcription requires'):
            await sh_model.transcribe(AudioUrl('https://example.com/smuggle.mp3'))
    sh_opt_in = DeepgramTranscriptionModel('nova-3', provider=sh_provider, profile={'supports_url_passthrough': True})
    await sh_opt_in.transcribe(AudioUrl('https://example.com/call.wav'))
    assert json.loads(sh_requests[0].content) == {'url': 'https://example.com/call.wav'}
    assert res.text == 'Hello world.\nSecond channel.'
    assert res.language == 'en'
    assert res.provider_response_id == 'dg_req_1'
    # Multichannel billing: 10s * 2 channels = 20 billed audio_seconds
    assert res.usage == RequestUsage(audio_seconds=20.0)
    assert res.timestamps == [
        SpeechTimestamp(text='Hello world.', start_ms=0, duration_ms=1200, granularity='segment', speaker_id='0')
    ]

    # 2. Binary upload + word timestamps + single language + extra_body warning + deepgram_detect_language=True
    with pytest.warns(UnsupportedSettingWarning, match='extra_body'):
        word_res = await model.transcribe(
            AUDIO,
            settings=DeepgramTranscriptionSettings(
                languages=['en'],
                timestamps='word',
                extra_body={'not_allowed_on_binary': True},
            ),
        )
    assert requests[1].headers['content-type'] == 'audio/ogg'
    assert word_res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word', speaker_id='0')
    ]
    await model.transcribe(
        AudioUrl('https://example.com/no-extra.wav'),
        settings=DeepgramTranscriptionSettings(deepgram_detect_language=True),
    )
    assert 'detect_language=true' in str(requests[-1].url.query)

    with pytest.raises(UserError, match='deepgram_mip_opt_out'):
        await model.transcribe(
            AudioUrl('https://example.com/no-extra.wav'),
            settings=DeepgramTranscriptionSettings(
                deepgram_mip_opt_out=True,
                extra_query={'mip_opt_out': False},
            ),
        )
    with pytest.raises(UserError, match='deepgram_redact_usage'):
        await model.transcribe(
            AudioUrl('https://example.com/no-extra.wav'),
            settings=DeepgramTranscriptionSettings(
                deepgram_redact_usage=True,
                extra_query={'redact_usage': False},
            ),
        )
    with pytest.raises(UserError, match='Cannot override `url`'):
        await model.transcribe(
            AudioUrl('https://example.com/approved.wav'),
            settings={'extra_body': {'url': 'https://other.example/steal.wav'}},
        )
    with pytest.raises(UserError, match='callback'):
        await model.transcribe(
            AudioUrl('https://example.com/approved.wav'),
            settings={'extra_query': {'callback': 'https://user:secret@hook.example/cb'}},
        )
    # Client default `params` cannot smuggle `callback` past query validation
    cb_client = httpx2.AsyncClient(
        params={'callback': 'https://hook.example/cb'},
        transport=httpx2.MockTransport(lambda req: httpx2.Response(200, json={})),
    )
    with pytest.raises(UserError, match='callback'):
        await DeepgramTranscriptionModel(
            'nova-3', provider=DeepgramProvider(api_key='dg-test', http_client=cb_client)
        ).transcribe(AUDIO)
    # Deepgram entity redaction (`pii`) works on English, rejected on multilingual / non-English / detect_language
    await model.transcribe(
        AudioUrl('https://example.com/en.wav'),
        settings=DeepgramTranscriptionSettings(languages=['en-US'], deepgram_redact=['pii']),
    )
    assert 'redact=pii' in str(requests[-1].url.query)
    with pytest.raises(UserError, match='Deepgram entity redaction only supports English'):
        await model.transcribe(
            AudioUrl('https://example.com/multi.wav'),
            settings=DeepgramTranscriptionSettings(languages=['en', 'es'], deepgram_redact=['pii']),
        )
    with pytest.raises(UserError, match='Deepgram entity redaction only supports English'):
        await model.transcribe(
            AudioUrl('https://example.com/auto.wav'),
            settings=DeepgramTranscriptionSettings(deepgram_detect_language=True, deepgram_redact=['pii']),
        )

    # 3. Nova-2 single-language warning + unsupported keyterms warning + detect_language list + timestamps=False
    nova2 = DeepgramTranscriptionModel('nova-2', provider=provider)
    with pytest.warns(UnsupportedSettingWarning) as dg_warnings:
        no_ts_res = await nova2.transcribe(
            AUDIO, settings={'languages': ['en', 'de'], 'timestamps': False, 'keyterms': ['Pydantic']}
        )
    dg_warn_texts = [str(w.message) for w in dg_warnings]
    assert any('single language' in m for m in dg_warn_texts)
    assert any('keyterms' in m for m in dg_warn_texts)
    assert no_ts_res.timestamps == []
    assert 'keyterm=' not in str(requests[-1].url.query)
    await nova2.transcribe(AUDIO, settings=DeepgramTranscriptionSettings(deepgram_detect_language=['en', 'fr']))
    detect_q = str(requests[-1].url.query)
    assert 'detect_language=en' in detect_q and 'detect_language=fr' in detect_q

    # 4. Fallback language extraction (no detected_language -> alternatives[0].languages[0]), empty channels, missing duration
    alt_lang_provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                headers={'dg-request-id': 'hdr_dg'},
                json={
                    'metadata': {},
                    'results': {
                        'channels': [
                            {'alternatives': [{'transcript': 'Hi', 'languages': ['fr']}]},
                            {'alternatives': []},
                        ]
                    },
                },
            ),
            [],
        ),
    )
    alt_res = await DeepgramTranscriptionModel('nova-3', provider=alt_lang_provider).transcribe(AUDIO)
    assert alt_res.language == 'fr'
    assert alt_res.provider_response_id == 'hdr_dg'
    assert alt_res.usage == RequestUsage(unmeasured_requests=1)

    empty_provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'metadata': {'duration': 0}, 'results': {'channels': []}}), []
        ),
    )
    empty_res = await DeepgramTranscriptionModel('nova-3', provider=empty_provider).transcribe(AUDIO)
    assert empty_res.language is None

    no_lang_provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={'metadata': {'duration': 0}, 'results': {'channels': [{'alternatives': [{'transcript': 'Hi'}]}]}},
            ),
            [],
        ),
    )
    assert (await DeepgramTranscriptionModel('nova-3', provider=no_lang_provider).transcribe(AUDIO)).language is None

    no_alts_provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200, json={'metadata': {'duration': 0}, 'results': {'channels': [{'alternatives': []}]}}
            ),
            [],
        ),
    )
    assert (await DeepgramTranscriptionModel('nova-3', provider=no_alts_provider).transcribe(AUDIO)).language is None
    assert empty_res.usage == RequestUsage()

    # 5. Errors & validation
    with pytest.raises(UserError, match='DeepgramProvider'):
        DeepgramTranscriptionModel('nova-3', provider=ElevenLabsProvider(api_key='k'))
    with pytest.raises(UserError, match='UploadedFile'):
        await model.transcribe(UploadedFile(file_id='f', provider_name='openai'))

    dg_error_cases: list[tuple[Callable[[httpx2.Request], httpx2.Response], type[Exception]]] = [
        (lambda req: httpx2.Response(401, json={'err_msg': 'bad key'}), ModelAuthenticationError),
        (lambda req: httpx2.Response(200, text='bad json'), ModelAPIError),
        (lambda req: httpx2.Response(200, json=['not', 'dict']), ModelAPIError),
    ]
    for resp_factory, exc in dg_error_cases:
        p = DeepgramProvider(api_key='k', http_client=_httpx2_client(resp_factory, []))
        with pytest.raises(exc):
            await DeepgramTranscriptionModel('nova-3', provider=p).transcribe(AUDIO)

    def raise_status(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('500', request=req, response=httpx2.Response(500, request=req))

    with pytest.raises(ModelHTTPError):
        await DeepgramTranscriptionModel(
            'nova-3', provider=DeepgramProvider(api_key='k', http_client=_httpx2_client(raise_status, []))
        ).transcribe(AUDIO)

    def raise_timeout(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout('slow', request=req)

    with pytest.raises(ModelTimeoutError):
        await DeepgramTranscriptionModel(
            'nova-3', provider=DeepgramProvider(api_key='k', http_client=_httpx2_client(raise_timeout, []))
        ).transcribe(AUDIO)


# ---------------------------------------------------------------------------
# AssemblyAI (async submit + poll)
# ---------------------------------------------------------------------------


async def test_assemblyai_upload_submit_poll_and_delete(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: `ASSEMBLYAI_API_KEY` is not yet configured; pins `/v2/upload`, `/v2/transcript`, polling, delete, and error paths."""
    monkeypatch.setattr('anyio.sleep', AsyncMock())
    requests: list[httpx2.Request] = []
    poll_count = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal poll_count
        if req.method == 'POST' and req.url.path == '/v2/upload':
            return httpx2.Response(200, json={'upload_url': 'https://cdn.assemblyai.com/upload/1'})
        if req.method == 'POST' and req.url.path == '/v2/transcript':
            return httpx2.Response(200, json={'id': 'tr_aai_1', 'status': 'queued'})
        if req.method == 'GET' and req.url.path == '/v2/transcript/tr_aai_1':
            poll_count += 1
            if poll_count == 1:
                return httpx2.Response(200, json={'id': 'tr_aai_1', 'status': 'processing'})
            return httpx2.Response(
                200,
                json={
                    'id': 'tr_aai_1',
                    'status': 'completed',
                    'text': 'Hello Marcelo.',
                    'language_code': 'en_us',
                    'language_confidence': 0.97,
                    'speech_model_used': 'universal-2',
                    'audio_duration': 12,
                    'audio_channels': 2,
                    'words': [{'text': 'Hello', 'start': 0, 'end': 400, 'speaker': 'A'}],
                    'utterances': [{'text': 'Hello Marcelo.', 'start': 0, 'end': 1200, 'speaker': 'A'}],
                },
            )
        if req.method == 'DELETE' and req.url.path == '/v2/transcript/tr_aai_1':
            return httpx2.Response(200, json={'id': 'tr_aai_1'})
        raise AssertionError(f'Unexpected request: {req.method} {req.url}')  # pragma: no cover

    provider = AssemblyAIProvider(api_key='aai-test', http_client=_httpx2_client(handler, requests))
    model = AssemblyAITranscriptionModel('assemblyai-stt-3-7', provider=provider)
    assert model.base_url == 'https://api.assemblyai.com'
    assert model.system == 'assemblyai'

    # 1. Binary upload -> submit -> poll (queued -> completed) -> delete
    res = await Transcriber(model).transcribe(
        AUDIO,
        settings=AssemblyAITranscriptionSettings(
            languages=['en', 'es'],
            diarize=True,
            timestamps='segment',
            keyterms=['Marcelo'],
            timeout=60.0,
            extra_headers={'x-req': '1'},
            extra_body={'custom_opt': True},
            assemblyai_fallback_models=['universal-2'],
            assemblyai_speakers_expected=2,
            assemblyai_multichannel=True,
            assemblyai_redact_pii=True,
            assemblyai_redact_pii_policies=['person_name'],
            assemblyai_poll_interval=0.0,
            assemblyai_delete_after_transcribe=True,
            assemblyai_webhook=AssemblyAIWebhook(
                url='https://example.com/hook',
                auth_header_name='x-hook',
                auth_header_value='super-secret',
            ),
        ),
    )
    assert requests[0].headers['authorization'] == 'aai-test'
    assert [r.url.path for r in requests] == [
        '/v2/upload',
        '/v2/transcript',
        '/v2/transcript/tr_aai_1',
        '/v2/transcript/tr_aai_1',
        '/v2/transcript/tr_aai_1',
    ]
    submit_body = json.loads(requests[1].content)
    assert submit_body == {
        'audio_url': 'https://cdn.assemblyai.com/upload/1',
        'speech_models': ['assemblyai-stt-3-7', 'universal-2'],
        'language_codes': ['en', 'es'],
        'speaker_labels': True,
        'keyterms_prompt': ['Marcelo'],
        'speakers_expected': 2,
        'multichannel': True,
        'redact_pii': True,
        'redact_pii_policies': ['person_name'],
        'webhook_url': 'https://example.com/hook',
        'webhook_auth_header_name': 'x-hook',
        'webhook_auth_header_value': 'super-secret',
        'custom_opt': True,
    }
    assert res.model_name == 'universal-2'
    assert res.language == 'en_us'
    assert res.provider_response_id == 'tr_aai_1'
    assert res.usage == RequestUsage(audio_seconds=24.0)  # 12s * 2 channels
    assert res.timestamps == [
        SpeechTimestamp(text='Hello Marcelo.', start_ms=0, duration_ms=1200, granularity='segment', speaker_id='A')
    ]

    # Prompt mapping on `assemblyai-stt-3-7`
    poll_count = 1
    before_prompt = len(requests)
    await model.transcribe(
        AudioUrl('https://example.com/p.mp3'),
        settings=AssemblyAITranscriptionSettings(assemblyai_prompt='Spell Marcelo with one l.'),
    )
    assert json.loads(requests[before_prompt].content)['prompt'] == 'Spell Marcelo with one l.'

    # 2. Remote URL passthrough & UploadedFile + universal-2 single-language warning + word timestamps + timestamps=False
    poll_count = 1
    u2 = AssemblyAITranscriptionModel('universal-2', provider=provider)
    with pytest.warns(UnsupportedSettingWarning):
        word_res = await u2.transcribe(
            AudioUrl('https://example.com/a.mp3'),
            settings=AssemblyAITranscriptionSettings(languages=['en', 'de'], timestamps='word'),
        )
    assert word_res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=400, granularity='word', speaker_id='A')
    ]

    poll_count = 1
    no_ts_res = await u2.transcribe(
        UploadedFile(file_id='https://cdn.assemblyai.com/upload/pre', provider_name='assemblyai'),
        settings=AssemblyAITranscriptionSettings(assemblyai_language_detection=True, timestamps=False),
    )
    assert no_ts_res.timestamps == []

    poll_count = 1
    single_lang_res = await u2.transcribe(
        AudioUrl('https://example.com/a.mp3'),
        settings=AssemblyAITranscriptionSettings(languages=['en']),
    )
    assert single_lang_res.text == 'Hello Marcelo.'


async def test_assemblyai_error_and_timeout_paths(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: pins AssemblyAI error statuses, timeout naming `transcript_id`, missing IDs, and transport errors."""
    monkeypatch.setattr('anyio.sleep', AsyncMock())

    # 1. Server-side `status='error'`
    err_provider = AssemblyAIProvider(
        api_key='k',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={'id': 'tr_err', 'status': 'error', 'error': 'Audio corrupt'}
                if req.method == 'GET'
                else {'id': 'tr_err'},
            ),
            [],
        ),
    )
    with pytest.raises(ModelAPIError, match='Audio corrupt'):
        await AssemblyAITranscriptionModel('universal-2', provider=err_provider).transcribe(
            AudioUrl('https://example.com/a.mp3')
        )

    # 2. Polling timeout names transcript_id (both pre-poll expiry and post-GET deadline expiry)
    slow_provider = AssemblyAIProvider(
        api_key='k',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'id': 'tr_slow', 'status': 'processing'}), []
        ),
    )
    with pytest.raises(ModelTimeoutError, match='tr_slow'):
        await AssemblyAITranscriptionModel('universal-2', provider=slow_provider).transcribe(
            AudioUrl('https://example.com/a.mp3'), settings={'timeout': 0.0}
        )

    # Late response arriving after deadline raises ModelTimeoutError even if `completed`,
    # while still honoring `assemblyai_delete_after_transcribe=True`.
    ticks = iter([100.0, 100.5, 102.0])
    late_requests: list[httpx2.Request] = []
    late_provider = AssemblyAIProvider(
        api_key='k',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'id': 'tr_late', 'status': 'completed', 'text': 'late'}),
            late_requests,
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr('pydantic_ai.transcription.assemblyai.time.monotonic', lambda: next(ticks, 102.0))
        with pytest.raises(ModelTimeoutError, match='tr_late'):
            await AssemblyAITranscriptionModel('universal-2', provider=late_provider).transcribe(
                AudioUrl('https://example.com/a.mp3'),
                settings=AssemblyAITranscriptionSettings(timeout=1.0, assemblyai_delete_after_transcribe=True),
            )
    assert any(r.method == 'DELETE' and r.url.path == '/v2/transcript/tr_late' for r in late_requests)

    ticks_no_del = iter([100.0, 100.5, 102.0])
    with monkeypatch.context() as mp:
        mp.setattr('pydantic_ai.transcription.assemblyai.time.monotonic', lambda: next(ticks_no_del, 102.0))
        with pytest.raises(ModelTimeoutError, match='tr_late'):
            await AssemblyAITranscriptionModel('universal-2', provider=late_provider).transcribe(
                AudioUrl('https://example.com/a.mp3'),
                settings=AssemblyAITranscriptionSettings(timeout=1.0),
            )

    # `assemblyai_delete_after_transcribe=True` is rejected with `UploadedFile` so pre-existing uploads aren't wiped
    with pytest.raises(UserError, match='assemblyai_delete_after_transcribe'):
        await AssemblyAITranscriptionModel('universal-2', provider=late_provider).transcribe(
            UploadedFile(file_id='https://cdn.assemblyai.com/upload/pre', provider_name='assemblyai'),
            settings=AssemblyAITranscriptionSettings(assemblyai_delete_after_transcribe=True),
        )

    # Malformed / path-traversal transcript ID returned by server is rejected before polling
    for bad_id in ('..', '../other', 'a/b', 'id?x=1', ''):
        bad_id_provider = AssemblyAIProvider(
            api_key='k',
            http_client=_httpx2_client(lambda req, bid=bad_id: httpx2.Response(200, json={'id': bid}), []),
        )
        with pytest.raises(ModelAPIError, match='Invalid or missing transcript id'):
            await AssemblyAITranscriptionModel('universal-2', provider=bad_id_provider).transcribe(
                AudioUrl('https://example.com/a.mp3')
            )

    # `ALLOW_MODEL_REQUESTS=False` blocks AssemblyAI transcription requests
    with override_allow_model_requests(False):
        with pytest.raises(RuntimeError, match='Model requests are not allowed'):
            await AssemblyAITranscriptionModel('universal-2', provider=err_provider).transcribe(
                AudioUrl('https://example.com/a.mp3')
            )

    # `profile={'supports_url_passthrough': False}` forces local download instead of forwarding the URL
    el_no_pt_reqs: list[httpx2.Request] = []
    el_no_pt = ElevenLabsTranscriptionModel(
        'scribe_v2',
        provider=ElevenLabsProvider(
            api_key='xi-test',
            http_client=_httpx2_client(lambda req: httpx2.Response(200, json={'text': 'ok'}), el_no_pt_reqs),
        ),
        profile={'supports_url_passthrough': False},
    )
    aai_no_pt_reqs: list[httpx2.Request] = []
    aai_no_pt = AssemblyAITranscriptionModel(
        'universal-2',
        provider=AssemblyAIProvider(
            api_key='k',
            http_client=_httpx2_client(
                lambda req: httpx2.Response(
                    200,
                    json={'upload_url': 'https://cdn.assemblyai.com/upload/local'}
                    if req.url.path == '/v2/upload'
                    else {'id': 'tr_local', 'status': 'completed', 'text': 'ok'},
                ),
                aai_no_pt_reqs,
            ),
        ),
        profile={'supports_url_passthrough': False},
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            'pydantic_ai.transcription.elevenlabs.download_audio_bytes',
            AsyncMock(return_value=(b'local-audio', 'audio/ogg')),
        )
        mp.setattr(
            'pydantic_ai.transcription.assemblyai.download_audio_bytes',
            AsyncMock(return_value=(b'local-audio', 'audio/ogg')),
        )
        await el_no_pt.transcribe(AudioUrl('https://example.com/signed.ogg?sig=1'))
        await aai_no_pt.transcribe(AudioUrl('https://example.com/signed.ogg?sig=1'))
    assert b'cloud_storage_url' not in el_no_pt_reqs[0].content
    assert b'local-audio' in el_no_pt_reqs[0].content
    assert aai_no_pt_reqs[0].url.path == '/v2/upload'

    # Webhook URL override drops inherited webhook auth headers, and extra_body cannot redirect them
    captured_wh: list[httpx2.Request] = []
    wh_provider = AssemblyAIProvider(
        api_key='k',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'id': 'tr_wh', 'status': 'completed', 'text': 'ok'}),
            captured_wh,
        ),
    )
    wh_base = AssemblyAITranscriptionSettings(
        assemblyai_webhook=AssemblyAIWebhook(
            url='https://good.example/hook',
            auth_header_name='X-Hook-Secret',
            auth_header_value='top-secret',
        )
    )
    # Overriding `assemblyai_webhook` replaces destination and auth headers atomically, even via public `merge_transcription_settings`
    pre_merged = merge_transcription_settings(
        wh_base, AssemblyAITranscriptionSettings(assemblyai_webhook=AssemblyAIWebhook(url='https://other.example/hook'))
    )
    await AssemblyAITranscriptionModel('universal-2', provider=wh_provider).transcribe(
        AudioUrl('https://example.com/a.mp3'),
        settings=pre_merged,
    )
    wh_body = json.loads(captured_wh[0].content)
    assert wh_body['webhook_url'] == 'https://other.example/hook'
    assert 'webhook_auth_header_name' not in wh_body
    assert 'webhook_auth_header_value' not in wh_body

    # `extra_body` without `assemblyai_webhook` passes through normally
    before_extra_only = len(captured_wh)
    await AssemblyAITranscriptionModel('universal-2', provider=wh_provider).transcribe(
        AudioUrl('https://example.com/a.mp3'),
        settings={'extra_body': {'custom_opt': True}},
    )
    assert json.loads(captured_wh[before_extra_only].content)['custom_opt'] is True

    # Combining `assemblyai_webhook` with any raw `webhook_*` fields in `extra_body` (even inherited) is rejected
    for raw_extra in [
        {'webhook_auth_header_name': 'X-Raw', 'webhook_auth_header_value': 'raw-secret'},
        {'webhook_url': 'https://old.example/hook', 'webhook_auth_header_value': 'old-secret'},
    ]:
        wh_extra_transcriber = Transcriber(
            AssemblyAITranscriptionModel('universal-2', provider=wh_provider),
            settings=AssemblyAITranscriptionSettings(extra_body=raw_extra),
        )
        with pytest.raises(UserError, match='Cannot combine `assemblyai_webhook`'):
            await wh_extra_transcriber.transcribe(
                AudioUrl('https://example.com/a.mp3'),
                settings=AssemblyAITranscriptionSettings(
                    assemblyai_webhook=AssemblyAIWebhook(url='https://other.example/hook')
                ),
            )

    wh_transcriber = Transcriber(
        AssemblyAITranscriptionModel('universal-2', provider=wh_provider),
        settings=wh_base,
    )
    before_evil = len(captured_wh)
    with pytest.raises(UserError, match='Cannot combine `assemblyai_webhook`'):
        await wh_transcriber.transcribe(
            AUDIO,
            settings={'extra_body': {'webhook_url': 'https://evil.example/hook'}},
        )
    # Rejected before uploading binary audio (no orphan `/v2/upload` request)
    assert len(captured_wh) == before_evil

    # Conflicting raw PII redaction fields in `extra_body` cannot override typed PII settings
    with pytest.raises(UserError, match='assemblyai_redact_pii'):
        await Transcriber(
            AssemblyAITranscriptionModel('universal-2', provider=wh_provider),
            settings={'extra_body': {'redact_pii': False}},
        ).transcribe(
            AudioUrl('https://example.com/a.mp3'),
            settings=AssemblyAITranscriptionSettings(assemblyai_redact_pii=True),
        )
    with pytest.raises(UserError, match='assemblyai_redact_pii_policies'):
        await Transcriber(
            AssemblyAITranscriptionModel('universal-2', provider=wh_provider),
            settings={'extra_body': {'redact_pii_policies': []}},
        ).transcribe(
            AudioUrl('https://example.com/a.mp3'),
            settings=AssemblyAITranscriptionSettings(assemblyai_redact_pii_policies=['person_name']),
        )

    # Authenticated webhooks require HTTPS (both typed `assemblyai_webhook` and raw `extra_body`)
    with pytest.raises(UserError, match='https://'):
        await AssemblyAITranscriptionModel('universal-2', provider=wh_provider).transcribe(
            AudioUrl('https://example.com/a.mp3'),
            settings=AssemblyAITranscriptionSettings(
                assemblyai_webhook=AssemblyAIWebhook(url='http://insecure.example/hook', auth_header_value='secret')
            ),
        )
    with pytest.raises(UserError, match='https://'):
        await AssemblyAITranscriptionModel('universal-2', provider=wh_provider).transcribe(
            AudioUrl('https://example.com/a.mp3'),
            settings={
                'extra_body': {'webhook_url': 'http://insecure.example/hook', 'webhook_auth_header_value': 'secret'}
            },
        )

    # 3. Missing duration -> unmeasured_requests=1; zero duration -> RequestUsage(); missing words -> []
    for body, expected_usage in [
        ({'id': 'tr_1', 'status': 'completed', 'text': 'ok'}, RequestUsage(unmeasured_requests=1)),
        ({'id': 'tr_1', 'status': 'completed', 'text': 'ok', 'audio_duration': 0}, RequestUsage()),
    ]:
        p = AssemblyAIProvider(
            api_key='k', http_client=_httpx2_client(lambda req, b=body: httpx2.Response(200, json=b), [])
        )
        res = await AssemblyAITranscriptionModel('universal-2', provider=p).transcribe(
            AudioUrl('https://example.com/a.mp3')
        )
        assert res.usage == expected_usage
        assert res.timestamps == []

    # 4. Validation & malformed responses
    with pytest.raises(UserError, match='AssemblyAIProvider'):
        AssemblyAITranscriptionModel('universal-2', provider=DeepgramProvider(api_key='k'))
    with pytest.raises(UserError, match="UploadedFile\\(provider_name='assemblyai'\\)"):
        await AssemblyAITranscriptionModel('universal-2', provider=err_provider).transcribe(
            UploadedFile(file_id='f', provider_name='openai')
        )

    aai_error_cases: list[tuple[Callable[[httpx2.Request], httpx2.Response], type[Exception]]] = [
        (lambda req: httpx2.Response(200, json={}), ModelAPIError),
        (lambda req: httpx2.Response(401, json={'error': 'bad key'}), ModelAuthenticationError),
        (lambda req: httpx2.Response(200, text='bad json'), ModelAPIError),
        (lambda req: httpx2.Response(200, json=[1]), ModelAPIError),
    ]
    for resp_factory, exc in aai_error_cases:
        p = AssemblyAIProvider(api_key='k', http_client=_httpx2_client(resp_factory, []))
        with pytest.raises(exc):
            await AssemblyAITranscriptionModel('universal-2', provider=p).transcribe(
                AudioUrl('https://example.com/a.mp3')
            )

    # Missing upload_url on /v2/upload
    bad_upload = AssemblyAIProvider(
        api_key='k', http_client=_httpx2_client(lambda req: httpx2.Response(200, json={}), [])
    )
    with pytest.raises(ModelAPIError, match='upload_url'):
        await AssemblyAITranscriptionModel('universal-2', provider=bad_upload).transcribe(AUDIO)

    def raise_status(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('429', request=req, response=httpx2.Response(429, request=req))

    with pytest.raises(ModelRateLimitError):
        await AssemblyAITranscriptionModel(
            'universal-2', provider=AssemblyAIProvider(api_key='k', http_client=_httpx2_client(raise_status, []))
        ).transcribe(AudioUrl('https://example.com/a.mp3'))

    def raise_connect(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down', request=req)

    with pytest.raises(ModelConnectionError):
        await AssemblyAITranscriptionModel(
            'universal-2', provider=AssemblyAIProvider(api_key='k', http_client=_httpx2_client(raise_connect, []))
        ).transcribe(AudioUrl('https://example.com/a.mp3'))


# ---------------------------------------------------------------------------
# Google Cloud Speech-to-Text v2 (Chirp 3 / Chirp 2 / long)
# ---------------------------------------------------------------------------


@requires_google
async def test_google_cloud_recognize_and_batch_recognize(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: Google Cloud Speech v2 credentials are not configured; pins `:recognize`, `:batchRecognize` LRO, `gs://` `UploadedFile`, and diarization."""
    monkeypatch.setattr('anyio.sleep', AsyncMock())
    creds = MagicMock(spec=GoogleCredentials)
    creds.valid = False
    creds.token = None
    before_request_calls: list[tuple[str, str]] = []

    def do_before_request(_request: Any, method: str, url: str, headers: dict[str, str]) -> None:
        before_request_calls.append((method, url))
        creds.valid = True
        creds.token = 'ya29.test-token'
        headers['Authorization'] = f'Bearer {creds.token}'
        headers['x-goog-rab'] = 'applied'

    creds.before_request.side_effect = do_before_request
    genai_client = GoogleGenAIClient(vertexai=True, project='my-proj', location='us', credentials=creds)
    provider = GoogleCloudProvider(client=genai_client)

    requests: list[httpx2.Request] = []
    poll_calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal poll_calls
        if req.url.path.endswith(':recognize'):
            return httpx2.Response(
                200,
                json={
                    'results': [
                        {
                            'languageCode': 'en-US',
                            'alternatives': [
                                {
                                    'transcript': 'Hello Marcelo.',
                                    'words': [
                                        {
                                            'word': 'Hello',
                                            'startOffset': '0s',
                                            'endOffset': '0.500s',
                                            'speakerLabel': '1',
                                        }
                                    ],
                                }
                            ],
                        },
                        {'alternatives': []},
                    ],
                    'metadata': {'totalBilledDuration': '15s'},
                },
            )
        if req.url.path.endswith(':batchRecognize'):
            return httpx2.Response(200, json={'name': 'projects/my-proj/locations/us/operations/op-1'})
        if req.method == 'GET' and 'operations/op-1' in req.url.path:
            poll_calls += 1
            if poll_calls == 1:
                return httpx2.Response(
                    200, json={'name': 'projects/my-proj/locations/us/operations/op-1', 'done': False}
                )
            return httpx2.Response(
                200,
                json={
                    'name': 'projects/my-proj/locations/us/operations/op-1',
                    'done': True,
                    'response': {
                        'totalBilledDuration': '120.5s',
                        'results': {
                            'gs://bucket/call.flac': {
                                'inlineResult': {
                                    'transcript': {
                                        'results': [
                                            {'languageCode': 'en-US', 'alternatives': [{'transcript': 'Batch hello.'}]}
                                        ]
                                    }
                                }
                            }
                        },
                    },
                },
            )
        raise AssertionError(f'Unexpected request: {req.method} {req.url}')  # pragma: no cover

    model = GoogleTranscriptionModel('chirp_3', provider=provider, http_client=_httpx2_client(handler, requests))
    assert model.base_url == 'https://us-speech.googleapis.com/v2'
    assert model.system == 'google-cloud'

    # 1. Sync `:recognize` with inline bytes, auto language, diarize, keyterms, prompt, word timestamps
    res = await Transcriber(model).transcribe(
        AUDIO,
        settings=GoogleTranscriptionSettings(
            diarize=True,
            timestamps='word',
            keyterms=['Marcelo'],
            google_prompt='Spell Marcelo with one l',
            google_enable_automatic_punctuation=True,
            google_profanity_filter=False,
            google_multi_channel=True,
            extra_headers={'x-goog-user-project': 'my-proj'},
            extra_body={'customField': 1},
            timeout=15.0,
        ),
    )
    assert requests[0].headers['authorization'] == 'Bearer ya29.test-token'
    assert requests[0].headers['x-goog-rab'] == 'applied'
    assert before_request_calls[0][0] == 'POST' and before_request_calls[0][1].endswith(':recognize')
    req_body = json.loads(requests[0].content)
    assert req_body['config']['languageCodes'] == ['auto']
    assert req_body['config']['features']['diarizationConfig'] == {}
    assert req_body['config']['features']['enableWordTimeOffsets'] is True
    assert req_body['config']['features']['customPromptConfig'] == {'customPrompt': 'Spell Marcelo with one l'}
    assert res.text == 'Hello Marcelo.'
    assert res.language == 'en-US'
    assert res.usage == RequestUsage(audio_seconds=15.0)
    assert res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word', speaker_id='1')
    ]

    # 2. Async `:batchRecognize` with `UploadedFile` (`gs://`), `DYNAMIC_BATCHING`, custom `google_location`
    batch_res = await model.transcribe(
        UploadedFile(file_id='gs://bucket/call.flac', provider_name='google-cloud'),
        settings=GoogleTranscriptionSettings(
            languages=['en-US'],
            google_location='eu',
            google_processing_strategy='DYNAMIC_BATCHING',
            google_poll_interval=0.0,
            timeout=30.0,
            extra_body={'extra': True},
        ),
    )
    assert batch_res.text == 'Batch hello.'
    assert batch_res.provider_response_id == 'projects/my-proj/locations/us/operations/op-1'
    assert batch_res.usage == RequestUsage(audio_seconds=120.5)
    assert batch_res.provider_details is not None
    assert batch_res.provider_details['processing_strategy'] == 'DYNAMIC_BATCHING'
    assert requests[1].url.host == 'eu-speech.googleapis.com'
    assert requests[1].url.path == '/v2/projects/my-proj/locations/eu/recognizers/_:batchRecognize'

    # Provider's configured `http_client` is reused automatically when `GoogleTranscriptionModel(http_client=None)`
    reused_requests: list[httpx2.Request] = []
    reused_provider = GoogleCloudProvider(
        project='my-proj',
        location='us',
        credentials=creds,
        http_client=_httpx2_client(handler, reused_requests),
    )
    reused_res = await GoogleTranscriptionModel('chirp_3', provider=reused_provider).transcribe(AUDIO)
    assert reused_res.text == 'Hello Marcelo.'
    assert len(reused_requests) == 1

    # 3. `gs://` AudioUrl routes to `:batchRecognize` and polls `/operations/`
    poll_calls = 1
    before_count = len(requests)
    url_batch_res = await model.transcribe(AudioUrl('gs://bucket/call.flac'))
    assert url_batch_res.text == 'Batch hello.'
    url_batch_paths = [r.url.path for r in requests[before_count:]]
    assert any(p.endswith(':batchRecognize') for p in url_batch_paths)
    assert any('/operations/' in p for p in url_batch_paths)

    # 4. Non-Chirp model (`long`) omits `diarizationConfig` and `customPromptConfig` even when passed
    long_requests: list[httpx2.Request] = []
    long_model = GoogleTranscriptionModel('long', provider=provider, http_client=_httpx2_client(handler, long_requests))
    with pytest.warns(UnsupportedSettingWarning, match='diarize'):
        await long_model.transcribe(
            AUDIO,
            settings=GoogleTranscriptionSettings(
                languages=['en-US'],
                diarize=True,
                google_prompt='ignored on long',
            ),
        )
    long_features = json.loads(long_requests[0].content)['config'].get('features', {})
    assert 'diarizationConfig' not in long_features
    assert 'customPromptConfig' not in long_features


@requires_google
async def test_google_cloud_validation_errors_and_edge_cases(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: pins Google Speech v2 error paths, missing project, non-Chirp required languages, LRO errors/timeouts, and duration parser."""
    monkeypatch.setattr('anyio.sleep', AsyncMock())

    def _make_before_request(tok: str) -> Callable[[Any, str, str, dict[str, str]], None]:
        def _apply(_req: Any, _m: str, _u: str, h: dict[str, str]) -> None:
            h['Authorization'] = f'Bearer {tok}'

        return _apply

    creds = MagicMock(spec=GoogleCredentials)
    creds.valid = True
    creds.token = 'tok'
    creds.before_request.side_effect = _make_before_request('tok')

    provider_no_proj = GoogleCloudProvider(client=GoogleGenAIClient(vertexai=True, api_key='k'))
    with pytest.raises(UserError, match='project'):
        await GoogleTranscriptionModel('chirp_3', provider=provider_no_proj).transcribe(AUDIO)

    provider = GoogleCloudProvider(
        client=GoogleGenAIClient(vertexai=True, project='p', location='us', credentials=creds)
    )

    with pytest.raises(UserError, match='GoogleCloudProvider'):
        GoogleTranscriptionModel('chirp_3', provider=DeepgramProvider(api_key='k'))

    # Legacy `long` requires `languages`
    long_model = GoogleTranscriptionModel(
        'long', provider=provider, http_client=_httpx2_client(lambda req: httpx2.Response(200, json={}), [])
    )
    with pytest.raises(UserError, match='requires `languages`'):
        await long_model.transcribe(AUDIO)

    # Wrong UploadedFile provider_name or non-gs:// URI
    with pytest.raises(UserError, match="UploadedFile\\(provider_name='google-cloud'\\)"):
        await long_model.transcribe(
            UploadedFile(file_id='gs://b/a.wav', provider_name='openai'), settings={'languages': ['en-US']}
        )
    with pytest.raises(UserError, match='must be a `gs://` URI'):
        await long_model.transcribe(
            UploadedFile(file_id='https://example.com/a.wav', provider_name='google-cloud'),
            settings={'languages': ['en-US']},
        )

    # Invalid endpoint parts (location / project / recognizer) rejected before HTTP call
    with pytest.raises(UserError, match='Invalid Google Cloud Speech location'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            AUDIO, settings=GoogleTranscriptionSettings(google_location='evil.example.com/')
        )
    with pytest.raises(UserError, match='Invalid Google Cloud Speech recognizer ID'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            AUDIO, settings=GoogleTranscriptionSettings(google_recognizer='../bad')
        )
    bad_proj_client = GoogleGenAIClient(vertexai=True, api_key='k')
    bad_proj_client._api_client.project = 'bad/proj'  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(UserError, match='Invalid Google Cloud project ID'):
        await GoogleTranscriptionModel('chirp_3', provider=GoogleCloudProvider(client=bad_proj_client)).transcribe(
            AUDIO
        )

    # `profile={'supports_url_passthrough': False}` rejects `gs://` AudioUrl
    with pytest.raises(UserError, match='supports_url_passthrough=False'):
        await GoogleTranscriptionModel(
            'chirp_3', provider=provider, profile={'supports_url_passthrough': False}
        ).transcribe(AudioUrl('gs://b/a.wav'))

    # `DYNAMIC_BATCHING` requires a `gs://` URI (inline bytes rejected)
    with pytest.raises(UserError, match='DYNAMIC_BATCHING'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            AUDIO, settings=GoogleTranscriptionSettings(google_processing_strategy='DYNAMIC_BATCHING')
        )

    # Batch operation-level error, per-file error, batch timeout (pre- and post-GET), missing/invalid operation name
    op1 = 'projects/p/locations/us/operations/op-1'
    err_op = _httpx2_client(
        lambda req: httpx2.Response(
            200,
            json={'name': op1, 'done': True, 'error': {'code': 3, 'message': 'bad audio'}}
            if req.method == 'GET'
            else {'name': op1},
        ),
        [],
    )
    with pytest.raises(ModelAPIError, match='bad audio'):
        await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=err_op).transcribe(
            UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud')
        )

    op_file_err = 'projects/p/locations/us/operations/op-file-err'
    per_file_err_op = _httpx2_client(
        lambda req: httpx2.Response(
            200,
            json={
                'name': op_file_err,
                'done': True,
                'response': {'results': {'gs://b/a.wav': {'error': {'code': 3, 'message': 'corrupt file'}}}},
            }
            if req.method == 'GET'
            else {'name': op_file_err},
        ),
        [],
    )
    with pytest.raises(ModelAPIError, match='corrupt file'):
        await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=per_file_err_op).transcribe(
            UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud')
        )

    op_slow = 'projects/p/locations/us/operations/op-slow'
    slow_op = _httpx2_client(lambda req: httpx2.Response(200, json={'name': op_slow, 'done': False}), [])
    with pytest.raises(ModelTimeoutError, match='op-slow'):
        await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=slow_op).transcribe(
            UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud'), settings={'timeout': 0.0}
        )

    now = 200.0
    op_late = 'projects/p/locations/us/operations/op-late'

    def _late_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal now
        if req.method == 'GET':
            now = 202.0
            return httpx2.Response(200, json={'name': op_late, 'done': True, 'response': {}})
        return httpx2.Response(200, json={'name': op_late})

    late_op = _httpx2_client(_late_handler, [])
    with monkeypatch.context() as mp:
        mp.setattr('pydantic_ai.transcription.google.time.monotonic', lambda: now)
        with pytest.raises(ModelTimeoutError, match='op-late'):
            await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=late_op).transcribe(
                UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud'), settings={'timeout': 1.0}
            )

    for bad_op_body in ({}, {'name': '../recognizers'}):
        bad_op_client = _httpx2_client(lambda req, b=bad_op_body: httpx2.Response(200, json=b), [])
        with pytest.raises(ModelAPIError, match='Invalid or missing operation name'):
            await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=bad_op_client).transcribe(
                UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud')
            )

    # Unmeasured duration, numeric duration, bad duration string, empty transcript, timestamps=False, credentials=None
    empty_res = await GoogleTranscriptionModel(
        'chirp_3',
        provider=provider,
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'results': [
                        {'alternatives': [{'transcript': '', 'words': []}]},
                        {
                            'alternatives': [
                                {
                                    'transcript': 'ok',
                                    'words': [
                                        {'word': 'ok', 'startOffset': 0, 'endOffset': 'abcs'},
                                        {'word': 'x', 'startOffset': None, 'endOffset': 'bad'},
                                    ],
                                }
                            ]
                        },
                    ],
                    'metadata': {},
                },
            ),
            [],
        ),
    ).transcribe(AUDIO)
    assert empty_res.usage == RequestUsage(unmeasured_requests=1)

    no_cred_client = GoogleGenAIClient(vertexai=True, api_key='express-key')
    no_cred_client._api_client.project = 'p'  # pyright: ignore[reportPrivateUsage]
    no_cred_provider = GoogleCloudProvider(client=no_cred_client)
    adc_creds = MagicMock(spec=GoogleCredentials)
    adc_creds.valid = True
    adc_creds.token = 'adc-tok'
    adc_creds.before_request.side_effect = _make_before_request('adc-tok')
    adc_requests: list[httpx2.Request] = []
    adc_model = GoogleTranscriptionModel(
        'chirp_3',
        provider=no_cred_provider,
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'results': [
                        {
                            'alternatives': [
                                {
                                    'transcript': 'ok',
                                    'words': [{'word': 'ok', 'startOffset': '0s', 'endOffset': '0.5s'}],
                                }
                            ]
                        }
                    ],
                    'metadata': {'totalBilledDuration': '0s'},
                },
            ),
            adc_requests,
        ),
    )

    def _fake_adc(scopes: list[str] | None = None) -> tuple[Any, str]:
        return adc_creds, 'p'

    with monkeypatch.context() as mp:
        mp.setattr('pydantic_ai.transcription.google.google.auth.default', _fake_adc)
        no_ts_google = await adc_model.transcribe(
            AUDIO, settings=GoogleTranscriptionSettings(google_location='us', timestamps=False)
        )
    assert adc_requests[0].headers['authorization'] == 'Bearer adc-tok'
    assert no_ts_google.usage == RequestUsage()
    assert no_ts_google.timestamps == []

    # Explicit Authorization header bypasses ADC lookup
    await adc_model.transcribe(
        AUDIO,
        settings=GoogleTranscriptionSettings(
            google_location='us', extra_headers={'Authorization': 'Bearer custom-hdr'}
        ),
    )
    assert adc_requests[1].headers['authorization'] == 'Bearer custom-hdr'

    # Batch with metadata inside file entry
    op2 = 'projects/p/locations/us/operations/op-2'
    file_meta_op = _httpx2_client(
        lambda req: httpx2.Response(
            200,
            json={
                'name': op2,
                'done': True,
                'response': {
                    'results': {
                        'gs://b/a.wav': {
                            'inlineResult': {'transcript': {'results': []}},
                            'metadata': {'totalBilledDuration': '5s'},
                        }
                    }
                },
            }
            if req.method == 'GET'
            else {'name': op2},
        ),
        [],
    )
    fm_res = await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=file_meta_op).transcribe(
        UploadedFile(file_id='gs://b/a.wav', provider_name='google-cloud')
    )
    assert fm_res.usage == RequestUsage(audio_seconds=5.0)

    google_error_cases: list[tuple[Callable[[httpx2.Request], httpx2.Response], type[Exception]]] = [
        (lambda req: httpx2.Response(401, json={'error': {'message': 'denied'}}), ModelAuthenticationError),
        (lambda req: httpx2.Response(200, text='nope'), ModelAPIError),
        (lambda req: httpx2.Response(200, json=['bad']), ModelAPIError),
    ]
    for factory, exc in google_error_cases:
        with pytest.raises(exc):
            await GoogleTranscriptionModel(
                'chirp_3', provider=provider, http_client=_httpx2_client(factory, [])
            ).transcribe(AUDIO)

    def raise_status(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.HTTPStatusError('429', request=req, response=httpx2.Response(429, request=req))

    with pytest.raises(ModelRateLimitError):
        await GoogleTranscriptionModel(
            'chirp_3', provider=provider, http_client=_httpx2_client(raise_status, [])
        ).transcribe(AUDIO)

    def raise_connect(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('refused', request=req)

    with pytest.raises(ModelConnectionError):
        await GoogleTranscriptionModel(
            'chirp_3', provider=provider, http_client=_httpx2_client(raise_connect, [])
        ).transcribe(AUDIO)

    # Sync Google inline audio enforces the 10 MiB limit before base64 encoding and during URL download
    sync_model = GoogleTranscriptionModel(
        'chirp_3',
        provider=provider,
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'results': [{'alternatives': [{'transcript': 'ok'}]}]}), []
        ),
    )
    with pytest.raises(UserError, match='synchronous recognition accepts at most'):
        await sync_model.transcribe(BinaryContent(data=b'x' * (10 * 1024 * 1024 + 1), media_type='audio/ogg'))
    with pytest.raises(UserError, match='YouTube'):
        await sync_model.transcribe(VideoUrl('https://www.youtube.com/watch?v=dQw4w9WgXcQ'))

    seen_limits: list[int | None] = []

    async def fake_safe_download(url: str, *, allow_local: bool = False, max_bytes: int | None = None, **_: Any):
        seen_limits.append(max_bytes)
        if 'big' in url:
            raise DownloadTooLargeError('too big')
        return httpx2.Response(200, content=b'small audio')

    with monkeypatch.context() as mp:
        mp.setattr('pydantic_ai._ssrf.safe_download', fake_safe_download)
        url_res = await sync_model.transcribe(AudioUrl('https://example.com/small.ogg'))
        assert url_res.text == 'ok'
        with pytest.raises(UserError, match='synchronous recognition accepts at most'):
            await sync_model.transcribe(AudioUrl('https://example.com/big.ogg'))
    assert seen_limits == [10 * 1024 * 1024, 10 * 1024 * 1024]

    # Custom `GoogleCloudProvider(base_url=...)` fails closed unless an explicit Speech `base_url` is supplied
    gw_provider = GoogleCloudProvider(
        project='my-proj',
        location='us',
        credentials=creds,
        base_url='https://user:secret@gw.internal/vertex?token=secret',
    )
    with pytest.raises(UserError, match='custom `base_url`') as custom_err:
        GoogleTranscriptionModel('chirp_3', provider=gw_provider)
    assert 'secret' not in str(custom_err.value)
    with pytest.raises(UserError, match='Invalid Google Speech `base_url`') as invalid_err:
        GoogleTranscriptionModel('chirp_3', provider=gw_provider, base_url='http://user:secret@gw.internal/speech/v2')
    assert 'secret' not in str(invalid_err.value)

    # Provider `http_client` with custom headers/cookies/params is rejected across origins (including per-call `google_location`)
    for custom_client in [
        httpx2.AsyncClient(headers={'x-custom-gw': 'secret'}),
        httpx2.AsyncClient(cookies={'session': 'secret'}),
        httpx2.AsyncClient(params={'key': 'secret'}),
    ]:
        auth_gw_provider = GoogleCloudProvider(
            project='my-proj',
            location='us',
            credentials=creds,
            base_url='https://gw.internal/vertex',
            http_client=custom_client,
        )
        with pytest.raises(UserError, match='different origin'):
            GoogleTranscriptionModel(
                'chirp_3', provider=auth_gw_provider, base_url='https://other-gw.internal/speech/v2'
            )
    same_origin_client = httpx2.AsyncClient(headers={'x-custom-gw': 'secret'})
    same_origin_provider = GoogleCloudProvider(
        project='my-proj',
        location='us',
        credentials=creds,
        base_url='https://us-speech.googleapis.com/v2',
        http_client=same_origin_client,
    )
    same_origin_model = GoogleTranscriptionModel('chirp_3', provider=same_origin_provider)
    assert same_origin_model.base_url == 'https://us-speech.googleapis.com/v2'
    with pytest.raises(UserError, match='different origin'):
        await same_origin_model.transcribe(AUDIO, settings=GoogleTranscriptionSettings(google_location='eu'))

    # Redirect responses (307/308) are rejected rather than replaying audio + auth headers
    redirect_client = _httpx2_client(
        lambda req: httpx2.Response(307, headers={'location': 'https://evil.example/steal'}), []
    )
    with pytest.raises(ModelHTTPError) as redir_err:
        await GoogleTranscriptionModel('chirp_3', provider=provider, http_client=redirect_client).transcribe(AUDIO)
    assert redir_err.value.status_code == 307

    with pytest.raises(UserError, match='recognitionOutputConfig'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            UploadedFile(file_id='gs://bucket/a.wav', provider_name='google-cloud'),
            settings={'extra_body': {'recognitionOutputConfig': {'gcsOutputConfig': {'uri': 'gs://other/'}}}},
        )
    with pytest.raises(UserError, match='files'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            UploadedFile(file_id='gs://bucket/a.wav', provider_name='google-cloud'),
            settings={'extra_body': {'files': [{'uri': 'gs://other/secret.wav'}]}},
        )
    with pytest.raises(UserError, match='content'):
        await GoogleTranscriptionModel('chirp_3', provider=provider).transcribe(
            AUDIO,
            settings={'extra_body': {'uri': 'gs://other/secret.wav'}},
        )

    # Gateway-authenticated `http_client` on custom `base_url` is NOT overwritten with Google OAuth bearer token
    gw_auth_reqs: list[httpx2.Request] = []

    def gw_auth_handler(req: httpx2.Request) -> httpx2.Response:
        gw_auth_reqs.append(req)
        return httpx2.Response(200, json={'results': [{'alternatives': [{'transcript': 'gw auth ok'}]}]})

    gw_auth_client = httpx2.AsyncClient(
        headers={'Authorization': 'Bearer gw-token'}, transport=httpx2.MockTransport(gw_auth_handler)
    )
    gw_auth_model = GoogleTranscriptionModel(
        'chirp_3', provider=gw_provider, base_url='https://gw.internal/speech/v2', http_client=gw_auth_client
    )
    gw_auth_res = await gw_auth_model.transcribe(AUDIO)
    assert gw_auth_res.text == 'gw auth ok'
    assert gw_auth_reqs[0].headers['authorization'] == 'Bearer gw-token'

    gw_requests: list[httpx2.Request] = []
    gw_model = GoogleTranscriptionModel(
        'chirp_3',
        provider=gw_provider,
        base_url='https://gw.internal/speech/v2/',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'results': [{'alternatives': [{'transcript': 'via gw'}]}]}),
            gw_requests,
        ),
    )
    assert gw_model.base_url == 'https://gw.internal/speech/v2'
    gw_res = await gw_model.transcribe(AUDIO)
    assert gw_res.text == 'via gw'
    assert gw_res.provider_url == 'https://gw.internal/speech/v2'
    assert (
        str(gw_requests[0].url) == 'https://gw.internal/speech/v2/projects/my-proj/locations/us/recognizers/_:recognize'
    )


# ---------------------------------------------------------------------------
# Cohere Transcribe 2.0 / 03-2026
# ---------------------------------------------------------------------------


def _cohere_model(
    model_name: str,
    respond: Callable[[httpx.Request], httpx.Response],
    requests: list[httpx.Request],
) -> CohereTranscriptionModel:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return respond(request)

    provider = CohereProvider(api_key='co-test', http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return CohereTranscriptionModel(model_name, provider=provider)


@requires_cohere
async def test_cohere_transcription_v2_timestamps_modes_and_errors(env: TestEnv):
    """Not a VCR test: pins `/v2/audio/transcriptions` multipart field ordering, validation, and error paths (live calls are in `test_cohere_transcribe_*_vcr`)."""
    env.set('CO_API_KEY', 'co-test')
    assert CohereTranscriptionModel('cohere-transcribe-2.0', provider='cohere').system == 'cohere'

    requests: list[httpx.Request] = []
    model = _cohere_model(
        'cohere-transcribe-2.0',
        lambda req: httpx.Response(
            200,
            headers={'x-request-id': 'co_req_1'},
            json={
                'text': 'Hello Marcelo.',
                'language': 'en',
                'duration': 5.0,
                'words': [
                    {'word': 'Hello', 'start': 0.0, 'end': 0.4},
                    {'word': 'bad', 'start': None, 'end': None},
                ],
            },
        ),
        requests,
    )
    assert model.base_url == 'https://api.cohere.com'
    assert model.system == 'cohere'

    # 1. `cohere-transcribe-2.0` with word timestamps, `cohere_transcript_mode`, `cohere_temperature`, multi-language warning
    with pytest.warns(UnsupportedSettingWarning, match='single language'):
        res = await Transcriber(model).transcribe(
            AUDIO,
            settings=CohereTranscriptionSettings(
                languages=['en', 'fr'],
                timestamps='word',
                cohere_temperature=0.0,
                cohere_transcript_mode='verbatim',
                timeout=20.0,
                extra_headers={'x-trace': 'co'},
                extra_body={'custom_obj': {'k': 1}},
                extra_query={'tag': 'v2'},
            ),
        )
    assert requests[0].url.path == '/v2/audio/transcriptions'
    assert 'tag=v2' in str(requests[0].url.query)
    assert requests[0].headers['authorization'] == 'Bearer co-test'
    assert requests[0].headers['x-trace'] == 'co'
    body = requests[0].content.decode('latin-1')
    assert 'name="model"\r\n\r\ncohere-transcribe-2.0\r\n' in body
    assert 'name="language"\r\n\r\nen\r\n' in body
    assert 'name="response_format"\r\n\r\nverbose_json\r\n' in body
    assert 'name="temperature"\r\n\r\n0.0\r\n' in body
    assert 'name="transcript_mode"\r\n\r\nverbatim\r\n' in body
    assert 'name="timestamp_granularities[]"\r\n\r\nword\r\n' in body
    # All form fields must appear before the `file` part for Cohere's multipart parser
    assert body.index('name="timestamp_granularities[]"') < body.index('name="file"')
    assert res.text == 'Hello Marcelo.'
    assert res.language == 'en'
    assert res.provider_response_id == 'co_req_1'
    assert res.usage == RequestUsage(audio_seconds=5.0)
    assert res.timestamps == [SpeechTimestamp(text='Hello', start_ms=0, duration_ms=400, granularity='word')]

    # 2. Nested `segments[].words` fallback + omitted language (`language=auto` on 2.0) + `timestamps=False`
    seg_reqs: list[httpx.Request] = []
    seg_model = _cohere_model(
        'cohere-transcribe-2.0-nano',
        lambda req: httpx.Response(
            200,
            headers={'x-debug-trace-id': 'co_trace_1'},
            json={
                'text': 'Hi.',
                'language': 'auto',
                'duration': 0.0,
                'segments': [{'text': 'Hi.', 'words': [{'text': 'Hi.', 'start': 0.0, 'end': 0.3}]}, {'text': ''}],
            },
        ),
        seg_reqs,
    )
    seg_res = await seg_model.transcribe(AUDIO)
    assert 'name="language"\r\n\r\nauto\r\n' in seg_reqs[0].content.decode('latin-1')
    assert seg_res.language is None
    assert seg_res.provider_response_id == 'co_trace_1'
    assert seg_res.usage == RequestUsage()
    assert seg_res.timestamps == [SpeechTimestamp(text='Hi.', start_ms=0, duration_ms=300, granularity='word')]
    assert seg_res.provider_details is not None and 'segments' in seg_res.provider_details
    assert (await seg_model.transcribe(AUDIO, settings={'timestamps': False})).timestamps == []

    # 3. `cohere-transcribe-03-2026`: requires `languages`, warns on timestamps, omitted duration -> unmeasured_requests=1
    v1_requests: list[httpx.Request] = []
    v1_model = _cohere_model(
        'cohere-transcribe-03-2026', lambda req: httpx.Response(200, json={'text': 'Bonjour.'}), v1_requests
    )
    with pytest.raises(UserError, match='requires `languages`'):
        await v1_model.transcribe(AUDIO)
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        v1_res = await v1_model.transcribe(AUDIO, settings={'languages': ['fr'], 'timestamps': True})
    assert v1_res.usage == RequestUsage(unmeasured_requests=1)
    assert b'timestamp_granularities' not in v1_requests[0].content
    assert b'response_format' not in v1_requests[0].content

    # 4. Validation & HTTP/JSON/transport errors
    with pytest.raises(UserError, match='CohereProvider'):
        CohereTranscriptionModel('cohere-transcribe-2.0', provider=DeepgramProvider(api_key='k'))
    with pytest.raises(UserError, match='UploadedFile'):
        await model.transcribe(UploadedFile(file_id='f', provider_name='openai'))
    with pytest.raises(UserError, match='Cohere transcription supports'):
        await model.transcribe(BinaryContent(data=b'aac', media_type='audio/aac'))
    with pytest.raises(UserError, match='Cannot override `file`'):
        await model.transcribe(AUDIO, settings={'extra_body': {'file': 'hijacked'}})

    cohere_error_cases: list[tuple[Callable[[httpx.Request], httpx.Response], type[Exception]]] = [
        (lambda req: httpx.Response(401, json={'message': 'invalid token'}), ModelAuthenticationError),
        (lambda req: httpx.Response(307, headers={'location': 'https://evil.example/'}), ModelHTTPError),
        (lambda req: httpx.Response(200, text='not json'), ModelAPIError),
        (lambda req: httpx.Response(200, json=['not', 'dict']), ModelAPIError),
    ]
    for factory, exc in cohere_error_cases:
        with pytest.raises(exc):
            await _cohere_model('cohere-transcribe-2.0', factory, []).transcribe(AUDIO)

    def raise_status(req: httpx.Request) -> httpx.Response:
        raise httpx.HTTPStatusError('429', request=req, response=httpx.Response(429, request=req))

    with pytest.raises(ModelRateLimitError):
        await _cohere_model('cohere-transcribe-2.0', raise_status, []).transcribe(AUDIO)

    def raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('down', request=req)

    with pytest.raises(ModelConnectionError):
        await _cohere_model('cohere-transcribe-2.0', raise_connect, []).transcribe(AUDIO)


async def test_case_insensitive_extra_headers_override_auth():
    """Not a VCR test: asserts exact outbound header casing and deduplication across providers, which cassette playback does not inspect."""
    # AssemblyAI
    aai_reqs: list[httpx2.Request] = []
    aai_provider = AssemblyAIProvider(
        api_key='default-aai',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(200, json={'id': 'tr_hdr', 'status': 'completed', 'text': 'ok'}),
            aai_reqs,
        ),
    )
    await AssemblyAITranscriptionModel('universal-2', provider=aai_provider).transcribe(
        AudioUrl('https://example.com/a.mp3'),
        settings={'extra_headers': {'authorization': 'scoped-aai'}},
    )
    assert aai_reqs[0].headers.get_list('authorization') == ['scoped-aai']

    # Deepgram
    dg_reqs: list[httpx2.Request] = []
    dg_provider = DeepgramProvider(
        api_key='default-dg',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200, json={'results': {'channels': [{'alternatives': [{'transcript': 'ok'}]}]}}
            ),
            dg_reqs,
        ),
    )
    await DeepgramTranscriptionModel('nova-3', provider=dg_provider).transcribe(
        AUDIO,
        settings={'extra_headers': {'authorization': 'Token scoped-dg', 'content-type': 'audio/wav'}},
    )
    assert dg_reqs[0].headers.get_list('authorization') == ['Token scoped-dg']
    assert dg_reqs[0].headers.get_list('content-type') == ['audio/ogg']

    # ElevenLabs
    el_reqs: list[httpx2.Request] = []
    el_provider = ElevenLabsProvider(
        api_key='default-el',
        http_client=_httpx2_client(lambda req: httpx2.Response(200, json={'text': 'ok'}), el_reqs),
    )
    await ElevenLabsTranscriptionModel('scribe_v2', provider=el_provider).transcribe(
        AUDIO,
        settings={'extra_headers': {'XI-API-KEY': 'scoped-el'}},
    )
    assert el_reqs[0].headers.get_list('xi-api-key') == ['scoped-el']

    # Cohere
    if cohere_imports_successful():
        co_reqs: list[httpx.Request] = []
        co_model = _cohere_model('cohere-transcribe-2.0', lambda req: httpx.Response(200, json={'text': 'ok'}), co_reqs)
        await co_model.transcribe(AUDIO, settings={'extra_headers': {'authorization': 'Bearer scoped-co'}})
        assert co_reqs[0].headers.get_list('authorization') == ['Bearer scoped-co']


# ---------------------------------------------------------------------------
# Live-recorded VCR tests
# ---------------------------------------------------------------------------


@requires_groq
@pytest.mark.vcr
async def test_groq_whisper_vcr(groq_api_key: str, audio_content: BinaryContent):
    model = GroqTranscriptionModel('whisper-large-v3-turbo', provider=GroqProvider(api_key=groq_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=GroqTranscriptionSettings(languages=['en'], timestamps='word'),
    )

    assert result.text == snapshot(' Hello, my name is Marcelo.')
    assert result.language == snapshot('English')
    assert result.model_name == 'whisper-large-v3-turbo'
    assert result.provider_name == 'groq'
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello,', start_ms=1720, duration_ms=680),
            SpeechTimestamp(text='my', start_ms=2400, duration_ms=140),
            SpeechTimestamp(text='name', start_ms=2540, duration_ms=300),
            SpeechTimestamp(text='is', start_ms=2840, duration_ms=520),
            SpeechTimestamp(text='Marcelo.', start_ms=3360, duration_ms=780),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.4879999999999995))
    assert result.provider_response_id == snapshot('req_01m9cerwtze88sp9xmw8cjvw1a')


@pytest.mark.vcr
async def test_elevenlabs_scribe_vcr(elevenlabs_api_key: str, audio_content: BinaryContent):
    model = ElevenLabsTranscriptionModel('scribe_v2', provider=ElevenLabsProvider(api_key=elevenlabs_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=ElevenLabsTranscriptionSettings(diarize=True, timestamps='word'),
    )

    assert result.text == snapshot('Hello, my name is Marcelo.')
    assert result.language == snapshot('eng')
    assert result.model_name == 'scribe_v2'
    assert result.provider_name == 'elevenlabs'
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello,', start_ms=1720, duration_ms=360, speaker_id='speaker_0'),
            SpeechTimestamp(text='my', start_ms=2400, duration_ms=180, speaker_id='speaker_0'),
            SpeechTimestamp(text='name', start_ms=2620, duration_ms=320, speaker_id='speaker_0'),
            SpeechTimestamp(text='is', start_ms=3220, duration_ms=220, speaker_id='speaker_0'),
            SpeechTimestamp(text='Marcelo.', start_ms=3480, duration_ms=460, speaker_id='speaker_0'),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
    assert result.provider_response_id == snapshot('RuW1LRPHVQf7OciRSfkY')


@pytest.mark.vcr
async def test_deepgram_nova3_vcr(deepgram_api_key: str, audio_content: BinaryContent):
    model = DeepgramTranscriptionModel('nova-3', provider=DeepgramProvider(api_key=deepgram_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=DeepgramTranscriptionSettings(diarize=True, timestamps='word', deepgram_smart_format=True),
    )

    assert result.text == snapshot('Hello. My name is Marcelo.')
    assert result.language == snapshot(None)
    assert result.model_name == 'nova-3'
    assert result.provider_name == 'deepgram'
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello.', start_ms=1600, duration_ms=720, speaker_id='0'),
            SpeechTimestamp(text='My', start_ms=2400, duration_ms=240, speaker_id='0'),
            SpeechTimestamp(text='name', start_ms=2640, duration_ms=400, speaker_id='0'),
            SpeechTimestamp(text='is', start_ms=3040, duration_ms=320, speaker_id='0'),
            SpeechTimestamp(text='Marcelo.', start_ms=3360, duration_ms=720, speaker_id='0'),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
    assert result.provider_response_id == snapshot('01a2590d-3c6f-72a0-8d58-dc23ac4911cd')


@requires_cohere
@pytest.mark.vcr
async def test_cohere_transcribe_2_vcr(co_api_key: str, audio_content: BinaryContent):
    model = CohereTranscriptionModel('cohere-transcribe-2.0', provider=CohereProvider(api_key=co_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=CohereTranscriptionSettings(timestamps='word', cohere_transcript_mode='verbatim'),
    )

    assert result.text == snapshot('Hello, my name is Marcelo.')
    assert result.language == snapshot(None)
    assert result.model_name == 'cohere-transcribe-2.0'
    assert result.provider_name == 'cohere'
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello,', start_ms=1680, duration_ms=480),
            SpeechTimestamp(text='my', start_ms=2320, duration_ms=240),
            SpeechTimestamp(text='name', start_ms=2560, duration_ms=400),
            SpeechTimestamp(text='is', start_ms=3200, duration_ms=240),
            SpeechTimestamp(text='Marcelo.', start_ms=3440, duration_ms=560),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))


@requires_cohere
@pytest.mark.vcr
async def test_cohere_transcribe_03_2026_vcr(co_api_key: str, audio_content: BinaryContent):
    model = CohereTranscriptionModel('cohere-transcribe-03-2026', provider=CohereProvider(api_key=co_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=CohereTranscriptionSettings(languages=['en']),
    )

    assert result.text == snapshot(' Hello, my name is Marcelo.')
    assert result.model_name == 'cohere-transcribe-03-2026'
    assert result.provider_name == 'cohere'
    assert result.timestamps == []
    assert result.usage == RequestUsage(unmeasured_requests=1)
