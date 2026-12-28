"""Tests for multi-provider transcription adapters (Groq, ElevenLabs, Deepgram, Cohere)."""

from __future__ import annotations

import io
import json
import wave
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest

from pydantic_ai import AudioUrl, BinaryContent, SpeechTimestamp, Transcriber
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelTimeoutError,
    UnexpectedModelBehavior,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.providers.deepgram import DeepgramProvider
from pydantic_ai.providers.elevenlabs import ElevenLabsProvider
from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.transcription import infer_transcription_model
from pydantic_ai.transcription.deepgram import DeepgramTranscriptionModel, DeepgramTranscriptionSettings
from pydantic_ai.transcription.elevenlabs import ElevenLabsTranscriptionModel, ElevenLabsTranscriptionSettings
from pydantic_ai.transcription.fishaudio import FishAudioTranscriptionModel, FishAudioTranscriptionSettings
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import RequestCapture, TestEnv, try_import

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
]

AUDIO = BinaryContent(data=b'fake ogg audio', media_type='audio/ogg')

with try_import() as groq_imports_successful:
    from groq import AsyncGroq

    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.transcription.groq import GroqTranscriptionModel, GroqTranscriptionSettings

with try_import() as cohere_imports_successful:
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.transcription.cohere import CohereTranscriptionModel, CohereTranscriptionSettings

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

requires_groq = pytest.mark.skipif(not groq_imports_successful(), reason='groq not installed')
requires_cohere = pytest.mark.skipif(not cohere_imports_successful(), reason='cohere not installed')
requires_logfire = pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')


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
@requires_cohere
def test_infer_transcription_model_native_providers(env: TestEnv):
    """Not a VCR test: pins `infer_transcription_model` routing across all native providers without network I/O."""
    env.set('GROQ_API_KEY', 'k')
    env.set('ELEVENLABS_API_KEY', 'k')
    env.set('DEEPGRAM_API_KEY', 'k')
    env.set('CO_API_KEY', 'k')
    env.set('FISH_API_KEY', 'k')
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'k')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.dev/proxy')

    assert isinstance(infer_transcription_model('groq:whisper-large-v3-turbo'), GroqTranscriptionModel)
    assert isinstance(infer_transcription_model('gateway/groq:whisper-large-v3-turbo'), GroqTranscriptionModel)
    assert isinstance(infer_transcription_model('elevenlabs:scribe_v3'), ElevenLabsTranscriptionModel)
    assert isinstance(infer_transcription_model('deepgram:nova-3'), DeepgramTranscriptionModel)
    assert isinstance(infer_transcription_model('cohere:cohere-transcribe-2.0'), CohereTranscriptionModel)
    assert isinstance(infer_transcription_model('fishaudio:transcribe-2-pro'), FishAudioTranscriptionModel)
    assert isinstance(infer_transcription_model('fishaudio:transcribe-1-pro'), FishAudioTranscriptionModel)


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
async def test_groq_transcription_url_passthrough_timestamps_and_errors(env: TestEnv, monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: pins `url=` passthrough, `verbose_json` billing, `x_groq.id`, profile flags, and errors (live call is in `test_groq_whisper_vcr`)."""
    env.set('GROQ_API_KEY', 'test-key')
    turbo_model = GroqTranscriptionModel('whisper-large-v3-turbo', provider='groq')
    assert turbo_model.system == 'groq'
    assert turbo_model.profile.get('supports_url_passthrough') is True
    assert turbo_model.profile.get('supports_multiple_languages') is False
    assert turbo_model.profile.get('supported_timestamp_granularities') == frozenset({'word', 'segment'})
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
    assert result.language == 'en'
    assert result.provider_response_id == 'req_groq_123'
    assert result.timestamps == [SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word')]
    assert result.provider_details is not None
    assert result.provider_details['language'] == 'english'
    assert 'segments' in result.provider_details
    assert 'words' not in result.provider_details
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
    assert seg_res.provider_details is not None and 'words' in seg_res.provider_details
    assert 'segments' not in seg_res.provider_details

    # 3. `timestamps=False` with `groq_response_format='verbose_json'` omits timestamps and preserves extras
    disabled_res = await model.transcribe(
        AUDIO,
        settings=GroqTranscriptionSettings(groq_response_format='verbose_json', timestamps=False),
    )
    assert disabled_res.timestamps == []
    assert disabled_res.provider_details is not None
    assert 'segments' in disabled_res.provider_details
    assert 'words' in disabled_res.provider_details
    assert requests[2].url.path == '/openai/v1/audio/transcriptions'

    # 3a. `timestamps=False` without `groq_response_format` still uses `verbose_json` so billing (`duration`) works
    default_disabled_reqs: list[httpx.Request] = []
    default_disabled_model = _groq_model(
        'whisper-large-v3-turbo',
        lambda req: httpx.Response(
            200,
            json=(
                {
                    'text': 'Hello Marcelo.',
                    'language': 'english',
                    'duration': 5.0,
                    'segments': [{'text': 'Hello Marcelo.', 'start': 0.0, 'end': 2.0}],
                }
                if b'name="response_format"\r\n\r\nverbose_json\r\n' in req.content
                else {'text': 'Hello Marcelo.'}
            ),
        ),
        default_disabled_reqs,
    )
    default_disabled_res = await default_disabled_model.transcribe(AUDIO, settings={'timestamps': False})
    assert default_disabled_res.timestamps == []
    assert default_disabled_res.language == 'en'
    assert default_disabled_res.usage == RequestUsage(audio_seconds=5.0)
    assert default_disabled_res.provider_details == {
        'language': 'english',
        'duration': 5.0,
        'segments': [{'text': 'Hello Marcelo.', 'start': 0.0, 'end': 2.0}],
    }
    assert b'name="response_format"\r\n\r\nverbose_json\r\n' in default_disabled_reqs[0].content
    assert b'name="timestamp_granularities' not in default_disabled_reqs[0].content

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

    # Custom/self-hosted Groq base_url defaults `supports_url_passthrough=False` and uses local SSRF-checked download unless opted in
    groq_custom_reqs: list[httpx.Request] = []
    groq_custom_client = AsyncGroq(
        api_key='test-key',
        base_url='http://groq.internal:8080/openai/v1',
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: (groq_custom_reqs.append(req), httpx.Response(200, json={'text': 'ok', 'duration': 1.0}))[1]
            )
        ),
    )
    groq_custom = GroqTranscriptionModel(
        'whisper-large-v3-turbo', provider=GroqProvider(groq_client=groq_custom_client)
    )
    assert groq_custom.profile.get('supports_url_passthrough') is False
    with monkeypatch.context() as mp:
        dl = AsyncMock(return_value=(b'custom-groq-audio', 'audio/ogg'))
        mp.setattr('pydantic_ai.transcription.groq.download_audio_bytes', dl)
        await groq_custom.transcribe(AudioUrl('https://example.com/long.mp3'))
    assert dl.await_count == 1
    assert b'name="url"' not in groq_custom_reqs[0].content
    groq_custom_opt_in = GroqTranscriptionModel(
        'whisper-large-v3-turbo',
        provider=GroqProvider(groq_client=groq_custom_client),
        profile={'supports_url_passthrough': True},
    )
    await groq_custom_opt_in.transcribe(AudioUrl('https://example.com/long.mp3'))
    assert b'https://example.com/long.mp3' in groq_custom_reqs[1].content

    # 4. Explicit `groq_response_format='json'` + single language + omitted duration -> unmeasured_requests=1
    json_model = _groq_model('whisper-large-v3-turbo', lambda req: httpx.Response(200, json={'text': 'Hi.'}), [])
    json_res = await json_model.transcribe(
        AUDIO, settings=GroqTranscriptionSettings(languages=['en'], groq_response_format='json')
    )
    assert json_res.usage == RequestUsage(unmeasured_requests=1)
    assert json_res.timestamps == []
    assert (
        await json_model.transcribe(
            AUDIO, settings=GroqTranscriptionSettings(groq_response_format='json', timestamps=False)
        )
    ).timestamps == []
    with pytest.warns(UnsupportedSettingWarning, match="groq_response_format='json'"):
        warned_json_res = await json_model.transcribe(
            AUDIO, settings=GroqTranscriptionSettings(groq_response_format='json', timestamps='word')
        )
    assert warned_json_res.timestamps == []

    # 4b. `verbose_json` with segments only (no words) leaves `words` absent from `provider_details`
    seg_only_model = _groq_model(
        'whisper-large-v3-turbo',
        lambda req: httpx.Response(
            200,
            json={
                'text': 'Segment only.',
                'duration': 2.0,
                'segments': [{'text': 'Segment only.', 'start': 0.0, 'end': 2.0}],
            },
        ),
        [],
    )
    seg_only_res = await seg_only_model.transcribe(AUDIO)
    assert seg_only_res.timestamps == [
        SpeechTimestamp(text='Segment only.', start_ms=0, duration_ms=2000, granularity='segment')
    ]
    assert seg_only_res.provider_details == {'duration': 2.0}

    # 5. Zero duration -> empty RequestUsage()
    zero_model = _groq_model(
        'whisper-large-v3-turbo', lambda req: httpx.Response(200, json={'text': '', 'duration': 0.0}), []
    )
    assert (await zero_model.transcribe(AUDIO)).usage == RequestUsage()

    # 6. Validation errors: malformed extras, unsupported MIME
    bad_extras_model = _groq_model(
        'whisper-large-v3-turbo',
        lambda req: httpx.Response(200, json={'text': 'bad', 'words': [{'word': 'missing_times'}]}),
        [],
    )
    with pytest.raises(UnexpectedModelBehavior, match='Invalid response'):
        await bad_extras_model.transcribe(AUDIO)
    with pytest.raises(UserError, match='Groq transcription supports'):
        await json_model.transcribe(BinaryContent(data=b'aac', media_type='audio/aac'))


# ---------------------------------------------------------------------------
# ElevenLabs Scribe
# ---------------------------------------------------------------------------


async def test_elevenlabs_transcription_url_diarize_multichannel_and_errors(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: pins `cloud_storage_url`, local download fallback (`supports_url_passthrough=False` / `force_download=True`), diarization, multichannel, audio events, and error mapping (live call is in `test_elevenlabs_scribe_vcr`)."""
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
                    'additional_formats': [
                        {'requested_format': 'srt', 'content': '1\n00:00:00,000 --> 00:00:00,400\nHello\n'}
                    ],
                    'speaker_names': {'speaker_0': 'Alice'},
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
    assert model.profile.get('supports_multiple_languages') is True
    assert model.profile.get('supports_keyterms') is True
    assert model.profile.get('supported_timestamp_granularities') == frozenset({'word'})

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
    assert result.language == 'en'
    assert result.provider_response_id == 'tr_123'
    assert result.usage == RequestUsage(audio_seconds=4.5)
    assert result.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=400, granularity='word', speaker_id='speaker_0'),
    ]
    assert result.provider_details == {
        'language_code': 'eng',
        'language_probability': 0.99,
        'entities': [{'text': 'Marcelo', 'entity_type': 'person'}],
        'additional_formats': [{'requested_format': 'srt', 'content': '1\n00:00:00,000 --> 00:00:00,400\nHello\n'}],
        'speaker_names': {'speaker_0': 'Alice'},
        'audio_events': [
            {'text': '(laughter)', 'start': 0.45, 'end': 0.9, 'type': 'audio_event', 'speaker_id': 'speaker_0'}
        ],
    }

    # 1b. Disabling `supports_url_passthrough` or setting `force_download=True` downloads locally and uploads `file` instead of `cloud_storage_url`
    el_no_pt = ElevenLabsTranscriptionModel('scribe_v3', provider=provider, profile={'supports_url_passthrough': False})
    with monkeypatch.context() as mp:
        dl = AsyncMock(return_value=(b'downloaded-el-audio', 'audio/ogg'))
        mp.setattr('pydantic_ai.transcription.elevenlabs.download_audio_bytes', dl)
        await el_no_pt.transcribe(AudioUrl('https://example.com/call.mp3'))
        await model.transcribe(AudioUrl('https://example.com/call.mp3', force_download=True))
    assert dl.await_count == 2
    for req in requests[-2:]:
        assert 'name="cloud_storage_url"' not in req.content.decode('latin-1')
        assert b'downloaded-el-audio' in req.content

    # 1c. Canonical residency hosts enable passthrough; custom proxy base_url defaults `supports_url_passthrough=False` unless opted in
    eu_el = ElevenLabsProvider(api_key='xi-test', base_url='https://api.eu.residency.elevenlabs.io')
    assert ElevenLabsTranscriptionModel('scribe_v3', provider=eu_el).profile.get('supports_url_passthrough') is True
    el_proxy_reqs: list[httpx2.Request] = []
    el_proxy = ElevenLabsProvider(
        api_key='xi-test',
        base_url='https://proxy.internal:8443',
        http_client=_httpx2_client(lambda req: httpx2.Response(200, json={'text': 'ok'}), el_proxy_reqs),
    )
    el_custom = ElevenLabsTranscriptionModel('scribe_v3', provider=el_proxy)
    assert el_custom.profile.get('supports_url_passthrough') is False
    with monkeypatch.context() as mp:
        dl = AsyncMock(return_value=(b'custom-el-audio', 'audio/ogg'))
        mp.setattr('pydantic_ai.transcription.elevenlabs.download_audio_bytes', dl)
        await el_custom.transcribe(AudioUrl('https://example.com/call.mp3'))
    assert dl.await_count == 1
    assert 'name="cloud_storage_url"' not in el_proxy_reqs[0].content.decode('latin-1')
    el_custom_opt_in = ElevenLabsTranscriptionModel(
        'scribe_v3', provider=el_proxy, profile={'supports_url_passthrough': True}
    )
    await el_custom_opt_in.transcribe(AudioUrl('https://example.com/call.mp3'))
    assert 'name="cloud_storage_url"' in el_proxy_reqs[1].content.decode('latin-1')

    # 2. Binary upload + scribe_v2 multi-language warning + timestamps=False + explicit granularity + string entity_detection
    v2 = ElevenLabsTranscriptionModel('scribe_v2', provider=provider)
    assert v2.profile.get('supports_multiple_languages') is False
    assert v2.profile.get('supports_keyterms') is True
    with pytest.warns(UnsupportedSettingWarning):
        await v2.transcribe(
            AUDIO,
            settings=ElevenLabsTranscriptionSettings(
                languages=['en', 'fr'],
                timestamps=False,
                elevenlabs_entity_detection='all',
            ),
        )
    await model.transcribe(AUDIO, settings={'languages': ['en']})
    assert b'name="secondary_language_codes"' not in requests[-1].content
    with pytest.warns(UnsupportedSettingWarning, match="timestamps='segment'"):
        await v2.transcribe(AUDIO, settings={'timestamps': 'segment'})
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
    assert v1.profile.get('supports_keyterms') is False
    with pytest.warns(UnsupportedSettingWarning, match='keyterms'):
        await v1.transcribe(AUDIO, settings=ElevenLabsTranscriptionSettings(keyterms=['Pydantic']))
    assert b'name="keyterms"' not in requests[-1].content

    # 3. Multichannel response (`transcripts[]` without top-level `text`), chronological word sorting, omitted duration -> unmeasured_requests=1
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
                            'words': [{'text': 'Agent', 'start': 0.8, 'end': 1.1, 'type': 'word'}],
                        },
                        {
                            'text': 'Caller line',
                            'words': [{'text': 'Caller', 'start': 0.2, 'end': 0.5, 'type': 'word'}],
                        },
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
    assert mc_res.timestamps == [
        SpeechTimestamp(text='Caller', start_ms=200, duration_ms=300, granularity='word'),
        SpeechTimestamp(text='Agent', start_ms=800, duration_ms=300, granularity='word'),
    ]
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
        ElevenLabsTranscriptionModel(
            'scribe_v2',
            provider=DeepgramProvider(api_key='k'),  # pyright: ignore[reportArgumentType]
        )
    for reserved_key in ('model_id', 'file', 'cloud_storage_url'):
        with pytest.raises(UserError, match=reserved_key):
            await model.transcribe(AUDIO, settings={'extra_body': {reserved_key: 'hijacked'}})
    with pytest.raises(UserError, match='`extra_body` must be a dict'):
        await model.transcribe(AUDIO, settings={'extra_body': 'not-a-dict'})  # pyright: ignore[reportArgumentType]

    el_error_cases: list[tuple[Callable[[httpx2.Request], httpx2.Response], type[Exception]]] = [
        (lambda req: httpx2.Response(401, json={'detail': 'invalid key'}), ModelAuthenticationError),
        (lambda req: httpx2.Response(307, headers={'location': 'https://evil.example/'}), ModelHTTPError),
        (lambda req: httpx2.Response(200, text='not json'), ModelAPIError),
        (lambda req: httpx2.Response(200, json=[1, 2]), ModelAPIError),
        (lambda req: httpx2.Response(200, json={}), UnexpectedModelBehavior),
        (lambda req: httpx2.Response(200, json={'text': 'ok', 'audio_duration_secs': 'bad'}), UnexpectedModelBehavior),
    ]
    for factory, exc in el_error_cases:
        await_provider = ElevenLabsProvider(api_key='xi-test', http_client=_httpx2_client(factory, []))
        with pytest.raises(exc):
            await ElevenLabsTranscriptionModel('scribe_v2', provider=await_provider).transcribe(AUDIO)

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
    """Not a VCR test: pins `/v1/listen` URL/binary modes, query params, multichannel billing, and errors (live call is in `test_deepgram_nova3_vcr`)."""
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
    eu_provider = DeepgramProvider(api_key='dg-test', base_url='https://api.eu.deepgram.com')
    assert DeepgramTranscriptionModel('nova-3', provider=eu_provider).profile.get('supports_url_passthrough') is True
    assert model.profile.get('supports_multiple_languages') is True
    assert model.profile.get('supports_keyterms') is True
    assert res.text == 'Hello world.\nSecond channel.'
    assert res.language == 'en'
    assert res.provider_details is not None
    assert res.provider_details['detected_language'] == 'en'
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

    # Multichannel word timestamps across channels are sorted chronologically by `start_ms`
    mc_words_provider = DeepgramProvider(
        api_key='dg-test',
        http_client=_httpx2_client(
            lambda req: httpx2.Response(
                200,
                json={
                    'metadata': {'duration': 2.0, 'channels': 2},
                    'results': {
                        'channels': [
                            {
                                'alternatives': [
                                    {'transcript': 'Second', 'words': [{'word': 'Second', 'start': 0.8, 'end': 1.1}]}
                                ]
                            },
                            {
                                'alternatives': [
                                    {'transcript': 'First', 'words': [{'word': 'First', 'start': 0.2, 'end': 0.4}]}
                                ]
                            },
                        ]
                    },
                },
            ),
            [],
        ),
    )
    mc_word_res = await DeepgramTranscriptionModel('nova-3', provider=mc_words_provider).transcribe(
        AUDIO,
        settings=DeepgramTranscriptionSettings(timestamps='word', deepgram_multichannel=True),
    )
    assert mc_word_res.timestamps == [
        SpeechTimestamp(text='First', start_ms=200, duration_ms=200, granularity='word'),
        SpeechTimestamp(text='Second', start_ms=800, duration_ms=300, granularity='word'),
    ]
    await model.transcribe(
        AudioUrl('https://example.com/no-extra.wav'),
        settings=DeepgramTranscriptionSettings(deepgram_detect_language=True),
    )
    assert 'detect_language=true' in str(requests[-1].url.query)

    # `deepgram_utterances=True` emits `utterances=true` and maps `results.utterances` unless `timestamps='word'`;
    # `deepgram_utterances=False` emits `utterances=false`.
    utt_res = await model.transcribe(AUDIO, settings=DeepgramTranscriptionSettings(deepgram_utterances=True))
    assert 'utterances=true' in str(requests[-1].url.query)
    assert utt_res.timestamps == [
        SpeechTimestamp(text='Hello world.', start_ms=0, duration_ms=1200, granularity='segment', speaker_id='0')
    ]
    utt_word_res = await model.transcribe(
        AUDIO, settings=DeepgramTranscriptionSettings(timestamps='word', deepgram_utterances=True)
    )
    assert 'utterances=true' in str(requests[-1].url.query)
    assert utt_word_res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word', speaker_id='0')
    ]
    no_utt_res = await model.transcribe(AUDIO, settings=DeepgramTranscriptionSettings(deepgram_utterances=False))
    assert 'utterances=false' in str(requests[-1].url.query)
    assert no_utt_res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word', speaker_id='0')
    ]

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
    assert alt_res.provider_details is not None
    assert alt_res.provider_details['languages'] == ['fr']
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
        DeepgramTranscriptionModel(
            'nova-3',
            provider=ElevenLabsProvider(api_key='k'),  # pyright: ignore[reportArgumentType]
        )

    dg_error_cases: list[tuple[Callable[[httpx2.Request], httpx2.Response], type[Exception]]] = [
        (lambda req: httpx2.Response(401, json={'err_msg': 'bad key'}), ModelAuthenticationError),
        (lambda req: httpx2.Response(307, headers={'location': 'https://evil.example/'}), ModelHTTPError),
        (lambda req: httpx2.Response(200, text='bad json'), ModelAPIError),
        (lambda req: httpx2.Response(200, json=['not', 'dict']), ModelAPIError),
        (lambda req: httpx2.Response(200, json={'metadata': {}}), UnexpectedModelBehavior),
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
    assert model.profile.get('supported_timestamp_granularities') == frozenset({'word'})
    assert model.profile.get('supports_multiple_languages') is False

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
    assert res.provider_details == {'duration': 5.0, 'language': 'en'}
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
    assert seg_res.provider_details is not None
    assert seg_res.provider_details['language'] == 'auto'
    assert 'segments' in seg_res.provider_details
    assert (await seg_model.transcribe(AUDIO, settings={'timestamps': False})).timestamps == []
    with pytest.warns(UnsupportedSettingWarning, match="timestamps='segment'"):
        await seg_model.transcribe(AUDIO, settings={'timestamps': 'segment'})
    assert b'timestamp_granularities' not in seg_reqs[-1].content

    # 3. `cohere-transcribe-03-2026`: requires `languages`, warns on timestamps, omitted duration -> unmeasured_requests=1
    v1_requests: list[httpx.Request] = []
    v1_model = _cohere_model(
        'cohere-transcribe-03-2026', lambda req: httpx.Response(200, json={'text': 'Bonjour.'}), v1_requests
    )
    assert v1_model.profile.get('supported_timestamp_granularities') == frozenset()
    with pytest.raises(UserError, match='requires `languages`'):
        await v1_model.transcribe(AUDIO)
    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        v1_res = await v1_model.transcribe(AUDIO, settings={'languages': ['fr'], 'timestamps': True})
    assert v1_res.usage == RequestUsage(unmeasured_requests=1)
    assert b'timestamp_granularities' not in v1_requests[0].content
    assert b'response_format' not in v1_requests[0].content

    # 4. Validation & HTTP/JSON/transport errors
    with pytest.raises(UserError, match='CohereProvider'):
        CohereTranscriptionModel(
            'cohere-transcribe-2.0',
            provider=DeepgramProvider(api_key='k'),  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(UserError, match='Cohere transcription supports'):
        await model.transcribe(BinaryContent(data=b'aac', media_type='audio/aac'))
    with pytest.raises(UserError, match='Cannot override `file`'):
        await model.transcribe(AUDIO, settings={'extra_body': {'file': 'hijacked'}})

    cohere_error_cases: list[tuple[Callable[[httpx.Request], httpx.Response], type[Exception]]] = [
        (lambda req: httpx.Response(401, json={'message': 'invalid token'}), ModelAuthenticationError),
        (lambda req: httpx.Response(307, headers={'location': 'https://evil.example/'}), ModelHTTPError),
        (lambda req: httpx.Response(200, text='not json'), ModelAPIError),
        (lambda req: httpx.Response(200, json=['not', 'dict']), ModelAPIError),
        (lambda req: httpx.Response(200, json={}), UnexpectedModelBehavior),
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


@requires_cohere
async def test_cohere_case_insensitive_extra_headers_override_auth():
    """Not a VCR test: asserts exact outbound header casing and deduplication for Cohere."""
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
    assert result.language == snapshot('en')
    assert result.provider_details is not None and result.provider_details['language'] == snapshot('English')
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
    assert result.language == snapshot('en')
    assert result.provider_details is not None and result.provider_details['language_code'] == snapshot('eng')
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
    assert result.provider_details == snapshot({'duration': 4.488, 'language': 'auto'})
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


_PUBLIC_AUDIO_URL = 'https://cdn.openai.com/API/docs/audio/alloy.wav'


def _multipart_field_values(raw_body: bytes) -> list[tuple[str, str]]:
    """Extract non-file multipart form `(name, value)` pairs for outbound wire assertions."""
    text = raw_body.decode('utf-8', errors='replace')
    boundary = text.split('\r\n', 1)[0]
    fields: list[tuple[str, str]] = []
    for part in text.split(boundary)[1:]:
        if 'Content-Disposition: form-data;' not in part or 'filename=' in part:
            continue
        header, _, body = part.partition('\r\n\r\n')
        name_prefix = 'name="'
        start = header.index(name_prefix) + len(name_prefix)
        name = header[start : header.index('"', start)]
        fields.append((name, body.removesuffix('\r\n')))
    return fields


def _stereo_wav_from_pcm(pcm: bytes, *, sample_rate: int = 16_000) -> BinaryContent:
    # Interleave mono 16-bit PCM frames across L/R channels for live multichannel tests.
    stereo = bytearray()
    for i in range(0, len(pcm), 2):
        sample = pcm[i : i + 2]
        stereo.extend(sample)
        stereo.extend(sample)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(stereo))
    return BinaryContent(data=buf.getvalue(), media_type='audio/wav')


@pytest.mark.parametrize(
    'provider_name',
    [
        pytest.param('groq', marks=requires_groq),
        'elevenlabs',
        'deepgram',
    ],
)
@pytest.mark.vcr
async def test_hosted_url_passthrough_vcr(
    provider_name: str,
    request: pytest.FixtureRequest,
    request_capture: RequestCapture,
):
    audio = AudioUrl(_PUBLIC_AUDIO_URL)
    if provider_name == 'groq':
        captured: list[bytes] = []

        async def _capture(req: httpx.Request) -> None:
            captured.append(req.read())

        async with httpx.AsyncClient(event_hooks={'request': [_capture]}) as http_client:
            groq_api_key: str = request.getfixturevalue('groq_api_key')
            model = GroqTranscriptionModel(
                'whisper-large-v3-turbo', provider=GroqProvider(api_key=groq_api_key, http_client=http_client)
            )
            result = await Transcriber(model).transcribe(audio)
        assert _multipart_field_values(captured[0]) == snapshot(
            [('model', 'whisper-large-v3-turbo'), ('response_format', 'verbose_json'), ('url', _PUBLIC_AUDIO_URL)]
        )
    elif provider_name == 'elevenlabs':
        elevenlabs_api_key: str = request.getfixturevalue('elevenlabs_api_key')
        model = ElevenLabsTranscriptionModel(
            'scribe_v2', provider=ElevenLabsProvider(api_key=elevenlabs_api_key, http_client=request_capture.client)
        )
        result = await Transcriber(model).transcribe(audio)
        assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot(
            [('model_id', 'scribe_v2'), ('cloud_storage_url', _PUBLIC_AUDIO_URL)]
        )
    else:
        deepgram_api_key: str = request.getfixturevalue('deepgram_api_key')
        model = DeepgramTranscriptionModel(
            'nova-3', provider=DeepgramProvider(api_key=deepgram_api_key, http_client=request_capture.client)
        )
        result = await Transcriber(model).transcribe(audio)
        assert request_capture.body() == snapshot({'url': _PUBLIC_AUDIO_URL})

    assert result.provider_name == provider_name
    assert 'sun rises in the east' in result.text.lower()
    assert result.usage == snapshot(RequestUsage(audio_seconds=6.96))


@pytest.mark.vcr
async def test_deepgram_nova3_multilingual_keyterms_and_segment_vcr(
    deepgram_api_key: str,
    audio_content: BinaryContent,
):
    captured_params: list[list[tuple[str, str]]] = []

    async def _capture(req: httpx2.Request) -> None:
        captured_params.append(list(req.url.params.multi_items()))

    async with httpx2.AsyncClient(event_hooks={'request': [_capture]}) as http_client:
        model = DeepgramTranscriptionModel(
            'nova-3', provider=DeepgramProvider(api_key=deepgram_api_key, http_client=http_client)
        )
        result = await Transcriber(model).transcribe(
            audio_content,
            settings=DeepgramTranscriptionSettings(
                languages=['en', 'es'],
                keyterms=['Marcelo', 'Pydantic'],
                timestamps='segment',
            ),
        )

    assert captured_params == snapshot(
        [
            [
                ('model', 'nova-3'),
                ('language', 'multi'),
                ('language_hint', 'en'),
                ('language_hint', 'es'),
                ('utterances', 'true'),
                ('keyterm', 'Marcelo'),
                ('keyterm', 'Pydantic'),
            ]
        ]
    )
    assert result.text == snapshot('hello my name is marcelo')
    assert result.timestamps == snapshot(
        [SpeechTimestamp(text='hello my name is marcelo', start_ms=1600, duration_ms=3840, granularity='segment')]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))


@pytest.mark.parametrize('case', ['scribe-v3-multilang-keyterms', 'multichannel'])
@pytest.mark.vcr
async def test_elevenlabs_features_vcr(
    case: str,
    elevenlabs_api_key: str,
    audio_content: BinaryContent,
    assets_path: Path,
    request_capture: RequestCapture,
):
    if case == 'scribe-v3-multilang-keyterms':
        model = ElevenLabsTranscriptionModel(
            'scribe_v3',
            provider=ElevenLabsProvider(api_key=elevenlabs_api_key, http_client=request_capture.client),
        )
        result = await Transcriber(model).transcribe(
            audio_content,
            settings=ElevenLabsTranscriptionSettings(
                languages=['en', 'es'],
                keyterms=['Marcelo', 'Pydantic'],
            ),
        )
        assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot(
            [
                ('model_id', 'scribe_v3'),
                ('language_code', 'en'),
                ('secondary_language_codes', 'es'),
                ('keyterms', 'Marcelo'),
                ('keyterms', 'Pydantic'),
            ]
        )
        assert result.text == snapshot('Hello, my name is Marcelo.')
        assert result.language == snapshot('en')
        assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
        assert result.provider_details == snapshot({'language_code': 'eng', 'language_probability': 1.0})
    else:
        model = ElevenLabsTranscriptionModel(
            'scribe_v2',
            provider=ElevenLabsProvider(api_key=elevenlabs_api_key, http_client=request_capture.client),
        )
        stereo_audio = _stereo_wav_from_pcm(assets_path.joinpath('marcelo_16khz.pcm').read_bytes())
        result = await Transcriber(model).transcribe(
            stereo_audio,
            settings=ElevenLabsTranscriptionSettings(elevenlabs_use_multi_channel=True),
        )
        assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot(
            [('model_id', 'scribe_v2'), ('use_multi_channel', 'true')]
        )
        assert result.text == snapshot("""\
Hello, my name is Marcelo.
Hello, my name is Marcelo.\
""")
        assert result.language == snapshot('en')
        assert result.usage == snapshot(RequestUsage(audio_seconds=10.976))
        assert result.provider_details is not None
        assert result.provider_details['language_code'] == snapshot('eng')
        assert [t['channel_index'] for t in result.provider_details['transcripts']] == [0, 1]
        assert [t['text'] for t in result.provider_details['transcripts']] == snapshot(
            ['Hello, my name is Marcelo.', 'Hello, my name is Marcelo.']
        )


@requires_groq
@requires_cohere
async def test_provider_language_normalization_and_raw_provider_details():
    """Not a VCR test: pins normalized `result.language` and raw `provider_details` across Groq, ElevenLabs, Deepgram, and Cohere."""
    groq_model = _groq_model(
        'whisper-large-v3-turbo',
        lambda req: httpx.Response(200, json={'text': 'ok', 'language': 'Cantonese', 'duration': 1.0}),
        [],
    )
    groq_res = await groq_model.transcribe(AUDIO)
    assert groq_res.language == 'yue'
    assert groq_res.provider_details == {'language': 'Cantonese', 'duration': 1.0}

    el_model = ElevenLabsTranscriptionModel(
        'scribe_v3',
        provider=ElevenLabsProvider(
            api_key='xi-test',
            http_client=_httpx2_client(
                lambda req: httpx2.Response(
                    200, json={'text': 'ok', 'language_code': 'yue', 'language_probability': 0.9}
                ),
                [],
            ),
        ),
    )
    el_res = await el_model.transcribe(AUDIO)
    assert el_res.language == 'yue'
    assert el_res.provider_details == {'language_code': 'yue', 'language_probability': 0.9}

    for raw_lang, expected_norm in [('en-US', 'en-US'), ('eng', 'en'), ('klingon', 'klingon')]:
        dg_model = DeepgramTranscriptionModel(
            'nova-3',
            provider=DeepgramProvider(
                api_key='dg-test',
                http_client=_httpx2_client(
                    lambda req, lang=raw_lang: httpx2.Response(
                        200,
                        json={
                            'metadata': {'duration': 1.0},
                            'results': {
                                'channels': [{'detected_language': lang, 'alternatives': [{'transcript': 'ok'}]}]
                            },
                        },
                    ),
                    [],
                ),
            ),
        )
        dg_res = await dg_model.transcribe(AUDIO)
        assert dg_res.language == expected_norm
        assert dg_res.provider_details == {'duration': 1.0, 'detected_language': raw_lang}

    co_model = _cohere_model(
        'cohere-transcribe-2.0',
        lambda req: httpx.Response(200, json={'text': 'Hola.', 'language': 'spanish', 'duration': 1.0}),
        [],
    )
    co_res = await co_model.transcribe(AUDIO)
    assert co_res.language == 'es'
    assert co_res.provider_details == {'duration': 1.0, 'language': 'spanish'}


# ---------------------------------------------------------------------------
# Fish Audio ASR (offline unit tests against https://api.fish.audio/openapi.json)
# ---------------------------------------------------------------------------


def _fishaudio_model(
    model_name: str,
    respond: Callable[[httpx2.Request], httpx2.Response],
    requests: list[httpx2.Request],
) -> FishAudioTranscriptionModel:
    provider = FishAudioProvider(api_key='fish-test', http_client=_httpx2_client(respond, requests))
    return FishAudioTranscriptionModel(model_name, provider=provider)


def test_fishaudio_transcription_profiles_and_provider_check(env: TestEnv):
    """Not a VCR test: pins Fish Audio profile flags per model ID and `FishAudioProvider` validation."""
    env.set('FISH_API_KEY', 'fish-env')
    v2 = FishAudioTranscriptionModel('transcribe-2-pro', provider='fishaudio')
    assert v2.system == 'fishaudio'
    assert v2.base_url == 'https://api.fish.audio'
    assert v2.profile == {
        'supports_multiple_languages': False,
        'supports_url_passthrough': False,
        'supports_diarization': True,
        'supported_timestamp_granularities': frozenset({'word', 'segment'}),
        'supports_keyterms': True,
    }

    v1_pro = FishAudioTranscriptionModel('transcribe-1-pro', provider='fishaudio')
    assert v1_pro.profile == {
        'supports_multiple_languages': False,
        'supports_url_passthrough': False,
        'supports_diarization': True,
        'supported_timestamp_granularities': frozenset({'word', 'segment'}),
        'supports_keyterms': False,
    }

    # Unknown model IDs silently fall back to `transcribe-1` on Fish Audio's server.
    for legacy_name in ('transcribe-1', 'Transcribe-1-Pro', 'transcribe-2'):
        legacy = FishAudioTranscriptionModel(legacy_name, provider='fishaudio')
        assert legacy.profile == {
            'supports_multiple_languages': False,
            'supports_url_passthrough': False,
            'supports_diarization': False,
            'supported_timestamp_granularities': frozenset({'word'}),
            'supports_keyterms': False,
        }

    with pytest.raises(UserError, match='FishAudioProvider'):
        FishAudioTranscriptionModel(
            'transcribe-2-pro',
            provider=ElevenLabsProvider(api_key='xi-test'),  # pyright: ignore[reportArgumentType]
        )


async def test_fishaudio_transcription_wire_contract_and_timestamps():
    """Not a VCR test: pins Fish Audio `POST /v1/asr` headers, multipart fields, and timestamp mapping."""
    requests: list[httpx2.Request] = []
    payload: dict[str, Any] = {
        'text': '<|speaker:0|> Hello Marcelo. [laughter]',
        'duration': 1.234,
        'language_code': 'en',
        'language': 'English',
        'request_id': 'req_body_1',
        'segments': [
            {'text': 'Hello', 'start': 0.1, 'end': 0.4},
            {'text': 'Marcelo', 'start': 0.5, 'end': 1.0},
        ],
        'speaker_turns': [
            {'speaker': 'speaker:0', 'text': 'Hello Marcelo. [laughter]', 'start': 0.1, 'end': 1.0},
        ],
    }
    model = _fishaudio_model(
        'transcribe-2-pro',
        lambda req: httpx2.Response(200, json=payload, headers={'x-request-id': 'req_hdr_1'}),
        requests,
    )

    with pytest.warns(UnsupportedSettingWarning, match='single language hint'):
        result = await model.transcribe(
            AUDIO,
            settings=FishAudioTranscriptionSettings(
                languages=['en', 'es'],
                timestamps='word',
                diarize=True,
                keyterms=['Pydantic', 'Fish Audio'],
                fishaudio_tag_audio_events=True,
                fishaudio_num_speakers=2,
                fishaudio_text_format='spoken',
                fishaudio_verbatim=False,
                extra_body={'custom_flag': True},
                extra_query={'trace': '1'},
                timeout=30.0,
            ),
        )

    req = requests[0]
    assert req.method == 'POST'
    assert req.url.path == '/v1/asr'
    assert req.url.params.get('trace') == '1'
    assert req.headers['authorization'] == 'Bearer fish-test'
    assert req.headers['model'] == 'transcribe-2-pro'
    assert _multipart_field_values(req.content) == [
        ('language', 'en'),
        ('ignore_timestamps', 'false'),
        ('diarize', 'true'),
        ('tag_audio_events', 'true'),
        ('num_speakers', '2'),
        ('text_format', 'spoken'),
        ('verbatim', 'false'),
        ('keyterms', 'Pydantic'),
        ('keyterms', 'Fish Audio'),
        ('custom_flag', 'True'),
    ]

    assert result.text == '<|speaker:0|> Hello Marcelo. [laughter]'
    assert result.language == 'en'
    assert result.usage == RequestUsage(audio_seconds=1.234)
    assert result.provider_response_id == 'req_body_1'
    assert result.model_name == 'transcribe-2-pro'
    assert result.provider_name == 'fishaudio'
    assert result.provider_url == 'https://api.fish.audio'
    assert result.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=100, duration_ms=300, granularity='word'),
        SpeechTimestamp(text='Marcelo', start_ms=500, duration_ms=500, granularity='word'),
    ]
    assert result.provider_details == {
        'duration': 1.234,
        'language_code': 'en',
        'language': 'English',
        'speaker_turns': [{'speaker': 'speaker:0', 'text': 'Hello Marcelo. [laughter]', 'start': 0.1, 'end': 1.0}],
    }

    # `timestamps='segment'` maps `speaker_turns` with `speaker_id` and preserves raw `segments`.
    seg_res = await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(timestamps='segment'))
    assert seg_res.timestamps == [
        SpeechTimestamp(
            text='Hello Marcelo. [laughter]',
            start_ms=100,
            duration_ms=900,
            granularity='segment',
            speaker_id='speaker:0',
        )
    ]
    assert seg_res.provider_details is not None
    assert seg_res.provider_details['segments'] == payload['segments']

    # `timestamps=True` with explicit `diarize=True` also surfaces speaker turns.
    auto_diarize_res = await model.transcribe(
        AUDIO, settings=FishAudioTranscriptionSettings(timestamps=True, diarize=True)
    )
    assert auto_diarize_res.timestamps[0].granularity == 'segment'
    assert auto_diarize_res.timestamps[0].speaker_id == 'speaker:0'

    # `diarize=True` without `timestamps` still sends `ignore_timestamps='false'` and returns speaker turns.
    diarize_only_res = await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(diarize=True))
    assert ('ignore_timestamps', 'false') in _multipart_field_values(requests[-1].content)
    assert ('diarize', 'true') in _multipart_field_values(requests[-1].content)
    assert diarize_only_res.timestamps == [
        SpeechTimestamp(
            text='Hello Marcelo. [laughter]',
            start_ms=100,
            duration_ms=900,
            granularity='segment',
            speaker_id='speaker:0',
        )
    ]

    # `timestamps=True` without explicit `diarize=True` returns word `segments`.
    auto_word_res = await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(timestamps=True))
    assert auto_word_res.timestamps[0].granularity == 'word'

    # `timestamps=False` sends `ignore_timestamps='true'` explicitly and returns empty timestamps even with `diarize=True`.
    no_ts_res = await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(timestamps=False, diarize=True))
    assert ('ignore_timestamps', 'true') in _multipart_field_values(requests[-1].content)
    assert no_ts_res.timestamps == []

    # `timestamps='segment'` with `diarize=False` warns, omits `ignore_timestamps='false'`, and ignores `speaker_turns` even if returned.
    with pytest.warns(UnsupportedSettingWarning, match="timestamps='segment'"):
        no_diarize_seg = await model.transcribe(
            AUDIO, settings=FishAudioTranscriptionSettings(timestamps='segment', diarize=False)
        )
    assert ('ignore_timestamps', 'false') not in _multipart_field_values(requests[-1].content)
    assert no_diarize_seg.timestamps == []


async def test_fishaudio_transcription_headers_speaker_range_usage_and_language_fallback():
    """Not a VCR test: pins case-insensitive headers, speaker range, usage edge cases, and language/id fallbacks."""
    requests: list[httpx2.Request] = []
    responses = iter(
        [
            httpx2.Response(
                200,
                json={'text': 'hi', 'duration': 0, 'language': 'Spanish', 'segments': []},
                headers={'x-request-id': 'hdr_only_id'},
            ),
            httpx2.Response(200, json={'text': 'hi', 'segments': []}),
        ]
    )
    model = _fishaudio_model('transcribe-2-pro', lambda req: next(responses), requests)

    res1 = await model.transcribe(
        AUDIO,
        settings=FishAudioTranscriptionSettings(
            fishaudio_min_speakers=1,
            fishaudio_max_speakers=3,
            extra_headers={'Authorization': 'Bearer scoped', 'MODEL': 'transcribe-1-pro'},
        ),
    )
    assert requests[0].headers.get_list('authorization') == ['Bearer scoped']
    assert requests[0].headers.get_list('model') == ['transcribe-1-pro']
    assert _multipart_field_values(requests[0].content) == [('min_speakers', '1'), ('max_speakers', '3')]
    assert res1.usage == RequestUsage()
    assert res1.language == 'es'
    assert res1.provider_response_id == 'hdr_only_id'
    assert res1.provider_details == {'duration': 0, 'language': 'Spanish'}

    res2 = await model.transcribe(AUDIO)
    assert res2.usage == RequestUsage(unmeasured_requests=1)
    assert res2.language is None


async def test_fishaudio_transcription_legacy_and_v1_pro_warnings_and_media_types():
    """Not a VCR test: pins scoped settings warnings and Pro vs `transcribe-1` media-type checks."""
    requests: list[httpx2.Request] = []
    v1_pro = _fishaudio_model(
        'transcribe-1-pro',
        lambda req: httpx2.Response(200, json={'text': 'ok', 'duration': 1.0, 'segments': []}),
        requests,
    )
    with pytest.warns(UnsupportedSettingWarning) as v1_pro_warnings:
        await v1_pro.transcribe(
            AUDIO,
            settings=FishAudioTranscriptionSettings(
                keyterms=['Pydantic'],
                fishaudio_text_format='spoken',
                fishaudio_verbatim=False,
            ),
        )
    warn_msgs = [str(w.message) for w in v1_pro_warnings]
    assert any('keyterms' in m for m in warn_msgs)
    assert any('fishaudio_text_format' in m for m in warn_msgs)
    assert any('fishaudio_verbatim' in m for m in warn_msgs)
    assert _multipart_field_values(requests[-1].content) == []

    # Pro models accept AAC, Opus, Matroska, WebM, MOV; reject AIFF.
    for media_type in ('audio/aac', 'audio/opus', 'video/webm', 'video/x-matroska', 'video/quicktime'):
        await v1_pro.transcribe(BinaryContent(data=b'fake', media_type=media_type))
    with pytest.raises(UserError, match='Fish Audio Pro transcription supports'):
        await v1_pro.transcribe(BinaryContent(data=b'fake', media_type='audio/aiff'))

    legacy = _fishaudio_model(
        'transcribe-1', lambda req: httpx2.Response(200, json={'text': 'ok', 'duration': 1.0, 'segments': []}), requests
    )
    with pytest.warns(UnsupportedSettingWarning) as legacy_warnings:
        await legacy.transcribe(
            AUDIO,
            settings=FishAudioTranscriptionSettings(
                diarize=True,
                keyterms=['Pydantic'],
                timestamps='segment',
                fishaudio_tag_audio_events=False,
                fishaudio_num_speakers=2,
                fishaudio_text_format='spoken',
                fishaudio_verbatim=False,
            ),
        )
    legacy_msgs = [str(w.message) for w in legacy_warnings]
    assert any('diarize' in m for m in legacy_msgs)
    assert any('timestamps=' in m for m in legacy_msgs)
    assert any('fishaudio_tag_audio_events' in m for m in legacy_msgs)
    assert any('fishaudio_num_speakers' in m for m in legacy_msgs)
    assert _multipart_field_values(requests[-1].content) == []

    await legacy.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(timestamps=True))
    assert ('ignore_timestamps', 'false') in _multipart_field_values(requests[-1].content)

    with pytest.raises(UserError, match='Fish Audio `transcribe-1` supports'):
        await legacy.transcribe(BinaryContent(data=b'fake', media_type='video/webm'))


async def test_fishaudio_transcription_url_inputs_download_locally():
    """Not a VCR test: pins that `AudioUrl` inputs are downloaded and validated against the model's media table."""
    requests: list[httpx2.Request] = []
    model = _fishaudio_model(
        'transcribe-2-pro', lambda req: httpx2.Response(200, json={'text': 'ok', 'duration': 1.0}), requests
    )
    with patch(
        'pydantic_ai.transcription._helpers._download_item',
        new=AsyncMock(return_value={'data': b'fake', 'data_type': 'video/webm'}),
    ):
        await model.transcribe(AudioUrl('https://example.com/call.webm'))
    assert requests[-1].url.path == '/v1/asr'

    legacy = _fishaudio_model(
        'transcribe-1', lambda req: httpx2.Response(200, json={'text': 'ok', 'duration': 1.0}), requests
    )
    with patch(
        'pydantic_ai.transcription._helpers._download_item',
        new=AsyncMock(return_value={'data': b'fake', 'data_type': 'video/webm'}),
    ):
        with pytest.raises(UserError, match='Fish Audio `transcribe-1` supports'):
            await legacy.transcribe(AudioUrl('https://example.com/call.webm'))


async def test_fishaudio_transcription_validation_and_errors():
    """Not a VCR test: pins speaker-count validation, `extra_body` guards, and HTTP/transport error mapping."""
    requests: list[httpx2.Request] = []
    model = _fishaudio_model(
        'transcribe-2-pro',
        lambda req: httpx2.Response(
            429, json={'status': 429, 'message': 'Concurrency limit', 'code': 'rate_limit', 'request_id': 'err_1'}
        ),
        requests,
    )

    with pytest.raises(UserError, match='Cannot combine `fishaudio_num_speakers`'):
        await model.transcribe(
            AUDIO, settings=FishAudioTranscriptionSettings(fishaudio_num_speakers=2, fishaudio_min_speakers=1)
        )
    with pytest.raises(UserError, match='cannot exceed'):
        await model.transcribe(
            AUDIO, settings=FishAudioTranscriptionSettings(fishaudio_min_speakers=3, fishaudio_max_speakers=1)
        )
    with pytest.raises(UserError, match='diarize=False'):
        await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(diarize=False, fishaudio_num_speakers=2))
    with pytest.raises(UserError, match='integer >= 1'):
        await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(fishaudio_num_speakers=0))
    with pytest.raises(UserError, match='integer >= 1'):
        await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(fishaudio_min_speakers=True))
    with pytest.raises(UserError, match='HTTP header'):
        await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(extra_body={'model': 'transcribe-1'}))
    with pytest.raises(UserError, match='HTTP header'):
        await model.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(extra_body={'audio': 'bad'}))

    assert requests == []

    with pytest.raises(ModelRateLimitError) as exc_info:
        await model.transcribe(AUDIO)
    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 429

    err_responses = iter([httpx2.Response(401, json={'status': 401, 'message': 'Unauthorized'})])
    auth_model = _fishaudio_model('transcribe-2-pro', lambda req: next(err_responses), [])
    with pytest.raises(ModelAuthenticationError):
        await auth_model.transcribe(AUDIO)

    def raise_connect(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('refused')

    with pytest.raises(ModelConnectionError):
        await _fishaudio_model('transcribe-2-pro', raise_connect, []).transcribe(AUDIO)

    def raise_timeout(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout('timed out')

    with pytest.raises(ModelTimeoutError):
        await _fishaudio_model('transcribe-2-pro', raise_timeout, []).transcribe(AUDIO)


@requires_logfire
async def test_fishaudio_transcription_instrumentation_redacts_content(capfire: CaptureLogfire):
    """Not a VCR test: pins that `include_content=False` omits transcript, `keyterms`, and escape hatches."""
    model = _fishaudio_model(
        'transcribe-2-pro',
        lambda req: httpx2.Response(
            200,
            json={'text': 'secret transcript', 'duration': 2.5, 'language_code': 'en', 'segments': []},
        ),
        [],
    )
    transcriber = Transcriber(model, instrument=InstrumentationSettings(include_content=False))
    result = await transcriber.transcribe(
        AUDIO,
        settings=FishAudioTranscriptionSettings(
            languages=['en'],
            keyterms=['SecretPatient'],
            extra_headers={'X-Secret': 'val'},
            extra_body={'secret_field': 'hidden'},
        ),
    )
    assert result.text == 'secret transcript'
    span = capfire.exporter.exported_spans[0]
    assert span.attributes is not None
    attrs = dict(span.attributes)
    assert 'transcript' not in attrs
    assert 'transcription_settings' not in attrs
    assert attrs['gen_ai.provider.name'] == 'fishaudio'
    assert attrs['gen_ai.request.model'] == 'transcribe-2-pro'
    assert attrs['pydantic_ai.request.languages'] == ('en',)
    serialized = json.dumps(attrs)
    assert 'SecretPatient' not in serialized
    assert 'X-Secret' not in serialized
    assert 'secret_field' not in serialized


async def test_fishaudio_transcription_diarize_respects_profile_overrides():
    """Not a VCR test: pins that `diarize`, speaker counts, and `timestamps='segment'` follow `profile=` overrides."""
    requests: list[httpx2.Request] = []
    client = _httpx2_client(lambda req: httpx2.Response(200, json={'text': 'ok', 'segments': []}), requests)
    provider = FishAudioProvider(api_key='fish-test', http_client=client)

    # Disabling diarization via `profile=` warns and omits `diarize` and speaker counts even on `transcribe-2-pro`.
    disabled = FishAudioTranscriptionModel(
        'transcribe-2-pro', provider=provider, profile={'supports_diarization': False}
    )
    with pytest.warns(UnsupportedSettingWarning) as disabled_warnings:
        await disabled.transcribe(
            AUDIO, settings=FishAudioTranscriptionSettings(diarize=True, fishaudio_num_speakers=2)
        )
    disabled_msgs = [str(w.message) for w in disabled_warnings]
    assert any('diarize' in m for m in disabled_msgs)
    assert any('fishaudio_num_speakers' in m for m in disabled_msgs)
    assert _multipart_field_values(requests[-1].content) == []

    # Enabling diarization via `profile=` on an unlisted model forwards `diarize` and speaker counts, and validates them.
    enabled = FishAudioTranscriptionModel(
        'future-pro-model',
        provider=provider,
        profile={
            'supports_diarization': True,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
        },
    )
    await enabled.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(diarize=True, fishaudio_num_speakers=2))
    assert _multipart_field_values(requests[-1].content) == [
        ('ignore_timestamps', 'false'),
        ('diarize', 'true'),
        ('num_speakers', '2'),
    ]

    with pytest.raises(UserError, match='integer >= 1'):
        await enabled.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(fishaudio_num_speakers=0))

    with pytest.warns(UnsupportedSettingWarning, match="timestamps='segment'"):
        await enabled.transcribe(AUDIO, settings=FishAudioTranscriptionSettings(timestamps='segment', diarize=False))
    assert ('ignore_timestamps', 'false') not in _multipart_field_values(requests[-1].content)


@pytest.mark.vcr
async def test_fishaudio_transcribe_2_pro_vcr(
    fishaudio_api_key: str,
    audio_content: BinaryContent,
    request_capture: RequestCapture,
):
    model = FishAudioTranscriptionModel(
        'transcribe-2-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=FishAudioTranscriptionSettings(
            languages=['en'],
            timestamps='word',
            diarize=True,
            keyterms=['Marcelo'],
            fishaudio_tag_audio_events=True,
            fishaudio_text_format='written',
            fishaudio_verbatim=False,
        ),
    )

    assert request_capture.headers[0]['model'] == 'transcribe-2-pro'
    assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot(
        [
            ('language', 'en'),
            ('ignore_timestamps', 'false'),
            ('diarize', 'true'),
            ('tag_audio_events', 'true'),
            ('text_format', 'written'),
            ('verbatim', 'false'),
            ('keyterms', 'Marcelo'),
        ]
    )
    assert result.text == snapshot('Hello, my name is Marcelo.')
    assert result.language == snapshot('en')
    assert result.model_name == 'transcribe-2-pro'
    assert result.provider_name == 'fishaudio'
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello', start_ms=1680, duration_ms=480),
            SpeechTimestamp(text='my', start_ms=2320, duration_ms=240),
            SpeechTimestamp(text='name', start_ms=2560, duration_ms=560),
            SpeechTimestamp(text='is', start_ms=3200, duration_ms=240),
            SpeechTimestamp(text='Marcelo', start_ms=3440, duration_ms=560),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
    assert result.provider_response_id is not None
    assert result.provider_details == snapshot(
        {
            'duration': 4.488,
            'language_code': 'en',
            'speaker_turns': [
                {'speaker': 'speaker:0', 'text': 'Hello, my name is Marcelo.', 'start': 1.68, 'end': 4.0}
            ],
        }
    )


@pytest.mark.vcr
async def test_fishaudio_transcribe_2_pro_segment_diarize_vcr(
    fishaudio_api_key: str,
    audio_content: BinaryContent,
    request_capture: RequestCapture,
):
    model = FishAudioTranscriptionModel(
        'transcribe-2-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=FishAudioTranscriptionSettings(timestamps='segment', diarize=True),
    )

    assert request_capture.headers[0]['model'] == 'transcribe-2-pro'
    assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot(
        [('ignore_timestamps', 'false'), ('diarize', 'true')]
    )
    assert result.text == snapshot('Hello, my name is Marcelo.')
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(
                text='Hello, my name is Marcelo.',
                start_ms=1680,
                duration_ms=2320,
                granularity='segment',
                speaker_id='speaker:0',
            )
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
    assert result.provider_details is not None
    assert 'segments' in result.provider_details


@pytest.mark.vcr
async def test_fishaudio_transcribe_1_pro_vcr(
    fishaudio_api_key: str,
    audio_content: BinaryContent,
    request_capture: RequestCapture,
):
    model = FishAudioTranscriptionModel(
        'transcribe-1-pro',
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
    )

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=FishAudioTranscriptionSettings(timestamps='word'),
    )

    assert request_capture.headers[0]['model'] == 'transcribe-1-pro'
    assert _multipart_field_values(request_capture.raw_bodies[0]) == snapshot([('ignore_timestamps', 'false')])
    assert result.text == snapshot('Hello, my name is Marcelo.')
    assert result.language == snapshot(None)
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello', start_ms=1680, duration_ms=480),
            SpeechTimestamp(text='my', start_ms=2320, duration_ms=240),
            SpeechTimestamp(text='name', start_ms=2560, duration_ms=560),
            SpeechTimestamp(text='is', start_ms=3200, duration_ms=240),
            SpeechTimestamp(text='Marcelo', start_ms=3440, duration_ms=560),
        ]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=4.488))
