"""Tests for the `pydantic_ai.transcription` package."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from typing import Any, cast, get_args
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest

from pydantic_ai import (
    AudioUrl,
    BinaryAudio,
    BinaryContent,
    BinaryImage,
    SpeechPart,
    SpeechTimestamp,
    Transcriber,
    UploadedFile,
    VideoUrl,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelTimeoutError,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.models import (
    _request_download_budget,  # pyright: ignore[reportPrivateUsage]
    override_allow_model_requests,
)
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.transcription import (
    DEFAULT_TRANSCRIPTION_PROFILE,
    InstrumentedTranscriptionModel,
    KnownTranscriptionModelName,
    TestTranscriptionModel,
    TranscriptionInput,
    TranscriptionModel,
    TranscriptionResult,
    TranscriptionSettings,
    WrapperTranscriptionModel,
    _helpers as transcription_helpers,
    _languages as transcription_languages,
    infer_transcription_model,
    instrument_transcription_model,
    merge_transcription_profile,
)
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import IsDatetime, IsInt, IsStr, TestEnv, try_import

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
]

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

with try_import() as openai_imports_successful:
    from openai import AsyncOpenAI

    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.realtime.openai import LatestOpenAIRealtimeTranscriptionModelNames
    from pydantic_ai.transcription.openai import (
        LatestOpenAITranscriptionModelNames,
        OpenAITranscriptionModel,
        OpenAITranscriptionSettings,
    )

requires_openai = pytest.mark.skipif(not openai_imports_successful(), reason='OpenAI not installed')

AUDIO = BinaryContent(data=b'fake ogg audio', media_type='audio/ogg')


async def test_transcriber_with_test_model():
    """Not a VCR test: exercises `Transcriber` with the in-memory `TestTranscriptionModel` double without HTTP I/O."""
    test_model = TestTranscriptionModel(text='Hello world.')
    transcriber = Transcriber(test_model)

    result = await transcriber.transcribe(AUDIO)

    assert result == snapshot(
        TranscriptionResult(
            text='Hello world.',
            model_name='test',
            provider_name='test',
            timestamp=IsDatetime(),
            usage=RequestUsage(output_tokens=3),
            provider_response_id=IsStr(),
        )
    )
    assert test_model.last_audio is AUDIO
    assert test_model.last_settings == {}


def test_transcribe_sync():
    """Not a VCR test: verifies `Transcriber.transcribe_sync()` event-loop wrapper over `TestTranscriptionModel` without HTTP I/O."""
    result = Transcriber(TestTranscriptionModel()).transcribe_sync(AUDIO)

    assert result.text == 'success (no audio transcribed)'


def test_transcription_result_cost_requires_model_name():
    """Not a VCR test: checks local `TranscriptionResult.cost()` validation guard without HTTP I/O."""
    result = TranscriptionResult('Hello', model_name='', provider_name='openai')

    with pytest.raises(ValueError, match='Model name is required to calculate price'):
        result.cost()


async def test_settings_merge_model_then_transcriber_then_call():
    """Not a VCR test: verifies per-call > transcriber > model settings precedence via `TestTranscriptionModel` without HTTP I/O."""
    test_model = TestTranscriptionModel(settings={'languages': ['fr'], 'extra_body': {'tier': 'base'}})
    transcriber = Transcriber(test_model, settings={'languages': ['de'], 'extra_headers': {'x-team': 'voice'}})

    await transcriber.transcribe(AUDIO, settings={'extra_body': {'tier': 'call'}})

    assert test_model.last_settings == {
        'languages': ['de'],
        'extra_headers': {'x-team': 'voice'},
        'extra_body': {'tier': 'call'},
    }


def test_validate_extra_body_rejects_non_mapping():
    """`TranscriptionSettings.extra_body` is typed `Mapping[str, object] | None`; a non-mapping that gets through at runtime is rejected naming `extra_body`."""
    assert transcription_helpers.validate_extra_body({'tier': 'base'}) == {'tier': 'base'}
    assert transcription_helpers.validate_extra_body(None) is None

    with pytest.raises(UserError, match=r'`extra_body` must be a dict'):
        transcription_helpers.validate_extra_body('not-a-dict')


@pytest.mark.parametrize(
    'audio',
    [
        AudioUrl('https://example.com/voice-message.ogg'),
        VideoUrl('https://example.com/clip.mp4'),
        BinaryAudio(data=b'fake mp3 audio', media_type='audio/mpeg'),
        BinaryContent(data=b'fake wav audio', media_type='audio/wav'),
        BinaryContent(data=b'fake webm video', media_type='video/webm'),
    ],
)
async def test_accepts_audio_video_urls_and_binary_content(audio: TranscriptionInput):
    """Not a VCR test: checks `Transcriber` forwards all `TranscriptionInput` types using `TestTranscriptionModel` without HTTP I/O."""
    test_model = TestTranscriptionModel()

    await Transcriber(test_model).transcribe(audio)

    assert test_model.last_audio is audio


async def test_rejects_binary_content_without_audio_media_type():
    """Not a VCR test: pre-request input guard raises `UserError` locally before any HTTP request is sent."""
    with pytest.raises(UserError, match="Transcription input must have an audio or video media type, got 'image/png'"):
        await TestTranscriptionModel().transcribe(BinaryImage(data=b'fake png', media_type='image/png'))


@pytest.mark.parametrize(
    'bad_input',
    [
        b'raw bytes',
        UploadedFile(file_id='file-123', provider_name='openai'),
    ],
)
async def test_rejects_input_that_is_not_audio_content(bad_input: bytes | UploadedFile):
    """Not a VCR test: pre-request input type check raises `UserError` locally before any HTTP request is sent."""
    with pytest.raises(
        UserError,
        match='Transcription input must be an `AudioUrl`, `VideoUrl`, or `BinaryContent` instance',
    ):
        await TestTranscriptionModel().transcribe(cast(TranscriptionInput, bad_input))


def test_transcription_model_profile_defaults_and_overrides():
    """Not a VCR test: checks `TranscriptionModel.profile` and `merge_transcription_profile` pure Python resolution without HTTP I/O."""
    default_model = TestTranscriptionModel()
    assert default_model.profile == DEFAULT_TRANSCRIPTION_PROFILE

    dict_override = TestTranscriptionModel(profile={'supports_multiple_languages': True})
    assert dict_override.profile.get('supports_multiple_languages') is True
    assert dict_override.profile.get('supports_diarization') is False

    fn_override = TestTranscriptionModel(profile=lambda p: {**p, 'supports_diarization': True})
    assert fn_override.profile.get('supports_diarization') is True
    assert WrapperTranscriptionModel(fn_override).profile == fn_override.profile

    assert merge_transcription_profile(None, {'supports_keyterms': True}) == {'supports_keyterms': True}
    assert merge_transcription_profile({'supports_keyterms': True}, None) == {'supports_keyterms': True}


def test_transcription_result_cost_rejects_unmeasured_usage():
    """Not a VCR test: checks local `TranscriptionResult.cost()` error on `unmeasured_requests` without HTTP I/O."""
    result = TranscriptionResult(
        'Hi.',
        model_name='whisper-1',
        provider_name='openai',
        usage=RequestUsage(unmeasured_requests=1),
    )
    with pytest.raises(ValueError, match=r'usage\.unmeasured_requests'):
        result.cost()


def test_transcription_result_to_speech_part():
    """Not a VCR test: checks pure in-memory `TranscriptionResult.to_speech_part()` conversion without HTTP I/O."""
    ts = [SpeechTimestamp(text='Hi', start_ms=0, duration_ms=200)]
    result = TranscriptionResult(
        'Hi.',
        model_name='whisper-1',
        provider_name='openai',
        timestamps=ts,
        provider_response_id='resp_1',
        provider_details={'language': 'english'},
    )
    user_part = result.to_speech_part(audio=AUDIO)
    assert user_part == SpeechPart(
        speaker='user',
        transcript='Hi.',
        audio=AUDIO,
        timestamps=ts,
        id=None,
        provider_name='openai',
        provider_details={'response_id': 'resp_1', 'language': 'english'},
    )
    assert user_part.timestamps is not ts
    assert user_part.provider_details is not result.provider_details

    response_id_only = TranscriptionResult('Id', model_name='m', provider_name='p', provider_response_id='resp_2')
    assert response_id_only.to_speech_part() == SpeechPart(
        speaker='user',
        transcript='Id',
        timestamps=None,
        id=None,
        provider_name='p',
        provider_details={'response_id': 'resp_2'},
    )

    explicit_response_id = TranscriptionResult(
        'Explicit',
        model_name='m',
        provider_name='p',
        provider_response_id='resp_fallback',
        provider_details={'response_id': 'resp_explicit'},
    )
    assert explicit_response_id.to_speech_part() == SpeechPart(
        speaker='user',
        transcript='Explicit',
        timestamps=None,
        id=None,
        provider_name='p',
        provider_details={'response_id': 'resp_explicit'},
    )

    empty_result = TranscriptionResult('Empty', model_name='m', provider_name='')
    assistant_part = empty_result.to_speech_part(speaker='assistant')
    assert assistant_part == SpeechPart(speaker='assistant', transcript='Empty', timestamps=None, provider_name=None)


def test_speech_timestamp_speaker_id_serializes_as_null():
    """Not a VCR test: checks Pydantic serialization schema for `SpeechTimestamp.speaker_id` without HTTP I/O."""
    from pydantic import TypeAdapter

    adapter = TypeAdapter(SpeechTimestamp)
    without_speaker = SpeechTimestamp(text='hi', start_ms=0, duration_ms=100)
    assert adapter.dump_python(without_speaker) == {
        'text': 'hi',
        'start_ms': 0,
        'duration_ms': 100,
        'granularity': 'word',
        'speaker_id': None,
    }
    with_speaker = SpeechTimestamp(text='hi', start_ms=0, duration_ms=100, speaker_id='speaker_0')
    assert adapter.dump_python(with_speaker)['speaker_id'] == 'speaker_0'


async def test_transcription_model_opens_download_budget():
    """Not a VCR test: checks `TranscriptionModel.__init_subclass__` per-request download budget contextvar lifecycle without HTTP I/O."""
    seen_budget = None

    class BudgetCheckingModel(TranscriptionModel):
        @property
        def model_name(self) -> str:
            return 'budget-check'

        @property
        def system(self) -> str:
            return 'test'

        async def transcribe(
            self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
        ) -> TranscriptionResult:
            nonlocal seen_budget
            seen_budget = _request_download_budget.get()
            return TranscriptionResult('ok', model_name=self.model_name, provider_name=self.system)

    assert _request_download_budget.get() is None
    await BudgetCheckingModel().transcribe(AUDIO)
    assert seen_budget is not None
    assert _request_download_budget.get() is None


async def test_override():
    """Not a VCR test: checks `Transcriber.override` nesting using `TestTranscriptionModel` without HTTP I/O."""
    transcriber = Transcriber(TestTranscriptionModel(text='original'))
    override_model = TestTranscriptionModel(text='overridden')

    with transcriber.override(model=override_model):
        assert (await transcriber.transcribe(AUDIO)).text == 'overridden'
        with transcriber.override():
            assert (await transcriber.transcribe(AUDIO)).text == 'overridden'

    assert (await transcriber.transcribe(AUDIO)).text == 'original'


async def test_override_with_falsy_model():
    """Not a VCR test: verifies falsy `TranscriptionModel` overrides apply by presence using a local subclass without HTTP I/O."""

    class FalsyTranscriptionModel(TestTranscriptionModel):
        def __len__(self) -> int:
            return 0

    falsy_model = FalsyTranscriptionModel(text='overridden')
    assert not falsy_model
    transcriber = Transcriber(TestTranscriptionModel(text='original'))

    with transcriber.override(model=falsy_model):
        assert (await transcriber.transcribe(AUDIO)).text == 'overridden'


@requires_openai
async def test_override_with_model_name(env: TestEnv):
    """Not a VCR test: `override(model='openai:whisper-1')` infers the model locally and hits its pre-request AAC guard before any HTTP request."""
    env.set('OPENAI_API_KEY', 'test-api-key')
    transcriber = Transcriber(TestTranscriptionModel())

    with transcriber.override(model='openai:whisper-1'):
        with pytest.raises(UserError, match='OpenAI transcription supports'):
            await transcriber.transcribe(BinaryContent(data=b'fake aac', media_type='audio/aac'))


@requires_openai
def test_transcriber_resolves_model_eagerly_without_deferred_check(env: TestEnv):
    """Not a VCR test: verifies eager constructor model resolution without executing an HTTP request."""
    env.set('OPENAI_API_KEY', 'test-api-key')

    transcriber = Transcriber('openai:gpt-4o-transcribe', defer_model_check=False)

    assert isinstance(transcriber.model, OpenAITranscriptionModel)
    assert transcriber.model.model_name == 'gpt-4o-transcribe'


def test_transcriber_defers_model_resolution():
    """Not a VCR test: verifies deferred string retention in `Transcriber.model` without executing an HTTP request."""
    transcriber = Transcriber('openai:gpt-4o-transcribe')

    assert transcriber.model == 'openai:gpt-4o-transcribe'


def test_infer_transcription_model_returns_model_instances_unchanged():
    """Not a VCR test: checks `infer_transcription_model` identity pass-through without HTTP I/O."""
    model = TestTranscriptionModel()

    assert infer_transcription_model(model) is model


def test_infer_transcription_model_requires_provider_prefix():
    """Not a VCR test: checks local provider-prefix validation in `infer_transcription_model` without HTTP I/O."""
    with pytest.raises(
        ValueError, match='You must provide a provider prefix when specifying a transcription model name'
    ):
        infer_transcription_model('whisper-1')


@pytest.mark.parametrize('model', ['anthropic:claude-sonnet-4-5', 'bedrock:claude', 'gateway/azure:whisper'])
def test_infer_transcription_model_rejects_provider_without_transcription_support(model: str):
    """Not a VCR test: unsupported providers are rejected before the provider resolves, so no credentials or HTTP requests are needed."""
    provider_factory = MagicMock()
    provider_name = model.split(':', maxsplit=1)[0]

    with pytest.raises(UserError, match=f"Provider '{provider_name}' does not support transcription"):
        infer_transcription_model(model, provider_factory=provider_factory)

    provider_factory.assert_not_called()


def test_infer_transcription_model_rejects_mismatched_provider_from_factory():
    """Not a VCR test: exercises `infer_transcription_model` provider-type validation without HTTP I/O."""
    from pydantic_ai.providers.elevenlabs import ElevenLabsProvider

    with pytest.raises(UserError, match='DeepgramProvider'):
        infer_transcription_model('deepgram:nova-3', provider_factory=lambda _: ElevenLabsProvider(api_key='k'))


@requires_openai
@pytest.mark.parametrize('provider_name', ['openai', 'azure', 'litellm', 'openrouter'])
def test_infer_transcription_model_openai_compatible_providers(provider_name: str):
    """Not a VCR test: checks `infer_transcription_model` provider-factory routing without executing an HTTP request."""
    provider = OpenAIProvider(api_key='test-api-key')
    provider_factory = MagicMock(return_value=provider)

    model = infer_transcription_model(f'{provider_name}:whisper-1', provider_factory=provider_factory)

    assert isinstance(model, OpenAITranscriptionModel)
    assert model.model_name == 'whisper-1'
    provider_factory.assert_called_once_with(provider_name)


@requires_openai
def test_infer_transcription_model_gateway(env: TestEnv):
    """Not a VCR test: checks `gateway/openai:...` base URL inference without executing an HTTP request."""
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'test-api-key')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.dev/proxy')

    model = infer_transcription_model('gateway/openai:gpt-transcribe')

    assert isinstance(model, OpenAITranscriptionModel)
    assert model.model_name == 'gpt-transcribe'
    assert model.system == 'openai'
    assert model.base_url.startswith('https://gateway.pydantic.dev/proxy/')


@requires_openai
def test_known_transcription_model_names_match_curated_openai_models():
    """Not a VCR test: static typing literal consistency check without HTTP I/O."""
    curated_openai = set(get_args(LatestOpenAITranscriptionModelNames))
    known_openai = [name for name in get_args(KnownTranscriptionModelName.__value__) if name.startswith('openai:')]
    assert sorted(known_openai) == sorted(f'openai:{name}' for name in curated_openai)
    # Every curated OpenAI batch transcription model is also recognized by realtime input transcription.
    assert curated_openai <= set(get_args(LatestOpenAIRealtimeTranscriptionModelNames))


@requires_openai
async def test_wrapper_transcription_model_delegates(env: TestEnv):
    """Not a VCR test: checks `WrapperTranscriptionModel` property/method delegation and `deepcopy` using `TestTranscriptionModel` without HTTP I/O."""
    env.set('OPENAI_API_KEY', 'test-api-key')
    from_name = WrapperTranscriptionModel('openai:whisper-1')
    assert isinstance(from_name.wrapped, OpenAITranscriptionModel)
    assert from_name.base_url == 'https://api.openai.com/v1/'

    wrapped = TestTranscriptionModel('my-model', provider_name='my-provider', settings={'languages': ['en']})
    wrapper = WrapperTranscriptionModel(wrapped)

    result = await wrapper.transcribe(AUDIO)

    assert result.text == 'success (no audio transcribed)'
    assert wrapper.model_name == 'my-model'
    assert wrapper.system == 'my-provider'
    assert wrapper.settings == {'languages': ['en']}
    assert wrapper.base_url is None
    # Attributes the wrapper doesn't define are read from the wrapped model.
    assert wrapper.last_settings == {'languages': ['en']}
    copied = deepcopy(wrapper)
    assert copied.wrapped is not wrapper.wrapped
    assert copied.model_name == 'my-model'
    assert copied.settings == {'languages': ['en']}
    assert copied.last_settings == {'languages': ['en']}


def test_instrument_transcription_model_wraps_once():
    """Not a VCR test: checks `instrument_transcription_model` idempotent wrapping on `TestTranscriptionModel` without HTTP I/O."""
    model = TestTranscriptionModel()

    assert instrument_transcription_model(model, False) is model

    instrumented = instrument_transcription_model(model, True)
    assert isinstance(instrumented, InstrumentedTranscriptionModel)
    assert instrument_transcription_model(instrumented, True) is instrumented


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation(capfire: CaptureLogfire):
    """Not a VCR test: pins `CaptureLogfire` span/metric snapshots over `TestTranscriptionModel` with synthetic URL/headers and no HTTP I/O."""
    transcriber = Transcriber(TestTranscriptionModel(text='Book a table for two.'), instrument=True)

    await transcriber.transcribe(
        AudioUrl('https://example.com/private-voice-message.ogg'),
        settings={
            'languages': ['en'],
            'extra_headers': {'authorization': 'Bearer test'},
            'extra_body': {'application_data': 'test'},
        },
    )

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert span == snapshot(
        {
            'name': 'transcription test',
            'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'parent': None,
            'start_time': IsInt(),
            'end_time': IsInt(),
            'attributes': {
                'gen_ai.operation.name': 'transcription',
                'gen_ai.output.type': 'text',
                'gen_ai.provider.name': 'test',
                'gen_ai.request.model': 'test',
                'pydantic_ai.request.languages': ('en',),
                'transcription_settings': {'languages': ['en']},
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'transcription_settings': {'type': 'object'},
                        'timestamp_count': {'type': 'integer'},
                        'transcript': {'type': 'string'},
                    },
                },
                'logfire.span_type': 'span',
                'logfire.msg': 'transcription test',
                'gen_ai.usage.output_tokens': 6,
                'gen_ai.response.model': 'test',
                'timestamp_count': 0,
                'gen_ai.response.id': IsStr(),
                'transcript': 'Book a table for two.',
            },
        }
    )
    assert 'private-voice-message' not in str(span)
    assert 'Bearer test' not in str(span)

    metrics = capfire.get_collected_metrics()
    assert [metric['name'] for metric in metrics] == ['gen_ai.client.token.usage']
    data_points = metrics[0]['data']['data_points']
    assert len(data_points) == 1
    assert data_points[0]['attributes'] == snapshot(
        {
            'gen_ai.provider.name': 'test',
            'gen_ai.operation.name': 'transcription',
            'gen_ai.request.model': 'test',
            'gen_ai.response.model': 'test',
            'gen_ai.token.type': 'output',
        }
    )
    assert data_points[0]['sum'] == 6


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_respects_content_and_request_parameter_flags(capfire: CaptureLogfire):
    """Not a VCR test: verifies `CaptureLogfire` redaction flags over `TestTranscriptionModel` without HTTP I/O."""
    transcriber = Transcriber(
        TestTranscriptionModel(text='Book a table for two.'),
        instrument=InstrumentationSettings(include_content=False, include_model_request_parameters=False),
    )

    await transcriber.transcribe(AUDIO, settings={'languages': ['en']})

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert 'transcript' not in span['attributes']
    assert 'transcription_settings' not in span['attributes']
    assert span['attributes']['pydantic_ai.request.languages'] == ('en',)
    assert 'Book a table' not in str(span)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@requires_openai
@pytest.mark.parametrize('include_content', [True, False])
async def test_instrumentation_records_settings_only_with_include_content(
    capfire: CaptureLogfire, include_content: bool
):
    """Not a VCR test: uses `TestTranscriptionModel` and `CaptureLogfire` to verify operational `pydantic_ai.request.*` attrs and `include_content=True` gating without HTTP I/O."""
    transcriber = Transcriber(
        TestTranscriptionModel(),
        instrument=InstrumentationSettings(include_content=include_content, include_model_request_parameters=True),
    )

    custom_settings = cast(
        TranscriptionSettings,
        {
            **OpenAITranscriptionSettings(
                languages=['en', 'nl'],
                timestamps='word',
                diarize=True,
                timeout=30.0,
                keyterms=['Pydantic'],
                openai_temperature=0.2,
                openai_response_format='json',
                openai_prompt='Pydantic',
                extra_headers={'authorization': 'Bearer secret'},
                extra_body={'raw': 'secret-body'},
                extra_query={'token': 'secret'},
            ),
            'custom_provider_prompt': 'prior transcript',
        },
    )
    await transcriber.transcribe(AUDIO, settings=custom_settings)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    attrs = span['attributes']
    assert attrs['pydantic_ai.request.languages'] == ('en', 'nl')
    assert attrs['pydantic_ai.request.timestamps'] == 'word'
    assert attrs['pydantic_ai.request.diarize'] is True
    assert attrs['pydantic_ai.request.timeout'] == 30.0
    if include_content:
        assert attrs['transcription_settings'] == {
            'languages': ['en', 'nl'],
            'timestamps': 'word',
            'diarize': True,
            'timeout': 30.0,
            'keyterms': ['Pydantic'],
            'openai_temperature': 0.2,
            'openai_response_format': 'json',
            'openai_prompt': 'Pydantic',
            'custom_provider_prompt': 'prior transcript',
        }
        assert 'transcription_settings' in attrs['logfire.json_schema']['properties']
    else:
        assert 'transcription_settings' not in attrs
        assert 'transcription_settings' not in attrs['logfire.json_schema']['properties']
        assert 'prior transcript' not in str(attrs)
        assert 'Pydantic' not in str(attrs)
    assert 'Bearer secret' not in str(attrs)
    assert 'secret-body' not in str(attrs)
    assert 'secret' not in str(attrs)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_omits_empty_recorded_settings(capfire: CaptureLogfire):
    """Not a VCR test: verifies `CaptureLogfire` omits empty `transcription_settings` when only unrecorded headers are supplied over `TestTranscriptionModel`."""
    transcriber = Transcriber(TestTranscriptionModel(), instrument=True)

    await transcriber.transcribe(AUDIO, settings={'extra_headers': {'authorization': 'Bearer test'}})

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert 'transcription_settings' not in span['attributes']


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_prefers_usage_reported_cost(capfire: CaptureLogfire):
    """Not a VCR test: verifies `CaptureLogfire` prefers explicit `usage.cost` on a synthetic subclass without HTTP I/O."""

    class CostReportingModel(TestTranscriptionModel):
        async def transcribe(
            self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
        ) -> TranscriptionResult:
            return TranscriptionResult(
                'Hello',
                model_name='unknown-model',
                provider_name='custom',
                usage=RequestUsage(audio_seconds=10.0, cost=Decimal('0.0123')),
            )

    await Transcriber(CostReportingModel(), instrument=True).transcribe(AUDIO)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert span['attributes']['operation.cost'] == 0.0123


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_does_not_record_metrics_when_transcription_fails(capfire: CaptureLogfire):
    """Not a VCR test: verifies `CaptureLogfire` error-span/metric suppression when an injected `RuntimeError` is raised without HTTP I/O."""
    wrapped = TestTranscriptionModel()
    wrapped.transcribe = AsyncMock(side_effect=RuntimeError('transcription failed'))
    model = InstrumentedTranscriptionModel(wrapped)

    with pytest.raises(RuntimeError, match='transcription failed'):
        await model.transcribe(AUDIO)

    assert capfire.metrics_reader.get_metrics_data() is None
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert span['attributes']['logfire.level_num'] == 17


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrument_all(capfire: CaptureLogfire):
    """Not a VCR test: verifies global `Transcriber.instrument_all()` toggling over `TestTranscriptionModel` without HTTP I/O."""
    transcriber = Transcriber(TestTranscriptionModel())
    Transcriber.instrument_all()
    try:
        await transcriber.transcribe(AUDIO)
    finally:
        Transcriber.instrument_all(False)

    await transcriber.transcribe(AUDIO)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert len([span for span in spans if 'transcription' in span['name']]) == 1


def _openai_model(
    model_name: str,
    respond: Callable[[httpx2.Request], httpx2.Response],
    requests: list[httpx2.Request],
) -> OpenAITranscriptionModel:
    """An `OpenAITranscriptionModel` whose HTTP requests are recorded and answered by `respond`."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return respond(request)

    client = AsyncOpenAI(
        api_key='test-api-key',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAITranscriptionModel(model_name, provider=OpenAIProvider(openai_client=client))


def _json_response(body: dict[str, Any]) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda request: httpx2.Response(200, json=body)


def _form(request: httpx2.Request) -> dict[str, str | list[str]]:
    """The multipart form fields of a request, with the uploaded file summarized as its name and content type."""
    message = BytesParser(policy=policy.HTTP).parsebytes(
        f'Content-Type: {request.headers["content-type"]}\r\n\r\n'.encode() + request.content
    )
    fields: dict[str, str | list[str]] = {}
    for part in message.iter_parts():
        name = cast(str, part.get_param('name', header='content-disposition'))
        payload = cast(bytes, part.get_payload(decode=True))
        if filename := part.get_filename():
            value = f'{filename} ({part.get_content_type()}, {len(payload)} bytes)'
        else:
            value = payload.decode()
        if name in fields:
            existing = fields[name]
            fields[name] = [*existing, value] if isinstance(existing, list) else [existing, value]
        else:
            fields[name] = value
    return fields


@requires_openai
async def test_openai_token_billed_transcription():
    """Pins the outbound multipart form (`language`, `prompt`, `temperature: '0'`, custom header) on the wire.

    Uses `MockTransport` rather than a VCR cassette because cassette matching checks method and URI and would not
    catch a dropped multipart field; real token-usage response mapping is covered by `test_openai_gpt_4o_mini_transcribe_vcr`.
    """
    requests: list[httpx2.Request] = []
    model = _openai_model(
        'gpt-4o-transcribe',
        _json_response(
            {
                'text': 'Hallo, ich hätte gern einen Tisch für zwei.',
                'usage': {
                    'type': 'tokens',
                    'input_tokens': 120,
                    'input_token_details': {'text_tokens': 20, 'audio_tokens': 100},
                    'output_tokens': 15,
                    'total_tokens': 135,
                },
            }
        ),
        requests,
    )

    result = await Transcriber(model).transcribe(
        AUDIO,
        settings=OpenAITranscriptionSettings(
            languages=['de'],
            openai_temperature=0,
            openai_prompt='Tisch',
            extra_headers={'x-request-tag': 'voice'},
            extra_body={'custom_flag': 'true'},
        ),
    )

    assert [request.url.path for request in requests] == ['/v1/audio/transcriptions']
    assert requests[0].headers['x-request-tag'] == 'voice'
    assert _form(requests[0]) == snapshot(
        {
            'model': 'gpt-4o-transcribe',
            'language': 'de',
            'prompt': 'Tisch',
            'response_format': 'json',
            'temperature': '0',
            'custom_flag': 'true',
            'file': 'audio.ogg (audio/ogg, 14 bytes)',
        }
    )
    assert result == snapshot(
        TranscriptionResult(
            text='Hallo, ich hätte gern einen Tisch für zwei.',
            model_name='gpt-4o-transcribe',
            provider_name='openai',
            timestamp=IsDatetime(),
            usage=RequestUsage(input_tokens=120, output_tokens=15, input_audio_tokens=100),
            provider_url='https://api.openai.com/v1/',
        )
    )
    assert result.cost().total_price == snapshot(Decimal('0.00080'))


@requires_openai
@pytest.mark.parametrize(
    'model_name,languages,expected_wire',
    [
        ('gpt-transcribe', ['en'], 'en'),
        ('gpt-transcribe', ['fr', 'en'], ['fr', 'en']),
        ('gpt-transcribe-2026-01-01', ['fr', 'en'], ['fr', 'en']),
    ],
)
async def test_openai_multiple_languages_forwards_languages_field(
    model_name: str, languages: list[str], expected_wire: str | list[str]
):
    """Pins the outbound `languages[]` field on `gpt-transcribe` (and dated snapshots) for single- and multi-entry hints.

    Uses `MockTransport` rather than a VCR cassette because the claim is about the exact multipart field name on the
    wire, which method+URI cassette matching would not detect if renamed or dropped.
    """
    requests: list[httpx2.Request] = []
    model = _openai_model(
        model_name,
        _json_response(
            {
                'text': 'Bonjour, hello.',
                'languages': [{'code': code} for code in languages],
                'usage': {'type': 'duration', 'seconds': 2.5},
            }
        ),
        requests,
    )

    result = await model.transcribe(AUDIO, settings={'languages': languages})

    assert _form(requests[0]) == {
        'model': model_name,
        'languages[]': expected_wire,
        'response_format': 'json',
        'file': 'audio.ogg (audio/ogg, 14 bytes)',
    }
    assert result.provider_details == {'languages': languages}
    assert result.usage == RequestUsage(audio_seconds=2.5)
    assert result.timestamps == []


@requires_openai
async def test_openai_multiple_languages_uses_first_entry_on_single_language_model():
    """Models that only accept a single `language` parameter send `languages[0]` and warn about the dropped entries.

    Uses `MockTransport` rather than a VCR cassette to inspect the exact outbound multipart fields on the wire.
    """
    requests: list[httpx2.Request] = []
    model = _openai_model('whisper-1', _json_response({'text': 'Hallo.'}), requests)

    with pytest.warns(
        UnsupportedSettingWarning,
        match=r"Model 'whisper-1' only accepts a single language hint; using the first entry and ignoring the rest\.",
    ):
        await model.transcribe(AUDIO, settings={'languages': ['de', 'en']})

    assert _form(requests[0]) == snapshot(
        {
            'model': 'whisper-1',
            'language': 'de',
            'response_format': 'json',
            'file': 'audio.ogg (audio/ogg, 14 bytes)',
        }
    )


@requires_openai
def test_openai_profile_defaults():
    """Not a VCR test: profile flags are resolved locally at construction before any HTTP request, so a cassette cannot pin them."""
    provider = OpenAIProvider(api_key='test-key')
    gpt_transcribe = OpenAITranscriptionModel('gpt-transcribe', provider=provider)
    assert gpt_transcribe.profile.get('supports_multiple_languages') is True
    assert gpt_transcribe.profile.get('supported_timestamp_granularities') == frozenset()

    gpt_4o = OpenAITranscriptionModel('gpt-4o-transcribe', provider=provider)
    assert gpt_4o.profile.get('supports_multiple_languages') is False
    assert gpt_4o.profile.get('supported_timestamp_granularities') == frozenset()

    whisper = OpenAITranscriptionModel('whisper-1', provider=provider)
    assert whisper.profile.get('supports_multiple_languages') is False
    assert whisper.profile.get('supported_timestamp_granularities') == frozenset({'word', 'segment'})


@requires_openai
async def test_openai_verbose_json_segments():
    """Pins multi-segment `start_ms`/`duration_ms` mapping from `verbose_json`.

    Uses `MockTransport` rather than a VCR cassette because the recorded fixture clip (`test_openai_whisper_verbose_json_vcr`)
    transcribes as a single segment, so exact two-segment offset/duration math requires synthetic segments.
    """
    requests: list[httpx2.Request] = []
    model = _openai_model(
        'whisper-1',
        _json_response(
            {
                'task': 'transcribe',
                'language': 'english',
                'duration': 4.2,
                'text': 'Book a table. For two, please.',
                'segments': [
                    {
                        'id': 0,
                        'seek': 0,
                        'start': 0.0,
                        'end': 1.6,
                        'text': ' Book a table.',
                        'tokens': [50364, 9476],
                        'temperature': 0.0,
                        'avg_logprob': -0.2,
                        'compression_ratio': 0.9,
                        'no_speech_prob': 0.01,
                    },
                    {
                        'id': 1,
                        'seek': 0,
                        'start': 1.6,
                        'end': 4.2,
                        'text': ' For two, please.',
                        'tokens': [50444, 1171],
                        'temperature': 0.0,
                        'avg_logprob': -0.3,
                        'compression_ratio': 0.9,
                        'no_speech_prob': 0.02,
                    },
                ],
                'usage': {'type': 'duration', 'seconds': 5},
            }
        ),
        requests,
    )

    result = await model.transcribe(
        BinaryContent(data=b'fake wav audio', media_type='audio/x-wav'),
        settings=OpenAITranscriptionSettings(openai_response_format='verbose_json'),
    )

    assert _form(requests[0]) == snapshot(
        {'model': 'whisper-1', 'response_format': 'verbose_json', 'file': 'audio.wav (audio/x-wav, 14 bytes)'}
    )
    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text=' Book a table.', start_ms=0, duration_ms=1600, granularity='segment'),
            SpeechTimestamp(text=' For two, please.', start_ms=1600, duration_ms=2600, granularity='segment'),
        ]
    )
    assert result.language == 'en'
    assert result.provider_details == snapshot({'language': 'english', 'duration': 4.2})
    assert result.usage == snapshot(RequestUsage(audio_seconds=5.0))
    assert result.cost().total_price == snapshot(Decimal('0.0005'))


@requires_openai
async def test_openai_verbose_json_words_and_duration_fallback():
    """Not a VCR test: pins synthetic `verbose_json` responses with `words` but no `segments` and omitted `usage` (as returned by OpenAI-compatible servers)."""
    model = _openai_model(
        'whisper-1',
        _json_response(
            {
                'task': 'transcribe',
                'language': 'english',
                'duration': 3.5,
                'text': 'Hello world',
                'words': [
                    {'word': 'Hello', 'start': 0.0, 'end': 0.5},
                    {'word': 'world', 'start': 0.6, 'end': 1.1},
                ],
            }
        ),
        [],
    )

    result = await model.transcribe(
        AUDIO,
        settings=OpenAITranscriptionSettings(openai_response_format='verbose_json'),
    )

    assert result.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word'),
            SpeechTimestamp(text='world', start_ms=600, duration_ms=500, granularity='word'),
        ]
    )
    assert result.usage == RequestUsage(audio_seconds=3.5)


@requires_openai
async def test_openai_verbose_json_without_timestamps_or_duration():
    """Uses `MockTransport` rather than a VCR cassette because empty/zero-duration `verbose_json` responses are synthetic edge cases."""
    model = _openai_model(
        'whisper-1',
        _json_response({'task': 'transcribe', 'language': 'english', 'duration': 0.0, 'text': ''}),
        [],
    )

    result = await model.transcribe(
        AUDIO,
        settings=OpenAITranscriptionSettings(openai_response_format='verbose_json'),
    )

    assert result.text == ''
    assert result.timestamps == []
    assert result.usage == RequestUsage()

    disabled = await model.transcribe(
        AUDIO,
        settings=OpenAITranscriptionSettings(openai_response_format='verbose_json', timestamps=False),
    )
    assert disabled.timestamps == []


@requires_openai
async def test_openai_verbose_json_keeps_single_granularity_and_moves_other_to_provider_details():
    """Not a VCR test: pins single-granularity `timestamps` selection when `verbose_json` returns both `words` and `segments`."""
    payload: dict[str, Any] = {
        'task': 'transcribe',
        'language': 'english',
        'duration': 2.0,
        'text': 'Hello world',
        'segments': [
            {
                'id': 0,
                'seek': 0,
                'start': 0.0,
                'end': 1.1,
                'text': 'Hello world',
                'tokens': [1],
                'temperature': 0.0,
                'avg_logprob': -0.1,
                'compression_ratio': 1.0,
                'no_speech_prob': 0.0,
            }
        ],
        'words': [{'word': 'Hello', 'start': 0.0, 'end': 0.5}, {'word': 'world', 'start': 0.6, 'end': 1.1}],
    }
    model = _openai_model('whisper-1', _json_response(payload), [])

    word_res = await model.transcribe(AUDIO, settings=OpenAITranscriptionSettings(timestamps='word'))
    assert word_res.timestamps == [
        SpeechTimestamp(text='Hello', start_ms=0, duration_ms=500, granularity='word'),
        SpeechTimestamp(text='world', start_ms=600, duration_ms=500, granularity='word'),
    ]
    assert word_res.provider_details is not None
    assert 'segments' in word_res.provider_details
    assert 'words' not in word_res.provider_details

    seg_res = await model.transcribe(AUDIO, settings=OpenAITranscriptionSettings(timestamps='segment'))
    assert seg_res.timestamps == [
        SpeechTimestamp(text='Hello world', start_ms=0, duration_ms=1100, granularity='segment'),
    ]
    assert seg_res.provider_details is not None
    assert 'words' in seg_res.provider_details
    assert 'segments' not in seg_res.provider_details

    disabled_res = await model.transcribe(
        AUDIO,
        settings=OpenAITranscriptionSettings(openai_response_format='verbose_json', timestamps=False),
    )
    assert disabled_res.timestamps == []
    assert disabled_res.provider_details is not None
    assert 'segments' in disabled_res.provider_details
    assert 'words' in disabled_res.provider_details


@requires_openai
@pytest.mark.parametrize(
    'usage,expected',
    [
        pytest.param(None, RequestUsage(unmeasured_requests=1), id='no_usage'),
        pytest.param(
            {'type': 'tokens', 'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12},
            RequestUsage(input_tokens=10, output_tokens=2),
            id='tokens_without_details',
        ),
    ],
)
async def test_openai_usage_variants(usage: dict[str, Any] | None, expected: RequestUsage):
    """Not a VCR test: pins synthetic usage payload variants (omitted `usage` or missing per-modality breakdown) returned by OpenAI-compatible endpoints."""
    model = _openai_model('gpt-4o-mini-transcribe', _json_response({'text': 'Hi.', 'usage': usage}), [])

    result = await model.transcribe(AUDIO)

    assert result.usage == expected
    assert result.provider_details is None


@requires_openai
async def test_openai_gateway_reported_cost():
    """Synthesises a gateway-injected `usage.logfire_ai_gateway.cost` payload via `MockTransport`.

    Not a VCR test because `api.openai.com` does not return `logfire_ai_gateway`; only the Pydantic AI Gateway injects it.
    """
    model = _openai_model(
        'gpt-transcribe',
        _json_response(
            {
                'text': 'Hello.',
                'usage': {
                    'type': 'duration',
                    'seconds': 5,
                    'logfire_ai_gateway': {'cost': '0.0042'},
                },
            }
        ),
        [],
    )

    result = await model.transcribe(AUDIO)

    assert result.usage == RequestUsage(audio_seconds=5.0, cost=Decimal('0.0042'))


@requires_openai
@pytest.mark.parametrize(
    'url,downloaded_type,expected_file',
    [
        (
            AudioUrl('https://example.com/voice-message.mp3'),
            'AUDIO/MP3; charset=binary',
            'audio.mp3 (audio/mp3, 14 bytes)',
        ),
        (
            VideoUrl('https://example.com/clip.mp4'),
            'video/mp4',
            'audio.mp4 (video/mp4, 14 bytes)',
        ),
    ],
)
async def test_openai_downloads_media_urls(
    monkeypatch: pytest.MonkeyPatch, url: AudioUrl | VideoUrl, downloaded_type: str, expected_file: str
):
    """Not a VCR test: `_download_item` is monkeypatched and `MockTransport` captures the upload to isolate URL-to-file mapping without network I/O."""
    download_item = AsyncMock(return_value={'data': b'fake mp3 audio', 'data_type': downloaded_type})
    monkeypatch.setattr(transcription_helpers, '_download_item', download_item)
    requests: list[httpx2.Request] = []
    model = _openai_model('whisper-1', _json_response({'text': 'Hi.'}), requests)

    await model.transcribe(url)

    download_item.assert_awaited_once_with(url, data_format='bytes')
    assert _form(requests[0])['file'] == expected_file


@requires_openai
async def test_openai_shared_timestamps_timeout_and_profile_override():
    """Not a VCR test: asserts outbound `verbose_json`, `timestamp_granularities[]`, custom profile override, and unsupported-setting warnings on the wire."""
    requests: list[httpx2.Request] = []
    whisper = _openai_model(
        'whisper-1',
        _json_response(
            {
                'task': 'transcribe',
                'language': 'english',
                'duration': 2.0,
                'text': 'Hello',
                'words': [{'word': 'Hello', 'start': 0.0, 'end': 0.5}],
            }
        ),
        requests,
    )
    with pytest.warns(UnsupportedSettingWarning, match='diarize'):
        result = await whisper.transcribe(
            AUDIO,
            settings={'timestamps': 'word', 'diarize': True, 'timeout': 45.0},
        )
    assert result.language == 'en'
    assert result.provider_details is not None and result.provider_details['language'] == 'english'
    assert _form(requests[0])['response_format'] == 'verbose_json'
    assert _form(requests[0])['timestamp_granularities[]'] == 'word'
    assert requests[0].extensions['timeout'] == {'connect': 45.0, 'read': 45.0, 'write': 45.0, 'pool': 45.0}

    # `timestamps=True` selects `verbose_json` without setting `timestamp_granularities[]`
    await whisper.transcribe(AUDIO, settings={'timestamps': True})
    assert _form(requests[1])['response_format'] == 'verbose_json'
    assert 'timestamp_granularities[]' not in _form(requests[1])
    assert requests[1].extensions['timeout'] != requests[0].extensions['timeout']

    # Explicit `openai_response_format='json'` warns when `timestamps` is enabled on a timestamp-capable model,
    # and stays silent when `timestamps=False`.
    with pytest.warns(UnsupportedSettingWarning, match="openai_response_format='json'"):
        await whisper.transcribe(
            AUDIO, settings=OpenAITranscriptionSettings(timestamps=True, openai_response_format='json')
        )
    assert _form(requests[2])['response_format'] == 'json'
    await whisper.transcribe(
        AUDIO, settings=OpenAITranscriptionSettings(timestamps=False, openai_response_format='json')
    )
    await whisper.transcribe(
        AUDIO, settings=OpenAITranscriptionSettings(timestamps='word', openai_response_format='verbose_json')
    )
    assert _form(requests[4])['response_format'] == 'verbose_json'
    assert _form(requests[4])['timestamp_granularities[]'] == 'word'

    # Custom Azure deployment name can opt into multi-language hints via `profile=`.
    azure_requests: list[httpx2.Request] = []
    custom_deploy = OpenAITranscriptionModel(
        'my-azure-stt',
        provider=OpenAIProvider(
            openai_client=AsyncOpenAI(
                api_key='test',
                max_retries=0,
                http_client=httpx2.AsyncClient(
                    transport=httpx2.MockTransport(
                        lambda req: (azure_requests.append(req), httpx2.Response(200, json={'text': 'ok'}))[1]
                    )
                ),
            )
        ),
        profile={'supports_multiple_languages': True},
    )
    with pytest.warns(UnsupportedSettingWarning, match='keyterms'):
        await custom_deploy.transcribe(AUDIO, settings={'languages': ['en', 'de'], 'keyterms': ['Pydantic']})
    assert _form(azure_requests[0])['languages[]'] == ['en', 'de']

    with pytest.warns(UnsupportedSettingWarning, match='timestamps'):
        await custom_deploy.transcribe(AUDIO, settings={'timestamps': True})


@requires_openai
@pytest.mark.parametrize(
    'media_type,expected_file',
    [
        ('audio/flac', 'audio.flac (audio/flac, 10 bytes)'),
        ('audio/x-flac', 'audio.flac (audio/x-flac, 10 bytes)'),
        ('audio/mpeg', 'audio.mp3 (audio/mpeg, 10 bytes)'),
        ('video/mpeg', 'audio.mpeg (video/mpeg, 10 bytes)'),
        ('audio/mpga', 'audio.mpga (audio/mpga, 10 bytes)'),
        ('audio/mp4a-latm', 'audio.m4a (audio/mp4a-latm, 10 bytes)'),
        ('video/mp4', 'audio.mp4 (video/mp4, 10 bytes)'),
        ('audio/ogg; codecs=opus', 'audio.ogg (audio/ogg, 10 bytes)'),
        ('audio/webm; codecs=opus', 'audio.webm (audio/webm, 10 bytes)'),
    ],
)
async def test_openai_names_the_upload_after_the_media_type(media_type: str, expected_file: str):
    """The endpoint reads the audio format off the file extension, stripping MIME parameters and case.

    Uses `MockTransport` rather than a VCR cassette because synthetic 10-byte payloads across these media types cannot
    be transcribed on demand by the live API; the claim is purely the uploaded filename and normalized content type.
    """
    requests: list[httpx2.Request] = []
    model = _openai_model('whisper-1', _json_response({'text': 'Hi.'}), requests)

    await model.transcribe(BinaryContent(data=b'fake audio', media_type=media_type))

    assert _form(requests[0])['file'] == expected_file


@requires_openai
async def test_openai_rejects_unsupported_media_type_before_requesting():
    """Not a VCR test: pre-request media-type guard raises `UserError` before any HTTP request is sent."""
    requests: list[httpx2.Request] = []
    model = _openai_model('whisper-1', _json_response({'text': 'unreachable'}), requests)

    with pytest.raises(UserError) as exc_info:
        await model.transcribe(BinaryContent(data=b'fake aac audio', media_type='audio/aac'))

    assert str(exc_info.value) == snapshot(
        "OpenAI transcription supports FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV, and WebM audio, got media type 'audio/aac'"
    )
    assert requests == []


@requires_openai
@pytest.mark.parametrize(
    'status_code,body,expected_exc',
    [
        pytest.param(
            400,
            {'error': {'message': 'Audio file might be corrupted or unsupported', 'type': 'invalid_request_error'}},
            ModelRequestRejectedError,
            id='bad_request',
        ),
        pytest.param(
            401,
            {'error': {'message': 'Invalid API key', 'type': 'authentication_error'}},
            ModelAuthenticationError,
            id='unauthorized',
        ),
        pytest.param(
            429,
            {'error': {'message': 'Rate limit exceeded', 'type': 'rate_limit_error'}},
            ModelRateLimitError,
            id='rate_limit',
        ),
    ],
)
async def test_openai_http_errors_are_categorized(
    status_code: int, body: dict[str, Any], expected_exc: type[Exception]
):
    """Not a VCR test: 400/401/429 responses cannot be provoked reliably on demand (and a live 429 triggers retries), so `MockTransport` with `max_retries=0` pins error categorization."""
    model = _openai_model(
        'gpt-4o-transcribe',
        lambda request: httpx2.Response(status_code, json=body),
        [],
    )

    with pytest.raises(expected_exc) as exc_info:
        await model.transcribe(AUDIO)

    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == status_code
    assert exc_info.value.model_name == 'gpt-4o-transcribe'


@requires_openai
async def test_openai_retrying_transport_http_status_error():
    """Not a VCR test: simulates a retrying transport raising `httpx2.HTTPStatusError` directly, which cannot be provoked reliably via a live VCR recording."""

    def give_up(request: httpx2.Request) -> httpx2.Response:
        response = httpx2.Response(
            429,
            request=request,
            json={'error': {'message': 'Too many requests', 'type': 'rate_limit_error'}},
        )
        raise httpx2.HTTPStatusError('429 Too Many Requests', request=request, response=response)

    model = _openai_model('gpt-transcribe', give_up, [])

    with pytest.raises(ModelRateLimitError) as exc_info:
        await model.transcribe(AUDIO)

    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 429
    assert exc_info.value.model_name == 'gpt-transcribe'


@requires_openai
async def test_openai_connection_and_timeout_errors():
    """Not a VCR test: transport errors raise before any HTTP response exists, so there is no provider exchange to record."""

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('connection refused', request=request)

    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout('timed out', request=request)

    with pytest.raises(ModelConnectionError):
        await _openai_model('gpt-4o-transcribe', refuse, []).transcribe(AUDIO)

    with pytest.raises(ModelTimeoutError):
        await _openai_model('gpt-4o-transcribe', timeout, []).transcribe(AUDIO)


@requires_openai
async def test_openai_non_json_response():
    """Not a VCR test: a real OpenAI endpoint cannot be provoked to return a 200 `text/plain` body on demand, so `MockTransport` pins the `ModelAPIError` decode mapping."""
    model = _openai_model(
        'gpt-4o-transcribe',
        lambda request: httpx2.Response(200, text='Bad Gateway', headers={'content-type': 'text/plain'}),
        [],
    )

    with pytest.raises(ModelAPIError, match="Expected a JSON response, got: 'Bad Gateway'"):
        await model.transcribe(AUDIO)


@requires_openai
async def test_openai_respects_allow_model_requests():
    """Not a VCR test: pre-request `allow_model_requests=False` guard raises before any HTTP request is sent."""
    model = _openai_model('gpt-4o-transcribe', _json_response({'text': 'unreachable'}), [])

    with override_allow_model_requests(False):
        with pytest.raises(RuntimeError, match='Model requests are not allowed'):
            await model.transcribe(AUDIO)


@requires_openai
def test_openai_model_infers_string_provider(env: TestEnv):
    """Not a VCR test: tests constructor provider inference and base URL resolution without executing an HTTP request."""
    env.set('OPENAI_API_KEY', 'test-api-key')

    model = OpenAITranscriptionModel('whisper-1')

    assert model.model_name == 'whisper-1'
    assert model.system == 'openai'
    assert model.base_url == 'https://api.openai.com/v1/'


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@requires_openai
async def test_instrumentation_records_duration_and_cost(capfire: CaptureLogfire):
    """Not a VCR test: uses `MockTransport` to assert deterministic `CaptureLogfire` duration and genai-prices cost attributes on a synthetic payload."""
    model = _openai_model(
        'whisper-1', _json_response({'text': 'Hi.', 'usage': {'type': 'duration', 'seconds': 36}}), []
    )

    await Transcriber(model, instrument=True).transcribe(AUDIO)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert span['attributes'] == snapshot(
        {
            'gen_ai.operation.name': 'transcription',
            'gen_ai.output.type': 'text',
            'gen_ai.provider.name': 'openai',
            'gen_ai.request.model': 'whisper-1',
            'server.address': 'api.openai.com',
            'logfire.json_schema': {
                'type': 'object',
                'properties': {'timestamp_count': {'type': 'integer'}, 'transcript': {'type': 'string'}},
            },
            'logfire.span_type': 'span',
            'logfire.msg': 'transcription whisper-1',
            'gen_ai.response.model': 'whisper-1',
            'timestamp_count': 0,
            'gen_ai.usage.details.audio_seconds': 36.0,
            'operation.cost': 0.0036,
            'transcript': 'Hi.',
        }
    )
    metrics = capfire.get_collected_metrics()
    assert [metric['name'] for metric in metrics] == snapshot(['operation.cost'])


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@requires_openai
async def test_instrumentation_omits_cost_when_usage_is_unmeasured(capfire: CaptureLogfire):
    """Not a VCR test: uses `MockTransport` to return synthetic usage-omitted JSON and assert `CaptureLogfire` omits `$0` cost."""
    model = _openai_model('whisper-1', _json_response({'text': 'Hi.'}), [])

    result = await Transcriber(model, instrument=True).transcribe(AUDIO)

    assert result.usage == RequestUsage(unmeasured_requests=1)
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert 'operation.cost' not in span['attributes']
    assert capfire.metrics_reader.get_metrics_data() is None


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_falls_back_to_request_model_when_result_model_name_is_empty(capfire: CaptureLogfire):
    """Not a VCR test: subclasses `TestTranscriptionModel` to return an empty `model_name` for `CaptureLogfire` fallback assertions without HTTP I/O."""

    class EmptyModelNameModel(TestTranscriptionModel):
        async def transcribe(
            self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
        ) -> TranscriptionResult:
            return TranscriptionResult(
                'Hi.',
                model_name='',
                provider_name=self.system,
                usage=RequestUsage(output_tokens=2),
            )

    await Transcriber(EmptyModelNameModel(model_name='custom-stt'), instrument=True).transcribe(AUDIO)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    span = next(span for span in spans if 'transcription' in span['name'])
    assert span['attributes']['gen_ai.request.model'] == 'custom-stt'
    assert span['attributes']['gen_ai.response.model'] == 'custom-stt'
    metrics = capfire.get_collected_metrics()
    token_metric = next(metric for metric in metrics if metric['name'] == 'gen_ai.client.token.usage')
    assert token_metric['data']['data_points'][0]['attributes']['gen_ai.response.model'] == 'custom-stt'


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@requires_openai
async def test_instrumentation_records_token_metrics(capfire: CaptureLogfire):
    """Not a VCR test: uses `MockTransport` to return synthetic token usage for deterministic `CaptureLogfire` metric assertions."""
    model = _openai_model(
        'gpt-4o-transcribe',
        _json_response(
            {
                'text': 'Hi.',
                'usage': {'type': 'tokens', 'input_tokens': 50, 'output_tokens': 2, 'total_tokens': 52},
            }
        ),
        [],
    )

    await Transcriber(model, instrument=True).transcribe(AUDIO)

    metrics = capfire.get_collected_metrics()
    token_metric = next(metric for metric in metrics if metric['name'] == 'gen_ai.client.token.usage')
    assert {
        point['attributes']['gen_ai.token.type']: point['sum'] for point in token_metric['data']['data_points']
    } == {'input': 50, 'output': 2}


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_operational_setting_type_filtering(capfire: CaptureLogfire):
    """Not a VCR test: passes invalid runtime setting types to `TestTranscriptionModel` to verify `CaptureLogfire` span filtering without HTTP I/O."""
    transcriber = Transcriber(
        TestTranscriptionModel(text='ok'),
        instrument=InstrumentationSettings(include_content=False),
    )
    await transcriber.transcribe(
        AUDIO,
        settings=cast(
            TranscriptionSettings,
            {
                'timeout': 'soon',
                'diarize': 'please',
                'languages': ['en', {'nested': 'x'}],
                'timestamps': True,
            },
        ),
    )

    span = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)[0]
    attrs = span['attributes']
    assert attrs['pydantic_ai.request.timestamps'] is True
    assert 'pydantic_ai.request.timeout' not in attrs
    assert 'pydantic_ai.request.diarize' not in attrs
    assert 'pydantic_ai.request.languages' not in attrs
    assert 'transcription_settings' not in attrs


@requires_openai
@pytest.mark.vcr
async def test_openai_gpt_transcribe_vcr(openai_api_key: str, audio_content: BinaryContent):
    model = OpenAITranscriptionModel('gpt-transcribe', provider=OpenAIProvider(api_key=openai_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=OpenAITranscriptionSettings(
            languages=['en', 'pt'],
            openai_prompt='Marcelo',
            openai_temperature=0,
        ),
    )

    assert result.text == 'Hello, my name is Marcelo.'
    assert result.model_name == 'gpt-transcribe'
    assert result.provider_name == 'openai'
    assert result.timestamps == []
    assert result.usage == snapshot(RequestUsage(audio_seconds=5.0))
    assert result.cost().total_price == snapshot(Decimal('0.000375'))
    assert result.provider_details == snapshot({'languages': ['en']})


@requires_openai
@pytest.mark.vcr
async def test_openai_whisper_verbose_json_vcr(openai_api_key: str, audio_content: BinaryContent):
    model = OpenAITranscriptionModel('whisper-1', provider=OpenAIProvider(api_key=openai_api_key))

    result = await Transcriber(model).transcribe(
        audio_content,
        settings=OpenAITranscriptionSettings(
            languages=['en'],
            openai_response_format='verbose_json',
        ),
    )

    assert result.text == 'Hello, my name is Marcelo.'
    assert result.timestamps == snapshot(
        [SpeechTimestamp(text=' Hello, my name is Marcelo.', start_ms=0, duration_ms=4000, granularity='segment')]
    )
    assert result.usage == snapshot(RequestUsage(audio_seconds=5.0))
    assert result.cost().total_price == snapshot(Decimal('0.0005'))
    assert result.language == 'en'
    assert result.provider_details == snapshot({'language': 'english', 'duration': 4.480000019073486})


@requires_openai
@pytest.mark.vcr
async def test_openai_gpt_4o_mini_transcribe_vcr(openai_api_key: str, audio_content: BinaryContent):
    model = OpenAITranscriptionModel('gpt-4o-mini-transcribe', provider=OpenAIProvider(api_key=openai_api_key))

    result = await Transcriber(model).transcribe(audio_content, settings={'languages': ['en']})

    assert result.text == 'Hello, my name is Marcelo.'
    assert result.usage == snapshot(RequestUsage(input_tokens=44, output_tokens=9, input_audio_tokens=44))
    assert result.cost().total_price == snapshot(Decimal('0.000177'))


@pytest.mark.parametrize(
    ('raw', 'expected'),
    [
        ('english', 'en'),
        ('English', 'en'),
        ('MYANMAR', 'my'),
        ('greek', 'el'),
        ('nynorsk', 'nn'),
        ('cantonese', 'yue'),
        ('hawaiian', 'haw'),
        ('eng', 'en'),
        ('fra', 'fr'),
        ('fre', 'fr'),
        ('EN', 'en'),
        ('yue', 'yue'),
        ('ast', 'ast'),
        ('fil', 'fil'),
        ('en-US', 'en-US'),
        ('zh-Hans', 'zh-Hans'),
        ('klingon', 'klingon'),
        ('auto', None),
        ('AUTO', None),
        ('', None),
        ('   ', None),
        (None, None),
    ],
)
def test_normalize_language(raw: str | None, expected: str | None):
    """Not a VCR test: exercises pure language-tag normalization rules without I/O."""
    assert transcription_languages.normalize_language(raw) == expected


@requires_openai
async def test_openai_language_normalization_and_raw_provider_details():
    """Not a VCR test: verifies OpenAI `json` responses normalize `result.language` while preserving raw `provider_details`."""
    model = _openai_model(
        'gpt-transcribe',
        _json_response({'text': 'Hello.', 'languages': [{'code': 'eng'}, {'code': 'en-US'}]}),
        [],
    )
    res = await model.transcribe(AUDIO)
    assert res.language == 'en'
    assert res.provider_details == {'languages': ['eng', 'en-US']}

    region_model = _openai_model(
        'gpt-transcribe',
        _json_response({'text': 'Hello.', 'languages': [{'code': 'en-US'}]}),
        [],
    )
    region_res = await region_model.transcribe(AUDIO)
    assert region_res.language == 'en-US'
    assert region_res.provider_details == {'languages': ['en-US']}
