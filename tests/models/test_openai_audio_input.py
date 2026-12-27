"""Audio sent to OpenAI Responses as `input_audio`, which only `gpt-6.3-astra` reads."""

from __future__ import annotations as _annotations

from unittest.mock import AsyncMock, patch

import pytest

from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserError,
    UserPromptPart,
)
from pydantic_ai._file_input import unsupported_file_input
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.profiles import ModelProfile

from .._inline_snapshot import snapshot
from ..conftest import try_import
from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]


async def test_openai_responses_audio_input_maps_to_input_audio(allow_model_requests: None):
    """Not a VCR test: cassette matching ignores the `input` body, so only the sent kwargs pin the `input_audio` parts."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))
    wav = BinaryContent(b'RIFF', media_type='audio/wav')
    uploaded = UploadedFile(file_id='file-abc', provider_name='openai', media_type='audio/mpeg')
    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as download:
        download.return_value = {'data': 'SUQz', 'data_type': 'audio/mpeg'}
        await model.request(
            [
                ModelRequest(parts=[UserPromptPart(['Listen', wav, AudioUrl('https://example.com/a.mp3'), uploaded])]),
                ModelResponse(parts=[ToolCallPart('record', {}, tool_call_id='call_1')]),
                ModelRequest(parts=[ToolReturnPart('record', wav, tool_call_id='call_1')]),
            ],
            None,
            ModelRequestParameters(),
        )

    request_input = get_mock_responses_kwargs(mock_client)[0]['input']
    assert request_input[0]['content'] == snapshot(
        [
            {'text': 'Listen', 'type': 'input_text'},
            {'type': 'input_audio', 'audio_url': 'data:audio/wav;base64,UklGRg=='},
            {'type': 'input_audio', 'audio_url': 'data:audio/mpeg;base64,SUQz'},
            {'type': 'input_audio', 'file_id': 'file-abc'},
        ]
    )
    assert request_input[-1]['output'] == snapshot(
        [
            {'type': 'input_audio', 'audio_url': 'data:audio/wav;base64,UklGRg=='},
        ]
    )


async def test_openai_responses_audio_input_refused_before_download(allow_model_requests: None):
    """Not a VCR test: a pre-request guard, raised before anything is sent."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))

    with (
        patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as download,
        pytest.raises(UserError, match=r"OpenAI Responses model 'gpt-6\.3-astra' cannot read audio/flac files\."),
    ):
        await model.request(
            [ModelRequest(parts=[UserPromptPart(['Listen', AudioUrl('https://example.com/a.flac')])])],
            None,
            ModelRequestParameters(),
        )
    download.assert_not_called()
    assert get_mock_responses_kwargs(mock_client) == []


async def test_openai_responses_audio_url_checked_after_download(allow_model_requests: None):
    """Not a VCR test: a pre-request guard on the downloaded content type, raised before the model request."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))

    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as download:
        download.return_value = {'data': 'ZkxhQw==', 'data_type': 'audio/flac'}
        with pytest.raises(UserError, match=r'cannot read audio/flac audio, downloaded from an `AudioUrl`\.'):
            await model.request(
                [ModelRequest(parts=[UserPromptPart(['Listen', AudioUrl('https://example.com/a.mp3')])])],
                None,
                ModelRequestParameters(),
            )


@pytest.mark.parametrize(
    ('downloaded_type', 'sent_type'),
    [('audio/x-m4a', 'audio/mp4'), ('application/ogg', 'audio/ogg'), ('audio/mp3', 'audio/mpeg')],
)
async def test_openai_responses_audio_url_downloaded_alias(
    allow_model_requests: None, downloaded_type: str, sent_type: str
):
    """Not a VCR test: cassette matching ignores the `input` body, so only the sent kwargs pin the data URL."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))
    with patch('pydantic_ai.models.openai._responses_model._download_item', new_callable=AsyncMock) as download:
        download.return_value = {'data': 'AAAA', 'data_type': downloaded_type}
        await model.request(
            [ModelRequest(parts=[UserPromptPart(['Listen', AudioUrl('https://example.com/a.m4a')])])],
            None,
            ModelRequestParameters(),
        )

    assert get_mock_responses_kwargs(mock_client)[0]['input'][0]['content'][1] == {
        'type': 'input_audio',
        'audio_url': f'data:{sent_type};base64,AAAA',
    }


@pytest.mark.parametrize(('media_type', 'sent_type'), [('audio/x-wav', 'audio/wav'), ('audio/x-m4a', 'audio/mp4')])
async def test_openai_responses_binary_audio_alias(allow_model_requests: None, media_type: str, sent_type: str):
    """Not a VCR test: cassette matching ignores the `input` body, so only the sent kwargs pin the data URL."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))
    await model.request(
        [ModelRequest(parts=[UserPromptPart(['Listen', BinaryContent(b'RIFF', media_type=media_type)])])],
        None,
        ModelRequestParameters(),
    )

    assert get_mock_responses_kwargs(mock_client)[0]['input'][0]['content'][1] == {
        'type': 'input_audio',
        'audio_url': f'data:{sent_type};base64,UklGRg==',
    }


@pytest.mark.parametrize(
    ('model_name', 'media_type', 'error'),
    [
        ('gpt-4o', 'audio/mpeg', r"model 'gpt-4o' cannot read audio files"),
        ('gpt-6.3-astra', 'audio/flac', r"model 'gpt-6\.3-astra' cannot read audio/flac files"),
    ],
)
async def test_openai_responses_uploaded_audio_refused(
    allow_model_requests: None, model_name: str, media_type: str, error: str
):
    """Not a VCR test: a pre-request guard, raised before anything is sent."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel(model_name, provider=OpenAIProvider(openai_client=mock_client))
    uploaded = UploadedFile(file_id='file-abc', provider_name='openai', media_type=media_type)

    with pytest.raises(UserError, match=error):
        await model.request(
            [
                ModelRequest(parts=[UserPromptPart('Record it')]),
                ModelResponse(parts=[ToolCallPart('record', {}, tool_call_id='call_1')]),
                ModelRequest(parts=[ToolReturnPart('record', uploaded, tool_call_id='call_1')]),
            ],
            None,
            ModelRequestParameters(),
        )


async def test_openai_responses_audio_tool_return_noted_without_audio_input(allow_model_requests: None):
    """Not a VCR test: cassette matching ignores the `input` body, so only the sent kwargs pin the note."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.2-astra', provider=OpenAIProvider(openai_client=mock_client))

    params = ModelRequestParameters()
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Record it')]),
        ModelResponse(parts=[ToolCallPart('record', {}, tool_call_id='call_1')]),
        ModelRequest(
            parts=[ToolReturnPart('record', BinaryContent(b'RIFF', media_type='audio/wav'), tool_call_id='call_1')]
        ),
    ]
    await model.request(model.prepare_messages(messages, params), None, params)

    assert get_mock_responses_kwargs(mock_client)[0]['input'][-1]['output'] == snapshot(
        'File 6ca0a1 (audio/wav, 4 bytes) was not sent: this model cannot read audio files.'
    )


@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [('gpt-6.3-astra', True), ('gpt-6.2-astra', False), ('gpt-5.6', False), ('gpt-audio', False)],
)
def test_openai_responses_audio_input_profile(model_name: str, expected: bool):
    """Not a VCR test: profile resolution makes no request."""

    provider = OpenAIProvider(api_key='test')
    profile = OpenAIResponsesModel(model_name, provider=provider).profile
    assert profile.get('supports_audio_file_input') is expected
    assert OpenAIChatModel(model_name, provider=provider).profile.get('supports_audio_file_input') is (
        model_name == 'gpt-audio'
    )


@pytest.mark.parametrize(('model_name', 'opt_in'), [('gpt-5.6', True), ('gpt-6.3-astra', False)])
def test_openai_responses_audio_input_user_profile(model_name: str, opt_in: bool):
    """Not a VCR test: profile resolution makes no request."""

    model = OpenAIResponsesModel(
        model_name, provider=OpenAIProvider(api_key='test'), profile=ModelProfile(supports_audio_file_input=opt_in)
    )
    assert model.profile.get('supports_audio_file_input') is opt_in


async def test_openai_responses_audio_input_user_opt_out(allow_model_requests: None):
    """Not a VCR test: a pre-request guard, raised before anything is sent."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel(
        'gpt-6.3-astra',
        provider=OpenAIProvider(openai_client=mock_client),
        profile=ModelProfile(supports_audio_file_input=False),
    )
    with pytest.raises(UserError, match=r"model 'gpt-6\.3-astra' cannot read audio files"):
        await model.request(
            [ModelRequest(parts=[UserPromptPart(['Listen', BinaryContent(b'RIFF', media_type='audio/wav')])])],
            None,
            ModelRequestParameters(),
        )


@pytest.mark.parametrize('media_type', ['audio/x-m4a', 'audio/mp4'])
def test_audio_alias_listed_in_profile_is_supported(media_type: str):
    """Not a VCR test: a profile check makes no request."""

    profile = ModelProfile(supported_audio_media_types=frozenset({media_type}))
    assert unsupported_file_input(BinaryContent(b'', media_type='audio/x-m4a'), profile) is None


@pytest.mark.parametrize(
    ('item', 'listed'),
    [
        (BinaryContent(b'', media_type='audio/x-aiff'), 'audio/aiff'),
        (AudioUrl('https://example.com/a.aif'), 'audio/aiff'),
        (BinaryContent(b'', media_type='video/matroska'), 'video/x-matroska'),
    ],
)
def test_aiff_and_matroska_alias_listed_in_profile_is_supported(item: AudioUrl | BinaryContent, listed: str):
    """Not a VCR test: a profile check makes no request."""

    profile = ModelProfile(
        supported_audio_media_types=frozenset({listed}), supported_video_media_types=frozenset({listed})
    )
    assert unsupported_file_input(item, profile) is None


async def test_openai_responses_uploaded_audio_alias(allow_model_requests: None):
    """Not a VCR test: cassette matching ignores the `input` body, so only the sent kwargs pin the part."""

    mock_client = MockOpenAIResponses.create_mock(response_message([]))
    model = OpenAIResponsesModel('gpt-6.3-astra', provider=OpenAIProvider(openai_client=mock_client))
    uploaded = UploadedFile(file_id='file-abc', provider_name='openai', media_type='audio/x-m4a')
    await model.request([ModelRequest(parts=[UserPromptPart(['Listen', uploaded])])], None, ModelRequestParameters())

    assert get_mock_responses_kwargs(mock_client)[0]['input'][0]['content'][1] == {
        'type': 'input_audio',
        'file_id': 'file-abc',
    }
