"""A file a model can't take raises a `ModelFeatureUnsupportedError` that `except NotImplementedError` still catches."""

from __future__ import annotations as _annotations

import pickle

import pytest

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import (
    ModelFeatureUnsupportedError,
    UserError,
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai, cohere, mistral or anthropic not installed')


def _answer_after(seen: list[ModelMessage]):
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the video')])

    return answer


def _assert_skipped_openai_for_video(result: AgentRunResult[str], seen: list[ModelMessage]):
    assert result.output == 'saw the video'
    # The backup got the `VideoUrl` the first model couldn't take.
    assert any(
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and VideoUrl(url=VIDEO_URL) in part.content
        for message in seen
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    [attempt] = response.failed_attempts
    assert attempt.model_name == 'gpt-4o'
    assert attempt.error is not None
    assert 'VideoUrl is not supported in OpenAI Chat Completions' in attempt.error


VIDEO_URL = 'http://localhost/video.mp4'


def _chat_model() -> OpenAIChatModel:
    # The mapping rejects a `VideoUrl` before any request is made, so this client is never used.
    return OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test', base_url='http://localhost/v1'))


async def test_unsupported_file_raises_feature_error(allow_model_requests: None):
    """Not a VCR test: the adapter rejects the `VideoUrl` while mapping, before any request is sent, so there is nothing to record."""
    with pytest.raises(NotImplementedError, match='VideoUrl is not supported in OpenAI Chat Completions') as exc_info:
        await Agent(_chat_model()).run(['Describe', VideoUrl(url=VIDEO_URL)])
    error = exc_info.value
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert isinstance(error, UserError)
    assert (error.model_name, error.feature) == ('gpt-4o', 'video_input')

    # Durable execution engines pickle model errors, so the round trip keeps the class and its fields.
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is type(error)
    assert isinstance(restored, NotImplementedError)
    assert (restored.model_name, restored.feature, restored.message) == (
        error.model_name,
        error.feature,
        error.message,
    )


async def test_fallback_model_moves_past_an_unsupported_file(allow_model_requests: None):
    """Not a VCR test: the first model rejects the `VideoUrl` while mapping, before any request is sent, and the backup is a `FunctionModel`."""
    seen: list[ModelMessage] = []
    model = FallbackModel(_chat_model(), FunctionModel(_answer_after(seen), model_name='backup'))
    result = await Agent(model).run(['Describe', VideoUrl(url=VIDEO_URL)])
    _assert_skipped_openai_for_video(result, seen)


async def test_model_fallback_moves_past_an_unsupported_file(allow_model_requests: None):
    """Not a VCR test: the primary model rejects the `VideoUrl` while mapping, before any request is sent, and the backup is a `FunctionModel`."""
    seen: list[ModelMessage] = []
    agent = Agent(_chat_model(), capabilities=[ModelFallback(FunctionModel(_answer_after(seen), model_name='backup'))])
    result = await agent.run(['Describe', VideoUrl(url=VIDEO_URL)])
    _assert_skipped_openai_for_video(result, seen)


@pytest.mark.parametrize(
    'item, feature',
    [
        (ImageUrl(url='http://localhost/a.png'), 'image_input'),
        (AudioUrl(url='http://localhost/a.mp3'), 'audio_input'),
        (VideoUrl(url='http://localhost/a.mp4'), 'video_input'),
        (DocumentUrl(url='http://localhost/a.pdf'), 'document_input'),
        (BinaryContent(b'x', media_type='image/png'), 'image_input'),
        (BinaryContent(b'x', media_type='audio/wav'), 'audio_input'),
        (BinaryContent(b'x', media_type='video/mp4'), 'video_input'),
        (BinaryContent(b'x', media_type='application/pdf'), 'document_input'),
        (UploadedFile(file_id='file-1', provider_name='openai'), 'file_url_input'),
    ],
)
async def test_file_input_feature(
    item: ImageUrl | AudioUrl | VideoUrl | DocumentUrl | BinaryContent | UploadedFile,
    feature: str,
    allow_model_requests: None,
):
    """Cohere takes no files, so each kind of file input reaches its `.feature` through `agent.run`."""
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key='test'))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', item])
    assert exc_info.value.feature == feature


DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'


@pytest.mark.parametrize(
    'item, feature',
    [
        (AudioUrl(url='http://localhost/a.mp3'), 'audio_input'),
        (VideoUrl(url='http://localhost/a.mp4'), 'video_input'),
        (BinaryContent(b'x', media_type='audio/wav'), 'audio_input'),
        (BinaryContent(b'x', media_type=DOCX), 'document_input'),
        (DocumentUrl(url='http://localhost/a.docx', media_type=DOCX), 'document_input'),
    ],
)
async def test_anthropic_file_input_feature(
    item: AudioUrl | VideoUrl | DocumentUrl | BinaryContent,
    feature: str,
    allow_model_requests: None,
):
    """Each kind of file input Anthropic can't take reaches its `.feature` through `agent.run`, before any request."""
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test'))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', item])
    assert exc_info.value.feature == feature


async def test_mistral_document_url_file_input_feature(allow_model_requests: None):
    """Mistral takes only text-like and PDF documents, so a `.docx` reaches `.feature` through `agent.run`, before any request."""
    model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test'))
    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await Agent(model).run(['Describe', DocumentUrl(url='https://example.com/report.docx')])
    assert exc_info.value.feature == 'document_input'
