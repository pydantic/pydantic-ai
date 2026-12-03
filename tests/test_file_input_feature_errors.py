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
    _FeatureUnsupportedNotImplementedError,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai or cohere not installed')


def _answer_after(seen: list[ModelMessage]):
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('saw the video')])

    return answer


def _assert_skipped_openai_for_video(result: AgentRunResult[str], seen: list[ModelMessage]):
    assert result.output == 'saw the video'
    # The backup got the `VideoUrl` the first model couldn't take.
    assert any(
        isinstance(part, UserPromptPart) and VideoUrl(url=VIDEO_URL) in part.content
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


def test_subclass_keeps_the_builtin_it_replaces():
    """No public API returns the class object itself, so this checks its bases directly."""
    error = _FeatureUnsupportedNotImplementedError('m', 'video_input', 'VideoUrl is not supported')
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert isinstance(error, NotImplementedError)
    assert isinstance(error, RuntimeError)
    assert isinstance(error, UserError)


def test_plain_feature_error_is_a_runtime_error():
    """`UserError` is a `RuntimeError`, so the `RuntimeError` sites need no subclass of their own."""
    assert isinstance(ModelFeatureUnsupportedError('m', 'image_input', 'no'), RuntimeError)


def test_subclass_pickles():
    """Durable execution engines pickle model errors, and the round trip needs the concrete type."""
    error = _FeatureUnsupportedNotImplementedError('m', 'audio_input', 'AudioUrl is not supported')
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is _FeatureUnsupportedNotImplementedError
    assert (restored.model_name, restored.feature, restored.message) == (
        'm',
        'audio_input',
        'AudioUrl is not supported',
    )


async def test_unsupported_file_raises_feature_error(allow_model_requests: None):
    with pytest.raises(NotImplementedError, match='VideoUrl is not supported in OpenAI Chat Completions') as exc_info:
        await Agent(_chat_model()).run(['Describe', VideoUrl(url=VIDEO_URL)])
    error = exc_info.value
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert (error.model_name, error.feature) == ('gpt-4o', 'video_input')


async def test_fallback_model_moves_past_an_unsupported_file(allow_model_requests: None):
    seen: list[ModelMessage] = []
    model = FallbackModel(_chat_model(), FunctionModel(_answer_after(seen), model_name='backup'))
    result = await Agent(model).run(['Describe', VideoUrl(url=VIDEO_URL)])
    _assert_skipped_openai_for_video(result, seen)


async def test_model_fallback_moves_past_an_unsupported_file(allow_model_requests: None):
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
