"""A file a model can't take raises a `ModelFeatureUnsupportedError` that `except NotImplementedError` still catches."""

from __future__ import annotations as _annotations

import pickle

import pytest

from pydantic_ai import (
    Agent,
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    ModelResponse,
    TextPart,
    UploadedFile,
    VideoUrl,
)
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError, _FeatureUnsupportedNotImplementedError  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.models._unsupported_input import file_input_feature  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.anyio


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('saw the video')])


def _chat_model() -> OpenAIChatModel:
    # The mapping rejects a `VideoUrl` before any request is made, so this client is never used.
    return OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test', base_url='http://localhost/v1'))


def test_subclass_keeps_the_builtin_it_replaces():
    error = _FeatureUnsupportedNotImplementedError('m', 'video_input', 'VideoUrl is not supported')
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert isinstance(error, NotImplementedError)
    assert isinstance(error, RuntimeError)
    assert isinstance(error, UserError)


def test_plain_feature_error_is_a_runtime_error():
    """`UserError` is a `RuntimeError`, so the `RuntimeError` sites need no subclass of their own."""
    assert isinstance(ModelFeatureUnsupportedError('m', 'image_input', 'no'), RuntimeError)


def test_subclass_pickles():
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
        await Agent(_chat_model()).run(['Describe', VideoUrl(url='http://localhost/video.mp4')])
    error = exc_info.value
    assert isinstance(error, ModelFeatureUnsupportedError)
    assert (error.model_name, error.feature) == ('gpt-4o', 'video_input')


async def test_fallback_model_moves_past_an_unsupported_file(allow_model_requests: None):
    model = FallbackModel(_chat_model(), FunctionModel(_answer, model_name='backup'))
    result = await Agent(model).run(['Describe', VideoUrl(url='http://localhost/video.mp4')])
    assert result.output == 'saw the video'


async def test_model_fallback_moves_past_an_unsupported_file(allow_model_requests: None):
    agent = Agent(_chat_model(), capabilities=[ModelFallback(FunctionModel(_answer, model_name='backup'))])
    result = await agent.run(['Describe', VideoUrl(url='http://localhost/video.mp4')])
    assert result.output == 'saw the video'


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
def test_file_input_feature(item: object, feature: str):
    assert file_input_feature(item) == feature
