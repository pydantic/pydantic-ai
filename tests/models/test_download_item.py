import base64
import re
from collections.abc import Awaitable, Callable, Sequence
from unittest.mock import Mock, patch

import anyio
import httpx2
import pytest
from inline_snapshot import snapshot
from pytest_mock import MockerFixture

import pydantic_ai.models
from pydantic_ai import Agent, AudioUrl, DocumentUrl, ImageUrl, ModelResponse, TextPart, VideoUrl
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.images.base import ImageGenerationInput, ImageGenerationModel
from pydantic_ai.images.result import ImageGenerationResult
from pydantic_ai.images.settings import ImageGenerationSettings
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, UserPromptPart
from pydantic_ai.models import (
    ModelRequestContext,
    ModelRequestParameters,
    UserError,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _open_request_download_budget,  # pyright: ignore[reportPrivateUsage]
    download_item,
)
from pydantic_ai.models.batch import BatchRequest
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..conftest import IsInstance, IsStr, try_import
from .conftest import mock_downloads, serve_images

with try_import() as openai_imports_successful:
    from openai.types.chat.chat_completion_message import ChatCompletionMessage
    from openai.types.chat.chat_completion_message_function_tool_call import ChatCompletionMessageFunctionToolCall
    from openai.types.chat.chat_completion_message_tool_call import Function

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .mock_openai import MockOpenAI, completion_message
    from .test_openai import text_chunk

with try_import() as anthropic_imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from .mock_anthropic import (
        MockAnthropic,
        completion_message as anthropic_completion,
        get_mock_chat_completion_kwargs,
    )

with try_import() as openai_mock_imports_successful:
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.models.openai import OpenAIResponsesModel

    from .mock_openai import (
        MockOpenAI,
        MockOpenAIResponses,
        completion_message,
        get_mock_chat_completion_kwargs as get_openai_kwargs,
        get_mock_responses_kwargs,
        response_message,
    )

with try_import() as bedrock_imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

with try_import() as adapters_available:
    import httpx
    from groq import AsyncGroq
    from openai import AsyncOpenAI

    from pydantic_ai.images import cloudflare as cloudflare_images
    from pydantic_ai.images.google import GoogleImageGenerationModel
    from pydantic_ai.images.xai import XaiImageGenerationModel
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.xai import XaiProvider
    from pydantic_ai.realtime._utils import _seed_image_url  # pyright: ignore[reportPrivateUsage]


with try_import() as realtime_available:
    from pydantic_ai.realtime import _openai_protocol, google as google_realtime


@pytest.mark.parametrize(
    ('url', 'protocol'),
    (
        pytest.param(AudioUrl(url='gs://pydantic-ai-dev/openai-alloy.wav', force_download=True), 'gs', id='gs-audio'),
        pytest.param(
            DocumentUrl(url='gs://pydantic-ai-dev/Gemini_1_5_Pro_Technical_Report_Arxiv_1805.pdf', force_download=True),
            'gs',
            id='gs-document',
        ),
        pytest.param(
            ImageUrl(url='gs://pydantic-ai-dev/wikipedia_screenshot.png', force_download=True), 'gs', id='gs-image'
        ),
        pytest.param(
            VideoUrl(url='gs://pydantic-ai-dev/grepit-tiny-video.mp4', force_download=True), 'gs', id='gs-video'
        ),
        pytest.param(AudioUrl(url='s3://my-bucket/audio.wav', force_download=True), 's3', id='s3-audio'),
        pytest.param(DocumentUrl(url='s3://my-bucket/document.pdf', force_download=True), 's3', id='s3-document'),
        pytest.param(ImageUrl(url='s3://my-bucket/image.png', force_download=True), 's3', id='s3-image'),
        pytest.param(VideoUrl(url='s3://my-bucket/video.mp4', force_download=True), 's3', id='s3-video'),
        pytest.param(DocumentUrl(url='file:///etc/passwd', force_download=True), 'file', id='file-document'),
        pytest.param(ImageUrl(url='ftp://ftp.example.com/image.png', force_download=True), 'ftp', id='ftp-image'),
    ),
)
async def test_download_item_raises_user_error_with_unsupported_protocol(
    url: AudioUrl | DocumentUrl | ImageUrl | VideoUrl,
    protocol: str,
) -> None:
    with pytest.raises(ValueError, match=f'URL protocol "{protocol}" is not allowed'):
        _ = await download_item(url, data_format='bytes')


async def test_download_item_raises_user_error_with_youtube_url() -> None:
    with pytest.raises(UserError, match=re.escape('Downloading YouTube videos is not supported.')):
        _ = await download_item(VideoUrl(url='https://youtu.be/lCdaVNyHtjU'), data_format='bytes')


@pytest.mark.parametrize(
    'url',
    (
        ImageUrl(url='https://93.184.215.14/image.png', media_type='image/png'),
        DocumentUrl(url='https://93.184.215.14/doc.pdf', media_type='application/pdf'),
        VideoUrl(url='https://93.184.215.14/video.mp4', media_type='video/mp4'),
        AudioUrl(url='https://93.184.215.14/audio.mp3', media_type='audio/mpeg'),
    ),
)
async def test_download_item_rejects_oversized_body(
    url: AudioUrl | DocumentUrl | ImageUrl | VideoUrl,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File URL downloads reject response bodies larger than the 50 MiB default limit."""

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=b'x' * 1024,
            headers={'content-type': url.media_type},
            request=request,
        )

    mock_downloads(monkeypatch, handle_request)

    with (
        patch('pydantic_ai.models._MAX_FILE_URL_DOWNLOAD_BYTES', 512),
        pytest.raises(ValueError, match='maximum size of 512 bytes'),
    ):
        await download_item(url, data_format='bytes')


def _serve_text_files(monkeypatch: pytest.MonkeyPatch, size: int) -> list[str]:
    """Serve a `size`-byte text file at every URL, and return the URLs downloaded, in order."""
    downloaded: list[str] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        downloaded.append(str(request.url))
        return httpx2.Response(200, content=b'x' * size, headers={'content-type': 'text/plain'}, request=request)

    mock_downloads(monkeypatch, handle_request)
    return downloaded


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('stream', [False, True])
async def test_file_url_downloads_share_one_total_per_model_request(
    stream: bool, allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model request refuses the file URL that takes its downloads past the per-request total.

    `OpenAIChatModel` downloads every document URL, so each file here is fetched while the request is built.
    """
    downloaded = _serve_text_files(monkeypatch, 1024)
    client = (
        MockOpenAI.create_mock_stream([text_chunk('Done.')])
        if stream
        else MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='Done.', role='assistant')))
    )
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=client)))
    prompt = ['Summarize these.', *(DocumentUrl(url=f'https://93.184.215.14/doc{i}.txt') for i in range(3))]

    with (
        patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 2560),
        pytest.raises(
            ValueError,
            match=r'^File URL downloads for one model request exceed the total of 2560 bytes; pass large files as `BinaryContent` instead\.$',
        ),
    ):
        if stream:
            async with agent.run_stream(prompt):
                pass
        else:
            await agent.run(prompt)

    assert downloaded == snapshot(
        ['https://93.184.215.14/doc0.txt', 'https://93.184.215.14/doc1.txt', 'https://93.184.215.14/doc2.txt']
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_file_url_over_the_per_file_limit_in_a_model_request(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a model request, a file over the per-file limit raises the per-file error, not the total's."""
    _serve_text_files(monkeypatch, 1024)
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='Done.', role='assistant')))
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=client)))

    with (
        patch('pydantic_ai.models._MAX_FILE_URL_DOWNLOAD_BYTES', 512),
        pytest.raises(ValueError, match=r'^Download exceeds the maximum size of 512 bytes\.$'),
    ):
        await agent.run(['Summarize this.', DocumentUrl(url='https://93.184.215.14/doc.txt')])


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_each_model_request_has_its_own_download_total(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second request of a run downloads its history's file URLs again, within a total of its own."""
    downloaded = _serve_text_files(monkeypatch, 1024)
    client = MockOpenAI.create_mock(
        [
            completion_message(
                ChatCompletionMessage(
                    content=None,
                    role='assistant',
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id='1', function=Function(arguments='{}', name='get_date'), type='function'
                        )
                    ],
                )
            ),
            completion_message(ChatCompletionMessage(content='Done.', role='assistant')),
        ]
    )
    agent = Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=client)))

    @agent.tool_plain
    def get_date() -> str:
        return '2026-11-09'

    prompt = ['Summarize these.', *(DocumentUrl(url=f'https://93.184.215.14/doc{i}.txt') for i in range(2))]
    with patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 2048):
        result = await agent.run(prompt)

    assert result.output == 'Done.'
    assert len(downloaded) == 4


async def test_each_model_a_fallback_model_tries_has_its_own_download_total(monkeypatch: pytest.MonkeyPatch):
    """A `FallbackModel` gives each model it tries a total of its own.

    Each model downloads two 1 KiB images, which fit in a total of 2560 bytes only once.

    Not a VCR test: the files are served locally, and each model downloads them as such a model would.
    """
    images = serve_images(monkeypatch)[:2]
    monkeypatch.setattr('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 2560)

    async def download_all(messages: list[ModelMessage]) -> None:
        part = messages[-1].parts[-1]
        assert isinstance(part, UserPromptPart)
        for item in part.content:
            assert isinstance(item, ImageUrl)
            await download_item(item, data_format='bytes')

    async def download_then_fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await download_all(messages)
        raise ModelAPIError('primary', 'Unavailable.')

    async def download_and_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await download_all(messages)
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FallbackModel(FunctionModel(download_then_fail), FunctionModel(download_and_answer)))

    result = await agent.run(images)

    assert result.output == 'ok'


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
@pytest.mark.parametrize('method', ['count_tokens', 'batch_encode', 'compact_messages'])
async def test_counting_batching_or_compacting_shares_one_download_total(
    method: str, allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`count_tokens`, `batch_encode` and `compact_messages` each build a request, whose downloads share one total too.

    `AnthropicModel` downloads `text/plain` document URLs; the request fails while it is built, before any API call.
    """
    downloaded = _serve_text_files(monkeypatch, 1024)
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='mock-api-key'))
    urls = [DocumentUrl(url=f'https://93.184.215.14/doc{i}.txt', media_type='text/plain') for i in range(3)]
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content=['Summarize these.', *urls])])]

    with (
        patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 2560),
        pytest.raises(
            ValueError,
            match=r'^File URL downloads for one model request exceed the total of 2560 bytes; pass large files as `BinaryContent` instead\.$',
        ),
    ):
        if method == 'count_tokens':
            await model.count_tokens(messages, None, ModelRequestParameters())
        elif method == 'batch_encode':
            await model.batch_encode(BatchRequest(custom_id='item', messages=messages))
        else:
            await model.compact_messages(
                ModelRequestContext(
                    model=model,
                    messages=messages,
                    model_settings=None,
                    model_request_parameters=ModelRequestParameters(),
                )
            )

    assert len(downloaded) == 3


async def test_download_item_outside_a_model_request_has_no_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `download_item` call made outside a model request is limited per file only."""
    _serve_text_files(monkeypatch, 1024)

    with patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 1024):
        for i in range(3):
            downloaded = await download_item(DocumentUrl(url=f'https://93.184.215.14/doc{i}.txt'), data_format='bytes')
            assert len(downloaded['data']) == 1024


async def test_internal_download_requires_a_download_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The library's own download path refuses to run outside a per-request budget, and runs inside one.

    Not a VCR test: the guard is internal and no model request is sent.
    """
    _serve_text_files(monkeypatch, 16)
    item = DocumentUrl(url='https://93.184.215.14/doc0.txt')

    with pytest.raises(RuntimeError, match=r'open one with `_open_request_download_budget\(\)`'):
        await _download_item(item, data_format='bytes')

    with _open_request_download_budget():
        assert len((await _download_item(item, data_format='bytes'))['data']) == 16


async def test_image_generation_downloads_share_one_total_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `ImageGenerationModel.generate` call has a download total of its own, with no per-model code.

    Not a VCR test: the files are served locally at sizes set against the total, and the test model sends no request.
    """
    images = serve_images(monkeypatch)

    class DownloadingImageModel(ImageGenerationModel):
        @property
        def model_name(self) -> str:
            return 'downloading'  # pragma: no cover

        @property
        def system(self) -> str:
            return 'test'  # pragma: no cover

        async def generate(
            self,
            prompt: str,
            *,
            images: Sequence[ImageGenerationInput] | None = None,
            settings: ImageGenerationSettings | None = None,
        ) -> ImageGenerationResult:
            for image in images or ():
                assert isinstance(image, ImageUrl)
                await _download_item(image, data_format='bytes')
            return ImageGenerationResult(images=[], prompt=prompt, model_name='downloading', provider_name='test')

    class InheritingImageModel(DownloadingImageModel):
        """A subclass that inherits `generate` keeps its parent's budget, without wrapping it twice."""

    with patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 2560):
        for model in (DownloadingImageModel(), InheritingImageModel()):
            with pytest.raises(ValueError, match='exceed the total of 2560 bytes'):
                await model.generate('draw', images=images)
            # Two files fit only in a total of this call's own, not in what the failed call left.
            await model.generate('draw', images=images[:2])
    assert InheritingImageModel.generate is DownloadingImageModel.generate


async def test_concurrent_downloads_in_a_model_request_share_one_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """Downloads running at the same time in one request can't each claim what is left of the total.

    No model downloads concurrently, so this opens the request's budget directly instead of through a model. The
    server holds each response until both requests have arrived, so the two downloads are in flight together.
    """
    both_arrived = anyio.Event()
    arrived: list[str] = []

    async def handle_request(request: httpx2.Request) -> httpx2.Response:
        arrived.append(str(request.url))
        if len(arrived) == 2:
            both_arrived.set()
        await both_arrived.wait()
        return httpx2.Response(200, content=b'x' * 1024, headers={'content-type': 'text/plain'}, request=request)

    mock_downloads(monkeypatch, handle_request)
    outcomes: list[str] = []

    async def download(i: int) -> None:
        try:
            await download_item(DocumentUrl(url=f'https://93.184.215.14/doc{i}.txt'), data_format='bytes')
        except ValueError as e:
            outcomes.append(str(e))
        else:
            outcomes.append('downloaded')

    with patch('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 1536), _open_request_download_budget():
        async with anyio.create_task_group() as tg:
            tg.start_soon(download, 0)
            tg.start_soon(download, 1)

    assert sorted(outcomes) == snapshot(
        [
            'File URL downloads for one model request exceed the total of 1536 bytes; pass large files as `BinaryContent` instead.',
            'downloaded',
        ]
    )


def _round_trip(item: ImageUrl) -> ImageUrl:
    """Pass `item` through message history serialization, which stores its inferred `media_type`."""
    messages = ModelMessagesTypeAdapter.validate_json(
        ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=[UserPromptPart(content=[item])])])
    )
    request = messages[0]
    assert isinstance(request, ModelRequest)
    part = request.parts[0]
    assert isinstance(part, UserPromptPart) and not isinstance(part.content, str)
    round_tripped = part.content[0]
    assert isinstance(round_tripped, ImageUrl)
    return round_tripped


@pytest.mark.parametrize(
    ('url', 'headers', 'expected_media_type'),
    (
        pytest.param(
            ImageUrl(url='https://93.184.215.14/receipt-123', media_type='image/png'),
            {'content-type': 'binary/octet-stream'},
            'image/png',
            id='explicit-over-binary-octet-stream',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.jpg', media_type='image/png'),
            {'content-type': 'image/jpeg'},
            'image/png',
            id='explicit-over-specific-header',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.jpg', media_type='image/jpeg'),
            {'content-type': 'image/webp'},
            'image/webp',
            id='explicit-matching-url-under-specific-header',
        ),
        pytest.param(
            _round_trip(ImageUrl(url='https://93.184.215.14/image.jpg')),
            {'content-type': 'image/webp'},
            'image/webp',
            id='round-tripped-inferred-under-specific-header',
        ),
        pytest.param(
            _round_trip(ImageUrl(url='https://93.184.215.14/receipt-123', media_type='image/png')),
            {'content-type': 'binary/octet-stream'},
            'image/png',
            id='round-tripped-explicit-over-binary-octet-stream',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.png', media_type=''),
            {'content-type': 'image/jpeg'},
            'image/jpeg',
            id='empty-explicit-ignored',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.png'),
            {'content-type': 'Binary/Octet-Stream '},
            'image/png',
            id='binary-octet-stream-mixed-case-inferred',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.png'),
            {'content-type': 'binary/octet-stream'},
            'image/png',
            id='binary-octet-stream-inferred',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.png'),
            {'content-type': 'application/octet-stream; charset=binary'},
            'image/png',
            id='application-octet-stream-inferred',
        ),
        pytest.param(ImageUrl(url='https://93.184.215.14/image.png'), {}, 'image/png', id='missing-header-inferred'),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/image.png'),
            {'content-type': 'image/jpeg; charset=binary'},
            'image/jpeg',
            id='header-over-inferred',
        ),
    ),
)
async def test_download_item_media_type_precedence(
    url: ImageUrl,
    headers: dict[str, str],
    expected_media_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For a file that's never relabelled, an explicit `media_type` wins over the `content-type` header, which wins
    over URL inference unless it's generic.

    A mock transport serves each header, since a recording can't pair every server header with every URL.
    """

    # An ICO is never relabelled, so the label shows which of the header, the URL and the caller won.
    content = b'\x00\x00\x01\x00'

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=content, headers=headers, request=request)

    mock_downloads(monkeypatch, handle_request)

    downloaded_item = await download_item(url, data_format='base64_uri')
    assert downloaded_item == {
        'data': f'data:{expected_media_type};base64,{base64.b64encode(content).decode()}',
        'data_type': expected_media_type,
    }


async def test_download_item_explicit_media_type_wins_over_the_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked because no recording can pair these bytes with a chosen server header."""
    content = b'\xff\xd8\xff\xe0'
    _serve(monkeypatch, content, 'image/jpeg')

    item = ImageUrl(url='https://93.184.215.14/a.jpg', media_type='image/png')

    assert await download_item(item, data_format='bytes') == {'data': content, 'data_type': 'image/png'}


async def test_download_item_refuses_a_non_image_behind_a_generic_server_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked because no recording can pair these bytes with a generic server header."""
    _serve(monkeypatch, b'hello', 'application/octet-stream')

    with pytest.raises(UserError, match="not an image; the server gave media type 'application/octet-stream'"):
        await download_item(ImageUrl(url='https://93.184.215.14/photo.jpg'), data_format='bytes')


@pytest.mark.vcr()
async def test_download_item_application_octet_stream(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        VideoUrl(
            url='https://raw.githubusercontent.com/pydantic/pydantic-ai/refs/heads/main/tests/assets/small_video.mp4'
        ),
        data_format='bytes',
    )
    assert downloaded_item['data_type'] == 'video/mp4'
    assert downloaded_item['data'] == IsInstance(bytes)


@pytest.mark.vcr()
async def test_download_item_audio_mpeg(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        AudioUrl(url='https://smokeshow.helpmanual.io/4l1l1s0s6q4741012x1w/common_voice_en_537507.mp3'),
        data_format='bytes',
    )
    assert downloaded_item['data_type'] == 'audio/mpeg'
    assert downloaded_item['data'] == IsInstance(bytes)


@pytest.mark.vcr()
async def test_download_item_no_content_type(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        DocumentUrl(url='https://raw.githubusercontent.com/pydantic/pydantic-ai/refs/heads/main/docs/help.md'),
        data_format='text',
    )
    assert downloaded_item['data_type'] == 'text/markdown'
    assert downloaded_item['data'] == IsStr()


async def test_a_file_url_download_refuses_local_urls_unless_opted_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `FileUrl` reaches `safe_download` with `allow_local=False` unless its `force_download` asks for local."""
    allow_local_calls: list[bool] = []

    async def record(url: str, **kwargs: object) -> httpx2.Response:
        allow_local_calls.append(kwargs['allow_local'] is True)
        return httpx2.Response(
            200,
            content=b'downloaded',
            headers={'content-type': 'text/plain'},
            request=httpx2.Request('GET', url),
        )

    monkeypatch.setattr(pydantic_ai.models, 'safe_download', record)

    with _open_request_download_budget():
        await download_item(ImageUrl(url='http://example.com/a.txt', media_type='text/plain'), data_format='text')
    with _open_request_download_budget():
        await download_item(
            ImageUrl(url='http://example.com/a.txt', media_type='text/plain', force_download='allow-local'),
            data_format='text',
        )

    assert allow_local_calls == [False, True]


def _ftyp(*brands: bytes) -> bytes:
    """An `ftyp` box with `brands[0]` as the major brand and the rest as compatible brands."""
    body = b'ftyp' + brands[0] + bytes(4) + b''.join(brands[1:])
    return (len(body) + 4).to_bytes(4, 'big') + body


def _serve(monkeypatch: pytest.MonkeyPatch, content: bytes, content_type: str | None) -> None:
    headers = {} if content_type is None else {'content-type': content_type}
    mock_downloads(monkeypatch, lambda request: httpx2.Response(200, content=content, headers=headers, request=request))


@pytest.mark.parametrize(
    ('content', 'media_type'),
    (
        pytest.param(b'\x89PNG\r\n\x1a\n', 'image/png', id='png'),
        pytest.param(b'\xff\xd8\xff\xe0', 'image/jpeg', id='jpeg'),
        pytest.param(b'GIF87a', 'image/gif', id='gif87a'),
        pytest.param(b'GIF89a', 'image/gif', id='gif89a'),
        pytest.param(b'RIFF\x00\x00\x00\x00WEBP', 'image/webp', id='webp'),
        pytest.param(b'BM' + bytes(12) + (40).to_bytes(4, 'little'), 'image/bmp', id='bmp'),
        pytest.param(b'II*\x00\x08\x00\x00\x00', 'image/tiff', id='tiff-little-endian'),
        pytest.param(b'MM\x00*\x00\x00\x00\x08', 'image/tiff', id='tiff-big-endian'),
        pytest.param(b'II+\x00\x08\x00\x00\x00', 'image/tiff', id='bigtiff'),
        pytest.param(_ftyp(b'heic', b'mif1'), 'image/heic', id='heic'),
        pytest.param(_ftyp(b'mif1', b'heic'), 'image/heic', id='heic-compatible-brand'),
        pytest.param(_ftyp(b'mif1'), 'image/heif', id='heif'),
        pytest.param(_ftyp(b'mif1', b'avif'), 'image/avif', id='avif'),
    ),
)
@pytest.mark.parametrize('content_type', ['image/png', 'text/html', 'application/octet-stream'])
async def test_download_item_labels_an_image_from_its_bytes(
    content: bytes, media_type: str, content_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the server calls a recognized image, the bytes decide, even when the URL has no extension.

    A mock transport serves the bytes, since a recording can't pair each signature with each server header.
    """
    _serve(monkeypatch, content, content_type)

    downloaded_item = await download_item(ImageUrl(url='https://93.184.215.14/render'), data_format='bytes')

    assert downloaded_item == {'data': content, 'data_type': media_type}


@pytest.mark.parametrize(
    ('content', 'content_type'),
    (
        pytest.param(b'<!doctype html><svg></svg>', 'image/png', id='html-with-inline-svg'),
        pytest.param(b'%PDF-1.7', 'image/jpeg', id='pdf'),
        pytest.param(b'hello', 'IMAGE/JPG', id='alias-in-capitals'),
        pytest.param(b'BMW,Audi\n1,2\n', 'image/bmp', id='text-starting-bm'),
        pytest.param(b'....ftypavif', 'image/avif', id='text-holding-ftyp'),
        pytest.param(_ftyp(b'isom', b'mp42'), 'image/heic', id='video-ftyp'),
        pytest.param(b'\n\x89PNG\r\n\x1a\n', 'image/png', id='leading-newline'),
        pytest.param(b'<!--a-->' * 100 + b'x', 'image/png', id='many-comments'),
        pytest.param(b'<svg/>'.rjust(1100), 'image/png', id='svg-past-the-first-kib'),
        pytest.param(b'\xa0<svg/>', 'image/png', id='non-breaking-space-before-svg'),
        pytest.param(b'<\xe9:svg/>', 'image/png', id='non-ascii-prefix-on-svg'),
        pytest.param(b'hello', None, id='type-from-the-url'),
    ),
)
async def test_download_item_refuses_a_non_image_labelled_as_one(
    content: bytes, content_type: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked because no recording can pair each of these bytes with each server header."""
    _serve(monkeypatch, content, content_type)

    item = ImageUrl(url='https://93.184.215.14/a.png')

    with pytest.raises(UserError, match=f"`ImageUrl` with identifier '{item.identifier}' returned content that is not"):
        await download_item(item, data_format='bytes')


async def test_the_refusal_names_the_image_by_its_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked because the URL is made up."""
    _serve(monkeypatch, b'hello', 'image/png')
    item = ImageUrl(url='https://93.184.215.14/a.png?size=2')

    with pytest.raises(UserError) as exc_info:
        await download_item(item, data_format='bytes')

    assert str(exc_info.value) == (
        f"`ImageUrl` with identifier '{item.identifier}' returned content that is not an image; "
        "the server gave media type 'image/png'."
    )


@pytest.mark.parametrize(
    ('item', 'content', 'content_type', 'media_type'),
    (
        pytest.param(ImageUrl('https://93.184.215.14/a.png'), b'\x00\x00\x01\x00', 'image/png', 'image/png', id='ico'),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'),
            b'\x00\x00\x00\x0cjP  \r\n\x87\n',
            'image/png',
            'image/png',
            id='jp2',
        ),
        pytest.param(ImageUrl('https://93.184.215.14/a.png'), b'\xff\x4f\xff\x51', 'image/png', 'image/png', id='j2k'),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'),
            b'\xef\xbb\xbf<?xml version="1.0"?>\n<!-- logo -->\n<!DOCTYPE svg [<!ENTITY a "b">]>\n<svg:svg/>',
            'image/png',
            'image/png',
            id='svg',
        ),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.svg'), b'hello', 'image/svg+xml', 'image/svg+xml', id='no-signature-type'
        ),
        pytest.param(ImageUrl('https://93.184.215.14/a.png'), b'hello', 'text/html', 'text/html', id='non-image-type'),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'), b'BMW,Audi\n', 'text/csv', 'text/csv', id='text-starting-bm'
        ),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png', media_type='image/jpeg'),
            b'hello',
            'image/png',
            'image/jpeg',
            id='explicit',
        ),
    ),
)
async def test_download_item_leaves_an_unrecognized_file_as_it_is(
    item: ImageUrl, content: bytes, content_type: str, media_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked because no recording can pair each of these bytes with each server header."""
    _serve(monkeypatch, content, content_type)

    assert await download_item(item, data_format='bytes') == {'data': content, 'data_type': media_type}


async def _openai_chat(item: ImageUrl) -> object:
    model = OpenAIChatModel('gpt-5.6', provider=OpenAIProvider(api_key='test'))
    return await model._map_image_url_item(item)  # pyright: ignore[reportPrivateUsage]


async def _openai_responses(item: ImageUrl) -> object:
    model = OpenAIResponsesModel('gpt-5.6', provider=OpenAIProvider(api_key='test'))
    return await model._map_user_prompt(UserPromptPart(content=[item]))  # pyright: ignore[reportPrivateUsage]


async def _groq(item: ImageUrl) -> object:
    model = GroqModel('qwen/qwen3.8-27b', provider=GroqProvider(api_key='test'))
    return await model._map_image_url(item)  # pyright: ignore[reportPrivateUsage]


async def _xai(item: ImageUrl) -> object:
    model = XaiModel('grok-4.3', provider=XaiProvider(api_key='test'))
    return await model._map_image_url(item)  # pyright: ignore[reportPrivateUsage]


async def _mistral(item: ImageUrl) -> object:
    return await MistralModel._map_image_url(item)  # pyright: ignore[reportPrivateUsage]


async def _anthropic(item: ImageUrl) -> object:
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='test'))
    return await model._map_image_url(item)  # pyright: ignore[reportPrivateUsage]


async def _gemini_2_5(item: ImageUrl) -> object:
    model = GoogleModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test'))
    return await model._resolve_file(item)  # pyright: ignore[reportPrivateUsage]


async def _gemini_3(item: ImageUrl) -> object:
    model = GoogleModel('gemini-3.8-flash', provider=GoogleProvider(api_key='test'))
    return await model._resolve_file(item)  # pyright: ignore[reportPrivateUsage]


async def _gemini_interactions(item: ImageUrl) -> object:
    model = GoogleInteractionsModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test'))
    return await model._map_file(item, Mock())  # pyright: ignore[reportPrivateUsage]


async def _gemini_3_interactions(item: ImageUrl) -> object:
    model = GoogleInteractionsModel('gemini-3.8-flash', provider=GoogleProvider(api_key='test'))
    return await model._map_file(item, Mock())  # pyright: ignore[reportPrivateUsage]


async def _google_images(item: ImageUrl) -> object:
    model = GoogleImageGenerationModel('gemini-3.1-flash-image', provider=GoogleProvider(api_key='test'))
    return await model._map_image_url(item)  # pyright: ignore[reportPrivateUsage]


async def _xai_images(item: ImageUrl) -> object:
    model = XaiImageGenerationModel('grok-imagine-image', provider=XaiProvider(api_key='test'))
    return await model._map_input_images([item])  # pyright: ignore[reportPrivateUsage]


async def _cloudflare_images(item: ImageUrl) -> object:
    return await cloudflare_images._reference_image(item)  # pyright: ignore[reportPrivateUsage]


async def _realtime_seed(item: ImageUrl) -> object:
    return await _seed_image_url(
        item, provider_name='openai', supports_images=True, image_media_types=('image/png', 'image/jpeg')
    )


_GIF = b'GIF89a'
_TIFF = b'II*\x00\x08\x00\x00\x00'
_HEIF = b'\x00\x00\x00\x10ftypmif1\x00\x00\x00\x00'
_AVIF = b'\x00\x00\x00\x14ftypavif\x00\x00\x00\x00mif1'


@pytest.mark.skipif(not adapters_available(), reason='provider SDKs not installed')
@pytest.mark.parametrize(
    ('send', 'content', 'label'),
    (
        pytest.param(_openai_chat, _TIFF, 'image/png', id='openai-chat'),
        pytest.param(_openai_responses, _TIFF, 'image/png', id='openai-responses'),
        pytest.param(_groq, _TIFF, 'image/png', id='groq'),
        pytest.param(_xai, _GIF, 'image/png', id='xai'),
        pytest.param(_mistral, _HEIF, 'image/png', id='mistral-unlisted'),
        pytest.param(_mistral, _TIFF, 'image/tiff', id='mistral-listed'),
        pytest.param(_anthropic, _AVIF, 'image/png', id='anthropic'),
        pytest.param(_gemini_2_5, _TIFF, 'image/png', id='gemini-2.5-tiff'),
        pytest.param(_gemini_3, _TIFF, 'image/tiff', id='gemini-3-tiff'),
        pytest.param(_gemini_interactions, _TIFF, 'image/png', id='gemini-interactions'),
        pytest.param(_gemini_3_interactions, _TIFF, 'image/tiff', id='gemini-3-interactions-tiff'),
        pytest.param(_google_images, _GIF, 'image/png', id='google-images'),
        pytest.param(_xai_images, _GIF, 'image/png', id='xai-images'),
        pytest.param(_cloudflare_images, _GIF, 'image/png', id='cloudflare-images'),
        pytest.param(_realtime_seed, _GIF, 'image/png', id='realtime-seed'),
    ),
)
async def test_a_wrong_label_is_corrected_only_to_a_type_the_provider_accepts(
    send: Callable[[ImageUrl], Awaitable[object]], content: bytes, label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file served as PNG that is something else.

    Calls each adapter's file mapping, since no recording can pair these bytes with a PNG header.
    """
    _serve(monkeypatch, content, 'image/png')
    item = ImageUrl(url='https://93.184.215.14/a.png', force_download=True)

    with _open_request_download_budget():
        sent = str(await send(item))

    assert label in sent
    assert sent.count('image/') == sent.count(label)


@pytest.mark.skipif(not openai_mock_imports_successful(), reason='openai not installed')
async def test_image_url_type_stands_when_the_server_names_none(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked, since no recording can pair these bytes with a generic server header."""
    _serve(monkeypatch, _AVIF, 'application/octet-stream')
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('gpt-5.6', provider=OpenAIProvider(openai_client=client))

    await Agent(model).run([ImageUrl(url='https://93.184.215.14/photo.png', force_download=True)])

    assert 'data:image/png;base64,' in str(get_openai_kwargs(client))


@pytest.mark.skipif(not bedrock_imports_successful(), reason='bedrock not installed')
@pytest.mark.parametrize(
    ('item', 'content', 'content_type', 'image_format'),
    [
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'), b'\xff\xd8\xff\xe0', 'image/png', 'jpeg', id='bytes-decide'
        ),
        pytest.param(ImageUrl('https://93.184.215.14/render'), b'GIF89a', 'text/html', 'gif', id='no-extension'),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'), b'\x00\x00\x01\x00', 'text/html', 'png', id='pass-through'
        ),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png'),
            b'BM' + bytes(12) + (40).to_bytes(4, 'little'),
            'image/png',
            'png',
            id='type-outside-bedrock-formats',
        ),
        pytest.param(
            ImageUrl('https://93.184.215.14/a.png', media_type='image/gif'),
            b'\xff\xd8\xff\xe0',
            'image/jpeg',
            'gif',
            id='explicit-media-type',
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/a.png'), b'II*\x00\x08\x00\x00\x00', 'image/png', 'png', id='tiff'
        ),
        pytest.param(
            ImageUrl(url='https://93.184.215.14/a.png'),
            b'\x00\x00\x00\x10ftypheic\x00\x00\x00\x00',
            'image/png',
            'png',
            id='heic',
        ),
    ],
)
async def test_bedrock_image_url_format_from_bytes(
    allow_model_requests: None,
    item: ImageUrl,
    content: bytes,
    content_type: str,
    image_format: str,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
):
    """Mocked, since the request has to carry bytes a recording can't pair with a server header and URL."""
    mock_downloads(
        monkeypatch,
        lambda request: httpx2.Response(200, content=content, headers={'content-type': content_type}, request=request),
    )
    provider = BedrockProvider(region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
    model = BedrockConverseModel('us.amazon.nova-lite-v1:0', provider=provider)
    converse = mocker.patch.object(model.client, 'converse')
    converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
        'stopReason': 'end_turn',
    }

    await Agent(model).run([item])

    assert converse.call_args.kwargs['messages'][0]['content'] == [
        {'image': {'format': image_format, 'source': {'bytes': content}}}
    ]


@pytest.mark.skipif(not bedrock_imports_successful(), reason='bedrock not installed')
async def test_bedrock_image_url_non_image_sent_as_image(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
):
    """Bedrock is sent the format the URL implies, so that label is checked even when the server gave another type.

    Mocked, since no recording can pair these bytes with this server header, and the error is raised before any request.
    """
    mock_downloads(
        monkeypatch,
        lambda request: httpx2.Response(
            200, content=b'<html></html>', headers={'content-type': 'text/html'}, request=request
        ),
    )
    provider = BedrockProvider(region_name='us-east-1', aws_access_key_id='test', aws_secret_access_key='test')
    model = BedrockConverseModel('us.amazon.nova-lite-v1:0', provider=provider)
    converse = mocker.patch.object(model.client, 'converse')

    with pytest.raises(UserError, match="not an image; the server gave media type 'text/html'"):
        await Agent(model).run([ImageUrl(url='https://93.184.215.14/a.png')])

    converse.assert_not_called()


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_anthropic_image_url_non_image_sent_as_image(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude is sent the type the URL implies, so that label is checked even when the server gave a non-image type.

    Not a VCR test: the error is raised before any request.
    """
    mock_downloads(
        monkeypatch,
        lambda request: httpx2.Response(200, content=b'opaque', headers={'content-type': 'text/html'}, request=request),
    )
    mock_client = MockAnthropic.create_mock([])
    m = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(UserError, match="not an image; the server gave media type 'text/html'"):
        await Agent(m).run([ImageUrl(url='https://93.184.215.14/photo.jpg', force_download=True)])

    assert get_mock_chat_completion_kwargs(mock_client) == []


async def _openai_realtime_message(item: ImageUrl) -> object:
    return await _openai_protocol.user_message_item([item], provider_name='openai', supports_images=True)


async def _google_realtime_parts(item: ImageUrl) -> object:
    with _open_request_download_budget():
        return await google_realtime._seed_request_parts(  # pyright: ignore[reportPrivateUsage]
            [UserPromptPart([item])],
            provider_name='google',
            supports_images=True,
            function_parts=True,
            supports_audio=True,
        )


@pytest.mark.skipif(not realtime_available(), reason='realtime dependencies not installed')
@pytest.mark.parametrize(
    'seed',
    (
        pytest.param(_openai_realtime_message, id='openai-protocol'),
        pytest.param(_google_realtime_parts, id='google'),
    ),
)
async def test_realtime_seeded_image_keeps_its_label_for_a_type_outside_the_list(
    seed: Callable[[ImageUrl], Awaitable[object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GIF served as PNG is seeded as PNG.

    Mocked, since no recording can pair these bytes with a PNG header.
    """
    _serve(monkeypatch, _GIF, 'image/png')

    sent = str(await seed(ImageUrl(url='https://93.184.215.14/a.png')))

    assert 'image/png' in sent
    assert 'image/gif' not in sent


@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_anthropic_image_url_label_follows_the_profile(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile that leaves out the type the bytes show keeps the label the URL implies.

    Mocked, since no recording can pair these bytes with this server header and URL.
    """
    _serve(monkeypatch, _GIF, 'image/jpeg')
    response = anthropic_completion([BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    mock_client = MockAnthropic.create_mock(response)
    model = AnthropicModel(
        'claude-haiku-5-5',
        provider=AnthropicProvider(anthropic_client=mock_client),
        profile={'supported_image_media_types': frozenset({'image/jpeg'})},
    )

    await Agent(model).run([ImageUrl(url='https://93.184.215.14/photo.jpg', force_download=True)])

    [message] = get_mock_chat_completion_kwargs(mock_client)[0]['messages']
    assert [block['source']['media_type'] for block in message['content']] == ['image/jpeg']


def _openai_responses_profiled_for_png_and_jpeg(responses: int) -> tuple[Agent[None, str], AsyncOpenAI]:
    """An agent whose model profile leaves out GIF, and a mock client that asks for a tool `responses - 1` times."""
    call = ResponseFunctionToolCall(id='fc_1', call_id='call_1', name='get_image', arguments='{}', type='function_call')
    text = ResponseOutputMessage(
        id='msg_1',
        content=[ResponseOutputText(text='ok', type='output_text', annotations=[])],
        role='assistant',
        status='completed',
        type='message',
    )
    mock_client = MockOpenAIResponses.create_mock(
        [*[response_message([call])] * (responses - 1), response_message([text])]
    )
    model = OpenAIResponsesModel(
        'gpt-5.6',
        provider=OpenAIProvider(openai_client=mock_client),
        profile={'supported_image_media_types': frozenset({'image/png', 'image/jpeg'})},
    )
    return Agent(model), mock_client


@pytest.mark.skipif(not openai_mock_imports_successful(), reason='openai not installed')
async def test_openai_responses_user_prompt_image_label_follows_the_profile(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GIF served as PNG stays labelled PNG where the profile leaves out GIF.

    Mocked, since no recording can pair these bytes with a PNG header.
    """
    _serve(monkeypatch, _GIF, 'image/png')
    agent, mock_client = _openai_responses_profiled_for_png_and_jpeg(responses=1)

    await agent.run([ImageUrl(url='https://93.184.215.14/a.png', force_download=True)])

    sent = str(get_mock_responses_kwargs(mock_client)[-1]['input'])
    assert 'data:image/png;base64,' in sent
    assert 'data:image/gif' not in sent


@pytest.mark.skipif(not openai_mock_imports_successful(), reason='openai not installed')
async def test_openai_responses_tool_return_image_label_follows_the_profile(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GIF a tool returns, served as PNG, stays labelled PNG where the profile leaves out GIF.

    Mocked, since no recording can pair these bytes with a PNG header.
    """
    _serve(monkeypatch, _GIF, 'image/png')
    agent, mock_client = _openai_responses_profiled_for_png_and_jpeg(responses=2)

    @agent.tool_plain
    def get_image() -> ImageUrl:
        return ImageUrl(url='https://93.184.215.14/a.png', force_download=True)

    await agent.run('Get the image.')

    sent = str(get_mock_responses_kwargs(mock_client)[-1]['input'])
    assert 'data:image/png;base64,' in sent
    assert 'data:image/gif' not in sent


_PNG_AND_JPEG = frozenset({'image/png', 'image/jpeg'})


def _openai_chat_profiled_for_png_and_jpeg() -> tuple[Agent[None, str], Callable[[], str]]:
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel(
        'gpt-5.6',
        provider=OpenAIProvider(openai_client=mock_client),
        profile={'supported_image_media_types': _PNG_AND_JPEG},
    )
    return Agent(model), lambda: str(get_openai_kwargs(mock_client))


def _groq_profiled_for_png_and_jpeg() -> tuple[Agent[None, str], Callable[[], str]]:
    bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content.decode())
        completion = completion_message(ChatCompletionMessage(content='ok', role='assistant'))
        return httpx.Response(200, json=completion.model_dump(mode='json'))

    client = AsyncGroq(api_key='test', http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    model = GroqModel(
        'qwen/qwen3.8-27b',
        provider=GroqProvider(groq_client=client),
        profile={'supported_image_media_types': _PNG_AND_JPEG},
    )
    return Agent(model), lambda: bodies[-1]


def _openai_decisions_profiled_for_png_and_jpeg() -> tuple[Agent[None, bool], Callable[[], str]]:
    bodies: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content.decode())
        usage = {
            'input_tokens': 1,
            'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
            'output_tokens': 0,
            'output_tokens_details': {'reasoning_tokens': 0},
            'total_tokens': 1,
        }
        answer = {'type': 'predicate', 'name': 'response', 'probability': 0.9}
        return httpx2.Response(200, json={'model': 'gpt-6-luna', 'answers': [answer], 'usage': usage})

    client = AsyncOpenAI(api_key='test', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    model = OpenAIDecisionsModel(
        'gpt-6-luna',
        provider=OpenAIProvider(openai_client=client),
        profile={'supported_image_media_types': _PNG_AND_JPEG},
    )
    return Agent(model, output_type=bool, instructions='Is this a logo?'), lambda: bodies[-1]


@pytest.mark.skipif(not adapters_available(), reason='provider SDKs not installed')
@pytest.mark.parametrize(
    'build',
    (
        pytest.param(_openai_chat_profiled_for_png_and_jpeg, id='openai-chat'),
        pytest.param(_groq_profiled_for_png_and_jpeg, id='groq'),
        pytest.param(_openai_decisions_profiled_for_png_and_jpeg, id='openai-decisions'),
    ),
)
async def test_image_url_label_follows_the_profile(
    build: Callable[[], tuple[Agent[None, str] | Agent[None, bool], Callable[[], str]]],
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GIF served as PNG stays labelled PNG where the profile leaves out GIF.

    Mocked, since no recording can pair these bytes with a PNG header.
    """
    _serve(monkeypatch, _GIF, 'image/png')
    agent, sent_body = build()

    await agent.run([ImageUrl(url='https://93.184.215.14/a.png', force_download=True)])

    sent = sent_body()
    assert 'data:image/png;base64,' in sent
    assert 'data:image/gif' not in sent
