"""How adapters send files by media type: the formats an API takes, and aliases sent under their registered spelling.

The request tests are recorded, and assert the request the SDK sent through `request_capture`. The refusal tests
use a mocked client: they assert a `UserError` raised before any request, so a recording would add nothing. The
tool-return note test does too, as it needs the model to call a tool on cue, and so does the `+yaml` document test,
which adds the type to Pydantic AI's media type table so the type is a document on every platform. The tests of
what adapters send for media types with capital letters are unit tests: they check only the outgoing request, so a
recorded response would add nothing.
"""

from __future__ import annotations as _annotations

import io
import json
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired
from unittest.mock import patch

import httpx2
import pytest
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai import Agent, AudioUrl, BinaryContent, DocumentUrl, messages as _messages
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import
from .conftest import AnthropicModelFactory, content_blocks

with try_import() as openai_available:
    from openai import AsyncOpenAI
    from openai.types.chat.chat_completion_message import ChatCompletionMessage
    from openai.types.chat.chat_completion_message_function_tool_call import ChatCompletionMessageFunctionToolCall
    from openai.types.chat.chat_completion_message_tool_call import Function
    from openai.types.responses.response_output_message import ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    from .mock_openai import (
        MockOpenAI,
        MockOpenAIResponses,
        completion_message,
        get_mock_chat_completion_kwargs,
        get_mock_responses_kwargs,
        response_message,
    )

with try_import() as anthropic_available:
    from pydantic_ai.models.anthropic import AnthropicModel

with try_import() as mistral_available:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as cohere_available:
    import httpx

    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as xai_available:
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

    from .mock_xai import MockXai, create_response, get_mock_chat_create_kwargs


@pytest.mark.skipif(not openai_available(), reason='openai not installed')
class TestOpenAIChatAudio:
    """Chat Completions' `input_audio` takes WAV and MP3 only."""

    def _model(self, mock_client: AsyncOpenAI) -> OpenAIChatModel:
        return OpenAIChatModel('gpt-4o-audio-preview', provider=OpenAIProvider(openai_client=mock_client))

    def test_other_format_in_a_user_prompt_is_refused(self, allow_model_requests: None):
        """The adapter refuses before any request is built."""
        mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))

        with pytest.raises(UserError, match="takes WAV and MP3 audio only, not 'audio/flac'"):
            Agent(self._model(mock_client)).run_sync(['Listen.', BinaryContent(b'fLaC', media_type='audio/flac')])

    @pytest.mark.parametrize(
        ('url', 'media_type'),
        [('https://example.com/audio.flac', 'audio/flac'), ('https://example.com/audio.m4a', 'audio/mp4')],
    )
    async def test_other_format_url_in_a_user_prompt_is_refused_without_downloading(
        self, allow_model_requests: None, url: str, media_type: str
    ):
        """The adapter refuses by the URL's media type, before downloading it or building a request."""
        mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))

        with patch('pydantic_ai.models.openai._chat_model._download_item') as mock_download:
            with pytest.raises(UserError, match=f"takes WAV and MP3 audio only, not '{media_type}'"):
                await Agent(self._model(mock_client)).run(['Listen.', AudioUrl(url)])
        mock_download.assert_not_called()

    def test_other_format_from_a_tool_is_noted(self, allow_model_requests: None):
        """The note replaces the file in the request body, which is what this asserts."""
        tool_call = ChatCompletionMessageFunctionToolCall(
            id='call_1', function=Function(name='get_audio', arguments='{}'), type='function'
        )
        mock_client = MockOpenAI.create_mock(
            [
                completion_message(ChatCompletionMessage(content=None, role='assistant', tool_calls=[tool_call])),
                completion_message(ChatCompletionMessage(content='done', role='assistant')),
            ]
        )
        agent = Agent(self._model(mock_client))

        @agent.tool_plain
        def get_audio() -> BinaryContent:
            return BinaryContent(b'fLaC', media_type='audio/flac', identifier='song')

        agent.run_sync('Play the song.')

        assert get_mock_chat_completion_kwargs(mock_client)[1]['messages'][-1] == snapshot(
            {
                'role': 'tool',
                'tool_call_id': 'call_1',
                'content': 'File song (audio/flac, 4 bytes) was not sent: this model cannot read audio/flac files.',
            }
        )


class _InputAudio(TypedDict):
    format: str


class _ChatPart(TypedDict):
    type: str
    input_audio: NotRequired[_InputAudio]
    text: NotRequired[str]


class _ChatMessage(TypedDict):
    content: list[_ChatPart]


class _ChatBodyDict(TypedDict):
    messages: list[_ChatMessage]


_ChatBody = TypeAdapter(_ChatBodyDict)
"""The parts of a Chat Completions request body these tests read."""


class _ImageSource(TypedDict):
    media_type: str


class _ImageBlockDict(TypedDict):
    source: _ImageSource


_ImageBlock = TypeAdapter(_ImageBlockDict)
"""The part of an Anthropic image block these tests read."""


def _wav(pcm: bytes) -> bytes:
    """16 kHz mono 16-bit PCM wrapped as a WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(pcm)
    return buffer.getvalue()


@pytest.mark.skipif(not openai_available(), reason='openai not installed')
@pytest.mark.vcr()
@pytest.mark.parametrize(('media_type', 'asset'), [('audio/mp3', 'marcelo.mp3'), ('audio/x-wav', 'marcelo_16khz.pcm')])
async def test_openai_chat_sends_an_audio_alias_in_its_format(
    allow_model_requests: None,
    openai_api_key: str,
    request_capture: RequestCapture,
    assets_path: Path,
    media_type: str,
    asset: str,
):
    data = assets_path.joinpath(asset).read_bytes()
    if asset.endswith('.pcm'):
        data = _wav(data)
    provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    agent = Agent(OpenAIChatModel('gpt-audio-mini', provider=provider))

    await agent.run(['What is said in this clip? One sentence.', BinaryContent(data, media_type=media_type)])

    [message] = _ChatBody.validate_python(request_capture.body('/chat/completions'))['messages']
    formats = [part['input_audio']['format'] for part in message['content'] if 'input_audio' in part]
    assert formats == [{'audio/mp3': 'mp3', 'audio/x-wav': 'wav'}[media_type]]


@pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
@pytest.mark.vcr()
async def test_anthropic_sends_image_jpg_as_jpeg(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    assets_path: Path,
):
    """The Anthropic API rejects `image/jpg` with a 400, so the request carries `image/jpeg`."""
    model: AnthropicModel = anthropic_model('claude-haiku-5-5', capture=True)
    agent = Agent(model)
    image = BinaryContent(assets_path.joinpath('kiwi.jpg').read_bytes(), media_type='image/jpg')

    await agent.run(['What fruit is this? One word.', image])

    [block] = content_blocks(request_capture.body('/v1/messages'), 'image')
    assert _ImageBlock.validate_python(block)['source']['media_type'] == 'image/jpeg'


@dataclass(frozen=True)
class _YamlAdapterCase:
    id: str
    marks: tuple[pytest.MarkDecorator, ...]


_YAML_ADAPTER_CASES = [
    _YamlAdapterCase(id='openai', marks=(pytest.mark.skipif(not openai_available(), reason='openai not installed'),)),
    _YamlAdapterCase(
        id='mistral', marks=(pytest.mark.skipif(not mistral_available(), reason='mistral not installed'),)
    ),
]


@pytest.mark.vcr()
@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in _YAML_ADAPTER_CASES])
async def test_yaml_structured_suffix_is_inlined_as_text(
    allow_model_requests: None,
    openai_api_key: str,
    mistral_api_key: str,
    request_capture: RequestCapture,
    case: _YamlAdapterCase,
):
    """Chat Completions and Mistral send a `+yaml` type as a text file block, as they send `application/yaml`.

    Both APIs accept the block, and the model answers from the file.
    """
    if case.id == 'openai':
        provider = OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
        model: Model = OpenAIChatModel('gpt-4o-mini', provider=provider)
    else:
        model = MistralModel(
            'mistral-large-latest',
            provider=MistralProvider(api_key=mistral_api_key, http_client=request_capture.client),
        )
    spec = BinaryContent(
        data=b'openapi: 3.1.0\ninfo:\n  title: Demo API\n  version: 1.0.0\npaths: {}\n',
        media_type='application/openapi+yaml',
    )

    result = await Agent(model).run(['What is the title of this API? Answer with the title only.', spec])

    assert result.output == snapshot('Demo API')
    [message] = _ChatBody.validate_python(request_capture.body('/chat/completions'))['messages']
    assert [part['text'] for part in message['content'] if 'text' in part] == snapshot(
        [
            'What is the title of this API? Answer with the title only.',
            """\
-----BEGIN FILE id="f23449" type="application/openapi+yaml"-----
openapi: 3.1.0
info:
  title: Demo API
  version: 1.0.0
paths: {}

-----END FILE id="f23449"-----\
""",
        ]
    )


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in _YAML_ADAPTER_CASES])
async def test_yaml_structured_suffix_image_is_sent_as_an_image(allow_model_requests: None, case: _YamlAdapterCase):
    """An `image/*+yaml` type is an image, so Chat Completions and Mistral send it as an image part, not as text.

    Unit test, not VCR: no registered `image/*+yaml` type exists for an API to read, so the request goes to a
    mocked transport.
    """
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        message = {'role': 'assistant', 'content': 'ok'}
        choice = {'index': 0, 'finish_reason': 'stop', 'message': message}
        usage = {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}
        body = {'id': 'x', 'object': 'chat.completion', 'created': 0, 'model': 'm', 'choices': [choice], 'usage': usage}
        return httpx2.Response(200, json=body)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        if case.id == 'openai':
            model: Model = OpenAIChatModel('gpt-4o-mini', provider=OpenAIProvider(api_key='test', http_client=client))
        else:
            model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test', http_client=client))
        image = BinaryContent(data=b'x: 1\n', media_type='image/x+yaml')

        await Agent(model).run(['Describe this image.', image])

    [message] = _ChatBody.validate_python(json.loads(requests[0].content))['messages']
    assert [part['type'] for part in message['content']] == ['text', 'image_url']


@pytest.mark.skipif(not openai_available(), reason='openai not installed')
async def test_openai_chat_sends_a_yaml_structured_suffix_document_as_a_file(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """A `+yaml` type the media type table knows an extension for is a document, and is sent as a file part."""
    monkeypatch.setitem(_messages.MEDIA_TYPE_EXTENSIONS, 'application/cwl+yaml', '.cwl.yaml')
    cwl_content = BinaryContent(data=b'cwlVersion: v1.2\n', media_type='application/cwl+yaml')
    assert cwl_content.is_document
    mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))

    await Agent(OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))).run(
        ['What is this file?', cwl_content]
    )

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is this file?', 'type': 'text'},
                    {
                        'file': {
                            'file_data': 'data:application/cwl+yaml;base64,Y3dsVmVyc2lvbjogdjEuMgo=',
                            'filename': 'filename.cwl.yaml',
                        },
                        'type': 'file',
                    },
                ],
            }
        ]
    )


def _openai_chat(client: httpx2.AsyncClient) -> Model:
    return OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(api_key='test', http_client=client))


def _openrouter(client: httpx2.AsyncClient) -> Model:
    return OpenRouterModel('openai/gpt-5.2', provider=OpenRouterProvider(api_key='test', http_client=client))


def _deepseek(client: httpx2.AsyncClient) -> Model:
    return OpenAIChatModel('deepseek-chat', provider=DeepSeekProvider(api_key='test', http_client=client))


def _mistral(client: httpx2.AsyncClient) -> Model:
    return MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test', http_client=client))


_OPENAI = pytest.mark.skipif(not openai_available(), reason='openai not installed')
_MISTRAL = pytest.mark.skipif(not mistral_available(), reason='mistral not installed')


async def _sent_parts(
    build: Callable[[httpx2.AsyncClient], Model],
    file: BinaryContent | DocumentUrl,
    request_capture: RequestCapture,
) -> list[_ChatPart]:
    """The content parts of the user message the adapter sends for `file`."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        message = {'role': 'assistant', 'content': 'ok'}
        choice = {'index': 0, 'finish_reason': 'stop', 'native_finish_reason': 'stop', 'message': message}
        usage = {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}
        body = {'id': 'x', 'object': 'chat.completion', 'created': 0, 'model': 'm', 'provider': 'p'}
        return httpx2.Response(200, json={**body, 'choices': [choice], 'usage': usage})

    client = request_capture.http_client(transport=httpx2.MockTransport(respond))
    await Agent(build(client)).run([file])

    [message] = _ChatBody.validate_python(request_capture.body('/chat/completions'))['messages']
    return message['content']


@pytest.mark.parametrize(
    'build',
    [
        pytest.param(_openai_chat, marks=_OPENAI, id='openai-chat'),
        pytest.param(_openrouter, marks=_OPENAI, id='openrouter'),
        pytest.param(_deepseek, marks=_OPENAI, id='deepseek'),
        pytest.param(_mistral, marks=_MISTRAL, id='mistral'),
    ],
)
@pytest.mark.parametrize(
    ('media_type', 'expected'),
    [
        (
            'TEXT/PLAIN',
            snapshot(
                [
                    {
                        'type': 'text',
                        'text': """-----BEGIN FILE id="f" type="TEXT/PLAIN"-----\nhello\n-----END FILE id="f"-----""",
                    }
                ]
            ),
        ),
        (
            'application/JSON',
            snapshot(
                [
                    {
                        'type': 'text',
                        'text': """-----BEGIN FILE id="f" type="application/JSON"-----\nhello\n-----END FILE id="f"-----""",
                    }
                ]
            ),
        ),
    ],
)
async def test_capitalized_text_type_is_inlined(
    build: Callable[[httpx2.AsyncClient], Model],
    media_type: str,
    expected: list[_ChatPart],
    allow_model_requests: None,
    request_capture: RequestCapture,
):
    """Media types are case-insensitive (RFC 2045).

    Not a VCR test: it checks only the parts the adapter sends, which a recorded response would not change.
    """
    file = BinaryContent(b'hello', media_type=media_type, identifier='f')

    assert await _sent_parts(build, file, request_capture) == expected


@_MISTRAL
async def test_mistral_inlines_capitalized_yaml_suffix(allow_model_requests: None, request_capture: RequestCapture):
    """Not a VCR test: it checks only the parts Mistral is sent, which a recorded response would not change."""
    file = BinaryContent(b'hello', media_type='application/openapi+YAML', identifier='f')

    assert await _sent_parts(_mistral, file, request_capture) == snapshot(
        [
            {
                'type': 'text',
                'text': """-----BEGIN FILE id="f" type="application/openapi+YAML"-----\nhello\n-----END FILE id="f"-----""",
            }
        ]
    )


@pytest.mark.parametrize(
    ('build', 'module'),
    [
        pytest.param(_openai_chat, 'pydantic_ai.models.openai._chat_model', marks=_OPENAI, id='openai-chat'),
        pytest.param(_mistral, 'pydantic_ai.models.mistral', marks=_MISTRAL, id='mistral'),
    ],
)
async def test_capitalized_text_type_document_url_is_downloaded_and_inlined(
    build: Callable[[httpx2.AsyncClient], Model],
    module: str,
    allow_model_requests: None,
    request_capture: RequestCapture,
):
    """Not a VCR test: the download is patched, and it checks only the parts the adapter sends."""
    url = DocumentUrl('https://example.com/notes', media_type='TEXT/PLAIN', identifier='f')

    with patch(f'{module}._download_item', return_value={'data': 'hello', 'data_type': 'txt'}):
        assert await _sent_parts(build, url, request_capture) == snapshot(
            [
                {
                    'type': 'text',
                    'text': """-----BEGIN FILE id="f" type="TEXT/PLAIN"-----\nhello\n-----END FILE id="f"-----""",
                }
            ]
        )


@_OPENAI
async def test_openai_responses_sends_capitalized_type_as_a_file(allow_model_requests: None):
    """The Responses adapter goes by `BinaryContent.is_document`, which compares the type as written.

    Not a VCR test: it checks only the input sent to a mocked client, which a recorded response would not change.
    """
    output = ResponseOutputMessage(
        id='msg',
        content=[ResponseOutputText(text='ok', type='output_text', annotations=[])],
        role='assistant',
        status='completed',
        type='message',
    )
    mock_client = MockOpenAIResponses.create_mock(response_message([output]))
    model = OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=mock_client))

    await Agent(model).run([BinaryContent(b'hello', media_type='application/JSON', identifier='f')])

    assert get_mock_responses_kwargs(mock_client)[0]['input'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'file_data': 'data:application/JSON;base64,aGVsbG8=',
                        'filename': 'filename.bin',
                        'type': 'input_file',
                    }
                ],
            }
        ]
    )


@pytest.mark.skipif(not cohere_available(), reason='cohere not installed')
async def test_cohere_notes_capitalized_type_tool_document(allow_model_requests: None):
    """Not a VCR test: it checks only the tool message sent for a scripted tool call, to a mocked transport."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        message = {'role': 'assistant', 'content': [{'type': 'text', 'text': 'ok'}]}
        return httpx.Response(200, json={'id': 'x', 'finish_reason': 'COMPLETE', 'message': message})

    file = BinaryContent(b'hello', media_type='application/JSON', identifier='f')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Get the file.')]),
        ModelResponse(parts=[ToolCallPart('get_file', {}, tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart('get_file', file, tool_call_id='call_1')]),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = CohereModel('command-r-plus', provider=CohereProvider(api_key='test', http_client=client))
        await Agent(model).run(message_history=history)

    messages = json.loads(requests[0].content)['messages']
    assert [m for m in messages if m['role'] == 'tool'] == snapshot(
        [
            {
                'role': 'tool',
                'tool_call_id': 'call_1',
                'content': 'File f (application/JSON, 5 bytes) was not sent: this model cannot read documents.',
            }
        ]
    )


@pytest.mark.skipif(not xai_available(), reason='xai-sdk not installed')
async def test_xai_uploads_capitalized_type_document(allow_model_requests: None):
    """Not a VCR test: it checks only that a mocked xAI client is sent a file."""
    client = MockXai.create_mock([create_response(content='ok')])
    model = XaiModel('grok-4', provider=XaiProvider(xai_client=client))

    await Agent(model).run([BinaryContent(b'hello', media_type='application/JSON', identifier='f')])

    content = get_mock_chat_create_kwargs(client)[0]['messages'][0]['content']
    assert ['file' in item for item in content] == [True]


@pytest.mark.parametrize(
    ('media_type', 'is_document', 'file_format'),
    [
        ('application/JSON', True, 'bin'),
        ('application/openapi+YAML', True, 'bin'),
        ('TEXT/PLAIN', False, None),
        ('APPLICATION/XML', False, None),
    ],
)
def test_document_properties_match_case(media_type: str, is_document: bool, file_format: str | None):
    """Not a VCR test: it reads `BinaryContent` properties and sends no request."""
    file = BinaryContent(b'hello', media_type=media_type)

    assert file.is_document is is_document
    if file_format is None:
        with pytest.raises(ValueError, match='Unknown media type'):
            file.format
    else:
        assert file.format == file_format
