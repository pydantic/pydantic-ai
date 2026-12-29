"""Media types are case-insensitive (RFC 2045): what adapters send for a file whose type has capital letters.

`BinaryContent.is_document` and `BinaryContent.format` compare the type as written, so adapters that go by them are
unaffected.

These are unit tests rather than VCR tests because they assert the request each adapter builds, and no recording
exists for these inputs.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model

from ..conftest import try_import

with try_import() as openai_imports:
    from openai import AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

with try_import() as mistral_imports:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as cohere_imports:
    import httpx

    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as xai_imports:
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

    from .mock_xai import MockXai, create_response, get_mock_chat_create_kwargs

needs_openai = pytest.mark.skipif(not openai_imports(), reason='openai not installed')
needs_mistral = pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
needs_cohere = pytest.mark.skipif(not cohere_imports(), reason='cohere not installed')
needs_xai = pytest.mark.skipif(not xai_imports(), reason='xai-sdk not installed')


class Requests:
    """A transport that keeps each request body and rejects the request."""

    def __init__(self) -> None:
        self.bodies: list[object] = []
        self.client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        return httpx2.Response(400, json={'error': {'message': 'rejected'}})


def openai_client(requests: Requests) -> AsyncOpenAI:
    return AsyncOpenAI(api_key='test-key', http_client=requests.client, max_retries=0)


def openai_chat(requests: Requests) -> Model:
    return OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=openai_client(requests)))


def openrouter(requests: Requests) -> Model:
    return OpenRouterModel('openai/gpt-5.2', provider=OpenRouterProvider(openai_client=openai_client(requests)))


def deepseek(requests: Requests) -> Model:
    return OpenAIChatModel('deepseek-chat', provider=DeepSeekProvider(openai_client=openai_client(requests)))


def mistral(requests: Requests) -> Model:
    return MistralModel(
        'mistral-large-latest', provider=MistralProvider(api_key='test-key', http_client=requests.client)
    )


@pytest.mark.parametrize(
    'build',
    [
        pytest.param(openai_chat, marks=needs_openai, id='openai-chat'),
        pytest.param(openrouter, marks=needs_openai, id='openrouter'),
        pytest.param(deepseek, marks=needs_openai, id='deepseek'),
        pytest.param(mistral, marks=needs_mistral, id='mistral'),
    ],
)
@pytest.mark.parametrize('media_type', ['TEXT/PLAIN', 'application/JSON'])
async def test_text_file_is_inlined(
    build: Callable[[Requests], Model], media_type: str, allow_model_requests: None
) -> None:
    requests = Requests()
    file = BinaryContent(b'hello', media_type=media_type, identifier='f')

    with pytest.raises(ModelHTTPError):
        await Agent(build(requests)).run([file])

    body = json.dumps(requests.bodies)
    assert json.dumps(f'-----BEGIN FILE id="f" type="{media_type}"-----\nhello\n-----END FILE id="f"-----') in body
    assert 'file_data' not in body


@needs_openai
async def test_openai_responses_sends_document(allow_model_requests: None) -> None:
    requests = Requests()
    model = OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=openai_client(requests)))

    with pytest.raises(ModelHTTPError):
        await Agent(model).run([BinaryContent(b'hello', media_type='application/JSON', identifier='f')])

    body = json.dumps(requests.bodies)
    assert '"file_data": "data:application/JSON;base64,aGVsbG8="' in body
    assert '"filename": "filename.bin"' in body


def tool_file_history() -> list[ModelMessage]:
    file = BinaryContent(b'hello', media_type='application/JSON', identifier='f')
    return [
        ModelRequest(parts=[UserPromptPart('Get the file.')]),
        ModelResponse(parts=[ToolCallPart('get_file', {}, tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart('get_file', file, tool_call_id='call_1')]),
    ]


@needs_cohere
async def test_cohere_notes_tool_document(allow_model_requests: None) -> None:
    bodies: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content.decode())
        return httpx.Response(400, json={'message': 'rejected'})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    model = CohereModel('command-r-plus', provider=CohereProvider(api_key='test-key', http_client=http_client))

    with pytest.raises(ModelHTTPError):
        await Agent(model).run(message_history=tool_file_history())

    assert 'was not sent: this model cannot read documents.' in bodies[0]


@needs_xai
async def test_xai_uploads_document(allow_model_requests: None) -> None:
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
def test_document_properties_match_case(media_type: str, is_document: bool, file_format: str | None) -> None:
    file = BinaryContent(b'hello', media_type=media_type)

    assert file.is_document is is_document
    if file_format is None:
        with pytest.raises(ValueError, match='Unknown media type'):
            file.format
    else:
        assert file.format == file_format
