"""Image input on `TypeSafeModel`: the assets it sends, the header it opts in with, and the files it leaves out."""

from __future__ import annotations as _annotations

import json
from typing import Any

import httpx2
import pytest

from pydantic_ai import (
    Agent,
    BinaryContent,
    BinaryImage,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import FileUnderstanding
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.decision import DecisionRequest, NoulQuestion
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import
from .test_typesafe import answers, mock_model

with try_import() as imports_successful:
    from typesafe_sdk import AsyncTypeSafeClient

    from pydantic_ai.models.typesafe import TypeSafeModel
    from pydantic_ai.providers.typesafe import TypeSafeProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='typesafe-sdk not installed'),
]


@pytest.fixture
def typesafe_model(typesafe_api_key: str, request_capture: RequestCapture) -> TypeSafeModel:
    """A model whose requests `request_capture` records, replayed or live, with request compression off to read them."""
    client = AsyncTypeSafeClient(api_key=typesafe_api_key, http_client=request_capture.client, compression=False)
    return TypeSafeModel('jev-latest', provider=TypeSafeProvider(typesafe_client=client))


@pytest.fixture
def jev_1_16(typesafe_model: TypeSafeModel) -> TypeSafeModel:
    """Jev 1.16 on the recording client."""
    return TypeSafeModel('jev-1.16.0', provider=TypeSafeProvider(typesafe_client=typesafe_model.client))


def multipart(headers: httpx2.Headers, content: bytes) -> tuple[dict[str, Any], list[bytes]]:
    """The JSON `request` part of a multipart body, and the contents of the asset parts after it, in order."""
    boundary = headers['content-type'].partition('boundary=')[2].encode()
    parts = [part.partition(b'\r\n\r\n')[2].removesuffix(b'\r\n') for part in content.split(b'--' + boundary)[1:-1]]
    return json.loads(parts[0]), parts[1:]


@pytest.mark.vcr
async def test_image_input(
    allow_model_requests: None,
    jev_1_16: TypeSafeModel,
    image_content: BinaryImage,
    request_capture: RequestCapture,
):
    """Jev judges a photo in the prompt, sent as an asset on a request that opts in to TypeSafe's image input."""
    agent = Agent(jev_1_16, output_type=bool, instructions='Is there a fruit in the photo?')
    result = await agent.run(['Here is the photo.', image_content])

    assert result.output == snapshot(True)
    assert result.response.model_name == snapshot('jev-1.16.0')
    assert request_capture.headers[0]['typesafe-danger-zone-images'] == 'true'
    body, assets = multipart(request_capture.headers[0], request_capture.raw_bodies[0])
    assert body['state'] == snapshot("""\
Here is the photo.

<image 1>\
""")
    assert body['assets'] == snapshot({'<image 1>': {'type': 'image', 'part': 'asset-0'}})
    assert assets == [image_content.data]


@pytest.mark.vcr
async def test_image_in_history_and_text_in_current_prompt(
    allow_model_requests: None,
    jev_1_16: TypeSafeModel,
    image_content: BinaryImage,
    request_capture: RequestCapture,
):
    """An image earlier in the conversation is still seen where its label sits inside the history in the state.

    The input tokens are the image's: the text alone is a few dozen.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(['This is what I bought at the market.', image_content])]),
        ModelResponse(parts=[TextPart('Thanks, noted.')]),
    ]
    agent = Agent(jev_1_16, output_type=bool, instructions='Is the fruit the customer bought green inside?')
    result = await agent.run('Can I eat it as it is?', message_history=history)

    assert result.output == snapshot(True)
    assert result.response.usage.input_tokens == snapshot(1258)
    body, assets = multipart(request_capture.headers[0], request_capture.raw_bodies[0])
    assert body['state'] == snapshot(
        {
            'history': [
                {
                    'user': """\
This is what I bought at the market.

<image 1>\
"""
                },
                {'assistant': 'Thanks, noted.'},
            ],
            'text': 'Can I eat it as it is?',
        }
    )
    assert assets == [image_content.data]


async def test_images_are_sent_as_assets_with_the_opt_in_header(allow_model_requests: None):
    """Each image goes as an asset under the label the state gives it, on a request that opts in to images.

    A caller's own spelling or value of the opt-in header is replaced by one `true`, not sent twice, and a text-only
    request neither opts in nor turns multipart. Not a recording: `test_image_input` shows the API accepts such a
    request, and this pins how several images and a user's headers are sent without recording more images.
    """
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return answers(response={'type': 'noul', 'noul': 0.9})

    agent = Agent(mock_model(record), output_type=bool, instructions='Are these the same cat?')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(['Here is my cat.', BinaryContent(b'first', media_type='image/png')])]),
        ModelResponse(parts=[TextPart('Noted.')]),
    ]
    await agent.run(
        ['Is this the same one?', BinaryContent(b'second', media_type='image/jpeg')],
        message_history=history,
        model_settings={'extra_headers': {'typesafe-danger-zone-images': 'false', 'X-Trace': 'abc'}},
    )
    await agent.run('Is a cat a mammal?')

    images_request, text_request = seen
    assert images_request.headers.get_list('typesafe-danger-zone-images') == ['true']
    assert images_request.headers['x-trace'] == 'abc'
    body, assets = multipart(images_request.headers, images_request.content)
    assert body['state'] == snapshot(
        {
            'history': [
                {
                    'user': """\
Here is my cat.

<image 1>\
"""
                },
                {'assistant': 'Noted.'},
            ],
            'text': """\
Is this the same one?

<image 2>\
""",
        }
    )
    assert body['assets'] == snapshot(
        {'<image 1>': {'type': 'image', 'part': 'asset-0'}, '<image 2>': {'type': 'image', 'part': 'asset-1'}}
    )
    assert assets == [b'first', b'second']
    assert 'typesafe-danger-zone-images' not in text_request.headers
    assert json.loads(text_request.content)['state'] == 'Is a cat a mammal?'


async def test_an_image_a_tool_returned_and_one_in_a_response_go_as_assets(allow_model_requests: None):
    """Not a recording: `test_image_input` shows the API accepts such a request; this pins the asset order for a tool result and a response."""
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return answers(response={'type': 'noul', 'noul': 0.9})

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Take a photo.')]),
        ModelResponse(parts=[ToolCallPart('camera', {}, 'call-1')]),
        ModelRequest(
            parts=[ToolReturnPart('camera', ['A cat.', BinaryContent(b'tool', media_type='image/png')], 'call-1')]
        ),
        ModelResponse(parts=[FilePart(content=BinaryContent(b'reply', media_type='image/jpeg'))]),
    ]
    await Agent(mock_model(record), output_type=bool, instructions='Is it a cat?').run(
        'Is it a cat?', message_history=history
    )

    body, assets = multipart(seen[0].headers, seen[0].content)
    assert body['assets'] == snapshot(
        {'<image 1>': {'type': 'image', 'part': 'asset-0'}, '<image 2>': {'type': 'image', 'part': 'asset-1'}}
    )
    assert assets == [b'tool', b'reply']


async def test_file_understanding_describes_an_image_format_jev_does_not_read(allow_model_requests: None):
    """A PNG goes to Jev as an asset, while a GIF, which the API refuses, is described in its place.

    Not a recording: the API refuses a GIF, so there is no accepted request to record; this pins which image reaches it.
    """
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return answers(response={'type': 'noul', 'noul': 0.9})

    def describe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('A gif of a cat.')])

    agent = Agent(
        mock_model(record),
        output_type=bool,
        instructions='Is it a cat?',
        capabilities=[FileUnderstanding(fallback_subagent_model=FunctionModel(describe))],
    )
    await agent.run(
        ['Look:', BinaryContent(b'GIF89a', media_type='image/gif'), BinaryContent(b'png', media_type='image/png')]
    )

    body, assets = multipart(seen[0].headers, seen[0].content)
    assert assets == [b'png']
    assert 'A gif of a cat.' in json.dumps(body['state'])
    assert body['assets'] == snapshot({'<image 1>': {'type': 'image', 'part': 'asset-0'}})


async def test_decide_rejects_non_image_evidence_before_a_request(
    allow_model_requests: None, typesafe_model: TypeSafeModel, request_capture: RequestCapture
):
    """A direct `decide` call skips the history mapper, which refuses such a file before it gets here."""
    with pytest.raises(UserError, match=r'`request\.images` contains a non-image'):
        await typesafe_model.decide(
            DecisionRequest(
                state='Review <image 1>.',
                questions={'q': NoulQuestion()},
                images=(BinaryContent(b'%PDF', media_type='application/pdf'),),
            ),
            {},
        )

    assert request_capture.paths == []


async def test_non_image_file_in_prompt_rejected(allow_model_requests: None, typesafe_model: TypeSafeModel):
    agent = Agent(typesafe_model, output_type=bool, instructions='Is this fine?')
    with pytest.raises(UserError, match='A user prompt contains an unsupported file'):
        await agent.run(['look at this', BinaryContent(b'%PDF', media_type='application/pdf')])
