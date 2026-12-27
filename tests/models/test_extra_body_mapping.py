"""A string-keyed `Mapping` in the `extra_body` setting is sent as the equal `dict` is.

These mock the transport rather than replay a cassette: they are about what each adapter puts on the wire, and several
sites (a batch item, a WebSocket frame) send no request a cassette could match.
"""

from __future__ import annotations as _annotations

import base64
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

import httpx2
import pytest
from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.batch import BatchRequest
from pydantic_ai.settings import ModelSettings

from ..conftest import try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropicBedrock

    from pydantic_ai.images.google import GoogleImageGenerationModel
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.google_decisions import GoogleDecisionsModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.models.openrouter_decisions import OpenRouterDecisionsModel
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic, google-genai or openai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


@dataclass
class Wire:
    """An HTTP client and a WebSocket connection that record each request body and refuse it."""

    client: httpx2.AsyncClient = field(init=False)
    bodies: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    transports: list[str] = field(default_factory=list[str])

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.record('http', request.content)
        return httpx2.Response(400, json={'error': {'message': 'recorded', 'code': 400}})

    def record(self, transport: str, content: str | bytes) -> None:
        self.transports.append(transport)
        self.bodies.append(json.loads(content))

    async def send(self, data: str) -> None:
        self.record('websocket', data)
        raise ConnectionError('recorded')

    async def close(self, *args: object, **kwargs: object) -> None:
        pass


@pytest.fixture
async def wire(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Wire]:
    wire = Wire()

    async def connect(uri: str, **kwargs: object) -> Wire:
        return wire

    monkeypatch.setattr('openai.lib._websocket._WebSocketConnect', connect)
    # The SDK's platform header lookup can leave a `uname` process behind, which fails whichever test collects it.
    monkeypatch.setattr('openai._base_client.get_platform', lambda: 'Unknown')
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(wire.handle), timeout=60) as client:
        wire.client = client
        yield wire


Send = Callable[[Wire, ModelSettings], Awaitable[object]]

MESSAGES: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]

PROFILE: OpenAIModelProfile = {'openai_chat_thinking_summary_false_body': {'include_reasoning': False}}


class Decision(BaseModel):
    greeting: bool = Field(description='Is it a greeting?')


def anthropic_model(wire: Wire, model_name: str = 'claude-sonnet-4-5') -> AnthropicModel:
    return AnthropicModel(model_name, provider=AnthropicProvider(api_key='test', http_client=wire.client))


def openai_provider(wire: Wire) -> OpenAIProvider:
    return OpenAIProvider(api_key='test', http_client=wire.client)


async def run(model: Model, settings: ModelSettings) -> None:
    with suppress(ModelAPIError):
        await Agent(model).run('hi', model_settings=settings)


async def decide(model: Model, settings: ModelSettings) -> None:
    with suppress(ModelAPIError):
        await Agent(model, output_type=Decision).run('hi', model_settings=settings)


async def batch_encode(wire: Wire, model: Model, settings: ModelSettings) -> None:
    encoded = await model.batch_encode(BatchRequest(custom_id='item', messages=MESSAGES, model_settings=settings))
    wire.record('batch', encoded.body)


async def anthropic_batch(wire: Wire, settings: ModelSettings) -> None:
    await batch_encode(wire, anthropic_model(wire), settings)


async def anthropic_batch_sampling_rejected(wire: Wire, settings: ModelSettings) -> None:
    with pytest.warns(UserWarning, match='Sampling parameters'):
        await batch_encode(wire, anthropic_model(wire, 'claude-opus-4-7'), settings)


async def anthropic_sampling_rejected(wire: Wire, settings: ModelSettings) -> None:
    with pytest.warns(UserWarning, match='Sampling parameters'):
        await run(anthropic_model(wire, 'claude-opus-4-7'), settings)


async def bedrock_count_tokens(wire: Wire, settings: ModelSettings) -> None:
    pytest.importorskip('botocore')  # signs the request, and only the `bedrock` extras install it
    client = AsyncAnthropicBedrock(
        aws_access_key='test', aws_secret_key='test', aws_region='us-east-1', http_client=wire.client
    )
    model = AnthropicModel(
        'anthropic.claude-sonnet-4-5-20250929-v1:0', provider=AnthropicProvider(anthropic_client=client)
    )
    with suppress(ModelAPIError):
        await model.count_tokens(MESSAGES, settings, ModelRequestParameters())
    envelope = cast('dict[str, dict[str, str]]', wire.bodies.pop()['input'])
    wire.transports.pop()
    wire.record('bedrock', base64.b64decode(envelope['invokeModel']['body']))


async def openai_batch(wire: Wire, settings: ModelSettings) -> None:
    await batch_encode(wire, OpenAIResponsesModel('gpt-4.1-nano', provider=openai_provider(wire)), settings)


async def responses_websocket(wire: Wire, settings: ModelSettings) -> None:
    transport: OpenAIResponsesModelSettings = {'openai_transport': 'websocket'}
    model = OpenAIResponsesModel('gpt-4o', provider=openai_provider(wire), settings=transport)
    await run(model, settings)


async def chat_profile_fields(wire: Wire, settings: ModelSettings) -> None:
    model = OpenAIChatModel(
        'model',
        provider=openai_provider(wire),
        profile=PROFILE,
    )
    await run(model, {**settings, 'thinking_summary': False})


async def google_decisions(wire: Wire, settings: ModelSettings) -> None:
    provider = GoogleProvider(api_key='test', http_client=wire.client)
    await decide(GoogleDecisionsModel('gemini-decision-1', provider=provider), settings)


async def google_image(wire: Wire, settings: ModelSettings) -> None:
    provider = GoogleProvider(api_key='test', http_client=wire.client)
    with suppress(ModelAPIError):
        await GoogleImageGenerationModel('gemini-3.1-flash-image', provider=provider).generate(
            'hi', settings={'extra_body': settings.get('extra_body')}
        )


async def openrouter_decisions(wire: Wire, settings: ModelSettings) -> None:
    provider = OpenRouterProvider(api_key='test', http_client=wire.client)
    await decide(OpenRouterDecisionsModel('liquid/d1.2', provider=provider), settings)


@dataclass(frozen=True)
class Case:
    send: Send
    extra_body: dict[str, object] = field(default_factory=lambda: {'probe': 'value'})
    absent: tuple[str, ...] = ()
    added: dict[str, object] = field(default_factory=dict[str, object])
    """Fields the adapter sends next to `extra_body`, which the mapping mustn't replace."""
    transport: str = 'http'


CASES = {
    'anthropic-batch': Case(anthropic_batch, transport='batch'),
    'anthropic-batch-sampling': Case(
        anthropic_batch_sampling_rejected,
        extra_body={'probe': 'value', 'temperature': 0.5},
        absent=('temperature',),
        transport='batch',
    ),
    'anthropic-sampling': Case(
        anthropic_sampling_rejected, extra_body={'probe': 'value', 'temperature': 0.5}, absent=('temperature',)
    ),
    'bedrock-count-tokens': Case(bedrock_count_tokens, transport='bedrock'),
    'openai-batch': Case(openai_batch, transport='batch'),
    'responses-websocket': Case(responses_websocket, transport='websocket'),
    'responses-websocket-background': Case(responses_websocket, extra_body={'background': True}),
    'chat-profile-fields': Case(chat_profile_fields, added={'include_reasoning': False}),
    'google-decisions': Case(google_decisions),
    'google-image': Case(google_image),
    'openrouter-decisions': Case(openrouter_decisions),
}


@pytest.mark.parametrize('wrap', [dict, MappingProxyType])
@pytest.mark.parametrize('case', [pytest.param(case, id=name) for name, case in CASES.items()])
async def test_extra_body_is_sent(
    wire: Wire, case: Case, wrap: Callable[[dict[str, object]], Mapping[str, object]]
) -> None:
    source = dict(case.extra_body)

    await case.send(wire, {'extra_body': wrap(source)})

    assert wire.transports == [case.transport]
    body = wire.bodies[0]
    expected = {key: value for key, value in case.extra_body.items() if key not in case.absent} | case.added
    assert {key: body.get(key) for key in expected} == expected
    assert not body.keys() & set(case.absent)
    assert source == case.extra_body


@pytest.mark.parametrize('name', ['openai-batch', 'responses-websocket', 'google-decisions', 'openrouter-decisions'])
async def test_empty_mapping_is_accepted(wire: Wire, name: str) -> None:
    await CASES[name].send(wire, {'extra_body': MappingProxyType({})})

    assert wire.transports == [CASES[name].transport]


async def test_dict_with_a_non_string_key_is_still_sent(wire: Wire) -> None:
    # The setting's type refuses the key, but a `dict` carrying one has always been sent.
    await openai_batch(wire, {'extra_body': {1: 'value'}})

    assert wire.bodies[0]['1'] == 'value'


async def test_mapping_with_a_non_string_key_is_still_refused(wire: Wire) -> None:
    with pytest.raises(UserError, match='must be a mapping with string keys'):
        await openai_batch(wire, {'extra_body': MappingProxyType({1: 'value'})})


@pytest.mark.parametrize('wrap', [dict, MappingProxyType])
async def test_extra_body_from_the_model_overriding_thinking_summary_warns(
    wire: Wire, wrap: Callable[[dict[str, object]], Mapping[str, object]]
) -> None:
    model = OpenAIChatModel(
        'model',
        provider=openai_provider(wire),
        profile=PROFILE,
        settings={'extra_body': wrap({'include_reasoning': True})},
    )

    with pytest.warns(
        UserWarning, match='`extra_body` from the model.* takes precedence over `thinking_summary=False`'
    ):
        await run(model, {'thinking_summary': False})

    assert wire.bodies[0]['include_reasoning'] is True
