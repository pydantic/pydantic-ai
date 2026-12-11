"""Tests for `XaiModel` sending a prompt-cache routing key as `x-grok-conv-id` gRPC metadata.

The xAI SDK sets gRPC metadata per client only, so `XaiProvider` builds a client per key. These tests build real
`xai_sdk.AsyncClient`s whose chat stub records the metadata of the client each request went out on.

These are not VCR tests: xAI is gRPC, and the key exists only as per-client gRPC metadata that the SDK's
`AsyncClient` can't be made to send over HTTP, so a recording could never contain it. It can only be observed by
replacing the client, the same reason `tests/models/mock_xai.py` gives for not using VCR.
"""

from __future__ import annotations as _annotations

import gc
import re
import weakref
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from typing_extensions import TypedDict, Unpack

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers import Provider
from pydantic_ai.tools import ToolDefinition

from ...conftest import try_import
from ..mock_xai import create_response, create_stream_chunk

with try_import() as imports_successful:
    from xai_sdk import AsyncClient
    from xai_sdk.proto import chat_pb2

    import pydantic_ai.providers.xai as xai_provider_module
    from pydantic_ai.models.xai import XaiModel, XaiModelSettings
    from pydantic_ai.providers.xai import XaiProvider


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='xai_sdk not installed'),
]

MODEL_NAME = 'grok-4-fast-non-reasoning'
CONV_ID = 'x-grok-conv-id'

Metadata = tuple[tuple[str, str], ...]


class ClientKwargs(TypedDict, total=False):
    """The arguments `XaiProvider` passes to `xai_sdk.AsyncClient`."""

    api_key: str
    api_host: str
    timeout: float
    metadata: Metadata


@dataclass
class RecordingStub:
    """A gRPC chat stub that records, for each call `Chat.sample()` and `Chat.stream()` make, its client's metadata."""

    client_metadata: Metadata
    sent: list[Metadata]

    async def GetCompletion(self, request: chat_pb2.GetCompletionsRequest) -> chat_pb2.GetChatCompletionResponse:
        self.sent.append(self.client_metadata)
        return create_response(content='ok').proto

    def GetCompletionChunk(
        self, request: chat_pb2.GetCompletionsRequest
    ) -> AsyncIterator[chat_pb2.GetChatCompletionChunk]:
        self.sent.append(self.client_metadata)

        async def chunks() -> AsyncIterator[chat_pb2.GetChatCompletionChunk]:
            yield create_stream_chunk(content='ok', finish_reason='stop').proto

        return chunks()


def recording_client(sent: list[Metadata], created: list[ClientKwargs], **kwargs: Unpack[ClientKwargs]) -> AsyncClient:
    """A real `xai_sdk.AsyncClient` whose chat stub records the client's metadata instead of sending requests."""
    created.append(kwargs)
    client = AsyncClient(**kwargs)
    client.chat._stub = RecordingStub(kwargs.get('metadata') or (), sent)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    return client


@dataclass
class Clients:
    """The arguments of each client `XaiProvider` built, and the metadata of the client each request went out on."""

    created: list[ClientKwargs]
    sent: list[Metadata]
    built: list[weakref.ref[AsyncClient]] = field(default_factory=lambda: [])

    def build(self, **kwargs: Unpack[ClientKwargs]) -> AsyncClient:
        client = recording_client(self.sent, self.created, **kwargs)
        self.built.append(weakref.ref(client))
        return client

    def keys(self) -> list[str | None]:
        """The `x-grok-conv-id` each request sent, or `None` when it sent none."""
        return [dict(metadata).get(CONV_ID) for metadata in self.sent]


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    """Replace `XaiProvider`'s `AsyncClient` with one that records the gRPC metadata of each request.

    Not a VCR test: xAI is gRPC, and the conversation key exists only as per-client gRPC metadata that the SDK
    `AsyncClient` can't be made to send over HTTP, so it can only be observed by replacing the client (the same
    reason `tests/models/mock_xai.py` gives).
    """
    clients = Clients(created=[], sent=[])
    monkeypatch.setattr(xai_provider_module, 'AsyncClient', clients.build)
    return clients


def model(provider: XaiProvider | None = None) -> XaiModel:
    return XaiModel(MODEL_NAME, provider=provider or XaiProvider(api_key='test-key'))


def lookup(city: str) -> str:
    """Look up a city."""
    return city  # pragma: no cover


async def test_agent_conversations_share_a_derived_key(allow_model_requests: None, clients: Clients):
    """Every conversation of an agent sends the same key, derived from its static instructions and tools."""
    agent = Agent(model(), instructions='You are a travel agent.', tools=[lookup])

    first = await agent.run('Paris?')
    await agent.run('More', message_history=first.all_messages())
    await agent.run('Rome?')

    key = clients.keys()[0]
    assert re.fullmatch(r'pai-[0-9a-f]{16}', key or '')
    assert clients.sent == [((CONV_ID, key),)] * 3
    # One client for the key; the provider's own client isn't needed.
    assert clients.created == [{'api_key': 'test-key', 'metadata': ((CONV_ID, key),)}]


async def test_derived_key_differs_between_agents(allow_model_requests: None, clients: Clients):
    xai_model = model()

    await Agent(xai_model, instructions='You are a travel agent.').run('Paris?')
    await Agent(xai_model, instructions='You are a chef.').run('Pasta?')
    await Agent(xai_model, instructions='You are a travel agent.', tools=[lookup]).run('Paris?')
    await Agent(xai_model, capabilities=[NativeTool(WebSearchTool())]).run('News?')
    await Agent(xai_model, instructions='You are a travel agent.').run('Rome?')

    keys = clients.keys()
    assert None not in keys
    assert len({*keys[:4]}) == 4
    assert keys[4] == keys[0]


async def test_direct_request_derives_the_key_from_its_instructions(allow_model_requests: None, clients: Clients):
    """Without `instruction_parts`, as in a direct `model.request()`, the key comes from `ModelRequest.instructions`."""
    xai_model = model()

    for instructions in ('You are a travel agent.', 'You are a chef.', 'You are a travel agent.'):
        request = ModelRequest(parts=[UserPromptPart('Paris?')], instructions=instructions)
        await xai_model.request([request], None, ModelRequestParameters())

    keys = clients.keys()
    assert None not in keys
    assert keys[0] != keys[1]
    assert keys[0] == keys[2]


async def test_system_prompt_alone_derives_a_key(allow_model_requests: None, clients: Clients):
    """The static system prompt of the conversation's first request is part of the key, also when continuing."""
    xai_model = model()
    agent = Agent(xai_model, system_prompt='You are a travel agent.')

    first = await agent.run('Paris?')
    await agent.run('More', message_history=first.all_messages())
    await Agent(xai_model, system_prompt='You are a chef.').run('Pasta?')

    keys = clients.keys()
    assert keys[0] is not None
    assert keys[1] == keys[0]
    assert keys[2] is not None and keys[2] != keys[0]


async def test_dynamic_prompts_dont_change_the_key(allow_model_requests: None, clients: Clients):
    agent = Agent(model(), instructions='You are a travel agent.', deps_type=str)

    @agent.instructions
    def user_name(ctx: RunContext[str]) -> str:
        return f'The user is {ctx.deps}.'

    @agent.system_prompt(dynamic=True)
    def user_city(ctx: RunContext[str]) -> str:
        return f'{ctx.deps} lives in Paris.'

    await agent.run('Paris?', deps='Ann')
    await agent.run('Paris?', deps='Bob')

    assert clients.keys()[0] is not None
    assert clients.keys()[0] == clients.keys()[1]


async def test_streaming_sends_the_key(allow_model_requests: None, clients: Clients):
    agent = Agent(model(), instructions='You are a travel agent.')

    async with agent.run_stream('Paris?') as result:
        assert await result.get_output() == 'ok'
    await agent.run('Paris?')

    assert clients.keys()[0] is not None
    assert clients.keys()[0] == clients.keys()[1]


async def test_no_key_without_a_static_prefix(allow_model_requests: None, clients: Clients):
    """Requests with nothing in common don't share a key, and go out on the provider's own client."""
    agent = Agent(model(), deps_type=str)

    @agent.system_prompt(dynamic=True)
    def user_name(ctx: RunContext[str]) -> str:
        return f'The user is {ctx.deps}.'

    await agent.run('Paris?', deps='Ann')

    assert clients.sent == [()]
    assert clients.created == [{'api_key': 'test-key'}]


async def test_user_set_key_wins(allow_model_requests: None, clients: Clients):
    xai_model = model()

    await Agent(xai_model, instructions='You are a travel agent.').run(
        'Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a')
    )
    await Agent(xai_model).run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert clients.keys() == ['tenant-a', 'tenant-a']
    assert len(clients.created) == 1


async def test_key_disabled(allow_model_requests: None, clients: Clients):
    agent = Agent(model(), instructions='You are a travel agent.')

    await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key=False))

    assert clients.sent == [()]


async def test_empty_key_raises(allow_model_requests: None, clients: Clients):
    agent = Agent(model(), instructions='You are a travel agent.')

    with pytest.raises(UserError, match="`xai_prompt_cache_key` can't be empty"):
        await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key=''))

    assert clients.sent == []


async def test_provider_conversation_metadata_wins_over_a_derived_key(allow_model_requests: None, clients: Clients):
    """An `x-grok-conv-id` the provider's client already sends isn't replaced by a derived key, but is by one set."""
    agent = Agent(
        model(XaiProvider(api_key='test-key', metadata=(('x-team', 'search'), ('X-Grok-Conv-Id', 'mine')))),
        instructions='You are a travel agent.',
    )

    await agent.run('Paris?')
    await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert clients.sent == [
        (('x-team', 'search'), ('X-Grok-Conv-Id', 'mine')),
        (('x-team', 'search'), (CONV_ID, 'tenant-a')),
    ]


async def test_keyed_client_keeps_the_provider_settings(allow_model_requests: None, clients: Clients):
    provider = XaiProvider(api_key='test-key', api_host='xai.example.com', timeout=30, metadata=(('x-team', 'search'),))

    await Agent(model(provider), instructions='You are a travel agent.').run('Paris?')

    key = clients.keys()[0]
    assert key is not None
    assert clients.created == [
        {
            'api_key': 'test-key',
            'api_host': 'xai.example.com',
            'timeout': 30,
            'metadata': (('x-team', 'search'), (CONV_ID, key)),
        }
    ]


async def test_preconfigured_client_sends_no_key(allow_model_requests: None):
    """A pre-configured `xai_client`'s settings, its own `x-grok-conv-id` included, can't be copied to a client."""
    sent: list[Metadata] = []
    agent = Agent(
        model(XaiProvider(xai_client=recording_client(sent, [], api_key='test-key'))),
        instructions='You are a travel agent.',
    )

    await agent.run('Paris?')
    with pytest.warns(UserWarning, match='`xai_prompt_cache_key` was not sent'):
        result = await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert result.output == 'ok'
    assert sent == [(), ()]


class OtherProvider(Provider['AsyncClient']):
    """A provider for `XaiModel` other than `XaiProvider`."""

    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return 'other'

    @property
    def base_url(self) -> str:
        return 'https://api.x.ai/v1'

    @property
    def client(self) -> AsyncClient:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        return None


async def test_other_provider_sends_no_key(allow_model_requests: None):
    """A provider other than `XaiProvider` can't build a keyed client either."""
    sent: list[Metadata] = []
    agent = Agent(
        XaiModel(MODEL_NAME, provider=OtherProvider(recording_client(sent, [], api_key='test-key'))),
        instructions='You are a travel agent.',
    )

    await agent.run('Paris?')
    with pytest.warns(UserWarning, match='`xai_prompt_cache_key` was not sent'):
        await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert sent == [(), ()]


async def test_keyed_clients_are_reused_and_evicted(
    allow_model_requests: None, clients: Clients, monkeypatch: pytest.MonkeyPatch
):
    """The provider keeps clients for the most recently used keys; an evicted one is released, not closed.

    Not a VCR test, for the reason `clients` gives.
    """
    monkeypatch.setattr(xai_provider_module, '_MAX_CACHE_KEY_CLIENTS', 2)
    agent = Agent(model(), instructions='You are a travel agent.')

    for key in ['a', 'b', 'a', 'c']:
        await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key=key))

    # `a` was reused, so `b` was the least recently used key when `c` needed a client.
    assert [kwargs.get('metadata') for kwargs in clients.created] == [((CONV_ID, key),) for key in 'abc']
    assert clients.keys() == ['a', 'b', 'a', 'c']
    gc.collect()
    a, b, c = (ref() for ref in clients.built)
    assert b is None
    assert a is not None
    stub = a.chat._stub  # pyright: ignore[reportPrivateUsage]
    assert isinstance(stub, RecordingStub)
    assert stub.client_metadata == ((CONV_ID, 'a'),)
    assert c is not None


async def test_provider_subclass_overriding_client_sends_no_key(allow_model_requests: None):
    """A subclass that overrides `client` (e.g. to route through a gateway) is used as is, not bypassed."""
    sent: list[Metadata] = []
    gateway = recording_client(sent, [], api_key='gateway-key')

    class GatewayProvider(XaiProvider):
        @property
        def client(self) -> AsyncClient:
            return gateway

    agent = Agent(model(GatewayProvider(api_key='test-key')), instructions='You are a travel agent.')

    await agent.run('Paris?')
    with pytest.warns(UserWarning, match='`xai_prompt_cache_key` was not sent'):
        await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert sent == [(), ()]


async def test_external_tools_dont_change_the_key(allow_model_requests: None, clients: Clients):
    """Caller-supplied (`kind='external'`) tools, e.g. AG-UI frontend tools, can't vary the key."""
    xai_model = model()

    for description in ('First.', 'Second.'):
        parameters = ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='frontend', description=description, kind='external'),
                ToolDefinition(name='lookup', description='Look up a city.'),
            ]
        )
        request = ModelRequest(parts=[UserPromptPart('Paris?')], instructions='You are a travel agent.')
        await xai_model.request([request], None, parameters)

    keys = clients.keys()
    assert keys[0] is not None
    assert keys[0] == keys[1]
    assert len(clients.created) == 1
