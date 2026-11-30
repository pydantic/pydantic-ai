"""Tests for `XaiModel` sending a prompt-cache routing key as `x-grok-conv-id` gRPC metadata.

The xAI SDK sets gRPC metadata per client only, so `XaiModel` wraps the SDK's private `Chat._stub`. These tests run the
real SDK `Chat` against a recording stub, so they fail if a new `xai-sdk` stops sending requests through `Chat._stub`.
"""

from __future__ import annotations as _annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import WebSearchTool

from ...conftest import try_import
from ..mock_xai import MockXai, create_response, create_stream_chunk

with try_import() as imports_successful:
    import xai_sdk
    from xai_sdk import AsyncClient
    from xai_sdk.proto import chat_pb2

    from pydantic_ai.models.xai import (
        XaiModel,
        XaiModelSettings,
        _send_prompt_cache_key,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.xai import XaiProvider


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='xai_sdk not installed'),
]

MODEL_NAME = 'grok-4-fast-non-reasoning'
CONV_ID = 'x-grok-conv-id'


@dataclass
class RecordingStub:
    """A gRPC chat stub that records the metadata of each call `Chat.sample()` and `Chat.stream()` make."""

    metadata: list[tuple[tuple[str, str], ...] | None] = field(default_factory=list[tuple[tuple[str, str], ...] | None])

    async def GetCompletion(
        self, request: chat_pb2.GetCompletionsRequest, *, metadata: tuple[tuple[str, str], ...] | None = None
    ) -> chat_pb2.GetChatCompletionResponse:
        self.metadata.append(metadata)
        return create_response(content='ok').proto

    def GetCompletionChunk(
        self, request: chat_pb2.GetCompletionsRequest, *, metadata: tuple[tuple[str, str], ...] | None = None
    ) -> AsyncIterator[chat_pb2.GetChatCompletionChunk]:
        self.metadata.append(metadata)

        async def chunks() -> AsyncIterator[chat_pb2.GetChatCompletionChunk]:
            yield create_stream_chunk(content='ok', finish_reason='stop').proto

        return chunks()

    def CompactContext(self, request: Any) -> str:
        return 'compacted'

    def keys(self) -> list[str | None]:
        """The `x-grok-conv-id` each call sent, or `None` when it sent none."""
        return [dict(metadata or ()).get(CONV_ID) for metadata in self.metadata]


def recording_model(provider: XaiProvider | None = None) -> tuple[XaiModel, RecordingStub]:
    """An `XaiModel` on a real `xai_sdk.AsyncClient` whose chat stub records calls instead of sending them."""
    provider = provider or XaiProvider(api_key='test-key')
    stub = RecordingStub()
    provider.client.chat._stub = cast(Any, stub)  # pyright: ignore[reportPrivateUsage]
    return XaiModel(MODEL_NAME, provider=provider), stub


def lookup(city: str) -> str:
    """Look up a city."""
    return city  # pragma: no cover


async def test_agent_conversations_share_a_derived_key(allow_model_requests: None):
    """Every conversation of an agent sends the same key, derived from its static instructions and tools."""
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.', tools=[lookup])

    first = await agent.run('Paris?')
    await agent.run('More', message_history=first.all_messages())
    await agent.run('Rome?')

    assert stub.metadata == [((CONV_ID, stub.keys()[0]),)] * 3
    assert re.fullmatch(r'pai-[0-9a-f]{16}', stub.keys()[0] or '')


async def test_derived_key_differs_between_agents(allow_model_requests: None):
    model, stub = recording_model()

    await Agent(model, instructions='You are a travel agent.').run('Paris?')
    await Agent(model, instructions='You are a chef.').run('Pasta?')
    await Agent(model, instructions='You are a travel agent.', tools=[lookup]).run('Paris?')
    await Agent(model, capabilities=[NativeTool(WebSearchTool())]).run('News?')
    await Agent(model, instructions='You are a travel agent.').run('Rome?')

    keys = stub.keys()
    assert None not in keys
    assert len({*keys[:4]}) == 4
    assert keys[4] == keys[0]


async def test_dynamic_instructions_dont_change_the_key(allow_model_requests: None):
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.', deps_type=str)

    @agent.instructions
    def user_name(ctx: RunContext[str]) -> str:
        return f'The user is {ctx.deps}.'

    await agent.run('Paris?', deps='Ann')
    await agent.run('Paris?', deps='Bob')

    assert stub.keys()[0] is not None
    assert stub.keys()[0] == stub.keys()[1]


async def test_streaming_sends_the_key(allow_model_requests: None):
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.')

    async with agent.run_stream('Paris?') as result:
        assert await result.get_output() == 'ok'
    await agent.run('Paris?')

    assert stub.keys()[0] is not None
    assert stub.keys()[0] == stub.keys()[1]


async def test_no_key_without_instructions_or_tools(allow_model_requests: None):
    """Requests with nothing in common don't share a key."""
    model, stub = recording_model()

    await Agent(model).run('Paris?')

    assert stub.metadata == [None]


async def test_user_set_key_wins(allow_model_requests: None):
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.')

    await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))
    await Agent(model).run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert stub.keys() == ['tenant-a', 'tenant-a']


async def test_key_disabled(allow_model_requests: None):
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.')

    await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key=False))

    assert stub.metadata == [None]


async def test_provider_conversation_metadata_wins(allow_model_requests: None):
    """An `x-grok-conv-id` the provider's client already sends isn't joined by a derived one."""
    model, stub = recording_model(XaiProvider(api_key='test-key', metadata=(('X-Grok-Conv-Id', 'mine'),)))

    await Agent(model, instructions='You are a travel agent.').run('Paris?')

    assert stub.metadata == [None]


async def test_other_provider_metadata_keeps_the_derived_key(allow_model_requests: None):
    model, stub = recording_model(XaiProvider(api_key='test-key', metadata=(('x-team', 'search'),)))

    await Agent(model, instructions='You are a travel agent.').run('Paris?')

    assert stub.keys()[0] is not None


async def test_no_derived_key_for_a_preconfigured_client(allow_model_requests: None):
    """A pre-configured `xai_client` may send its own `x-grok-conv-id`, which Pydantic AI can't see."""
    client = AsyncClient(api_key='test-key')
    stub = RecordingStub()
    client.chat._stub = cast(Any, stub)  # pyright: ignore[reportPrivateUsage]
    model = XaiModel(MODEL_NAME, provider=XaiProvider(xai_client=client))
    agent = Agent(model, instructions='You are a travel agent.')

    await agent.run('Paris?')
    await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert stub.keys() == [None, 'tenant-a']


async def test_other_stub_calls_pass_through(allow_model_requests: None):
    """The wrapped stub forwards the calls it doesn't add metadata to."""
    model, _ = recording_model()
    chat = model.client.chat.create(model=MODEL_NAME)

    _send_prompt_cache_key(chat, 'key', explicit=True)
    wrapped_stub: Any = chat._stub  # pyright: ignore[reportPrivateUsage]
    assert wrapped_stub.CompactContext(None) == 'compacted'


@pytest.mark.parametrize('version', ['2.0.0', '1.20.3', 'dev'])
async def test_unsupported_sdk_version_falls_back(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch, version: str
):
    """On an `xai-sdk` the stub wasn't checked against, requests go out without the key."""
    monkeypatch.setattr(xai_sdk, '__version__', version)
    model, stub = recording_model()
    agent = Agent(model, instructions='You are a travel agent.')

    await agent.run('Paris?')
    with pytest.warns(UserWarning, match='`xai_prompt_cache_key` was not sent'):
        result = await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))

    assert result.output == 'ok'
    assert stub.metadata == [None, None]


async def test_unexpected_chat_shape_falls_back(allow_model_requests: None):
    """A chat without the stub calls the SDK used to make sends no key, and warns only when the user set one."""
    client = MockXai.create_mock([create_response(content='ok'), create_response(content='ok')])
    agent = Agent(XaiModel(MODEL_NAME, provider=XaiProvider(xai_client=client)), instructions='You are a travel agent.')

    with pytest.warns(UserWarning, match='`xai_prompt_cache_key` was not sent'):
        result = await agent.run('Paris?', model_settings=XaiModelSettings(xai_prompt_cache_key='tenant-a'))
    assert result.output == 'ok'
    assert (await agent.run('Paris?')).output == 'ok'
