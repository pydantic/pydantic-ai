"""Tests for Anthropic's `server_timeout` stop reason mapping to `'length'`."""

from __future__ import annotations as _annotations

import pytest

from pydantic_ai.messages import ModelRequest, TextPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from ...conftest import try_import
from ..mock_anthropic import MockAnthropic

with try_import() as imports_successful:
    from anthropic.types.beta import (
        BetaMessage,
        BetaMessageDeltaUsage,
        BetaRawContentBlockDeltaEvent,
        BetaRawContentBlockStartEvent,
        BetaRawContentBlockStopEvent,
        BetaRawMessageDeltaEvent,
        BetaRawMessageStartEvent,
        BetaRawMessageStopEvent,
        BetaRawMessageStreamEvent,
        BetaTextBlock,
        BetaTextDelta,
        BetaUsage,
    )
    from anthropic.types.beta.beta_raw_message_delta_event import Delta

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    MockRawMessageStreamEvent = BetaRawMessageStreamEvent | Exception

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.anyio,
]


async def test_anthropic_server_timeout_maps_to_length(allow_model_requests: None):
    """Resumable Messages' `server_timeout` stop reason maps to `'length'` while keeping complete blocks."""
    mock_client = MockAnthropic.create_mock(
        BetaMessage.model_construct(
            id='msg_server_timeout',
            content=[BetaTextBlock(text='partial answer', type='text')],
            model='claude-sonnet-4-5',
            role='assistant',
            stop_reason='server_timeout',
            stop_sequence=None,
            type='message',
            usage=BetaUsage(input_tokens=8, output_tokens=4),
        )
    )
    m = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=mock_client))

    response = await m.request(
        [ModelRequest(parts=[UserPromptPart(content='hello')])],
        {},
        ModelRequestParameters(),
    )

    assert response.finish_reason == 'length'
    assert response.provider_details == {'finish_reason': 'server_timeout'}
    assert response.parts == [TextPart(content='partial answer')]


async def test_anthropic_server_timeout_maps_to_length_streaming(allow_model_requests: None):
    """Streaming `server_timeout` maps to `'length'` and preserves streamed text."""
    delta = Delta.model_construct(stop_reason='server_timeout', stop_sequence=None, stop_details=None, container=None)
    stream: list[MockRawMessageStreamEvent] = [
        BetaRawMessageStartEvent(
            type='message_start',
            message=BetaMessage(
                id='msg_server_timeout_stream',
                content=[],
                model='claude-sonnet-4-5',
                role='assistant',
                stop_reason=None,
                type='message',
                usage=BetaUsage(input_tokens=8, output_tokens=0),
            ),
        ),
        BetaRawContentBlockStartEvent(
            type='content_block_start', index=0, content_block=BetaTextBlock(type='text', text='')
        ),
        BetaRawContentBlockDeltaEvent(
            type='content_block_delta', index=0, delta=BetaTextDelta(type='text_delta', text='partial answer')
        ),
        BetaRawContentBlockStopEvent(type='content_block_stop', index=0),
        BetaRawMessageDeltaEvent(
            type='message_delta', delta=delta, usage=BetaMessageDeltaUsage(input_tokens=8, output_tokens=4)
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=mock_client))

    async with m.request_stream(
        [ModelRequest(parts=[UserPromptPart(content='hello')])],
        {},
        ModelRequestParameters(),
    ) as streamed:
        async for _ in streamed:
            pass
        response = streamed.get()

    assert response.finish_reason == 'length'
    assert response.provider_details == {'finish_reason': 'server_timeout'}
    assert response.parts == [TextPart(content='partial answer')]
