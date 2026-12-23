"""Tests for Anthropic thinking-block binding and stale-block recovery."""

from __future__ import annotations

import base64
import json
import warnings
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import httpx2
import pytest
from opentelemetry import trace

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelHTTPError,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    ModelSettingsDeltaPart,
    ThinkingPart,
    UsageLimits,
)
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessagesTypeAdapter, sanitize_messages
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.profiles.anthropic import AnthropicEffort

from ..._inline_snapshot import snapshot
from ...conftest import IsInt, RequestCapture, message, retrying_client, try_import
from ..conftest import AnthropicModelFactory
from ..test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs, mock_anthropic_client

if TYPE_CHECKING:
    from logfire.testing import CaptureLogfire

with try_import() as anthropic_imports_successful:
    from anthropic import (
        APIStatusError,
        AsyncAnthropic,
        AsyncAnthropicBedrock,
        AsyncAnthropicBedrockMantle,
        AsyncAnthropicFoundry,
        AsyncAnthropicVertex,
        Omit,
        omit as OMIT,
    )
    from anthropic.types.beta import (
        BetaInputTransformation,
        BetaMessage,
        BetaMessageDeltaUsage,
        BetaMessageTokensCount,
        BetaRawContentBlockStartEvent,
        BetaRawContentBlockStopEvent,
        BetaRawMessageDeltaEvent,
        BetaRawMessageStartEvent,
        BetaRawMessageStopEvent,
        BetaRawMessageStreamEvent,
        BetaTextBlock,
        BetaThinkingDroppedInputTransformation,
        BetaUsage,
    )
    from anthropic.types.beta.beta_raw_message_delta_event import Delta

    from pydantic_ai.models.anthropic import (
        AnthropicModel,
        AnthropicModelSettings,
        AnthropicStaleThinkingBlockWarning,
    )
    from pydantic_ai.providers.anthropic import AnthropicProvider

if not anthropic_imports_successful():  # pragma: lax no cover
    AsyncAnthropicBedrock = AsyncAnthropicBedrockMantle = AsyncAnthropicVertex = AsyncAnthropicFoundry = None

pytestmark = [
    pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]

_THINKING_BINDING_BETA = 'thinking-binding-controls-2026-08-01'


def sent_betas(mock_client: AsyncAnthropic) -> list[str]:
    """The `betas` the model sent, as a list — an empty set reaches the SDK as `OMIT`, not `[]`."""
    betas: list[str] | Omit = get_mock_chat_completion_kwargs(mock_client)[0].get('betas', OMIT)
    return [] if isinstance(betas, Omit) else betas


_STALE_THINKING_BLOCK_MESSAGE = (
    'messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a '
    'different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` '
    'to "drop_block". The `system` prompt differs from the one this block was created with.'
)


def stale_thinking_block_error(*, bedrock: bool = False) -> APIStatusError:
    """Anthropic's rejection of a replayed thinking block, verbatim from a live 400.

    Bedrock returns the message at the top level of the body rather than in an `error` object.
    """
    body: dict[str, object] = (
        {'message': _STALE_THINKING_BLOCK_MESSAGE}
        if bedrock
        else {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': _STALE_THINKING_BLOCK_MESSAGE}}
    )
    return APIStatusError(
        'stale thinking block',
        response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
        body=body,
    )


def recovered_thinking_history() -> list[ModelMessage]:
    """History after Anthropic has dropped a stale thinking block once."""
    return [
        ModelRequest.user_text_prompt('First turn'),
        ModelResponse(
            parts=[ThinkingPart(content='reasoning', signature='signature', provider_name='anthropic')],
            provider_name='anthropic',
            provider_details={
                'input_transformations': [
                    {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
                ]
            },
            metadata={'__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}},
        ),
        ModelRequest.user_text_prompt('Third turn'),
    ]


def test_anthropic_recovery_signals_survive_model_messages_json_round_trip() -> None:
    """Canonical storage preserves both the inference and count-only recovery carriers."""
    history = recovered_thinking_history()
    request = message(history, ModelRequest, index=-1)
    request.metadata = {'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}}

    loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))

    assert loaded == history
    assert message(loaded, ModelResponse, index=1).provider_details == snapshot(
        {
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ]
        }
    )
    assert message(loaded, ModelRequest, index=-1).metadata == snapshot(
        {'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}}
    )


async def test_anthropic_inference_recovery_survives_serialized_agent_history(allow_model_requests: None) -> None:
    """Canonical replay drives inference recovery after Agent request normalization."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    history = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(recovered_thinking_history()))

    await Agent(model).run('Fourth turn', message_history=history)

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


async def test_anthropic_sanitized_client_history_keeps_sending_the_drop(
    allow_model_requests: None,
):
    """`sanitize_messages` strips the reserved mark but keeps `provider_details`, and later requests read that report back.

    So history the application sanitizes itself keeps sending `drop_block` with no later rejected
    request, even though the mark that only Pydantic AI could set is gone.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    history = recovered_thinking_history()
    response = message(history, ModelResponse, index=1)
    response.metadata = {'client_key': 'kept', '__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}}
    with pytest.warns(UserWarning, match='Framework-reserved'):
        sanitized = sanitize_messages(history)
    sanitized_response = message(sanitized, ModelResponse, index=1)
    assert sanitized_response.metadata == {'client_key': 'kept'}
    assert sanitized_response.provider_details == snapshot(
        {
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ]
        }
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(model).run('Fourth turn', message_history=sanitized)

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


async def test_anthropic_trusted_mark_sends_the_drop_when_provider_details_is_malformed(
    allow_model_requests: None,
):
    """The reserved mark alone sends the drop when `provider_details` carries no usable report."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    history = recovered_thinking_history()
    response = message(history, ModelResponse, index=1)
    response.provider_details = {'input_transformations': 1}
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(model).run('Fourth turn', message_history=history)

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


async def test_anthropic_malformed_input_transformations_without_a_mark_sends_no_drop(
    allow_model_requests: None,
):
    """A malformed `input_transformations` value with no mark is ignored: the run succeeds and no drop is sent."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    history = recovered_thinking_history()
    response = message(history, ModelResponse, index=1)
    response.provider_details = {'input_transformations': 1}
    response.metadata = None
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(model).run('Fourth turn', message_history=history)

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request.get('extra_body') is None
    assert _THINKING_BINDING_BETA not in sent_betas(mock_client)


@pytest.mark.parametrize('model_name', ['claude-fable-5-1', 'claude-fable-5'])
@pytest.mark.parametrize('settings', [None, ModelSettings(thinking='high')])
async def test_anthropic_sends_no_block_binding_by_default(
    allow_model_requests: None, model_name: str, settings: ModelSettings | None
):
    """No request asks for a binding behavior, so Anthropic's account default stands.

    An account created before 2026-08-31 has the mismatch recorded but not acted on, and keeps
    replaying its reasoning. Asking for `drop_block` up front would take that away from it.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    m = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(m, model_settings=settings).run('What is 2+2?')

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    thinking = kwargs['thinking']
    assert thinking is OMIT or 'block_binding' not in thinking
    assert kwargs.get('extra_body') is None
    assert _THINKING_BINDING_BETA not in sent_betas(mock_client)


@pytest.mark.parametrize('bedrock', [pytest.param(False, id='anthropic'), pytest.param(True, id='bedrock')])
@pytest.mark.parametrize(
    'model_name', ['claude-fable-5-1', 'claude-opus-5-6', 'claude-sonnet-5-6', 'claude-sonnet-5-5', 'claude-haiku-5-5']
)
async def test_anthropic_retries_a_stale_thinking_block_with_drop_block(
    allow_model_requests: None, model_name: str, bedrock: bool
):
    """A rejected replay is retried once asking Anthropic to drop the block, and the run continues.

    The retried `thinking` object rides in `extra_body`, typed `adaptive` when the request had no `thinking` setting.
    Claude Sonnet 5.5 and Haiku 5.5 reject a `thinking` object without a `type`; Haiku 5.5's adaptive default was
    verified live with effort `high` and no `thinking` parameter, and the response included thinking tokens.
    """
    mock_client = MockAnthropic.create_mock(
        [
            stale_thinking_block_error(bedrock=bedrock),
            completion_message(
                [BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1)
            ),
        ]
    )
    m = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
        result = await Agent(m).run('What is 2+2?')

    assert result.output == '4'
    first, retried = get_mock_chat_completion_kwargs(mock_client)
    assert first.get('extra_body') is None
    assert retried['thinking'] is OMIT
    assert retried['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in retried['betas']


async def test_anthropic_retries_a_stale_thinking_block_streamed(allow_model_requests: None):
    """The retry covers streamed requests too: the SDK raises the 400 out of `create()`, before any event."""
    mock_client = MockAnthropic.create_stream_mock(
        [
            stale_thinking_block_error(),
            dropped_thinking_stream(start_transformation=dropped_thinking_transformation()),
        ]
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
        async with Agent(m).run_stream('What is 2+2?') as result:
            assert await result.get_output() == '4'

    first, retried = get_mock_chat_completion_kwargs(mock_client)
    assert first.get('extra_body') is None
    assert retried['thinking'] is OMIT
    assert retried['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in retried['betas']


async def test_anthropic_keeps_dropping_stale_thinking_blocks_for_the_rest_of_the_session(
    allow_model_requests: None,
):
    """A later turn carrying the recovery response must not pay for another rejected request."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='6', type='text')], usage=BetaUsage(input_tokens=12, output_tokens=1))
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await model.request(recovered_thinking_history(), None, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


async def test_anthropic_stops_dropping_stale_thinking_blocks_under_between_tools(allow_model_requests: None):
    """`between_tools` thinking can't carry `block_binding`, so a recovered history sends it unchanged."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='6', type='text')], usage=BetaUsage(input_tokens=12, output_tokens=1))
    )
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=mock_client))
    settings = AnthropicModelSettings(anthropic_thinking={'type': 'between_tools'})

    await model.request(recovered_thinking_history(), settings, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['thinking'] == snapshot({'type': 'between_tools'})
    assert request.get('extra_body') is None


async def test_anthropic_keeps_dropping_stale_thinking_blocks_for_the_rest_of_a_streamed_session(
    allow_model_requests: None,
):
    """History-scoped recovery has the same first-attempt behavior for streaming."""
    mock_client = MockAnthropic.create_stream_mock(dropped_thinking_stream())
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    async with model.request_stream(recovered_thinking_history(), None, ModelRequestParameters()) as response:
        async for _ in response:
            pass

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


async def test_anthropic_count_tokens_retries_a_stale_thinking_block(allow_model_requests: None):
    """Token counting runs the same prefix check, so it needs the same one-retry recovery."""
    mock_client = MockAnthropic.create_mock(
        completion_message(
            [BetaTextBlock(text='unused', type='text')], usage=BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    requests: list[dict[str, Any]] = []

    async def count_tokens(**kwargs: Any) -> BetaMessageTokensCount:
        requests.append(kwargs)
        if len(requests) == 1:
            raise stale_thinking_block_error()
        return BetaMessageTokensCount(input_tokens=10)

    mock_client.beta.messages.count_tokens = count_tokens
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('Count this')]
    messages[0].metadata = {'__pydantic_ai__': {'other': True}}

    with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
        result = await model.count_tokens(messages, None, ModelRequestParameters())

    assert result.input_tokens == 10
    assert messages[0].metadata == snapshot(
        {
            '__pydantic_ai__': {
                'other': True,
                'anthropic_count_tokens_drop_stale_thinking_blocks': True,
            }
        }
    )
    assert requests[0].get('extra_body') is None
    assert requests[1]['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in requests[1]['betas']


@pytest.mark.parametrize('call', ['request', 'request_stream', 'count_tokens'])
async def test_anthropic_retries_a_stale_thinking_block_a_retrying_transport_gave_up_on(
    allow_model_requests: None, call: Literal['request', 'request_stream', 'count_tokens']
):
    """A stale thinking block a retrying transport gave up on is retried with `drop_block`, as the SDK's 400 is.

    The transport raises `httpx2.HTTPStatusError` once its attempts run out, and `anthropic` wraps it in
    `APIConnectionError`, so the recovery reads the status and body from the transport's response. The first three
    requests are the transport's attempts; the fourth is the recovery.

    Not a VCR test: `test_anthropic_drops_a_stale_thinking_block` records the rejection and the retry. What this adds
    is the transport raising for the rejection, which depends only on its status and body, so a mock transport serves
    them.
    """
    sent: list[tuple[str, bool]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        thinking = body.get('thinking')
        dropping = isinstance(thinking, dict) and 'block_binding' in thinking
        sent.append((request.url.path, dropping))
        if not dropping:
            return httpx2.Response(400, json=stale_thinking_block_error().body)
        if request.url.path.endswith('/count_tokens'):
            return httpx2.Response(200, json={'input_tokens': 10})
        if body.get('stream'):
            events = ''.join(
                f'event: {event.type}\ndata: {event.model_dump_json()}\n\n' for event in dropped_thinking_stream()
            )
            return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=events.encode())
        message = completion_message(
            [BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1)
        )
        return httpx2.Response(200, json=message.model_dump(mode='json'))

    model = AnthropicModel(
        'claude-fable-5-1',
        provider=AnthropicProvider(api_key='test', base_url='http://localhost', http_client=retrying_client(handler)),
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('What is 2+2?')]
    # Without `max_tokens`, the model's default is too large for the SDK to send `request` unstreamed.
    settings: AnthropicModelSettings = {'max_retries': 0, 'max_tokens': 1024}

    with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
        if call == 'request':
            response = await model.request(messages, settings, ModelRequestParameters())
            result: object = response.text
        elif call == 'request_stream':
            async with model.request_stream(messages, settings, ModelRequestParameters()) as stream:
                async for _ in stream:
                    pass
            result = stream.get().text
        else:
            result = (await model.count_tokens(messages, settings, ModelRequestParameters())).input_tokens

    assert result == (10 if call == 'count_tokens' else '4')
    path = '/v1/messages/count_tokens' if call == 'count_tokens' else '/v1/messages'
    assert sent == [(path, False), (path, False), (path, False), (path, True)]


@pytest.mark.parametrize('call', ['request', 'request_stream', 'count_tokens'])
@pytest.mark.parametrize(
    'model_name,stale_thinking_block',
    [
        pytest.param('claude-fable-5-1', False, id='unrelated_bad_request'),
        pytest.param('claude-fable-5', True, id='model_does_not_bind'),
    ],
)
async def test_anthropic_does_not_retry_a_bad_request_a_retrying_transport_gave_up_on(
    allow_model_requests: None,
    call: Literal['request', 'request_stream', 'count_tokens'],
    model_name: str,
    stale_thinking_block: bool,
):
    """A 400 a retrying transport gave up on raises without a `drop_block` retry, unless it is a stale thinking block
    on a model that binds them.

    Not a VCR test, for the reason
    `test_anthropic_retries_a_stale_thinking_block_a_retrying_transport_gave_up_on` gives.
    """
    body = (
        stale_thinking_block_error().body
        if stale_thinking_block
        else {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'max_tokens: Field required'}}
    )
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(400, json=body)

    model = AnthropicModel(
        model_name,
        provider=AnthropicProvider(api_key='test', base_url='http://localhost', http_client=retrying_client(handler)),
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('What is 2+2?')]
    settings: AnthropicModelSettings = {'max_retries': 0, 'max_tokens': 1024}

    with pytest.raises(ModelHTTPError) as exc_info:
        if call == 'request':
            await model.request(messages, settings, ModelRequestParameters())
        elif call == 'request_stream':
            async with model.request_stream(messages, settings, ModelRequestParameters()):
                pass  # pragma: no cover
        else:
            await model.count_tokens(messages, settings, ModelRequestParameters())

    assert exc_info.value.status_code == 400
    assert len(requests) == 3


@pytest.mark.parametrize('request_shape', ['unmerged', 'normalized-missing-namespace', 'normalized-valid-namespace'])
async def test_anthropic_count_tokens_recovery_only_carries_into_later_counts(
    allow_model_requests: None,
    request_shape: Literal['unmerged', 'normalized-missing-namespace', 'normalized-valid-namespace'],
):
    """Count recovery survives request normalization and storage without leaking into inference."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    count_requests: list[dict[str, Any]] = []

    async def count_tokens(**kwargs: Any) -> BetaMessageTokensCount:
        count_requests.append(kwargs)
        if len(count_requests) == 1:
            raise stale_thinking_block_error()
        return BetaMessageTokensCount(input_tokens=10)

    mock_client.beta.messages.count_tokens = count_tokens
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    def add_framework_metadata(messages: list[ModelMessage]) -> list[ModelMessage]:
        if request_shape == 'normalized-valid-namespace':
            request = message(messages, ModelRequest, index=-1)
            request.metadata = {'__pydantic_ai__': {'other': True}}
        return messages

    agent = Agent(model, capabilities=[ProcessHistory(add_framework_metadata)])
    message_history = (
        [ModelRequest.user_text_prompt('Earlier request without a response')] if request_shape != 'unmerged' else None
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.filterwarnings('always', category=AnthropicStaleThinkingBlockWarning)
        first = await agent.run(
            'What is 2+2?',
            message_history=message_history,
            usage_limits=UsageLimits(count_tokens_before_request=True, input_tokens_limit=100),
        )
        replay_history = ModelMessagesTypeAdapter.validate_json(
            ModelMessagesTypeAdapter.dump_json(first.all_messages())
        )
        await agent.run(
            'And again?',
            message_history=replay_history,
            usage_limits=UsageLimits(count_tokens_before_request=True, input_tokens_limit=100),
        )

    assert len(caught_warnings) == 1
    assert len(count_requests) == 3
    assert count_requests[2]['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    replay_request = next(message for message in reversed(replay_history) if isinstance(message, ModelRequest))
    assert replay_request.metadata == (
        snapshot(
            {
                '__pydantic_ai__': {
                    'other': True,
                    'anthropic_count_tokens_drop_stale_thinking_blocks': True,
                }
            }
        )
        if request_shape == 'normalized-valid-namespace'
        else snapshot({'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}})
    )
    first_inference, next_turn = get_mock_chat_completion_kwargs(mock_client)
    assert first_inference.get('extra_body') is None
    assert next_turn.get('extra_body') is None


async def test_anthropic_count_recovery_marker_survives_normalization_with_explicit_binding(
    allow_model_requests: None,
):
    """A pre-existing marker survives request merges while the caller's binding still wins."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    count_requests: list[dict[str, Any]] = []

    async def count_tokens(**kwargs: Any) -> BetaMessageTokensCount:
        count_requests.append(kwargs)
        return BetaMessageTokensCount(input_tokens=10)

    mock_client.beta.messages.count_tokens = count_tokens
    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    history = [
        ModelRequest.user_text_prompt('First'),
        ModelRequest(
            parts=ModelRequest.user_text_prompt('Second').parts,
            metadata={'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}},
        ),
    ]

    result = await Agent(model, model_settings=settings).run(
        'Third',
        message_history=history,
        usage_limits=UsageLimits(count_tokens_before_request=True, input_tokens_limit=100),
    )

    expected_thinking = {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}
    assert count_requests[0]['thinking'] == expected_thinking
    assert get_mock_chat_completion_kwargs(mock_client)[0]['thinking'] == expected_thinking
    assert message(result.all_messages(), ModelRequest).metadata == snapshot(
        {'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}}
    )


async def test_anthropic_count_recovery_marks_a_request_whose_settings_delta_the_count_drops(
    allow_model_requests: None,
):
    """The count marks the stored request even when it sends that request without its `ModelSettingsDeltaPart`.

    A run that sets `thinking` records the effort on its request as a part, which the count drops, since the
    effort goes out as the request-level setting. Dropping it copies the request.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    count_requests: list[dict[str, Any]] = []

    async def count_tokens(**kwargs: Any) -> BetaMessageTokensCount:
        count_requests.append(kwargs)
        if len(count_requests) == 1:
            raise stale_thinking_block_error()
        return BetaMessageTokensCount(input_tokens=10)

    mock_client.beta.messages.count_tokens = count_tokens
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(model, model_settings={'thinking': 'high'})
    usage_limits = UsageLimits(count_tokens_before_request=True, input_tokens_limit=100)

    with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
        first = await agent.run('What is 2+2?', usage_limits=usage_limits)
    await agent.run('And again?', message_history=first.all_messages(), usage_limits=usage_limits)

    request = message(first.all_messages(), ModelRequest)
    assert any(isinstance(part, ModelSettingsDeltaPart) for part in request.parts)
    assert request.metadata == snapshot(
        {'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}}
    )
    assert len(count_requests) == 3
    assert count_requests[2]['extra_body'] == snapshot(
        {
            'thinking': {
                'type': 'adaptive',
                'display': 'summarized',
                'block_binding': {'prefix_mismatch_behavior': 'drop_block'},
            }
        }
    )


@pytest.mark.parametrize('count_only', [False, True])
async def test_anthropic_recovery_before_compaction_does_not_affect_the_new_window(
    allow_model_requests: None, count_only: bool
):
    """Recovery evidence outside or on Anthropic's compaction boundary is stale."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    history = recovered_thinking_history()
    message(history, ModelRequest).metadata = {
        '__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}
    }
    history.extend(
        [
            ModelResponse(
                parts=[CompactionPart(content='Summary.', provider_name='anthropic')],
                provider_details={
                    'input_transformations': [
                        {
                            'path': 'messages.1.content.0',
                            'reason': 'prefix_binding_mismatch',
                            'type': 'thinking_dropped',
                        }
                    ]
                },
                metadata={'__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}},
            ),
            ModelRequest.user_text_prompt('After compaction'),
        ]
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    if count_only:
        await model.count_tokens(history, None, ModelRequestParameters())
    else:
        await model.request(history, None, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request.get('extra_body') is None
    assert _THINKING_BINDING_BETA not in request.get('betas', [])


async def test_anthropic_count_recovery_after_compaction_affects_the_new_window(allow_model_requests: None) -> None:
    """A serialized count-only marker after the boundary still governs the new window."""
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    history: list[ModelMessage] = [
        ModelResponse(parts=[CompactionPart(content='Summary.', provider_name='anthropic')]),
        ModelRequest(
            parts=ModelRequest.user_text_prompt('After compaction').parts,
            metadata={'__pydantic_ai__': {'anthropic_count_tokens_drop_stale_thinking_blocks': True}},
        ),
    ]
    history = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await model.count_tokens(history, None, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


async def test_anthropic_count_tokens_does_not_retry_an_unrelated_bad_request(allow_model_requests: None):
    """Token counting only recovers the exact stale-binding rejection."""
    mock_client = MockAnthropic.create_mock(
        completion_message(
            [BetaTextBlock(text='unused', type='text')], usage=BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    requests: list[dict[str, Any]] = []

    async def count_tokens(**kwargs: Any) -> BetaMessageTokensCount:
        requests.append(kwargs)
        raise APIStatusError(
            'bad request',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'max_tokens: too large'}},
        )

    mock_client.beta.messages.count_tokens = count_tokens
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(ModelHTTPError, match='max_tokens: too large'):
        await model.count_tokens([ModelRequest.user_text_prompt('Count this')], None, ModelRequestParameters())

    assert len(requests) == 1


async def test_anthropic_count_tokens_keeps_dropping_after_recovery(allow_model_requests: None):
    """Counting a later turn follows the same history-scoped recovery as inference."""
    mock_client = MockAnthropic.create_mock(
        completion_message(
            [BetaTextBlock(text='unused', type='text')], usage=BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await model.count_tokens(recovered_thinking_history(), None, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


async def test_anthropic_count_tokens_preserves_an_explicit_binding_after_recovery(allow_model_requests: None):
    """A history marker never overrides the caller's typed choice for token counting."""
    mock_client = MockAnthropic.create_mock(
        completion_message(
            [BetaTextBlock(text='unused', type='text')], usage=BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await model.count_tokens(recovered_thinking_history(), settings, ModelRequestParameters())

    request = get_mock_chat_completion_kwargs(mock_client)[0]
    assert request['thinking'] == snapshot({'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}})
    assert request.get('extra_body') is None


async def test_anthropic_bedrock_count_tokens_sends_persisted_binding_on_the_wire(allow_model_requests: None):
    """Legacy Bedrock carries the documented beta in its InvokeModel-style JSON body."""
    client = mock_anthropic_client(AsyncAnthropicBedrock, 'https://example.com')
    client.post.return_value = {'inputTokens': 10}
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=client))

    await model.count_tokens(recovered_thinking_history(), None, ModelRequestParameters())

    content = json.loads(client.post.await_args.kwargs['content'])
    invoke_model_body = json.loads(base64.b64decode(content['input']['invokeModel']['body']))
    assert invoke_model_body['anthropic_beta'] == [_THINKING_BINDING_BETA]
    assert invoke_model_body['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )


async def test_anthropic_retry_carries_the_configured_thinking_forward(allow_model_requests: None):
    """The retry keeps the caller's own `thinking` config; only `block_binding` is added to it."""
    mock_client = MockAnthropic.create_mock(
        [
            stale_thinking_block_error(),
            completion_message(
                [BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1)
            ),
        ]
    )
    settings = AnthropicModelSettings(anthropic_thinking={'type': 'adaptive', 'display': 'summarized'})
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.warns(AnthropicStaleThinkingBlockWarning):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    _, retried = get_mock_chat_completion_kwargs(mock_client)
    assert retried['extra_body'] == snapshot(
        {
            'thinking': {
                'type': 'adaptive',
                'display': 'summarized',
                'block_binding': {'prefix_mismatch_behavior': 'drop_block'},
            }
        }
    )


async def test_anthropic_retry_survives_a_caller_extra_body_thinking(allow_model_requests: None):
    """A hand-rolled `extra_body['thinking']` must not swallow the binding the retry adds.

    `extra_body` normally wins over anything Pydantic AI builds, which would make the retried
    request byte-identical to the rejected one — the caller's keys still win here, only the
    `block_binding` they didn't set comes from the retry.
    """
    mock_client = MockAnthropic.create_mock(
        [
            stale_thinking_block_error(),
            completion_message(
                [BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1)
            ),
        ]
    )
    settings = AnthropicModelSettings(extra_body={'thinking': {'display': 'updates'}})
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.warns(AnthropicStaleThinkingBlockWarning):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    first, retried = get_mock_chat_completion_kwargs(mock_client)
    assert first['extra_body'] == snapshot({'thinking': {'display': 'updates'}})
    assert retried['extra_body'] == snapshot(
        {
            'thinking': {
                'type': 'adaptive',
                'block_binding': {'prefix_mismatch_behavior': 'drop_block'},
                'display': 'updates',
            }
        }
    )


async def test_anthropic_does_not_retry_a_block_binding_set_through_extra_body(allow_model_requests: None):
    """`extra_body` is also how a caller sets `block_binding`, and that choice is theirs to keep."""
    mock_client = MockAnthropic.create_mock(stale_thinking_block_error())
    settings = AnthropicModelSettings(extra_body={'thinking': {'block_binding': None}})
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(ModelHTTPError, match='bound to a different conversation'):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 1
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


async def test_anthropic_respects_block_binding_in_mapping_extra_body(allow_model_requests: None):
    """The SDK accepts any mapping for `extra_body`, not only a concrete `dict`."""
    mock_client = MockAnthropic.create_mock(stale_thinking_block_error())
    extra_body = MappingProxyType({'thinking': {'block_binding': None}, 'custom': 1})
    settings = AnthropicModelSettings(extra_body=extra_body)
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(ModelHTTPError, match='bound to a different conversation'):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 1
    assert get_mock_chat_completion_kwargs(mock_client)[0]['extra_body'] == extra_body
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


@pytest.mark.parametrize(
    'client_cls,binds_thinking_blocks',
    [
        pytest.param(MockAnthropic, True, id='direct'),
        pytest.param(AsyncAnthropicBedrock, True, id='bedrock'),
        pytest.param(AsyncAnthropicBedrockMantle, True, id='bedrock-mantle'),
        pytest.param(AsyncAnthropicFoundry, False, id='foundry'),
        pytest.param(AsyncAnthropicVertex, True, id='vertex'),
    ],
)
def test_anthropic_thinking_block_binding_profile_matches_verified_transports(
    client_cls: type, binds_thinking_blocks: bool
) -> None:
    """Enable only transports whose documented and SDK wire paths carry the binding beta."""
    client = mock_anthropic_client(client_cls, 'https://example.com')
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=client))

    assert model.profile.get('anthropic_binds_thinking_blocks', False) is binds_thinking_blocks


async def test_anthropic_extra_body_thinking_overrides_typed_block_binding(allow_model_requests: None):
    """Retry classification and beta selection follow the final wire object after `extra_body` wins."""
    mock_client = MockAnthropic.create_mock(
        [
            stale_thinking_block_error(),
            completion_message(
                [BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1)
            ),
        ]
    )
    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}},
        extra_body={'thinking': {'display': 'updates'}},
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.warns(AnthropicStaleThinkingBlockWarning):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    first, retried = get_mock_chat_completion_kwargs(mock_client)
    assert _THINKING_BINDING_BETA not in sent_betas(mock_client)
    assert first['extra_body'] == snapshot({'thinking': {'display': 'updates'}})
    assert retried['extra_body'] == snapshot(
        {
            'thinking': {
                'type': 'adaptive',
                'display': 'updates',
                'block_binding': {'prefix_mismatch_behavior': 'drop_block'},
            }
        }
    )
    assert _THINKING_BINDING_BETA in retried['betas']


async def test_anthropic_failed_stale_thinking_retry_does_not_warn_that_run_continued(allow_model_requests: None):
    """The recovery warning is emitted only after the retry has succeeded."""
    retry_error = APIStatusError(
        'service unavailable',
        response=httpx2.Response(status_code=503, request=httpx2.Request('POST', 'https://example.com/v1')),
        body={'type': 'error', 'error': {'type': 'api_error', 'message': 'Service unavailable'}},
    )
    mock_client = MockAnthropic.create_mock([stale_thinking_block_error(), retry_error])
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.filterwarnings('always', category=AnthropicStaleThinkingBlockWarning)
        with pytest.raises(ModelHTTPError) as exc_info:
            await Agent(m).run('What is 2+2?')

    assert exc_info.value.status_code == 503
    assert not caught_warnings


@pytest.mark.parametrize(
    'model_name,settings',
    [
        pytest.param('claude-fable-5', None, id='model_does_not_bind'),
        pytest.param(
            'claude-fable-5-1',
            {'anthropic_thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}},
            id='caller_asked_to_fail',
        ),
        pytest.param(
            'claude-sonnet-5-5',
            {'anthropic_thinking': {'type': 'between_tools'}},
            id='between_tools_rejects_block_binding',
        ),
    ],
)
async def test_anthropic_does_not_retry_a_stale_thinking_block(
    allow_model_requests: None, model_name: str, settings: AnthropicModelSettings | None
):
    """The retry is scoped: a model that doesn't bind can't produce this, an explicit `'error'` is a
    caller asking to fail rather than to lose reasoning, and `between_tools` thinking can't carry the
    `block_binding` the retry would add — Anthropic rejects it with `Extra inputs are not permitted`."""
    mock_client = MockAnthropic.create_mock(stale_thinking_block_error())
    m = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(ModelHTTPError, match='bound to a different conversation'):
        await Agent(m, model_settings=settings).run('What is 2+2?')

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 1


async def test_anthropic_does_not_retry_an_unrelated_bad_request(allow_model_requests: None):
    """Only the binding rejection is retried; every other 400 propagates unchanged."""
    mock_client = MockAnthropic.create_mock(
        APIStatusError(
            'bad request',
            response=httpx2.Response(status_code=400, request=httpx2.Request('POST', 'https://example.com/v1')),
            body={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'max_tokens: too large'}},
        )
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with pytest.raises(ModelHTTPError, match='max_tokens: too large'):
        await Agent(m).run('What is 2+2?')

    assert len(get_mock_chat_completion_kwargs(mock_client)) == 1


@pytest.mark.parametrize('model_name', ['claude-fable-5-1', 'claude-fable-5'])
async def test_anthropic_explicit_block_binding_is_preserved(allow_model_requests: None, model_name: str):
    """An explicit `block_binding` is sent as given on every model, with the beta the field needs.

    Without the beta the field is a 400 (`Extra inputs are not permitted`), so the beta follows the
    field rather than the profile flag — otherwise the documented opt-in would not work.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    m = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(m, model_settings=settings).run('What is 2+2?')

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs['thinking']['block_binding'] == snapshot({'prefix_mismatch_behavior': 'drop_block'})
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


async def test_anthropic_null_block_binding_is_preserved(allow_model_requests: None):
    """`block_binding: None` is how a caller asks for Anthropic's account default explicitly.

    Live-verified against a pre-2026-08-31 account: the field goes out as `null` and the stale block
    is replayed intact, with no `input_transformations` reported.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    settings = AnthropicModelSettings(anthropic_thinking={'type': 'adaptive', 'block_binding': None})
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(m, model_settings=settings).run('What is 2+2?')

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs['thinking'] == snapshot({'type': 'adaptive', 'block_binding': None})
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


async def test_anthropic_empty_block_binding_still_gets_the_beta(allow_model_requests: None):
    """`block_binding: {}` means "every binding default" and needs the beta just as much.

    Live-verified: without `thinking-binding-controls-2026-08-01` the empty mapping is
    `400 thinking.adaptive.block_binding: Extra inputs are not permitted`, and 200 with it. So the
    beta is attached on membership, never on truthiness.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='4', type='text')], usage=BetaUsage(input_tokens=10, output_tokens=1))
    )
    settings = AnthropicModelSettings(anthropic_thinking={'type': 'adaptive', 'block_binding': {}})
    m = AnthropicModel('claude-sonnet-5', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(m, model_settings=settings).run('What is 2+2?')

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs['thinking'] == snapshot({'type': 'adaptive', 'block_binding': {}})
    assert _THINKING_BINDING_BETA in sent_betas(mock_client)


def dropped_thinking_transformation(path: str = 'messages.1.content.0') -> BetaThinkingDroppedInputTransformation:
    return BetaThinkingDroppedInputTransformation(path=path, reason='prefix_binding_mismatch', type='thinking_dropped')


def dropped_thinking_stream(
    start_transformation: BetaThinkingDroppedInputTransformation | None = None,
    delta_transformations: list[BetaInputTransformation] | None = None,
) -> list[BetaRawMessageStreamEvent]:
    return [
        BetaRawMessageStartEvent(
            type='message_start',
            message=BetaMessage(
                id='msg_123',
                model='claude-fable-5-1',
                role='assistant',
                type='message',
                content=[],
                stop_reason=None,
                usage=BetaUsage(input_tokens=5, output_tokens=0),
                input_transformations=[start_transformation] if start_transformation else None,
            ),
        ),
        BetaRawContentBlockStartEvent(
            type='content_block_start', index=0, content_block=BetaTextBlock(type='text', text='4')
        ),
        BetaRawContentBlockStopEvent(type='content_block_stop', index=0),
        BetaRawMessageDeltaEvent(
            type='message_delta',
            delta=Delta(stop_reason='end_turn'),
            usage=BetaMessageDeltaUsage(input_tokens=5, output_tokens=1),
            input_transformations=delta_transformations or None,
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]


async def test_anthropic_records_dropped_thinking_blocks(allow_model_requests: None):
    """A dropped block is otherwise invisible: the model just answered without the reasoning we sent."""
    response = BetaMessage(
        id='123',
        content=[BetaTextBlock(text='4', type='text')],
        model='claude-fable-5-1',
        role='assistant',
        stop_reason='end_turn',
        type='message',
        usage=BetaUsage(input_tokens=5, output_tokens=10),
        input_transformations=[dropped_thinking_transformation()],
    )
    mock_client = MockAnthropic.create_mock(response)
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    result = await agent.run('What is 2+2?')

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    assert response.metadata == {'__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}}


async def test_anthropic_records_dropped_thinking_blocks_streamed(allow_model_requests: None):
    """A live stream reports the drop on `message_start`, before any content arrives."""
    mock_client = MockAnthropic.create_stream_mock(
        dropped_thinking_stream(start_transformation=dropped_thinking_transformation())
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('What is 2+2?') as result:
        await result.get_output()

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    assert response.metadata == {'__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}}


async def test_anthropic_dropped_thinking_blocks_from_message_delta_replace_message_start(
    allow_model_requests: None,
):
    """A `message_delta` report means a mid-stream model fallback, so its array replaces `message_start`'s."""
    mock_client = MockAnthropic.create_stream_mock(
        dropped_thinking_stream(
            start_transformation=dropped_thinking_transformation(),
            delta_transformations=[dropped_thinking_transformation('messages.3.content.0')],
        )
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('What is 2+2?') as result:
        await result.get_output()

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.3.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'},
            ],
        }
    )


async def test_anthropic_dropped_thinking_blocks_from_message_delta_are_not_duplicated(
    allow_model_requests: None,
):
    """The serving model's array repeats the request-side entries `message_start` already reported."""
    mock_client = MockAnthropic.create_stream_mock(
        dropped_thinking_stream(
            start_transformation=dropped_thinking_transformation(),
            delta_transformations=[
                dropped_thinking_transformation(),
                dropped_thinking_transformation('messages.3.content.0'),
            ],
        )
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('What is 2+2?') as result:
        await result.get_output()

    response = message(result.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'},
                {'path': 'messages.3.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'},
            ],
        }
    )


async def test_anthropic_dropped_thinking_blocks_from_message_delta_mark_the_response_for_later_turns(
    allow_model_requests: None,
):
    """A drop reported only on `message_delta` sets the mark, and the next request from that history still sends the drop."""
    mock_client = MockAnthropic.create_stream_mock(
        [
            dropped_thinking_stream(delta_transformations=[dropped_thinking_transformation()]),
            dropped_thinking_stream(),
        ]
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    async with agent.run_stream('What is 2+2?') as result:
        await result.get_output()

    history = result.all_messages()
    response = message(history, ModelResponse, index=-1)
    assert response.metadata == {'__pydantic_ai__': {'anthropic_dropped_stale_thinking_blocks': True}}
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )

    async with agent.run_stream('And now?', message_history=history) as result:
        await result.get_output()

    request = get_mock_chat_completion_kwargs(mock_client)[1]
    assert request['extra_body'] == snapshot(
        {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}}
    )
    assert _THINKING_BINDING_BETA in request['betas']


def dropped_thinking_span_events(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    return [event for span in capfire.exporter.exported_spans_as_dict() for event in span.get('events', [])]


async def test_anthropic_dropped_thinking_blocks_reach_the_trace(allow_model_requests: None, capfire: CaptureLogfire):
    """`provider_details` is only readable after the run; the span event puts the drop in the trace."""
    mock_client = MockAnthropic.create_mock(
        BetaMessage(
            id='123',
            content=[BetaTextBlock(text='4', type='text')],
            model='claude-fable-5-1',
            role='assistant',
            stop_reason='end_turn',
            type='message',
            usage=BetaUsage(input_tokens=5, output_tokens=10),
            input_transformations=[dropped_thinking_transformation()],
        )
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    await Agent(InstrumentedModel(m)).run('What is 2+2?')

    assert dropped_thinking_span_events(capfire) == snapshot(
        [
            {
                'name': 'anthropic.input_transformations',
                'timestamp': IsInt(),
                'attributes': {
                    'anthropic.input_transformations': '[{"path":"messages.1.content.0","reason":"prefix_binding_mismatch","type":"thinking_dropped"}]'
                },
            }
        ]
    )


async def test_anthropic_dropped_thinking_blocks_reach_the_trace_streamed(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """The streamed report arrives mid-iteration, so it has to land while the request span is open."""
    mock_client = MockAnthropic.create_stream_mock(
        dropped_thinking_stream(start_transformation=dropped_thinking_transformation())
    )
    m = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    async with Agent(InstrumentedModel(m)).run_stream('What is 2+2?') as result:
        await result.get_output()

    assert dropped_thinking_span_events(capfire) == snapshot(
        [
            {
                'name': 'anthropic.input_transformations',
                'timestamp': IsInt(),
                'attributes': {
                    'anthropic.input_transformations': '[{"path":"messages.1.content.0","reason":"prefix_binding_mismatch","type":"thinking_dropped"}]'
                },
            }
        ]
    )


async def test_anthropic_dropped_thinking_blocks_do_not_reach_an_unrelated_ambient_span(
    allow_model_requests: None, capfire: CaptureLogfire
):
    """Provider response parsing must not mutate a caller's arbitrary active span."""
    mock_client = MockAnthropic.create_mock(
        BetaMessage(
            id='123',
            content=[BetaTextBlock(text='4', type='text')],
            model='claude-fable-5-1',
            role='assistant',
            stop_reason='end_turn',
            type='message',
            usage=BetaUsage(input_tokens=5, output_tokens=10),
            input_transformations=[dropped_thinking_transformation()],
        )
    )
    model = AnthropicModel('claude-fable-5-1', provider=AnthropicProvider(anthropic_client=mock_client))

    with trace.get_tracer(__name__).start_as_current_span('ambient'):
        await Agent(model).run('What is 2+2?')

    assert dropped_thinking_span_events(capfire) == []


_STALE_THINKING_BLOCK_PREFIX_CHANGE = pytest.mark.moves_cache_prefix(
    reason='the changed instructions string is what invalidates the thinking block'
)


# Opus 5.5 answers a trivial prompt at its default `medium` effort without thinking, and Sonnet 5.5 does
# at `high`, either of which would leave no block to invalidate. Opus 5 runs at Opus 5.5's effort so it
# stays a like-for-like control for 5.5.
_HISTORY_EFFORTS: dict[str, AnthropicEffort] = {
    'claude-opus-5-5': 'high',
    'anthropic.claude-opus-5-5': 'high',
    'claude-opus-5-6': 'max',
    'claude-opus-5': 'high',
    'claude-sonnet-5-5': 'xhigh',
    'claude-sonnet-5-6': 'max',
}


async def stale_thinking_block_history(model: AnthropicModel) -> list[ModelMessage]:
    """A conversation whose thinking block is bound to a prefix the next request will not match."""
    agent = Agent(
        model,
        instructions='You are a helpful assistant. Answer briefly.',
        model_settings=AnthropicModelSettings(anthropic_effort=effort)
        if (effort := _HISTORY_EFFORTS.get(model.model_name))
        else None,
    )
    result = await agent.run('Think it through, then say what 4817 * 2963 is.')
    thought = message(result.all_messages(), ModelResponse, index=-1)
    assert any(isinstance(part, ThinkingPart) for part in thought.parts), 'no thinking block to invalidate'
    return result.all_messages()


# `cassetter`'s `rewrite` answers a request with any unplayed interaction that matches it, including one it
# recorded moments earlier, so a multi-request test recorded on a method + URI match replays its first
# response. Cassettes recorded since the move to `cassetter` match on the body to record every request.
# A param mark is only the closest `vcr` marker when the test carries no `@pytest.mark.vcr()` of its own.
_MATCH_BODY = pytest.mark.vcr(additional_matchers=['body'])

_BINDING_MODELS = pytest.mark.parametrize(
    'model_name',
    [
        'claude-fable-5-1',
        'claude-opus-5-5',
        'claude-opus-5-6',
        pytest.param('claude-sonnet-5-5', marks=_MATCH_BODY),
        pytest.param('claude-sonnet-5-6', marks=_MATCH_BODY),
    ],
)


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@pytest.mark.vcr()
async def test_anthropic_fable_5_1_replays_a_stale_thinking_block_on_a_legacy_account(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """Pins the account-age carve-out this PR's default depends on.

    Anthropic enforces the prefix check for accounts created on or after 2026-08-31; for older ones
    it "records the mismatch but acts on it only when the request sets
    `thinking.block_binding.prefix_mismatch_behavior`". Pydantic AI sets nothing by default, so on
    the legacy account this cassette was recorded against the replay succeeds untouched: no 400, and
    no `input_transformations`, meaning the model still saw the reasoning.

    The response half alone would not pin that: the default matchers ignore the request body, so the
    recorded absence of `input_transformations` replays even if the default started asking for the
    drop. Setting nothing is the claim, so the outbound `thinking` and the beta header are what the
    assertion has to reach.

    https://platform.claude.com/docs/en/models/fable-5-1/whats-new-fable-5-1#editing-earlier-turns-invalidates-thinking-blocks
    """
    m = anthropic_model('claude-fable-5-1', capture=True)
    history = await stale_thinking_block_history(m)

    second = Agent(m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.')
    replayed = await second.run('And times two?', message_history=history)

    response = message(replayed.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot({'finish_reason': 'end_turn'})
    assert 'thinking' not in request_capture.bodies('/v1/messages')[-1]
    assert 'thinking-binding-controls-2026-08-01' not in request_capture.headers[-1].get('anthropic-beta', '')


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@_BINDING_MODELS
async def test_anthropic_drops_a_stale_thinking_block(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture, model_name: str
):
    """Asking for `drop_block` drops the stale block and lets the run continue.

    This is the shape Pydantic AI retries with after Anthropic rejects a replay, and the shape a
    caller sets to skip that rejected request altogether.

    The response half alone would not pin the claim: the default matchers ignore the request body,
    so the recorded `thinking_dropped` replays even if the setting stopped reaching the wire. The
    outbound body and the beta header are what tie the transformation to what we actually sent.
    """
    m = anthropic_model(model_name, capture=True)
    history = await stale_thinking_block_history(m)

    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    second = Agent(
        m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.', model_settings=settings
    )
    replayed = await second.run('And times two?', message_history=history)

    response = message(replayed.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    dropping_request = request_capture.bodies('/v1/messages')[-1]
    assert dropping_request['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    assert 'thinking-binding-controls-2026-08-01' in request_capture.headers[-1]['anthropic-beta']


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@pytest.mark.parametrize(
    ('model_name', 'binds'),
    [
        ('claude-opus-5-5', True),
        ('claude-opus-5-6', True),
        ('claude-opus-5', False),
        pytest.param('claude-sonnet-5-5', True, marks=_MATCH_BODY),
        pytest.param('claude-sonnet-5-6', True, marks=_MATCH_BODY),
    ],
)
async def test_anthropic_explicit_error_rejects_a_stale_thinking_block_on_binding_models(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    model_name: str,
    binds: bool,
):
    """Claude Opus 5.5, Opus 5.6, Sonnet 5.5, and Sonnet 5.6 bind thinking blocks like Claude Fable 5.1, and
    Claude Opus 5 does not.

    This is the recorded evidence behind `anthropic_binds_thinking_blocks`. The account these were
    recorded against predates enforcement, so asking for `'error'` is what runs the check: Opus 5.5, Opus 5.6,
    Sonnet 5.5, and Sonnet 5.6 reject the replay after the instructions change, while Opus 5 accepts it. An explicit `'error'`
    is a caller asking to fail, so it is never retried.
    """
    m = anthropic_model(model_name, capture=True)
    history = await stale_thinking_block_history(m)

    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}
    )
    second = Agent(
        m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.', model_settings=settings
    )
    if binds:
        with pytest.raises(ModelHTTPError, match='bound to a different conversation'):
            await second.run('And times two?', message_history=history)
    else:
        await second.run('And times two?', message_history=history)
    assert len(request_capture.bodies('/v1/messages')) == 2


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@pytest.mark.vcr()
async def test_anthropic_fable_5_1_drops_a_stale_thinking_block_streamed(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The same drop over a stream, where Anthropic reports it on `message_start`.

    Recorded rather than mocked because the event carrying `input_transformations` is the whole
    point: a `message_delta` never carries one on a live stream. The outbound body and beta header
    are asserted for the same reason as in the non-streamed sibling: without them the recorded
    `thinking_dropped` replays even if the setting stopped reaching the wire.
    """
    m = anthropic_model('claude-fable-5-1', capture=True)
    history = await stale_thinking_block_history(m)

    settings = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    second = Agent(
        m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.', model_settings=settings
    )
    async with second.run_stream('And times two?', message_history=history) as streamed:
        await streamed.get_output()

    response = message(streamed.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    dropping_request = request_capture.bodies('/v1/messages')[-1]
    assert dropping_request['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    assert 'thinking-binding-controls-2026-08-01' in request_capture.headers[-1]['anthropic-beta']


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@_MATCH_BODY
async def test_anthropic_fable_5_2_retries_a_stale_thinking_block_on_a_legacy_account(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """Claude Fable 5.2 runs the prefix check on every account, so the default request is rejected and retried.

    Recorded on the same legacy account on which Claude Fable 5.1 replays the stale block untouched (see
    `test_anthropic_fable_5_1_replays_a_stale_thinking_block_on_a_legacy_account`): Fable 5.2 answers that request
    with a 400, and Pydantic AI retries it once with `drop_block`.
    https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2
    """
    m = anthropic_model('claude-fable-5-2', capture=True)
    history = await stale_thinking_block_history(m)

    second = Agent(m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.')
    # The rejection came from a legacy account, so the warning must not tie enforcement to account age.
    with pytest.warns(
        AnthropicStaleThinkingBlockWarning,
        match=(
            r"^'claude-fable-5-2' rejected a replayed thinking block: Anthropic binds each thinking block to the "
            r'conversation prefix that produced it, and that prefix changed between requests\. Pydantic AI retried'
        ),
    ):
        replayed = await second.run('And times two?', message_history=history)

    response = message(replayed.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    rejected, retried = request_capture.bodies('/v1/messages')[-2:]
    assert 'thinking' not in rejected
    assert retried['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    assert 'thinking-binding-controls-2026-08-01' in request_capture.headers[-1]['anthropic-beta']


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@_MATCH_BODY
@pytest.mark.parametrize('model_name', ['claude-opus-5-6', 'claude-sonnet-5-6'])
async def test_anthropic_5_6_retries_a_stale_thinking_block_on_a_legacy_account(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    model_name: str,
):
    """Claude Opus 5.6 and Sonnet 5.6 run the prefix check on every account, so the default request is rejected and retried.

    Recorded on the same legacy account on which Claude Fable 5.1 replays the stale block untouched: both
    5.6 models answer that request with a 400, and Pydantic AI retries it once with `drop_block`.
    https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6#editing-earlier-turns
    """
    m = anthropic_model(model_name, capture=True)
    history = await stale_thinking_block_history(m)

    second = Agent(m, instructions='You are a helpful assistant. Answer briefly. Today is 2026-09-01.')
    with pytest.warns(
        AnthropicStaleThinkingBlockWarning,
        match=(
            rf"^'{model_name}' rejected a replayed thinking block: Anthropic binds each thinking block to the "
            r'conversation prefix that produced it, and that prefix changed between requests\. Pydantic AI retried'
        ),
    ):
        replayed = await second.run('And times two?', message_history=history)

    response = message(replayed.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
        }
    )
    rejected, retried = request_capture.bodies('/v1/messages')[-2:]
    assert 'thinking' not in rejected
    assert retried['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    assert 'thinking-binding-controls-2026-08-01' in request_capture.headers[-1]['anthropic-beta']


@_STALE_THINKING_BLOCK_PREFIX_CHANGE
@_MATCH_BODY
async def test_anthropic_bedrock_messages_api_keeps_dropping_a_stale_thinking_block(
    allow_model_requests: None, request_capture: RequestCapture, request: pytest.FixtureRequest
):
    """The Bedrock Messages API binds thinking blocks, and the recovery works there as on the Claude API.

    The API serves neither Claude Fable 5.1 nor Sonnet 5.5, so this is recorded with Claude Opus 5.5. The account
    predates enforcement, so the first replay asks for the drop itself, in the shape of the retry after a rejection.
    The turn after it is the part the client gate decides. It carries that response, so Pydantic AI keeps sending
    `drop_block`, with the beta in the `anthropic-beta` header, and Bedrock drops the block again.
    https://github.com/pydantic/pydantic-ai/issues/11481
    """
    client = request.getfixturevalue('anthropic_bedrock_mantle_client')
    m = AnthropicModel('anthropic.claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client))
    history = await stale_thinking_block_history(m)
    instructions = 'You are a helpful assistant. Answer briefly. Today is 2026-09-01.'
    dropping = AnthropicModelSettings(
        anthropic_thinking={'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    dropped = await Agent(m, instructions=instructions, model_settings=dropping).run(
        'And times two?', message_history=history
    )

    later = await Agent(m, instructions=instructions).run('And plus one?', message_history=dropped.all_messages())

    response = message(later.all_messages(), ModelResponse, index=-1)
    assert response.provider_details == snapshot(
        {
            'input_transformations': [
                {'path': 'messages.1.content.0', 'reason': 'prefix_binding_mismatch', 'type': 'thinking_dropped'}
            ],
            'finish_reason': 'end_turn',
        }
    )
    assert request_capture.bodies('/v1/messages')[-1]['thinking'] == snapshot(
        {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}
    )
    assert 'thinking-binding-controls-2026-08-01' in request_capture.headers[-1]['anthropic-beta']
