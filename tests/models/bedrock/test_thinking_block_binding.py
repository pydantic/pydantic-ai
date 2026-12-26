"""Tests for `BedrockConverseModel` recovering from a replayed thinking block that Bedrock rejects as stale."""

from __future__ import annotations as _annotations

import io
import json
from collections.abc import AsyncIterable, Generator
from contextlib import contextmanager
from typing import Any

import pytest
from pydantic import BaseModel

from pydantic_ai import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    RunContext,
    TextPart,
)
from pydantic_ai.agent import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import sanitize_messages
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.instrumented import InstrumentedModel

from ..._inline_snapshot import snapshot
from ...conftest import IsInt, try_import

with try_import() as imports_successful:
    from botocore.awsrequest import AWSPreparedRequest, AWSResponse, HTTPHeaders
    from botocore.client import BaseClient
    from logfire.testing import CaptureLogfire
    from urllib3 import HTTPResponse

    from pydantic_ai.models.bedrock import (
        AnthropicStaleThinkingBlockWarning,
        BedrockConverseModel,
        BedrockModelSettings,
    )
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'),
    pytest.mark.vcr,
]


_STALE_THINKING_BLOCK_ERROR = (
    'messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. '
    'Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to "drop_block". '
    'The `system` prompt differs from the one this block was created with.'
)


def _input_transformations_events(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    """The `bedrock.input_transformations` span events exported so far, then forget them."""
    events = [
        event
        for span in capfire.exporter.exported_spans_as_dict()
        for event in span.get('events', [])
        if event['name'] == 'bedrock.input_transformations'
    ]
    capfire.exporter.clear()
    return events


_DROPPED_EVENT = {
    'name': 'bedrock.input_transformations',
    'timestamp': IsInt(),
    'attributes': {'bedrock.input_transformations': '[{"type":"thinking_dropped","reason":"prefix_binding_mismatch"}]'},
}


@contextmanager
def _enforce_thinking_binding(client: BaseClient) -> Generator[list[dict[str, Any]]]:
    """Make an account that doesn't enforce thinking block binding behave like one that does.

    Sonnet 5.5 enforces the check by default only for accounts created on or after 2026-08-31, so a request that asks
    for no `prefix_mismatch_behavior` of its own gets `'error'` here. Yields the `additionalModelRequestFields` of every request, with the binding injected only where the code sent none.
    """
    sent: list[dict[str, Any]] = []

    def enforce(params: dict[str, Any], **_: object) -> None:
        # Copies, since botocore hands over the caller's own dicts.
        fields: dict[str, Any] = dict(params.get('additionalModelRequestFields') or {})
        thinking: dict[str, Any] = dict(fields.get('thinking') or {'type': 'adaptive'})
        if 'block_binding' not in thinking:
            fields['anthropic_beta'] = ['thinking-binding-controls-2026-08-01']
            thinking['block_binding'] = {'prefix_mismatch_behavior': 'error'}
        fields['thinking'] = thinking
        params['additionalModelRequestFields'] = fields
        sent.append(fields)

    events = [f'before-parameter-build.bedrock-runtime.{operation}' for operation in ('Converse', 'ConverseStream')]
    for event in events:
        client.meta.events.register(event, enforce)
    try:
        yield sent
    finally:
        for event in events:
            client.meta.events.unregister(event, enforce)


@pytest.mark.moves_cache_prefix(
    reason='the framing announcement joins the system prompt on the retry, which is the rejection'
)
async def test_bedrock_retries_stale_thinking_block_with_drop_block(
    allow_model_requests: None, bedrock_provider: BedrockProvider, capfire: CaptureLogfire
):
    """The framing announcement joins the system prompt on the retry, so Bedrock rejects the replayed thinking block.

    The request is retried once with `prefix_mismatch_behavior='drop_block'`. https://github.com/pydantic/pydantic-ai/issues/14939
    """

    class Quote(BaseModel):
        holds: bool

    agent = Agent(
        InstrumentedModel(BedrockConverseModel('global.anthropic.claude-sonnet-5-5', provider=bedrock_provider)),
        output_type=Quote,
        instructions='Check the quote.',
        model_settings={'max_tokens': 4000, 'thinking': 'xhigh'},
    )

    attempts = 0

    @agent.output_validator
    def require_second_attempt(output: Quote) -> Quote:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelRetry('Check again.')
        return output

    with _enforce_thinking_binding(bedrock_provider.client) as sent:
        with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
            result = await agent.run(
                'How many positive integers below 1000 are divisible by 7 but not by 11, and what is their sum? '
                'Work it out carefully.'
            )

    # The retried request reports the drop in the trace, once.
    assert _input_transformations_events(capfire) == [_DROPPED_EVENT]
    assert result.output == snapshot(Quote(holds=True))
    assert [(fields['thinking']['block_binding'], fields.get('anthropic_beta')) for fields in sent] == snapshot(
        [
            ({'prefix_mismatch_behavior': 'error'}, ['thinking-binding-controls-2026-08-01']),
            ({'prefix_mismatch_behavior': 'error'}, ['thinking-binding-controls-2026-08-01']),
            ({'prefix_mismatch_behavior': 'drop_block'}, ['thinking-binding-controls-2026-08-01']),
        ]
    )
    final = result.all_messages()[-1]
    assert isinstance(final, ModelResponse)
    assert final.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [{'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}],
        }
    )
    assert final.metadata == {'__pydantic_ai__': {'bedrock_dropped_stale_thinking_blocks': True}}

    # The run remembers the drop: a later request asks for it up front, so Bedrock has nothing to reject.
    with _enforce_thinking_binding(bedrock_provider.client) as sent:
        later = await agent.run('Check once more.', message_history=result.all_messages())
    assert [(fields['thinking']['block_binding'], fields.get('anthropic_beta')) for fields in sent] == snapshot(
        [({'prefix_mismatch_behavior': 'drop_block'}, ['thinking-binding-controls-2026-08-01'])]
    )
    # Converse doesn't say whether a block was dropped, so the up-front request is recorded as having dropped one,
    # in the trace as well.
    assert _input_transformations_events(capfire) == [_DROPPED_EVENT]
    later_response = later.all_messages()[-1]
    assert isinstance(later_response, ModelResponse)
    assert later_response.provider_details == snapshot(
        {
            'finish_reason': 'end_turn',
            'input_transformations': [{'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}],
        }
    )


@pytest.mark.moves_cache_prefix(
    reason='the framing announcement joins the system prompt on the retry, which is the rejection'
)
async def test_bedrock_streamed_retry_with_drop_block_records_the_drop(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A streamed request retried with `drop_block` records the drop on its response, as a non-streamed one does."""

    class Quote(BaseModel):
        holds: bool

    agent = Agent(
        BedrockConverseModel('global.anthropic.claude-sonnet-5-5', provider=bedrock_provider),
        output_type=Quote,
        instructions='Check the quote.',
        model_settings={'max_tokens': 4000, 'thinking': 'xhigh'},
    )

    attempts = 0

    @agent.output_validator
    def require_second_attempt(output: Quote) -> Quote:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelRetry('Check again.')
        return output

    async def handle_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    with _enforce_thinking_binding(bedrock_provider.client) as sent:
        with pytest.warns(AnthropicStaleThinkingBlockWarning, match='rejected a replayed thinking block'):
            result = await agent.run(
                'How many positive integers below 1000 are divisible by 7 but not by 11, and what is their sum? '
                'Work it out carefully.',
                event_stream_handler=handle_events,
            )

    assert [(fields['thinking']['block_binding'], fields.get('anthropic_beta')) for fields in sent] == snapshot(
        [
            ({'prefix_mismatch_behavior': 'error'}, ['thinking-binding-controls-2026-08-01']),
            ({'prefix_mismatch_behavior': 'error'}, ['thinking-binding-controls-2026-08-01']),
            ({'prefix_mismatch_behavior': 'drop_block'}, ['thinking-binding-controls-2026-08-01']),
        ]
    )
    final = result.all_messages()[-1]
    assert isinstance(final, ModelResponse)
    assert final.provider_details == snapshot(
        {
            'input_transformations': [{'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}],
            'finish_reason': 'end_turn',
        }
    )
    assert final.metadata == {'__pydantic_ai__': {'bedrock_dropped_stale_thinking_blocks': True}}


def _reject_every_request(model: BedrockConverseModel) -> list[dict[str, Any]]:
    """Answer every request with the stale-binding 400 at `before-send`, returning the bodies sent."""
    sent: list[dict[str, Any]] = []

    def respond(request: AWSPreparedRequest, **_: object) -> AWSResponse:
        assert isinstance(request.body, bytes)
        sent.append(json.loads(request.body))
        body = json.dumps({'message': _STALE_THINKING_BLOCK_ERROR}).encode()
        headers = HTTPHeaders()
        headers['x-amzn-errortype'] = 'ValidationException'
        return AWSResponse(request.url, 400, headers, HTTPResponse(body=io.BytesIO(body), preload_content=False))

    model.client.meta.events.register_last('before-send.bedrock-runtime', respond)  # pyright: ignore[reportArgumentType]
    return sent


@pytest.mark.parametrize(
    'transformations',
    [
        pytest.param([{'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}], id='forged'),
        pytest.param(1, id='scalar'),
    ],
)
async def test_bedrock_client_history_cannot_set_the_thinking_recovery_policy(
    allow_model_requests: None, capfire: CaptureLogfire, transformations: object
):
    """`sanitize_messages` keeps `provider_details`, so a forged `input_transformations` there must not enable `drop_block`.

    The recovery policy is the reserved `__pydantic_ai__` mark, which sanitization strips. A malformed value never raises, and a retry that fails reports no drop in the trace.

    Not a VCR test: the history is synthetic (a forged `provider_details` value plus a reserved `__pydantic_ai__` mark),
    and every attempt must be rejected, which no live exchange produces, so the 400 is injected at `before-send`.
    """
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel('global.anthropic.claude-sonnet-5-5', provider=provider)
    sent = _reject_every_request(model)
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('First turn'),
        ModelResponse(
            parts=[TextPart(content='3')],
            provider_details={'input_transformations': transformations},
            metadata={'client_key': 'kept', '__pydantic_ai__': {'bedrock_dropped_stale_thinking_blocks': True}},
        ),
    ]
    with pytest.warns(UserWarning, match='Framework-reserved'):
        sanitized = sanitize_messages(history)
    sanitized_response = sanitized[1]
    assert isinstance(sanitized_response, ModelResponse)
    assert sanitized_response.metadata == {'client_key': 'kept'}

    # `filterwarnings = error` makes the failed retry raise if it warns that the run continued.
    with pytest.raises(ModelHTTPError):
        await InstrumentedModel(model).request(
            [*sanitized, ModelRequest.user_text_prompt('Second turn')], None, ModelRequestParameters()
        )
    assert _input_transformations_events(capfire) == []

    # The first request carried no drop; only the one retry after Bedrock's rejection did.
    assert ['block_binding' in json.dumps(request) for request in sent] == [False, True]


@pytest.mark.parametrize(
    ('model_name', 'message', 'fields'),
    [
        pytest.param('us.amazon.nova-micro-v1:0', _STALE_THINKING_BLOCK_ERROR, None, id='model-does-not-bind'),
        pytest.param('global.anthropic.claude-sonnet-5-5', 'Some other validation error.', None, id='unrelated-400'),
        pytest.param(
            'global.anthropic.claude-sonnet-5-5',
            _STALE_THINKING_BLOCK_ERROR,
            {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}},
            id='user-set-block-binding',
        ),
        pytest.param(
            'global.anthropic.claude-sonnet-5-5',
            _STALE_THINKING_BLOCK_ERROR,
            {'thinking': {'type': 'between_tools'}},
            id='non-adaptive-thinking',
        ),
    ],
)
async def test_bedrock_does_not_retry_other_rejections(
    allow_model_requests: None, model_name: str, message: str, fields: dict[str, Any] | None
):
    """Only a binding model's stale thinking block rejection is retried, and not when the caller set the binding.

    Not a VCR test: each case needs a different rejection (a non-binding model, an arbitrary validation message) that
    the recording account cannot produce on demand, so the 400 is injected at `before-send`.
    """
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel(model_name, provider=provider)
    calls = 0

    def reject(request: AWSPreparedRequest, **_: object) -> AWSResponse:
        nonlocal calls
        calls += 1
        body = json.dumps({'message': message}).encode()
        headers = HTTPHeaders()
        headers['x-amzn-errortype'] = 'ValidationException'
        return AWSResponse(request.url, 400, headers, HTTPResponse(body=io.BytesIO(body), preload_content=False))

    model.client.meta.events.register_last('before-send.bedrock-runtime', reject)  # pyright: ignore[reportArgumentType]
    settings = BedrockModelSettings(bedrock_additional_model_requests_fields=fields) if fields else None
    with pytest.raises(ModelHTTPError):
        await model.request([ModelRequest.user_text_prompt('Hello')], settings, ModelRequestParameters())
    assert calls == 1


@pytest.mark.parametrize(
    ('model_name', 'fields'),
    [
        pytest.param(
            'global.anthropic.claude-sonnet-5-5',
            {'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'error'}}},
            id='block-binding',
        ),
        pytest.param(
            'global.anthropic.claude-sonnet-5-5', {'thinking': {'type': 'between_tools'}}, id='non-adaptive-thinking'
        ),
        pytest.param('us.amazon.nova-micro-v1:0', None, id='model-does-not-bind'),
    ],
)
async def test_bedrock_remembered_drop_yields_to_the_callers_opt_out(
    allow_model_requests: None, model_name: str, fields: dict[str, Any] | None
):
    """A recovered conversation asks for the drop up front, unless the request sets its own `block_binding` or thinking type,
    or goes to a model that doesn't bind thinking blocks.

    Not a VCR test: the 400 is injected at `before-send`, as in the other tests that need every attempt rejected.
    """
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel(model_name, provider=provider)
    sent = _reject_every_request(model)
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('First turn'),
        ModelResponse(
            parts=[TextPart(content='3')],
            metadata={'__pydantic_ai__': {'bedrock_dropped_stale_thinking_blocks': True}},
        ),
        ModelRequest.user_text_prompt('Second turn'),
    ]
    settings = BedrockModelSettings(bedrock_additional_model_requests_fields=fields) if fields else None
    with pytest.raises(ModelHTTPError):
        await model.request(history, settings, ModelRequestParameters())

    assert [request.get('additionalModelRequestFields') for request in sent] == [fields]
