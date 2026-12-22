"""Tests for Claude 5.6's `schema_enforcement_failed` stop reason: error finish, discard, and retry.

The unit tests run against mock clients; the `live` tests replay cassettes recorded against the API with
Anthropic's published trigger schema for output it cannot enforce.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent, NativeOutput, ToolDefinition, ToolOutput
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.usage import RequestUsage

from ...conftest import message, try_import
from ..test_anthropic import MockAnthropic, completion_message

with try_import() as imports_successful:
    import httpx2
    from anthropic import AsyncAnthropic, AsyncAnthropicBedrock
    from anthropic.types.beta import (
        BetaInputJSONDelta,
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
        BetaThinkingBlock,
        BetaToolUseBlock,
        BetaUsage,
    )
    from anthropic.types.beta.beta_raw_message_delta_event import Delta

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.profiles.anthropic import AnthropicModelProfile
    from pydantic_ai.providers.anthropic import AnthropicProvider

    MockRawMessageStreamEvent = BetaRawMessageStreamEvent | Exception

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')


async def test_anthropic_schema_enforcement_failed_maps_to_error(allow_model_requests: None):
    """Claude 5.6's `schema_enforcement_failed` stop reason is an error finish, not a normal stop.

    Structured outputs on Claude Opus 5.6 and Sonnet 5.6 can end with this stop reason and output that
    doesn't match the schema. The SDK's stop-reason literal doesn't list it yet, so the mock message is
    built with `model_construct`, the same non-validating parse the SDK applies to responses.
    https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6#schema-checks
    """
    mock_client = MockAnthropic.create_mock(
        BetaMessage.model_construct(
            id='msg_schema_failed',
            content=[
                BetaThinkingBlock(signature='sig', thinking='hmm', type='thinking'),
                BetaTextBlock(text='{"x": }', type='text'),
            ],
            model='claude-opus-5-6',
            role='assistant',
            stop_reason='schema_enforcement_failed',
            stop_sequence=None,
            type='message',
            usage=BetaUsage(input_tokens=8, output_tokens=0),
        )
    )
    m = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=mock_client))

    response = await m.request(
        [ModelRequest(parts=[UserPromptPart(content='give me an x')])],
        {},
        ModelRequestParameters(
            output_mode='tool',
            output_tools=[
                ToolDefinition(
                    name='final_result',
                    parameters_json_schema={
                        'type': 'object',
                        'properties': {'x': {'type': 'integer'}},
                        'required': ['x'],
                        'additionalProperties': False,
                    },
                )
            ],
        ),
    )

    assert response.finish_reason == 'error'
    assert response.provider_details == {'finish_reason': 'schema_enforcement_failed'}
    # Anthropic's recovery guidance is to discard the response outright: every part is dropped.
    assert response.parts == []


async def test_anthropic_schema_enforcement_failed_maps_to_error_streaming(allow_model_requests: None):
    """The streaming form of `schema_enforcement_failed` is an error finish too."""
    delta = Delta.model_construct(
        stop_reason='schema_enforcement_failed', stop_sequence=None, stop_details=None, container=None
    )
    stream: list[MockRawMessageStreamEvent] = [
        BetaRawMessageStartEvent(
            type='message_start',
            message=BetaMessage(
                id='msg_schema_failed_stream',
                content=[],
                model='claude-sonnet-5-6',
                role='assistant',
                stop_reason=None,
                type='message',
                usage=BetaUsage(input_tokens=8, output_tokens=0),
            ),
        ),
        BetaRawMessageDeltaEvent(
            type='message_delta', delta=delta, usage=BetaMessageDeltaUsage(input_tokens=8, output_tokens=0)
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]
    stream.insert(
        1,
        BetaRawContentBlockStartEvent(
            type='content_block_start', index=0, content_block=BetaTextBlock(type='text', text='')
        ),
    )
    stream.insert(
        2,
        BetaRawContentBlockDeltaEvent(
            type='content_block_delta', index=0, delta=BetaTextDelta(type='text_delta', text='{"x": }')
        ),
    )
    stream.insert(3, BetaRawContentBlockStopEvent(type='content_block_stop', index=0))
    mock_client = MockAnthropic.create_stream_mock(stream)
    m = AnthropicModel('claude-sonnet-5-6', provider=AnthropicProvider(anthropic_client=mock_client))

    async with m.request_stream(
        [ModelRequest(parts=[UserPromptPart(content='give me an x')])],
        {},
        ModelRequestParameters(
            output_mode='tool',
            output_tools=[
                ToolDefinition(
                    name='final_result',
                    parameters_json_schema={
                        'type': 'object',
                        'properties': {'x': {'type': 'integer'}},
                        'required': ['x'],
                        'additionalProperties': False,
                    },
                )
            ],
        ),
    ) as streamed:
        async for _ in streamed:  # pragma: no branch
            pass
        response = streamed.get()

    assert response.finish_reason == 'error'
    assert response.provider_details == {'finish_reason': 'schema_enforcement_failed'}
    assert response.parts == []


async def test_anthropic_schema_enforcement_failed_output_is_retried(allow_model_requests: None):
    """A structured run whose first response ends `schema_enforcement_failed` retries and never returns the broken output.

    The failed response's text is discarded, so output validation fails on the missing output and retries
    as any invalid output does, and the run only returns the second, valid response.
    """

    class Answer(BaseModel):
        x: int

    failed = BetaMessage.model_construct(
        id='msg_schema_failed',
        content=[BetaTextBlock(text='{"x": }', type='text')],
        model='claude-opus-5-6',
        role='assistant',
        stop_reason='schema_enforcement_failed',
        stop_sequence=None,
        type='message',
        usage=BetaUsage(input_tokens=8, output_tokens=0),
    )
    valid = completion_message(
        [BetaTextBlock(text='{"x": 1}', type='text')], BetaUsage(input_tokens=8, output_tokens=10)
    )
    mock_client = MockAnthropic.create_mock([failed, valid])
    m = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m, output_type=Answer)

    result = await agent.run('give me an x')

    assert result.output == Answer(x=1)
    assert [isinstance(msg, ModelResponse) for msg in result.all_messages()] == [False, True, False, True]
    first = message(result.all_messages(), ModelResponse, index=1)
    assert first.finish_reason == 'error'
    assert first.provider_details == {'finish_reason': 'schema_enforcement_failed'}
    assert first.parts == []


async def test_anthropic_schema_enforcement_failed_retries_when_output_allows_none(allow_model_requests: None):
    """A discarded `schema_enforcement_failed` response is retried even when the output type allows `None`.

    The model tried to produce the output and failed the schema, so the empty discarded response is an
    error to retry, not a valid `None` result.
    """

    class Answer(BaseModel):
        x: int

    failed = BetaMessage.model_construct(
        id='msg_schema_failed',
        content=[BetaTextBlock(text='{"x": }', type='text')],
        model='claude-opus-5-6',
        role='assistant',
        stop_reason='schema_enforcement_failed',
        stop_sequence=None,
        type='message',
        usage=BetaUsage(input_tokens=8, output_tokens=0),
    )
    valid = completion_message(
        [BetaTextBlock(text='{"result": {"kind": "Answer", "data": {"x": 1}}}', type='text')],
        BetaUsage(input_tokens=8, output_tokens=10),
    )
    mock_client = MockAnthropic.create_mock([failed, valid])
    m = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m, output_type=Answer | None)

    result = await agent.run('give me an x')

    assert result.output == Answer(x=1)


async def test_anthropic_schema_enforcement_failed_tool_call_is_not_executed(allow_model_requests: None):
    """A non-structured run never runs the failed response's tool calls: the discarded response retries.

    Anthropic's recovery guidance is to discard the response outright. What survives is an `error` finish
    with no actionable output, so the agent sends its retry prompt and the run only returns the second
    response; the tool the failed response asked for is not executed.
    """
    calls: list[str] = []

    failed = BetaMessage.model_construct(
        id='msg_schema_failed',
        content=[BetaToolUseBlock(id='toolu_1', input={'value': 'x'}, name='lookup', type='tool_use')],
        model='claude-opus-5-6',
        role='assistant',
        stop_reason='schema_enforcement_failed',
        stop_sequence=None,
        type='message',
        usage=BetaUsage(input_tokens=8, output_tokens=0),
    )
    valid = completion_message([BetaTextBlock(text='done', type='text')], BetaUsage(input_tokens=8, output_tokens=10))
    mock_client = MockAnthropic.create_mock([failed, valid])
    m = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def lookup(value: str) -> str:  # pragma: no cover
        calls.append(value)
        return 'found'

    result = await agent.run('look up x')

    assert result.output == 'done'
    assert calls == []


@pytest.mark.vcr
@pytest.mark.parametrize('model_name', ['claude-opus-5-6', 'claude-sonnet-5-6'])
async def test_anthropic_schema_enforcement_failed_live(
    allow_model_requests: None, anthropic_api_key: str, model_name: str
):
    """A schema the API can't enforce ends the response `schema_enforcement_failed`, and its text is discarded.

    The recursive schema is the published trigger; recorded against the live API.
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches
    """
    from pydantic_ai.models import OutputObjectDefinition

    # The client-side limit check would reject this schema before sending, so opt out of it to record
    # the API's own response to a schema it accepts but cannot enforce.
    m = AnthropicModel(
        model_name,
        provider=AnthropicProvider(api_key=anthropic_api_key),
        profile=AnthropicModelProfile(anthropic_enforces_strict_schema_limits=False),
    )
    recursive = {
        'type': 'object',
        'properties': {'next': {'$ref': '#'}},
        'required': ['next'],
        'additionalProperties': False,
    }
    params = ModelRequestParameters(
        output_mode='native', output_object=OutputObjectDefinition(json_schema=recursive, strict=True)
    )

    response = await m.request(
        [ModelRequest(parts=[UserPromptPart(content='Extract anything you like as JSON.')])],
        {'max_tokens': 1024},
        params,
    )

    assert response.finish_reason == 'error'
    assert response.provider_details == {'finish_reason': 'schema_enforcement_failed'}
    # The recordings carry a thinking block, so empty parts prove the discard ran.
    assert response.parts == []


@pytest.mark.vcr
async def test_anthropic_schema_enforcement_failed_live_streaming(allow_model_requests: None, anthropic_api_key: str):
    """The streaming form of the live trigger discards its text too."""
    from pydantic_ai.models import OutputObjectDefinition

    m = AnthropicModel(
        'claude-sonnet-5-6',
        provider=AnthropicProvider(api_key=anthropic_api_key),
        profile=AnthropicModelProfile(anthropic_enforces_strict_schema_limits=False),
    )
    recursive = {
        'type': 'object',
        'properties': {'next': {'$ref': '#'}},
        'required': ['next'],
        'additionalProperties': False,
    }
    params = ModelRequestParameters(
        output_mode='native', output_object=OutputObjectDefinition(json_schema=recursive, strict=True)
    )

    async with m.request_stream(
        [ModelRequest(parts=[UserPromptPart(content='Extract anything you like as JSON.')])],
        {'max_tokens': 1024},
        params,
    ) as streamed:
        async for _ in streamed:  # pragma: no branch
            pass
        response = streamed.get()

    assert response.finish_reason == 'error'
    # The recordings carry a thinking block, so empty parts prove the discard ran.
    assert response.parts == []


def _failed_stream(content_block: object, delta: object) -> Sequence[MockRawMessageStreamEvent]:
    stream: Sequence[MockRawMessageStreamEvent] = [
        BetaRawMessageStartEvent(
            type='message_start',
            message=BetaMessage.model_construct(
                id='msg_schema_failed',
                content=[],
                model='claude-sonnet-5-6',
                role='assistant',
                stop_reason=None,
                stop_sequence=None,
                type='message',
                usage=BetaUsage(input_tokens=8, output_tokens=0),
            ),
        ),
        BetaRawContentBlockStartEvent(type='content_block_start', index=0, content_block=content_block),  # pyright: ignore[reportArgumentType]
        BetaRawContentBlockDeltaEvent(type='content_block_delta', index=0, delta=delta),  # pyright: ignore[reportArgumentType]
        BetaRawContentBlockStopEvent(type='content_block_stop', index=0),
        BetaRawMessageDeltaEvent(
            type='message_delta',
            delta=Delta.model_construct(stop_reason='schema_enforcement_failed', stop_sequence=None),
            usage=BetaMessageDeltaUsage(input_tokens=8, output_tokens=0),
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]
    return stream


async def test_run_stream_output_tool_names_the_discarded_response(allow_model_requests: None):
    """A streamed output-tool response discarded for `schema_enforcement_failed` fails `get_output()` clearly.

    Mocked, not VCR: run_stream validation is deterministic from the events, and the wire shape of the stop
    reason is covered by the live recordings above.
    """

    class Answer(BaseModel):
        x: int

    stream = _failed_stream(
        BetaToolUseBlock(id='toolu_1', input={}, name='final_result', type='tool_use'),
        BetaInputJSONDelta(type='input_json_delta', partial_json='{"x": 1}'),
    )
    m = AnthropicModel(
        'claude-sonnet-5-6',
        provider=AnthropicProvider(anthropic_client=MockAnthropic.create_stream_mock(stream)),
    )
    agent = Agent(m, output_type=ToolOutput(Answer))

    with pytest.raises(UnexpectedModelBehavior, match=r'schema_enforcement_failed.*discarded'):
        async with agent.run_stream('give me an x') as result:
            await result.get_output()


async def test_run_stream_native_output_names_the_discarded_response(allow_model_requests: None):
    """A streamed native-output response discarded for `schema_enforcement_failed` fails `get_output()` clearly.

    Mocked, not VCR: run_stream validation is deterministic from the events, and the wire shape of the stop
    reason is covered by the live recordings above.
    """

    class Answer(BaseModel):
        x: int

    stream = _failed_stream(
        BetaTextBlock(text='', type='text'),
        BetaTextDelta(type='text_delta', text='{"x": 1}'),
    )
    m = AnthropicModel(
        'claude-sonnet-5-6',
        provider=AnthropicProvider(anthropic_client=MockAnthropic.create_stream_mock(stream)),
    )
    agent = Agent(m, output_type=NativeOutput(Answer))

    with pytest.raises(UnexpectedModelBehavior, match=r'schema_enforcement_failed.*discarded'):
        async with agent.run_stream('give me an x') as result:
            await result.get_output()


async def test_anthropic_schema_enforcement_failed_retry_on_model_errors(allow_model_requests: None):
    """`RetryOnModelErrors` resends the request without adding the failed response to history and preserves its usage.

    Matches Anthropic's Structured Outputs v2 recovery guidance: discard the response, do not run its tool calls,
    leave it out of conversation history, keep its usage, and retry the valid request.
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches#how-to-recover
    """

    class Answer(BaseModel):
        x: int

    tool_calls: list[str] = []
    responses = iter(
        [
            {
                'id': 'msg_schema_failed',
                'type': 'message',
                'role': 'assistant',
                'model': 'claude-opus-5-6',
                'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'lookup', 'input': {'value': 'x'}}],
                'stop_reason': 'schema_enforcement_failed',
                'stop_sequence': None,
                'usage': {'input_tokens': 10, 'output_tokens': 3},
            },
            {
                'id': 'msg_ok',
                'type': 'message',
                'role': 'assistant',
                'model': 'claude-opus-5-6',
                'content': [{'type': 'text', 'text': '{"x": 1}'}],
                'stop_reason': 'end_turn',
                'stop_sequence': None,
                'usage': {'input_tokens': 10, 'output_tokens': 7},
            },
        ]
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=next(responses))

    client = AsyncAnthropic(api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    m = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(m, output_type=Answer, capabilities=[RetryOnModelErrors(initial_delay=0)])

    @agent.tool_plain
    def lookup(value: str) -> str:  # pragma: no cover
        tool_calls.append(value)
        return 'found'

    result = await agent.run('give me an x', model_settings={'max_tokens': 1024})

    assert result.output == Answer(x=1)
    assert tool_calls == []
    # The failed response was discarded before entering conversation history, and its billed usage is preserved.
    assert [type(msg) for msg in result.all_messages()] == [ModelRequest, ModelResponse]
    assert result.usage.input_tokens == 20
    assert result.usage.output_tokens == 10
    assert [(a.model_name, a.outcome) for a in result.response.failed_attempts or []] == [
        ('claude-opus-5-6', 'rejected')
    ]


async def test_anthropic_bedrock_schema_enforcement_failed_retry_on_model_errors(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """`RetryOnModelErrors` retries Bedrock's 400 schema enforcement failure, matching Claude API parity.

    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches#where-the-result-differs
    """
    monkeypatch.delenv('AWS_BEARER_TOKEN_BEDROCK', raising=False)

    class Answer(BaseModel):
        x: int

    responses = iter(
        [
            httpx2.Response(
                400,
                json={'message': 'The response could not be completed to match the schema.'},
                headers={
                    'x-amzn-errortype': 'ValidationException:http://internal.amazon.com/coral/com.amazon.coral.validate/'
                },
            ),
            httpx2.Response(
                200,
                json={
                    'id': 'msg_ok',
                    'type': 'message',
                    'role': 'assistant',
                    'model': 'us.anthropic.claude-opus-5-6-v1',
                    'content': [{'type': 'text', 'text': '{"x": 1}'}],
                    'stop_reason': 'end_turn',
                    'stop_sequence': None,
                    'usage': {'input_tokens': 10, 'output_tokens': 7},
                },
            ),
        ]
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return next(responses)

    client = AsyncAnthropicBedrock(
        aws_region='us-east-1',
        aws_access_key='test',
        aws_secret_key='test',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    m = AnthropicModel('us.anthropic.claude-opus-5-6-v1', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(m, output_type=Answer, capabilities=[RetryOnModelErrors(initial_delay=0)])

    result = await agent.run('give me an x', model_settings={'max_tokens': 1024})

    assert result.output == Answer(x=1)
    assert [(a.model_name, a.outcome) for a in result.response.failed_attempts or []] == [
        ('us.anthropic.claude-opus-5-6-v1', 'error')
    ]


async def test_anthropic_schema_enforcement_failed_open_tool_block_streaming(allow_model_requests: None):
    """A stream whose tool-call block stays open before `schema_enforcement_failed` still discards all parts and keeps usage.

    https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches#what-the-response-looks-like
    """
    stream: Sequence[MockRawMessageStreamEvent] = [
        BetaRawMessageStartEvent(
            type='message_start',
            message=BetaMessage.model_construct(
                id='msg_open_tool',
                content=[],
                model='claude-sonnet-5-6',
                role='assistant',
                stop_reason=None,
                stop_sequence=None,
                type='message',
                usage=BetaUsage(input_tokens=12, output_tokens=0),
            ),
        ),
        BetaRawContentBlockStartEvent(
            type='content_block_start',
            index=0,
            content_block=BetaToolUseBlock(id='toolu_1', input={}, name='lookup', type='tool_use'),
        ),
        BetaRawContentBlockDeltaEvent(
            type='content_block_delta',
            index=0,
            delta=BetaInputJSONDelta(type='input_json_delta', partial_json='{"value": "unclosed'),
        ),
        # No `content_block_stop`: Anthropic documents that a tool call block can stay open on failure.
        BetaRawMessageDeltaEvent(
            type='message_delta',
            delta=Delta.model_construct(stop_reason='schema_enforcement_failed', stop_sequence=None),
            usage=BetaMessageDeltaUsage(input_tokens=12, output_tokens=5),
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]
    m = AnthropicModel(
        'claude-sonnet-5-6',
        provider=AnthropicProvider(anthropic_client=MockAnthropic.create_stream_mock(stream)),
    )

    async with m.request_stream(
        [ModelRequest(parts=[UserPromptPart(content='look up x')])],
        {},
        ModelRequestParameters(),
    ) as streamed:
        async for _ in streamed:  # pragma: no branch
            pass
        response = streamed.get()

    assert response.finish_reason == 'error'
    assert response.provider_details == {'finish_reason': 'schema_enforcement_failed'}
    assert response.parts == []
    assert response.usage == RequestUsage(
        input_tokens=12, output_tokens=5, details={'input_tokens': 12, 'output_tokens': 5}
    )
