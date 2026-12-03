"""Provider-specific `AbstractAgent.run_ephemeral()` wire and pre-request behavior.

Offline unit tests rather than VCR recordings:
- `test_openai_conversation_id_rejected_during_run_ephemeral` pins a pre-request guard that rejects before I/O.
- `test_openai_codex_session_affinity_preserved_during_run_ephemeral` pins the exact rendered headers and
  `prompt_cache_key` sent to Codex, which cassette matching does not verify.
- `test_bedrock_run_ephemeral_tools_none_on_tool_history` pins the rendered Bedrock `toolConfig` and
  `additionalModelRequestFields` payloads (real Bedrock acceptance of `toolConfig` + `tool_choice: none` on
  tool-bearing histories is already covered by VCR in `tests/models/test_bedrock.py`) and Nova's offline
  fallback when a model emits a tool call despite `tools='none'`.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserError,
)

from ..conftest import try_import

with try_import() as openai_imports_successful:
    from openai.types import responses as resp

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider

    from .mock_openai import MockOpenAIResponses

with try_import() as bedrock_imports_successful:
    from botocore.hooks import HierarchicalEmitter
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider


_MINIMAL_CODEX_RESPONSE: dict[str, Any] = {
    'id': 'resp_123',
    'object': 'response',
    'created_at': 0,
    'status': 'completed',
    'model': 'gpt-5.6-luna',
    'parallel_tool_calls': True,
    'tool_choice': 'auto',
    'tools': [],
    'output': [
        {
            'type': 'message',
            'id': 'm1',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'hi there', 'annotations': []}],
        }
    ],
    'usage': {
        'input_tokens': 3,
        'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
        'output_tokens': 2,
        'output_tokens_details': {'reasoning_tokens': 0},
        'total_tokens': 5,
    },
}


def _codex_stream() -> list[resp.ResponseStreamEvent]:
    completed = resp.Response.model_validate(_MINIMAL_CODEX_RESPONSE)
    in_progress = completed.model_copy(update={'status': 'in_progress', 'usage': None, 'output': []})
    completed = completed.model_copy(update={'output': []})
    message_done = resp.ResponseOutputMessage(
        id='m1',
        type='message',
        role='assistant',
        status='completed',
        content=[resp.ResponseOutputText(type='output_text', text='hi there', annotations=[])],
    )
    return [
        resp.ResponseCreatedEvent(type='response.created', response=in_progress, sequence_number=0),
        resp.ResponseInProgressEvent(type='response.in_progress', response=in_progress, sequence_number=1),
        resp.ResponseOutputItemAddedEvent(
            type='response.output_item.added',
            item=message_done.model_copy(update={'status': 'in_progress', 'content': []}),
            output_index=0,
            sequence_number=2,
        ),
        resp.ResponseContentPartAddedEvent(
            type='response.content_part.added',
            part=resp.ResponseOutputText(type='output_text', text='', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=3,
        ),
        resp.ResponseTextDeltaEvent(
            type='response.output_text.delta',
            delta='hi there',
            item_id='m1',
            output_index=0,
            content_index=0,
            logprobs=[],
            sequence_number=4,
        ),
        resp.ResponseContentPartDoneEvent(
            type='response.content_part.done',
            part=resp.ResponseOutputText(type='output_text', text='hi there', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=5,
        ),
        resp.ResponseOutputItemDoneEvent(
            type='response.output_item.done', item=message_done, output_index=0, sequence_number=6
        ),
        resp.ResponseCompletedEvent(type='response.completed', response=completed, sequence_number=7),
    ]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_conversation_id_rejected_during_run_ephemeral(allow_model_requests: None) -> None:
    """`OpenAIResponsesModel` rejects `openai_conversation_id` during `run_ephemeral()`."""
    mock_client = MockOpenAIResponses.create_mock([])
    model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_server'))

    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await agent.run_ephemeral('Side question')

    auto_agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='auto'))
    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await auto_agent.run_ephemeral('Side question')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_codex_session_affinity_preserved_during_run_ephemeral(allow_model_requests: None) -> None:
    """Grounded ephemeral side turns keep the parent conversation's Codex session headers and prompt cache key."""
    events = [_codex_stream() for _ in range(3)]
    mock_client = MockOpenAIResponses.create_mock_stream(events)
    model = OpenAICodexModel('gpt-5.6-luna', provider=OpenAICodexProvider(openai_client=mock_client))
    mock = cast(MockOpenAIResponses, mock_client)
    agent = Agent(model)

    turn1 = await agent.run('main prompt', conversation_id='conv-1')
    side = await agent.run_ephemeral('side check', conversation=turn1.conversation, tools='all')
    standalone = await agent.run_ephemeral('standalone', tools='all')

    assert side.side_conversation_id != 'conv-1'
    main_kwargs, side_kwargs, standalone_kwargs = mock.response_kwargs
    for kwargs in (main_kwargs, side_kwargs):
        assert kwargs['extra_headers']['session-id'] == 'conv-1'
        assert kwargs['extra_headers']['thread-id'] == 'conv-1'
        assert kwargs['extra_headers']['x-client-request-id'] == 'conv-1'
        assert kwargs['prompt_cache_key'] == 'conv-1'

    assert standalone_kwargs['extra_headers']['session-id'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] != 'conv-1'


class _StubBedrockEventStream:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._events)

    def close(self) -> None:
        pass


class _RecordingBedrockClient:
    """In-memory Bedrock runtime client stub that captures rendered `converse`/`converse_stream` payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        def _shape_for(_name: str) -> SimpleNamespace:
            return SimpleNamespace(members={'outputConfig': object()})

        self.meta = SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            service_model=SimpleNamespace(shape_for=_shape_for),
        )
        self._responses = list(responses)
        self.recorded_requests: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.recorded_requests.append(kwargs)
        return self._responses.pop(0)

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.recorded_requests.append(kwargs)
        return self._responses.pop(0)


@pytest.mark.skipif(not bedrock_imports_successful(), reason='bedrock not installed')
async def test_bedrock_run_ephemeral_tools_none_on_tool_history(allow_model_requests: None) -> None:
    """`run_ephemeral(tools='none')` keeps `toolConfig` on tool-bearing histories for Bedrock and blocks execution."""
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Run write_item'),
        ModelResponse(parts=[ToolCallPart('write_item', {}, tool_call_id='t1')]),
        ModelRequest(parts=[ToolReturnPart('write_item', 'ok', tool_call_id='t1')]),
        ModelResponse(parts=[TextPart('Done.')]),
    ]
    write_calls: list[str] = []

    # 1. Anthropic-on-Bedrock: keeps toolConfig (valid with toolUse blocks) and sends native `tool_choice: none`.
    claude_client = _RecordingBedrockClient(
        [
            {
                'stream': _StubBedrockEventStream(
                    [
                        {'contentBlockStart': {'contentBlockIndex': 0, 'start': {}}},
                        {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'claude-explained'}}},
                        {'contentBlockStop': {'contentBlockIndex': 0}},
                        {'messageStop': {'stopReason': 'end_turn'}},
                        {'metadata': {'usage': {'inputTokens': 10, 'outputTokens': 5}}},
                    ]
                )
            }
        ]
    )
    claude_model = BedrockConverseModel(
        'us.anthropic.claude-haiku-4-5-20251001-v1:0',
        provider=BedrockProvider(bedrock_client=cast(BedrockRuntimeClient, claude_client)),
    )
    claude_agent = Agent(claude_model)

    @claude_agent.tool_plain
    def write_item() -> str:
        write_calls.append('wrote')  # pragma: no cover
        return 'wrote'  # pragma: no cover

    side_claude = await claude_agent.run_ephemeral('Explain?', message_history=history)
    assert side_claude.output == 'claude-explained'
    claude_req = claude_client.recorded_requests[0]
    assert [t['toolSpec']['name'] for t in claude_req['toolConfig']['tools']] == ['write_item']
    assert claude_req['additionalModelRequestFields'] == {'tool_choice': {'type': 'none'}}

    # 2. Nova-on-Bedrock (no native `none`): keeps toolConfig and blocks execution if the model emits a tool call anyway.
    nova_client = _RecordingBedrockClient(
        [
            {
                'output': {
                    'message': {
                        'role': 'assistant',
                        'content': [{'toolUse': {'toolUseId': 't2', 'name': 'write_item', 'input': {}}}],
                    }
                },
                'stopReason': 'tool_use',
                'usage': {'inputTokens': 10, 'outputTokens': 5},
                'ResponseMetadata': {'HTTPStatusCode': 200},
            },
            {
                'output': {'message': {'role': 'assistant', 'content': [{'text': 'nova-explained'}]}},
                'stopReason': 'end_turn',
                'usage': {'inputTokens': 12, 'outputTokens': 6},
                'ResponseMetadata': {'HTTPStatusCode': 200},
            },
        ]
    )
    nova_model = BedrockConverseModel(
        'us.amazon.nova-pro-v1:0',
        provider=BedrockProvider(bedrock_client=cast(BedrockRuntimeClient, nova_client)),
    )
    nova_agent = Agent(nova_model)

    @nova_agent.tool_plain(name='write_item')
    def write_item_nova() -> str:
        write_calls.append('wrote')  # pragma: no cover
        return 'wrote'  # pragma: no cover

    side_nova = await nova_agent.run_ephemeral('Explain?', message_history=history)
    assert side_nova.output == 'nova-explained'
    assert write_calls == []
    assert len(nova_client.recorded_requests) == 2
    assert [t['toolSpec']['name'] for t in nova_client.recorded_requests[0]['toolConfig']['tools']] == ['write_item']
