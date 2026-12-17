"""Replaying a history in which the Anthropic advisor tool ran, on requests that don't include `AdvisorTool`.

https://github.com/pydantic/pydantic-ai/issues/16368
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import AbstractNativeTool, AdvisorTool
from pydantic_ai.settings import ModelSettings

from ...conftest import RequestCapture, try_import
from ..conftest import AnthropicModelFactory, message_shape
from ..test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

with try_import() as imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')


def _thinking(content: str) -> ThinkingPart:
    return ThinkingPart(content, signature=f'sig-{content}', provider_name='anthropic')


def _redacted() -> ThinkingPart:
    return ThinkingPart('', id='redacted_thinking', signature='data', provider_name='anthropic')


def _call() -> NativeToolCallPart:
    return NativeToolCallPart(tool_name=AdvisorTool.kind, tool_call_id='adv_1', provider_name='anthropic')


def _return() -> NativeToolReturnPart:
    return NativeToolReturnPart(
        tool_name=AdvisorTool.kind,
        content={'type': 'advisor_result', 'text': 'advice'},
        tool_call_id='adv_1',
        provider_name='anthropic',
    )


async def _sent_blocks(allow_advisor: bool, parts: list[ModelResponsePart]) -> list[str]:
    """The assistant blocks sent for `parts`, each thinking block with its content and signature."""
    client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(anthropic_client=client))
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('q'),
        ModelResponse(parts=parts, provider_name='anthropic'),
        ModelRequest.user_text_prompt('next'),
    ]
    native_tools: list[AbstractNativeTool] = [AdvisorTool(model='claude-opus-5-5')] if allow_advisor else []
    await model.request(history, None, ModelRequestParameters(native_tools=native_tools))
    (sent,) = get_mock_chat_completion_kwargs(client)
    return [
        ':'.join(block[key] for key in ('type', 'thinking', 'signature', 'data') if key in block)
        for message in sent['messages']
        if message['role'] == 'assistant'
        for block in message['content']
    ]


@dataclass(frozen=True)
class Case:
    id: str
    parts: list[ModelResponsePart]
    expected: list[str]


A = 'thinking:a:sig-a'
B = 'thinking:b:sig-b'

CASES = [
    Case('adjacent', [_thinking('a'), _call(), _return(), _thinking('b'), TextPart('x')], [A, 'text']),
    Case(
        'contiguous-run',
        [_thinking('a'), _call(), _return(), _call(), _return(), _thinking('b'), _thinking('c'), TextPart('x')],
        [A, 'text'],
    ),
    Case(
        'after-redacted',
        [_redacted(), _call(), _return(), _thinking('b'), TextPart('x')],
        ['redacted_thinking:data', 'text'],
    ),
    Case('redacted-after', [_thinking('a'), _call(), _return(), _redacted(), TextPart('x')], [A, 'text']),
    Case(
        'text-before-call',
        [_thinking('a'), TextPart('x'), _call(), _return(), _thinking('b'), TextPart('y')],
        [A, 'text', B, 'text'],
    ),
    Case(
        'text-after-result',
        [_thinking('a'), _call(), _return(), TextPart('x'), _thinking('b'), TextPart('y')],
        [A, 'text', B, 'text'],
    ),
    Case(
        'later-thinking-after-an-omitted-one',
        [_thinking('a'), _call(), _return(), _thinking('c'), TextPart('x'), _thinking('b'), TextPart('y')],
        [A, 'text', B, 'text'],
    ),
    Case('thinking-only-before-call', [_thinking('a'), _call(), _return(), TextPart('x')], [A, 'text']),
    Case('result-of-earlier-call', [_return(), _thinking('b'), TextPart('x')], [B, 'text']),
]


@pytest.mark.parametrize('case', CASES, ids=lambda case: case.id)
async def test_replay_without_advisor_tool(allow_model_requests: None, case: Case):
    """Not a VCR test: these histories are built by hand, as a live model doesn't reliably produce each shape."""
    assert await _sent_blocks(False, case.parts) == case.expected


async def test_replay_with_advisor_tool_keeps_all_blocks(allow_model_requests: None):
    """Not a VCR test: the history carries made-up signatures, which the API would reject with the tool active."""
    parts: list[ModelResponsePart] = [_thinking('a'), _call(), _return(), _thinking('b'), TextPart('x')]
    assert await _sent_blocks(True, parts) == snapshot(
        ['thinking:a:sig-a', 'server_tool_use', 'advisor_tool_result', 'thinking:b:sig-b', 'text']
    )


def _assistant_blocks(request_capture: RequestCapture) -> list[list[str]]:
    """The block types of each assistant turn in the last request sent."""
    return [types for role, types in message_shape(request_capture.body(index=-1)) if role == 'assistant']


@pytest.mark.vcr()
@pytest.mark.moves_cache_prefix(reason='the follow-up runs leave out `AdvisorTool`, which is what is under test')
async def test_advisor_history_reused_without_advisor_tool(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The API accepts the history, both mid tool loop and after a finished run."""
    model = anthropic_model('claude-haiku-5-5', capture=True)
    settings = ModelSettings(thinking=True)

    def get_exponent() -> int:
        """Return the number of extra days."""
        return 61

    with_advisor = Agent(model, tools=[get_exponent], capabilities=[NativeTool(AdvisorTool(model='claude-opus-5-5'))])
    first = await with_advisor.run(
        'Work out which weekday it was 1000 days before a Friday. Consult your advisor once first, '
        'check its advice carefully, then call get_exponent and add it to the day count.',
        model_settings=settings,
    )
    history = first.all_messages()
    assert [type(part).__name__ for part in history[1].parts] == snapshot(
        ['ThinkingPart', 'NativeToolCallPart', 'NativeToolReturnPart', 'ThinkingPart', 'ToolCallPart']
    )

    without_advisor = Agent(model, tools=[get_exponent])
    # Up to the tool result, so the advisor turn is the tail of a tool loop.
    await without_advisor.run(message_history=history[:3], model_settings=settings)
    assert _assistant_blocks(request_capture) == snapshot([['thinking', 'tool_use']])
    assert request_capture.body(index=-1)['thinking'] == snapshot({'type': 'adaptive', 'display': 'summarized'})

    await without_advisor.run('Now say it in five words.', message_history=history, model_settings=settings)
    assert _assistant_blocks(request_capture) == snapshot([['thinking', 'tool_use'], ['thinking', 'text']])
    assert request_capture.body(index=-1)['thinking'] == snapshot({'type': 'adaptive', 'display': 'summarized'})
