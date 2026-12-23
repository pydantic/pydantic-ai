"""OpenRouter can resume text or reasoning after the other kind in one stream when `reasoning_details` arrive.

The resumed content must start a new part: the earlier part has already ended, and UI adapters reject a delta
on an ended part (#19869). Mock-based rather than VCR — no recorded OpenRouter stream interleaves
`reasoning_details` with text, so the chunks are hand-built.
"""

from __future__ import annotations as _annotations

from typing import Any

import pytest

from pydantic_ai import ModelRequest, PartDeltaEvent, PartEndEvent, TextPart, ThinkingPart
from pydantic_ai.direct import model_request_stream

from ..._inline_snapshot import snapshot
from ...conftest import try_import

with try_import() as imports_successful:
    from openai.types.chat import ChatCompletionChunk

    from pydantic_ai.models.openrouter import OpenRouterModel, _OpenRouterChatCompletionChunk  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    from ..mock_openai import MockOpenAI

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def _thinking_part(content: str) -> ThinkingPart:
    return ThinkingPart(
        content=content,
        provider_name='openrouter',
        provider_details={'format': 'unknown', 'index': 0, 'type': 'reasoning.text'},
    )


@pytest.mark.parametrize(
    'segments, expected_parts',
    [
        pytest.param(
            [('text', 'One '), ('reasoning', 'Hmm.'), ('text', 'two.')],
            snapshot([TextPart('One '), _thinking_part('Hmm.'), TextPart('two.')]),
            id='text-reasoning-text',
        ),
        pytest.param(
            [('reasoning', 'Hmm.'), ('text', 'One.'), ('reasoning', 'Oh.')],
            snapshot([_thinking_part('Hmm.'), TextPart('One.'), _thinking_part('Oh.')]),
            id='reasoning-text-reasoning',
        ),
        pytest.param(
            [('reasoning', 'Hmm'), ('reasoning', ' more'), ('text', 'Answer.')],
            snapshot([_thinking_part('Hmm more'), TextPart('Answer.')]),
            id='consecutive-reasoning-merges',
        ),
        pytest.param(
            [('reasoning', 'A'), ('text', '<'), ('reasoning', 'B')],
            snapshot([_thinking_part('A'), TextPart('<'), _thinking_part('B')]),
            id='reasoning-held-text-reasoning',
        ),
    ],
)
async def test_openrouter_reasoning_details_interleaved_with_text(
    allow_model_requests: None, segments: list[tuple[str, str]], expected_parts: list[TextPart | ThinkingPart]
) -> None:
    """Resumed text or reasoning after the other kind starts a new part, never a delta on an ended part (#19869)."""

    def chunk(kind: str, content: str, *, finish_reason: str | None = None) -> ChatCompletionChunk:
        delta: dict[str, Any] = {'role': 'assistant', 'content': '' if kind == 'reasoning' else content}
        if kind == 'reasoning':
            delta['reasoning_details'] = [{'type': 'reasoning.text', 'text': content, 'format': 'unknown', 'index': 0}]
        return _OpenRouterChatCompletionChunk.model_validate(
            {
                'id': 'gen-123',
                'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}],
                'created': 1704067200,
                'model': 'deepseek/deepseek-r1',
                'object': 'chat.completion.chunk',
                'provider': 'DeepSeek',
            }
        )

    chunks = [
        chunk(kind, content, finish_reason='stop' if i == len(segments) - 1 else None)
        for i, (kind, content) in enumerate(segments)
    ]
    mock_client = MockOpenAI.create_mock_stream(chunks)
    model = OpenRouterModel('deepseek/deepseek-r1', provider=OpenRouterProvider(openai_client=mock_client))

    async with model_request_stream(model, [ModelRequest.user_text_prompt('Hi')]) as stream:
        ended: set[int] = set()
        async for event in stream:
            if isinstance(event, PartDeltaEvent):
                assert event.index not in ended, f'PartDeltaEvent for already-ended part {event.index}'
            elif isinstance(event, PartEndEvent):
                ended.add(event.index)

    assert stream.get().parts == expected_parts
