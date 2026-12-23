"""`compact_now` keeps a tool call together with the tool result it answers (#19756)."""

from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import SlidingWindowCompaction, compact_now


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('second')]),
        # A run that stopped after its tool ran, followed by a new prompt: two requests in a row.
        ModelResponse(parts=[ToolCallPart('read_file', {'path': 'a.py'}, tool_call_id='call-1')]),
        ModelRequest(parts=[ToolReturnPart('read_file', 'print(1)', tool_call_id='call-1')]),
        ModelRequest(parts=[UserPromptPart('go on')]),
        ModelResponse(parts=[TextPart('done')]),
    ]


def _shape(messages: list[ModelMessage]) -> list[tuple[str, list[str]]]:
    return [(type(message).__name__, [type(part).__name__ for part in message.parts]) for message in messages]


@pytest.mark.anyio
async def test_compact_now_keeps_a_tool_result_with_the_call_it_answers():
    history = _history()
    # The compaction merges the tool result's request with the prompt after it, so counting the kept tail back from
    # the end of the history started inside it and dropped the tool call.
    compacted = await compact_now(SlidingWindowCompaction(keep_messages=3), history, model=TestModel())

    assert _shape(compacted) == snapshot(
        [
            ('ModelRequest', ['CompactionPart']),
            ('ModelRequest', ['UserPromptPart']),
            ('ModelResponse', ['ToolCallPart']),
            ('ModelRequest', ['ToolReturnPart']),
            ('ModelRequest', ['UserPromptPart']),
            ('ModelResponse', ['TextPart']),
        ]
    )
    tool_call_ids = [
        part.tool_call_id for message in compacted for part in message.parts if isinstance(part, ToolCallPart)
    ]
    tool_return_ids = [
        part.tool_call_id for message in compacted for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    # The kept tool result keeps the call it answers, so the next run doesn't drop the pair as unmatched.
    assert tool_call_ids == snapshot(['call-1'])
    assert tool_return_ids == snapshot(['call-1'])


@pytest.mark.anyio
async def test_compact_now_keeps_the_original_messages_of_its_kept_tail():
    history = _history()
    strategy = SlidingWindowCompaction(keep_messages=3)
    result = await Agent(TestModel(), capabilities=[strategy]).compact_history(history)

    record = result.compactions[-1]
    assert record.kept_from is not None
    kept_by_agent = result.all_messages()[record.kept_from :]
    start = next(index for index, message in enumerate(history) if message is kept_by_agent[0])
    # The agent's view merges the kept tail, so it is shorter than the history it stands for.
    assert len(kept_by_agent) < len(history) - start

    compacted = await compact_now(strategy, history, model=TestModel())

    # `compact_now` returns the untouched original messages of that tail, so `kept_from` still indexes the result.
    assert compacted[record.kept_from] is history[start]
    assert len(compacted) == record.kept_from + len(history) - start
