"""A history reloaded after a compaction is estimated in full, not from the compacted request's usage."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import SlidingWindowCompaction, estimate_token_count

from ...function_model_prefix import COMPACTION_REWRITES_HISTORY


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize('tool_call', [False, True])
async def test_a_reloaded_history_over_the_threshold_compacts_on_its_first_request(tool_call: bool):
    """The last response measured the compacted request, so the restored messages before it still count.

    Each run is saved to a store and the next run continues from what the store loads, which keeps the messages a
    compaction replaced. The third request used to go out at 2113 tokens, with or without a tool call after the
    compacted request.
    """
    limit = 1500
    request_sizes: list[int] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        size = estimate_token_count(messages)
        request_sizes.append(size)
        last = messages[-1].parts[-1]
        parts = (
            [ToolCallPart('noop', {})]
            if tool_call and not isinstance(last, ToolReturnPart) and len(request_sizes) > 1
            else [TextPart('ok')]
        )
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=size, output_tokens=2))

    agent = Agent(
        FunctionModel(reply),
        capabilities=[
            CompactionThreshold(tokens=limit),
            SlidingWindowCompaction(keep_tokens=100, preserve_first_user_message=False),
        ],
    )

    @agent.tool_plain
    def noop() -> str:
        return 'done'

    store = InMemoryConversationStore()
    conversation = None

    for prompt in ('a ' * 2000, 'b ' * 2000, 'c ' * 200):
        result = await agent.run(prompt, conversation=conversation)
        await store.save(result)
        conversation = await store.load(result.conversation_id)

    assert all(size <= limit for size in request_sizes), request_sizes
