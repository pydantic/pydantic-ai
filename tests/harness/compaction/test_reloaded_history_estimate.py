"""A history reloaded after a compaction is estimated in full, not from the compacted request's usage."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import SlidingWindowCompaction, estimate_token_count


async def test_a_reloaded_history_over_the_threshold_compacts_on_its_first_request():
    """The last response measured the compacted request, so the restored messages before it still count.

    Each run is saved to a store and the next run continues from what the store loads, which is the full
    history the run kept, not the compacted request. The third request used to go out at 2104 tokens.
    """
    limit = 1500
    request_sizes: list[int] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # One token per character, so the reported usage is deterministic.
        size = estimate_token_count(messages, tokenizer=len)
        request_sizes.append(size)
        return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=size, output_tokens=2))

    agent = Agent(
        FunctionModel(reply),
        capabilities=[
            SlidingWindowCompaction(
                max_tokens=limit,
                keep_tokens=100,
                preserve_first_user_message=False,
                tokenizer=len,
            )
        ],
    )
    store = InMemoryConversationStore()
    conversation = None

    for prompt in ('a' * 1000, 'b' * 1000, 'c' * 100):
        result = await agent.run(prompt, conversation=conversation)
        await store.save(result)
        conversation = await store.load(result.conversation_id)

    assert len(request_sizes) == 3
    assert all(size <= limit for size in request_sizes), request_sizes
