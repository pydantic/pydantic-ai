"""`FallbackCompaction` falls through when an earlier strategy is a no-op above the trigger."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)


async def test_fallback_compaction_falls_through_when_summarizer_is_noop() -> None:
    sent: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(list(messages))
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = []
    for turn in range(6):
        history.append(ModelRequest(parts=[UserPromptPart(f'Turn {turn}: short prompt.')]))
        history.append(ModelResponse(parts=[TextPart(f'Short reply {turn}.')]))

    # `keep_tokens=10_000` makes `SummarizingCompaction` return the history unchanged (cutoff == 0)
    # even though `FallbackCompaction(max_tokens=10)` has fired. The fallback strategy must still run.
    compaction = FallbackCompaction[None](
        fallback_chain=[
            SummarizingCompaction(keep_tokens=10_000),
            SlidingWindowCompaction(keep_messages=2),
        ],
        max_tokens=10,
    )
    agent = Agent(FunctionModel(model_fn), capabilities=[compaction])
    await agent.run('next turn', message_history=history)

    assert len(sent) == 1
    assert len(sent[0]) < len(history) + 1
