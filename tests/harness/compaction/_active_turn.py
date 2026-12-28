"""The run whose durable histories were recorded on `main`: a request enqueued as the first one is compacted."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import SummarizingCompaction


@dataclass
class EnqueueAndCompact(AbstractCapability[None]):
    """Enqueues a message and requests compaction before the run's first request."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.run_step == 1:
            ctx.enqueue('REMINDER')
            ctx.request_compaction(reason='manual')
        return request_context


# The models run in durable steps, which a replay takes from the history, so they only run while recording and in a
# new run.
def _summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('SUMMARY')])


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def capabilities() -> list[AbstractCapability[None]]:
    return [EnqueueAndCompact(), SummarizingCompaction(model=FunctionModel(_summary), keep_messages=1)]
