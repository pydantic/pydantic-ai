"""Drive a compaction strategy the way an application does: on an agent, through `compact_history`."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionModelRequest, CompactionRequest
from pydantic_ai.messages import CompactionReason, ModelMessage
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import RunUsage


async def compacted(
    strategy: AbstractCapability[None],
    messages: list[ModelMessage],
    *,
    model: Model | None = None,
    focus: str | None = None,
    reason: CompactionReason = 'manual',
) -> list[ModelMessage]:
    """*messages* compacted by an agent with *strategy* as its only capability, or as they were when it declined."""
    agent = Agent(model if model is not None else TestModel(), deps_type=type(None), capabilities=[strategy])
    result = await agent.compact_history(messages, focus=focus, reason=reason)
    return result.all_messages() if result.compactions else messages


async def handled(
    strategy: AbstractCapability[None],
    messages: list[ModelMessage],
    *,
    model: Model | None = None,
    focus: str | None = None,
    reason: CompactionReason = 'manual',
    usage: RunUsage | None = None,
) -> list[ModelMessage]:
    """*messages*, ending with the request being answered, as *strategy*'s `compact_history` hook compacts them.

    The hook as core calls it, for tests of exactly which messages a strategy keeps.
    """
    model = model if model is not None else TestModel()
    ctx = RunContext[None](deps=None, model=model, usage=usage if usage is not None else RunUsage())
    # As core hands the hook the context: attributed to the capability whose hook it is, which `instrumentation` needs.
    ctx = ctx._attributed_to(strategy)  # pyright: ignore[reportPrivateUsage]
    request = CompactionRequest(
        reason=reason,
        focus=focus,
        messages=list(messages),
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )
    result = await strategy.compact_history(ctx, request)
    return messages if result is None else result.messages


@dataclass
class CompactPastMessages(AbstractCapability[AgentDepsT]):
    """Requests compaction before a request whose history holds more than `messages` messages.

    A test trigger standing in for the `max_messages` the strategies no longer take, to place a compaction exactly.
    """

    messages: int

    async def prepare_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if len(request_context.messages) > self.messages:
            ctx.request_compaction(reason='threshold')
        return request_context
