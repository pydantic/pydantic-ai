"""Drive a compaction strategy the way an application does: on an agent, through `compact_history`."""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import CompactionReason, ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel


async def compacted(
    strategy: AbstractCapability[Any],
    messages: list[ModelMessage],
    *,
    model: Model | None = None,
    focus: str | None = None,
    reason: CompactionReason = 'manual',
    deps: Any = None,
) -> list[ModelMessage]:
    """*messages* compacted by an agent with *strategy* as its only capability, or as they were when it declined."""
    agent = Agent[Any, str](model if model is not None else TestModel(), capabilities=[strategy])
    result = await agent.compact_history(messages, focus=focus, reason=reason, deps=deps)
    return result.all_messages() if result.compactions else messages
