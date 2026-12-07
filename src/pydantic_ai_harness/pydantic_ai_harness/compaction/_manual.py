"""`compact_now` -- compact a history with a strategy outside an agent run."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import RunUsage

if TYPE_CHECKING:
    from pydantic_ai.models import KnownModelName, Model


@overload  # pragma: no cover -- a typing-only stub, never executed
async def compact_now(
    strategy: AbstractCapability[None],
    messages: list[ModelMessage],
    *,
    model: Model | KnownModelName | str,
    focus: str | None = None,
    usage: RunUsage | None = None,
    conversation_id: str | None = None,
) -> list[ModelMessage]: ...


@overload  # pragma: no cover -- a typing-only stub, never executed
async def compact_now(
    strategy: AbstractCapability[AgentDepsT],
    messages: list[ModelMessage],
    *,
    model: Model | KnownModelName | str,
    deps: AgentDepsT,
    focus: str | None = None,
    usage: RunUsage | None = None,
    conversation_id: str | None = None,
) -> list[ModelMessage]: ...


async def compact_now(
    strategy: AbstractCapability[Any],
    messages: list[ModelMessage],
    *,
    model: Model | KnownModelName | str,
    focus: str | None = None,
    deps: Any = None,
    usage: RunUsage | None = None,
    conversation_id: str | None = None,
) -> list[ModelMessage]:
    """Compact `messages` with `strategy`, without an agent run in progress, as a `/compact` command does.

    A thin wrapper over [`Agent.compact_history`][pydantic_ai.agent.AbstractAgent.compact_history] on an agent
    with `model` and `strategy` as its only capability, with reason `'manual'`: a strategy that writes a summary
    raises if it fails, and applies a summary that isn't smaller. Call `compact_history` on your own agent instead
    to compact with its capabilities, instructions and instrumentation; that also returns the compaction's record.

    Args:
        strategy: The compaction capability to compact with, such as `SummarizingCompaction`.
        messages: History to compact. Not mutated; the compacted list is returned, or `messages` itself when the
            strategy didn't compact.
        model: The model the compacted history is for, which a summarizing strategy without a `model` of its own
            writes the summary with.
        focus: What the compaction should keep. Strategies that write a summary give it particular weight; others
            pass it over.
        deps: Dependencies of the run, for a strategy that declares a deps type.
        usage: Usage to accumulate into, so a summarization call can be billed to your own counter.
        conversation_id: Conversation the compacted history belongs to, so a model call the strategy makes is filed
            under it.

    Example:
        ```python {test="skip"}
        from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now

        history = await compact_now(
            SummarizingCompaction(keep_messages=20),
            history,
            model='anthropic:claude-sonnet-4-6',
            focus='the auth refactor, not the earlier CSS work',
        )
        ```
    """
    agent = Agent[Any, str](model, capabilities=[strategy])
    result = await agent.compact_history(
        messages, focus=focus, reason='manual', deps=deps, usage=usage, conversation_id=conversation_id
    )
    if not result.compactions:
        return messages
    return result.all_messages()
