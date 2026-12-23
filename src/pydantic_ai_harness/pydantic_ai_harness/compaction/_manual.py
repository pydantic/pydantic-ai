"""`compact_now` -- compact a history with a strategy outside an agent run."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, overload

from opentelemetry.trace import NoOpTracer, Tracer

from pydantic_ai import Agent
from pydantic_ai._capability_loads import deferred_capability_ids, keep_loaded_state
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    Instrumentation,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import infer_model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction._shared import is_realtime_model

if TYPE_CHECKING:
    from pydantic_ai.models import KnownModelName, Model


@dataclass
class _OnTracer(WrapperCapability[AgentDepsT]):
    """Compact with *wrapped*, recording its `compact_messages` span on `tracer` rather than the agent's.

    When `instrumentation` is set, exposes it on `ctx.root_capability` for the strategy's internal agents
    (such as a summarizer) without instrumenting the outer wrapper agent that `compact_now` runs on.
    """

    tracer: Tracer = field(kw_only=True)
    instrumentation: Instrumentation | None = field(default=None, kw_only=True)

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        if self.instrumentation is not None:
            root: AbstractCapability[Any] = (
                CombinedCapability([self.instrumentation, ctx.root_capability])
                if ctx.root_capability is not None
                else self.instrumentation
            )
            ctx = replace(ctx, tracer=self.tracer, root_capability=root)
        else:
            ctx = replace(ctx, tracer=self.tracer)
        return await self.wrapped.compact_history(ctx, request)


def _global_instrumentation_settings() -> InstrumentationSettings | None:
    """The instrumentation settings `Agent.instrument_all` set, or `None` when disabled."""
    default = Agent._instrument_default  # pyright: ignore[reportPrivateUsage]
    if default is False:
        return None
    return InstrumentationSettings() if default is True else default


def _instrumentation_tracer() -> Tracer:
    """The tracer of the instrumentation `Agent.instrument_all` set, or a no-op one when there is none."""
    settings = _global_instrumentation_settings()
    return NoOpTracer() if settings is None else settings.tracer


@overload  # pragma: no cover -- a typing-only stub, never executed
async def compact_now(
    strategy: AbstractCapability[None],
    messages: list[ModelMessage],
    *,
    model: Model | KnownModelName | str,
    focus: str | None = None,
    usage: RunUsage | None = None,
    conversation_id: str | None = None,
    tracer: Tracer | None = None,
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
    tracer: Tracer | None = None,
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
    tracer: Tracer | None = None,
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
        tracer: Tracer the strategy's `compact_messages` span is started on, rather than the one of the instrumentation
            `Agent.instrument_all` set, if any. That span records statistics only: the agent this compacts on isn't
            instrumented, so no run span exports the history.

    Raises:
        UserError: If `model` is a realtime model: a realtime session never compacts, so there is no request to
            compact the history for.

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
    if is_realtime_model(model):
        raise UserError(
            f'`compact_now` compacts a history for a request-response model, and {model!r} is a realtime model: a '
            'realtime session never compacts. Pass the request-response model the history is for.'
        )
    resolved = infer_model(model)
    # Not instrumented: its run span would export the history as its messages. Only the strategy's span, which records
    # statistics, goes to the tracer, and internal agents (such as a summarizer) follow `Agent.instrument_all`.
    global_settings = _global_instrumentation_settings()
    capability = _OnTracer(
        strategy,
        tracer=tracer if tracer is not None else _instrumentation_tracer(),
        instrumentation=Instrumentation(settings=global_settings) if global_settings is not None else None,
    )
    agent = Agent[Any, str](resolved, capabilities=[capability])
    agent.instrument = False
    result = await agent.compact_history(
        messages, focus=focus, reason='manual', deps=deps, usage=usage, conversation_id=conversation_id
    )
    if not result.compactions:
        return messages
    kept_from = result.compactions[-1].kept_from
    compacted = result.all_messages()
    # The agent's run prepared the request it compacted for, stating its own capabilities' instructions and withdrawing
    # the history's others in the kept messages. The history's instruction state is the next run's to change, so the
    # kept messages go back as they were given: only what the compaction replaced changes.
    compacted = [*compacted[:kept_from], *messages[len(messages) - (len(compacted) - kept_from) :]]
    # The agent compacted on registers only `strategy`, so core recorded again only the loads of capabilities it
    # knows. The run the history is for is one this doesn't know, so a context without a registry stands for it:
    # every load the compaction removed is recorded again, and that run ignores one of a capability it doesn't have.
    unknown_run = RunContext[Any](deps=deps, model=resolved, usage=RunUsage())
    return keep_loaded_state(
        messages, compacted, kept_from=kept_from, deferred_ids=deferred_capability_ids(unknown_run)
    )
