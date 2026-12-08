"""A compaction started ahead of its trigger, held until `FallbackCompaction` needs it."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace

from pydantic_ai._utils import cancel_and_drain
from pydantic_ai.capabilities import AbstractCapability, CompactionModelRequest, CompactionRequest, CompactionResult
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import AbstractModel, Model, ModelRequestParameters
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction._handler import measured_by_caller, untraced
from pydantic_ai_harness.compaction._shared import strategy_id

_SPAN_NAME = 'background_compaction'


@dataclass
class BackgroundCompaction:
    """One strategy's compaction of a snapshot of the history, running or finished.

    The snapshot is a deep copy, so a later in-place edit of a message object is seen as a
    changed history rather than silently matching. The work runs on the starting run's context,
    so a model call it makes counts toward that run's usage and limits, as a blocking one would:
    what it cost counts there once it finishes, whether its result is used, dropped or taken outside a run,
    so the result it holds carries no usage of its own.
    """

    snapshot: list[ModelMessage]
    model_id: str
    task: asyncio.Task[CompactionResult | None]

    @classmethod
    def start(
        cls,
        strategy: AbstractCapability[AgentDepsT],
        messages: Sequence[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> BackgroundCompaction:
        snapshot = copy.deepcopy(list(messages))
        task = asyncio.create_task(_compact_traced(strategy, list(snapshot), ctx), name=_SPAN_NAME)
        task.add_done_callback(_retrieve)
        return cls(snapshot=snapshot, model_id=ctx.model.model_id, task=task)

    def matches(self, messages: Sequence[ModelMessage], model: AbstractModel) -> bool:
        """Whether *messages* is the snapshot with only messages appended, bound for the same model."""
        size = len(self.snapshot)
        return model.model_id == self.model_id and len(messages) >= size and list(messages[:size]) == self.snapshot

    def same_start(self, messages: Sequence[ModelMessage]) -> bool:
        """Whether *messages* opens like the snapshot: the same conversation, possibly rewritten since."""
        return bool(messages) and messages[0] == self.snapshot[0]

    async def result(self) -> CompactionResult | None:
        """Wait for the compaction; the strategy's result, or `None` when it declined, failed or was cancelled.

        Waits with `asyncio.wait` so a cancelled caller leaves the task running for its owner to collect.
        """
        await asyncio.wait((self.task,))
        if self.task.cancelled() or self.task.exception() is not None:
            return None
        return self.task.result()

    def applied_to(self, compacted: list[ModelMessage], messages: Sequence[ModelMessage]) -> list[ModelMessage]:
        """*compacted* followed, verbatim, by every message added to *messages* since the snapshot."""
        return [*compacted, *messages[len(self.snapshot) :]]

    async def cancel(self) -> None:
        await cancel_and_drain(self.task)


async def _compact_traced(
    strategy: AbstractCapability[AgentDepsT], messages: list[ModelMessage], ctx: RunContext[AgentDepsT]
) -> CompactionResult | None:
    with ctx.tracer.start_as_current_span(
        _SPAN_NAME,
        attributes={'compaction.strategy': strategy_id(strategy), 'compaction.messages_before': len(messages)},
    ):
        # Ahead of the threshold: the result is only used once it's crossed, if it still fits. An early automatic
        # compaction, so `'threshold'`: a strategy declines one that would spend the run's last turn, and a reset one
        # with nothing new to clear. A failure is recorded and only leaves it unused. Whether the result is smaller is
        # left to `FallbackCompaction`, which measures it against the anchored history when it takes it.
        assert isinstance(ctx.model, Model), 'a realtime session never compacts'
        request = CompactionRequest(
            reason='threshold',
            messages=messages,
            conversation_request=CompactionModelRequest(
                model=ctx.model, settings=ctx.model_settings, parameters=ModelRequestParameters()
            ),
        )
        # The span of the compaction that applies it records it.
        with untraced(), measured_by_caller():
            result = await strategy.compact_history(ctx, request)
        if result is None:
            return None
        ctx.usage.incr(result.usage)
        return replace(result, usage=RequestUsage())


def _retrieve(task: asyncio.Task[CompactionResult | None]) -> None:
    """Mark a failure as retrieved: an unused result is dropped on purpose, not lost."""
    if not task.cancelled():
        task.exception()
