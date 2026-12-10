"""Durable-execution helpers: carry a tool's `ModelRetry` out of a durable operation as data, and detect a durable run.

A capability routes a tool's I/O through a `durable_operation` so that durable execution records
the result instead of repeating the I/O on recovery. What a durable operation records is what it
returns, and a `ModelRetry` is raised, so an operation that can ask the model to retry returns a
`RetryRequest` instead, and the tool raises it again with `raise_retry`.
To carry more control-flow exceptions than `ModelRetry`, see `guardrails._shared.record_verdict`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import RunContext

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec

T = TypeVar('T')


@dataclass
class RetryRequest:
    """A `ModelRetry` raised inside a durable operation, returned as the operation's result."""

    message: str
    """The message to return to the model."""


ToolOperation = Callable[[str], Awaitable[ToolReturn[str] | RetryRequest]]
"""A durable operation that makes one tool's request for its one argument and renders the tool's result."""


async def retry_as_result(result: Awaitable[T]) -> T | RetryRequest:
    """Await `result`, returning a `ModelRetry` it raises as a `RetryRequest`."""
    try:
        return await result
    except ModelRetry as retry:
        return RetryRequest(retry.message)


def raise_retry(result: T | RetryRequest) -> T:
    """Return `result`, or raise the `ModelRetry` a `RetryRequest` stands for."""
    if isinstance(result, RetryRequest):
        raise ModelRetry(result.message)
    return result


# `_monty_exec.in_temporal_workflow` and `in_durable_task_orchestration` ask one engine directly. `CodeMode`
# reads its portal choice from the engine spec, and still asks Temporal for its `workflow.patched` guard and
# its fallback for the deprecated `TemporalAgent`, and Azure Durable Task for its turns' ASCII-escaped wire
# budget. `DynamicWorkflow` asks Temporal for its portal choice, and both ask Azure Durable Task, through
# `unbounded_replay_engine`, whether to refuse snippets that nothing bounds. This one covers every engine.
def in_durable_context(ctx: RunContext[Any]) -> bool:
    """Whether this code runs inside the durable workflow or flow of the run's durability capability.

    Unlike [`RunContext.in_durable_context`][pydantic_ai.tools.RunContext.in_durable_context], which looks only at
    the agent's own durability capability, this uses the run's (`ctx.durability`), so an engine passed for the run
    counts too.
    """
    return durable_engine_spec(ctx) is not None


def durable_engine_spec(ctx: RunContext[Any]) -> DurabilityEngineSpec | None:
    """The engine spec of the durable workflow or flow this code runs in, or `None` outside one."""
    durability = ctx.durability
    return durability.engine_spec if durability is not None and durability.in_durable_context else None
