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
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, TypeVar, runtime_checkable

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


@runtime_checkable
class _Durability(Protocol):
    """The part of the durable-execution capabilities' shared base this check needs."""

    in_durable_context: bool


@runtime_checkable
class _DurabilityEngine(_Durability, Protocol):
    """A durable-execution capability with the spec of the engine it runs on."""

    engine_spec: DurabilityEngineSpec


def _is_durable_container(capability: object) -> bool:
    return (
        any(base.__module__.startswith('pydantic_ai.durable_exec') for base in type(capability).__mro__)
        and isinstance(capability, _Durability)
        and capability.in_durable_context
    )


# `_monty_exec.in_temporal_workflow` asks Temporal directly, because only Temporal needs Monty
# called through a portal. This one covers every engine.
def in_durable_context(ctx: RunContext[Any]) -> bool:
    """Whether this run executes inside a durable workflow or flow, without importing the optional extras."""
    return any(_is_durable_container(capability) for capability in ctx.capabilities.values())


def durable_engine_spec(ctx: RunContext[Any]) -> DurabilityEngineSpec | None:
    """The engine spec of the durable workflow or flow this run executes in, or `None` outside one."""
    return next(
        (
            capability.engine_spec
            for capability in ctx.capabilities.values()
            if isinstance(capability, _DurabilityEngine) and _is_durable_container(capability)
        ),
        None,
    )


def runs_units_by_start_order(capability: object) -> TypeGuard[_DurabilityEngine]:
    """Whether `capability` runs this code durably on an engine that identifies each recorded unit by the order units start in.

    Concurrent units could start in a different order on recovery there and read each other's recorded results, so
    features that would run units concurrently run them one at a time instead
    (https://github.com/pydantic/pydantic-ai/issues/14500).
    """
    return (
        isinstance(capability, _DurabilityEngine)
        and _is_durable_container(capability)
        and capability.engine_spec._steps_identified_by_start_order  # pyright: ignore[reportPrivateUsage]
    )


def start_order_engine_spec(ctx: RunContext[Any]) -> DurabilityEngineSpec | None:
    """The engine spec of the durable container this run executes in, if `runs_units_by_start_order` holds for it."""
    return next((c.engine_spec for c in ctx.capabilities.values() if runs_units_by_start_order(c)), None)
