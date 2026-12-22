"""Durable-execution helpers: carry a tool's `ModelRetry` out of a durable operation as data.

To adapt to how a durable engine runs a capability's code, read `ctx.durability` instead.

A capability routes a tool's I/O through a `durable_operation` so that durable execution records
the result instead of repeating the I/O on recovery. What a durable operation records is what it
returns, and a `ModelRetry` is raised, so an operation that can ask the model to retry returns a
`RetryRequest` instead, and the tool raises it again with `raise_retry`.
To carry more control-flow exceptions than `ModelRetry`, see `guardrails._shared.record_verdict`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TypeVar

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ToolReturn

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


_unit_scope: ContextVar[str | None] = ContextVar('_unit_scope', default=None)


def scoped_step_name(name: str) -> str:
    """`name`, scoped to the concurrent unit running now, if any, so its occurrences are counted apart from others'."""
    scope = _unit_scope.get()
    return name if scope is None else f'{name}.unit-{scope}'


async def run_in_unit_scope(key: str, body: Callable[[], Awaitable[T]]) -> T:
    """Run `body` with the step names it uses scoped under `key`, within the unit it runs in, if any.

    For an engine that identifies a step by its name and occurrence, so concurrent units can't read each other's
    recorded results on recovery (https://github.com/pydantic/pydantic-ai/issues/14500). The scope is a hash of the
    keys, so it holds only characters the engines accept and two units' scopes don't collide.
    """
    outer = _unit_scope.get()
    token = _unit_scope.set(hashlib.sha256(f'{outer}/{key}'.encode()).hexdigest()[:16])
    try:
        return await body()
    finally:
        _unit_scope.reset(token)
