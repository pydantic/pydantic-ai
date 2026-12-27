"""Measures what a durable unit's body adds to `ctx.usage`, for its recorded result (see `_usage_view`)."""

from __future__ import annotations

from collections.abc import Awaitable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace

from .._usage_view import UsageView, mark_home
from ..tools import RunContext
from ..usage import RunUsage
from ._toolset import CallToolResult


@dataclass
class Metered:
    unit: str | None = None
    """The token of the usage object the body wrote to, or `None` if the body wasn't metered."""
    delta: RunUsage | None = None
    """What the body added to it, or `None` if nothing."""


@contextmanager
def metering(ctx: RunContext[object]) -> Generator[Metered]:
    """Give the unit's `ctx`, and its tool manager, a view of their usage that records what's written through it."""
    metered = Metered()
    usage: RunUsage | None = ctx.__dict__.get('usage')
    # A custom run context may not carry `usage` across the boundary, and a `RunUsage` subclass may have members of
    # its own, which a view wouldn't.
    if usage is None or type(usage) not in (RunUsage, UsageView):
        yield metered
        return
    metered.unit = mark_home(usage)
    view = UsageView(usage)
    tool_manager = ctx.__dict__.get('tool_manager')
    ctx.usage = view
    # A tool call the body makes through the tool manager runs on the tool manager's context. Replaced rather than
    # changed, as the run's own tool manager is shared by concurrent units.
    if tool_manager is not None and ctx.tool_manager is not None and ctx.tool_manager.ctx is not None:
        if ctx.tool_manager.ctx.usage is usage:
            ctx.tool_manager = replace(ctx.tool_manager, ctx=replace(ctx.tool_manager.ctx, usage=view))
    try:
        yield metered
    finally:
        ctx.usage = usage
        if tool_manager is not None:
            ctx.tool_manager = tool_manager
        if view.spent.has_values() or view.spent.unmeasured_requests:
            metered.delta = view.spent


async def record_unit_usage(
    ctx: RunContext[object], coro: Awaitable[CallToolResult], *, enabled: bool
) -> CallToolResult:
    """Run a tool call's durable unit body, recording what it adds to `ctx.usage` in its result."""
    if not enabled:
        return await coro
    with metering(ctx) as metered:
        result = await coro
    if metered.delta is None:
        return result
    return replace(result, usage_delta=metered.delta, usage_unit=metered.unit)
