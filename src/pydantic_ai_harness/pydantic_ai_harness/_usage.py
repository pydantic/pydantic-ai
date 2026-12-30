"""Shared helpers for nested agent usage accounting."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import TypeVar

from pydantic_ai import RunContext
from pydantic_ai._usage_reservations import (
    RequestReservation,
    claimed_request as claimed_request,
    reserved_requests,
    reserved_usage_limits,
)
from pydantic_ai.usage import RunUsage, UsageLimits

T = TypeVar('T')


@contextmanager
def reserved_request(ctx: RunContext[object]) -> Generator[None]:
    """Reserve one request against `ctx.usage` for the block, released on exit, counted or not.

    For a model call a capability makes itself, outside the request step that reserves the pending
    request: while it runs on a usage of its own (a nested run's copy, a judge's), runs sharing
    `ctx.usage` see the request in flight and can't send past `request_limit` meanwhile. The caller
    counts the request in `ctx.usage` with no `await` before the block exits, so no run sees it both
    reserved and counted. With no usage limits there is nothing to reserve.
    """
    reservation = RequestReservation(ctx.usage)
    if ctx.usage_limits is not None:
        reservation.reserve(ctx.usage_limits)
    try:
        yield
    finally:
        reservation.release()


def has_request_room(ctx: RunContext[object]) -> bool:
    """Whether `request_limit` leaves room for one more nested request and still one for the model's next turn."""
    limits = ctx.usage_limits
    return limits is None or limits.request_limit is None or ctx.usage.requests + 1 < limits.request_limit


def leaves_a_turn_after_nested_request(ctx: RunContext[object]) -> bool:
    """Whether `request_limit` leaves room for a nested request, the pending request it's made for, and one turn after.

    A nested request made from a hook before a model request, such as a compaction's summary, would otherwise spend
    the request the run needs after that one: the pending request becomes the run's last, after a capability like
    `WrapUpAtLimits` already decided it isn't, and the run ends at the limit instead of wrapping up.

    Requests other runs sharing `ctx.usage` have reserved count against the room too, and the pending request's own
    reservation doesn't: `limits_before_parent_request` already accounted for that one.
    """
    limits = limits_before_parent_request(ctx.usage_limits)
    if limits is None or limits.request_limit is None:
        return True
    # `_reserve_request` runs at the start of the request step, before the compaction hooks, so the step's own
    # request is already in the ledger.
    others = max(reserved_requests(ctx.usage) - 1, 0)
    return ctx.usage.requests + others + 2 <= limits.request_limit


def limits_before_parent_request(limits: UsageLimits | None) -> UsageLimits | None:
    """Reserve the pending parent request before a nested model call made outside the request step.

    For callers that run before the request step reserves its request (model selection) or after it
    (tool execution), where nothing covers the parent's next request. Inside the request step, core's
    ledger already covers the pending request: use `request_step_usage_limits`, or plain `ctx.usage_limits`
    for a nested run on the shared `ctx.usage`.

    A pre-check from `before_model_request` that compares `usage.requests` against the limit and hands no
    limits to a nested run also keeps the flat subtraction, as `WrapUpAtLimits` does: `usage.requests`
    doesn't yet include the step's own reserved request, and `request_step_usage_limits` would also subtract
    sibling reservations, which changes when the check fires. `leaves_a_turn_after_nested_request` instead
    counts other runs' reservations explicitly, excluding the step's own, so an automatic compaction declines
    rather than raising when siblings fill the limit.
    """
    if limits is None or limits.request_limit is None:
        return limits
    return replace(limits, request_limit=max(0, limits.request_limit - 1))


def request_step_usage_limits(ctx: RunContext[object]) -> UsageLimits | None:
    """`ctx.usage_limits` less the requests core has reserved, for a nested call made inside the request step.

    For a nested call on a usage other than the shared `ctx.usage`, and for a manual pre-check. Within a durable
    operation the limits are already reduced when the context is serialized, and this leaves them as they are.
    """
    return reserved_usage_limits(ctx.usage, ctx.usage_limits)


async def run_with_count_tokens_fallback(
    run: Callable[[UsageLimits | None], Awaitable[T]],
    limits: UsageLimits | None,
    usage: RunUsage,
) -> T:
    """Run a nested agent under `limits`, dropping `count_tokens_before_request` if its model can't count tokens.

    A nested run can use a different model from the run whose limits it inherits, and
    `Model.count_tokens` raises `NotImplementedError` on models that don't implement it. There is no
    reliable way to ask a model up front: wrappers such as `FallbackModel` delegate counting, and a
    model given by name is only resolved inside `Agent.run`. So the run starts with the flag kept,
    which keeps checking each request ahead of time on models that can count, and runs once more
    with the flag cleared when it fails with `NotImplementedError` before any model request was
    counted in `usage`. The other limits still apply, checked against each response's usage.

    Once `usage.requests` has advanced, the error is raised as is: the run already got a response,
    so the error came from a later step (for example a tool), and running again would repeat it.

    Args:
        run: Starts the nested run with the given limits.
        limits: The limits the nested run inherits.
        usage: The usage the nested run counts its requests in.
    """
    if limits is None or not limits.count_tokens_before_request:
        return await run(limits)
    requests = usage.requests
    try:
        return await run(limits)
    except NotImplementedError:
        if usage.requests != requests:
            raise
    return await run(replace(limits, count_tokens_before_request=False))
