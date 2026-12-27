"""Count the tool calls and model requests that runs sharing a `RunUsage` have approved but not finished.

A run checks `tool_calls_limit` before it executes a batch of tool calls, and `request_limit` before it sends a model
request, while `RunUsage.tool_calls` only counts a call once it has succeeded and `RunUsage.requests` a request once its
response is committed. A run doesn't check again until its batch or request has finished, so on its own a run never
misses one.

Runs that share one `RunUsage` overlap, though. A delegate agent run from a tool with `usage=ctx.usage` checks while the
delegating call is still running, delegates run in parallel check while their siblings' calls and requests are still
in flight, and an MCP server can ask for many sampling requests at once. None of those are counted yet, so each run
passes a check that the runs together exceed, by as much as the width of the fan-out.

So each call of an approved batch and each approved request is reserved here until it's counted or known not to be,
and a run checking counts what's reserved against the same `RunUsage` too. A run's own batch or request is never
reserved when it checks, so a run that doesn't share its `RunUsage` checks exactly as before, and the reservations
live here rather than on `RunUsage`, so the usage a run reports, and the `RunContext` a durable engine serializes,
don't change.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._usage_view import root_usage

if TYPE_CHECKING:
    from .messages import ToolCallPart
    from .usage import RunUsage, UsageLimits

__all__ = (
    'RequestReservation',
    'ToolCallReservation',
    'claimed_request',
    'release_counted_tool_call',
    'reserved_requests',
    'reserved_tool_calls',
    'reserved_usage_limits',
    'reserves',
    'reserving_all',
)


@dataclass
class _Reserved:
    tool_calls: int = 0
    requests: int = 0


_reserved: dict[int, _Reserved] = {}
"""What's reserved against each `RunUsage`, by `id`, while anything is.

`RunUsage` compares by value, so it can't be a key itself. An entry only exists while a reservation holds
something against it, and a reservation keeps its `RunUsage` alive, so the `id` can't be reused meanwhile.
"""


def _reserve(usage: RunUsage, *, tool_calls: int = 0, requests: int = 0) -> None:
    entry = _reserved.setdefault(id(root_usage(usage)), _Reserved())
    entry.tool_calls += tool_calls  # usage-attribution: a reservation count in the side table, not a run's usage
    entry.requests += requests  # usage-attribution: a reservation count in the side table, not a run's usage


def _unreserve(usage: RunUsage, *, tool_calls: int = 0, requests: int = 0) -> None:
    key = id(root_usage(usage))
    entry = _reserved[key]
    entry.tool_calls -= tool_calls
    entry.requests -= requests
    if not entry.tool_calls and not entry.requests:
        del _reserved[key]


@dataclass(eq=False)
class _RunningCall:
    reservation: ToolCallReservation
    call: ToolCallPart
    released: bool = False

    def release(self) -> None:
        if not self.released:
            self.released = True
            self.reservation.release(self.call.tool_call_id)


_running_call: ContextVar[_RunningCall | None] = ContextVar('pydantic_ai.running_tool_call', default=None)
"""The reserved call this task is executing, so it can be released at the moment it's counted.

Each call runs in its own task, so concurrent calls each see their own.
"""


@dataclass(eq=False)
class _Claim:
    usage: RunUsage
    spent: bool = False


_claim: ContextVar[_Claim | None] = ContextVar('pydantic_ai.claimed_request', default=None)
"""The request a caller already counted in `usage.requests` for the nested run it's about to start."""


@contextmanager
def claimed_request(usage: RunUsage) -> Generator[None]:
    """Mark the first request a run makes on `usage` in this block as already counted in `usage.requests`.

    A caller that adds one to `usage.requests` before it awaits a nested run, so that runs sharing `usage` see the
    request in flight, has counted it. That request is checked but not reserved again, or other runs would count
    it twice. Later requests of the nested run, a retry say, reserve as usual.

    The token is a `ContextVar`, so any request on `usage` made from a task started inside the block consumes it: only
    wrap the one nested run the claim is for.
    """
    token = _claim.set(_Claim(usage))
    try:
        yield
    finally:
        _claim.reset(token)


_reserving_all: ContextVar[bool] = ContextVar('pydantic_ai.reserving_all', default=False)
"""Whether runs started here reserve their requests and tool calls even when their own limits don't cap them."""


@contextmanager
def reserving_all() -> Generator[None]:
    """Reserve the requests and tool calls of runs started in this block even when their own limits don't cap them.

    For a run whose usage a limit above it reads while it runs, like a delegate that counts its usage separately
    under a parent run's `request_limit` or `tool_calls_limit`: its request or calls in flight then count against that
    limit, as reserved ones do, and are released at the moment they're counted.
    """
    token = _reserving_all.set(True)
    try:
        yield
    finally:
        _reserving_all.reset(token)


def reserves(limit: int | None) -> bool:
    """Whether a run reserves what `limit` caps: when it's set, or inside `reserving_all`."""
    return limit is not None or _reserving_all.get()


def reserved_tool_calls(usage: RunUsage) -> int:
    """How many tool calls runs sharing `usage` have approved but not yet counted in `usage.tool_calls`.

    Only runs with a `tool_calls_limit`, or started inside `reserving_all`, reserve their calls. A run that gives a
    delegate its own budget on top of `usage` starts that budget from `usage.tool_calls + reserved_tool_calls(usage)`,
    so the calls already in flight, like the one running the delegate, don't come out of it.
    """
    entry = _reserved.get(id(root_usage(usage)))
    return entry.tool_calls if entry is not None else 0


def reserved_requests(usage: RunUsage) -> int:
    """How many model requests runs sharing `usage` have approved but not yet counted in `usage.requests`.

    Only runs with a `request_limit`, or started inside `reserving_all`, reserve their requests. A run that gives
    a delegate its own budget on top of `usage` starts that budget from `usage.requests + reserved_requests(usage)`,
    so the request already in flight, like the one whose hook runs the delegate, doesn't come out of it.
    """
    entry = _reserved.get(id(root_usage(usage)))
    return entry.requests if entry is not None else 0


def reserved_usage_limits(usage: RunUsage, usage_limits: UsageLimits | None) -> UsageLimits | None:
    """`usage_limits` with the requests that runs sharing `usage` have reserved taken out of `request_limit`.

    For a durable unit, which gets a rebuilt copy of `usage` and can't see the reservations of the run that
    scheduled it: the limits it's handed leave room only for what's still free.
    """
    reserved = reserved_requests(usage)
    if usage_limits is None or usage_limits.request_limit is None or not reserved:
        return usage_limits
    return replace(usage_limits, request_limit=max(usage_limits.request_limit - reserved, 0))


class ToolCallReservation:
    """The approved calls of one run step that are still reserved against its `RunUsage`.

    Calls are held by `tool_call_id`, which outlives the `ToolCallPart` an approval's `override_args` replaces.
    """

    def __init__(self, usage: RunUsage) -> None:
        self.usage = usage
        self._held: Counter[str] = Counter()

    def hold(self, calls: Sequence[ToolCallPart]) -> None:
        """Reserve `calls` until each is counted or released."""
        self._held.update(call.tool_call_id for call in calls)
        _reserve(self.usage, tool_calls=len(calls))

    def release_calls(self, calls: Sequence[ToolCallPart]) -> None:
        """Release whatever is still held for `calls`, like ones a handler approves after the batch deferred them."""
        for call in calls:
            self.release(call.tool_call_id, self._held[call.tool_call_id])

    @contextmanager
    def running(self, call: ToolCallPart) -> Generator[None]:
        """Execute `call`, releasing its reservation once it's counted, or at the latest once it's done."""
        running = _RunningCall(self, call)
        token = _running_call.set(running)
        try:
            yield
        finally:
            _running_call.reset(token)
            running.release()

    def release_all(self) -> None:
        """Release every call still reserved, once the batch is done."""
        for tool_call_id, count in list(self._held.items()):
            self.release(tool_call_id, count)

    def release(self, tool_call_id: str, count: int = 1) -> None:
        """Release up to `count` of the calls held under `tool_call_id`."""
        count = min(count, self._held[tool_call_id])
        if not count:
            return
        self._held[tool_call_id] -= count
        _unreserve(self.usage, tool_calls=count)


class RequestReservation:
    """The model request of one run step that's still reserved against its `RunUsage`, if it is."""

    def __init__(self, usage: RunUsage) -> None:
        self.usage = usage
        self._held = False

    def reserve(self, usage_limits: UsageLimits) -> None:
        """Raise if sending a request would exceed `usage_limits`, else reserve it until it's counted or released.

        Checking and reserving happen with no `await` between, so no other run passes the same check meanwhile.
        """
        self.release()
        self.check(usage_limits, self.usage)
        claim = _claim.get()
        if claim is not None and claim.usage is self.usage and not claim.spent:
            claim.spent = True
            return
        if reserves(usage_limits.request_limit):
            self._held = True
            _reserve(self.usage, requests=1)

    def check(self, usage_limits: UsageLimits, usage: RunUsage) -> None:
        """Check `usage`, a copy of this run's usage with more counted, against `usage_limits`.

        It counts the requests other runs sharing the `RunUsage` reserved, not this one's own.
        """
        others = reserved_requests(self.usage) - self._held
        if others:
            usage = deepcopy(usage)
            usage.requests += others  # usage-attribution: a deepcopy, projected forward to check a limit
        usage_limits.check_before_request(usage)

    def release(self) -> None:
        """Release the request, once it's counted or known not to be. Does nothing if it isn't held."""
        if self._held:
            self._held = False
            _unreserve(self.usage, requests=1)


def release_counted_tool_call(call: ToolCallPart) -> None:
    """Release `call`'s reservation now that it's counted in `RunUsage.tool_calls`.

    Called right after the count, with no `await` in between, so no other run sees the call both reserved
    and counted. Only the call this task is executing is released: calls counted inside it, by a tool that
    executes other tools of its run or by a delegate agent run, are not that call.
    """
    running = _running_call.get()
    if running is not None and running.call is call:
        running.release()
