"""Record run usage, attributing it to the agent run that produced it.

An agent run span reports the usage of the requests *that run* made — not its nested runs', which
report their own. Summing the agent-run spans in a trace then gives the conversation's total,
matching the sum of the `chat` spans underneath them, which is the point of keeping agent-run usage
in its own attribute namespace: a backend can add these up without counting anything twice.

`RunUsage` alone can't say who produced what. It is accumulated into in place, and the multi-agent
delegation pattern hands the *same* object to concurrent delegates (`usage=ctx.usage`), so neither
the object's contents nor an end-minus-start delta on it distinguishes this run's requests from a
sibling's — concurrent delegates absorb each other.

Which run is producing is a property of the call stack, so that is what this follows. [`accumulate`]
[] makes a run's `RunUsage` the one credited for as long as its span is open, and restores the
enclosing run's on the way out; the `record_*` functions credit only that innermost run. Every run
enters it with `None` when it starts, so a run without a span credits no one rather than the
enclosing run. Asyncio copies the context when a task is created, so concurrent delegates each start
from the parent's and replace it with their own, never seeing each other's.

This module owns the *only* in-place mutation of a run's usage. Incrementing a `RunUsage` field
directly leaves its tokens off the run's span, so `tests/test_usage_attribution.py` fails on a bare
`requests += `, `tool_calls += `, or `.incr(` that isn't marked `# usage-attribution: ok` with a
reason.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from .usage import RequestUsage, RunUsage

__all__ = (
    'accumulate',
    'adjust_usage',
    'record_request',
    'record_tool_call',
    'record_usage',
    'recording_unit_usage',
)

_active: ContextVar[RunUsage | None] = ContextVar['RunUsage | None']('pydantic_ai.usage_attribution', default=None)
_unit: ContextVar[tuple[RunUsage, RunUsage] | None] = ContextVar['tuple[RunUsage, RunUsage] | None'](
    'pydantic_ai.unit_usage', default=None
)


class _Attributed:
    """The usage changes attributed to contexts that recorded them, for one live `RunUsage`.

    Kept only while a durable unit on that object runs. Changes nobody recorded (a direct mutation) are
    pending: the object's change since this entry was created, minus the attributed total and minus what
    exiting units have claimed. A claiming unit's start and exit observe the pending change into batches,
    so a claim covers exactly the batches inside its window that no earlier exit claimed: a neighbour's
    write made before this unit started is in an earlier batch, and a write made during this unit but
    claimed by a neighbour that exits first is no longer in any batch's remainder.
    """

    __slots__ = ('batches', 'claimed', 'remaining', 'total', 'units', 'usage', 'usage_at_creation')

    def __init__(self, usage: RunUsage) -> None:
        self.usage = usage
        self.usage_at_creation = RunUsage() + usage
        self.total = RunUsage()
        self.claimed = RunUsage()
        self.batches: list[RunUsage] = []
        self.remaining = RunUsage()
        self.units = 0

    def pending(self, usage: RunUsage) -> RunUsage:
        """The unrecorded, unclaimed change to `usage` since this entry was created."""
        return (usage - self.usage_at_creation) - self.total - self.claimed

    def observe(self, usage: RunUsage) -> None:
        """Append the pending change since the last observation as a new batch."""
        batch = self.pending(usage) - self.remaining
        self.batches.append(batch)
        self.remaining = self.remaining + batch

    def claim(self, start_batch: int) -> RunUsage:
        """Take every batch from `start_batch` on, leaving them empty, and return their sum."""
        claimed = RunUsage()
        for index in range(start_batch, len(self.batches)):
            claimed.incr(self.batches[index])
            self.batches[index] = RunUsage()
        self.claimed.incr(claimed)
        self.remaining = self.remaining - claimed
        return claimed


_attributed: dict[int, _Attributed] = {}


def _attributed_total(usage: RunUsage) -> RunUsage | None:
    entry = _attributed.get(id(usage))
    return entry.total if entry is not None and entry.usage is usage else None


def _unit_recorded(usage: RunUsage) -> RunUsage | None:
    unit = _unit.get()
    return unit[1] if unit is not None and unit[0] is usage else None


@contextmanager
def recording_unit_usage(usage: RunUsage, *, include_unrecorded: bool = True) -> Generator[RunUsage]:
    """Collect what this context records into `usage`, for a durable unit's recorded result.

    The yielded `RunUsage` is what the unit's own context recorded into `usage`. When `include_unrecorded`,
    it also carries the change to `usage` that nobody recorded — a direct mutation — claimed by this unit so
    a unit still running leaves it out of its own record. Nested units on the same object each collect what
    their own context records; the innermost record wins while it runs.
    """
    recorded = RunUsage()
    entry = _attributed.get(id(usage))
    if entry is None or entry.usage is not usage:
        entry = _Attributed(usage)
        _attributed[id(usage)] = entry
    entry.units += 1
    start_batch = 0
    if include_unrecorded:
        entry.observe(usage)
        start_batch = len(entry.batches)
    previous = _unit.get()
    _unit.set((usage, recorded))
    try:
        yield recorded
    finally:
        # Restored with `set` rather than `reset`, as in `recording_unit_side_effects`: a unit body closed in
        # a different `Context` raises `ValueError` on `reset`.
        _unit.set(previous)
        if include_unrecorded:
            entry.observe(usage)
            recorded.incr(entry.claim(start_batch))
        if previous is not None and previous[0] is usage:
            # A unit inside this one recorded on the same object: its record is part of this unit's.
            previous[1].incr(recorded)
        entry.units -= 1
        if not entry.units:
            del _attributed[id(usage)]


@contextmanager
def accumulate(run_usage: RunUsage | None) -> Generator[None]:
    """Credit `run_usage` with what is recorded in this context, until the block exits.

    A nested run replaces it for the length of its own span, so what the nested run records is its
    own; resetting on the way out hands crediting back to the enclosing run. `None` credits no run:
    each run enters that when it starts, so a run that never opens a span of its own doesn't have
    its usage reported on its caller's.
    """
    token = _active.set(run_usage)
    try:
        yield
    finally:
        _active.reset(token)


def record_request(usage: RunUsage) -> None:
    """Count one model request against this run's usage and against the run that made it."""
    usage.requests += 1
    if (total := _attributed_total(usage)) is not None:
        total.requests += 1
    if (recorded := _unit_recorded(usage)) is not None:
        recorded.requests += 1
    if (run_usage := _active.get()) is not None:
        run_usage.requests += 1


def record_tool_call(usage: RunUsage) -> None:
    """Count one successful tool call against this run's usage and against the run that made it."""
    usage.tool_calls += 1
    if (total := _attributed_total(usage)) is not None:
        total.tool_calls += 1
    if (recorded := _unit_recorded(usage)) is not None:
        recorded.tool_calls += 1
    if (run_usage := _active.get()) is not None:
        run_usage.tool_calls += 1


def record_usage(usage: RunUsage, recorded: RunUsage | RequestUsage) -> None:
    """Add recorded usage to this run's usage and to the run that produced it.

    `recorded` is one response's `RequestUsage`, or the `RunUsage` delta a durable operation
    accumulated across the boundary — which carries its own requests and tool calls.
    """
    usage.incr(recorded)
    if (total := _attributed_total(usage)) is not None:
        total.incr(recorded)
    if (unit := _unit_recorded(usage)) is not None:
        unit.incr(recorded)
    if (run_usage := _active.get()) is not None:
        run_usage.incr(recorded)


def adjust_usage(usage: RunUsage, delta: RunUsage | RequestUsage) -> None:
    """Change a run's usage without crediting a span: the durable unit doing it, if any, records the change.

    For the library's own direct writes to `ctx.usage`, and for a container applying a unit's recorded
    usage while another unit on the same object still runs, so the running unit's record leaves the
    applied change out of its unattributed part.
    """
    usage.incr(delta)
    if (total := _attributed_total(usage)) is not None:
        total.incr(delta)
    if (recorded := _unit_recorded(usage)) is not None:
        recorded.incr(delta)
