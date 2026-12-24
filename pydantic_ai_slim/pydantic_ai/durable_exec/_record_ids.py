"""Replay-stable `record_id`s for the capability parts durable container code creates.

A capability part created in container code, such as one a capability's `before_run` hook enqueues, would get a new
random UUIDv7 every time the code runs. That breaks the replay of an engine that checks what a durable unit is called
with, like Hatchet, once the id reaches a unit's input: through a custom `serialize_run_context` that carries
`messages`, or a `@durable_operation` argument that holds the part.

An engine that replays container code on a replay-safe clock (installed with `override_now_utc`) installs
`replay_stable_record_ids` beside it, seeded with something its replays reproduce, like the run's ID. Each id is then
made from the clock's reading in the context that creates the part and the number of ids made at that reading before,
so a replay creates the same ids in the same order. Like the clock, it's per context: a clock that advances to a
child unit's recorded completion time only in the context that awaited it gives parallel tool calls their own
readings, so their ids don't depend on the order a replay hands their results back in. Contexts that create parts at
the same reading, such as parallel tool calls before any of their units completes, share that reading's sequence, so
their ids follow the order they're scheduled in, which a replay reproduces as long as none of them is waiting on a unit.
"""

from __future__ import annotations

import calendar
import hashlib
import uuid
from collections.abc import Generator
from contextlib import contextmanager

from pydantic_ai._utils import now_utc, override_record_ids

_VERSION_7_FLAGS = 0x0000_0000_0000_7000_8000_0000_0000_0000
"""Version `0b0111` and variant `0b10`, as `pydantic_ai._uuid.uuid7` sets them."""

_MAX_SEQUENCE = 0x3FFF_FFFF
"""The largest number of ids made before at one reading that the 30 bits of a UUIDv7's `counter_lo` hold."""


class _ReplayStableRecordIds:
    """Make UUIDv7-shaped ids from the clock's reading, a sequence per reading, and the seed.

    The layout is that of a UUIDv7, so the ids sort by creation the way `record_id`s do, which picks the latest of the
    parts created at the same time:

        unix_ts_ms (48) | version (4) | microseconds within the ms (12) | variant (2) | sequence (30) | seed hash (32)
    """

    def __init__(self, seed: str) -> None:
        self._seed_hash = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], 'big')
        self._sequences: dict[int, int] = {}
        """How many ids were made at each reading of the clock, in microseconds since the epoch, across contexts.

        One entry per reading a part was created at, kept for the run: a reading can come back in another context.
        """

    def __call__(self) -> str:
        now = now_utc()  # workflow-nondeterminism-ok: the replay-safe clock the engine installs
        # `timegm` reads a naive reading as UTC, where `datetime.timestamp` would read it in the worker's time zone.
        microseconds = calendar.timegm(now.utctimetuple()) * 1_000_000 + now.microsecond
        sequence = self._sequences.get(microseconds, 0)
        self._sequences[microseconds] = sequence + 1
        milliseconds, microsecond_in_ms = divmod(microseconds, 1000)
        value = (
            (milliseconds & 0xFFFF_FFFF_FFFF) << 80
            | microsecond_in_ms << 64
            # More ids at one reading than this can hold would take an engine creating a billion parts between two
            # durable units: it wraps rather than overflowing into the variant bits.
            | (sequence & _MAX_SEQUENCE) << 32
            | self._seed_hash
            | _VERSION_7_FLAGS
        )
        return str(uuid.UUID(int=value))


@contextmanager
def replay_stable_record_ids(seed: str) -> Generator[None]:
    """Give the capability parts created in this context `record_id`s that a replay with the same `seed` reproduces.

    Install it inside the engine's replay-safe clock, as the ids are made from its readings. `seed` must come out the
    same on a replay and tell the run apart from others, such as the durable container's ID and the run's.
    """
    with override_record_ids(_ReplayStableRecordIds(seed)):
        yield
