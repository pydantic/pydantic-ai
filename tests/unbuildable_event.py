"""A registered `CapabilityEvent` class whose schema can't be built, for tests that it degrades rather than fails (#16264).

Its payload annotation names a type imported only under `TYPE_CHECKING`, which a postponed annotation leaves
unresolvable at runtime. The class is defined per test, so its registration doesn't outlive the test.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic_ai.messages import CAPABILITY_EVENT_TYPES, CapabilityEvent

if TYPE_CHECKING:
    # A name nothing else in the test suite defines, so no namespace pydantic consults can resolve it.
    from decimal import Decimal as UnbuildableChargeAmount

UNBUILDABLE_EVENT_KIND = 'unbuildable_test.charge'

UNBUILDABLE_EVENT_WARNING = r"Event class unbuildable_event_registered\.<locals>\.ChargeEvent \(registered as 'unbuildable_test\.charge'\) can't be built"
"""Matches the warning `event_family_schema` emits when it leaves the class out of the family union."""


@contextmanager
def unbuildable_event_registered() -> Iterator[type[CapabilityEvent]]:
    """Register the unbuildable event class for the duration of the block, yielding it."""

    @dataclass(kw_only=True)
    class ChargeEvent(CapabilityEvent, namespace='unbuildable_test', name='charge'):
        amount: UnbuildableChargeAmount | None = None

    assert CAPABILITY_EVENT_TYPES[UNBUILDABLE_EVENT_KIND] is ChargeEvent
    try:
        yield ChargeEvent
    finally:
        CAPABILITY_EVENT_TYPES.pop(UNBUILDABLE_EVENT_KIND, None)
