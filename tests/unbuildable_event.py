"""Registered `CapabilityEvent` classes whose schema can't be built, for tests that they degrade rather than fail (#16264).

Each has a payload annotation naming a type imported only under `TYPE_CHECKING`, which a postponed annotation leaves
unresolvable at runtime, and a secret field that its schema would keep off the wire. The classes are defined per test,
so their registrations don't outlive the test.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, PlainSerializer

from pydantic_ai.messages import CAPABILITY_EVENT_TYPES, CapabilityEvent

if TYPE_CHECKING:
    # A name nothing else in the test suite defines, so no namespace pydantic consults can resolve it.
    from decimal import Decimal as UnbuildableChargeAmount

UNBUILDABLE_EVENT_KIND = 'unbuildable_test.charge'

UNBUILDABLE_EVENT_WARNING = (
    r"Event class unbuildable_event_registered\.<locals>\.\w+Event \(registered as 'unbuildable_test\.\w+'\) "
    r"can't be built"
)
"""Matches the warning `event_family_schema` emits when it leaves one of the classes out of the family union."""

PAYLOAD_DROPPED_WARNING = r"unbuildable_event_registered\.<locals>\.\w+Event's schema can't be built, so an instance"
"""Matches the warning emitted when a live instance of one of the classes is carried without its payload."""

SECRET = 'sk-unbuildable-secret'


@dataclass
class UnbuildableEvents:
    # Constructors rather than `type[CapabilityEvent]`, so a test can pass the classes' own fields.
    charge: Callable[..., CapabilityEvent]
    """Has `api_key`, excluded from serialization."""
    refund: Callable[..., CapabilityEvent]
    """Has `token`, redacted by a `PlainSerializer`."""


@contextmanager
def unbuildable_event_registered() -> Generator[UnbuildableEvents]:
    """Register the unbuildable event classes for the duration of the block, yielding them."""

    @dataclass(kw_only=True)
    class ChargeEvent(CapabilityEvent, namespace='unbuildable_test', name='charge'):
        amount: UnbuildableChargeAmount | None = None
        api_key: Annotated[str, Field(exclude=True)] = ''

    @dataclass(kw_only=True)
    class RefundEvent(CapabilityEvent, namespace='unbuildable_test', name='refund'):
        amount: UnbuildableChargeAmount | None = None
        token: Annotated[str, PlainSerializer(lambda _: '***')] = ''

    assert CAPABILITY_EVENT_TYPES[UNBUILDABLE_EVENT_KIND] is ChargeEvent
    try:
        yield UnbuildableEvents(charge=ChargeEvent, refund=RefundEvent)
    finally:
        CAPABILITY_EVENT_TYPES.pop(UNBUILDABLE_EVENT_KIND, None)
        CAPABILITY_EVENT_TYPES.pop('unbuildable_test.refund', None)
