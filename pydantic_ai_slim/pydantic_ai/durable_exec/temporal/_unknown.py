"""Write unknown capability parts and events in their flat form into Temporal payloads.

The payload converter serializes by runtime type, which skips the schema that flattens an unknown envelope's `data`, so
it would nest once per hop and a receiver that has the class registered would get the field defaults.
"""

from __future__ import annotations

import copy
from typing import Annotated, TypeGuard, TypeVar

import pydantic

from pydantic_ai._enqueue import PendingMessage, UnitSideEffects
from pydantic_ai._event_registry import _flatten_unknown  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.durable_exec._capability_operation import (
    CapabilityOperationResult,
    ModelRequestContextProjection,
    _ModelRequestContextResult,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._toolset import _CarriesSideEffects  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.messages import (
    _CAPABILITY_EVENT_ENVELOPE_FIELDS,  # pyright: ignore[reportPrivateUsage]
    _CAPABILITY_PART_ENVELOPE_FIELDS,  # pyright: ignore[reportPrivateUsage]
    _CUSTOM_EVENT_ENVELOPE_FIELDS,  # pyright: ignore[reportPrivateUsage]
    EnqueuedMessagesEvent,
    ModelRequest,
    UnknownCapabilityEvent,
    UnknownCapabilityPart,
    UnknownCustomEvent,
    _RecordsContentFiles,  # pyright: ignore[reportPrivateUsage]
)

_T = TypeVar('_T')

# No bytes config, so that bytes in `data` are written as a registered class's own fields are.
# Lists, as a `TypeAdapter` of a dataclass alone doesn't take the serializer.
_part_adapter = pydantic.TypeAdapter(
    list[
        Annotated[
            UnknownCapabilityPart,
            pydantic.WrapSerializer(_flatten_unknown(UnknownCapabilityPart, _CAPABILITY_PART_ENVELOPE_FIELDS)),
        ]
    ]
)
_custom_event_adapter = pydantic.TypeAdapter(
    list[
        Annotated[
            UnknownCustomEvent,
            pydantic.WrapSerializer(_flatten_unknown(UnknownCustomEvent, _CUSTOM_EVENT_ENVELOPE_FIELDS)),
        ]
    ]
)
_capability_event_adapter = pydantic.TypeAdapter(
    list[
        Annotated[
            UnknownCapabilityEvent,
            pydantic.WrapSerializer(_flatten_unknown(UnknownCapabilityEvent, _CAPABILITY_EVENT_ENVELOPE_FIELDS)),
        ]
    ]
)

# The attributes through which an activity's arguments or result can hold an unknown object. Subclasses come first.
_CARRIERS: tuple[tuple[type, tuple[str, ...]], ...] = (
    (ModelRequest, ('parts',)),
    (EnqueuedMessagesEvent, ('messages', 'parts')),
    (_ModelRequestContextResult, ('messages', 'appended_messages')),
    (ModelRequestContextProjection, ('messages',)),
    (CapabilityOperationResult, ('value', 'side_effects')),
    # A tool result with content writes itself through its declared types, so is already flat, and holds the tool's own
    # return value, which is never searched.
    (_RecordsContentFiles, ()),
    (_CarriesSideEffects, ('side_effects',)),
    (UnitSideEffects, ('enqueued', 'emitted')),
    (PendingMessage, ('messages',)),
)


def flatten_unknown(value: _T) -> _T:
    """`value` as it goes into a Temporal payload, with each unknown part and event in it replaced by its flat form.

    Only what holds an unknown object is copied, so the live objects are left as they are and everything else is written
    as before. A replaced object is a plain dict, so the result is only for the payload converter.
    """
    if isinstance(value, UnknownCapabilityPart):
        return _part_adapter.dump_python([value], mode='json')[0]
    if isinstance(value, UnknownCustomEvent):
        return _custom_event_adapter.dump_python([value], mode='json')[0]
    if isinstance(value, UnknownCapabilityEvent):
        return _capability_event_adapter.dump_python([value], mode='json')[0]
    changed = {key: flat for key, item in _items(value) if (flat := flatten_unknown(item)) is not item}
    if not changed:
        return value
    if isinstance(value, tuple):
        # A tuple of the same type, whose items pyright can't know.
        return value.__class__(changed.get(key, item) for key, item in _items(value))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]
    result = copy.copy(value)
    for key, flat in changed.items():
        _set_item(result, key, flat)
    return result


def _is_list(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, list | tuple)


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _items(value: object) -> list[tuple[object, object]]:
    """The keys and items of a carrier or container, or nothing for anything else."""
    for carrier, names in _CARRIERS:
        if isinstance(value, carrier):
            return [(name, getattr(value, name)) for name in names]
    if _is_dict(value):
        return list(value.items())
    if _is_list(value):
        return list(enumerate(value))
    return []


def _set_item(container: object, key: object, item: object) -> None:
    if _is_dict(container):
        container[key] = item
    elif isinstance(container, list):
        assert isinstance(key, int)
        container[key] = item
    else:
        assert isinstance(key, str)
        # Also sets a field of a frozen dataclass.
        object.__setattr__(container, key, item)
