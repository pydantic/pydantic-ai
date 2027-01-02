"""Write unknown capability parts and events in their flat form into Temporal payloads.

The payload converter serializes by runtime type, which skips the schema that flattens an unknown envelope's `data`, so
it would nest once per hop and a receiver that has the class registered would get the field defaults.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TypeGuard, TypeVar, overload

from pydantic_ai._enqueue import PendingMessage, UnitSideEffects
from pydantic_ai.durable_exec._capability_operation import (
    CapabilityOperationResult,
    ModelRequestContextProjection,
    _ModelRequestContextResult,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._toolset import _CarriesSideEffects  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    ModelRequest,
    UnknownCapabilityEvent,
    UnknownCapabilityPart,
    UnknownCustomEvent,
    _RecordsContentFiles,  # pyright: ignore[reportPrivateUsage]
)

_T = TypeVar('_T')

# The framework's own carriers, and the attributes through which they hold an unknown object. Subclasses come first.
# Nothing else is searched: what a user's operation takes or returns is read back through its declared types, which
# may not read the flat form.
_CARRIERS: tuple[tuple[type, tuple[str, ...]], ...] = (
    (ModelRequest, ('parts',)),
    (EnqueuedMessagesEvent, ('messages', 'parts')),
    (_ModelRequestContextResult, ('messages', 'appended_messages')),
    (ModelRequestContextProjection, ('messages',)),
    (CapabilityOperationResult, ('side_effects',)),
    # A tool result with content writes itself through its declared types, so is already flat, and holds the tool's own
    # return value, which is never searched.
    (_RecordsContentFiles, ()),
    (_CarriesSideEffects, ('side_effects',)),
    (UnitSideEffects, ('enqueued', 'emitted')),
    (PendingMessage, ('messages',)),
)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_operation_result(value: object) -> TypeGuard[CapabilityOperationResult[object]]:
    return isinstance(value, CapabilityOperationResult)


@overload
def flatten_unknown(value: list[_T], *, request_context_result: bool = False) -> list[_T]: ...


@overload
def flatten_unknown(value: _T, *, request_context_result: bool = False) -> _T: ...


def flatten_unknown(value: object, *, request_context_result: bool = False) -> object:
    """`value` as it goes into a Temporal payload, with each unknown part and event in it replaced by its flat form.

    `value` is a framework carrier or a list of them; anything else is returned as is. Only what holds an unknown object
    is copied, so the live objects are left as they are and everything else is written as before. A replaced object is a
    plain dict, so the result is only for the payload converter.

    With `request_context_result`, `value` is the result of an operation declared to return a request context, whose
    value is searched too.
    """
    if isinstance(value, UnknownCapabilityPart | UnknownCustomEvent | UnknownCapabilityEvent):
        # The field values themselves, so the payload converter writes each one as it would under `data`.
        envelope = {f.name: getattr(value, f.name) for f in dataclasses.fields(value) if f.name != 'data'}
        return {**envelope, **{key: item for key, item in (value.data or {}).items() if key not in envelope}}
    if _is_list(value):
        flattened = [flatten_unknown(item) for item in value]
        return flattened if any(new is not old for new, old in zip(flattened, value)) else value
    return _flatten_carrier(value, request_context_result=request_context_result)


def _flatten_carrier(value: object, *, request_context_result: bool) -> object:
    """A copy of the framework carrier `value` with what it holds flattened, or `value` itself if that changes nothing."""
    for carrier, names in _CARRIERS:
        if isinstance(value, carrier):
            break
    else:
        return value
    if request_context_result and _is_operation_result(value):
        names = ('value', *names)
    changed: dict[str, object] = {}
    for name in names:
        held = getattr(value, name)
        # `EnqueuedMessagesEvent` declares tuples, and `ModelRequest.parts` may be one.
        items = list(held) if _is_tuple(held) else held
        if (flat := flatten_unknown(items)) is not items:
            changed[name] = flat
    if not changed:
        return value
    result = copy.copy(value)
    for name, flat in changed.items():
        # Also sets a field of a frozen dataclass.
        object.__setattr__(result, name, flat)
    return result
