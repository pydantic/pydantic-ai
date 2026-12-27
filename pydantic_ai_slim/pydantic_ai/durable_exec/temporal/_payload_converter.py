from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from contextvars import ContextVar
from typing import Any, TypeVar

from pydantic import TypeAdapter
from pydantic_core import PydanticSerializationError, SchemaSerializer, to_json
from pydantic_core.core_schema import any_schema
from temporalio.api.common.v1 import Payload
from temporalio.contrib.pydantic import (
    PydanticJSONPlainPayloadConverter,
    PydanticPayloadConverter,
    ToJsonOptions,
)
from temporalio.converter import CompositePayloadConverter, DefaultPayloadConverter, JSONPlainPayloadConverter
from temporalio.exceptions import ApplicationError

from pydantic_ai._event_registry import event_registry_version

_activity_result: ContextVar[object] = ContextVar('pydantic_ai_temporal_activity_result', default=None)
"""What the running activity's handler returned, which Temporal encodes after the handler is done.

Each activity runs in its own task, so it sees only its own.
"""

_ResultT = TypeVar('_ResultT')


def record_activity_result(result: _ResultT) -> _ResultT:
    """Return `result`, what an activity is about to return, noting it for `PydanticAIPayloadConverter`."""
    _activity_result.set(result)
    return result


_UNKNOWN_TYPE_ERROR = 'Unable to serialize unknown type: '

_type_adapters: dict[Any, tuple[int, TypeAdapter[Any]]] = {}
"""The adapter built for each type hint, with the event-registry version it was built at.

The cache is replay-safe: a `TypeAdapter` is a pure function of its type hint and of the event
registries at build time, and an entry is only served at the version it was built at, so hits and
misses validate identically and cannot change workflow history. The registry version matters because
a hint containing `AgentStreamEvent` embeds a snapshot of the registered `CustomEvent`/`CapabilityEvent`
classes (see `event_family_schema`): without it, a worker that built an adapter before the module
defining an event class was imported would decode that class's events as `Unknown*` for the rest of
its life, and two workers in one deployment could disagree based on import order alone.

Each hint keeps only the adapter for the newest version: the version only grows, so an adapter built
at an older one can never be served again, and keeping it would grow memory with every registration
in a process that keeps defining event classes after startup (#18840).

It is deliberately unbounded in hints. Hints reach it from workflow and activity signatures and from
explicit `result_type=` arguments, all of which are written in application code, so the key space is
fixed by the code rather than growing with traffic. Bounding it is the wrong tool: an LRU smaller than
the set of hints a worker cycles through has a 0% hit rate, because each lookup evicts the entry
needed next, so it pays the full `TypeAdapter` build on every payload — the problem this cache exists
to solve (#7027). An application that builds new type objects per request should reuse them instead,
as each distinct hint is retained for the life of the worker.
"""


def type_adapter(type_hint: Any) -> TypeAdapter[Any]:
    """The cached adapter for `type_hint`, rebuilt if an event class registered since the last build."""
    version = event_registry_version()
    cached = _type_adapters.get(type_hint)
    if cached is not None and cached[0] == version:
        return cached[1]
    adapter = TypeAdapter(type_hint)
    _type_adapters[type_hint] = (version, adapter)
    return adapter


class PydanticAIJSONPlainPayloadConverter(PydanticJSONPlainPayloadConverter):
    """Pydantic JSON converter that reuses `TypeAdapter` instances during deserialization."""

    def from_payload(self, payload: Payload, type_hint: type | None = None) -> Any:
        hint = type_hint if type_hint is not None else Any
        adapter: TypeAdapter[Any]
        try:
            hash(hint)
        except TypeError:
            # Pydantic accepts some unhashable hints; they remain valid but cannot be cached.
            adapter = TypeAdapter(hint)
        else:
            adapter = type_adapter(hint)
        return adapter.validate_json(payload.data)


class PydanticAIPayloadConverter(PydanticPayloadConverter):
    """Temporal Pydantic payload converter with memoized deserialization adapters.

    Custom payload converters can inherit from this class to retain the adapter cache while replacing
    or extending other conversion behavior.
    """

    _to_json_options: ToJsonOptions | None = None

    def __init__(self, to_json_options: ToJsonOptions | None = None) -> None:
        self._to_json_options = to_json_options
        json_payload_converter = PydanticAIJSONPlainPayloadConverter(to_json_options)
        CompositePayloadConverter.__init__(
            self,
            *(
                converter if not isinstance(converter, JSONPlainPayloadConverter) else json_payload_converter
                for converter in DefaultPayloadConverter.default_encoding_payload_converters
            ),
        )

    def to_payloads(self, values: Sequence[object]) -> list[Payload]:
        """Fail an activity for good when its result holds a value of a type that can't be serialized.

        Temporal encodes a result after the activity returns, and would otherwise retry that failure like any
        other, running the activity again each time (#20482). Caught here rather than in the JSON converter, so
        a subclass with its own JSON converter is covered.
        """
        try:
            return super().to_payloads(values)
        except PydanticSerializationError as error:
            # Only the activity's own result: code in an activity that encodes a value of its own, like an
            # interceptor, gets the error it expects.
            result = _activity_result.get()
            if not any(value is result for value in values):
                raise
            # Every other serialization failure is retried, as a later attempt can succeed: a serializer or
            # computed field that raised, say. So are circular references, invalid UTF-8 bytes and generators,
            # which can't be told apart from those here. So the first failure's text must say the type is unknown, as
            # a serializer may handle such a value and raise for another reason. The text alone isn't enough either:
            # a computed field that calls `to_json` produces it too, so the result must also hold such a value.
            if _UNKNOWN_TYPE_ERROR not in str(error) or not self._holds_unknown_type(result):
                raise
            raise ApplicationError(str(error), type=type(error).__name__, non_retryable=True) from error

    def _holds_unknown_type(self, value: object) -> bool:
        unknown: list[object] = []
        # This pass can fail on something else, like a circular reference, after it has seen the unknown value.
        with suppress(Exception):
            if options := self._to_json_options:
                SchemaSerializer(any_schema()).to_json(
                    value, exclude_unset=options.exclude_unset, fallback=unknown.append
                )
            else:
                to_json(value, fallback=unknown.append)
        return bool(unknown)
