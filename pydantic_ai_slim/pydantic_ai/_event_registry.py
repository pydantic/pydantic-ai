"""Registry-backed serialization for extensible event families.

Event classes like [`CustomEvent`][pydantic_ai.messages.CustomEvent] are open families: applications
and third-party packages define typed subclasses that must round-trip through the closed
`AgentStreamEvent` discriminated union. Like the native tools union (see
`AbstractNativeTool.__get_pydantic_core_schema__`), the family's inner tagged union is rebuilt from a
registry at schema-generation time, so registered subclasses validate to their own class. Unlike
native tools, an unregistered tag doesn't fail validation: it degrades to an "unknown" envelope
carrying the raw payload in `data`, which re-flattens on serialization so a downstream consumer that
does have the defining module imported recovers the typed event.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import sys
import warnings
import weakref
from collections.abc import Callable, Mapping
from types import GenericAlias, ModuleType
from typing import Any, Generic, TypeVar, cast, overload

import pydantic
import pydantic_core

from . import _utils
from ._utils import is_str_dict
from .exceptions import UserError

_UNKNOWN_TAG = '__unknown__'

RESERVED_EVENT_TAGS = frozenset({_UNKNOWN_TAG})
"""Tags the family schema uses for its synthetic choices; no event class may register under them."""

_registry_version = 0

_host_modules: weakref.WeakValueDictionary[str, ModuleType] = weakref.WeakValueDictionary()
"""The modules that classes registered on the host, and their bases, were defined in: see `_schema_with_host_modules`.

Held weakly, so a module whose classes are registered and then dropped, as capability creation does, isn't kept alive.
"""

_EventClassT = TypeVar('_EventClassT', bound=type)
_DefaultT = TypeVar('_DefaultT')


class EventRegistry(dict[str, _EventClassT], Generic[_EventClassT]):
    """One event family's tag-to-class registry, versioned so schema caches can detect staleness.

    `event_family_schema` snapshots the registry it builds from, so a schema built before a class
    registered keeps degrading that class's events to the unknown envelope. That's correct for a
    schema built once and thrown away, but a consumer that memoizes adapters for the life of a
    process (e.g. Temporal's payload converter) would keep serving the stale one, making decoding
    depend on import order. Such consumers key their memo on `event_registry_version()`, which the
    mutations below bump, so a later registration rebuilds the adapter instead.

    A registry is only ever mutated by item assignment (registration, from `__init_subclass__`),
    `del`, and `pop` (test cleanup), which is why those are the ones overridden. `dict`'s bulk
    mutators would change the registry without bumping the version, leaving a memoizing consumer on
    a stale adapter; register through class definition rather than reaching for them.
    """

    def __setitem__(self, tag: str, event_cls: _EventClassT) -> None:
        super().__setitem__(tag, event_cls)
        # A class first registered inside a sandbox belongs to that sandbox's module, which mustn't outlive it here.
        if not keeps_canonical_registration():
            for base in event_cls.__mro__:
                # Some packages put a stand-in object in `sys.modules`, which may not take a weak reference.
                if isinstance(module := sys.modules.get(base.__module__), ModuleType):
                    _host_modules[base.__module__] = module
        _bump_registry_version()

    def __delitem__(self, tag: str) -> None:
        super().__delitem__(tag)
        _bump_registry_version()

    @overload
    def pop(self, tag: str, /) -> _EventClassT: ...

    @overload
    def pop(self, tag: str, default: _EventClassT | _DefaultT, /) -> _EventClassT | _DefaultT: ...

    def pop(self, tag: str, /, *default: Any) -> Any:
        popped = super().pop(tag, *default)
        _bump_registry_version()
        return popped


def _bump_registry_version() -> None:
    global _registry_version
    _registry_version += 1


def event_registry_version() -> int:
    """A counter bumped whenever any [`EventRegistry`][] changes.

    Cache keys that include this are invalidated by a registration, so an adapter built before an
    event class was imported isn't reused after it is.
    """
    return _registry_version


_SOURCE_FILES: weakref.WeakKeyDictionary[type, str] = weakref.WeakKeyDictionary()


def record_source(cls: type) -> str | None:
    """Return `cls`'s resolved source file, recording it while its module is still in `sys.modules`."""
    if (recorded := _SOURCE_FILES.get(cls)) is not None:
        return recorded
    module = sys.modules.get(cls.__module__)
    filename = getattr(module, '__file__', None)
    if not isinstance(filename, str) or not filename or (filename.startswith('<') and filename.endswith('>')):
        return None
    resolved = os.path.realpath(filename)
    _SOURCE_FILES[cls] = resolved
    return resolved


def is_redefinition(existing: type, cls: type) -> bool:
    """Whether `cls` is the same class as `existing` being defined again.

    A re-run notebook cell, `importlib.reload`, a re-executed docs example, the class recreation
    `@dataclass(slots=True)` performs, or re-importing the same source file under another module name
    replaces its registration; only genuinely distinct classes conflict.
    """
    if existing.__qualname__ != cls.__qualname__:
        return False
    if existing.__module__ == cls.__module__:
        return True
    existing_file = record_source(existing)
    return existing_file is not None and existing_file == record_source(cls)


_replay_isolation_guard: Callable[[], bool] | None = None


def set_replay_isolation_guard(guard: Callable[[], bool]) -> None:
    """Declare when class definitions are happening in an isolated re-execution of the app's modules.

    A durable execution runtime may re-execute application modules in an isolated interpreter view
    while sharing `pydantic_ai` itself with the host process — Temporal's workflow sandbox does
    exactly this. The re-executed copy of an event class is a redefinition of the host's, so left
    alone it would take over the registry, and the host would then decode payloads into a class its
    own `isinstance` checks (including `@on_event(MyEvent)` filtering) don't recognize.

    While `guard()` is true, redefinitions keep the class already registered as the family's
    canonical one. Instances of the re-executed copy still serialize and validate normally: the
    family schema canonicalizes them (see `event_family_schema`), so application code holds one
    event class regardless of which side of the boundary it runs on.
    """
    global _replay_isolation_guard
    _replay_isolation_guard = guard


def keeps_canonical_registration() -> bool:
    """Whether a redefinition right now should leave the existing registration in place."""
    return _replay_isolation_guard is not None and _replay_isolation_guard()


def _earlier_definition_with_other_fields(event_cls: type, value: object) -> type[object] | None:
    """`value`'s class, when it's an earlier definition of `event_cls` that declared other fields, else `None`.

    Such as one made before an edited class was defined again by `importlib.reload`. Compares the field names, which
    is what `_canonicalize` reads off the instance.
    """
    value_type: type = type(value)
    if value_type is event_cls or not is_redefinition(event_cls, value_type):
        return None
    names = {f.name for f in dataclasses.fields(event_cls)}
    return value_type if names != {f.name for f in dataclasses.fields(value_type)} else None


def _canonicalize(value: object, event_cls: type) -> Any:
    """Rebuild a re-executed copy of `event_cls` as `event_cls` itself, so serialization stays exact.

    Only a class the registry considers the same one (see `is_redefinition`) is converted. Such a copy usually comes
    from re-executing the same module source, and reading its fields off it by name is exact. A copy whose fields
    differ (see `_earlier_definition_with_other_fields`), from an edited class defined again, is never passed here: it's
    serialized with its own class's schema instead.

    This is the exception to the "no `fields()` + `getattr` copying" rule in `agent_docs/index.md`:
    that rule protects *our own* statically-known types, where Pyright can check field existence and
    a rename would silently break the copy. `event_cls` is an application-defined subclass resolved
    at runtime, so there is no static field set to check against, and the field names are checked to match first.
    """
    value_type = type(value)
    if value_type is event_cls or not is_redefinition(event_cls, value_type):
        return value
    fields = dataclasses.fields(event_cls)
    # A field declared `init=False` isn't accepted by the constructor, so it's assigned afterwards
    # rather than dropped: `__post_init__` can only recompute one whose value follows from the init
    # fields, and anything else would silently come back as its default.
    canonical = event_cls(**{f.name: getattr(value, f.name) for f in fields if f.init})
    for f in fields:
        if not f.init:
            setattr(canonical, f.name, getattr(value, f.name))
    return canonical


def guard_post_init(cls: type, base_post_init: Callable[[Any], None]) -> None:
    """Keep the base event guards running when a subclass defines its own `__post_init__`.

    A dataclass-generated `__init__` calls only the most-derived `__post_init__`, so a subclass
    that defines one without calling `super().__post_init__()` would silently skip the family's
    construction guards (base instantiation, per-instance tag overrides). Wrapping at class
    definition makes the guards unbypassable; a cooperative `super()` call just re-runs them,
    which is harmless.
    """
    user_post_init = cls.__dict__.get('__post_init__')
    if user_post_init is None or getattr(user_post_init, '_event_guarded', False):
        return

    @functools.wraps(user_post_init)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> None:
        base_post_init(self)
        user_post_init(self, *args, **kwargs)
        # Re-run the guards afterwards too: the user's `__post_init__` could itself corrupt a
        # protocol field (e.g. reassign `name`), and validation is idempotent.
        base_post_init(self)

    guarded._event_guarded = True  # pyright: ignore[reportAttributeAccessIssue]
    cls.__post_init__ = guarded


def shadowed_envelope_fields(cls: type, reserved: frozenset[str]) -> str | None:
    """The class's own field names that shadow the family's envelope fields, or `None`."""
    shadowed = set(_utils.own_annotations(cls)) & reserved
    return ', '.join(sorted(shadowed)) if shadowed else None


def inherited_namespace(cls: type, family: type) -> str | None:
    """The namespace `cls` inherits from its nearest base that carries one, or `None`.

    A registered base holds its namespace inside `_registered_kind`; an `abstract=True` base never
    registered, so it keeps the namespace on its own attribute instead. Either way the search stops at
    the first base that has one, so a subclass takes the namespace of the family it was defined in.
    """
    for base in cls.__mro__[1:]:
        if not issubclass(base, family):
            continue
        if base_kind := base.__dict__.get('_registered_kind'):
            return base_kind.rpartition('.')[0]
        if base_namespace := base.__dict__.get('_abstract_namespace'):
            return base_namespace
    return None


def undecorated_field_base(cls: type, family: type) -> type | None:
    """A class between `cls` and `family` that declares payload fields but isn't a dataclass.

    `@dataclass` only collects fields from bases that are dataclasses themselves, so an intermediate
    base holding shared fields silently contributes nothing unless it is decorated too: the fields
    vanish from the payload, the wire, and every consumer, with no error anywhere. Each base is fully
    built by the time a subclass is being registered, so its decoration can be checked reliably here.
    """
    for base in cls.__mro__[1:]:  # pragma: no branch  # `family` is always in the MRO, so this always breaks
        if base is family or not issubclass(base, family):
            break
        if '__dataclass_fields__' in base.__dict__:
            continue
        # A `ClassVar`-only base loses nothing by not being a dataclass: it carries settings, not payload.
        if _utils.declares_dataclass_fields(base):
            return base
    return None


def inject_tag_field(cls: type, tag_field: str, tag_value: str) -> None:
    """Redeclare `tag_field` on the subclass so it defaults to (and serializes as) the registered tag.

    The annotation is redeclared on the subclass so `@dataclass` (which runs after
    `__init_subclass__`) picks up the new default. On Python 3.14+ the merge wraps the class's lazy
    `__annotate__` function instead of materializing `__annotations__`, preserving PEP 649 deferred
    evaluation for payload fields that reference names defined later in the module.
    """
    _utils.prepend_class_annotations(cls, {tag_field: str})
    setattr(cls, tag_field, dataclasses.field(default=tag_value, kw_only=True))


def event_family_schema(
    handler: pydantic.GetCoreSchemaHandler,
    *,
    registry: Mapping[str, type[Any]],
    tag_field: str,
    unknown_type: type[Any],
    envelope_fields: frozenset[str],
    family: str = 'event',
    late_registration: pydantic.ConfigDict | None = None,
    skip_unbuildable: bool = True,
) -> pydantic_core.core_schema.CoreSchema:
    """Build the tagged union over an event registry, degrading unregistered tags to `unknown_type`.

    `family` names what the registry holds in the warnings about an unregistered tag or an unbuildable class.

    A registered class whose schema can't be built, e.g. because a postponed annotation names something only
    imported under `TYPE_CHECKING`, is left out of the union with a warning, so its tag degrades to the unknown
    envelope like an unregistered one. Otherwise that one class would fail every schema that includes the
    family, including decoding values that never contain it. Without `skip_unbuildable`, for a family whose
    values are persisted like message history, the error is raised instead: a live instance of a skipped class
    can only be carried without its payload, and pydantic-core turns an error raised while serializing a union
    member into a warning, so there's no way to fail loudly once the instance is being saved.

    With `late_registration`, a class registered after this schema was built still validates to, and serializes
    as, itself rather than the unknown envelope, through an adapter of its own built with that config. Without it,
    such a class degrades to the unknown envelope in a schema built before it, as described on [`EventRegistry`][].
    """
    # Snapshot the registry: the union's choices are fixed once this schema is built, so a class
    # registered later must degrade to the unknown envelope rather than produce a dangling tag.
    registered_tags = frozenset(registry)

    late_class = _late_class_finder(registry, registered_tags, tag_field) if late_registration is not None else None

    unknown_schema = pydantic_core.core_schema.no_info_before_validator_function(
        _gather_unknown_payload(tag_field, unknown_type, envelope_fields, family),
        handler.generate_schema(unknown_type),
        serialization=pydantic_core.core_schema.wrap_serializer_function_ser_schema(
            _flatten_unknown(unknown_type, envelope_fields)
        ),
    )
    if late_class is not None and late_registration is not None:
        unknown_schema = _with_late_registration(
            unknown_schema, late_class=late_class, unknown_type=unknown_type, config=late_registration
        )
    choices: dict[str, pydantic_core.core_schema.CoreSchema] = {}
    for tag, event_cls in registry.items():
        if not dataclasses.is_dataclass(event_cls):
            raise UserError(  # pragma: no cover
                f'Event class {event_cls.__qualname__} (registered as {tag!r}) must be a dataclass.'
            )
        try:
            choices[tag] = _canonicalizing_schema(
                handler,
                event_cls,
                late_registration if late_registration is not None else pydantic.ConfigDict(),
                current_class=functools.partial(registry.get, tag),
            )
        except (pydantic.PydanticUndefinedAnnotation, pydantic.PydanticUserError) as e:
            if not skip_unbuildable:
                raise
            warnings.warn(
                f"{family.capitalize()} class {event_cls.__qualname__} (registered as {tag!r}) can't be built, "
                f'so its {family}s validate as {unknown_type.__name__}: {e}',
                UserWarning,
                stacklevel=2,
            )
    # Only the tags that have a choice: a skipped class's tag goes to the unknown envelope.
    discriminator = _tag_discriminator(
        frozenset(choices), registered_tags - choices.keys(), tag_field, unknown_type, late_class
    )
    choices[_UNKNOWN_TAG] = unknown_schema
    return pydantic_core.core_schema.tagged_union_schema(choices, discriminator)


def _tag_discriminator(
    known_tags: frozenset[str],
    skipped_tags: frozenset[str],
    tag_field: str,
    unknown_type: type[Any],
    late_class: Callable[[Any], type[Any] | None] | None,
) -> Callable[[Any], str | None]:
    """The family union's discriminator: a value's tag when it is one of `known_tags`, else the unknown envelope's.

    A dict with any other tag goes to the unknown envelope, and so does an object that is an `unknown_type`, one of a
    class left out of the union because its schema can't be built (`skipped_tags`), or, with `late_class`, one whose
    class registered after the union was built. Any other object matches no choice.
    """

    def discriminator(value: Any) -> str | None:
        if is_str_dict(value):
            tag = value.get(tag_field)
            if isinstance(tag, str) and tag in known_tags:
                return tag
            return _UNKNOWN_TAG
        tag = getattr(value, tag_field, None)
        if isinstance(tag, str) and tag in known_tags:
            return tag
        is_skipped = isinstance(tag, str) and tag in skipped_tags
        is_late = late_class is not None and late_class(value) is not None
        return _UNKNOWN_TAG if isinstance(value, unknown_type) or is_skipped or is_late else None

    return discriminator


def _late_class_finder(
    registry: Mapping[str, type[Any]], known_tags: frozenset[str], tag_field: str
) -> Callable[[Any], type[Any] | None]:
    """A function giving the class a value belongs to, when that class registered after `known_tags` was taken."""

    def late_class(value: Any) -> type[Any] | None:
        tag = value.get(tag_field) if is_str_dict(value) else getattr(value, tag_field, None)
        return registry.get(tag) if isinstance(tag, str) and tag not in known_tags else None

    return late_class


def _with_late_registration(
    unknown_schema: pydantic_core.core_schema.CoreSchema,
    *,
    late_class: Callable[[Any], type[Any] | None],
    unknown_type: type[Any],
    config: pydantic.ConfigDict,
) -> pydantic_core.core_schema.CoreSchema:
    """`unknown_schema`, also validating and serializing a class registered since the schema was built as itself."""
    # Hashable, for the adapter cache.
    frozen = tuple(sorted(config.items()))

    def validate(
        value: Any,
        validate_unknown: pydantic_core.core_schema.ValidatorFunctionWrapHandler,
        info: pydantic_core.core_schema.ValidationInfo,
    ) -> Any:
        if (cls := late_class(value)) is None:
            return validate_unknown(value)
        if isinstance(value, cls):
            return value
        return _validate_as(cls, frozen, value, info)

    def serialize(
        value: Any,
        serialize_unknown: pydantic_core.core_schema.SerializerFunctionWrapHandler,
        info: pydantic_core.core_schema.SerializationInfo,
    ) -> Any:
        if isinstance(value, unknown_type) or (cls := late_class(value)) is None:
            # The wrapped schema's own serializer flattens the unknown envelope.
            return serialize_unknown(value)
        if (own_cls := _earlier_definition_with_other_fields(cls, value)) is not None:
            return _dump_as(own_cls, frozen, value, info)
        return _dump_as(cls, frozen, _canonicalize(value, cls), info)

    return pydantic_core.core_schema.with_info_wrap_validator_function(
        validate,
        unknown_schema,
        serialization=pydantic_core.core_schema.wrap_serializer_function_ser_schema(serialize, info_arg=True),
    )


def _validate_as(
    cls: type[Any], config: tuple[tuple[str, Any], ...], value: Any, info: pydantic_core.core_schema.ValidationInfo
) -> Any:
    """`value` validated with `cls`'s own schema and the family schema's `config`, in the mode `info` validates in."""
    adapter = _late_adapter(cls, config)
    # Passed on, so a validator in the class that reads the caller's context still sees it.
    if info.mode == 'json':
        return adapter.validate_json(pydantic_core.to_json([value]), context=info.context)[0]
    return adapter.validate_python([value], context=info.context)[0]


def _dump_as(
    cls: type[Any], config: tuple[tuple[str, Any], ...], value: Any, info: pydantic_core.core_schema.SerializationInfo
) -> Any:
    """`value` serialized with `cls`'s own schema and the family schema's `config`, as `info` asks."""
    # The adapter dumps a one-item list, so the field selection applies to its only item.
    return _late_adapter(cls, config).dump_python(
        [value],
        mode='json' if info.mode == 'json' else 'python',
        include=_in_list(info.include),
        exclude=_in_list(info.exclude),
        by_alias=info.by_alias,
        exclude_unset=info.exclude_unset,
        exclude_defaults=info.exclude_defaults,
        exclude_none=info.exclude_none,
        round_trip=info.round_trip,
        # Passed on, so a field serializer that redacts on `context={'redact': True}` still does.
        context=info.context,
    )[0]


def _in_list(selection: Any) -> Any:
    """A field selection from `SerializationInfo`, applied to the only item of a one-item list.

    `Any`: pydantic-core types the selection as its own `IncExCall`, and `TypeAdapter.dump_python` takes pydantic's
    `IncEx`, the same shape under a different name.
    """
    return None if selection is None else {0: selection}


@functools.cache
def _late_adapter(cls: type[Any], config: tuple[tuple[str, Any], ...]) -> pydantic.TypeAdapter[list[Any]]:
    """An adapter for a class registered after a family schema was built, with that schema's config.

    A list, because a `TypeAdapter` of a dataclass can't take a config of its own.
    """
    # `list[cls]` built at runtime: `cls` is a class the registry holds, which no type expression can name.
    items: Any = GenericAlias(list, (cls,))
    return pydantic.TypeAdapter(items, config=cast(pydantic.ConfigDict, dict(config)))


def _schema_with_host_modules(handler: pydantic.GetCoreSchemaHandler, event_cls: type[Any]) -> Any:
    """The event class's own schema, built again with the host's modules when its annotations don't resolve.

    Under a `set_replay_isolation_guard`, the isolated side may not have imported the class's module at all. Pydantic
    resolves postponed annotations against `sys.modules`, so when they don't resolve there, the schema is built again
    with the host's module put there. A class that builds without it is left alone: its module can bind a name
    differently, such as a shadowed builtin.
    """
    try:
        return handler.generate_schema(event_cls)
    except pydantic.PydanticUndefinedAnnotation:
        if not keeps_canonical_registration():
            raise
        missing = {
            base.__module__: host_module
            for base in event_cls.__mro__
            if base.__module__ not in sys.modules and (host_module := _host_modules.get(base.__module__))
        }
        if not missing:
            raise
        sys.modules.update(missing)
        try:
            return handler.generate_schema(event_cls)
        finally:
            for name, module in missing.items():
                # Defensive: leave an entry something else put there during the build.
                if sys.modules.get(name) is module:  # pragma: no branch
                    del sys.modules[name]


def _loading_as_current(
    event_cls: type[Any], config: tuple[tuple[str, Any], ...], current_class: Callable[[], type[Any] | None]
) -> pydantic_core.core_schema.WithInfoWrapValidatorFunction:
    """A validator that loads a payload as `current_class()` when that's a later definition of `event_cls`.

    A schema keeps the class registered when it was built. After that class is defined again under its name, such as
    by `importlib.reload`, a payload of its kind loads as the class registered now, as it would through a schema built
    after the redefinition. A live instance is left as it is.
    """

    def validate(
        value: Any,
        validate_built: pydantic_core.core_schema.ValidatorFunctionWrapHandler,
        info: pydantic_core.core_schema.ValidationInfo,
    ) -> Any:
        current = current_class()
        if current is None or current is event_cls or not is_redefinition(event_cls, current):
            return validate_built(value)
        if isinstance(value, current):
            return value
        if not is_str_dict(value):
            return validate_built(value)
        return _validate_as(current, config, value, info)

    return validate


def _canonicalizing_schema(
    handler: pydantic.GetCoreSchemaHandler,
    event_cls: type[Any],
    config: pydantic.ConfigDict,
    *,
    current_class: Callable[[], type[Any] | None],
) -> Any:
    """The event class's own schema, serializing a re-executed copy of it as the registered class.

    Under a `set_replay_isolation_guard`, code on the isolated side holds its own copy of the class
    while the registry keeps the host's. The copy is the same class by every meaning that matters
    here — same module, same qualname, same fields — so serializing it as the registered one is
    exact, and it's what lets both sides use the class they imported.

    A copy whose fields differ, made before an edited class was defined again, such as by `importlib.reload`, is
    serialized with its own class's schema and `config` instead, so what's saved is exactly the fields it has. A
    payload loads as the class registered under the tag now, `current_class()` (see `_loading_as_current`).
    """
    frozen = tuple(sorted(config.items()))

    def serialize(
        value: Any,
        serializer: pydantic_core.core_schema.SerializerFunctionWrapHandler,
        info: pydantic_core.core_schema.SerializationInfo,
    ) -> Any:
        if (own_cls := _earlier_definition_with_other_fields(event_cls, value)) is not None:
            return _dump_as(own_cls, frozen, value, info)
        return serializer(_canonicalize(value, event_cls))

    return pydantic_core.core_schema.with_info_wrap_validator_function(
        _loading_as_current(event_cls, frozen, current_class),
        _schema_with_host_modules(handler, event_cls),
        serialization=pydantic_core.core_schema.wrap_serializer_function_ser_schema(serialize, info_arg=True),
    )


def _gather_unknown_payload(
    tag_field: str, unknown_type: type[Any], envelope_fields: frozenset[str], family: str
) -> Callable[[Any], Any]:
    """Before-validator for the unknown-event envelope: move unrecognized payload fields into `data`.

    The envelope's own `data` slot is synthetic — only this validator ever fills it — so a `data` key
    on the wire is one of the unknown event's payload fields, not the envelope's, and is gathered
    like any other. Treating it as the envelope's would let `_flatten_unknown` promote its entries to
    top-level fields, changing the wire shape of an event whose only payload field is named `data`.
    """
    carried_fields = envelope_fields - {'data'}

    def gather(value: Any) -> Any:
        if _is_skipped_class_instance(value, unknown_type):
            value = _envelope_of(value, carried_fields, unknown_type)
        if is_str_dict(value):
            envelope = {k: v for k, v in value.items() if k in carried_fields}
            payload = {k: v for k, v in value.items() if k not in carried_fields}
            if payload:
                envelope['data'] = payload
            warnings.warn(
                f'Unknown {family} {tag_field} {value.get(tag_field)!r}; validating as {unknown_type.__name__}. '
                f'Is the module that defines this {family} imported? (A serializer built before the {family} '
                f'class was defined also treats it as unknown.)',
                UserWarning,
                stacklevel=2,
            )
            return envelope
        return value

    return gather


def _flatten_unknown(
    unknown_type: type[Any], envelope_fields: frozenset[str]
) -> Callable[[Any, pydantic_core.core_schema.SerializerFunctionWrapHandler], Any]:
    """Serializer for the unknown-event envelope: re-flatten `data` so the typed event can be recovered.

    An instance of a class left out of the union because its schema can't be built is serialized as an envelope with
    no payload: see `_envelope_of`.
    """
    init_fields = frozenset(f.name for f in dataclasses.fields(unknown_type) if f.init) & (envelope_fields - {'data'})

    def flatten(value: Any, serializer: pydantic_core.core_schema.SerializerFunctionWrapHandler) -> Any:
        live_instance = _is_skipped_class_instance(value, unknown_type)
        if live_instance:
            value = unknown_type(**_envelope_of(value, init_fields, unknown_type))
        dumped: Any = serializer(value)
        # The family serializer always produces a dict.
        if not is_str_dict(dumped):  # pragma: no cover
            return dumped
        if is_str_dict(data := dumped.pop('data', None)):
            # The envelope's fields come first, then the payload's, as the class that defines the event writes them, so
            # the event dumps the same bytes in a process that imported that class and in one that didn't.
            return {**dumped, **{key: field for key, field in data.items() if key not in dumped}}
        if not live_instance:
            dumped['data'] = data
        return dumped

    return flatten


def _is_skipped_class_instance(value: Any, unknown_type: type[Any]) -> bool:
    """Whether the unknown envelope's schema got an event object that isn't an envelope.

    The discriminator only routes one here when its class was left out of the union because its schema can't be built.
    """
    return dataclasses.is_dataclass(value) and not isinstance(value, type) and not isinstance(value, unknown_type)


_payload_dropped_classes: weakref.WeakSet[type[object]] = weakref.WeakSet()


def _envelope_of(value: object, fields: frozenset[str], unknown_type: type[Any]) -> dict[str, Any]:
    """The envelope `fields` of an object whose class's schema can't be built, leaving out its payload.

    Only the class's schema knows how its payload serializes: which fields are excluded, which have a custom
    serializer (e.g. one that redacts a secret). Copying the fields without it could write a value the class never
    lets out into a durable journal, so the payload is dropped, with a warning once per class. The envelope fields are
    the family's own, which a subclass can't redeclare, so they're read as declared.
    """
    cls = type(value)
    if cls not in _payload_dropped_classes:
        _payload_dropped_classes.add(cls)
        warnings.warn(
            f"{cls.__qualname__}'s schema can't be built, so an instance of it is carried as {unknown_type.__name__} "
            'without its payload fields.',
            UserWarning,
            stacklevel=3,
        )
    return {name: getattr(value, name) for name in fields}
