"""Shared spec utilities for constructing objects from YAML/JSON/dict specifications.

This module provides the `NamedSpec` class (generalized from `EvaluatorSpec` in pydantic_evals)
and registry/loading utilities that can be reused by both the evaluator system and the capability system.
"""

from __future__ import annotations

import inspect
import sys
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypeVar, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    GetPydanticSchema,
    RootModel,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
    with_config,
)
from pydantic.errors import PydanticInvalidForJsonSchema
from pydantic_core import PydanticOmit, SchemaError, to_jsonable_python
from pydantic_core.core_schema import SerializationInfo, SerializerFunctionWrapHandler
from typing_extensions import TypedDict

from pydantic_ai._utils import get_function_type_hints, is_classvar_annotation, own_annotations

if TYPE_CHECKING:
    from pydantic import ModelWrapValidatorHandler

T = TypeVar('T')


def serializes_as_string_keyed_dict(value: Any) -> bool:
    """Check if a value would serialize to a dict with all string keys.

    When serialize() uses the compact tuple form (arguments = (value,)), the serialized
    output becomes {Name: value}. On deserialization, _SerializedNamedSpec._args
    treats any dict with all-string keys as kwargs. This means a single positional argument
    that is itself a dict (like ModelSettings) would be incorrectly unpacked as kwargs
    on the round-trip. We avoid the compact form in this case.
    """
    jsonable = to_jsonable_python(value, serialize_unknown=True)
    return isinstance(jsonable, dict) and all(isinstance(k, str) for k in jsonable)  # pyright: ignore[reportUnknownVariableType]


class NamedSpec(BaseModel):
    """A specification for constructing a named object from serialized arguments.

    Supports three short forms:
    * `'MyClass'` — no arguments
    * `{'MyClass': single_arg}` — a single positional argument, unless it is a mapping with string keys
    * `{'MyClass': {k1: v1, k2: v2}}` — keyword arguments
    """

    name: str
    """The name of the class to construct."""

    arguments: None | tuple[Any] | dict[str, Any]
    """The arguments to pass to the constructor.

    Can be None (no arguments), a tuple (a single positional argument), or a dict (keyword arguments).
    """

    @property
    def args(self) -> tuple[Any, ...]:
        """Get the positional arguments."""
        if isinstance(self.arguments, tuple):
            return self.arguments
        return ()

    @property
    def kwargs(self) -> dict[str, Any]:
        """Get the keyword arguments."""
        if isinstance(self.arguments, dict):
            return self.arguments
        return {}

    @model_validator(mode='wrap')
    @classmethod
    def deserialize(cls, value: Any, handler: ModelWrapValidatorHandler[NamedSpec]) -> NamedSpec:
        """Deserialize a NamedSpec from various formats."""
        try:
            return handler(value)
        except ValidationError as exc:
            try:
                deserialized = _SerializedNamedSpec.model_validate(value)
            except ValidationError:
                raise exc  # raise the original error
            return deserialized.to_named_spec(cls)

    @model_serializer(mode='wrap')
    def serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        """Serialize using the appropriate short-form if possible."""
        if isinstance(info.context, dict) and info.context.get('use_short_form'):  # pyright: ignore[reportUnknownMemberType]
            if self.arguments is None:
                return self.name
            elif isinstance(self.arguments, tuple):
                # A single positional arg that serializes as a string-keyed dict would be
                # misinterpreted as kwargs on deserialization. Fall back to the long form.
                if serializes_as_string_keyed_dict(self.arguments[0]):
                    return handler(self)
                return {self.name: self.arguments[0]}
            else:
                return {self.name: self.arguments}
        else:
            return handler(self)


class _SerializedNamedSpec(RootModel[str | dict[str, Any]]):
    """Internal class for handling the serialized form of a NamedSpec."""

    @field_validator('root')
    @classmethod
    def enforce_one_key(cls, value: str | dict[str, Any]) -> Any:
        """Enforce that the root value has exactly one key when it is a dict."""
        if isinstance(value, str):
            return value
        if len(value) != 1:
            raise ValueError(f'Expected a single key containing the class name, found keys {list(value.keys())}')
        return value

    @property
    def _name(self) -> str:
        if isinstance(self.root, str):
            return self.root
        return next(iter(self.root.keys()))

    @property
    def _args(self) -> None | tuple[Any] | dict[str, Any]:
        if isinstance(self.root, str):
            return None

        value = next(iter(self.root.values()))

        if isinstance(value, dict):
            keys: list[Any] = list(value.keys())  # pyright: ignore[reportUnknownArgumentType]
            if all(isinstance(k, str) for k in keys):
                return cast(dict[str, Any], value)

        # Anything else is passed as a single positional argument
        return (cast(Any, value),)

    def to_named_spec(self, cls: type[NamedSpec] = NamedSpec) -> NamedSpec:
        return cls(name=self._name, arguments=self._args)


class CapabilitySpec(NamedSpec):
    """A capability specification, distinguishable from other NamedSpec types for schema generation.

    In JSON schemas, fields typed as CapabilitySpec are replaced with the full
    capability Union (the same set of types used in `AgentSpec.capabilities`).
    """


def build_registry(
    *,
    custom_types: Sequence[type[T]],
    defaults: Sequence[type[T]],
    get_name: Callable[[type[T]], str | None],
    label: str,
    validate: Callable[[type[T]], None] | None = None,
) -> Mapping[str, type[T]]:
    """Create a registry of types from default and custom types.

    Args:
        custom_types: Additional classes to include in the registry.
        defaults: Default classes to include (can be overridden by custom types).
        get_name: Callable to get the serialization name from a class. Return None to opt out.
        label: Human-readable label for error messages.
        validate: Optional callback to validate each custom type.

    Returns:
        A mapping from names to classes.
    """
    registry: dict[str, type[T]] = {}

    for cls in custom_types:
        if validate is not None:
            validate(cls)
        name = get_name(cls)
        if name is None:
            raise ValueError(f'Custom {label} class {cls.__name__} has opted out of serialization (name is None)')
        if name in registry:
            raise ValueError(f'Duplicate {label} class name: {name!r}')
        registry[name] = cls

    for cls in defaults:
        name = get_name(cls)
        if name is not None:
            # Allow overriding the defaults with custom types without raising an error
            registry.setdefault(name, cls)

    return registry


def load_from_registry(
    registry: Mapping[str, type[T]],
    spec: NamedSpec,
    *,
    label: str,
    custom_types_param: str,
    context: str | None = None,
    instantiate: Callable[[type[T], tuple[Any, ...], dict[str, Any]], T] | None = None,
) -> T:
    """Load an object from the registry based on a specification.

    Args:
        registry: Mapping from names to classes.
        spec: Specification of the object to load.
        label: Human-readable label for error messages.
        custom_types_param: Name of the parameter for custom types, used in error messages.
        context: Optional context for error messages.
        instantiate: Optional callback to instantiate the class. Default: `cls(*args, **kwargs)`.

    Returns:
        An initialized instance.
    """
    name = spec.name
    cls = registry.get(name)
    if cls is None:
        raise ValueError(
            f'{label.capitalize()} {name!r} is not in the provided `{custom_types_param}`. Valid choices: {list(registry.keys())}.'
            f' If you are trying to use a custom {label}, you must include it in the `{custom_types_param}` argument.'
        )
    try:
        if instantiate is not None:
            return instantiate(cls, spec.args, spec.kwargs)
        else:
            return cls(*spec.args, **spec.kwargs)
    except Exception as e:
        detail = f' for {context}' if context else ''
        raise ValueError(f'Failed to instantiate {label} {spec.name!r}{detail}: {e}') from e


def filter_serializable_type(tp: Any) -> Any | None:
    """Filter a type to only include members that can be represented in JSON schema.

    For Union types, removes non-serializable members (TypeVars, Callables).
    Returns None if the type is entirely non-serializable.
    """
    # TypeVar is not serializable
    if isinstance(tp, TypeVar):
        return None

    origin = typing.get_origin(tp)

    # Callable is not serializable
    if origin is Callable:
        return None

    # Union: filter members
    if origin is typing.Union or isinstance(tp, types.UnionType):
        args = typing.get_args(tp)
        filtered = [fa for a in args if (fa := filter_serializable_type(a)) is not None]
        if not filtered:
            return None
        if len(filtered) == 1:
            return filtered[0]
        return typing.Union[tuple(filtered)]  # noqa: UP007

    # Other generics (list[X], dict[X, Y]): all args must be serializable
    args = typing.get_args(tp)
    if args and any(filter_serializable_type(a) is None for a in args):
        return None

    return tp


@dataclass(frozen=True)
class UnresolvedHints:
    """The spec parameters of a schema target whose type hints could not be resolved, like a `TYPE_CHECKING` import."""

    name: str
    """The name the target is registered under."""

    errors: dict[str, tuple[str | None, str]]
    """Each parameter's module its hint was resolved in, if known, and its resolution error, like
    `NameError: name 'Decimal' is not defined`, in parameter order."""

    required: frozenset[str]
    """The required parameters among them, which the schema accepts any value for instead of leaving out."""

    @property
    def module_clause(self) -> str:
        """Where to import the types at runtime: the modules, in a leading clause, or nothing if none is known."""
        modules = [f'`{module}`' for module in dict.fromkeys(module for module, _ in self.errors.values()) if module]
        return f' in {" and ".join(modules)}' if modules else ''

    @property
    def cause(self) -> str:
        """Say which type hints could not be resolved, and why."""
        reasons = '; '.join(dict.fromkeys(error for _, error in self.errors.values()))
        return f'the type hints of {", ".join(f"`{name}`" for name in self.errors)} could not be resolved ({reasons})'

    def describe(self, schema: str) -> str:
        """Say which parameters `schema` leaves out or accepts any value for, and why."""
        left_out = [f'`{name}`' for name in self.errors if name not in self.required]
        any_value = [f'`{name}`' for name in self.errors if name in self.required]
        effects: list[str] = []
        if left_out:
            effects.append(f'leaves out {", ".join(left_out)}')
        if any_value:
            effects.append(f'accepts any value for {", ".join(any_value)}')
        return f'{self.cause}, so the {schema} {" and ".join(effects)}'


def has_generated_dataclass_init(cls: type[Any]) -> bool:
    """Whether `cls.__init__` is one `@dataclass` generated, which takes exactly the parameters its signature shows.

    `@dataclass` keeps an `__init__` written in the class body, and a decorator can replace the one it generates.
    """
    init = cls.__init__
    # `@dataclass` defines each `__init__` it generates inside a `__create_fn__` function.
    return inspect.isfunction(init) and init.__code__.co_qualname == '__create_fn__.<locals>.__init__'


def build_schema_types(
    registry: Mapping[str, type[Any]],
    *,
    get_schema_target: Callable[[type[Any]], Any] | None = None,
    on_unresolved_hints: Callable[[UnresolvedHints], None] | None = None,
) -> list[Any]:
    """Build a list of schema types from a registry for JSON schema generation.

    Args:
        registry: Mapping from names to classes.
        get_schema_target: Optional callback to get the schema target (e.g. `from_spec` method)
            from a class. Default: use the class itself.
        on_unresolved_hints: Optional callback, called for each target whose schema types leave out or accept any
            value for parameters whose type hints could not be resolved.

    Returns:
        A list of types suitable for use in a Union for JSON schema generation.
    """
    schema_types: list[Any] = []
    for name, cls in registry.items():
        target = get_schema_target(cls) if get_schema_target is not None else cls
        schema_types.extend(_target_schema_types(name, cls, target, on_unresolved_hints))

    return schema_types


def _target_schema_types(
    name: str,
    cls: type[Any],
    target: Callable[..., object],
    on_unresolved_hints: Callable[[UnresolvedHints], None] | None,
) -> list[Any]:
    """The schema types of the spec forms that can load `target`, the schema target of `cls`, under `name`."""
    # `__init__` takes the instance first, whatever the parameter's name.
    receiver = next(iter(inspect.signature(target).parameters), None) if target is cls.__init__ else None
    hints, unresolved = _spec_annotation_hints(target, cls, receiver)
    # `unresolved` is `None` when the hints resolve together. Otherwise the schema may not describe every parameter,
    # which shapes the spec forms below.
    per_parameter = unresolved is not None
    spec_type_hints = _spec_param_type_hints(target, hints, _skipped_params(receiver, per_parameter))
    if unresolved and on_unresolved_hints is not None:
        # Without a spec form, no parameter accepts any value.
        required = frozenset[str](unresolved.keys() & spec_type_hints[1].keys() if spec_type_hints else ())
        on_unresolved_hints(UnresolvedHints(name, unresolved, required))
    if spec_type_hints is None:
        return []
    type_hints, required_type_hints = spec_type_hints
    keyword_only_params = _keyword_only_spec_params(target, type_hints)
    schema_types: list[Any] = []

    # Shortest form: just the name. An `__init__` stands in for the default `from_spec`, which takes any arguments, so
    # it keeps the name-only entry when the schema may not describe every parameter.
    if len(type_hints) == 0 or not required_type_hints or (per_parameter and target is cls.__init__):
        schema_types.append(Literal[name])

    # Short form: the single argument must accept a positional value.
    short_type_hints = type_hints if len(type_hints) == 1 else required_type_hints
    object_rejecting_type = None
    if len(short_type_hints) == 1 and _short_form_binds(
        target, next(iter(short_type_hints)), keyword_only_params, receiver, per_parameter
    ):
        [type_hint_type] = map(_without_not_required, short_type_hints.values())
        object_rejecting_type = _object_rejecting_type(target, name, type_hint_type)
        schema_types.append(_make_typed_dict('short_spec', name, {name: object_rejecting_type or type_hint_type}))

    if _needs_keyword_form(type_hints, keyword_only_params, object_rejecting_type, per_parameter):
        params_td = _make_typed_dict('spec_params', name, type_hints)
        schema_types.append(_make_typed_dict('spec', name, {name: params_td}))

    return schema_types


def _skipped_params(receiver: str | None, per_parameter: bool) -> tuple[str, ...]:
    """The names of the positional parameters of a schema target that aren't spec parameters.

    They're `self` and `cls`, the first parameters of unbound instance and class methods. When the schema may not
    describe every parameter, they're the `receiver` of an `__init__` and `cls`, and none for a class, whose signature
    leaves out its receiver.
    """
    if not per_parameter:
        return ('self', 'cls')
    # An `__init__` stands in for the default `from_spec(cls, *args, **kwargs)`, which a keyword `cls` collides with.
    return () if receiver is None else (receiver, 'cls')


def _short_form_binds(
    target: Callable[..., object], name: str, keyword_only_params: set[str], receiver: str | None, per_parameter: bool
) -> bool:
    """Whether a short form's value loads into the parameter `name`, which the loader passes it to positionally.

    It never does for a keyword-only parameter. When the schema may not describe every parameter, it does only for the
    first positional parameter after the receiver.
    """
    if name in keyword_only_params:
        return False
    if not per_parameter:
        return True
    params = inspect.signature(target).parameters.values()
    positional = (
        p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != receiver
    )
    return next(positional, None) == name


def _needs_keyword_form(
    type_hints: dict[str, Any], keyword_only_params: set[str], object_rejecting_type: object, per_parameter: bool
) -> bool:
    """Whether the spec forms include the keyword form.

    It's needed for keyword-only or multiple parameters, or a sole parameter accepting an object. When the schema may
    not describe every parameter, it's published for any parameter, so a keyword can set each one.
    """
    if per_parameter:
        return bool(type_hints)
    return len(type_hints) > 1 or bool(keyword_only_params) or object_rejecting_type is not None


def _spec_param_type_hints(
    target: Callable[..., object], hints: dict[str, Any], skipped: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The type hints of `target`'s spec parameters, with optional ones as `NotRequired`, from its resolved `hints`.

    The second dict holds the type hints of its required parameters only. Returns `None` when a required parameter's
    type has no JSON form, since no spec entry can then load `target`.
    """
    parameters = inspect.signature(target).parameters
    hints.pop('return', None)

    # Filter out non-serializable types (TypeVars, Callables) from unions
    type_hints = {k: fv for k, v in hints.items() if (fv := filter_serializable_type(v)) is not None}
    unrepresentable = hints.keys() - type_hints.keys()

    required_type_hints: dict[str, Any] = {}

    for p in parameters.values():
        # Skip the `skipped` positional parameters and *args/**kwargs
        if p.name in skipped and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            type_hints.pop(p.name, None)
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            type_hints.pop(p.name, None)
            continue
        if p.default is not p.empty:
            # Skip an optional param that is unannotated or whose type was entirely filtered out
            if p.name in type_hints:
                type_hints[p.name] = NotRequired[type_hints[p.name]]
        elif p.name in unrepresentable:
            return None
        else:
            # An unannotated required param takes any value
            required_type_hints[p.name] = type_hints.setdefault(p.name, Any)

    return type_hints, required_type_hints


def _spec_annotation_hints(
    target: Callable[..., object], cls: type[Any], receiver: str | None
) -> tuple[dict[str, Any], dict[str, tuple[str | None, str]] | None]:
    """The resolved type hints of `target`'s annotations that can be spec parameters, and the errors of the others.

    A class target's annotations also name attributes its `__init__` doesn't take, like a `ClassVar` or an
    `init=False` dataclass field. A target that takes `*args` or `**kwargs` may take any of them except a `ClassVar`.
    When `target` is `cls` or `cls.__init__` and `@dataclass` generated that `__init__`, a hint that doesn't resolve,
    like a `TYPE_CHECKING` import, leaves only its own parameter unannotated. The errors are `None` when the hints
    resolve together.
    """
    parameters = inspect.signature(target).parameters
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters.values()):
        hints = get_function_type_hints(target)
        return {name: hint for name, hint in hints.items() if not is_classvar_annotation(hint)}, None
    try:
        return get_function_type_hints(target, include_keys=set(parameters)), None
    except (NameError, TypeError, AttributeError):
        # Any other target may take parameters its signature doesn't show, so a schema of the others could mislead.
        if not ((target is cls or target is cls.__init__) and has_generated_dataclass_init(cls)):
            raise
    return _resolve_hints_one_at_a_time(target, cls, [name for name in parameters if name != receiver])


def _resolve_hints_one_at_a_time(
    target: Callable[..., object], cls: type[Any], names: list[str]
) -> tuple[dict[str, Any], dict[str, tuple[str | None, str]]]:
    """The resolved type hints of `target`'s `names`, resolved one at a time, and the module and error of the others."""
    hints: dict[str, Any] = {}
    errors: dict[str, tuple[str | None, str]] = {}
    for name in names:
        module = _declaring_module(target, cls, name)
        module_name = target.__module__ if module is None else module.__name__
        try:
            hint = get_function_type_hints(
                target, include_keys={name}, globalns=None if module is None else vars(module)
            )
        except (NameError, TypeError, AttributeError) as e:
            errors[name] = (module_name, f'{type(e).__name__}: {e}')
            continue
        # A value like `5` or `...` isn't a type: pydantic would accept any value for it, with a warning.
        value = hint.get(name, None)
        if value is not None and not isinstance(value, type | str) and type(value).__module__ == 'builtins':
            errors[name] = (module_name, f'{value!r} is not a type')
        else:
            hints |= hint
    return hints, errors


def _declaring_module(target: Callable[..., object], cls: type[Any], name: str) -> types.ModuleType | None:
    """The module of the `@dataclass` declaring the field `name`, if `target` is `cls.__init__` and it's loaded.

    `typing.get_type_hints` resolves each of a class's annotations in the module of the class that declares it, while
    the `__init__` that `@dataclass` generates resolves them all in the module of `cls`.
    """
    if target is not cls.__init__:
        return None
    declaring = next(
        (base for base in cls.__mro__ if '__dataclass_fields__' in base.__dict__ and name in own_annotations(base)),
        None,
    )
    return None if declaring is None else sys.modules.get(declaring.__module__)


def _without_not_required(type_hint: object) -> object:
    """`type_hint` without a `NotRequired` wrapper, so a short form's `Name` key stays required.

    The name-only form covers a parameter with a default left out.
    """
    if typing.get_origin(type_hint) is NotRequired:
        [type_hint] = typing.get_args(type_hint)
    return type_hint


def _accepts_var_keyword(target: Callable[..., object]) -> bool:
    return any(p.kind == p.VAR_KEYWORD for p in inspect.signature(target).parameters.values())


def _keyword_only_spec_params(target: Callable[..., object], type_hints: Mapping[str, Any]) -> set[str]:
    """The names of `target`'s keyword-only spec parameters.

    The loader reads a string-keyed object in the short form as keyword arguments, which a target accepting `**kwargs`
    takes. So such a target keeps its short form for a keyword-only parameter whose type accepts an object, and that
    parameter doesn't count.
    """
    params = inspect.signature(target).parameters.values()
    keyword_only_params = {p.name for p in params if p.kind == p.KEYWORD_ONLY and p.name in type_hints}
    if _accepts_var_keyword(target):
        return {name for name in keyword_only_params if not _type_accepts_object(name, type_hints[name])}
    return keyword_only_params


def _object_rejecting_type(target: Callable[..., object], name: str, type_hint: object) -> object | None:
    """The short form's value type `type_hint` with string-keyed objects rejected, if its schema accepts an object.

    The loader reads a string-keyed dict in the short form as keyword arguments, so such a parameter takes those in the
    keyword form only. A YAML mapping with a non-string key stays a positional value. A target accepting `**kwargs`
    keeps its schema. So does a parameter whose type has no JSON schema, since the schema's union drops that short form,
    or no core schema, so the full schema raises that error with its field path.
    """
    if _accepts_var_keyword(target) or not _type_accepts_object(name, type_hint):
        return None
    reject_objects = GetPydanticSchema(
        get_pydantic_json_schema=lambda core_schema, handler: {
            'allOf': [
                handler(core_schema),
                {'not': {'type': 'object', 'propertyNames': {'type': 'string'}}},
            ]
        }
    )
    return Annotated[type_hint, reject_objects]


def _type_accepts_object(name: str, type_hint: object) -> bool:
    """Whether the JSON schema of `type_hint` can accept a JSON object. A type with no JSON or core schema can't."""
    with suppress(PydanticOmit, PydanticInvalidForJsonSchema, SchemaError):
        json_schema = TypeAdapter(_make_typed_dict('short_spec', name, {name: type_hint})).json_schema()
        return _json_schema_accepts_object(json_schema['properties'][name], json_schema.get('$defs', {}))
    return False


def _json_schema_accepts_object(
    schema: Mapping[str, Any], defs: Mapping[str, Any], followed_refs: frozenset[str] = frozenset()
) -> bool:
    """Whether `schema`, a JSON schema Pydantic generated with `defs` as its `$defs`, can accept a JSON object.

    A schema without a `type`, such as the one for `Any`, counts as accepting one. A wrong yes only adds the keyword
    form and rejects objects the type already rejects. A `$ref` outside `defs`, such as an external one from a custom
    JSON schema, or one already followed in a cycle, counts as not accepting one, which leaves the short form as is.
    """
    if (ref := schema.get('$ref')) is not None:
        key = ref.removeprefix('#/$defs/')
        if key not in defs or key in followed_refs:
            return False
        return _json_schema_accepts_object(defs[key], defs, followed_refs | {key})
    if (members := schema.get('anyOf', schema.get('oneOf'))) is not None:
        return any(_json_schema_accepts_object(member, defs, followed_refs) for member in members)
    return schema.get('type', 'object') == 'object'


def _make_typed_dict(cls_name_prefix: str, name: str, fields: dict[str, Any]) -> Any:
    td = TypedDict(f'{cls_name_prefix}_{name}', fields)  # pyright: ignore[reportArgumentType]
    return with_config(ConfigDict(extra='forbid', arbitrary_types_allowed=True))(td)
