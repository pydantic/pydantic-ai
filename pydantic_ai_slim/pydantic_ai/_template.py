"""Internal template helpers."""

from __future__ import annotations

import dataclasses
import inspect
import types
from collections.abc import Collection, Mapping, Sequence, Set as AbstractSet
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PydanticUserError,
    Strict,
    StrictBool,
    StrictFloat,
    TypeAdapter,
    ValidationError,
)
from typing_extensions import is_typeddict

from pydantic_ai._request_settings import restore_tool_choice
from pydantic_ai._spec import _spec_annotation_hints  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._utils import is_str_dict
from pydantic_ai.settings import ModelSettings
from pydantic_ai.template import TemplateStr

_VALIDATED_LEAVES: tuple[type, ...] = (bool, int, float, str, type(None))
"""The types whose validated value is passed on, alone or in containers. Any other value passes through as given."""


def _integral_float_to_int(value: Any) -> Any:
    return int(value) if isinstance(value, float) and value.is_integer() else value


_SpecInt = Annotated[int, BeforeValidator(_integral_float_to_int), Strict()]
"""A strict `int` that still takes an integral `float`, as JSON Schema's `integer` does."""

_CONTAINER_ORIGINS: tuple[Any, ...] = (
    Union,
    types.UnionType,
    Annotated,
    list,
    tuple,
    set,
    frozenset,
    dict,
    Sequence,
    AbstractSet,
    Mapping,
)


def validate_from_spec_args(
    cls: type[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    validation_context: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Validate a capability's spec arguments against the parameters its published schema describes.

    A spec's arguments arrive typed `Any`, so until a capability's `from_spec` or `__init__` checked them itself, a
    value of the wrong type got through: a quoted `'false'` reached a `bool` parameter as a truthy string (#17839).
    Each argument is validated with Pydantic against the hint of the parameter it's passed to: the class's `from_spec`,
    its own or inherited, or else, for the default `from_spec`, its `__init__`, as the published schema does. `bool`,
    `int` and `float` are strict, as the schema is, so `'false'` or `1` for a `bool` and `'3'` or `True` for an `int`
    are refused, while `3.0` still loads as the `int` `3`. Strings are compiled into `TemplateStr` where the hint allows
    one, using the deps_type/deps_schema from `validation_context`, also inside a container.

    Only a value whose hint is made of scalars, `TemplateStr`, `Literal`s and containers of those is replaced by its
    validated form. Any other value, such as one for a `BaseModel` or dataclass parameter, is passed on as given, since
    a `from_spec` may expect the plain data. A parameter without a usable hint is passed on as given.

    A mismatch is refused here only for a hint of scalars and classes, such as `bool`, `int | None` or
    `bool | Literal['auto']`. For a hint of only `Literal` choices, or one with a container or structured type in it,
    the value is passed on as given, for the capability to check with its own error message.

    Raises:
        ValueError: An argument doesn't match its parameter's hint of scalars and classes.
    """
    from pydantic_ai.agent.spec import (
        _capability_schema_target,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.capabilities.abstract import AbstractCapability

    # A `from_spec` a superclass overrides is the one the loader calls, so its parameters are the ones checked.
    overridden = getattr(cls.from_spec, '__func__', None) is not AbstractCapability.from_spec.__func__
    target = cls.from_spec if overridden else _capability_schema_target(cls)
    parameters = list(inspect.signature(target).parameters.values())
    # `__init__` takes the instance first, whatever the parameter's name.
    receiver = parameters.pop(0).name if target is cls.__init__ else None
    try:
        hints, _ = _spec_annotation_hints(target, cls, receiver)
    except Exception:
        # The published schema then lists the capability by name only, and its arguments are passed on as given.
        return args, kwargs
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    # A keyword that names no such parameter goes to a `**kwargs`, which has no per-value hint either.
    keyword = {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}

    # Arguments past the named positional parameters go to a `*args`, which has no per-value hint.
    validated_args = [
        _validate_argument(param.name, hints.get(param.name), value, validation_context)
        for param, value in zip(positional, args)
    ]
    validated_kwargs = {
        name: _validate_argument(name, hints.get(name) if name in keyword else None, value, validation_context)
        for name, value in kwargs.items()
    }
    return (*validated_args, *args[len(validated_args) :]), validated_kwargs


def _validate_argument(name: str, hint: Any, value: Any, validation_context: dict[str, Any]) -> Any:
    """`value` checked against the parameter `name`'s `hint`, and validated where `_passes_validated` allows."""
    if hint is None:
        return value
    # Beside another type, such as a plain `dict`, a mapping may be meant for that one.
    if is_str_dict(value) and all(member is type(None) or _is_model_settings(member) for member in _members(hint)):
        value = restore_tool_choice(value)
    try:
        adapter = _adapter(_strict_scalars(hint))
    except Exception:
        # A hint Pydantic can't build a validator for, which the published schema can't describe either.
        return value
    try:
        validated = adapter.validate_python(value, context=validation_context)
    except ValidationError as e:
        mismatch = str(e)
    except PydanticUserError:
        # Building the validator was deferred, and it can't resolve a type in the hint, such as a generic `Tool[T]`,
        # which the published schema can't describe either.
        return value
    else:
        # A compiled template is kept even beside a type whose value is passed on as given, such as a `Callable`.
        return validated if _passes_validated(hint) or _contains_template(validated) else value
    if not _raises_on_mismatch(hint, value):
        # The capability converts such data itself, and its `from_spec` explains a bad value in its own terms.
        return value
    raise ValueError(f'invalid value for `{name}`: {mismatch}')


def _is_model_settings(hint: object) -> bool:
    """Whether `hint` is `ModelSettings` or a `TypedDict` that extends it, which `issubclass` can't tell."""
    return hint is ModelSettings or any(_is_model_settings(base) for base in getattr(hint, '__orig_bases__', ()))


def _contains_template(value: Any) -> bool:
    """Whether `value` is a compiled template, or a list, tuple, set or mapping with one in it at any depth."""
    if isinstance(value, TemplateStr):
        return True
    if isinstance(value, Mapping):
        return any(_contains_template(item) for item in cast(Mapping[Any, Any], value).values())
    if isinstance(value, list | tuple | set | frozenset):
        return any(_contains_template(item) for item in cast(Collection[Any], value))
    return False


def _raises_on_mismatch(hint: Any, value: Any) -> bool:
    """Whether a `value` that doesn't match `hint` is refused here, rather than left to the capability's `from_spec`.

    A capability typically converts and checks data itself, with its own error message: a list or mapping for a
    container or structured type in the hint, such as a `tuple[int, int]`, a model or a dataclass, and a choice among
    `Literal`s. Such a mismatch is left to it. A scalar for a hint with a scalar or class in it is checked here,
    which is what keeps a quoted `'false'` out of a `bool`, also beside `Literal` choices or a native tool's dataclass.
    """
    members = _members(hint)
    if isinstance(value, Mapping | list | tuple | set | frozenset):
        return not any(_is_structured(member) for member in members)
    return any(
        not _is_structured(member) and get_origin(member) is not Literal and member is not type(None)
        for member in members
    )


def _members(hint: Any) -> list[Any]:
    """The members of a union `hint`, with `Annotated` metadata removed, or `hint` itself."""
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        return [member for argument in get_args(hint) for member in _members(argument)]
    if origin is Annotated:
        return _members(get_args(hint)[0])
    return [hint]


def _is_structured(hint: Any) -> bool:
    """Whether `hint` is a container, or a type whose value a spec gives as data: a model, dataclass or `TypedDict`."""
    target: Any = get_origin(hint) or hint
    if target in _CONTAINER_ORIGINS:
        return True
    if not isinstance(target, type):
        return False
    cls: type[Any] = target
    return issubclass(cls, BaseModel) or dataclasses.is_dataclass(cls) or is_typeddict(cls)


def _adapter(hint: Any) -> TypeAdapter[Any]:
    """A validator for `hint` that allows arbitrary types, unless the type sets its own config, as a model does."""
    try:
        return TypeAdapter[Any](hint, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as e:
        if e.code != 'type-adapter-config-unused':
            raise
        return TypeAdapter[Any](hint)


def _strict_scalars(hint: Any) -> Any:
    """`hint` with every `bool`, `int` and `float` in it made strict, so a spec's `'false'`, `1` or `'3'` is refused.

    The published schema refuses those too. An integral `float` such as `3.0` still loads as the `int` `3`, and an
    `int` as a `float`, as JSON Schema allows. Pydantic has no setting that makes a single type strict, so each of
    these types in the hint is replaced with a strict variant.
    """
    if hint is bool:
        return StrictBool
    if hint is int:
        return _SpecInt
    if hint is float:
        return StrictFloat
    origin = get_origin(hint)
    if origin is None or origin is Literal:
        return hint
    arguments = get_args(hint)
    if origin is Annotated:
        return Annotated[(_strict_scalars(arguments[0]), *hint.__metadata__)]
    strict_arguments = tuple(_strict_scalars(argument) for argument in arguments)
    if strict_arguments == arguments:
        return hint
    if origin in (Union, types.UnionType):
        return Union[strict_arguments]  # noqa: UP007
    if isinstance(hint, types.GenericAlias):
        return types.GenericAlias(origin, strict_arguments)
    return hint.copy_with(strict_arguments)


def _passes_validated(hint: Any) -> bool:
    """Whether a value for `hint` is passed on in its validated form: scalars, `TemplateStr` and containers of them.

    Any other type, such as a `BaseModel`, a dataclass or an enum, keeps the value as given.
    """
    if hint in _VALIDATED_LEAVES or hint is Any:
        return True
    origin = get_origin(hint)
    if origin is Literal or hint is TemplateStr or origin is TemplateStr:
        return True
    if origin in _CONTAINER_ORIGINS:
        arguments = get_args(hint)
        if origin is Annotated:
            arguments = arguments[:1]
        return all(argument is ... or _passes_validated(argument) for argument in arguments)
    return False
