"""Internal template helpers."""

from __future__ import annotations

import inspect
import types
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import ConfigDict, PydanticUserError, StrictBool, TypeAdapter, ValidationError

from pydantic_ai._spec import _spec_annotation_hints  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.template import TemplateStr

_VALIDATED_LEAVES: tuple[type, ...] = (bool, int, float, str, type(None))
"""The types whose validated value is passed on, alone or in containers. Any other value passes through as given."""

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
    Each argument is validated with Pydantic against the hint the published schema uses, from the `from_spec` the
    class defines or else its `__init__`. Validation is lax except for `bool`, which is strict, so `'false'` and `1`
    are refused while `3.0` still loads as the `int` `3`. Strings are compiled into `TemplateStr` where the hint allows
    one, using the deps_type/deps_schema from `validation_context`.

    Only a value whose hint is made of scalars, `TemplateStr`, `Literal`s and containers of those is replaced by its
    validated form. Any other value, such as one for a `BaseModel` or dataclass parameter, is checked and then passed
    on as given, since a `from_spec` may expect the plain data. A parameter without a usable hint is passed on as given.

    Raises:
        ValueError: An argument doesn't match its parameter's hint.
    """
    from pydantic_ai.agent.spec import (
        _capability_schema_target,  # pyright: ignore[reportPrivateUsage]
    )

    target = _capability_schema_target(cls)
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
    try:
        adapter = _adapter(_strict_bools(hint))
    except Exception:
        # A hint Pydantic can't build a validator for, which the published schema can't describe either.
        return value
    try:
        validated = adapter.validate_python(value, context=validation_context)
    except ValidationError as e:
        raise ValueError(f'invalid value for `{name}`: {e}') from e
    except PydanticUserError:
        # Building the validator was deferred, and it can't resolve a type in the hint, such as a generic `Tool[T]`.
        return _validate_by_member(name, hint, value, validation_context)
    return validated if _passes_validated(hint) else value


def _validate_by_member(name: str, hint: Any, value: Any, validation_context: dict[str, Any]) -> Any:
    """`value` checked against each member of a `hint` Pydantic can't build a validator for as a whole.

    A member Pydantic can build a validator for is validated as usual, so a `bool` member stays strict. A member it
    can't is checked with `isinstance` against its class, and a value is passed on as given when that isn't possible.
    """
    members = get_args(hint) if get_origin(hint) in (Union, types.UnionType) else (hint,)
    for member in members:
        try:
            validated = _adapter(_strict_bools(member)).validate_python(value, context=validation_context)
        except ValidationError:
            continue
        except Exception:
            member_class = get_origin(member) or member
            if not isinstance(member_class, type) or isinstance(value, member_class):
                return value
            continue
        return validated if _passes_validated(member) else value
    raise ValueError(f'invalid value for `{name}`: {value!r} matches none of {hint}')


def _adapter(hint: Any) -> TypeAdapter[Any]:
    """A validator for `hint` that allows arbitrary types, unless the type sets its own config, as a model does."""
    try:
        return TypeAdapter[Any](hint, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as e:
        if e.code != 'type-adapter-config-unused':
            raise
        return TypeAdapter[Any](hint)


def _strict_bools(hint: Any) -> Any:
    """`hint` with every `bool` in it made strict, so a spec's `'false'` or `1` is refused rather than coerced.

    Pydantic has no setting that makes a single type strict, so the `Strict` marker goes on each `bool` in the hint.
    """
    if hint is bool:
        return StrictBool
    origin = get_origin(hint)
    if origin is None or origin is Literal:
        return hint
    arguments = get_args(hint)
    if origin is Annotated:
        return Annotated[(_strict_bools(arguments[0]), *hint.__metadata__)]
    strict_arguments = tuple(_strict_bools(argument) for argument in arguments)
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
