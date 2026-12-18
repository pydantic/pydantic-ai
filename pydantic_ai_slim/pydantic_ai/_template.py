"""Internal template helpers."""

from __future__ import annotations

import inspect
from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import ConfigDict, TypeAdapter

from pydantic_ai._utils import get_function_type_hints
from pydantic_ai.template import TemplateStr

_SCALAR_TYPES = (bool, int, float)


def _is_scalar_hint(hint: Any) -> bool:
    """Return True if hint is a scalar type (bool, int, float) or an optional/union of scalars."""
    if hint in _SCALAR_TYPES:
        return True
    origin = get_origin(hint)
    if origin in (Union, UnionType):
        args = [a for a in get_args(hint) if a is not type(None)]
        return bool(args) and all(_is_scalar_hint(a) for a in args)
    return False


def validate_from_spec_args(
    cls: type[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    validation_context: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Validate from_spec arguments, resolving TemplateStr and strict scalar types.

    Parameters whose hints include `TemplateStr` are validated through Pydantic's
    `TypeAdapter`, compiling template strings (containing `{{`) into `TemplateStr`
    instances using the deps_type/deps_schema from `validation_context`.
    Pure scalar parameters (`bool`, `int`, `float`, and optional unions thereof)
    are validated in strict mode so quoted YAML strings like `'false'` are
    rejected rather than passed raw or coerced.
    """
    try:
        hints = get_function_type_hints(cls.from_spec)
    except Exception:
        return args, kwargs

    hints.pop('return', None)
    if not any(_hint_contains_template_str(h) or _is_scalar_hint(h) for h in hints.values()):
        return args, kwargs

    sig = inspect.signature(cls.from_spec)
    params = [p for p in sig.parameters.values() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]

    new_args = list(args)
    new_kwargs = dict(kwargs)

    for i, param in enumerate(params):
        hint = hints.get(param.name)
        if hint is None:
            continue

        if i < len(args):
            value = args[i]
            is_positional = True
        elif param.name in kwargs:
            value = kwargs[param.name]
            is_positional = False
        else:
            continue

        if _hint_contains_template_str(hint):
            ta = TypeAdapter(hint)
        elif _is_scalar_hint(hint):
            ta = TypeAdapter(hint, config=ConfigDict(strict=True))
        else:
            continue

        validated = ta.validate_python(value, context=validation_context)
        if is_positional:
            new_args[i] = validated
        else:
            new_kwargs[param.name] = validated

    return tuple(new_args), new_kwargs


def _hint_contains_template_str(hint: Any) -> bool:
    """Check if a type hint includes TemplateStr."""
    if hint is TemplateStr or get_origin(hint) is TemplateStr:
        return True
    args = get_args(hint)
    if args:
        return any(_hint_contains_template_str(a) for a in args)
    return False
