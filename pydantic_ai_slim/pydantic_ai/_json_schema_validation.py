"""Validating a value against a JSON schema with the `jsonschema` package, for `StructuredDict(validate=True)` and `validate_args=True`.

Patterns are matched with pydantic-core's linear-time regex engine rather than Python's backtracking `re`, so crafted
model output can't stall the event loop.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic.json_schema import JsonSchemaValue
from pydantic_core import (
    InitErrorDetails,
    PydanticCustomError,
    SchemaError,
    SchemaValidator,
    ValidationError,
    core_schema,
)

from . import exceptions

if TYPE_CHECKING:
    from .tools import ToolDefinition
    from .toolsets.abstract import SchemaValidatorProt

__all__ = (
    'VALIDATING_PARTIAL_OUTPUT',
    'cached_json_schema_args_validator',
    'json_schema_args_validator',
    'json_schema_validator',
    'require_jsonschema',
)

_STRUCTURED_DICT = '`StructuredDict(validate=True)`'
_OUTPUT_MISMATCH = 'Output does not match the JSON schema'


def require_jsonschema(what: str = _STRUCTURED_DICT) -> None:
    """Raise a `UserError` with the install hint if the `jsonschema` package that `what` needs isn't installed."""
    try:
        import jsonschema.validators  # noqa: F401  # pyright: ignore[reportUnusedImport]
        import referencing  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError as e:
        raise exceptions.UserError(
            f'{what} requires the `jsonschema` package. '
            'Install it with `pip install "pydantic-ai-slim[jsonschema]"` (or `"pydantic-ai[jsonschema]"`).'
        ) from e


def json_schema_validator(
    json_schema: JsonSchemaValue, *, what: str = _STRUCTURED_DICT, mismatch: str = _OUTPUT_MISMATCH
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a function that checks a value against `json_schema` and raises a validation error listing what's wrong.

    Args:
        json_schema: The schema to check against.
        what: The feature to name in error messages, in backticks.
        mismatch: The start of the validation error's message, followed by what's wrong.
    """
    require_jsonschema(what)
    from jsonschema.exceptions import SchemaError as SchemaValidationError
    from jsonschema.validators import (
        extend,  # pyright: ignore[reportUnknownVariableType]  # `extend` has no annotations
        validator_for,
    )
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    base_validator: Any = validator_for(json_schema)
    try:
        base_validator.check_schema(json_schema)
    except SchemaValidationError as e:
        raise exceptions.UserError(f'{what} got an invalid JSON schema: {e.message}') from e
    _refuse_unsafe_schema(json_schema, what)
    matchers = _compile_schema_patterns(json_schema, what)
    # `pattern` checks use pydantic-core's linear-time regex engine rather than Python's backtracking `re`, so
    # crafted model output can't stall the event loop on a pattern like `^(a+)+$`.
    validator_class: Any = cast(Any, extend)(
        base_validator,
        {
            'pattern': _pattern_keyword(matchers),
            'patternProperties': _pattern_properties_keyword(matchers),
            'additionalProperties': _additional_properties_keyword(matchers),
            'uniqueItems': _unique_items_keyword,
        },
    )
    # An empty registry resolves references inside the schema and never fetches a remote one.
    # A `$schema` would make `jsonschema` switch back to its stock validator, which checks patterns with Python's `re`,
    # when a `$ref` resolves to the schema's root, so it's left out: `validator_class` already is that dialect.
    validator: Any = validator_class(
        {key: value for key, value in json_schema.items() if key != '$schema'}, registry=Registry[Any]()
    )

    def validate(value: dict[str, Any]) -> dict[str, Any]:
        if VALIDATING_PARTIAL_OUTPUT.get():
            # A partial object rarely meets `required` and the like yet, so only the complete output is checked.
            return value
        # JSON has no NaN or infinity, and they pass `minimum`/`maximum` checks, so they're refused first. Some
        # keywords, like `multipleOf`, would raise on NaN instead of reporting an error.
        problems = [f'at `{path}`: {number!r} is not a finite number' for path, number in _non_finite_numbers(value)]
        if not problems:
            problems = _schema_problems(validator, value, Unresolvable, what)
        if problems:
            raise PydanticCustomError(
                'json_schema_mismatch',
                '{mismatch}: {problems}',
                {'mismatch': mismatch, 'problems': '; '.join(problems)},
            )
        return value

    return validate


def json_schema_args_validator(
    base: SchemaValidator | SchemaValidatorProt,
    json_schema: JsonSchemaValue,
    *,
    tool_name: str,
    what: str,
    on_unusable_schema: Literal['raise', 'warn'] = 'raise',
) -> SchemaValidator | SchemaValidatorProt:
    """Wrap a tool's `args_validator` so the parsed arguments are also checked against `json_schema`.

    `base` runs first, so parsing and object-ness behave as they do without this check. A mismatch raises a
    `ValidationError`, which the tool manager turns into a validation retry before the tool is called.

    Args:
        base: The validator the tool uses without schema validation.
        json_schema: The tool's parameters schema.
        tool_name: The name of the tool, for the validation error and warnings.
        what: The feature to name in error messages, in backticks.
        on_unusable_schema: What to do with a schema that can't be checked, such as an invalid one or one with a
            remote `$ref`: `'raise'` a `UserError`, or `'warn'` once and keep using `base` alone (for a
            reference only found unresolvable while checking a call, just that call goes unchecked).
    """
    require_jsonschema(what)
    try:
        check = json_schema_validator(json_schema, what=what, mismatch='Arguments do not match the tool JSON schema')
    except exceptions.UserError as e:
        if on_unusable_schema == 'raise':
            raise
        _warn_unchecked(tool_name, e)
        return base
    return _JsonSchemaArgsValidator(base, check, tool_name, warn_on_unresolvable=on_unusable_schema == 'warn')


def cached_json_schema_args_validator(
    cache: dict[str, tuple[str, SchemaValidator | SchemaValidatorProt]],
    base: SchemaValidator | SchemaValidatorProt,
    tool_def: ToolDefinition,
    *,
    what: str,
    on_unusable_schema: Literal['raise', 'warn'] = 'raise',
) -> SchemaValidator | SchemaValidatorProt:
    """`json_schema_args_validator` for `tool_def`, built once per tool and schema and kept in `cache`.

    A toolset lists its tools for every model request, so the validator, and the warning for a schema that can't be
    checked, come once per schema rather than at every step. `cache` keeps one entry per tool name, replaced when the
    tool's schema changes, so a server that keeps changing a schema doesn't grow it.
    """
    schema_key = json.dumps(tool_def.parameters_json_schema, sort_keys=True)
    if (cached := cache.get(tool_def.name)) is not None and cached[0] == schema_key:
        return cached[1]
    validator = json_schema_args_validator(
        base,
        tool_def.parameters_json_schema,
        tool_name=tool_def.name,
        what=what,
        on_unusable_schema=on_unusable_schema,
    )
    cache[tool_def.name] = (schema_key, validator)
    return validator


def _warn_unchecked(tool_name: str, error: Exception) -> None:
    warnings.warn(
        f'Tool {tool_name!r} arguments are not checked against its JSON schema: {error}', UserWarning, stacklevel=2
    )


class _JsonSchemaArgsValidator:
    """A `SchemaValidatorProt` that checks what `base` parsed against a JSON schema."""

    def __init__(
        self,
        base: SchemaValidator | SchemaValidatorProt,
        check: Callable[[dict[str, Any]], dict[str, Any]],
        tool_name: str,
        *,
        warn_on_unresolvable: bool,
    ) -> None:
        self._base = base
        self._check = check
        self._tool_name = tool_name
        self._warn_on_unresolvable = warn_on_unresolvable
        self._warned = False

    def validate_json(
        self,
        input: str | bytes | bytearray,
        *,
        allow_partial: bool | Literal['off', 'on', 'trailing-strings'] = False,
        **kwargs: Any,
    ) -> Any:
        return self._checked(self._base.validate_json(input, allow_partial=allow_partial, **kwargs), allow_partial)

    def validate_python(
        self, input: Any, *, allow_partial: bool | Literal['off', 'on', 'trailing-strings'] = False, **kwargs: Any
    ) -> Any:
        return self._checked(self._base.validate_python(input, allow_partial=allow_partial, **kwargs), allow_partial)

    def _checked(self, args: Any, allow_partial: bool | Literal['off', 'on', 'trailing-strings']) -> Any:
        # Partial arguments rarely meet `required` and the like yet, so only complete ones are checked.
        if allow_partial not in (False, 'off'):
            return args
        try:
            if not isinstance(args, dict):
                # Tool arguments are always an object, even when the schema has no root `type: object` to say so.
                raise PydanticCustomError(
                    'json_schema_mismatch',
                    '{mismatch}: arguments must be a JSON object',
                    {'mismatch': 'Arguments do not match the tool JSON schema'},
                )
            return self._check(cast(dict[str, Any], args))
        except PydanticCustomError as e:
            # The arguments aren't echoed back: a hook may have added values the model hasn't seen, and the
            # problems already name the failing values.
            error = InitErrorDetails(type=e, loc=(), input=None)
            raise ValidationError.from_exception_data(self._tool_name, [error]) from None
        except exceptions.UserError as e:
            # A reference the schema can't resolve only shows once a call is checked.
            if not self._warn_on_unresolvable:
                raise
            # Only this call goes unchecked: other calls are still checked, so arguments can't switch the check off.
            if not self._warned:
                self._warned = True
                _warn_unchecked(self._tool_name, e)
            return cast(dict[str, Any], args)


def _schema_problems(validator: Any, value: dict[str, Any], unresolvable: type[Exception], what: str) -> list[str]:
    """What's wrong with `value` according to `validator`, one line per problem."""
    try:
        return [_error_message(error) for error in sorted(validator.iter_errors(value), key=_error_path)]
    except unresolvable as e:
        raise exceptions.UserError(
            f'{what} can only resolve references inside the schema, not {getattr(e, "ref", e)!r}.'
        ) from e
    except OverflowError:
        # `multipleOf` divides by a float, which overflows for an integer beyond the float range.
        return ['a number is too large to check against the schema']


def _error_path(error: Any) -> list[str]:
    return [str(part) for part in error.absolute_path]


def _error_message(error: Any) -> str:
    """A `jsonschema` validation error as one line, prefixed with where it is unless it's at the top level.

    For `anyOf`/`oneOf`, it adds the closest branch's error, so the model has something concrete to fix.
    """
    path = '.'.join(_error_path(error))
    message = f'at `{path}`: {error.message}' if path else error.message
    if error.context:
        from jsonschema.exceptions import best_match  # pyright: ignore[reportUnknownVariableType]

        closest: Any = cast(Any, best_match)(error.context)  # `jsonschema` has no type information
        message += f' (closest: {_error_message(closest)})'
    return message


VALIDATING_PARTIAL_OUTPUT: ContextVar[bool] = ContextVar('pydantic_ai.output.validating_partial', default=False)
"""Whether output is being validated as a partial, streamed result, which `StructuredDict(validate=True)` skips."""


_DATA_KEYWORDS = frozenset({'enum', 'const', 'default', 'examples', 'dependentRequired'})
"""Keywords whose values are data rather than subschemas, so a `pattern` key inside them isn't a pattern."""

_SCHEMA_MAP_KEYWORDS = frozenset(
    {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas', 'dependencies'}
)
"""Keywords whose values map names to subschemas, so their keys are names, not keywords."""


_PatternMatchers = dict[str, Callable[[str], bool]]
"""Matchers for every pattern in a schema, compiled with pydantic-core's linear-time regex engine."""


def _refuse_unsafe_schema(json_schema: JsonSchemaValue, what: str) -> None:
    """Raise a `UserError` for schema shapes that `jsonschema` would check with Python's backtracking `re`."""
    if _uses_keyword(json_schema, 'patternProperties') and _uses_keyword(json_schema, 'unevaluatedProperties'):
        # `jsonschema` matches `patternProperties` keys with `re.search` when it works out evaluated properties.
        raise exceptions.UserError(
            f'{what} does not support `unevaluatedProperties` together with '
            '`patternProperties`, because it could not check their property names in linear time.'
        )
    if any(_uses_keyword(subschema, '$schema') for subschema in _subschemas(json_schema)):
        # A nested `$schema` makes `jsonschema` switch to its stock validator, which checks patterns with Python's `re`.
        raise exceptions.UserError(
            f'{what} supports `$schema` only at the top level of the schema, not in a subschema.'
        )


def _compile_schema_patterns(json_schema: JsonSchemaValue, what: str) -> _PatternMatchers:
    """Compile every `pattern` and `patternProperties` key in `json_schema` with pydantic-core's Rust regex engine.

    Raises a `UserError` naming the pattern when the engine can't compile it, such as a lookaround or a backreference.
    """
    return {pattern: _compile_pattern(pattern, what) for pattern in _schema_patterns(json_schema)}


def _compile_pattern(pattern: str, what: str) -> Callable[[str], bool]:
    try:
        validator = SchemaValidator(core_schema.str_schema(pattern=pattern, regex_engine='rust-regex'))
    except SchemaError as e:
        raise exceptions.UserError(
            f'{what} checks `pattern` with a linear-time regex engine, which does not '
            f'support the pattern {pattern!r} (lookarounds and backreferences are not supported): {e}'
        ) from e
    return validator.isinstance_python


def _subschemas(schema: dict[str, Any]) -> Iterator[Any]:
    """The subschemas directly inside `schema`, skipping keywords whose values are data."""
    for key, value in schema.items():
        if key in _DATA_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            yield from cast(dict[str, Any], value).values()
        elif isinstance(value, list):
            yield from cast(list[Any], value)
        elif isinstance(value, dict):
            yield value


def _schema_patterns(schema: Any) -> Iterator[str]:
    """Every `pattern` and `patternProperties` key in a JSON schema."""
    if not isinstance(schema, dict):
        return
    schema = cast(dict[str, Any], schema)
    if isinstance(pattern := schema.get('pattern'), str):
        yield pattern
    if isinstance(pattern_properties := schema.get('patternProperties'), dict):
        yield from cast(dict[str, Any], pattern_properties)
    for subschema in _subschemas(schema):
        yield from _schema_patterns(subschema)


def _uses_keyword(schema: Any, keyword: str) -> bool:
    """Whether `keyword` appears as a keyword anywhere in a JSON schema."""
    if not isinstance(schema, dict):
        return False
    schema = cast(dict[str, Any], schema)
    return keyword in schema or any(_uses_keyword(subschema, keyword) for subschema in _subschemas(schema))


def _pattern_keyword(matchers: _PatternMatchers) -> Callable[..., Iterator[Any]]:
    from jsonschema.exceptions import ValidationError

    def pattern(validator: Any, pattern: str, instance: Any, schema: Any) -> Iterator[Any]:
        if validator.is_type(instance, 'string') and not matchers[pattern](instance):
            yield ValidationError(f'{instance!r} does not match {pattern!r}')

    return pattern


def _pattern_properties_keyword(matchers: _PatternMatchers) -> Callable[..., Iterator[Any]]:
    def pattern_properties(
        validator: Any, pattern_properties: dict[str, Any], instance: Any, schema: Any
    ) -> Iterator[Any]:
        if not validator.is_type(instance, 'object'):
            return
        for pattern, subschema in pattern_properties.items():
            for key, value in instance.items():
                if matchers[pattern](key):
                    yield from validator.descend(value, subschema, path=key, schema_path=pattern)

    return pattern_properties


def _additional_properties_keyword(matchers: _PatternMatchers) -> Callable[..., Iterator[Any]]:
    """`additionalProperties`, matching `patternProperties` keys with `matchers` instead of `re.search`."""
    from jsonschema.exceptions import ValidationError

    def additional_properties(validator: Any, additional: Any, instance: Any, schema: Any) -> Iterator[Any]:
        if not validator.is_type(instance, 'object'):
            return
        extras = _additional_keys(instance, schema, matchers)
        if validator.is_type(additional, 'object'):
            for extra in extras:
                yield from validator.descend(instance[extra], additional, path=extra)
        elif additional is False and extras:
            names = ', '.join(repr(extra) for extra in sorted(extras, key=str))
            verb = 'was' if len(extras) == 1 else 'were'
            yield ValidationError(f'Additional properties are not allowed ({names} {verb} unexpected)')

    return additional_properties


def _additional_keys(instance: dict[str, Any], schema: dict[str, Any], matchers: _PatternMatchers) -> list[str]:
    """The keys of `instance` that neither `properties` nor a `patternProperties` pattern in `schema` covers."""
    properties = schema.get('properties', {})
    patterns = [matchers[pattern] for pattern in schema.get('patternProperties', {})]
    return [key for key in instance if key not in properties and not any(match(key) for match in patterns)]


def _unique_items_keyword(validator: Any, unique: Any, instance: Any, schema: Any) -> Iterator[Any]:
    """`uniqueItems`, hashing items instead of comparing every pair, which is quadratic for arrays of objects."""
    from jsonschema.exceptions import ValidationError

    if unique and validator.is_type(instance, 'array'):
        seen: set[Any] = set()
        for item in instance:
            key = _equality_key(item)
            if key in seen:
                yield ValidationError(f'{instance!r} has non-unique elements')
                return
            seen.add(key)


def _equality_key(value: Any) -> Any:
    """A hashable key that is equal for exactly the JSON values `jsonschema` treats as equal (`1 == 1.0`, `True != 1`)."""
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, list):
        return ('list', tuple(_equality_key(item) for item in cast(list[Any], value)))
    if isinstance(value, dict):
        return ('dict', frozenset((key, _equality_key(item)) for key, item in cast(dict[str, Any], value).items()))
    return ('value', value)


def _non_finite_numbers(value: Any, path: str = '') -> list[tuple[str, float]]:
    """The NaN and infinite floats anywhere in `value`, with their dotted paths."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [(path, value)]
    if isinstance(value, dict):
        items: Iterable[tuple[Any, Any]] = cast(dict[Any, Any], value).items()
    elif isinstance(value, list):
        items = enumerate(cast(list[Any], value))
    else:
        return []
    return [found for key, item in items for found in _non_finite_numbers(item, f'{path}.{key}' if path else str(key))]
