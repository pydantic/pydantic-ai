"""JSON Schema lint gate for `DynamicOutput`.

Checks draft schemas before `datamodel-code-generator` sees them: meta-schema validity
via `jsonschema`, blocking structural and reference-safety rules, and non-blocking warnings
for missing documentation or required-field metadata.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic_ai_harness._typeguards import is_mapping, is_object_list, is_str_keyed_dict

_DATA_KEYWORDS = frozenset({'enum', 'const', 'default', 'examples', 'dependentRequired'})
"""Keywords whose values are data rather than subschemas."""

_SCHEMA_MAP_KEYWORDS = frozenset(
    {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas', 'dependencies'}
)
"""Keywords whose values map arbitrary names to subschemas."""

_INSTALL_HINT = '`jsonschema` is required for `DynamicOutput`. Install `pydantic-ai-harness[dynamic-output]`.'


@dataclass(frozen=True)
class SchemaLintResult:
    """Outcome of linting a draft JSON Schema for `DynamicOutput`."""

    errors: tuple[str, ...] = ()
    """Blocking errors that prevent code generation."""

    warnings: tuple[str, ...] = ()
    """Non-blocking warnings returned to the model alongside generated code."""

    @property
    def ok(self) -> bool:
        """Whether the schema passed all blocking checks."""
        return not self.errors


def _require_jsonschema() -> tuple[Any, type[Exception]]:
    try:
        from jsonschema.exceptions import SchemaError
        from jsonschema.validators import validator_for
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return validator_for, SchemaError


def _subschemas(schema: Mapping[object, object]) -> Iterator[object]:
    """Yield direct child subschemas of `schema`, skipping data-only keywords."""
    for key, value in schema.items():
        if key in _DATA_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYWORDS and is_mapping(value):
            yield from value.values()
        elif is_object_list(value):
            yield from value
        elif is_mapping(value):
            yield value


def _find_external_refs(root: object) -> list[str]:
    """Find any `$ref` or `$dynamicRef` values that do not point inside the same document."""
    external: list[str] = []
    stack: list[object] = [root]
    while stack:
        current = stack.pop()
        if not is_mapping(current):
            continue
        for keyword in ('$ref', '$dynamicRef'):
            ref = current.get(keyword)
            if isinstance(ref, str) and not ref.startswith('#'):
                external.append(f'{keyword}={ref!r}')
        stack.extend(_subschemas(current))
    return external


def _check_warnings(schema: Mapping[str, object]) -> list[str]:
    warnings: list[str] = []
    title = schema.get('title')
    if not isinstance(title, str) or not title.strip():
        warnings.append('Root schema is missing a `title`.')
    description = schema.get('description')
    if not isinstance(description, str) or not description.strip():
        warnings.append('Root schema is missing a `description`.')
    properties = schema.get('properties')
    required = schema.get('required')
    if is_mapping(properties) and properties and (not is_object_list(required) or not required):
        warnings.append('Root schema declares `properties` without any `required` fields.')
    return warnings


def lint_json_schema(schema: Mapping[str, object]) -> SchemaLintResult:
    """Validate `schema` against JSON Schema rules and `DynamicOutput` structural requirements.

    Blocking errors:
    - Non-JSON-serializable values (including `NaN`/`Infinity`) or cyclic structures.
    - Invalid JSON Schema per `jsonschema`'s meta-schema validator.
    - Root `type` is not `'object'`.
    - Any external `$ref` or `$dynamicRef` (anything not starting with `'#'`).

    Non-blocking warnings:
    - Missing or blank root `title`.
    - Missing or blank root `description`.
    - Missing or empty root `required` when root `properties` is non-empty.
    """
    validator_for, schema_error_cls = _require_jsonschema()

    if not is_mapping(schema):
        return SchemaLintResult(errors=('Schema must be a JSON object.',))
    if not all(isinstance(key, str) for key in schema):
        return SchemaLintResult(errors=('Schema must be a JSON object with string keys.',))

    try:
        plain: object = json.loads(json.dumps(dict(schema), allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        return SchemaLintResult(errors=(f'Schema is not valid JSON: {exc}',))

    assert is_str_keyed_dict(plain)

    errors: list[str] = []

    validator_cls: Any = validator_for(plain)
    try:
        validator_cls.check_schema(plain)
    except schema_error_cls as exc:
        message = getattr(exc, 'message', str(exc))
        errors.append(f'Invalid JSON Schema: {message}')

    if plain.get('type') != 'object':
        errors.append("Root schema must have `'type': 'object'`.")

    external_refs = _find_external_refs(plain)
    if external_refs:
        joined = ', '.join(external_refs)
        errors.append(f'External references are not allowed (only local `#...` pointers are supported): {joined}.')

    warnings = _check_warnings(plain)
    return SchemaLintResult(errors=tuple(errors), warnings=tuple(warnings))
