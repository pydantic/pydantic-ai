"""JSON Schema lint gate for `DynamicOutput`.

Checks draft schemas before `datamodel-code-generator` sees them: meta-schema validity
via `jsonschema`, blocking structural, reference-safety, and extension-keyword rules,
and non-blocking warnings for missing documentation or required-field metadata.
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

_FORBIDDEN_EXTENSION_KEYWORDS = frozenset({'customTypePath', 'customBasePath'})
"""Codegen extension keywords that can influence imports or base classes in generated Python."""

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


def _scan_schema_node(
    node: Mapping[object, object],
    external_refs: list[str],
    forbidden_keys: list[str],
) -> None:
    for ref_keyword in ('$ref', '$dynamicRef'):
        ref = node.get(ref_keyword)
        if isinstance(ref, str) and not ref.startswith('#'):
            external_refs.append(f'{ref_keyword}={ref!r}')
    for key in node:
        if isinstance(key, str) and (key in _FORBIDDEN_EXTENSION_KEYWORDS or key.startswith('x-')):
            forbidden_keys.append(repr(key))


def _find_unsafe_keywords(root: object) -> tuple[list[str], list[str]]:
    """Find external `$ref`/`$dynamicRef` pointers and forbidden extension keywords in schema nodes."""
    external_refs: list[str] = []
    forbidden_keys: list[str] = []
    stack: list[object] = [root]
    while stack:
        current = stack.pop()
        if not is_mapping(current):
            continue
        _scan_schema_node(current, external_refs, forbidden_keys)
        stack.extend(_subschemas(current))
    return external_refs, forbidden_keys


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


def lint_json_schema(schema: object) -> SchemaLintResult:
    """Validate `schema` against JSON Schema rules and `DynamicOutput` structural requirements.

    Blocking errors:
    - Non-JSON-serializable values (including `NaN`/`Infinity`) or cyclic structures.
    - Invalid JSON Schema per `jsonschema`'s meta-schema validator.
    - Root `type` is not `'object'`.
    - Any external `$ref` or `$dynamicRef` (anything not starting with `'#'`).
    - Vendor or codegen extension keywords (`x-*`, `customTypePath`, `customBasePath`) on schema nodes.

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

    external_refs, forbidden_keys = _find_unsafe_keywords(plain)
    if external_refs:
        joined = ', '.join(external_refs)
        errors.append(f'External references are not allowed (only local `#...` pointers are supported): {joined}.')
    if forbidden_keys:
        joined = ', '.join(dict.fromkeys(forbidden_keys))
        errors.append(f'Schema extension keywords are not allowed: {joined}.')

    warnings = _check_warnings(plain)
    return SchemaLintResult(errors=tuple(errors), warnings=tuple(warnings))
