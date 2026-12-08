"""Per-call output schemas a workflow script passes to a sub-agent."""

from __future__ import annotations

from typing import Literal, TypeGuard

from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from pydantic.json_schema import JsonSchemaValue
from typing_extensions import TypedDict

from pydantic_ai import StructuredDict
from pydantic_ai.exceptions import UserError

_MAX_ERRORS = 10
_MAX_SCHEMA_VALUES = 1_000
_MAX_SCHEMA_OPTIONS = 16
_MAX_ENUM_VALUES = 64
_MAX_SCHEMA_BYTES = 64_000
_COMBINATORS = ('anyOf', 'allOf', 'oneOf')

_JsonType = Literal['object', 'array', 'string', 'integer', 'number', 'boolean', 'null']


# The schema is model output that is processed and validated against on the host, so references, which
# would be inlined there, regular expressions, which can backtrack, and `uniqueItems`, which compares
# every pair of items, are left out.
@with_config(ConfigDict(extra='forbid'))
class OutputSchema(TypedDict, total=False):
    """The JSON schema subset a workflow script can pass as `output_schema`."""

    type: _JsonType | list[_JsonType]
    properties: dict[str, OutputSchema]
    required: list[str]
    additionalProperties: bool | OutputSchema
    items: OutputSchema
    enum: list[JsonValue]
    const: JsonValue
    anyOf: list[OutputSchema]
    allOf: list[OutputSchema]
    oneOf: list[OutputSchema]
    minimum: int | float
    maximum: int | float
    exclusiveMinimum: int | float
    exclusiveMaximum: int | float
    multipleOf: int | float
    minLength: int
    maxLength: int
    minItems: int
    maxItems: int
    minProperties: int
    maxProperties: int
    format: str
    title: str
    description: str
    default: JsonValue
    examples: list[JsonValue]


_OUTPUT_SCHEMA_ADAPTER = TypeAdapter(OutputSchema)


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _scalar_bytes(value: object, remaining: int) -> int:
    if isinstance(value, str):
        # Every UTF-8 character is at least one byte, so reject oversized strings before encoding.
        return len(value) if len(value) > remaining else len(value.encode('utf-8'))
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return (value.bit_length() + 2) // 3 + 1
    return 0


def _check_dict_limits(node: dict[object, object], options: int) -> int:
    if _is_list(enum := node.get('enum')) and len(enum) > _MAX_ENUM_VALUES:
        raise ValueError(f'an enum has more than {_MAX_ENUM_VALUES} values')
    options += sum(len(value) for key in _COMBINATORS if _is_list(value := node.get(key)))
    if options > _MAX_SCHEMA_OPTIONS:
        raise ValueError(f'it has more than {_MAX_SCHEMA_OPTIONS} anyOf, allOf and oneOf options')
    return options


def _add_bytes(total: int, value: object) -> int:
    total += _scalar_bytes(value, _MAX_SCHEMA_BYTES - total)
    if total > _MAX_SCHEMA_BYTES:
        raise ValueError(f'it exceeds {_MAX_SCHEMA_BYTES} bytes')
    return total


def _add_keys_bytes(total: int, node: dict[object, object]) -> int:
    for key in node:
        total = _add_bytes(total, key)
    return total


def _check_size(schema: object) -> None:
    """Raise `ValueError` if `schema` is too big to process and validate against on the host, counting each reuse.

    A script can reuse one dict at many places, so a schema that is small in the sandbox can expand into
    exponentially many values once copied on the host. Every `anyOf`, `allOf` and `oneOf` option is checked
    against the same output value, and each `enum` scans its entries per value, so their caps bound the
    validation work per value.
    """
    stack = [schema]
    count = options = total_bytes = 0
    while stack:
        count += 1
        if count > _MAX_SCHEMA_VALUES:
            raise ValueError(f'it has more than {_MAX_SCHEMA_VALUES} values')
        node = stack.pop()
        if _is_dict(node):
            options = _check_dict_limits(node, options)
            total_bytes = _add_keys_bytes(total_bytes, node)
            stack.extend(node.values())
        elif _is_list(node):
            stack.extend(node)
        else:
            total_bytes = _add_bytes(total_bytes, node)


def output_schema_type(schema: object) -> type[JsonSchemaValue]:
    """The output type for a validated `output_schema`, raising `ValueError` with the reasons `schema` is not one."""
    _check_size(schema)
    try:
        parsed = _OUTPUT_SCHEMA_ADAPTER.validate_python(schema, strict=True)
    except ValidationError as exc:
        reasons = '; '.join(
            f'{".".join(str(part) for part in error["loc"]) or "schema"}: {error["msg"]}'
            for error in exc.errors()[:_MAX_ERRORS]
        )
        raise ValueError(reasons) from exc
    if parsed.get('type') != 'object':
        raise ValueError('type: must be "object"')
    try:
        return StructuredDict(_OUTPUT_SCHEMA_ADAPTER.dump_python(parsed), validate=True)
    except UserError as exc:
        # The JSON Schema metaschema also rejects values the keyword types allow, such as duplicate `required` names.
        raise ValueError(str(exc)) from exc
