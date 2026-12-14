"""Fail a replayed tool step whose arguments differ from the call its checkpoint recorded.

Absurd and pgtask look a step up by name and encounter order alone, so a replay that reaches a tool call with other
arguments, after a code change or in a Code Mode snippet that took another branch, would read the recorded result of
a different call. Each tool step stores the call's arguments with its result, and a replay compares them. A checkpoint
written before arguments were stored replays unchecked.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from pydantic_ai.durable_exec import DurableOperationId, ToolsetCallToolId
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ToolsetTool

from ._retry_after import Step

__all__ = (
    'ReplayDivergenceError',
    'ToolCallArgs',
    'checked_replay',
    'step_checking_args',
    'tool_call_args',
    'with_args',
)

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


@dataclasses.dataclass(frozen=True)
class ToolCallArgs:
    """A tool call's validated arguments as JSON, and the parameter schema that says which fields may be new."""

    args: object
    schema: dict[str, Any]


def tool_call_args(operation_id: DurableOperationId, cache_key: tuple[object, ...]) -> ToolCallArgs | None:
    """A tool call's arguments, with a set's items sorted, or `None` for another operation.

    A function or dynamic tool's arguments are validated by its function's schema, which fills in each field's default,
    so a named field of that schema missing from a recording is one added since. An MCP tool's arguments are what the
    caller sent, so they're compared exactly.
    """
    if not isinstance(operation_id, ToolsetCallToolId):
        return None
    _, tool_args, _, tool = cache_key
    assert isinstance(tool_args, dict), 'a tool call cache key is `(name, tool_args, ctx, tool)`'
    args = _plain(cast(object, tool_args))
    tool_def = tool.tool_def if isinstance(tool, ToolsetTool) else tool
    if operation_id.toolset_kind == 'mcp' or not isinstance(tool_def, ToolDefinition):
        return ToolCallArgs(args, {})
    schema = tool_def.parameters_json_schema
    defs: dict[str, Any] = schema.get('$defs', {})
    names = list(cast(dict[str, object], args))
    if len(names) == 1 and (name := names[0]) not in _properties(schema, defs):
        # A function whose one parameter is model-like has that model's schema as its own.
        schema = {'properties': {name: schema}}
    return ToolCallArgs(args, {**schema, '$defs': defs})


def _plain(value: object) -> object:
    """`value` as JSON, with each set's items sorted, as their order varies between processes."""
    value = _fields(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in cast(dict[object, object], value).items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in cast(list[object], value)]
    if isinstance(value, set | frozenset):
        return sorted((_plain(item) for item in cast(set[object], value)), key=_canonical)
    return to_jsonable_python(value, serialize_unknown=True)


def _fields(value: object) -> object:
    """A model's or dataclass's fields by name, so a set in them is sorted too; any other `value` as it is."""
    if isinstance(value, BaseModel):
        return {info.alias or name: getattr(value, name) for name, info in type(value).model_fields.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return value


def _canonical(value: object) -> str:
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _variants(schema: dict[str, Any], defs: dict[str, Any]) -> list[dict[str, Any]]:
    """`schema` and each variant of its union, with references resolved."""
    variants = [schema, *schema.get('anyOf', []), *schema.get('oneOf', [])]
    return [defs.get(s['$ref'].rpartition('/')[2], {}) if '$ref' in s else s for s in variants]


def _properties(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The named fields of each object variant `schema` allows, by name."""
    return {name: field for s in _variants(schema, defs) for name, field in s.get('properties', {}).items()}


def _item_schema(schema: dict[str, Any], defs: dict[str, Any], key: str | None) -> dict[str, Any]:
    """The schema of `key` in an object (`None`: of an item in an array) by `schema`, or `{}`."""
    for s in _variants(schema, defs):
        field = s.get('items') if key is None else s.get('properties', {}).get(key, s.get('additionalProperties'))
        if isinstance(field, dict):
            return cast(dict[str, Any], field)
    return {}


def _matches(recorded: object, current: object, schema: dict[str, Any], defs: dict[str, Any]) -> bool:
    """Whether `current` matches the `recorded` arguments, by the parameter `schema` they were validated with.

    A named field of an object's schema missing from the recording is one added since, such as a new optional
    parameter or model field, holding its default only in the current arguments, so the call is the same. Any other
    difference, including a key added to a free-form mapping, diverges.
    """
    if isinstance(recorded, dict) and isinstance(current, dict):
        recorded_fields, current_fields = cast(dict[str, object], recorded), cast(dict[str, object], current)
        added = current_fields.keys() - recorded_fields.keys()
        return added <= _properties(schema, defs).keys() and all(
            key in current_fields and _matches(item, current_fields[key], _item_schema(schema, defs, key), defs)
            for key, item in recorded_fields.items()
        )
    if isinstance(recorded, list) and isinstance(current, list):
        recorded_items, current_items = cast(list[object], recorded), cast(list[object], current)
        item_schema = _item_schema(schema, defs, None)
        return len(recorded_items) == len(current_items) and all(
            _matches(r, c, item_schema, defs) for r, c in zip(recorded_items, current_items)
        )
    return _canonical(cast(object, recorded)) == _canonical(current)


def with_args(call: ToolCallArgs, checkpoint: object) -> dict[str, object]:
    """The checkpoint stored for a tool step: its result with the call's arguments."""
    return {_ARGS_KEY: call.args, _CHECKPOINT_KEY: checkpoint}


def checked_replay(name: str, call: ToolCallArgs, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments."""
    if not isinstance(stored, dict):
        return stored
    record = cast(dict[str, object], stored)
    if record.keys() != {_ARGS_KEY, _CHECKPOINT_KEY}:
        return record
    if not _matches(record[_ARGS_KEY], call.args, call.schema, call.schema.get('$defs', {})):
        raise ReplayDivergenceError(
            f'The replayed tool step {name!r} was called with different arguments than the call its checkpoint '
            'recorded, so the replay has diverged from the original run, for instance because the code changed or '
            "a Code Mode snippet took another branch. Failing the run rather than returning that call's result."
        )
    return record[_CHECKPOINT_KEY]


async def step_checking_args(
    name: str, body: Callable[[], Awaitable[object]], *, step: Step, call: ToolCallArgs
) -> object:
    """Run `body` as the tool step `name`, recording `call`'s arguments with its result and checking them on a replay."""

    async def recorded() -> object:
        return with_args(call, await body())

    return checked_replay(name, call, await step(name, recorded))
