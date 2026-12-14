"""Fail a replayed tool step whose arguments differ from the call its checkpoint recorded.

Absurd and pgtask look a step up by name and encounter order alone, so a replay that reaches a tool call with other
arguments, after a code change or in a Code Mode snippet that took another branch, would read the recorded result of
a different call. Each tool step stores a fingerprint of its arguments with its result, and a replay checks it. A
checkpoint written before fingerprints existed replays unchecked.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from pydantic_core import to_jsonable_python

from pydantic_ai.durable_exec import DurableOperationId, ToolsetCallToolId
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ToolsetTool

from ._retry_after import Step

__all__ = ('ReplayDivergenceError', 'checked_replay', 'fingerprinted', 'step_checking_args', 'tool_args_fingerprint')

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


def tool_args_fingerprint(operation_id: DurableOperationId, cache_key: tuple[object, ...]) -> str | None:
    """A stable hash of a tool call's arguments, or `None` for another operation.

    The arguments are the tool call cache key's `tool_args`, validated, so they hold each defaulted field. The tool's
    parameter schema (the key's tool or tool definition) normalizes them: a field, at any depth, whose value is its
    default is left out, so a deploy that adds a defaulted field doesn't make a replay diverge, and a set's items are
    sorted, as their order varies between processes.
    """
    if not isinstance(operation_id, ToolsetCallToolId):
        return None
    _, tool_args, _, tool = cache_key
    assert isinstance(tool_args, dict), 'a tool call cache key is `(name, tool_args, ctx, tool)`'
    tool_def = tool.tool_def if isinstance(tool, ToolsetTool) else tool
    schema = tool_def.parameters_json_schema if isinstance(tool_def, ToolDefinition) else {}
    args: dict[str, Any] = to_jsonable_python(tool_args, by_alias=True, serialize_unknown=True)
    defs: dict[str, Any] = schema.get('$defs', {})
    if len(args) == 1 and next(iter(args)) not in schema.get('properties', {}):
        # A function whose one parameter is model-like has that model's schema as its own.
        [(name, value)] = args.items()
        normalized = {name: _normalized(value, schema, defs)}
    else:
        normalized = _normalized(args, schema, defs)
    return hashlib.sha256(_canonical(normalized).encode()).hexdigest()


def _normalized(value: object, schema: dict[str, Any], defs: dict[str, Any]) -> object:
    """`value` without the fields at their default, and with the items of a set sorted, by its JSON `schema`."""
    if isinstance(value, dict):
        [object_schema, *_] = _variants('object', schema, defs)
        fields: dict[str, dict[str, Any]] = object_schema.get('properties', {})
        extra: Any = object_schema.get('additionalProperties')
        extra_schema = cast(dict[str, Any], extra) if isinstance(extra, dict) else {}
        return {
            key: _normalized(item, fields.get(key, extra_schema), defs)
            for key, item in cast(dict[str, object], value).items()
            if 'default' not in fields.get(key, {}) or _canonical(fields[key]['default']) != _canonical(item)
        }
    if isinstance(value, list):
        variants = _variants('array', schema, defs)
        items = [_normalized(item, variants[0].get('items', {}), defs) for item in cast(list[object], value)]
        return sorted(items, key=_canonical) if all(s.get('uniqueItems') for s in variants) else items
    return value


def _variants(kind: str, schema: dict[str, Any], defs: dict[str, Any]) -> list[dict[str, Any]]:
    """The schemas of `kind` that `schema`, or one of its union's variants, allows; a value is normalized by them."""
    variants = [_resolved(s, defs) for s in [schema, *schema.get('anyOf', [])]]
    return [s for s in variants if s.get('type') == kind] or [{}]


def _resolved(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    return defs.get(schema['$ref'].rpartition('/')[2], {}) if '$ref' in schema else schema


def _canonical(value: object) -> str:
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def fingerprinted(fingerprint: str, checkpoint: object) -> dict[str, object]:
    """The checkpoint stored for a tool step: its result with the fingerprint of the call's arguments."""
    return {_ARGS_KEY: fingerprint, _CHECKPOINT_KEY: checkpoint}


def checked_replay(name: str, fingerprint: str, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments."""
    if not isinstance(stored, dict):
        return stored
    record = cast(dict[str, object], stored)
    if record.keys() != {_ARGS_KEY, _CHECKPOINT_KEY}:
        return record
    if record[_ARGS_KEY] != fingerprint:
        raise ReplayDivergenceError(
            f'The replayed tool step {name!r} was called with different arguments than the call its checkpoint '
            'recorded, so the replay has diverged from the original run, for instance because the code changed or '
            "a Code Mode snippet took another branch. Failing the run rather than returning that call's result."
        )
    return record[_CHECKPOINT_KEY]


async def step_checking_args(
    name: str, body: Callable[[], Awaitable[object]], *, step: Step, fingerprint: str
) -> object:
    """Run `body` as the tool step `name`, recording `fingerprint` with its result and checking it on a replay."""

    async def recorded() -> object:
        return fingerprinted(fingerprint, await body())

    return checked_replay(name, fingerprint, await step(name, recorded))
