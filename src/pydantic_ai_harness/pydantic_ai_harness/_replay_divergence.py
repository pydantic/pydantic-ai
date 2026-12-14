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
from typing import cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from pydantic_ai.durable_exec import DurableOperationId, ToolsetCallToolId

from ._retry_after import Step

__all__ = ('ReplayDivergenceError', 'checked_replay', 'step_checking_args', 'tool_call_args', 'with_args')

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


def tool_call_args(operation_id: DurableOperationId, cache_key: tuple[object, ...]) -> object:
    """A tool call's validated arguments as JSON, with a set's items sorted, or `None` for another operation."""
    if not isinstance(operation_id, ToolsetCallToolId):
        return None
    _, tool_args, _, _ = cache_key
    assert isinstance(tool_args, dict), 'a tool call cache key is `(name, tool_args, ctx, tool)`'
    return _plain(cast(object, tool_args))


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
        return {name: getattr(value, name) for name in type(value).model_fields}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return value


def _canonical(value: object) -> str:
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _matches(recorded: object, current: object) -> bool:
    """Whether `current` matches the `recorded` arguments; an object key the recording didn't have is ignored.

    A field added since the recording, such as a new optional parameter or model field, holds its default in the
    current arguments only, and the call is the same.
    """
    if isinstance(recorded, dict) and isinstance(current, dict):
        recorded_fields, current_fields = cast(dict[str, object], recorded), cast(dict[str, object], current)
        return all(
            key in current_fields and _matches(item, current_fields[key]) for key, item in recorded_fields.items()
        )
    if isinstance(recorded, list) and isinstance(current, list):
        recorded_items, current_items = cast(list[object], recorded), cast(list[object], current)
        return len(recorded_items) == len(current_items) and all(map(_matches, recorded_items, current_items))
    return _canonical(cast(object, recorded)) == _canonical(current)


def with_args(args: object, checkpoint: object) -> dict[str, object]:
    """The checkpoint stored for a tool step: its result with the call's arguments."""
    return {_ARGS_KEY: args, _CHECKPOINT_KEY: checkpoint}


def checked_replay(name: str, args: object, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments."""
    if not isinstance(stored, dict):
        return stored
    record = cast(dict[str, object], stored)
    if record.keys() != {_ARGS_KEY, _CHECKPOINT_KEY}:
        return record
    if not _matches(record[_ARGS_KEY], args):
        raise ReplayDivergenceError(
            f'The replayed tool step {name!r} was called with different arguments than the call its checkpoint '
            'recorded, so the replay has diverged from the original run, for instance because the code changed or '
            "a Code Mode snippet took another branch. Failing the run rather than returning that call's result."
        )
    return record[_CHECKPOINT_KEY]


async def step_checking_args(name: str, body: Callable[[], Awaitable[object]], *, step: Step, args: object) -> object:
    """Run `body` as the tool step `name`, recording `args` with its result and checking them on a replay."""

    async def recorded() -> object:
        return with_args(args, await body())

    return checked_replay(name, args, await step(name, recorded))
