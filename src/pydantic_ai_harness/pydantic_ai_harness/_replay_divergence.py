"""Fail a replayed tool step whose arguments differ from the call its checkpoint recorded.

Absurd and pgtask look a step up by name and encounter order alone, so a replay that reaches a tool call with other
arguments, after a code change or in a Code Mode snippet that took another branch, would read the recorded result of
a different call. Each tool step stores its arguments' shape, with a hash for each value, next to its result, and a
replay compares them. A checkpoint written before arguments were stored replays unchecked.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from pydantic_ai.durable_exec import DurableOperationId, ToolsetCallToolId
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

Path = tuple[str, ...]


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


@dataclasses.dataclass(frozen=True)
class ToolCallArgs:
    """A tool call's validated arguments as JSON, and the validator that produced them, if the tool is at hand."""

    args: dict[str, object]
    validator: Any


def tool_call_args(operation_id: DurableOperationId, cache_key: tuple[object, ...]) -> ToolCallArgs | None:
    """A tool call's arguments, with a set's items sorted, or `None` for another operation."""
    if not isinstance(operation_id, ToolsetCallToolId):
        return None
    _, tool_args, _, tool = cache_key
    assert isinstance(tool_args, dict), 'a tool call cache key is `(name, tool_args, ctx, tool)`'
    args = cast(dict[str, object], _plain(cast(object, tool_args)))
    return ToolCallArgs(args, tool.args_validator if isinstance(tool, ToolsetTool) else None)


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
    """A model's or dataclass's fields by name, leaving out excluded ones; any other `value` as it is."""
    if isinstance(value, BaseModel):
        fields = type(value).model_fields.items()
        return {info.alias or name: getattr(value, name) for name, info in fields if not info.exclude}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return value


def _canonical(value: object) -> str:
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _hashed(value: object) -> object:
    """`value`'s objects and arrays, with a hash in place of each other value, so no argument is stored as it is."""
    if isinstance(value, dict):
        return {key: _hashed(item) for key, item in cast(dict[str, object], value).items()}
    if isinstance(value, list):
        return [_hashed(item) for item in cast(list[object], value)]
    return _digest(value)


def _matches(recorded: object, current: object, path: Path, added: list[Path]) -> bool:
    """Whether `current` has the `recorded` shape and values, collecting the object keys the recording didn't have."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        recorded_fields, current_fields = cast(dict[str, object], recorded), cast(dict[str, object], current)
        added.extend((*path, key) for key in current_fields.keys() - recorded_fields.keys())
        return all(
            key in current_fields and _matches(item, current_fields[key], (*path, key), added)
            for key, item in recorded_fields.items()
        )
    if isinstance(recorded, list) and isinstance(current, list):
        recorded_items, current_items = cast(list[object], recorded), cast(list[object], current)
        return len(recorded_items) == len(current_items) and all(
            _matches(r, c, (*path, str(i)), added) for i, (r, c) in enumerate(zip(recorded_items, current_items))
        )
    return recorded == _digest(current)


def _without(value: object, paths: list[Path]) -> object:
    """`value` without the object keys at `paths`."""
    if isinstance(value, dict):
        fields = cast(dict[str, object], value)
        return {key: _without(item, _below(paths, key)) for key, item in fields.items() if (key,) not in paths}
    if isinstance(value, list):
        return [_without(item, _below(paths, str(i))) for i, item in enumerate(cast(list[object], value))]
    return value


def _below(paths: list[Path], key: str) -> list[Path]:
    return [path[1:] for path in paths if len(path) > 1 and path[0] == key]


def _refills(call: ToolCallArgs, added: list[Path]) -> bool:
    """Whether validating the arguments without the `added` keys puts each back as it is: they're defaults.

    A field added to a function tool since the recording, such as a new optional parameter or model field, is filled
    in by the tool's validator, so the call is the same. A key the caller sent, as to an MCP tool or a tool whose
    arguments aren't validated against a signature, isn't, and the call differs.
    """
    if call.validator is None:
        return False
    probe = cast(dict[str, object], _without(call.args, added))
    # A function whose one parameter is model-like takes that model's fields as its arguments.
    candidates = [probe, *probe.values()] if len(probe) == 1 else [probe]
    return any(_refilled(call.validator, candidate) == call.args for candidate in candidates)


def _refilled(validator: Any, args: object) -> object:
    try:
        return _plain(validator.validate_python(args))
    except Exception:
        return None


def with_args(call: ToolCallArgs, checkpoint: object) -> dict[str, object]:
    """The checkpoint stored for a tool step: its result with the call's arguments, hashed."""
    return {_ARGS_KEY: _hashed(call.args), _CHECKPOINT_KEY: checkpoint}


def checked_replay(name: str, call: ToolCallArgs, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments."""
    if not isinstance(stored, dict):
        return stored
    record = cast(dict[str, object], stored)
    if record.keys() != {_ARGS_KEY, _CHECKPOINT_KEY}:
        return record
    added: list[Path] = []
    if not _matches(record[_ARGS_KEY], call.args, (), added) or (added and not _refills(call, added)):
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
