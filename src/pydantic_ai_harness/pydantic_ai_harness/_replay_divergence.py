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

from ._retry_after import Step

__all__ = ('ReplayDivergenceError', 'checked_replay', 'fingerprinted', 'step_checking_args', 'tool_args_fingerprint')

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


def tool_args_fingerprint(operation_id: DurableOperationId, cache_key: tuple[object, ...]) -> str | None:
    """A stable hash of a tool call's arguments, the second item of its cache key, or `None` for another operation."""
    if not isinstance(operation_id, ToolsetCallToolId):
        return None
    tool_args: Any = cache_key[1]
    data = json.dumps(to_jsonable_python(tool_args, serialize_unknown=True), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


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
