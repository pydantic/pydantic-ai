"""Fail a replayed tool step whose arguments differ from the call its checkpoint recorded.

Absurd and pgtask look a step up by name and encounter order alone, so a replay that reaches a tool call with other
arguments, after a code change or in a Code Mode snippet that took another branch, would read the recorded result of
a different call. Each tool step stores its arguments as sent, before validation filled in defaults, as their shape
with a hash for each value, next to its result, and a replay compares them. A checkpoint written before arguments were
stored replays unchecked.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from pydantic_core import to_jsonable_python

from pydantic_ai._utils import is_str_dict

from ._retry_after import Step

__all__ = ('ReplayDivergenceError', 'checked_replay', 'step_checking_args', 'tool_call_args', 'unwrapped', 'with_args')

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


def tool_call_args(args_as_sent: Mapping[str, Any] | None) -> object:
    """A tool call's arguments as sent, their shape with a hash for each value, or `None` if the engine wasn't given them."""
    return None if args_as_sent is None else _hashed(to_jsonable_python(args_as_sent, serialize_unknown=True))


def _hashed(value: object) -> object:
    """`value`'s objects and arrays, with a hash in place of each other value, so no argument is stored as it is."""
    if isinstance(value, dict):
        return {key: _hashed(item) for key, item in cast(dict[str, object], value).items()}
    if isinstance(value, list):
        return [_hashed(item) for item in cast(list[object], value)]
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def with_args(args: object, checkpoint: object) -> object:
    """The checkpoint stored for a tool step: its result with the call's hashed arguments, if it has them."""
    return checkpoint if args is None else {_ARGS_KEY: args, _CHECKPOINT_KEY: checkpoint}


def unwrapped(stored: object) -> object:
    """The result in a stored tool checkpoint, which may hold the call's hashed arguments too."""
    return stored if (record := _record(stored)) is None else record[_CHECKPOINT_KEY]


def checked_replay(name: str, args: object, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments.

    A checkpoint without arguments, written before they were stored, and a call without them replay unchecked.
    """
    if args is not None and (record := _record(stored)) is not None and record[_ARGS_KEY] != args:
        raise ReplayDivergenceError(
            f'The replayed tool step {name!r} was called with different arguments than the call its checkpoint '
            'recorded, so the replay has diverged from the original run, for instance because the code changed or '
            "a Code Mode snippet took another branch. Failing the run rather than returning that call's result."
        )
    return unwrapped(stored)


def _record(stored: object) -> dict[str, object] | None:
    return stored if is_str_dict(stored) and stored.keys() == {_ARGS_KEY, _CHECKPOINT_KEY} else None


async def step_checking_args(name: str, body: Callable[[], Awaitable[object]], *, step: Step, args: object) -> object:
    """Run `body` as the tool step `name`, recording `args` with its result and checking them on a replay."""

    async def recorded() -> object:
        return with_args(args, await body())

    return checked_replay(name, args, await step(name, recorded))
