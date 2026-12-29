"""Fail a replayed tool step whose arguments differ from the call its checkpoint recorded.

Absurd and pgtask look a step up by name and encounter order alone, so a replay that reaches a tool call with other
arguments, after a code change or in a Code Mode snippet that took another branch, would read the recorded result of
a different call. Each tool step stores a hash of its arguments as sent, before validation filled in defaults, next to
its result, and a replay compares them. A checkpoint written before that replays unchecked.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from pydantic_core import to_jsonable_python

from pydantic_ai._utils import is_str_dict

from ._retry_after import Step

__all__ = (
    'ReplayDivergenceError',
    'checked_replay',
    'step_checking_args',
    'tool_args_digest',
    'unwrapped',
    'with_digest',
)

_ARGS_KEY = '__pydantic_ai_harness_tool_args__'
_CHECKPOINT_KEY = 'checkpoint'


class ReplayDivergenceError(RuntimeError):
    """A replayed tool call's arguments differ from those of the call its checkpoint recorded."""


def tool_args_digest(args_as_sent: Mapping[str, Any] | None) -> str:
    """A hash of a tool call's arguments as sent; a call made outside a `ToolManager` has none, the same every time."""
    # JSON keeps `False` and `0` apart, which Python equality doesn't.
    canonical = json.dumps(
        to_jsonable_python(args_as_sent, serialize_unknown=True), sort_keys=True, separators=(',', ':')
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def with_digest(digest: str, checkpoint: object) -> dict[str, object]:
    """The checkpoint stored for a tool step: its result with the hash of the call's arguments."""
    return {_ARGS_KEY: digest, _CHECKPOINT_KEY: checkpoint}


def unwrapped(stored: object) -> object:
    """The result in a stored tool checkpoint, which may hold the hash of the call's arguments too."""
    return stored if (record := _record(stored)) is None else record[_CHECKPOINT_KEY]


def checked_replay(name: str, digest: str, stored: object) -> object:
    """The result in a stored tool checkpoint, raising `ReplayDivergenceError` if it recorded other arguments.

    A checkpoint written before arguments were stored replays unchecked.
    """
    if (record := _record(stored)) is not None and record[_ARGS_KEY] != digest:
        raise ReplayDivergenceError(
            f'The replayed tool step {name!r} was called with different arguments than the call its checkpoint '
            'recorded, so the replay has diverged from the original run, for instance because the code changed or '
            "a Code Mode snippet took another branch. Failing the run rather than returning that call's result."
        )
    return unwrapped(stored)


def _record(stored: object) -> dict[str, object] | None:
    return stored if is_str_dict(stored) and stored.keys() == {_ARGS_KEY, _CHECKPOINT_KEY} else None


async def step_checking_args(name: str, body: Callable[[], Awaitable[object]], *, step: Step, digest: str) -> object:
    """Run `body` as the tool step `name`, recording `digest` with its result and checking it on a replay."""

    async def recorded() -> object:
        return with_digest(digest, await body())

    return checked_replay(name, digest, await step(name, recorded))
