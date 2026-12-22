"""Wait for external events inside a pgtask task: a step calls `ask`, and a pgtask signal resolves the token.

The token names the task and a key for the wait, so whoever resolves it emits a signal of the wait's
own to that task, which the task waits for with `Task.wait_for_signal`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

from pgtask import Client
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _to_json,  # pyright: ignore[reportPrivateUsage]
)

from ._context import current_task_steps

_SIGNAL_PREFIX = 'pydantic_ai__external_event:'
"""Prefixes the event key in the name of the signal that resolves a wait."""

_EVENT_KEY = re.compile(r'[0-9a-f]{32}')
"""An event key: the hex form of a UUID a step draws for each wait, so no two waits in a task share one.

It is unique, not secret: the task's checkpoints record it.
"""


@with_config(ConfigDict(extra='forbid'))
class _Resolution(TypedDict):
    """What `resolve_external_event` signals the task."""

    payload: JsonValue


@with_config(ConfigDict(extra='forbid'))
class _Failure(TypedDict):
    """What `fail_external_event` signals the task."""

    error: str


_signal_adapter: TypeAdapter[_Resolution | _Failure] = TypeAdapter(_Resolution | _Failure)
"""Accepts only those two payloads: any other value, such as the `DeferredToolResults` JSON signaled with a plain
`emit_signal`, fails validation instead of resolving the wait with nothing."""


@dataclass
class PGTaskExternalEventWaiter(ExternalEventWaiter):
    """Waits for an external event in a pgtask task.

    A step draws the wait's event key, and another calls `ask` with the token, so a retried or woken
    task gets both from its checkpoints. Unless `ask` answers, the task waits for the signal
    `resolve_external_event` or `fail_external_event` emits, suspending until it arrives or the
    timeout elapses, and pgtask checkpoints the signal's payload.
    """

    agent_name: str

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        steps = current_task_steps()
        assert steps is not None, 'the waiter is installed only in a task'
        step_name = f'{self.agent_name}__external_event.{name}'

        async def draw_event_key() -> str:
            return uuid4().hex

        event_key = await steps.step(step_name, draw_event_key)
        token = f'{steps.task.id}:{event_key}'

        async def call_ask() -> JsonValue:
            return await ask(token)

        answer = await steps.step(f'{step_name}.ask', call_ask)
        if answer is not None:
            return answer
        signal = await steps.wait_for_signal(
            f'{step_name}.signal',
            f'{_SIGNAL_PREFIX}{event_key}',
            None if timeout is None else timeout.total_seconds(),
        )
        # Both resolutions are objects, so the `None` pgtask returns when the timeout elapses is no resolution.
        if signal is None:
            raise ExternalEventError(f'No resolution arrived within {timeout}.')
        try:
            outcome = _signal_adapter.validate_python(signal)
        except ValidationError:
            raise ExternalEventError(
                'The signal emitted to resolve the wait was not emitted by `resolve_external_event` or '
                '`fail_external_event`.'
            ) from None
        if 'error' in outcome:
            raise ExternalEventError(outcome['error'])
        return outcome['payload']


async def resolve_external_event(client: Client, token: str, payload: object) -> None:
    """End a wait for an external event in a pgtask task with `payload`.

    The token is the one a [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]
    in a task running an agent with `PGTaskDurability` handed to its `ask`, such as the handler of
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]. It names the task,
    to which this emits the wait's signal with the payload, waking the task. Call it from anywhere
    with a client for the pgtask database, such as the endpoint your approval UI posts to.

    `payload` is converted to its JSON form, as it would be in process. The first resolution ends the
    wait: pgtask keeps the first signal emitted under a name, so resolving the token again has no
    effect. Once the wait timed out, pgtask has recorded that, and a resolution emitted after it
    doesn't change what the task, or a later attempt replaying it, does.

    Args:
        client: A pgtask client for the database the task is in.
        token: The resume token `ask` received.
        payload: The answer, such as the JSON form of `DeferredToolResults` for `HandleDeferredToolCalls`.

    Raises:
        UserError: The token was not handed out by a pgtask task, or `payload` can't be converted to JSON.
    """
    task_id, event_key = _parse_token(token)
    await client.emit_signal(task_id, f'{_SIGNAL_PREFIX}{event_key}', {'payload': _to_json(payload)})


async def fail_external_event(client: Client, token: str, reason: str) -> None:
    """End a wait for an external event in a pgtask task without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Args:
        client: A pgtask client for the database the task is in.
        token: The resume token `ask` received.
        reason: Why no answer is coming, which the wait's `ExternalEventError` carries.

    Raises:
        UserError: The token was not handed out by a pgtask task.
    """
    task_id, event_key = _parse_token(token)
    await client.emit_signal(task_id, f'{_SIGNAL_PREFIX}{event_key}', {'error': reason})


def _parse_token(token: str) -> tuple[str, str]:
    """The task ID and event key a token names."""
    task_id, _, event_key = token.rpartition(':')
    if not task_id or not _EVENT_KEY.fullmatch(event_key):
        raise UserError('The token was not handed out by a wait for an external event in a pgtask task.')
    return task_id, event_key
