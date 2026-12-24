"""Wait for external events inside an Absurd task: a step calls `ask`, and an Absurd event resolves the token.

The token names the task's queue and a key for the wait, so whoever resolves it emits an event of the
wait's own on that queue, which the task awaits with `AsyncTaskContext.await_event`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

from absurd_sdk import AsyncAbsurd, TimeoutError as AbsurdTimeoutError
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _to_json,  # pyright: ignore[reportPrivateUsage]
)

from .._durable import scoped_step_name
from ._context import current_async_task_context

_EVENT_PREFIX = 'pydantic_ai__external_event:'
"""Prefixes the event key in the name of the event that resolves a wait."""

_EVENT_KEY = re.compile(r'[0-9a-f]{32}')
"""An event key: the hex form of a UUID a step draws for each wait, so no two waits on a queue share one.

It is unique, not secret: the task's checkpoints record it.
"""


@with_config(ConfigDict(extra='forbid'))
class _Resolution(TypedDict):
    """What `resolve_external_event` emits for the task."""

    payload: JsonValue


@with_config(ConfigDict(extra='forbid'))
class _Failure(TypedDict):
    """What `fail_external_event` emits for the task."""

    error: str


_event_adapter: TypeAdapter[_Resolution | _Failure] = TypeAdapter(_Resolution | _Failure)
"""Accepts only those two payloads: any other value, such as the `DeferredToolResults` JSON emitted with a plain
`emit_event`, fails validation instead of resolving the wait with nothing."""


@dataclass
class AbsurdExternalEventWaiter(ExternalEventWaiter):
    """Waits for an external event in an Absurd task.

    A step draws the wait's event key, and another calls `ask` with the token, so a retried or woken
    task gets both from its checkpoints. Unless `ask` answers, the task awaits the event
    `resolve_external_event` or `fail_external_event` emits, suspending until it arrives or the
    timeout elapses, and Absurd checkpoints the event's payload.
    """

    agent_name: str

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        task_ctx = current_async_task_context()
        assert task_ctx is not None, 'the waiter is installed only in a task'
        step_name = scoped_step_name(f'{self.agent_name}__external_event.{name}')

        async def draw_event_key() -> str:
            return uuid4().hex

        event_key = await task_ctx.step(step_name, draw_event_key)
        # Absurd has no public accessor for the queue of the claimed task, which the token must name.
        queue_name = task_ctx._queue_name  # pyright: ignore[reportPrivateUsage]
        token = f'{queue_name}:{event_key}'

        async def call_ask() -> JsonValue:
            return await ask(token)

        answer = await task_ctx.step(f'{step_name}.ask', call_ask)
        if answer is not None:
            return answer
        no_resolution = ExternalEventError(f'No resolution arrived within {timeout}.')
        # Absurd doesn't checkpoint an event wait that timed out, so a later replay of the task would wait again, or
        # take an event emitted after the timeout. This step is completed only when the timeout elapses.
        timed_out = await task_ctx.begin_step(f'{step_name}.timed_out')
        if timed_out.done:
            raise no_resolution
        try:
            # Absurd takes whole seconds; rounding up never ends the wait before the timeout.
            event: object = await task_ctx.await_event(
                f'{_EVENT_PREFIX}{event_key}',
                # Named after the wait's own key, not numbered by encounter: a replay skips the `await_event` of a
                # wait that timed out, which would shift the numbering of later waits with the same `name`.
                step_name=f'{step_name}.event.{event_key}',
                timeout=None if timeout is None else math.ceil(timeout.total_seconds()),
            )
        except AbsurdTimeoutError:
            await task_ctx.complete_step(timed_out, True)
            raise no_resolution from None
        try:
            outcome = _event_adapter.validate_python(event)
        except ValidationError:
            raise ExternalEventError(
                'The event emitted to resolve the wait was not emitted by `resolve_external_event` or '
                '`fail_external_event`.'
            ) from None
        if 'error' in outcome:
            raise ExternalEventError(outcome['error'])
        return outcome['payload']


async def resolve_external_event(client: AsyncAbsurd, token: str, payload: object) -> None:
    """End a wait for an external event in an Absurd task with `payload`.

    The token is the one a [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]
    in a task running an agent with `AbsurdDurability` handed to its `ask`, such as the handler of
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]. It names the task's
    queue, on which this emits the wait's event with the payload, waking the task. Call it from
    anywhere with a client for the Absurd database, such as the endpoint your approval UI posts to.

    `payload` is converted to its JSON form, as it would be in process. The first resolution ends the
    wait: Absurd keeps the first event emitted under a name, so resolving the token again, or after the
    wait timed out, has no effect.

    Args:
        client: An Absurd client for the database the task's queue is in; its own queue doesn't matter.
        token: The resume token `ask` received.
        payload: The answer, such as the JSON form of `DeferredToolResults` for `HandleDeferredToolCalls`.

    Raises:
        UserError: The token was not handed out by an Absurd task, or `payload` can't be converted to JSON.
    """
    queue_name, event_key = _parse_token(token)
    await client.emit_event(f'{_EVENT_PREFIX}{event_key}', {'payload': _to_json(payload)}, queue_name=queue_name)


async def fail_external_event(client: AsyncAbsurd, token: str, reason: str) -> None:
    """End a wait for an external event in an Absurd task without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Args:
        client: An Absurd client for the database the task's queue is in; its own queue doesn't matter.
        token: The resume token `ask` received.
        reason: Why no answer is coming, which the wait's `ExternalEventError` carries.

    Raises:
        UserError: The token was not handed out by an Absurd task.
    """
    queue_name, event_key = _parse_token(token)
    await client.emit_event(f'{_EVENT_PREFIX}{event_key}', {'error': reason}, queue_name=queue_name)


def _parse_token(token: str) -> tuple[str, str]:
    """The queue name and event key a token names."""
    queue_name, _, event_key = token.rpartition(':')
    if not queue_name or not _EVENT_KEY.fullmatch(event_key):
        raise UserError('The token was not handed out by a wait for an external event in an Absurd task.')
    return queue_name, event_key
