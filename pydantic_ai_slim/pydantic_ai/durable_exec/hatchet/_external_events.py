"""Wait for external events inside a Hatchet durable task: a child task calls `ask`, and a Hatchet event resolves the token.

The token names the durable task run and the wait's position in it, so whoever resolves it pushes a Hatchet
event scoped to that token, which the durable task waits for with `DurableContext.aio_wait_for`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from weakref import WeakKeyDictionary

from hatchet_sdk import DurableContext, Hatchet
from hatchet_sdk.conditions import SleepCondition, UserEventCondition, or_
from hatchet_sdk.context.context import EventWaitResult, OrGroupResult
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _OperationAsk,  # pyright: ignore[reportPrivateUsage]
    _to_json,  # pyright: ignore[reportPrivateUsage]
)

from ._clock import advance_durable_clock

_EVENT_KEY = 'pydantic_ai:external_event'
"""The key of the Hatchet event that resolves a wait, scoped to the wait's token."""

_TOKEN = re.compile(r'.+:[0-9]+')
"""A token: the durable task run's ID, and the number of the wait in that run."""

_wait_counts: WeakKeyDictionary[DurableContext, int] = WeakKeyDictionary()
"""How many waits each durable task has started, which tells their tokens apart. A replay waits in the same order."""


@with_config(ConfigDict(extra='forbid'))
class _Resolution(TypedDict):
    """What `resolve_external_event` pushes to the durable task."""

    payload: JsonValue


@with_config(ConfigDict(extra='forbid'))
class _Failure(TypedDict):
    """What `fail_external_event` pushes to the durable task."""

    error: str


_event_adapter: TypeAdapter[_Resolution | _Failure] = TypeAdapter(_Resolution | _Failure)
"""Accepts only those two payloads, so another event pushed with the key and scope doesn't resolve the wait with nothing."""


@dataclass
class HatchetExternalEventWaiter(ExternalEventWaiter):
    """Waits for an external event in a Hatchet durable task.

    `ask` runs in a child task, which the durable task's event log records, so a replay doesn't call it again.
    Unless it answers, the durable task waits with `DurableContext.aio_wait_for` for the event
    `resolve_external_event` or `fail_external_event` pushes, or for the timeout. Hatchet evicts a durable task
    that waits long, and runs it again from its event log once the event arrives.
    """

    durable_context: Callable[[], DurableContext]
    """The durable task the wait runs in, which the capability reads from the Hatchet client's current context."""

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        # Only a capability's durable operation runs as a child task: any other `ask` is a closure over the live run.
        if not isinstance(ask, _OperationAsk):
            raise UserError(
                "On Hatchet, `wait_for_external_event()` only takes an `ask` that is a capability's "
                '`@durable_operation` method, as `HandleDeferredToolCalls` and `AskUser` pass one, because `ask` '
                'runs as a child task that the durable task records, which can run on another worker.'
            )
        ctx = self.durable_context()
        index = _wait_counts.get(ctx, 0)
        _wait_counts[ctx] = index + 1
        token = f'{ctx.task_run_id}:{index}'
        # Taken before `ask`, so an event pushed while `ask` runs, or before the durable task waits, still counts.
        since = await ctx.aio_now()
        answer = await ask.dispatch(token)
        if answer is not None:
            return answer
        event = UserEventCondition(_EVENT_KEY, scope=token, consider_events_since=since, readable_data_key='event')
        if timeout is None:
            results = await ctx.aio_wait_for(event, label=name)
        else:
            results = await ctx.aio_wait_for(
                or_(event, SleepCondition(timeout, readable_data_key='timeout')), label=name
            )
        # The wait took time the run's clock doesn't know about, as a durable sleep does.
        advance_durable_clock(await ctx.aio_now())
        result = results[0]
        if isinstance(result, OrGroupResult):
            result = result.result
        if not isinstance(result, EventWaitResult):
            raise ExternalEventError(f'No resolution arrived within {timeout}.')
        try:
            outcome = _event_adapter.validate_python(result.payload)
        except ValidationError:
            raise ExternalEventError(
                'The event pushed to resolve the wait was not pushed by `resolve_external_event` or '
                '`fail_external_event`.'
            ) from None
        if 'error' in outcome:
            raise ExternalEventError(outcome['error'])
        return outcome['payload']


async def resolve_external_event(hatchet: Hatchet, token: str, payload: object) -> None:
    """End a wait for an external event in a Hatchet durable task with `payload`.

    The token is the one a [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]
    in a durable task running an agent with
    [`HatchetDurability`][pydantic_ai.durable_exec.hatchet.HatchetDurability] handed to its `ask`, such as the
    handler of [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]. It names the durable
    task run, which this pushes a Hatchet event scoped to the token to. Call it from anywhere with a client for the
    tenant, such as the endpoint your approval UI posts to.

    `payload` is converted to its JSON form, as it would be in process. The first resolution ends the wait. Once
    the wait ended, because it was already resolved or timed out, resolving it again has no effect.

    Args:
        hatchet: A Hatchet client for the tenant the durable task runs in.
        token: The resume token `ask` received.
        payload: The answer, such as the JSON form of `DeferredToolResults` for `HandleDeferredToolCalls`.

    Raises:
        UserError: The token was not handed out by a Hatchet durable task, or `payload` can't be converted to JSON.
    """
    _check_token(token)
    await hatchet.events.aio_push(_EVENT_KEY, {'payload': _to_json(payload)}, scope=token)


async def fail_external_event(hatchet: Hatchet, token: str, reason: str) -> None:
    """End a wait for an external event in a Hatchet durable task without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Args:
        hatchet: A Hatchet client for the tenant the durable task runs in.
        token: The resume token `ask` received.
        reason: Why no answer is coming, which the wait's `ExternalEventError` carries.

    Raises:
        UserError: The token was not handed out by a Hatchet durable task.
    """
    _check_token(token)
    await hatchet.events.aio_push(_EVENT_KEY, {'error': reason}, scope=token)


def _check_token(token: str) -> None:
    if not _TOKEN.fullmatch(token):
        raise UserError('The token was not handed out by a wait for an external event in a Hatchet durable task.')
