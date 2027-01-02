"""Wait for external events inside a Hatchet durable task: a child task calls `ask`, and a Hatchet event resolves the token.

The token names the durable task run and a key a child task draws for the wait, so whoever resolves it pushes a
Hatchet event scoped to that token, which the durable task waits for with `DurableContext.aio_wait_for`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from hatchet_sdk import Context, DurableContext, Hatchet, Standalone
from hatchet_sdk.conditions import SleepCondition, UserEventCondition, or_
from hatchet_sdk.context.context import EventWaitResult, OrGroupResult
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _before_park,  # pyright: ignore[reportPrivateUsage]
    _OperationAsk,  # pyright: ignore[reportPrivateUsage]
    _to_json,  # pyright: ignore[reportPrivateUsage]
)

from ._clock import advance_durable_clock
from ._operation_backend import HatchetTaskConfig, TaskOutput, hatchet_task_name, register_task
from ._transports import TaskInput

_EVENT_KEY = 'pydantic_ai:external_event'
"""The key of the Hatchet event that resolves a wait, scoped to the wait's token."""

_TOKEN = re.compile(r'.+:[0-9a-f]{32}')
"""A token: the durable task run's ID, and the random key drawn for the wait."""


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

    A child task draws the token's key and another runs `ask`; the durable task's event log records both, so a
    replay gets the same token and doesn't call `ask` again.
    Unless it answers, the durable task waits with `DurableContext.aio_wait_for` for the event
    `resolve_external_event` or `fail_external_event` pushes, or for the timeout. Hatchet evicts a durable task
    that waits long, and runs it again from its event log once the event arrives.
    """

    durable_context: Callable[[], DurableContext]
    """The durable task the wait runs in, which the capability reads from the Hatchet client's current context."""

    draw_key: Callable[[], Awaitable[TaskOutput]]
    """Runs the agent's `event_key_task` as a child task."""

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
                '`@durable_operation` method, as `AskUser` and a `HandleDeferredToolCalls` given an `id` pass, '
                'because `ask` runs as a child task that the durable task records, which can run on another worker.'
            )
        ctx = self.durable_context()
        # A random key, so a wait's token can't be worked out from the run's ID or another wait's token.
        key = await self.draw_key()
        advance_durable_clock(key.completed_at)
        token = f'{ctx.task_run_id}:{key.payload}'
        # Taken before `ask`, so an event pushed while `ask` runs, or before the durable task waits, still counts.
        since = await ctx.aio_now()
        answer = await ask.dispatch(token)
        if answer is not None:
            return answer
        # Every history recorded with this waiter announces, so a replay dispatches the same units in the same order.
        await _before_park(token)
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


def event_key_task(hatchet: Hatchet, agent_name: str, config: HatchetTaskConfig) -> Standalone[TaskInput, TaskOutput]:
    """Register the task each of the agent's waits draws its token's key from, with the capability's task options."""

    async def draw_event_key(input: TaskInput, ctx: Context) -> TaskOutput:
        return TaskOutput(payload=uuid4().hex, completed_at=datetime.now(UTC))

    return register_task(hatchet, hatchet_task_name(f'{agent_name}__external_event.draw_key'), draw_event_key, config)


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
