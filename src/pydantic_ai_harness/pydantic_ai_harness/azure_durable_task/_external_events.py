"""Wait for external events inside an Azure Durable Task orchestration: an activity calls `ask`, and an event resolves the token.

The token names the orchestration instance and a key for the wait, so whoever resolves it raises an event of the
wait's own on that instance, which the orchestration waits for with `OrchestrationContext.wait_for_external_event`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

import anyio
from durabletask.client import AsyncTaskHubGrpcClient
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

from ._bridge import current_loop

_EVENT_PREFIX = 'pydantic_ai__external_event:'
"""Prefixes the event key in the name of the event that resolves a wait."""

_EVENT_KEY = re.compile(r'[0-9a-f]{32}')
"""An event key: the hex form of a UUID the orchestration draws for each wait, so no two waits in it share one.

It is unique, not secret: the orchestration draws it from its replay-safe UUID source, and the history records it.
"""


@with_config(ConfigDict(extra='forbid'))
class _Resolution(TypedDict):
    """What `resolve_external_event` raises for the orchestration."""

    payload: JsonValue


@with_config(ConfigDict(extra='forbid'))
class _Failure(TypedDict):
    """What `fail_external_event` raises for the orchestration."""

    error: str


_event_adapter: TypeAdapter[_Resolution | _Failure] = TypeAdapter(_Resolution | _Failure)
"""Accepts only those two payloads: any other event data, such as the `DeferredToolResults` JSON raised with a plain
`raise_orchestration_event`, fails validation instead of resolving the wait with nothing."""


@dataclass
class AzureDurableTaskExternalEventWaiter(ExternalEventWaiter):
    """Waits for an external event in an Azure Durable Task orchestration.

    `ask` runs as the capability's own activity, so the history records its result and a replay doesn't call it
    again. Unless it answers, the orchestration waits with `OrchestrationContext.wait_for_external_event` for the
    event `resolve_external_event` or `fail_external_event` raises, bounded by a durable timer when there is a
    timeout. The SDK buffers an event raised before the orchestration waits for it.
    """

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        loop = current_loop()
        assert loop is not None, 'the waiter is installed only in an orchestration'
        if not isinstance(ask, _OperationAsk):
            raise UserError(
                'Waiting for an external event in an Azure Durable Task orchestration needs `ask` to be a durable '
                'operation, such as the answerer of `AskUser` or the handler of a `HandleDeferredToolCalls` with an '
                '`id`: orchestrator code cannot do I/O, so a plain callable would have nowhere to run.'
            )
        context = loop.context
        event_key = UUID(context.new_uuid()).hex
        token = f'{context.instance_id}:{event_key}'
        answer = await ask.dispatch(token)
        if answer is not None:
            return answer
        event_task = context.wait_for_external_event(f'{_EVENT_PREFIX}{event_key}')
        # An event that already arrived while `ask` ran settled the wait: there's nothing to announce. Every
        # history recorded with this waiter announces, so replays dispatch the same units in the same order.
        if not event_task.is_complete:
            await _before_park(token)
        try:
            with anyio.fail_after(None if timeout is None else timeout.total_seconds()):
                event: object = await loop.wait(event_task)
        except TimeoutError:
            raise ExternalEventError(f'No resolution arrived within {timeout}.') from None
        finally:
            # A wait that timed out must not take an event raised after it.
            event_task.cancel()
        try:
            outcome = _event_adapter.validate_python(event)
        except ValidationError:
            raise ExternalEventError(
                'The event raised to resolve the wait was not raised by `resolve_external_event` or '
                '`fail_external_event`.'
            ) from None
        if 'error' in outcome:
            raise ExternalEventError(outcome['error'])
        return outcome['payload']


async def resolve_external_event(client: AsyncTaskHubGrpcClient, token: str, payload: object) -> None:
    """End a wait for an external event in an Azure Durable Task orchestration with `payload`.

    The token is the one a [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]
    in an orchestration running an agent with `AzureDurableTaskDurability` handed to its `ask`, such as the
    handler of [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]. It names the
    orchestration instance, which this raises an event on with the payload. Call it from anywhere with a client
    for the task hub, such as the endpoint your approval UI posts to.

    `payload` is converted to its JSON form, as it would be in process. The first resolution ends the wait: a
    later one, or one after the wait timed out, has no effect.

    Args:
        client: An async client for the task hub the orchestration runs in.
        token: The resume token `ask` received.
        payload: The answer, such as the JSON form of `DeferredToolResults` for `HandleDeferredToolCalls`.

    Raises:
        UserError: The token was not handed out by an Azure Durable Task orchestration, or `payload` can't be
            converted to JSON.
    """
    instance_id, event_key = _parse_token(token)
    await client.raise_orchestration_event(
        instance_id, f'{_EVENT_PREFIX}{event_key}', data={'payload': _to_json(payload)}
    )


async def fail_external_event(client: AsyncTaskHubGrpcClient, token: str, reason: str) -> None:
    """End a wait for an external event in an Azure Durable Task orchestration without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Args:
        client: An async client for the task hub the orchestration runs in.
        token: The resume token `ask` received.
        reason: Why no answer is coming, which the wait's `ExternalEventError` carries.

    Raises:
        UserError: The token was not handed out by an Azure Durable Task orchestration.
    """
    instance_id, event_key = _parse_token(token)
    await client.raise_orchestration_event(instance_id, f'{_EVENT_PREFIX}{event_key}', data={'error': reason})


def _parse_token(token: str) -> tuple[str, str]:
    """The orchestration instance ID and event key a token names."""
    instance_id, _, event_key = token.rpartition(':')
    if not instance_id or not _EVENT_KEY.fullmatch(event_key):
        raise UserError(
            'The token was not handed out by a wait for an external event in an Azure Durable Task orchestration.'
        )
    return instance_id, event_key
