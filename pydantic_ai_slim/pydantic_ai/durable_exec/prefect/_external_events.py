"""Wait for external events inside a Prefect flow: a task calls `ask`, and a flow run input resolves the token.

The token names the flow run and a key for the wait, so whoever resolves it creates a flow run input under a key
of the wait's own, which the flow polls for. Prefect stores flow run inputs in its API database, so an answer sent
while the flow's process is down is waiting for the retried flow when it gets there.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from json import loads
from uuid import UUID, uuid4

from anyio import sleep
from prefect import task
from prefect.client.schemas.objects import FlowRunInput
from prefect.context import FlowRunContext
from prefect.exceptions import PrefectHTTPStatusError
from prefect.input.actions import acreate_flow_run_input, afilter_flow_run_input
from pydantic import ConfigDict, JsonValue, TypeAdapter, with_config
from typing_extensions import TypedDict

from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._utils import now_utc
from pydantic_ai.exceptions import UserError
from pydantic_ai.external_events import (
    ExternalEventError,
    ExternalEventWaiter,
    _to_json,  # pyright: ignore[reportPrivateUsage]
)

from ._sequence import next_flow_sequence
from ._types import default_task_config

_KEY_PREFIX = 'pydantic-ai-external-event-'
"""Prefixes the event key in the key of the flow run input that resolves a wait. Prefect keys allow only letters, digits, dashes and underscores."""

_EVENT_KEY = re.compile(r'[0-9a-f]{32}')
"""An event key: the hex form of a UUID a task draws for each wait, so no two waits share one.

It is unique, not secret: the flow's task results record it.
"""

_POLL_INTERVAL_SECONDS = 2.0
"""How often the flow looks for the flow run input that resolves its wait."""


@with_config(ConfigDict(extra='forbid'))
class _Resolution(TypedDict):
    """What `resolve_external_event` stores as the flow run input."""

    payload: JsonValue


@with_config(ConfigDict(extra='forbid'))
class _Failure(TypedDict):
    """What `fail_external_event` stores as the flow run input."""

    error: str


_input_adapter: TypeAdapter[_Resolution | _Failure] = TypeAdapter(_Resolution | _Failure)
"""Accepts only those two values: any other JSON, such as the `DeferredToolResults` JSON stored with a plain
`create_flow_run_input` under the wait's key, fails validation instead of resolving the wait with nothing."""


@dataclass
class PrefectExternalEventWaiter(ExternalEventWaiter):
    """Waits for an external event in a Prefect flow.

    A task draws the wait's event key and its deadline, and another calls `ask` with the token. Unless `ask`
    answers, a third polls for the flow run input `resolve_external_event` or `fail_external_event` creates,
    until the deadline, and caches what it found. A retried flow run gets all three from its cached tasks.
    """

    agent_name: str

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        context = FlowRunContext.get()
        assert context is not None and context.flow_run is not None, 'the waiter is installed only in flow code'
        flow_run_id = context.flow_run.id
        run = get_current_run_context()
        assert run is not None and run.run_id is not None, 'a wait is made inside an agent run'
        # Scoped to the run, whose ID is stable across retries, so waits that reach this point in a different
        # order on retry, in concurrent runs, still find their own cached tasks.
        sequence_key = f'pydantic_ai:external_event:{self.agent_name}:{len(run.run_id)}:{run.run_id}:{name}'
        ordinal = next_flow_sequence(context, sequence_key)
        task_name = f'{self.agent_name}__external_event.{name}'

        @task
        async def draw_event_key(sequence_key: str, ordinal: int) -> tuple[str, datetime | None]:
            return uuid4().hex, None if timeout is None else now_utc() + timeout

        event_key, deadline = await draw_event_key.with_options(name=task_name, **default_task_config)(
            sequence_key, ordinal
        )
        token = f'{flow_run_id}:{event_key}'

        @task
        async def call_ask(sequence_key: str, ordinal: int) -> JsonValue:
            return await ask(token)

        answer = await call_ask.with_options(name=f'{task_name}.ask', **default_task_config)(sequence_key, ordinal)
        if answer is not None:
            return answer

        @task
        async def receive(sequence_key: str, ordinal: int) -> _Resolution | _Failure | None:
            return await _poll(flow_run_id, event_key, deadline)

        # Cached like the others: a retried flow reuses the outcome the first attempt acted on, so an answer that
        # arrives after the wait timed out can't turn that attempt's denial into an approval.
        outcome = await receive.with_options(name=f'{task_name}.receive', **default_task_config)(sequence_key, ordinal)
        if outcome is None:
            raise ExternalEventError(f'No resolution arrived within {timeout}.')
        if 'error' in outcome:
            raise ExternalEventError(outcome['error'])
        return outcome['payload']


async def _poll(flow_run_id: UUID, event_key: str, deadline: datetime | None) -> _Resolution | _Failure | None:
    """The outcome stored under the wait's key, or `None` when `deadline` passes without one."""
    key = f'{_KEY_PREFIX}{event_key}'
    while True:
        stored = await _read(flow_run_id, key)
        # An input created after the deadline came too late, even when this poll only starts after it, as it does
        # in a flow retried after its process died mid-wait.
        # Prefect types `created` with its own datetime alias, which the type checker can't resolve.
        created: datetime | None = getattr(stored, 'created', None)
        if created is not None and deadline is not None and created > deadline:
            return None
        if stored is not None:
            try:
                return _input_adapter.validate_python(loads(stored.value))
            except ValueError:
                return {
                    'error': 'The flow run input stored to resolve the wait was not stored by '
                    '`resolve_external_event` or `fail_external_event`.'
                }
        if deadline is None:
            await sleep(_POLL_INTERVAL_SECONDS)
            continue
        remaining = (deadline - now_utc()).total_seconds()
        if remaining <= 0:
            return None
        await sleep(min(_POLL_INTERVAL_SECONDS, remaining))


async def _read(flow_run_id: UUID, key: str) -> FlowRunInput | None:
    """The flow run input stored under exactly `key`.

    Prefect filters inputs by key prefix, so an input whose key only starts with `key` is skipped rather than
    taken as the outcome or left to hide the input under `key` itself.
    """
    skipped: set[str] = set()
    while stored := await afilter_flow_run_input(
        key_prefix=key, limit=1, exclude_keys=skipped, flow_run_id=flow_run_id
    ):
        if stored[0].key == key:
            return stored[0]
        skipped.add(stored[0].key)
    return None


async def resolve_external_event(token: str, payload: object) -> None:
    """End a wait for an external event in a Prefect flow with `payload`.

    The token is the one a [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]
    in a flow running an agent with [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability]
    handed to its `ask`, such as the handler of
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]. It names the flow run,
    which this creates a flow run input for, under a key of the wait's own. Call it from the endpoint your
    approval UI posts to, in any process with access to the Prefect API the flow run uses. Whoever holds the
    token decides the pending calls, so authorize the approver in your endpoint before calling this.

    `payload` is converted to its JSON form, as it would be in process. The first resolution ends the wait.
    Once the wait ended, because it was already resolved or timed out, resolving it again has no effect.

    Args:
        token: The resume token `ask` received.
        payload: The answer, such as the JSON form of `DeferredToolResults` for `HandleDeferredToolCalls`.

    Raises:
        UserError: The token was not handed out by a Prefect flow, or `payload` can't be converted to JSON.
    """
    flow_run_id, event_key = _parse_token(token)
    await _store(flow_run_id, event_key, {'payload': _to_json(payload)})


async def fail_external_event(token: str, reason: str) -> None:
    """End a wait for an external event in a Prefect flow without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Args:
        token: The resume token `ask` received.
        reason: Why no answer is coming, which the wait's `ExternalEventError` carries.

    Raises:
        UserError: The token was not handed out by a Prefect flow.
    """
    flow_run_id, event_key = _parse_token(token)
    await _store(flow_run_id, event_key, {'error': reason})


async def _store(flow_run_id: UUID, event_key: str, outcome: _Resolution | _Failure) -> None:
    try:
        await acreate_flow_run_input(key=f'{_KEY_PREFIX}{event_key}', value=outcome, flow_run_id=flow_run_id)
    except PrefectHTTPStatusError as error:
        # Prefect keeps one input per key, so the first outcome wins and a later one changes nothing.
        if error.response.status_code != 409:
            raise


def _parse_token(token: str) -> tuple[UUID, str]:
    """The flow run ID and event key a token names."""
    flow_run_id, _, event_key = token.rpartition(':')
    try:
        parsed = UUID(flow_run_id)
    except ValueError:
        parsed = None
    if parsed is None or not _EVENT_KEY.fullmatch(event_key):
        raise UserError('The token was not handed out by a wait for an external event in a Prefect flow.')
    return parsed, event_key
