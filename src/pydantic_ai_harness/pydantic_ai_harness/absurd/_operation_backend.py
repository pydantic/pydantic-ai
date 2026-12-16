from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any, TypeGuard

from absurd_sdk import AsyncTaskContext

from pydantic_ai._utils import is_str_dict
from pydantic_ai.durable_exec import (
    DurableOperationId,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    ToolsetCallToolId,
)
from pydantic_ai.messages import _FILE_POSITIONS_KEY  # pyright: ignore[reportPrivateUsage]

from .._durable import scoped_step_name
from .._non_retryable import (
    is_recorded_failure,
    journals_failure,
    raise_recorded_failure,
    recorded_failure,
    step_recording_non_retryable,
)
from .._replay_divergence import checked_replay, tool_args_digest, unwrapped, with_digest
from .._retry_after import (
    MINIMUM_RETRY_AFTER_CAP,
    MODEL_OPERATION_IDS,
    Step,
    step_waiting_retry_after,
    waits_before_attempt,
)
from ._context import current_async_task_context

# A tool-call checkpoint holds the raw return value, next to the call's hashed arguments. A `ToolReturn`,
# a result carrying `side_effects`, or a result holding file items (whose record a raw value can't carry) has no raw
# form, so it goes under this key.
#
# `_FILE_POSITIONS_KEY` lists where the file items of a tool result's output are, so data shaped like a file loads as
# data. A raw checkpoint holds no file items, so it loads listing none, and file-shaped data in it stays data. One an
# earlier version enveloped keeps the `content_file_digests` record it was written with, and loads by it.
_ENVELOPE_KEY = '__pydantic_ai_harness_absurd_tool_result__'
_RAW_RESULT_KINDS = frozenset({'tool_return', 'tool_content_result'})
# Control flow (`ModelRetry`, `CallDeferred`, ...) is checkpointed whole, under a key of its own, so a replay serves
# the recorded outcome instead of running the call, and its I/O, again. A tool's own return value shaped like this is
# enveloped, so it reads back as itself. One case reads back as control flow: a task in flight across this change whose
# tool returned exactly a dict under this key, stored raw before the key existed.
_CONTROL_FLOW_KEY = '__pydantic_ai_harness_absurd_control_flow__'
_CONTROL_FLOW_KINDS = frozenset(
    {'approval_required', 'call_deferred', 'model_retry', 'validation_error', 'tool_failed', 'run_cancelled'}
)
# A `ToolReturn` whose `content` holds items that aren't `UserContent` is not checkpointed, so the call runs again on replay.
# Stored under the reserved key, it could not be told apart from a raw value an earlier version stored there.
_UNCHECKPOINTED_KINDS = frozenset({'tool_return_with_raw_content'})

# Absurd steps take no per-operation options.
_NO_CONFIG = RoleBasedOperationConfig[None](model=None, event=None, capability=None, tool=None)


def _is_tool_return_object(value: object) -> bool:
    return is_str_dict(value) and value.get('kind') == 'tool-return'


def _is_envelope(stored: object) -> TypeGuard[dict[str, object]]:
    if not (is_str_dict(stored) and stored.keys() == {_ENVELOPE_KEY}):
        return False
    payload = stored[_ENVELOPE_KEY]
    return is_str_dict(payload) and payload.get('kind') in _RAW_RESULT_KINDS and 'result' in payload


def _is_control_flow(stored: object) -> TypeGuard[dict[str, object]]:
    if not (is_str_dict(stored) and stored.keys() == {_CONTROL_FLOW_KEY}):
        return False
    payload = stored[_CONTROL_FLOW_KEY]
    return is_str_dict(payload) and payload.get('kind') in _CONTROL_FLOW_KINDS


def _to_checkpoint(payload: dict[str, object]) -> object:
    """Reduce an encoded `CallToolResult` to its checkpoint: the raw return value, or the result under a reserved key."""
    if payload['kind'] in _CONTROL_FLOW_KINDS:
        return {_CONTROL_FLOW_KEY: payload}
    result = payload['result']
    # A raw value shaped like an envelope, recorded control flow or a recorded failure is enveloped too, so it reads
    # back as itself.
    if (
        _is_envelope(result)
        or _is_control_flow(result)
        or is_recorded_failure(result)
        or payload.get('side_effects') is not None
        or payload.get(_FILE_POSITIONS_KEY)
        or (payload['kind'] == 'tool_return' and _is_tool_return_object(result))
    ):
        return {_ENVELOPE_KEY: payload}
    return result


def _from_checkpoint(stored: object) -> object:
    """Rebuild the encoded `CallToolResult` for a stored checkpoint, raw or enveloped, or raise its recorded failure."""
    raise_recorded_failure(stored)
    if _is_control_flow(stored):
        return stored[_CONTROL_FLOW_KEY]
    if _is_envelope(stored):
        return stored[_ENVELOPE_KEY]
    if _is_tool_return_object(stored):
        # A raw dict whose `kind` would otherwise be decoded as a `ToolReturn`.
        return {'kind': 'tool_content_result', 'result': stored, _FILE_POSITIONS_KEY: []}
    return {'kind': 'tool_return', 'result': stored, _FILE_POSITIONS_KEY: []}


def _retry_delay_seconds(strategy: object, attempt: int) -> float:
    """The delay Absurd waits before retrying `attempt` under `strategy`, as `absurd.retry_delay_seconds` computes it."""
    if not is_str_dict(strategy):
        return 0.0
    kind = strategy.get('kind', 'none')
    if kind not in ('fixed', 'exponential'):
        return 0.0
    base = strategy.get('base_seconds')
    base_seconds = float(base) if isinstance(base, int | float) else (60.0 if kind == 'fixed' else 30.0)
    if kind == 'fixed':
        return base_seconds
    factor = strategy.get('factor')
    max_seconds = strategy.get('max_seconds')
    maximum = float(max_seconds) if isinstance(max_seconds, int | float) else 86400.0
    try:
        delay = base_seconds * (float(factor) if isinstance(factor, int | float) else 2.0) ** max(attempt - 1, 0)
    except OverflowError:  # pragma: no cover - only for a huge factor and attempt
        return maximum
    return min(delay, maximum)


def _retry_after_limits(task_ctx: AsyncTaskContext) -> tuple[int | None, float]:
    """How many `retry_after` waits a model step gets, the task's remaining attempts, and how long each can be.

    A wait is capped at the delay the task's `RetryStrategy` would wait before its next attempt, or at a minute,
    whichever is longer, so a `retry_after` never makes the retry come sooner than the strategy would.
    """
    # Absurd has no public accessor for the claimed task's attempt and retry strategy.
    task = task_ctx._task  # pyright: ignore[reportPrivateUsage]
    max_attempts = task['max_attempts']
    attempt = task['attempt']
    return (
        max_attempts - attempt if max_attempts is not None else None,
        max(_retry_delay_seconds(task['retry_strategy'], attempt), MINIMUM_RETRY_AFTER_CAP),
    )


class AbsurdOperationBackend(JournalCallableOperationBackend[None]):
    _receives_args_as_sent = True

    def __init__(self, *, agent_name: str, default_model_id: str | None) -> None:
        super().__init__(agent_name=agent_name, default_model_id=default_model_id, config=_NO_CONFIG)

    def execution_attempt(self) -> int:
        task_ctx = current_async_task_context()
        # Durable capabilities only wrap model requests inside a task.
        if task_ctx is None:  # pragma: no cover
            return 1
        # Absurd has no public accessor for the claimed task's attempt. It counts attempts of the whole task (a durable
        # sleep keeps the attempt), so a model step may skip numbers, and a `retry_after` wait adds to it.
        attempt = task_ctx._task['attempt']  # pyright: ignore[reportPrivateUsage]
        return attempt + waits_before_attempt()

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
        args_as_sent: Mapping[str, Any] | None = None,
    ) -> object:
        del cache_key, config
        name = scoped_step_name(name)
        task_ctx = current_async_task_context()
        assert task_ctx is not None
        # Absurd retries a task, not a step, whatever the error, so a step that a retry can't fix records its failure.
        if isinstance(operation_id, MODEL_OPERATION_IDS):
            max_waits, maximum = _retry_after_limits(task_ctx)
            step: Step = partial(
                step_waiting_retry_after,
                step=task_ctx.step,
                sleep=task_ctx.sleep_for,
                max_waits=max_waits,
                maximum=maximum,
            )
            return await step_recording_non_retryable(name, body, step=step)
        if not isinstance(operation_id, ToolsetCallToolId):
            return await step_recording_non_retryable(name, body, step=task_ctx.step)

        digest = tool_args_digest(args_as_sent)

        handle = await task_ctx.begin_step(name)
        if handle.done:
            return _from_checkpoint(checked_replay(name, digest, handle.state))
        try:
            payload = await body()
        except Exception as error:
            if not journals_failure(error):
                raise
            await task_ctx.complete_step(handle, with_digest(digest, recorded_failure(error)))
            raise
        assert is_str_dict(payload)
        kind = payload.get('kind')
        if kind in _UNCHECKPOINTED_KINDS:
            return payload
        # Fail on a result kind this backend doesn't know, rather than silently not checkpointing it.
        assert kind in _RAW_RESULT_KINDS | _CONTROL_FLOW_KINDS, kind
        return _from_checkpoint(
            unwrapped(await task_ctx.complete_step(handle, with_digest(digest, _to_checkpoint(payload))))
        )
