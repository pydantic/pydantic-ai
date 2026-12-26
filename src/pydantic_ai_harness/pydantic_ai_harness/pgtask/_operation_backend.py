from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any

from pydantic import ValidationError

from pydantic_ai.durable_exec import (
    JSON_CODEC,
    DurabilityCodec,
    DurableOperationId,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    ToolsetCallToolId,
)

from .._non_retryable import journaling_model_errors, step_recording_non_retryable
from .._replay_divergence import step_checking_args, tool_args_digest
from .._retry_after import (
    MINIMUM_RETRY_AFTER_CAP,
    MODEL_OPERATION_IDS,
    Step,
    step_waiting_retry_after,
    waits_before_attempt,
)
from ._context import current_task_steps

# pgtask steps take no per-operation options.
_NO_CONFIG = RoleBasedOperationConfig[None](model=None, event=None, capability=None, tool=None)


class CheckpointDecodeError(RuntimeError):
    """A step's checkpoint does not decode as what the step returns now."""


class PGTaskCodec(DurabilityCodec):
    """JSON, failing the run when a checkpoint does not decode.

    A tool's checkpoint is decoded inside the tool call, where a `ValidationError` reads as bad model
    arguments: the model would be asked to retry, and the retry would run the tool again. Raising
    another error type keeps the side effect from repeating.
    """

    def dump(self, tp: Any, value: Any) -> Any:
        return JSON_CODEC.dump(tp, value)

    def load(self, tp: Any, payload: Any) -> Any:
        try:
            return JSON_CODEC.load(tp, payload)
        except ValidationError as exc:
            raise CheckpointDecodeError(f'A pgtask checkpoint could not be decoded: {exc}') from exc


class PGTaskOperationBackend(JournalCallableOperationBackend[None]):
    """Runs each durable operation as one `task.step(...)` checkpoint."""

    _receives_args_as_sent = True

    def __init__(self, *, agent_name: str, default_model_id: str | None) -> None:
        super().__init__(agent_name=agent_name, default_model_id=default_model_id, config=_NO_CONFIG)

    def execution_attempt(self) -> int:
        steps = current_task_steps()
        # Durable capabilities only wrap model requests inside a task.
        if steps is None:  # pragma: no cover
            return 1
        # The task's attempt counts claims of the whole task (a resume after a sleep or signal is a new claim), so a
        # model step may skip numbers, and a `retry_after` wait adds to it.
        return steps.task.attempt + waits_before_attempt()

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
        steps = current_task_steps()
        assert steps is not None
        step: Step = steps.step
        model_errors = False
        if isinstance(operation_id, ToolsetCallToolId):
            step = partial(step_checking_args, step=steps.step, digest=tool_args_digest(args_as_sent))
        if isinstance(operation_id, MODEL_OPERATION_IDS):
            model_errors = journaling_model_errors()
            # The task's `retry_delay` is set where its handler is registered, out of reach here, so a wait is
            # capped at a minute. Each model request waits at most as many times as the task has attempts left
            # after the current one.
            step = partial(
                step_waiting_retry_after,
                step=steps.step,
                sleep=steps.sleep_for,
                max_waits=steps.task.max_attempts - steps.task.attempt,
                maximum=MINIMUM_RETRY_AFTER_CAP,
            )
        # pgtask retries a task, not a step, whatever the error, so a step that a retry can't fix records its failure.
        return await step_recording_non_retryable(name, body, step=step, model_errors=model_errors)
