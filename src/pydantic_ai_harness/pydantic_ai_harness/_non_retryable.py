"""Carry a durable unit's non-retryable failure as data, for engines that can't be told not to retry it.

A unit that fails with an error a retry can't fix ([`is_non_retryable`][pydantic_ai.durable_exec.is_non_retryable])
fails the same way on every attempt. Where the engine's retry policy can't be told to skip an error type, the unit
returns the failure as its result instead of raising it, so the engine records a completed unit and doesn't retry
it, and the caller raises it again from the record:

- Azure Durable Task and Render Workflows run the unit in an activity or child task run, whose retry policy retries
  every failure, and the orchestration or parent task raises the recorded error.
- Absurd and pgtask retry a whole task rather than one step, whatever the error, so the step journals the failure:
  the attempt that ran the step fails with the error itself, and each attempt of the retried task replays the
  recorded failure rather than running the step, say a tool that raised `UsageLimitExceeded`, again. The task still
  fails on every remaining attempt. Only an error that rebuilds as its own class is journaled (see
  `journals_failure`), as workflow code that caught it on the first attempt, like `ModelFallback` catching a
  `ContentFilterError`, must catch it again on a replay. The journaled failure keeps what the step's body enqueued
  and emitted before it raised, so a replay delivers them as the first attempt did.

On Absurd and pgtask, a run with `RetryOnModelErrors` also journals each model request that failed with a model error
that can be rebuilt, retryable or not (see `retrying_model_errors`): a replay then raises it without sending the request
again, so the capability counts each request once.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeGuard

from pydantic import ValidationError

from pydantic_ai._utils import is_str_dict
from pydantic_ai.durable_exec import NON_RETRYABLE_ERRORS
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY
from pydantic_ai.exceptions import (
    ModelAPIError,
    SuspendedResponseExpired,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.workspaces import WorkspaceReadOnlyError, WorkspaceTimeoutError, WorkspaceUnavailableError

from ._model_errors import model_error_record, rebuild_model_error
from ._retry_after import Step

__all__ = (
    'failure_record',
    'is_recorded_failure',
    'journaling_model_errors',
    'journals_failure',
    'raise_recorded_failure',
    'rebuild_failure',
    'recorded_failure',
    'retrying_model_errors',
    'step_recording_non_retryable',
)

_FAILURE_KEY = '__pydantic_ai_harness_non_retryable__'

_SIDE_EFFECTS_KEY = 'side_effects'
"""The key of a journaled failure's record that keeps what the step's body enqueued and emitted before it raised."""

_MODEL_ERROR_KEY = '__pydantic_ai_harness_model_error__'
"""The key of a journaled model error, the `model_error_record` of a failed model request."""

_retrying_model_errors: ContextVar[bool] = ContextVar('pydantic_ai_harness.non_retryable.retrying_model_errors')

_BUILT_FROM_MESSAGE: dict[str, Callable[[str], Exception]] = {
    error_type.__name__: error_type
    for error_type in (
        UserError,
        UnexpectedModelBehavior,
        UsageLimitExceeded,
        SuspendedResponseExpired,
        WorkspaceTimeoutError,
        WorkspaceReadOnlyError,
        WorkspaceUnavailableError,
    )
}
"""The non-retryable error classes rebuilt from the recorded message alone."""


@contextmanager
def retrying_model_errors(retrying: bool) -> Generator[None]:
    """Set whether the run going retries failed model requests itself, with `RetryOnModelErrors`."""
    token = _retrying_model_errors.set(retrying)
    try:
        yield
    finally:
        _retrying_model_errors.reset(token)


def journaling_model_errors() -> bool:
    """Whether a model step journals the model error it fails with.

    It does when the run retries failed requests itself: a replay must then fail as the request did, rather than send
    it again, so that `RetryOnModelErrors` counts each request once across the whole task.
    """
    return _retrying_model_errors.get(False)


def failure_record(error: Exception) -> dict[str, str]:
    """The JSON record of the non-retryable `error`: its message, and its class or the listed class it subclasses.

    An error [`is_non_retryable`][pydantic_ai.durable_exec.is_non_retryable] counts without its class being listed,
    like a `FallbackExceptionGroup` whose every error is non-retryable, is recorded with its own class.
    """
    error_type = next((cls for cls in type(error).__mro__ if cls in NON_RETRYABLE_ERRORS), type(error))
    return {'type': error_type.__name__, 'message': str(error)}


def rebuild_failure(record: Mapping[str, object]) -> Exception:
    """The non-retryable error a `failure_record` recorded, rebuilt with its recorded class and message.

    A class that takes more than a message to build, like `FallbackExceptionGroup`, is rebuilt as a `UserError` that
    names it, which a retry can't fix either.
    """
    type_name, message = str(record.get('type')), str(record.get('message'))
    build = _BUILT_FROM_MESSAGE.get(type_name)
    error = build(message) if build is not None else UserError(f'{type_name}: {message}')
    if (side_effects := record.get(_SIDE_EFFECTS_KEY)) is not None:
        # What the body enqueued and emitted, as `carrying_unit_side_effects` put it on the error the step raised.
        setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, side_effects)
    return error


def journals_failure(error: Exception) -> bool:
    """Whether a step journals `error` as its result: it's non-retryable, and rebuilds as its own class.

    Any other error fails the step without a record, so a retried task runs the step again, as it would anyway.
    """
    return _BUILT_FROM_MESSAGE.get(type(error).__name__) is type(error)


def recorded_failure(error: Exception) -> dict[str, object]:
    """The journaled result a step records instead of failing with the non-retryable `error`.

    It keeps what the step's body enqueued and emitted before it raised, which the error carries: left on the error,
    as the attempt that ran the step raises it itself.
    """
    record: dict[str, object] = {**failure_record(error)}
    if (side_effects := error.__dict__.get(FAILED_UNIT_SIDE_EFFECTS_KEY)) is not None:
        record[_SIDE_EFFECTS_KEY] = side_effects
    return {_FAILURE_KEY: record}


def is_recorded_failure(value: object) -> TypeGuard[dict[str, object]]:
    """Whether a journaled step result is a recorded non-retryable failure."""
    return is_str_dict(value) and value.keys() == {_FAILURE_KEY} and is_str_dict(value[_FAILURE_KEY])


def raise_recorded_failure(value: object) -> None:
    """Raise the non-retryable error a journaled step result recorded, if it recorded one."""
    if is_recorded_failure(value):
        record = value[_FAILURE_KEY]
        assert is_str_dict(record)
        raise rebuild_failure(record)


async def step_recording_non_retryable(
    name: str, body: Callable[[], Awaitable[object]], *, step: Step, model_errors: bool = False
) -> object:
    """Run `body` as the step `name`, journaling a non-retryable failure as the step's result.

    With `model_errors`, a model error that can be rebuilt is journaled too. The attempt that runs `body` raises the
    error itself; an attempt that replays the step raises it rebuilt from the journal.
    """
    raised: list[Exception] = []

    async def attempt() -> object:
        try:
            return await body()
        except Exception as error:
            if journals_failure(error):
                result = recorded_failure(error)
            elif (
                model_errors and isinstance(error, ModelAPIError) and (record := model_error_record(error)) is not None
            ):
                result = {_MODEL_ERROR_KEY: record}
            else:
                raise
            raised.append(error)
            return result

    result = await step(name, attempt)
    if raised:
        raise raised[0]
    raise_recorded_failure(result)
    _raise_recorded_model_error(name, result)
    return result


def _raise_recorded_model_error(name: str, value: object) -> None:
    """Raise the model error the journaled result of the step `name` recorded, if it recorded one."""
    if not (is_str_dict(value) and _MODEL_ERROR_KEY in value):
        return
    try:
        error = rebuild_model_error(value[_MODEL_ERROR_KEY])
    except ValidationError:
        # Its text holds the input, which is model output: it must not become the error's text or context.
        error = None
    if error is None:
        raise UserError(
            f"The model error saved by step {name!r} can't be rebuilt by this worker, likely because another version of "
            'Pydantic AI saved it. Deploy the same version to all workers.'
        )
    raise error
