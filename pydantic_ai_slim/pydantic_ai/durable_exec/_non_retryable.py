"""The errors a durable engine's retry can't fix, shared by every engine's retry policy."""

from __future__ import annotations

from pydantic.errors import PydanticUserError

from ..exceptions import (
    FallbackExceptionGroup,
    SuspendedResponseExpired,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from ..workspaces import (
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

__all__ = ('NON_RETRYABLE_ERRORS', 'is_non_retryable')

NON_RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    UserError,
    PydanticUserError,
    UnexpectedModelBehavior,
    # Every model in the fallback chain already failed; a retry runs the whole chain again.
    FallbackExceptionGroup,
    # Every attempt of a durable unit checks the limit against the usage it was started with.
    UsageLimitExceeded,
    # Every attempt looks up the same suspended job, which the provider no longer has.
    SuspendedResponseExpired,
    # A retry cannot fix a workspace timeout, output flood, read-only refusal, or lost environment;
    # restarting a command could repeat its already-completed side effects.
    WorkspaceTimeoutError,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceUnavailableError,
)
"""The errors a retry of a durable unit can't fix, subclasses included.

A unit that fails with one of these fails the same way on every attempt, so every durable engine fails it once
instead of retrying it: Temporal names them in each activity's retry policy, and other engines check
[`is_non_retryable`][pydantic_ai.durable_exec.is_non_retryable] where they decide whether to retry.
"""


def is_non_retryable(error: BaseException) -> bool:
    """Whether a durable unit that failed with `error` should fail without being retried.

    A durable engine calls this where it decides whether to retry a failed unit, such as a step's retry predicate,
    and fails the unit once when it returns `True`: `error` is, or subclasses, one of
    [`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS], which fail the same way on every attempt.

    Args:
        error: The exception the durable unit failed with.
    """
    return isinstance(error, NON_RETRYABLE_ERRORS)
