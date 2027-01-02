"""Which errors `is_non_retryable` counts, without any durable engine installed.

These are unit tests of the predicate every engine's retry decision calls: no model request is involved, so there is
nothing to record. `tests/harness/test_durable_non_retryable_errors.py` drives each engine with the errors listed
here, so `test_every_non_retryable_error_is_covered` also checks that those engine tests cover every listed class.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic.errors import PydanticUserError

from pydantic_ai._unsupported_settings import raise_warnings, warn_unsupported_settings
from pydantic_ai.durable_exec import NON_RETRYABLE_ERRORS, is_non_retryable
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelHTTPError,
    SuspendedResponseExpired,
    UnexpectedModelBehavior,
    UnsupportedSettingWarning,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.workspaces import (
    WorkspaceAccessError,
    WorkspaceGoneError,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

LISTED_ERRORS: list[Callable[[], Exception]] = [
    lambda: UserError('misconfigured'),
    lambda: PydanticUserError('bad schema', code=None),
    lambda: UnexpectedModelBehavior('bad response'),
    lambda: UsageLimitExceeded('over the limit'),
    lambda: SuspendedResponseExpired('expired'),
    lambda: WorkspaceTimeoutError('slow'),
    lambda: WorkspaceOutputLimitError('loud', limit=1),
    lambda: WorkspaceReadOnlyError('read-only'),
    lambda: WorkspaceUnavailableError('gone'),
]
"""One error of each class in `NON_RETRYABLE_ERRORS`."""
ERRORS: list[Callable[[], Exception]] = [
    *LISTED_ERRORS,
    lambda: WorkspaceGoneError('confirmed gone'),
    lambda: WorkspaceAccessError('refused credentials'),
    # Every model in the chain failed with an error a retry can't fix, so a retry runs the chain to the same end.
    lambda: FallbackExceptionGroup('all models failed', [UserError('misconfigured'), UsageLimitExceeded('over')]),
]
"""Every kind of error each engine fails once, which `is_non_retryable` counts."""


def test_every_non_retryable_error_is_covered() -> None:
    assert {type(make()) for make in LISTED_ERRORS} == set(NON_RETRYABLE_ERRORS)
    assert all(is_non_retryable(make()) for make in ERRORS)
    assert not is_non_retryable(RuntimeError('transient'))


def rate_limited() -> ModelHTTPError:
    return ModelHTTPError(429, 'model', 'rate limited')


def test_fallback_exception_group_is_non_retryable_only_when_every_error_in_it_is() -> None:
    """A chain that ran into a rate limit or an outage may succeed on another attempt, so it's still retried."""
    assert FallbackExceptionGroup not in NON_RETRYABLE_ERRORS
    assert not is_non_retryable(FallbackExceptionGroup('all models failed', [UserError('bad'), rate_limited()]))
    assert not is_non_retryable(FallbackExceptionGroup('all models failed', [rate_limited()]))
    assert is_non_retryable(FallbackExceptionGroup('all models failed', [UserError('bad'), UsageLimitExceeded('over')]))


def unsupported_setting_warning() -> UnsupportedSettingWarning:
    """The warning a model raises, rather than emits, for a `fallback_on` that names `UnsupportedSettingWarning`."""
    with pytest.raises(UnsupportedSettingWarning) as raised:
        with raise_warnings():
            warn_unsupported_settings('m', {'stop_sequences': ['x']}, {'stop_sequences'}, has_function_tools=False)
    return raised.value


def test_unsupported_setting_warning_is_non_retryable_only_when_raised_for_fallback() -> None:
    """Another attempt at the same model raises it again; one a warnings filter turned into an error is retried."""
    assert is_non_retryable(unsupported_setting_warning())
    assert not is_non_retryable(UnsupportedSettingWarning('filtered'))
    assert is_non_retryable(FallbackExceptionGroup('all models failed', [unsupported_setting_warning()]))
