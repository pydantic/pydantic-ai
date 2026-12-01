"""Carry model errors across the activity boundary with their original type.

A model request runs in an activity, so an error it raises reaches the workflow as Temporal's
`ActivityError` wrapping an `ApplicationError`, rather than as the
[`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] the model raised. Workflow-side code that
handles model errors, like an `on_model_request_error` hook or the `ModelFallback` capability, would
never see one. So the activity raises the `ApplicationError` itself, with the model error encoded in
its details, and the workflow raises a rebuilt copy of the original error.

The error is encoded from its pickling protocol (`__reduce__`), which every `ModelAPIError` subclass
in Pydantic AI implements, so a subclass and its fields cross without a per-class table. Only Pydantic
AI's own classes are rebuilt; an application-defined subclass, or an error whose fields can't be
encoded, fails as Temporal's `ActivityError` as before.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, cast

from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python
from temporalio import activity
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

from ...exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelUnavailableError,
    RetryModelRequest,
    UnexpectedModelBehavior,
    UserError,
    _CategorizedHTTPError,  # pyright: ignore[reportPrivateUsage]
)
from ...messages import ModelResponse
from ...output import StructuredOutputMode
from .._retry_after import model_error_retry_after
from .._utils import mark_streamed_before_failing, streamed_before_failing, streamed_output_mode_before_failing

_DETAILS_KEY = 'pydantic_ai_model_error'
"""Marks the `ApplicationError` detail that holds an encoded model error."""

_STREAMED_KEY = 'pydantic_ai_streamed_before_failing'
"""The detail that holds what a streamed request produced before the error ended it; see `mark_streamed_before_failing`."""
_STREAMED_OUTPUT_MODE_KEY = 'pydantic_ai_streamed_output_mode'
"""The detail next to `_STREAMED_KEY` that holds the output mode the model that answered resolved `'auto'` to; absent
when it didn't resolve one, and in errors recorded before it existed."""

_response_adapter: TypeAdapter[ModelResponse] = TypeAdapter(ModelResponse)
_output_mode_adapter: TypeAdapter[StructuredOutputMode] = TypeAdapter(StructuredOutputMode)

_RETRY_MODEL_REQUEST_KEY = 'pydantic_ai_retry_model_request'
"""Marks the `ApplicationError` detail that holds a `RetryModelRequest`'s model name."""


def _encode(error: ModelAPIError) -> dict[str, Any] | None:
    """The JSON-compatible form of `error`, or `None` if it can't be rebuilt in the workflow."""
    error_type = type(error)
    if not error_type.__module__.startswith('pydantic_ai.'):
        # Only Pydantic AI's own error classes are rebuilt. `pydantic_ai` is passed through the workflow
        # sandbox, so each of its classes is one class on both sides; an application module is re-imported
        # per sandbox, so its classes can't be relied on to resolve to the one the activity raised.
        return None
    # An HTTP error with a category is named after its category, so it's marked to be rebuilt as the HTTP class with
    # that name rather than the category itself, from the arguments it takes as a `ModelHTTPError`.
    categorized_http = isinstance(error, _CategorizedHTTPError)
    reduced = ModelHTTPError.__reduce__(error) if categorized_http else error.__reduce__()
    if not isinstance(reduced, tuple) or len(reduced) < 2 or reduced[0] is not error_type:
        return None
    args = reduced[1]
    state = reduced[2] if len(reduced) > 2 else None
    if isinstance(state, dict):
        # What Pydantic AI attached to the error isn't JSON: what has to cross is carried separately below.
        state = {
            key: value for key, value in cast(dict[str, Any], state).items() if not key.startswith('_pydantic_ai_')
        }
    encoded: dict[str, Any] = {
        'module': error_type.__module__,
        'qualname': error_type.__qualname__,
        # A response body can hold anything the provider sent; whatever isn't JSON crosses as a string.
        'args': to_jsonable_python(list(args), fallback=str),
        'state': to_jsonable_python(state, fallback=str) if state is not None else None,
    }
    if categorized_http:
        encoded['categorized_http'] = True
    return encoded


def _model_error_class(module_name: object, qualname: object, *, categorized_http: bool) -> type[ModelAPIError] | None:
    """The loaded Pydantic AI model error class with this name, if any.

    Looked up among the subclasses already loaded rather than imported by name, so details that came
    off the wire never decide what gets imported. An HTTP error with a category has its category's name,
    so `categorized_http` says which of the two to find.
    """
    pending: list[type[ModelAPIError]] = [ModelAPIError]
    while pending:
        error_type = pending.pop()
        if (
            error_type.__module__ == module_name
            and error_type.__qualname__ == qualname
            and issubclass(error_type, _CategorizedHTTPError) == categorized_http
        ):
            return error_type
        pending.extend(error_type.__subclasses__())
    return None


def _decode(encoded: dict[str, Any]) -> ModelAPIError | None:
    """Rebuild the model error `_encode` encoded, or `None` if its class can't be found."""
    module_name = encoded.get('module')
    if not isinstance(module_name, str) or not module_name.startswith('pydantic_ai.'):
        return None
    categorized_http = encoded.get('categorized_http') is True
    if (
        error_type := _model_error_class(module_name, encoded.get('qualname'), categorized_http=categorized_http)
    ) is None:
        return None
    args: list[Any] = encoded.get('args') or []
    try:
        error = error_type(*args)
        if (state := encoded.get('state')) is not None:
            error.__setstate__(state)
    except Exception:
        # A subclass whose constructor doesn't take what its `__reduce__` returns can't be rebuilt.
        return None
    return error


@contextmanager
def model_errors_as_application_errors(
    non_retryable: tuple[type[ModelAPIError], ...] = (),
) -> Generator[None]:
    """In a model activity, raise a model error as an `ApplicationError` the workflow can rebuild it from.

    The `ApplicationError`'s `type` is what a retry policy's `non_retryable_error_types` matches; see
    `_retry_policy_type`. An error that is an instance of one of the `non_retryable` classes is raised as a
    non-retryable `ApplicationError`, so Temporal fails the activity without retrying it whatever the retry
    policy says. A retryable error's `retry_after`, which the provider asked for with a `Retry-After` header or
    the like, is the `ApplicationError`'s `next_retry_delay`, up to the retry policy's `maximum_interval`, so
    Temporal waits that long before the next attempt rather than the retry policy's backoff; see `_next_retry_delay`.
    """
    try:
        yield
    except ModelAPIError as error:
        # Checked here, where the error's class is the same as in the workflow, so the workflow can
        # count on rebuilding whatever it receives. Anything that can't cross fails as it always did,
        # with only the non-retryable flag or the retry delay added if it has one.
        try:
            encoded = _encode(error)
        except Exception:
            encoded = None
        details: tuple[dict[str, Any], ...] = ()
        if encoded is not None and _decode(encoded) is not None:
            details = ({_DETAILS_KEY: encoded, **_streamed_details(error)},)
        retryable = not isinstance(error, non_retryable)
        next_retry_delay = _next_retry_delay(error) if retryable else None
        if retryable and not details and next_retry_delay is None:
            raise
        raise ApplicationError(
            str(error),
            *details,
            type=_retry_policy_type(error),
            non_retryable=not retryable,
            next_retry_delay=next_retry_delay,
        ) from error


def _streamed_details(error: ModelAPIError) -> dict[str, Any]:
    """The details that carry what a stream produced before `error` ended it, and the output mode it resolved."""
    if (streamed := streamed_before_failing(error)) is None:
        return {}
    details: dict[str, Any] = {_STREAMED_KEY: _response_adapter.dump_python(streamed, mode='json')}
    if (output_mode := streamed_output_mode_before_failing(error)) is not None:
        details[_STREAMED_OUTPUT_MODE_KEY] = output_mode
    return details


def _next_retry_delay(error: ModelAPIError) -> timedelta | None:
    """The delay before the next attempt for a provider's `retry_after`, capped at the retry policy's `maximum_interval`.

    Temporal waits a `next_retry_delay` instead of the interval its retry policy computes, so the policy's
    `maximum_interval` would no longer bound the wait. Capping at it keeps a long `Retry-After`, or one too large for
    a `timedelta`, from parking the activity longer than the policy ever would. Outside an activity, the cap is the
    default policy's.
    """
    policy = (activity.info().retry_policy if activity.in_activity() else None) or RetryPolicy()
    maximum_interval = policy.maximum_interval or policy.initial_interval * 100
    delay = model_error_retry_after(error, maximum=maximum_interval.total_seconds())
    return None if delay is None else timedelta(seconds=delay)


_ERROR_CATEGORIES = (
    ModelRateLimitError,
    ModelQuotaExceededError,
    ModelUnavailableError,
    ModelServerError,
    ModelConnectionError,
    # Also covers its subclasses, like `ModelContextWindowExceededError`.
    ModelRequestRejectedError,
)


def _retry_policy_type(error: ModelAPIError) -> str:
    """The `ApplicationError` type for `error`, which a retry policy's `non_retryable_error_types` matches.

    An error with a category reports the class it's raised as apart from its category, `ModelHTTPError` if it has an
    HTTP status and `ModelAPIError` otherwise, so a retry policy matches what it matched before categories existed.
    The exceptions are errors that only now get the HTTP status the provider uses for the same error (e.g. a Bedrock
    stream throttling event, an error inside an OpenAI-compatible stream, or xAI's `INVALID_ARGUMENT`): like the
    class they're raised as, they now report `ModelHTTPError` instead of `ModelAPIError`. Any other
    error, including a subclass of a category defined outside `pydantic_ai.exceptions` (like an adapter-specific
    error), reports its own class name, which is what Temporal would have used for the raw exception. The workflow
    still rebuilds the error as its own class.

    A response the model layer couldn't use, like a
    [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError] or
    [`ModelInvalidResponseError`][pydantic_ai.exceptions.ModelInvalidResponseError], is also an
    `UnexpectedModelBehavior`, and reports that name, which `with_non_retryable_errors` adds to every retry policy.
    So Temporal doesn't retry it as often as the policy allows (by default, without limit), and the workflow rebuilds
    it for the agent's `ModelFallback` or retry capability to handle, as they run in the workflow.
    """
    if type(error).__module__ != ModelAPIError.__module__:
        return type(error).__name__
    if isinstance(error, UnexpectedModelBehavior):
        return UnexpectedModelBehavior.__name__
    if isinstance(error, ModelHTTPError):
        return 'ModelHTTPError'
    if isinstance(error, _ERROR_CATEGORIES):
        return 'ModelAPIError'
    return type(error).__name__


@contextmanager
def rebuilt_model_errors() -> Generator[None]:
    """In the workflow, re-raise a model error a model activity failed with as its original type.

    Any other activity failure, including one from an error that wasn't a model error, is raised
    unchanged.
    """
    try:
        yield
    except ActivityError as activity_error:
        cause = activity_error.cause
        if isinstance(cause, ApplicationError) and (rebuilt := _rebuild(cause)) is not None:
            raise rebuilt from activity_error
        raise


def _rebuild(application_error: ApplicationError) -> ModelAPIError | None:
    details = application_error.details
    if not details or not isinstance(details[0], dict):
        return None
    detail = cast(dict[str, Any], details[0])
    encoded = detail.get(_DETAILS_KEY)
    if not isinstance(encoded, dict):
        return None
    error = _decode(cast(dict[str, Any], encoded))
    if error is not None and (streamed := detail.get(_STREAMED_KEY)) is not None:
        output_mode = detail.get(_STREAMED_OUTPUT_MODE_KEY)
        mark_streamed_before_failing(
            error,
            _response_adapter.validate_python(streamed),
            output_mode=None if output_mode is None else _output_mode_adapter.validate_python(output_mode),
        )
    return error


@contextmanager
def retry_requests_as_application_errors() -> Generator[None]:
    """In a capability operation's activity, raise a `RetryModelRequest` as an `ApplicationError` the workflow rebuilds.

    A capability's `prepare_model_request`, `after_model_request` or `on_model_request_error` hook that runs as a
    durable operation asks for another attempt by raising it, which the attempt loop in the workflow handles. The
    model to attempt crosses as its name: a model instance can't, so asking for one raises a `UserError` here.
    """
    try:
        yield
    except RetryModelRequest as retry:
        if retry.model is not None and not isinstance(retry.model, str):
            raise UserError(
                '`RetryModelRequest` raised from a capability hook that runs as a durable operation can only name '
                "the model to attempt by its name: register a model instance with the durability capability's "
                '`models` and pass its name.'
            ) from retry
        raise ApplicationError(
            str(retry) or 'RetryModelRequest',
            {_RETRY_MODEL_REQUEST_KEY: {'model': retry.model}},
            type=RetryModelRequest.__name__,
            # Asking for another attempt is the hook's answer, not a failure to retry.
            non_retryable=True,
        ) from retry


@contextmanager
def rebuilt_retry_requests() -> Generator[None]:
    """In the workflow, re-raise a `RetryModelRequest` a capability operation's activity raised, as itself."""
    try:
        yield
    except ActivityError as activity_error:
        cause = activity_error.cause
        if (
            isinstance(cause, ApplicationError)
            and cause.details
            and isinstance(detail := cause.details[0], dict)
            and isinstance(encoded := cast(dict[str, Any], detail).get(_RETRY_MODEL_REQUEST_KEY), dict)
        ):
            model = cast(dict[str, Any], encoded).get('model')
            raise RetryModelRequest(model if isinstance(model, str) else None) from activity_error
        raise
