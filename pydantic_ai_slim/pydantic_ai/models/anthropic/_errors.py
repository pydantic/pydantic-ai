"""Mapping Anthropic API errors to Pydantic AI exceptions."""

from __future__ import annotations as _annotations

from collections.abc import Generator, Mapping, Set as AbstractSet
from contextlib import contextmanager
from typing import TYPE_CHECKING

import httpx2
from anthropic import APIConnectionError, APIStatusError, APITimeoutError

from ... import _model_errors, _utils
from ...exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelSchemaTooComplexError,
)
from .. import (
    _suggest_known_model_id_from_provider_error,  # pyright: ignore[reportPrivateUsage]
)
from .._anthropic_schema_limits import SCHEMA_TOO_COMPLEX_HINT, is_schema_too_complex_error
from .._transport_errors import transport_error_message

if TYPE_CHECKING:
    from ...tools import ToolDefinition

# https://platform.claude.com/docs/en/api/errors#http-errors
ERROR_TYPE_STATUS_CODES = {
    'invalid_request_error': 400,
    'authentication_error': 401,
    'billing_error': 402,
    'permission_error': 403,
    'not_found_error': 404,
    'request_too_large': 413,
    'rate_limit_error': 429,
    'api_error': 500,
    'timeout_error': 504,
    'overloaded_error': 529,
}


def error_status_code(status_code: int, body: object | None) -> int:
    """The HTTP status of an Anthropic error, including one reported in a stream after a 200 response.

    An error event in a stream arrives after the response status was already 200, so the SDK raises it with that
    status; the error `type` identifies the status the same error has on a non-streaming request.
    """
    if status_code >= 400:
        return status_code
    if _utils.is_str_dict(body) and _utils.is_str_dict(error_body := body.get('error')):
        if isinstance(error_type := error_body.get('type'), str) and error_type in ERROR_TYPE_STATUS_CODES:
            return ERROR_TYPE_STATUS_CODES[error_type]
    return status_code


def status_and_body(error: APIStatusError | APIConnectionError) -> tuple[int, object | None] | None:
    """The status and body of the error response `error` reports, or `None` for a connection that failed without one.

    A retrying transport raises `httpx2.HTTPStatusError` for a status it gave up on, and `anthropic` wraps it in
    `APIConnectionError`, so a recovery from an error response reads both shapes.
    """
    if isinstance(error, APIStatusError):
        return error.status_code, error.body
    if isinstance(cause := error.__cause__, httpx2.HTTPStatusError):
        body, _, _ = _model_errors.transport_error_body(cause.response)
        return cause.response.status_code, body
    return None


def reported_error_body(body: object | None) -> object | None:
    """The object in an error body that reports the failure.

    The direct API wraps it in an `error` object; Bedrock returns it at the top level.
    """
    return body.get('error', body) if _utils.is_str_dict(body) else None


def is_expired_container_error(status_code: int, body: object | None) -> bool:
    """Whether Anthropic rejected a request because the container it reuses has expired.

    Anthropic answers an expired container with a 404 `not_found_error`, and earlier with a 500.
    """
    status_code = error_status_code(status_code, body)
    if status_code == 500:
        return True
    error_body = reported_error_body(body)
    return (
        status_code == 404
        and _utils.is_str_dict(error_body)
        and str(error_body.get('message', '')).startswith('Container not found')
    )


_THREAD_REPLAY_ERROR_CODES = frozenset({'thread_not_found', 'thread_already_continued', 'thread_continue_in_flight'})


def is_thread_replay_error(body: object | None) -> bool:
    """Whether a thread continue request failed in a way that sending the full conversation in a new thread recovers.

    See https://platform.claude.com/docs/en/build-with-claude/message-threads#errors. A 404 for a model that
    doesn't exist has no thread `error_code`, so it isn't replayed.
    """
    return thread_error_code(body) in _THREAD_REPLAY_ERROR_CODES


def is_thread_unsupported_error(body: object | None) -> bool:
    """Whether a thread request uses a feature or organization setting threads don't support, so it's sent without one."""
    return thread_error_code(body) == 'thread_unsupported_request'


def thread_error_code(body: object | None) -> object:
    """The `error_code` in the `details` of a thread error, like `thread_not_found`."""
    error_body = reported_error_body(body)
    details = error_body.get('details') if _utils.is_str_dict(error_body) else None
    return details.get('error_code') if _utils.is_str_dict(details) else None


@contextmanager
def map_api_errors(
    model_name: str,
    model_id_namespace: str = 'anthropic',
    *,
    tool_defs: Mapping[str, ToolDefinition] | None = None,
    url_derived_toolset_ids: AbstractSet[str] | None = None,
) -> Generator[None]:
    try:
        yield
    except APIStatusError as e:
        error = api_error(
            model_name,
            model_id_namespace,
            status_code=error_status_code(e.status_code, e.body),
            body=e.body,
            message=e.message,
            headers=dict(e.response.headers),
            # An `error` event inside a stream comes with the stream's own 200 status.
            in_stream=e.status_code < 400,
            tool_defs=tool_defs,
            url_derived_toolset_ids=url_derived_toolset_ids,
        )
        raise _model_errors.redact_credentials(error, e.request.headers) from e
    except APIConnectionError as e:
        if isinstance(cause := e.__cause__, httpx2.HTTPStatusError):
            # A retrying transport raises this for a status it gave up on, and `anthropic` wraps it as if the
            # connection had failed, though the provider responded.
            response = cause.response
            body, error_object, text = _model_errors.transport_error_body(response)
            if not error_object:
                # Without an error object in the body, only its status and text say what went wrong.
                error = _model_errors.transport_status_error(model_name, response)
                raise _model_errors.redact_credentials(error, cause.request.headers) from e
            error = api_error(
                model_name,
                model_id_namespace,
                status_code=response.status_code,
                body=body,
                message=text,
                headers=dict(response.headers),
                in_stream=False,
                tool_defs=tool_defs,
                url_derived_toolset_ids=url_derived_toolset_ids,
            )
            raise _model_errors.redact_credentials(error, cause.request.headers) from e
        raise _model_errors.connection_error(model_name, e.message, e, timeout=isinstance(e, APITimeoutError)) from e
    except httpx2.TransportError as e:
        # Before 2.17.0, `anthropic` wraps transport failures in `APIConnectionError` only until the response starts, so
        # one that breaks off a stream mid-way surfaces as the raw `httpx2` error. From 2.17.0 it wraps that one too (a
        # timeout as `APITimeoutError`), and the `APIConnectionError` branch above handles it.
        timeout = isinstance(e, httpx2.TimeoutException)
        raise _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout) from e
    except _model_errors.aws_credential_retrieval_errors() as e:
        # `AsyncAnthropicBedrock` and `AsyncAnthropicBedrockMantle` sign requests with botocore, which refreshes expired
        # temporary credentials as it signs and raises a failed refresh as it is.
        raise _model_errors.bedrock_credential_error(model_name, e) from e


def api_error(
    model_name: str,
    model_id_namespace: str,
    *,
    status_code: int,
    body: object | None,
    message: str,
    headers: dict[str, str] | None,
    in_stream: bool,
    tool_defs: Mapping[str, ToolDefinition] | None = None,
    url_derived_toolset_ids: AbstractSet[str] | None = None,
) -> ModelAPIError:
    """The error for an error response, stream `error` event, or errored Message Batches result with `body`."""
    error = nested if _utils.is_str_dict(body) and _utils.is_str_dict(nested := body.get('error')) else {}
    error_type, error_message = error.get('type'), error.get('message')
    details = error.get('details')
    error_code = details.get('error_code') if _utils.is_str_dict(details) else None
    category = error_category(error_type, error_message, error_code)
    provider_error_type = error_type if isinstance(error_type, str) else None
    provider_error_code = None
    if status_code < 400 and (bedrock_status := _bedrock_stream_exception_status(provider_error_type)):
        # Bedrock (`AsyncAnthropicBedrock`) reports a failure inside the stream as an AWS exception event, which the SDK
        # raises as an `error` event whose `type` is the AWS code. It gets the status Bedrock documents for it and the
        # category of the code, as in `BedrockConverseModel`.
        status_code, provider_error_code = bedrock_status, provider_error_type
        category = _model_errors.bedrock_code_category(provider_error_code, error_message)
    if status_code < 400:
        # An `error` event inside a stream whose type has no known status.
        return (category or ModelAPIError)(
            model_name=model_name, message=message, body=body, provider_error_type=provider_error_type, in_stream=True
        )
    suggested_model_id = None
    if error_type == 'not_found_error' and error_message == f'model: {model_name}':
        suggested_model_id = _suggest_known_model_id_from_provider_error(model_id_namespace, model_name)
    reported = reported_error_body(body)
    reported_message = reported.get('message') if _utils.is_str_dict(reported) else None
    if category is None and headers and (amzn_error_type := headers.get('x-amzn-errortype')):
        # Bedrock (`AsyncAnthropicBedrock`) reports the error's code in this header, as `Code:namespace`, and
        # only a `message` in the body, so it's classified the way `BedrockConverseModel` classifies the code.
        provider_error_code = amzn_error_type.split(':', 1)[0]
        category = _model_errors.bedrock_code_category(provider_error_code, reported_message)
    hint_category, hint = _api_error_hint(status_code, reported_message, tool_defs, url_derived_toolset_ids)
    if hint_category is not None:
        category = hint_category
    return ModelHTTPError.for_category(
        category or _model_errors.http_status_category(status_code, reported_message),
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
        suggested_model_id=suggested_model_id,
        hint=hint,
        provider_error_code=provider_error_code,
        provider_error_type=provider_error_type,
        in_stream=in_stream,
    )


def _api_error_hint(
    status_code: int,
    reported_message: object,
    tool_defs: Mapping[str, ToolDefinition] | None,
    url_derived_toolset_ids: AbstractSet[str] | None,
) -> tuple[_model_errors.HTTPErrorCategory | None, str | None]:
    """The category override and hint for a 400 `reported_message`, if either applies.

    A schema-too-complex 400 names its own category and hint; otherwise the hint is the tool-name one, which
    overrides no category.
    """
    if status_code == 400 and is_schema_too_complex_error(reported_message):
        return ModelSchemaTooComplexError, SCHEMA_TOO_COMPLEX_HINT
    return None, _model_errors.invalid_tool_name_hint(status_code, reported_message, tool_defs, url_derived_toolset_ids)


def _bedrock_stream_exception_status(error_type: str | None) -> int | None:
    """The status Bedrock documents for a stream `error` event whose `type` is one of its exception codes, if it is."""
    return _model_errors.BEDROCK_STREAM_EXCEPTION_STATUS_CODES.get((error_type or '').lower())


def error_category(
    error_type: object, error_message: object, error_code: object
) -> _model_errors.HTTPErrorCategory | None:
    """The error category an error body's `type`, `message` and `details.error_code` name, if any."""
    if error_code == 'enforced_spend_limit_reached':
        # The tier spend cap is a `rate_limit_error` that lasts until the next month, see
        # https://platform.claude.com/docs/en/api/rate-limits#reaching-your-spend-cap.
        return ModelQuotaExceededError
    if error_type == 'invalid_request_error' and isinstance(error_message, str):
        message = error_message.lower()
        if 'prompt is too long' in message:
            return ModelContextWindowExceededError
        if 'credit balance is too low' in message or (
            message.startswith('you have reached your specified') and 'api usage limits' in message
        ):
            # Anthropic reports an exhausted prepaid balance, and a spend limit the user set, as a 400 identifiable
            # only by its message, see https://platform.claude.com/docs/en/api/rate-limits#setting-your-own-spend-limit.
            return ModelQuotaExceededError
    return _ERROR_TYPE_CATEGORIES.get(error_type) if isinstance(error_type, str) else None


_ERROR_TYPE_CATEGORIES: dict[str, _model_errors.HTTPErrorCategory] = {
    'rate_limit_error': ModelRateLimitError,
    'billing_error': ModelQuotaExceededError,
    'overloaded_error': ModelOverloadedError,
}
"""Error categories for the `error.type` Anthropic sends, both in an HTTP error body and in a stream's `error` event."""
