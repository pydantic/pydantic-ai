"""Helpers for model adapters to raise the error category a provider error belongs to."""

from __future__ import annotations as _annotations

import re
import sys
from collections.abc import Iterator, Mapping, Set as AbstractSet
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

import pydantic_core

from ._utils import TOOL_NAME_SANITIZER, is_str_dict
from .exceptions import (
    _REDACTED_MESSAGE_ATTR,  # pyright: ignore[reportPrivateUsage]
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    TransportPhase,
)

if TYPE_CHECKING:
    from .tools import ToolDefinition

_ModelErrorT = TypeVar('_ModelErrorT', bound=ModelAPIError)

HTTPErrorCategory = type[
    ModelRateLimitError
    | ModelQuotaExceededError
    | ModelUnavailableError
    | ModelServerError
    | ModelTimeoutError
    | ModelRequestRejectedError
]
"""An error category an HTTP error can belong to; see `ModelHTTPError.for_category`."""

_OVERLOADED_PHRASES = ('overloaded', 'over capacity')

# The headers that can hold the configured API key. `credential_header_names` in `_request_settings.py` answers another
# question: which `extra_headers` names look like a credential.
_API_KEY_HEADERS = frozenset(
    {'authorization', 'proxy-authorization', 'x-api-key', 'api-key', 'x-goog-api-key', 'cf-aig-authorization'}
)
_SCHEME_HEADERS = frozenset({'authorization', 'proxy-authorization', 'cf-aig-authorization'})
# Shorter keys are placeholders, like `'ollama'`, which would match ordinary words in a message.
_MIN_REDACTED_KEY_LENGTH = 8


def says_overloaded(*texts: object) -> bool:
    """Whether any of a provider's error code, type or message says it's overloaded, e.g. `'overloaded_error'`."""
    return any(
        isinstance(text, str) and any(phrase in text.lower() for phrase in _OVERLOADED_PHRASES) for text in texts
    )


def http_status_category(status_code: int, message: object = None) -> HTTPErrorCategory | None:
    """The error category an HTTP status code implies on its own, without the provider's error code.

    A 503 whose `message` says the provider is overloaded is a `ModelOverloadedError`; any other 503 is only
    unavailable. A 400, 413 or 422 is a `ModelRequestRejectedError`, unless the caller found a more specific category
    in the provider's own error code or message first. A 408 is the provider timing out the attempt, so a
    `ModelTimeoutError`.
    """
    if status_code == 408:
        return ModelTimeoutError
    if status_code in (401, 403):
        return ModelAuthenticationError
    if status_code == 404:
        return ModelNotFoundError
    if status_code in (400, 413, 422):
        return ModelRequestRejectedError
    if status_code == 402:
        return ModelQuotaExceededError
    if status_code == 429:
        return ModelRateLimitError
    if status_code == 529:
        return ModelOverloadedError
    if status_code == 503:
        return ModelOverloadedError if says_overloaded(message) else ModelUnavailableError
    if 500 <= status_code < 600:
        return ModelServerError
    return None


_QUOTA_CODES = (
    'insufficient_quota',
    'billing_hard_limit_reached',
    'credit_balance_exhausted',
    'organization_spend_limit_exceeded',
    'project_spend_limit_exceeded',
    'organization_usage_limit_exceeded',
    'usage_limit_reached',
)
"""OpenAI error codes that say the account's quota, credits or spend limit is exhausted, rather than a rate limit.

OpenAI sends them with a 429, like a rate limit; see https://developers.openai.com/api/docs/guides/error-codes.
`usage_limit_reached` is the error `type` a ChatGPT subscription's backend sends when the plan's usage window is used
up, with a `resets_at` in the body.
"""

_OPENAI_COMPATIBLE_STATUSES: dict[str, int] = {
    'rate_limit_exceeded': 429,
    'rate_limit_error': 429,
    'too_many_requests': 429,
    **dict.fromkeys(_QUOTA_CODES, 429),
    'context_length_exceeded': 400,
    'service_unavailable': 503,
    'service_unavailable_error': 503,
    'server_is_overloaded': 503,
    'overloaded': 503,
    'server_error': 500,
}
"""The HTTP status OpenAI-compatible APIs use for an error, by its `code` or `type`, for errors that come without one."""

_CONTEXT_WINDOW_MESSAGES = (
    'maximum context length',
    'reduce the length of the messages',
    'exceeded max context length',
)
"""How OpenAI-compatible APIs that send no `context_length_exceeded` code word an overflow
(OpenRouter, vLLM, Groq, Ollama Cloud)."""


def openai_compatible_status(code: str | None, error_type: str | None) -> int | None:
    """The HTTP status an OpenAI-compatible API uses for an error it reported without one, e.g. inside a stream."""
    if (
        status := _OPENAI_COMPATIBLE_STATUSES.get(code or '') or _OPENAI_COMPATIBLE_STATUSES.get(error_type or '')
    ) is not None:
        return status
    if code is not None and code.isdigit() and 400 <= int(code) < 600:
        # Gateways like OpenRouter send the HTTP status itself as the `code`.
        return int(code)
    return None


def rejects_forced_tool_choice(status_code: int | None, message: object, param: object = None) -> bool:
    """Whether an OpenAI-compatible 400 says it rejects the request's `tool_choice`, e.g. one that only accepts `"auto"`.

    That's an error whose `param` is `tool_choice`, or whose message names `tool_choice` as something it only
    supports, or doesn't support, so a rejection that merely quotes the request isn't taken for one. The caller must
    know the request sent a forced `tool_choice`, or the rejection could be of anything else about it.
    """
    if status_code != 400:
        return False
    if param == 'tool_choice':
        return True
    return (
        isinstance(message, str) and 'tool_choice' in message.lower() and _SUPPORTED_OR_ONLY.search(message) is not None
    )


_SUPPORTED_OR_ONLY = re.compile(r'\bsupport|\bonly\b', re.IGNORECASE)
"""What a message naming `tool_choice` also says to reject it, like Meta's `only "auto" is supported for tool_choice`.

Meta's is the only real provider message this has been checked against. A provider that rejects a forced `tool_choice`
in other words, without a `param`, isn't recognized; add its wording here, with a test, once it's seen."""


def openai_compatible_category(
    status_code: int | None, code: str | None, error_type: str | None, message: object
) -> HTTPErrorCategory | None:
    """The error category of an error from an OpenAI-compatible API (OpenAI, Groq, OpenRouter), wherever it was sent."""
    if code in _QUOTA_CODES or error_type in _QUOTA_CODES:
        # Exhausted quota is also a 429, but waiting won't help.
        return ModelQuotaExceededError
    if code == 'context_length_exceeded' or (
        isinstance(message, str) and any(m in message.lower() for m in _CONTEXT_WINDOW_MESSAGES)
    ):
        return ModelContextWindowExceededError
    if says_overloaded(code, error_type):
        return ModelOverloadedError
    if code == 'model_not_found':
        # An error inside a stream carries no status, so only the code says what it is.
        return ModelNotFoundError
    if code == 'invalid_api_key':
        return ModelAuthenticationError
    return http_status_category(status_code, message) if status_code is not None else None


def redact_credentials(
    error: _ModelErrorT, request_headers: Mapping[str, str], *, api_key: str | None = None
) -> _ModelErrorT:
    """Replace the request's credentials in `error.message` with `[redacted]`, where the provider echoed them.

    The credentials are the values of the `request_headers` that hold one, and `api_key`, for a client, like
    `openai`'s, whose exceptions carry the request without the `Authorization` header it sent. Only exact matches
    are replaced, so a message holding none of them is unchanged. `body` and the chained exceptions keep the
    provider's response as it was.
    """
    # Each key, with the text it was sent as, which may put an authentication scheme before it.
    credentials: list[tuple[str, str]] = [(api_key.strip(), api_key)] if api_key else []
    for name, value in request_headers.items():
        if name.lower() in _API_KEY_HEADERS:
            key = value.strip()
            if name.lower() in _SCHEME_HEADERS:
                scheme, _, token = value.partition(' ')
                key = token.strip() or scheme
            credentials.append((key, value))
    secrets = {secret for key, sent in credentials if len(key) >= _MIN_REDACTED_KEY_LENGTH for secret in (key, sent)}
    # A message that renders a `dict` body holds each value as its `repr`.
    secrets |= {repr(secret)[1:-1] for secret in secrets}
    message = error.message
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, '[redacted]')
    if message != error.message:
        error.message = message
        error.args = (message,)
        # `ModelHTTPError` rebuilds its message from `body` when unpickled, so it has to be carried.
        setattr(error, _REDACTED_MESSAGE_ATTR, message)
    return error


def openai_compatible_status_error(
    model_name: str,
    *,
    status_code: int,
    body: object,
    code: str | None,
    error_type: str | None,
    message: object,
    headers: Mapping[str, str],
) -> ModelHTTPError:
    """The error for an OpenAI-compatible API's error status, in the category its `code`, `type` and message name."""
    return ModelHTTPError.for_category(
        openai_compatible_category(status_code, code, error_type, message),
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
        provider_error_code=code,
        provider_error_type=error_type,
    )


def openai_error_fields(error: Mapping[str, object]) -> tuple[str | None, str | None]:
    """The `code` and `type` of an OpenAI-compatible API's error object, as `openai` reads them."""
    code, error_type = error.get('code'), error.get('type')
    return str(code) if code is not None else None, error_type if isinstance(error_type, str) else None


def openai_error_message(error: Mapping[str, object], text: str) -> str:
    """The message to classify an error status by, as `openai` classifies its own.

    That's the error object's `message`, or the whole response `text` when the error object has no string `message`.
    """
    message = error.get('message')
    return message if isinstance(message, str) else text


def parse_error_body(text: str | None) -> tuple[object, object, dict[str, str]]:
    """Read an error response body that no SDK read, the way the provider SDKs read one.

    Returns `text` parsed as JSON, or `None` when it isn't JSON; its `error` value, which OpenAI-compatible and Google
    APIs send as `{"error": {...}}`, or the parsed object itself when it has no `error`, or `None` when it isn't an
    object; and the string fields of that error object.
    """
    try:
        parsed: object = pydantic_core.from_json(text) if text else None
    except ValueError:
        parsed = None
    error = parsed.get('error', parsed) if is_str_dict(parsed) else None
    fields = {key: value for key, value in error.items() if isinstance(value, str)} if is_str_dict(error) else {}
    return parsed, error, fields


class MultiValueHeaders(Protocol):
    """Response headers that can repeat a name, like `websockets`' `Headers`."""

    def __iter__(self) -> Iterator[str]: ...

    def get_all(self, key: str) -> list[str]: ...


def joined_headers(headers: MultiValueHeaders) -> dict[str, str]:
    """`headers` as a `dict`, with a repeated header's values joined as `httpx` joins them.

    `dict()` of `websockets`' `Headers` raises `MultipleValuesError` on a repeated header, like two `Set-Cookie` lines.
    """
    return {name: ', '.join(headers.get_all(name)) for name in headers}


def openai_compatible_response_error(
    model_name: str, status_code: int, body: str | None, headers: Mapping[str, str]
) -> ModelHTTPError:
    """The error for an OpenAI-compatible error response that no SDK read, like a rejected WebSocket upgrade.

    It gets the category, error code and error type the SDK's error for the same response gets, and keeps `body` as
    the response text. A status below 400 isn't an error response, so it gets no category.
    """
    _, _, fields = parse_error_body(body)
    code, error_type = fields.get('code'), fields.get('type')
    category = openai_compatible_category(status_code, code, error_type, fields.get('message', body))
    return ModelHTTPError.for_category(
        category if status_code >= 400 else None,
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
        provider_error_code=code,
        provider_error_type=error_type,
    )


_ZAI_QUOTA_CODES = frozenset(
    {'1113', '1308', '1309', '1310', '1311', '1313', '1314', '1315', '1316', '1317', '1318', '1319', '1320', '1321'}
)
"""Z.ai error codes for an exhausted balance or plan limit, see https://docs.z.ai/api-reference/api-code."""


def zai_code_category(code: str | None) -> HTTPErrorCategory | None:
    """The error category for a Z.ai error code, where it differs from the HTTP status's.

    Z.ai sends an exhausted balance or plan limit with a 429, like its transient `1302` rate limit and `1305` overload,
    so only the code tells them apart.
    """
    return ModelQuotaExceededError if code in _ZAI_QUOTA_CODES else None


def moonshot_type_category(error_type: str | None) -> HTTPErrorCategory | None:
    """The error category for a Moonshot AI error `type`, where it differs from the HTTP status's.

    Moonshot sends an exhausted balance or a suspended account as a 429 with the type `exceeded_current_quota_error`,
    like its `rate_limit_reached_error`, so only the type tells them apart; see
    https://forum.moonshot.ai/t/429-insufficient-balance/244.
    """
    return ModelQuotaExceededError if error_type == 'exceeded_current_quota_error' else None


_GOOGLE_CONTEXT_WINDOW_MESSAGES = ('input token count', 'number of tokens allowed')
"""Gemini reports a context window overflow as `INVALID_ARGUMENT`, identifiable only by its message.

The full message is `The input token count (N) exceeds the maximum number of tokens allowed (M)`; the file-upload
variant drops the leading clause.
"""


def google_error_details(body: object) -> list[dict[str, object]]:
    """The `details` of a Google API error body, like its `google.rpc.ErrorInfo` and `google.rpc.QuotaFailure`."""
    error = body.get('error') if is_str_dict(body) else None
    details = error.get('details') if is_str_dict(error) else None
    if not isinstance(details, list):
        return []
    return [detail for detail in cast(list[object], details) if is_str_dict(detail)]


def google_error_reason(body: object) -> str | None:
    """The `reason` of the `google.rpc.ErrorInfo` in a Google API error body, like `'API_KEY_INVALID'`, if any."""
    for detail in google_error_details(body):
        if isinstance(reason := detail.get('reason'), str):
            return reason
    return None


def google_exceeds_daily_quota(body: object) -> bool:
    """Whether a Google API error body's `google.rpc.QuotaFailure` says a daily quota was exceeded.

    Gemini sends a `RESOURCE_EXHAUSTED` with a violation for each quota the request exceeded, like
    `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` or `GenerateRequestsPerDayPerProjectPerModel-FreeTier`.
    A daily quota resets at midnight Pacific time, see https://ai.google.dev/gemini-api/docs/rate-limits.
    """
    for detail in google_error_details(body):
        violations = detail.get('violations')
        if isinstance(violations, list):
            for violation in cast(list[object], violations):
                if (
                    is_str_dict(violation)
                    and isinstance(quota_id := violation.get('quotaId'), str)
                    and 'PerDay' in quota_id
                ):
                    return True
    return False


def google_retry_after(error: ModelHTTPError) -> float | None:
    """Seconds to wait from `error`'s `google.rpc.RetryInfo` detail, or the `Retry-After` header it already read.

    Gemini reports the wait in the error body rather than a `Retry-After` header, so the body is the fallback: a
    response that carries the header keeps that value. The delay is a protobuf `Duration` string of seconds, like
    `'14s'` or `'0.5s'`; one that's absent, doesn't end in `s`, holds no number before it, or is negative or
    infinite says nothing.
    """
    if error.retry_after is not None:
        return error.retry_after
    for detail in google_error_details(error.body):
        if isinstance(raw := detail.get('retryDelay'), str) and raw.endswith('s'):
            try:
                seconds = float(raw[:-1])
            except ValueError:
                continue
            if 0 <= seconds < float('inf'):
                return seconds
    return None


def google_status_category(status: str | None, message: object, body: object) -> HTTPErrorCategory | None:
    """The error category for a Google API error status, like `RESOURCE_EXHAUSTED`, and the error `body`'s details.

    Gemini sends `RESOURCE_EXHAUSTED` for both per-minute rate limits and the daily quota, with the same message, so
    only the quotas listed in the body's `google.rpc.QuotaFailure` tell them apart; without them, it's a rate limit.
    It sends an invalid API key as `INVALID_ARGUMENT`, with the `reason` `API_KEY_INVALID`.
    """
    if google_error_reason(body) == 'API_KEY_INVALID':
        return ModelAuthenticationError
    match status:
        case 'RESOURCE_EXHAUSTED':
            # The daily quota doesn't reset until midnight Pacific time, so waiting won't help.
            return ModelQuotaExceededError if google_exceeds_daily_quota(body) else ModelRateLimitError
        case 'FAILED_PRECONDITION' if isinstance(message, str) and 'billing' in message.lower():
            # Like `Gemini API free tier is not available in your country. Please enable billing on your project in
            # Google AI Studio.`; other preconditions, like `User location is not supported`, are rejected requests.
            return ModelQuotaExceededError
        case 'UNAVAILABLE':
            # Like `The model is overloaded. Please try again later.`
            return ModelOverloadedError if says_overloaded(message) else ModelUnavailableError
        case 'INTERNAL':
            return ModelServerError
        case 'INVALID_ARGUMENT' if isinstance(message, str) and any(
            m in message.lower() for m in _GOOGLE_CONTEXT_WINDOW_MESSAGES
        ):
            return ModelContextWindowExceededError
        case 'INVALID_ARGUMENT':
            return ModelRequestRejectedError
        case 'UNAUTHENTICATED' | 'PERMISSION_DENIED':
            return ModelAuthenticationError
        case 'NOT_FOUND':
            return ModelNotFoundError
        case _:
            return None


def google_status_error(
    model_name: str,
    *,
    status_code: int,
    status: str | None,
    message: str | None,
    body: object,
    headers: Mapping[str, str] | None,
    suggested_model_id: str | None = None,
    hint: str | None = None,
    in_stream: bool = False,
) -> ModelHTTPError:
    """The error for a Google API error response, in the category its `status` and `body`'s details name.

    Its `retry_after` falls back to the body's `google.rpc.RetryInfo`.
    """
    error = ModelHTTPError.for_category(
        google_status_category(status, message, body) or http_status_category(status_code, message),
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
        suggested_model_id=suggested_model_id,
        hint=hint,
        provider_error_code=status,
        in_stream=in_stream,
    )
    error.retry_after = google_retry_after(error)
    return error


_BEDROCK_CONTEXT_WINDOW_MESSAGES = ('input is too long', 'input tokens exceeded', 'prompt is too long')
"""Bedrock reports a context window overflow as a `ValidationException`, identifiable only by its message."""


def bedrock_code_category(code: str | None, message: object) -> HTTPErrorCategory | None:
    """The error category for a Bedrock error code, which is capitalized in an HTTP error and not in a stream."""
    match code and code.lower():
        case 'throttlingexception':
            return ModelRateLimitError
        case 'servicequotaexceededexception':
            return ModelQuotaExceededError
        case 'modelstreamerrorexception':
            # The model failed while streaming its response; Bedrock says to retry the request.
            return ModelServerError
        case 'modeltimeoutexception':
            return ModelTimeoutError
        case 'serviceunavailableexception' | 'modelnotreadyexception':
            return ModelOverloadedError if says_overloaded(message) else ModelUnavailableError
        case 'mpagreementbeingcreated':
            # A 403 while the account's AWS Marketplace subscription to the model is still being processed; AWS says
            # to try again after 15 minutes, so it's not a permanent authorization failure.
            # https://docs.aws.amazon.com/bedrock/latest/userguide/troubleshooting-api-error-codes.html#ts-mp-agreement-created
            return ModelUnavailableError
        case 'validationexception' if isinstance(message, str) and any(
            m in message.lower() for m in _BEDROCK_CONTEXT_WINDOW_MESSAGES
        ):
            return ModelContextWindowExceededError
        case (
            'accessdeniedexception'
            | 'unrecognizedclientexception'
            | 'invalidsignatureexception'
            | 'expiredtokenexception'
            | 'expiredtoken'
        ):
            return ModelAuthenticationError
        case 'resourcenotfoundexception':
            return ModelNotFoundError
        case _:
            return None


_TOOL_DEFINITION_NAME_FIELD = re.compile(r'\btools[\[.]\d+\]?(?:\.(?:function|custom|member|toolSpec))*\.name\b')
"""A provider message field path that names a tool definition's `name`.

OpenAI Chat sends `tools[0].function.name`, OpenAI Responses `tools[0].name`, Anthropic `tools.0.custom.name`, and
Bedrock Converse `toolConfig.tools.1.member.toolSpec.name`, each pinned by a recorded 400 in the provider tests.
Only those recorded wrapper segments are allowed between the tool index and `name`, so a name in message history
(`messages[1].tool_calls[0].function.name`), a tool schema property (`tools[0].function.parameters.properties.name`,
Anthropic's `tools.0.input_schema.properties.name`), or a `tool_choice` never matches.
"""


def invalid_tool_name_hint(
    status_code: int,
    message: object,
    tool_defs: Mapping[str, ToolDefinition] | None,
    url_derived_toolset_ids: AbstractSet[str] | None = None,
) -> str | None:
    """A hint naming a request's tools whose names a provider rejected as outside `[a-zA-Z0-9_-]`, if it did.

    `message` is the provider's error message and `tool_defs` the request's tool definitions. The hint names each
    offending tool, its `toolset_id` when set, and how to rename it. It's `None` unless the status is 400, the
    message points at a tool definition's name field, and a tool in the request has such a name. Toolset ids
    derived from an MCP server's URL are never named: they identify a private endpoint, like everywhere else the
    library masks them.
    """
    if status_code != 400 or not isinstance(message, str) or not _TOOL_DEFINITION_NAME_FIELD.search(message):
        return None
    url_derived_ids = url_derived_toolset_ids or frozenset()
    invalid = [tool_def for tool_def in (tool_defs or {}).values() if TOOL_NAME_SANITIZER.search(tool_def.name)]
    if not invalid:
        return None
    # A `toolset_id` is user-chosen, except the framework's own role ids (`<agent>`, `<output>`), which name no
    # toolset the user registered, and ids derived from an MCP server's URL, which name a private endpoint.
    shown = ', '.join(
        f'{tool_def.name!r}'
        + (
            f' (toolset {toolset_id!r})'
            if (toolset_id := tool_def.toolset_id)
            and not toolset_id.startswith('<')
            and toolset_id not in url_derived_ids
            else ''
        )
        for tool_def in invalid[:5]
    )
    more = f' and {len(invalid) - 5} more' if len(invalid) > 5 else ''
    return (
        f'This API only accepts letters, digits, `_` and `-` in a tool name, which rules out {shown}{more}. '
        'Rename a tool with `name=` where it is defined or with `.renamed()` on its toolset, or change the prefix '
        'that adds the characters'
    )


BEDROCK_STREAM_EXCEPTION_STATUS_CODES: dict[str, int] = {
    'throttlingexception': 429,
    'serviceunavailableexception': 503,
    'internalserverexception': 500,
    'validationexception': 400,
    'modelstreamerrorexception': 424,
    'modeltimeoutexception': 408,
}
"""The HTTP status Bedrock documents for each exception event in a response stream, by its lowercased code.

See https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStreamOutput.html and
https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ResponseStream.html. A
`modelStreamErrorException` also has an `originalStatusCode`, but botocore leaves it out of the error it raises.
"""


def stream_error(model_name: str, message: str, body: object) -> ModelAPIError:
    """Map an error object sent inside a 200 stream by an OpenAI-compatible API, classified by its `code` or `type`.

    It gets the status and category the same error has before a stream opens, so it's handled the same way whether
    or not the request was streamed, with `in_stream` set. An error with no clear status isn't a `ModelHTTPError`.
    """
    code = body.get('code') if is_str_dict(body) else None
    error_type = body.get('type') if is_str_dict(body) else None
    code = str(code) if isinstance(code, str | int) else None
    error_type = error_type if isinstance(error_type, str) else None
    status_code = openai_compatible_status(code, error_type)
    category = openai_compatible_category(status_code, code, error_type, message)
    if status_code is None:
        return (category or ModelAPIError)(
            model_name=model_name,
            message=message,
            body=body,
            provider_error_code=code,
            provider_error_type=error_type,
            in_stream=True,
        )
    return ModelHTTPError.for_category(
        category,
        status_code=status_code,
        model_name=model_name,
        body=body,
        provider_error_code=code,
        provider_error_type=error_type,
        in_stream=True,
    )


_HTTPX_PHASES: dict[str, TransportPhase] = {
    'PoolTimeout': 'pool',
    'ConnectTimeout': 'connect',
    'ConnectError': 'connect',
    'WriteTimeout': 'write',
    'WriteError': 'write',
    'ReadTimeout': 'read',
    'ReadError': 'read',
    'RemoteProtocolError': 'read',
}

_TRANSPORT_PHASES: dict[tuple[str, str], TransportPhase] = {
    # `httpx` and `httpx2` share their exception names.
    **{(package, name): phase for package in ('httpx', 'httpx2') for name, phase in _HTTPX_PHASES.items()},
    ('botocore', 'ConnectTimeoutError'): 'connect',
    ('botocore', 'EndpointConnectionError'): 'connect',
    ('botocore', 'ReadTimeoutError'): 'read',
    ('botocore', 'ResponseStreamingError'): 'read',
    # botocore reads an event stream straight from urllib3, so these only reach us while reading a response.
    ('urllib3', 'ReadTimeoutError'): 'read',
    ('urllib3', 'ProtocolError'): 'read',
}
"""Transport exceptions whose stage of the request is known, by top-level package and class name.

Matched by name so the HTTP libraries an adapter doesn't use needn't be importable.
"""


def transport_phase(error: BaseException) -> TransportPhase | None:
    """The stage of the request at which a transport error happened, from it or the exceptions it was raised from.

    SDKs like `openai` and `anthropic` wrap the HTTP library's exception, keeping it as `__cause__`.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for cls in type(current).__mro__:
            if (phase := _TRANSPORT_PHASES.get((cls.__module__.partition('.')[0], cls.__name__))) is not None:
                return phase
        current = current.__cause__
    return None


def connection_error(model_name: str, message: str, error: BaseException, *, timeout: bool) -> ModelConnectionError:
    """A `ModelConnectionError` (or `ModelTimeoutError`) for a transport `error`, with its phase if known."""
    error_class = ModelTimeoutError if timeout else ModelConnectionError
    return error_class(model_name=model_name, message=message, phase=transport_phase(error))


def bedrock_credential_error(model_name: str, error: Exception) -> ModelConnectionError:
    """A `ModelConnectionError` for a botocore `error` retrieving AWS credentials, with a fixed message.

    botocore refreshes temporary credentials while it signs a request. Its message can hold a credential command's
    stderr or the metadata endpoint's response body, so it's only on `__cause__`.
    """
    message = f'Failed to retrieve AWS credentials (`{type(error).__name__}`)'
    return connection_error(model_name, message, error, timeout=False)


def google_credential_error(model_name: str, error: Exception, *, permanent: bool) -> ModelAPIError:
    """The `ModelAPIError` for a google-auth `error` refreshing Google credentials, with a fixed message.

    google-auth refreshes credentials while `google.genai` builds a request. Its message can hold the token
    endpoint's response data or a credential executable's output, so it's only on `__cause__`.

    The caller classifies with `isinstance` against google-auth's types, which this module needn't import:
    a transport failure, a `RefreshError` google-auth marks `retryable` (its token-endpoint client sets
    that from the status and body), or a `RefreshError` caused by a transport failure (Compute Engine
    credentials wrap a metadata-server outage that way, without marking it retryable), is a
    `ModelConnectionError`, which waiting may fix. Any other `RefreshError` — a revoked refresh token, a
    missing token file, an unflagged IAM impersonation failure — is a `ModelAuthenticationError`, which
    `FallbackModel` still falls back on but transient-error retries do not retry.
    """
    message = f'Failed to retrieve Google credentials (`{type(error).__name__}`)'
    if permanent:
        return ModelAuthenticationError(model_name=model_name, message=message)
    return connection_error(model_name, message, error, timeout=False)


def aws_credential_retrieval_errors() -> tuple[type[Exception], ...]:
    """The botocore errors that `bedrock_credential_error` maps, or none while botocore isn't imported.

    `TokenRetrievalError` isn't one: botocore does not tell a dead SSO login from a transient sso-oidc failure.

    This runs in `except` clauses on the event loop, so it never imports botocore for the first time: that reads from
    disk. Nothing is lost, as no botocore error can exist before `botocore.exceptions` is imported.
    """
    if sys.modules.get('botocore.exceptions') is None:
        return ()
    from botocore.exceptions import CredentialRetrievalError, MetadataRetrievalError

    return (CredentialRetrievalError, MetadataRetrievalError)


class HTTPStatusResponse(Protocol):
    """The parts of an `httpx` or `httpx2` response that `transport_status_error` reads."""

    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    @property
    def content(self) -> bytes: ...


def transport_error_body(response: HTTPStatusResponse) -> tuple[object, dict[str, object], str]:
    """Read the body of an error status the HTTP transport raised before the provider SDK saw the response.

    A retrying transport's `validate_response` raises `HTTPStatusError` for a status it retries, and re-raises it
    once it runs out of attempts. Most SDKs let that exception through unchanged, and `anthropic` and `groq` wrap it
    in their connection error, though the provider did respond.

    Returns the body, parsed as JSON, or its text when it isn't JSON or is `null`, or `None` when it's empty or the
    transport closed the response without reading it; the error object in it, which most APIs wrap as
    `{"error": {...}}`, or the body itself when it holds no `error`, or `{}` when it isn't an object; and the body's
    text.
    """
    try:
        content = response.content
    except RuntimeError:  # `ResponseNotRead`: the transport closed the response without reading its body.
        content = b''
    text = content.decode(errors='replace')
    parsed, error, _ = parse_error_body(text)
    return parsed if parsed is not None else text or None, error if is_str_dict(error) else {}, text


def transport_status_error(model_name: str, response: HTTPStatusResponse) -> ModelHTTPError:
    """The `ModelHTTPError` for an error status the HTTP transport raised, by its status and body text alone.

    See `transport_error_body` for when the transport raises it.
    """
    body, _, text = transport_error_body(response)
    return ModelHTTPError.for_category(
        http_status_category(response.status_code, text),
        status_code=response.status_code,
        model_name=model_name,
        body=body,
        headers=dict(response.headers),
    )


def google_transport_error_fields(response: HTTPStatusResponse) -> tuple[object, str | None, str]:
    """The body, Google API `status` and message of an error status the HTTP transport raised.

    They're read as `google.genai` reads them, which takes the text of a body that isn't JSON as the message. See
    `transport_error_body` for when the transport raises it.
    """
    body, error, text = transport_error_body(response)
    status, message = error.get('status'), error.get('message')
    return body, status if isinstance(status, str) else None, message if isinstance(message, str) else text


def google_transport_status_error(model_name: str, response: HTTPStatusResponse) -> ModelHTTPError:
    """The `google_status_error` for an error status the HTTP transport raised, from `google_transport_error_fields`."""
    body, status, message = google_transport_error_fields(response)
    return google_status_error(
        model_name,
        status_code=response.status_code,
        status=status,
        message=message,
        body=body,
        headers=dict(response.headers),
    )
