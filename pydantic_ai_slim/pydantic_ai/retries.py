"""Retries utilities based on tenacity, especially for HTTP requests.

This module provides HTTP transport wrappers and wait strategies that integrate with
the tenacity library to add retry capabilities to HTTP requests. The transports can be
used with HTTP clients that support custom transports (such as `httpx2`), while the wait
strategies can be used with any tenacity retry decorator.

The module includes:
- HTTPX2TenacityTransport: Synchronous `httpx2` transport with retry capabilities
- AsyncHTTPX2TenacityTransport: Asynchronous `httpx2` transport with retry capabilities
- wait_retry_after: Wait strategy that respects HTTP Retry-After headers
"""

from __future__ import annotations

import warnings
from contextlib import suppress
from types import TracebackType

import httpx2

# TODO(v3): remove this `httpx` import block along with the deprecated transports below;
# the `retries` extra's `httpx` dependency goes with it.
try:
    from httpx import (
        AsyncBaseTransport,
        AsyncHTTPTransport,
        BaseTransport,
        HTTPStatusError,
        HTTPTransport,
        Request,
        Response,
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install `httpx` to use the retries utilities, '
        'you can use the `retries` optional group — `pip install "pydantic-ai-slim[retries]"`'
    ) from _import_error

try:
    from tenacity import RetryCallState, RetryError, retry, wait_exponential
except ImportError as _import_error:
    raise ImportError(
        'Please install `tenacity` to use the retries utilities, '
        'you can use the `retries` optional group — `pip install "pydantic-ai-slim[retries]"`'
    ) from _import_error

from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from typing_extensions import TypedDict

from ._http import DEFAULT_HTTP_LIMITS
from ._warnings import PydanticAIDeprecationWarning
from .exceptions import _parse_retry_after_ms  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from tenacity.asyncio.retry import RetryBaseT
    from tenacity.retry import RetryBaseT as SyncRetryBaseT
    from tenacity.stop import StopBaseT
    from tenacity.wait import WaitBaseT

__all__ = [
    'RetryConfig',
    'HTTPX2TenacityTransport',
    'AsyncHTTPX2TenacityTransport',
    'TenacityTransport',
    'AsyncTenacityTransport',
    'wait_retry_after',
]


class RetryConfig(TypedDict, total=False):
    """The configuration for tenacity-based retrying.

    These are precisely the arguments to the tenacity `retry` decorator, and they are generally
    used internally by passing them to that decorator via `@retry(**config)` or similar.

    All fields are optional, and if not provided, the default values from the `tenacity.retry` decorator will be used.
    """

    sleep: Callable[[int | float], None | Awaitable[None]]
    """A sleep strategy to use for sleeping between retries.

    Tenacity's default for this argument is `tenacity.nap.sleep`."""

    stop: StopBaseT
    """
    A stop strategy to determine when to stop retrying.

    Tenacity's default for this argument is `tenacity.stop.stop_never`."""

    wait: WaitBaseT
    """
    A wait strategy to determine how long to wait between retries.

    Tenacity's default for this argument is `tenacity.wait.wait_none`."""

    retry: SyncRetryBaseT | RetryBaseT
    """A retry strategy to determine which exceptions should trigger a retry.

    Tenacity's default for this argument is `tenacity.retry.retry_if_exception_type()`."""

    before: Callable[[RetryCallState], None | Awaitable[None]]
    """
    A callable that is called before each retry attempt.

    Tenacity's default for this argument is `tenacity.before.before_nothing`."""

    after: Callable[[RetryCallState], None | Awaitable[None]]
    """
    A callable that is called after each retry attempt.

    Tenacity's default for this argument is `tenacity.after.after_nothing`."""

    before_sleep: Callable[[RetryCallState], None | Awaitable[None]] | None
    """
    An optional callable that is called before sleeping between retries.

    Tenacity's default for this argument is `None`."""

    reraise: bool
    """Whether to reraise the last exception if the retry attempts are exhausted, or raise a RetryError instead.

    Tenacity's default for this argument is `False`."""

    retry_error_cls: type[RetryError]
    """The exception class to raise when the retry attempts are exhausted and `reraise` is False.

    Tenacity's default for this argument is `tenacity.RetryError`."""

    retry_error_callback: Callable[[RetryCallState], Any | Awaitable[Any]] | None
    """An optional callable that is called when the retry attempts are exhausted and `reraise` is False.

    Tenacity's default for this argument is `None`."""


# TODO(v3): once `TenacityTransport` and `AsyncTenacityTransport` are removed, consider renaming
# `HTTPX2TenacityTransport` and `AsyncHTTPX2TenacityTransport` back to those names: the `HTTPX2` qualifier
# only exists to tell them apart from transports that will no longer exist.
class HTTPX2TenacityTransport(httpx2.BaseTransport):
    """Synchronous `httpx2` transport with Tenacity-based retry functionality.

    This transport wraps another `httpx2` transport and adds retry capabilities using the tenacity library.
    It can be configured to retry requests based on various conditions such as specific exception types,
    response status codes, or custom validation logic.

    The transport works by intercepting HTTP requests and responses, allowing the tenacity controller
    to determine when and how to retry failed requests. The validate_response function can be used
    to convert HTTP responses into exceptions that trigger retries.

    Requests whose body is a non-replayable stream cannot be retried: the first attempt consumes the
    stream, so a further attempt raises `httpx2.StreamConsumed`. Use a replayable body (e.g. bytes)
    for requests that should be retried.

    Args:
        config: The arguments to use for the tenacity `retry` decorator, including retry conditions,
            wait strategy, stop conditions, etc. See the tenacity docs for more info.
        wrapped: The underlying transport to wrap and add retry functionality to.
            Defaults to a new `httpx2.HTTPTransport` with the connection pool limits of the clients
            Pydantic AI creates: 1000 connections, of which up to 100 are kept alive while idle.
        validate_response: Optional synchronous callable that takes a `Response` and raises an exception
            if the response should be rejected (for example, `lambda r: r.raise_for_status()`).
            Runs before the response body is read. When it raises for a 4xx or 5xx status, the transport reads
            the body before closing the response, so tenacity's `retry` predicate and callers inspecting
            `httpx2.HTTPStatusError.response` can read it. When it raises for a 2xx or 3xx status, the response
            is closed without reading its body. If `None`, no response validation is performed.

    Example:
        ```python
        from httpx2 import Client, HTTPStatusError
        from tenacity import retry_if_exception_type, stop_after_attempt

        from pydantic_ai.retries import HTTPX2TenacityTransport, RetryConfig, wait_retry_after

        transport = HTTPX2TenacityTransport(
            RetryConfig(
                retry=retry_if_exception_type(HTTPStatusError),
                wait=wait_retry_after(max_wait=120),
                stop=stop_after_attempt(5),
                reraise=True
            ),
            validate_response=lambda r: r.raise_for_status()
        )
        client = Client(transport=transport)
        ```
    """

    def __init__(
        self,
        config: RetryConfig,
        wrapped: httpx2.BaseTransport | None = None,
        validate_response: Callable[[httpx2.Response], object] | None = None,
    ):
        self.config = config
        self.wrapped = wrapped or httpx2.HTTPTransport(limits=DEFAULT_HTTP_LIMITS)
        self.validate_response = validate_response

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        """Handle an HTTP request with retry logic.

        Args:
            request: The HTTP request to handle.

        Returns:
            The HTTP response.

        Raises:
            RuntimeError: If the retry controller did not make any attempts.
            Exception: Any exception raised by the wrapped transport or validation function.
        """

        @retry(**self.config)
        def handle_request(req: httpx2.Request) -> httpx2.Response:
            response = self.wrapped.handle_request(req)
            response.request = req
            if self.validate_response:
                try:
                    self.validate_response(response)
                except Exception:
                    # Read an error status's body, so the re-raised exception carries it and the connection returns
                    # to the pool. Whatever the wrapped transport's stream raises, a failed read must not replace the
                    # exception the retry predicate decides on; the response is closed whether or not the read
                    # completed.
                    if response.is_error:
                        with suppress(Exception):
                            response.read()
                    response.close()
                    raise
            return response

        return handle_request(request)

    def __enter__(self) -> HTTPX2TenacityTransport:
        self.wrapped.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        self.wrapped.__exit__(exc_type, exc_value, traceback)

    def close(self) -> None:
        self.wrapped.close()


class AsyncHTTPX2TenacityTransport(httpx2.AsyncBaseTransport):
    """Asynchronous `httpx2` transport with Tenacity-based retry functionality.

    This transport wraps another async `httpx2` transport and adds retry capabilities using the tenacity library.
    It can be configured to retry requests based on various conditions such as specific exception types,
    response status codes, or custom validation logic.

    The transport works by intercepting HTTP requests and responses, allowing the tenacity controller
    to determine when and how to retry failed requests. The validate_response function can be used
    to convert HTTP responses into exceptions that trigger retries.

    Requests whose body is a non-replayable stream cannot be retried: the first attempt consumes the
    stream, so a further attempt raises `httpx2.StreamConsumed`. Use a replayable body (e.g. bytes)
    for requests that should be retried.

    Args:
        config: The arguments to use for the tenacity `retry` decorator, including retry conditions,
            wait strategy, stop conditions, etc. See the tenacity docs for more info.
        wrapped: The underlying async transport to wrap and add retry functionality to.
            Defaults to a new `httpx2.AsyncHTTPTransport` with the connection pool limits of the clients
            Pydantic AI creates: 1000 connections, of which up to 100 are kept alive while idle.
        validate_response: Optional synchronous callable that takes a `Response` and raises an exception
            if the response should be rejected (for example, `lambda r: r.raise_for_status()`).
            Runs before the response body is read. When it raises for a 4xx or 5xx status, the transport reads
            the body before closing the response, so tenacity's `retry` predicate and callers inspecting
            `httpx2.HTTPStatusError.response` can read it. When it raises for a 2xx or 3xx status, the response
            is closed without reading its body. If `None`, no response validation is performed.

    Example:
        ```python
        from httpx2 import HTTPStatusError
        from tenacity import retry_if_exception_type, stop_after_attempt

        from pydantic_ai.models import create_async_httpx2_client
        from pydantic_ai.retries import (
            AsyncHTTPX2TenacityTransport,
            RetryConfig,
            wait_retry_after,
        )

        transport = AsyncHTTPX2TenacityTransport(
            RetryConfig(
                retry=retry_if_exception_type(HTTPStatusError),
                wait=wait_retry_after(max_wait=120),
                stop=stop_after_attempt(5),
                reraise=True
            ),
            validate_response=lambda r: r.raise_for_status()
        )
        client = create_async_httpx2_client(transport=transport)
        ```
    """

    def __init__(
        self,
        config: RetryConfig,
        wrapped: httpx2.AsyncBaseTransport | None = None,
        validate_response: Callable[[httpx2.Response], object] | None = None,
    ):
        self.config = config
        self.wrapped = wrapped or httpx2.AsyncHTTPTransport(limits=DEFAULT_HTTP_LIMITS)
        self.validate_response = validate_response

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Handle an async HTTP request with retry logic.

        Args:
            request: The HTTP request to handle.

        Returns:
            The HTTP response.

        Raises:
            RuntimeError: If the retry controller did not make any attempts.
            Exception: Any exception raised by the wrapped transport or validation function.
        """

        @retry(**self.config)
        async def handle_async_request(req: httpx2.Request) -> httpx2.Response:
            response = await self.wrapped.handle_async_request(req)
            response.request = req
            if self.validate_response:
                try:
                    self.validate_response(response)
                except Exception:
                    # Read an error status's body, so the re-raised exception carries it and the connection returns
                    # to the pool. Whatever the wrapped transport's stream raises, a failed read must not replace the
                    # exception the retry predicate decides on; the response is closed whether or not the read
                    # completed.
                    if response.is_error:
                        # A cancelled read skips the close below: httpx2 closes the response as the read unwinds,
                        # and the default `httpx2.AsyncHTTPTransport` closes its connection under a cancellation
                        # shield. A wrapped transport whose stream's `aclose()` awaits unshielded can stay open.
                        with suppress(Exception):
                            await response.aread()
                    await response.aclose()
                    raise
            return response

        return await handle_async_request(request)

    async def __aenter__(self) -> AsyncHTTPX2TenacityTransport:
        await self.wrapped.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self.wrapped.__aexit__(exc_type, exc_value, traceback)

    async def aclose(self) -> None:
        await self.wrapped.aclose()


# TODO(v3): remove `TenacityTransport`, superseded by `HTTPX2TenacityTransport`.
class TenacityTransport(BaseTransport):
    """Deprecated synchronous HTTPX transport with Tenacity-based retry functionality.

    This transport wraps another BaseTransport and adds retry capabilities using the tenacity library.
    It can be configured to retry requests based on various conditions such as specific exception types,
    response status codes, or custom validation logic.

    The transport works by intercepting HTTP requests and responses, allowing the tenacity controller
    to determine when and how to retry failed requests. The validate_response function can be used
    to convert HTTP responses into exceptions that trigger retries.

    Args:
        wrapped: The underlying transport to wrap and add retry functionality to.
        config: The arguments to use for the tenacity `retry` decorator, including retry conditions,
            wait strategy, stop conditions, etc. See the tenacity docs for more info.
        validate_response: Optional callable that takes a Response and can raise an exception
            to be handled by the controller if the response should trigger a retry.
            Common use case is to raise exceptions for certain HTTP status codes.
            If None, no response validation is performed.

    """

    def __init__(
        self,
        config: RetryConfig,
        wrapped: BaseTransport | None = None,
        validate_response: Callable[[Response], Any] | None = None,
    ):
        warnings.warn(
            '`TenacityTransport` is deprecated and will be removed in v3; use `HTTPX2TenacityTransport` '
            'with `httpx2.Client` instead.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        self.config = config
        self.wrapped = wrapped or HTTPTransport()
        self.validate_response = validate_response

    def handle_request(self, request: Request) -> Response:
        """Handle an HTTP request with retry logic.

        Args:
            request: The HTTP request to handle.

        Returns:
            The HTTP response.

        Raises:
            RuntimeError: If the retry controller did not make any attempts.
            Exception: Any exception raised by the wrapped transport or validation function.
        """

        @retry(**self.config)
        def handle_request(req: Request) -> Response:
            response = self.wrapped.handle_request(req)

            # this is normally set by httpx _after_ calling this function, but we want the request in the validator:
            response.request = req

            if self.validate_response:
                try:
                    self.validate_response(response)
                except Exception:
                    response.close()
                    raise
            return response

        return handle_request(request)

    def __enter__(self) -> TenacityTransport:
        self.wrapped.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        self.wrapped.__exit__(exc_type, exc_value, traceback)

    def close(self) -> None:
        self.wrapped.close()  # pragma: no cover


# TODO(v3): remove `AsyncTenacityTransport`, superseded by `AsyncHTTPX2TenacityTransport`.
class AsyncTenacityTransport(AsyncBaseTransport):
    """Deprecated asynchronous HTTPX transport with Tenacity-based retry functionality.

    This transport wraps another AsyncBaseTransport and adds retry capabilities using the tenacity library.
    It can be configured to retry requests based on various conditions such as specific exception types,
    response status codes, or custom validation logic.

    The transport works by intercepting HTTP requests and responses, allowing the tenacity controller
    to determine when and how to retry failed requests. The validate_response function can be used
    to convert HTTP responses into exceptions that trigger retries.

    Args:
        wrapped: The underlying async transport to wrap and add retry functionality to.
        config: The arguments to use for the tenacity `retry` decorator, including retry conditions,
            wait strategy, stop conditions, etc. See the tenacity docs for more info.
        validate_response: Optional callable that takes a Response and can raise an exception
            to be handled by the controller if the response should trigger a retry.
            Common use case is to raise exceptions for certain HTTP status codes.
            If None, no response validation is performed.

    """

    def __init__(
        self,
        config: RetryConfig,
        wrapped: AsyncBaseTransport | None = None,
        validate_response: Callable[[Response], Any] | None = None,
    ):
        warnings.warn(
            '`AsyncTenacityTransport` is deprecated and will be removed in v3; use `AsyncHTTPX2TenacityTransport` '
            'with `httpx2.AsyncClient` instead.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        self.config = config
        self.wrapped = wrapped or AsyncHTTPTransport()
        self.validate_response = validate_response

    async def handle_async_request(self, request: Request) -> Response:
        """Handle an async HTTP request with retry logic.

        Args:
            request: The HTTP request to handle.

        Returns:
            The HTTP response.

        Raises:
            RuntimeError: If the retry controller did not make any attempts.
            Exception: Any exception raised by the wrapped transport or validation function.
        """

        @retry(**self.config)
        async def handle_async_request(req: Request) -> Response:
            response = await self.wrapped.handle_async_request(req)

            # this is normally set by httpx _after_ calling this function, but we want the request in the validator:
            response.request = req

            if self.validate_response:
                try:
                    self.validate_response(response)
                except Exception:
                    await response.aclose()
                    raise
            return response

        return await handle_async_request(request)

    async def __aenter__(self) -> AsyncTenacityTransport:
        await self.wrapped.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self.wrapped.__aexit__(exc_type, exc_value, traceback)

    async def aclose(self) -> None:
        await self.wrapped.aclose()


def wait_retry_after(
    fallback_strategy: Callable[[RetryCallState], float] | None = None, max_wait: float = 300
) -> Callable[[RetryCallState], float]:
    """Create a tenacity-compatible wait strategy that respects HTTP Retry-After headers.

    This wait strategy checks if the exception contains an httpx or httpx2 HTTPStatusError
    with a Retry-After header, and if so, waits for the time specified in the header.
    If no header is present or parsing fails, it falls back to the provided strategy.

    The Retry-After header can be in two formats:
    - An integer representing seconds to wait
    - An HTTP date string representing when to retry

    A `retry-after-ms` header (a number of milliseconds), as OpenAI and Anthropic send it,
    takes precedence over Retry-After, like in their SDKs.

    Args:
        fallback_strategy: Wait strategy to use when no Retry-After header is present
                          or parsing fails. Defaults to exponential backoff with max 60s.
        max_wait: Maximum time to wait in seconds, regardless of header value or fallback strategy.
                 Defaults to 300 (5 minutes).

    Returns:
        A wait function that can be used with tenacity retry decorators.

    Example:
        ```python
        from httpx2 import HTTPStatusError
        from tenacity import retry_if_exception_type, stop_after_attempt

        from pydantic_ai.models import create_async_httpx2_client
        from pydantic_ai.retries import (
            AsyncHTTPX2TenacityTransport,
            RetryConfig,
            wait_retry_after,
        )

        transport = AsyncHTTPX2TenacityTransport(
            RetryConfig(
                retry=retry_if_exception_type(HTTPStatusError),
                wait=wait_retry_after(max_wait=120),
                stop=stop_after_attempt(5),
                reraise=True
            ),
            validate_response=lambda r: r.raise_for_status()
        )
        client = create_async_httpx2_client(transport=transport)
        ```
    """
    if fallback_strategy is None:
        fallback_strategy = wait_exponential(multiplier=1, max=60)

    def wait_func(state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        # TODO(v3): remove the legacy `httpx` `HTTPStatusError` arm, leaving only `httpx2.HTTPStatusError`.
        if isinstance(exc, HTTPStatusError | httpx2.HTTPStatusError) and (
            (header_wait := _header_wait(exc.response.headers, max_wait)) is not None
        ):
            return header_wait

        # Use fallback strategy
        return min(fallback_strategy(state), max_wait)

    return wait_func


def _header_wait(headers: Mapping[str, str], max_wait: float) -> float | None:
    """The wait `wait_retry_after` reads from the `retry-after-ms` or `Retry-After` header, or `None` to fall back."""
    # Like the OpenAI and Anthropic SDKs, prefer their more precise `retry-after-ms` over `Retry-After`.
    if (retry_after_ms := _parse_retry_after_ms(headers)) is not None:
        return min(retry_after_ms, max_wait)
    retry_after = headers.get('retry-after')
    if not retry_after:
        return None
    try:
        # Try parsing as seconds first
        wait_seconds = int(retry_after)
        if wait_seconds >= 0:
            return float(min(wait_seconds, max_wait))
    except (ValueError, OverflowError):
        # Not an integer, or one too large for a float: try parsing as HTTP date, which rejects the latter
        try:
            retry_time = parsedate_to_datetime(retry_after)
            assert isinstance(retry_time, datetime)
            # asctime-date format (RFC 9110 §5.6.7) carries no timezone; treat as UTC.
            if retry_time.tzinfo is None:
                retry_time = retry_time.replace(tzinfo=UTC)
            now = datetime.now(UTC)
            wait_seconds = (retry_time - now).total_seconds()

            if wait_seconds > 0:
                return min(wait_seconds, max_wait)
        except (ValueError, TypeError, AssertionError, OverflowError):
            # If date parsing fails, fall back to fallback strategy
            pass
    return None
