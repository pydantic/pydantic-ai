"""Shared internal HTTP and SSE helpers for `httpx`/`httpx2`-based speech synthesis adapters."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai._http import (
    AsyncHTTPClient,
    LegacyHTTPStatusError,
    LegacyTimeoutException,
    LegacyTransportError,
)
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.models._transport_errors import transport_error_message
from pydantic_ai.usage import RequestUsage

from .result import SpeechAudioChunk, SpeechFinishEvent, SpeechStreamEvent


class SpeechHttpResponse(Protocol):
    """Minimal response interface shared by `httpx`/`httpx2`-based speech adapters."""

    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...

    @property
    def text(self) -> str: ...

    @property
    def headers(self) -> Any: ...


class SpeechHttpStreamResponse(Protocol):
    """Minimal streaming response interface shared by `httpx`/`httpx2`-based speech adapters."""

    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Any: ...

    async def aread(self) -> bytes: ...

    def aiter_lines(self) -> AsyncIterator[str]: ...

    def aiter_bytes(self) -> AsyncIterator[bytes]: ...


def request_kwargs(
    headers: dict[str, str],
    body: dict[str, object],
    *,
    params: tuple[tuple[str, str], ...] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Build `httpx`/`httpx2` keyword arguments without redirects and with optional params/timeout."""
    for key, value in headers.items():
        if any(c in '\r\n\x00' for c in key) or any(c in '\r\n\x00' for c in value):
            raise UserError('HTTP header names and values must not contain control characters.')
    kwargs: dict[str, Any] = {'headers': headers, 'json': body, 'follow_redirects': False}
    if params is not None:
        kwargs['params'] = params
    if timeout is not None:
        kwargs['timeout'] = timeout
    return kwargs


async def post_speech(
    client: AsyncHTTPClient,
    url: str,
    *,
    model_name: str,
    headers: dict[str, str],
    body: dict[str, object],
    params: tuple[tuple[str, str], ...] | None = None,
    timeout: float | None = None,
) -> SpeechHttpResponse:
    """Send a POST request for speech synthesis and map HTTP/transport errors."""
    kwargs = request_kwargs(headers, body, params=params, timeout=timeout)
    try:
        response = await client.post(url, **kwargs)
    except (httpx2.HTTPStatusError, LegacyHTTPStatusError) as e:
        raise _model_errors.transport_status_error(model_name, e.response) from e
    except (httpx2.TransportError, LegacyTransportError) as e:
        raise _model_errors.connection_error(
            model_name,
            transport_error_message(e),
            e,
            timeout=isinstance(e, (httpx2.TimeoutException, LegacyTimeoutException)),
        ) from e
    if response.status_code >= 300:
        raise _model_errors.transport_status_error(model_name, response)
    return response


@asynccontextmanager
async def stream_speech(
    client: AsyncHTTPClient,
    url: str,
    *,
    model_name: str,
    headers: dict[str, str],
    body: dict[str, object],
    params: tuple[tuple[str, str], ...] | None = None,
    timeout: float | None = None,
) -> AsyncGenerator[SpeechHttpStreamResponse]:
    """Open a streaming POST request for speech synthesis and map HTTP/transport errors."""
    kwargs = request_kwargs(headers, body, params=params, timeout=timeout)
    try:
        async with client.stream('POST', url, **kwargs) as response:
            if response.status_code >= 300:
                await response.aread()
                raise _model_errors.transport_status_error(model_name, response)
            yield response
    except (httpx2.HTTPStatusError, LegacyHTTPStatusError) as e:
        raise _model_errors.transport_status_error(model_name, e.response) from e
    except (httpx2.TransportError, LegacyTransportError) as e:
        raise _model_errors.connection_error(
            model_name,
            transport_error_message(e),
            e,
            timeout=isinstance(e, (httpx2.TimeoutException, LegacyTimeoutException)),
        ) from e


def parse_json_object(model_name: str, text: str) -> dict[str, object]:
    """Decode `text` as a JSON object or raise `ModelAPIError`."""
    try:
        payload = json.loads(text)
    except ValueError as e:
        raise ModelAPIError(model_name=model_name, message=f'Invalid JSON response: {e}') from e
    if not isinstance(payload, dict):
        raise ModelAPIError(
            model_name=model_name, message=f'Expected a JSON object response, got {type(payload).__name__}.'
        )
    return cast(dict[str, object], payload)


async def iter_speech_events(
    model_name: str,
    response: SpeechHttpStreamResponse,
    *,
    usage: RequestUsage,
    events: AsyncIterator[SpeechStreamEvent] | None = None,
) -> AsyncIterator[SpeechStreamEvent]:
    """Yield decoded `events` (or raw audio chunks), emit `SpeechFinishEvent`, and map transport errors."""
    try:
        if events is not None:
            async for event in events:
                yield event
        else:
            async for data in response.aiter_bytes():
                if data:
                    yield SpeechAudioChunk(data)
        yield SpeechFinishEvent(usage=usage)
    except (httpx2.TransportError, LegacyTransportError) as e:
        raise _model_errors.connection_error(
            model_name,
            transport_error_message(e),
            e,
            timeout=isinstance(e, (httpx2.TimeoutException, LegacyTimeoutException)),
        ) from e
