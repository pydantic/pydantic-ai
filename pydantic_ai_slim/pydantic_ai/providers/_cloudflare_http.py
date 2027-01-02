"""Shared HTTP helpers for the native Cloudflare adapters: request building and error mapping."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx2
from pydantic import TypeAdapter

from .. import _model_errors
from .._http import to_httpx2_timeout
from ..exceptions import UserError
from ..models._transport_errors import redact_echoed_header_value

if TYPE_CHECKING:
    from ..settings import ModelSettings

# The endpoint's `images` entries take PNG, JPEG or WebP data URLs.
IMAGE_MEDIA_TYPES = ('image/png', 'image/jpeg', 'image/webp')

_extra_body_adapter = TypeAdapter(dict[str, object])


def validate_extra_body(extra_body: object) -> dict[str, object]:
    """The `extra_body` override as a plain dict; validation errors propagate for the caller to wrap."""
    return _extra_body_adapter.validate_python(extra_body)


def model_selector(model_name: str) -> str:
    """The selector a native Cloudflare request body names, taken from the `@cf/<family>/<selector>` model name."""
    return model_name.rsplit('/', 1)[-1]


def build_request(
    client: httpx2.AsyncClient,
    base_url: str,
    api_key: str,
    model_name: str,
    body: dict[str, object],
    settings: ModelSettings,
) -> httpx2.Request:
    """A POST to the account's Workers AI run endpoint for `model_name`, with the caller's headers and timeout."""
    timeout = settings.get('timeout')
    try:
        headers = httpx2.Headers(settings.get('extra_headers') or {})
        if 'Authorization' not in headers:
            headers['Authorization'] = f'Bearer {api_key}'
        return client.build_request(
            'POST',
            f'{base_url}/ai/run/{model_name}',
            json=body,
            headers=headers,
            timeout=httpx2.USE_CLIENT_DEFAULT if timeout is None else to_httpx2_timeout(timeout),
        )
    except (TypeError, ValueError) as e:
        raise UserError(f'Could not send this request to Cloudflare Workers AI: {e}') from e


async def send_request(client: httpx2.AsyncClient, request: httpx2.Request, *, model_name: str) -> httpx2.Response:
    try:
        response = await client.send(request)
    except httpx2.TransportError as e:
        raise _model_errors.connection_error(
            model_name,
            redact_echoed_header_value(f'{type(e).__name__}: {e}'),
            e,
            timeout=isinstance(e, httpx2.TimeoutException),
        ) from e
    except httpx2.HTTPStatusError as e:
        # A retrying transport raises this for a status it gave up on.
        raise _model_errors.transport_status_error(model_name, e.response) from e
    if response.is_error:
        raise _model_errors.transport_status_error(model_name, response)
    return response
