"""Native Workers AI HTTP error mapping."""

import httpx2

from .. import _model_errors
from ..models._transport_errors import redact_echoed_header_value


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
