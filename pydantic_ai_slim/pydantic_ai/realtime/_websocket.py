"""The WebSocket dial that realtime models share."""

from __future__ import annotations as _annotations

from typing_extensions import override
from websockets.asyncio.client import connect
from websockets.exceptions import SecurityError
from websockets.uri import parse_uri


class RealtimeConnect(connect):
    """`websockets.connect` that refuses a redirect to another scheme, host or port.

    It makes the same redirect check as the OpenAI SDK's async `responses.connect`.
    """

    @override
    def process_redirect(self, exc: Exception) -> Exception | str:
        uri_or_exc = super().process_redirect(exc)
        if isinstance(uri_or_exc, str):
            current = parse_uri(self.uri)
            target = parse_uri(uri_or_exc)
            if (current.secure, current.host, current.port) != (target.secure, target.host, target.port):
                return SecurityError('WebSocket redirects to another scheme, host or port are not allowed')
        return uri_or_exc
