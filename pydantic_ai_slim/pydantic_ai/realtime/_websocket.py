"""The WebSocket dial that realtime models share."""

from __future__ import annotations as _annotations

from typing_extensions import override
from websockets.asyncio.client import connect
from websockets.exceptions import SecurityError
from websockets.uri import parse_uri


class RealtimeConnect(connect):
    """`websockets.connect` that refuses a redirect to another host."""

    @override
    def process_redirect(self, exc: Exception) -> Exception | str:
        uri_or_exc = super().process_redirect(exc)
        if isinstance(uri_or_exc, str):
            current = parse_uri(self.uri)
            target = parse_uri(uri_or_exc)
            if (current.secure, current.host, current.port) != (target.secure, target.host, target.port):
                return SecurityError('WebSocket redirects to another host are not allowed')
        return uri_or_exc
