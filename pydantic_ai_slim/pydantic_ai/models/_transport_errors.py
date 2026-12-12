"""Describe a transport failure the provider SDK didn't wrap in its own exception."""

from __future__ import annotations as _annotations

import re

# The HTTP clients (`httpx`/`h11` say "Illegal", `http.client` says "Invalid") echo the whole rejected header value,
# which is usually the `Authorization` header holding the API key.
_ECHOED_HEADER_VALUE = re.compile(r"((?:Illegal|Invalid) header value) b?(['\"]).*\2")


def redact_echoed_header_value(message: str) -> str:
    """Replace the header value an HTTP client rejected with `[redacted]`: it's typically the API key."""
    return _ECHOED_HEADER_VALUE.sub(r"\1 '[redacted]'", message)


def transport_error_message(e: Exception) -> str:
    """Return the message for the `ModelAPIError` raised in place of a transport failure.

    Some transport errors, like a bare `httpx.ReadTimeout()`, stringify to `''`, so fall back to the class name.
    """
    return redact_echoed_header_value(str(e)) or type(e).__name__
