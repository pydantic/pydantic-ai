"""What Pax's own browser logins share beyond core's `OAuthFlow`: a PKCE pair, and the callback-or-paste race."""

import asyncio
import base64
import hashlib
import secrets
from collections.abc import Awaitable
from typing import TypeVar

from rich.console import Console

from pydantic_ai_pax.ui.rendering import theme

_T = TypeVar('_T')


async def callback_or_paste(callback: Awaitable[_T], paste: Awaitable[_T], *, console: Console) -> _T:
    """Race a browser login's localhost callback against a pasted answer; the first to succeed wins.

    A listener that cannot bind its port (another login, or a second Pax) loses the race
    instead of ending it: the paste path exists for exactly that case. Anything else either
    reports, such as a denial in the browser or a cancelled paste, is a real outcome and ends the login.
    """
    received = asyncio.ensure_future(callback)
    pasted = asyncio.ensure_future(paste)
    pending = {received, pasted}
    try:
        while True:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.exception() is None:
                    return task.result()
            failed = pasted if pasted in done else received
            if failed is received and isinstance(error := received.exception(), OSError):
                console.print(
                    f'The local callback is unavailable ({error}). Paste the URL instead.',
                    style=theme.color(theme.WARNING),
                    markup=False,
                    highlight=False,
                )
                continue
            return failed.result()
    finally:
        received.cancel()
        pasted.cancel()
        await asyncio.gather(received, pasted, return_exceptions=True)


def pkce_pair() -> tuple[str, str]:
    """A fresh PKCE code verifier and its S256 challenge, for flows that do not use core's `OAuthFlow`."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).rstrip(b'=').decode()
    return verifier, challenge
