"""The live tier's sign-in: one credential shared by every backend a live rule builds.

Only the live tier runs this; coverage omits `*_live.py` under `tests/harness`.
"""

from __future__ import annotations

import time
from typing import Any

import anyio
import pytest
from azure.core.credentials import AccessToken, AccessTokenInfo

from pydantic_ai_harness.azure_container_apps_sandbox import _backend


class _SharedCredential:
    """An async credential over one synchronous `DefaultAzureCredential`, its tokens cached until they near expiry.

    The synchronous credential runs in a worker thread, so the Azure CLI it may start never blocks the event loop, and
    its process gets 60 seconds instead of azure-identity's 10, which a cold `az` on Windows can exceed.
    """

    def __init__(self) -> None:
        from azure.identity import DefaultAzureCredential as SyncCredential

        self._credential = SyncCredential(process_timeout=60)
        self._tokens: dict[tuple[str, ...], AccessTokenInfo] = {}

    async def get_token_info(self, *scopes: str, options: Any = None) -> AccessTokenInfo:
        token = self._tokens.get(scopes)
        if token is None or token.expires_on - 300 < time.time():
            token = await anyio.to_thread.run_sync(lambda: self._credential.get_token_info(*scopes))
            self._tokens[scopes] = token
        return token

    async def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
        token = await self.get_token_info(*scopes)
        return AccessToken(token.token, token.expires_on)

    async def close(self) -> None:
        """Left open for the next backend; the process ends it."""


def use_shared_live_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every backend that builds its own client sign in with one shared credential."""
    credential = _SharedCredential()
    monkeypatch.setattr(_backend, 'DefaultAzureCredential', lambda: credential)
